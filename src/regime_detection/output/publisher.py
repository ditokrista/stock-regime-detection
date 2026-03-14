"""Signal publishing implementations."""

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import json

from regime_detection.core.exceptions import PublishError
from regime_detection.core.logging import get_logger
from regime_detection.output.schema import RegimeSignalPayload

logger = get_logger(__name__)


class BasePublisher(ABC):
    """Abstract base class for signal publishers."""

    @abstractmethod
    def publish(self, payload: RegimeSignalPayload) -> bool:
        """Publish a regime signal.

        Args:
            payload: Signal payload to publish

        Returns:
            True if published successfully
        """
        pass

    @abstractmethod
    def health_check(self) -> bool:
        """Check publisher health.

        Returns:
            True if publisher is healthy
        """
        pass

    def close(self) -> None:
        """Clean up resources."""
        pass


class KafkaPublisher(BasePublisher):
    """Kafka publisher for regime signals."""

    def __init__(
        self,
        broker: str,
        topic: str,
        acks: str = "all",
        client_id: str = "regime-detection",
    ):
        """Initialize Kafka publisher.

        Args:
            broker: Kafka broker address
            topic: Topic to publish to
            acks: Acknowledgment setting
            client_id: Client identifier
        """
        self.broker = broker
        self.topic = topic
        self.acks = acks
        self.client_id = client_id
        self._producer = None

    def _get_producer(self):
        """Lazy initialization of Kafka producer."""
        if self._producer is None:
            try:
                from kafka import KafkaProducer
                self._producer = KafkaProducer(
                    bootstrap_servers=self.broker,
                    acks=self.acks,
                    client_id=self.client_id,
                    value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                )
                logger.info("Kafka producer initialized", broker=self.broker)
            except ImportError:
                raise PublishError(
                    "kafka-python package required for Kafka publishing",
                    publisher_type="Kafka",
                )
        return self._producer

    def publish(self, payload: RegimeSignalPayload) -> bool:
        """Publish signal to Kafka."""
        try:
            producer = self._get_producer()

            future = producer.send(
                self.topic,
                value=payload.to_dict(),
                key=payload.model_id.encode("utf-8"),
            )

            # Wait for confirmation
            result = future.get(timeout=10)

            logger.debug(
                "Signal published to Kafka",
                topic=self.topic,
                offset=result.offset,
                partition=result.partition,
            )

            return True

        except Exception as e:
            logger.error(f"Failed to publish to Kafka: {e}")
            raise PublishError(
                f"Kafka publish failed: {e}",
                publisher_type="Kafka",
                signal_id=payload.model_id,
            )

    def health_check(self) -> bool:
        """Check Kafka connection health."""
        try:
            producer = self._get_producer()
            # Try to get metadata
            future = producer.partitions_for(self.topic)
            return True
        except Exception:
            return False

    def close(self) -> None:
        """Close Kafka producer."""
        if self._producer:
            self._producer.flush()
            self._producer.close()
            logger.info("Kafka producer closed")


class RedisPublisher(BasePublisher):
    """Redis publisher for regime signals."""

    def __init__(
        self,
        url: str,
        channel: str = "regime:signals",
    ):
        """Initialize Redis publisher.

        Args:
            url: Redis URL (redis://host:port/db)
            channel: Redis pub/sub channel
        """
        self.url = url
        self.channel = channel
        self._client = None

    def _get_client(self):
        """Lazy initialization of Redis client."""
        if self._client is None:
            try:
                import redis
                self._client = redis.from_url(self.url)
                logger.info("Redis client initialized", url=self.url)
            except ImportError:
                raise PublishError(
                    "redis package required for Redis publishing",
                    publisher_type="Redis",
                )
        return self._client

    def publish(self, payload: RegimeSignalPayload) -> bool:
        """Publish signal to Redis."""
        try:
            client = self._get_client()

            result = client.publish(
                self.channel,
                payload.to_json(),
            )

            logger.debug(
                "Signal published to Redis",
                channel=self.channel,
                subscribers=result,
            )

            return True

        except Exception as e:
            logger.error(f"Failed to publish to Redis: {e}")
            raise PublishError(
                f"Redis publish failed: {e}",
                publisher_type="Redis",
                signal_id=payload.model_id,
            )

    def health_check(self) -> bool:
        """Check Redis connection health."""
        try:
            client = self._get_client()
            client.ping()
            return True
        except Exception:
            return False

    def close(self) -> None:
        """Close Redis connection."""
        if self._client:
            self._client.close()
            logger.info("Redis client closed")


class FilePublisher(BasePublisher):
    """File-based publisher for regime signals."""

    def __init__(
        self,
        path: str,
        rotate_size_mb: int = 100,
    ):
        """Initialize file publisher.

        Args:
            path: File path for output
            rotate_size_mb: Max file size before rotation
        """
        self.path = Path(path)
        self.rotate_size_mb = rotate_size_mb
        self._file = None

        # Ensure directory exists
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def publish(self, payload: RegimeSignalPayload) -> bool:
        """Append signal to file."""
        try:
            # Check for rotation
            if self.path.exists():
                size_mb = self.path.stat().st_size / (1024 * 1024)
                if size_mb >= self.rotate_size_mb:
                    self._rotate_file()

            # Append to file (JSON Lines format)
            with open(self.path, "a") as f:
                f.write(payload.to_json() + "\n")

            logger.debug("Signal written to file", path=str(self.path))

            return True

        except Exception as e:
            logger.error(f"Failed to write to file: {e}")
            raise PublishError(
                f"File publish failed: {e}",
                publisher_type="File",
                signal_id=payload.model_id,
            )

    def _rotate_file(self) -> None:
        """Rotate the output file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        rotated_path = self.path.with_suffix(f".{timestamp}.jsonl")
        self.path.rename(rotated_path)
        logger.info("Rotated output file", new_path=str(rotated_path))

    def health_check(self) -> bool:
        """Check if file is writable."""
        try:
            test_path = self.path.with_suffix(".healthcheck")
            test_path.touch()
            test_path.unlink()
            return True
        except Exception:
            return False


class RestPublisher(BasePublisher):
    """REST API publisher for regime signals."""

    def __init__(
        self,
        endpoint: str,
        api_key: Optional[str] = None,
        timeout: int = 30,
    ):
        """Initialize REST publisher.

        Args:
            endpoint: API endpoint URL
            api_key: Optional API key
            timeout: Request timeout in seconds
        """
        self.endpoint = endpoint
        self.api_key = api_key
        self.timeout = timeout

    def publish(self, payload: RegimeSignalPayload) -> bool:
        """POST signal to REST endpoint."""
        import requests

        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"

            response = requests.post(
                self.endpoint,
                json=payload.to_dict(),
                headers=headers,
                timeout=self.timeout,
            )

            response.raise_for_status()

            logger.debug(
                "Signal posted to REST endpoint",
                endpoint=self.endpoint,
                status_code=response.status_code,
            )

            return True

        except requests.RequestException as e:
            logger.error(f"Failed to POST to REST endpoint: {e}")
            raise PublishError(
                f"REST publish failed: {e}",
                publisher_type="REST",
                signal_id=payload.model_id,
            )

    def health_check(self) -> bool:
        """Check REST endpoint health."""
        import requests

        try:
            response = requests.get(
                self.endpoint.replace("/signal", "/health"),
                timeout=5,
            )
            return response.status_code == 200
        except Exception:
            return False


def create_publisher(
    publisher_type: str,
    **kwargs,
) -> BasePublisher:
    """Factory function to create publishers.

    Args:
        publisher_type: Type of publisher (kafka, redis, file, rest)
        **kwargs: Publisher-specific configuration

    Returns:
        Configured publisher instance
    """
    publishers = {
        "kafka": KafkaPublisher,
        "redis": RedisPublisher,
        "file": FilePublisher,
        "rest": RestPublisher,
    }

    if publisher_type not in publishers:
        raise ValueError(f"Unknown publisher type: {publisher_type}")

    return publishers[publisher_type](**kwargs)
