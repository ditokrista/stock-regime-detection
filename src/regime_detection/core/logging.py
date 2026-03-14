"""Structured logging configuration for regime detection system."""

import logging
import json
import sys
from datetime import datetime
from typing import Any, Dict, Optional
from functools import lru_cache


class StructuredFormatter(logging.Formatter):
    """JSON structured log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add extra fields
        if hasattr(record, "extra") and record.extra:
            log_entry.update(record.extra)

        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry)


class HumanReadableFormatter(logging.Formatter):
    """Human-readable log formatter for development."""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record for human reading."""
        timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
        base = f"[{timestamp}] {record.levelname:8s} {record.name}: {record.getMessage()}"

        if hasattr(record, "extra") and record.extra:
            extra_str = " | " + " ".join(f"{k}={v}" for k, v in record.extra.items())
            base += extra_str

        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)

        return base


class StructuredLogger:
    """Wrapper around standard logger with structured logging support."""

    def __init__(self, name: str, logger: logging.Logger):
        self._name = name
        self._logger = logger

    def _log(self, level: int, message: str, **kwargs: Any) -> None:
        """Internal logging method with extra field support."""
        extra = {"extra": kwargs} if kwargs else {}
        self._logger.log(level, message, extra=extra)

    def debug(self, message: str, **kwargs: Any) -> None:
        self._log(logging.DEBUG, message, **kwargs)

    def info(self, message: str, **kwargs: Any) -> None:
        self._log(logging.INFO, message, **kwargs)

    def warning(self, message: str, **kwargs: Any) -> None:
        self._log(logging.WARNING, message, **kwargs)

    def error(self, message: str, **kwargs: Any) -> None:
        self._log(logging.ERROR, message, **kwargs)

    def critical(self, message: str, **kwargs: Any) -> None:
        self._log(logging.CRITICAL, message, **kwargs)


@lru_cache(maxsize=128)
def get_logger(
    name: str,
    level: str = "INFO",
    format_type: str = "json",
) -> StructuredLogger:
    """Get or create a structured logger instance.

    Args:
        name: Logger name (typically __name__ of the calling module)
        level: Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_type: Output format ('json' or 'text')

    Returns:
        StructuredLogger instance
    """
    logger = logging.getLogger(name)

    # Only configure if not already configured
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)

        if format_type == "json":
            handler.setFormatter(StructuredFormatter())
        else:
            handler.setFormatter(HumanReadableFormatter())

        logger.addHandler(handler)
        logger.setLevel(getattr(logging, level.upper()))
        logger.propagate = False

    return StructuredLogger(name, logger)


def configure_root_logger(level: str = "INFO", format_type: str = "json") -> None:
    """Configure the root logger for the application.

    Args:
        level: Log level for root logger
        format_type: Output format ('json' or 'text')
    """
    root_logger = logging.getLogger("regime_detection")
    root_logger.setLevel(getattr(logging, level.upper()))

    # Remove existing handlers
    root_logger.handlers.clear()

    # Add new handler
    handler = logging.StreamHandler(sys.stdout)
    if format_type == "json":
        handler.setFormatter(StructuredFormatter())
    else:
        handler.setFormatter(HumanReadableFormatter())

    root_logger.addHandler(handler)
