"""Scheduler for regime detection pipeline."""

from datetime import datetime
from typing import Callable, Optional, Dict, Any

from regime_detection.core.logging import get_logger
from regime_detection.pipeline.runner import PipelineRunner

logger = get_logger(__name__)


class RegimeScheduler:
    """Scheduler for automated regime detection runs.

    Supports:
    - Cron-based scheduling
    - Event-driven triggers (market close)
    - Manual triggers
    """

    def __init__(
        self,
        runner: PipelineRunner,
        timezone: str = "America/New_York",
    ):
        """Initialize scheduler.

        Args:
            runner: PipelineRunner instance
            timezone: Timezone for scheduling
        """
        self.runner = runner
        self.timezone = timezone
        self._scheduler = None
        self._jobs: Dict[str, Any] = {}

    def start_cron(
        self,
        cron_expression: str,
        callback: Optional[Callable] = None,
    ) -> None:
        """Start cron-based scheduling.

        Args:
            cron_expression: Cron expression (e.g., "0 16 * * 1-5")
            callback: Optional callback for each run
        """
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.triggers.cron import CronTrigger

        if self._scheduler is None:
            self._scheduler = BackgroundScheduler(timezone=self.timezone)
            self._scheduler.start()

        # Parse cron expression
        parts = cron_expression.split()
        if len(parts) != 5:
            raise ValueError(f"Invalid cron expression: {cron_expression}")

        trigger = CronTrigger(
            minute=parts[0],
            hour=parts[1],
            day=parts[2],
            month=parts[3],
            day_of_week=parts[4],
            timezone=self.timezone,
        )

        job = self._scheduler.add_job(
            func=self._run_with_callback,
            trigger=trigger,
            args=[callback],
            id="regime_detection_cron",
            replace_existing=True,
        )

        self._jobs["cron"] = job

        logger.info(
            "Cron job scheduled",
            cron_expression=cron_expression,
            timezone=self.timezone,
            next_run=str(job.next_run_time) if job.next_run_time else None,
        )

    def start_interval(
        self,
        interval_minutes: int,
        callback: Optional[Callable] = None,
    ) -> None:
        """Start interval-based scheduling.

        Args:
            interval_minutes: Interval between runs in minutes
            callback: Optional callback for each run
        """
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.triggers.interval import IntervalTrigger

        if self._scheduler is None:
            self._scheduler = BackgroundScheduler(timezone=self.timezone)
            self._scheduler.start()

        job = self._scheduler.add_job(
            func=self._run_with_callback,
            trigger=IntervalTrigger(minutes=interval_minutes),
            args=[callback],
            id="regime_detection_interval",
            replace_existing=True,
        )

        self._jobs["interval"] = job

        logger.info(
            "Interval job scheduled",
            interval_minutes=interval_minutes,
            next_run=str(job.next_run_time) if job.next_run_time else None,
        )

    def stop(self) -> None:
        """Stop the scheduler."""
        if self._scheduler:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None
            self._jobs.clear()
            logger.info("Scheduler stopped")

    def trigger_now(
        self,
        callback: Optional[Callable] = None,
    ) -> None:
        """Trigger an immediate pipeline run.

        Args:
            callback: Optional callback for result
        """
        logger.info("Manual trigger initiated")
        self._run_with_callback(callback)

    def _run_with_callback(
        self,
        callback: Optional[Callable] = None,
    ) -> None:
        """Run pipeline and call callback with result."""
        try:
            logger.info("Scheduled run starting")
            result = self.runner.run(publish=True)

            if callback:
                callback(result)

            logger.info(
                "Scheduled run complete",
                success=result.success,
                regime=result.signal.regime_label.value if result.signal else None,
            )

        except Exception as e:
            logger.error(f"Scheduled run failed: {e}")
            if callback:
                callback(None, error=str(e))

    def get_next_run_time(self) -> Optional[datetime]:
        """Get the next scheduled run time.

        Returns:
            Next run datetime or None if not scheduled
        """
        for job in self._jobs.values():
            if hasattr(job, 'next_run_time') and job.next_run_time:
                return job.next_run_time
        return None

    def get_status(self) -> Dict[str, Any]:
        """Get scheduler status.

        Returns:
            Status dictionary
        """
        return {
            "running": self._scheduler is not None and self._scheduler.running,
            "timezone": self.timezone,
            "jobs": {
                name: {
                    "id": job.id,
                    "next_run": str(job.next_run_time) if job.next_run_time else None,
                }
                for name, job in self._jobs.items()
            },
        }


def schedule_market_close(
    runner: PipelineRunner,
    timezone: str = "America/New_York",
    callback: Optional[Callable] = None,
) -> RegimeScheduler:
    """Convenience function to schedule at market close.

    Args:
        runner: PipelineRunner instance
        timezone: Timezone
        callback: Optional callback

    Returns:
        Configured RegimeScheduler
    """
    scheduler = RegimeScheduler(runner, timezone=timezone)

    # Market close at 4 PM ET on weekdays
    scheduler.start_cron("0 16 * * 1-5", callback=callback)

    return scheduler
