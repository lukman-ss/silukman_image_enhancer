"""Thread-safe logger with RotatingFileHandler for Image Enchanter.

Writes all processing events, warnings, and errors to a persistent log file.
Log rotation: 10MB max size, 3 backup files retained.
"""

import logging
import logging.handlers
import os
from pathlib import Path


_LOG_FORMAT = "[%(asctime)s] %(levelname)s [%(name)s] %(message)s"
_MAX_BYTES = 10 * 1024 * 1024  # 10MB
_BACKUP_COUNT = 3
_LOGGER_NAME = "image_enchanter"


def _resolve_log_path() -> Path:
    """Resolve log file path: prefer user app data dir, fall back to cwd/logs."""
    app_data = os.environ.get("APPDATA") or os.environ.get("XDG_DATA_HOME")
    if app_data:
        log_dir = Path(app_data) / "ImageEnchanter" / "logs"
    else:
        log_dir = Path.cwd() / "logs"

    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "image_enchanter.log"


class Logger:
    """
    Wraps Python's logging module with RotatingFileHandler.

    Thread-safe by default (Python's logging module uses internal locks).
    Implemented as a thin wrapper around a single shared logger instance.
    """

    def __init__(self, log_path: Path | None = None) -> None:
        self._log_path = log_path or _resolve_log_path()
        self._logger = self._build_logger()

    def _build_logger(self) -> logging.Logger:
        logger = logging.getLogger(_LOGGER_NAME)

        # Avoid adding duplicate handlers if already configured
        if logger.handlers:
            return logger

        logger.setLevel(logging.DEBUG)

        handler = logging.handlers.RotatingFileHandler(
            filename=self._log_path,
            maxBytes=_MAX_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        # Force flush after each log entry for real-time updates
        handler.setLevel(logging.DEBUG)
        logger.addHandler(handler)
        
        # Also add console handler for development
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        console_handler.setLevel(logging.INFO)
        logger.addHandler(console_handler)

        return logger

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def log_job_event(self, job_id: str, event: str, **context) -> None:
        """Log a generic processing event for a job.

        Args:
            job_id: UUID of the job.
            event: Short description of the event (e.g. "started", "completed").
            **context: Additional key-value pairs to include in the log entry.
        """
        extra = " ".join(f"{k}={v}" for k, v in context.items())
        msg = f"job_id={job_id} event={event}"
        if extra:
            msg = f"{msg} {extra}"
        self._logger.info(msg)
        self._flush_handlers()

    def log_backend_fallback(self, original: str, fallback: str, reason: str) -> None:
        """Log a GPU → CPU (or any backend) fallback event.

        Satisfies Req 14.6: records original backend, fallback backend, and reason.

        Args:
            original: Backend that failed (e.g. "pytorch_cuda").
            fallback: Backend now in use (e.g. "onnx_cpu").
            reason: Human-readable reason for the fallback.
        """
        self._logger.warning(
            f"backend_fallback original={original} fallback={fallback} reason={reason}"
        )
        self._flush_handlers()

    def log_error(
        self,
        job_id: str,
        filename: str,
        error_type: str,
        message: str,
        backend: str,
        preset: str,
    ) -> None:
        """Log a job error with all required diagnostic fields.

        Satisfies Req 14.2: records filename, error_type, message, backend,
        preset, and timestamp (timestamp comes from the log formatter).

        Args:
            job_id: UUID of the failed job.
            filename: Source file name that caused the error.
            error_type: Exception class name or short error category.
            message: Error message or description.
            backend: Backend in use when the error occurred.
            preset: Preset name in use when the error occurred.
        """
        self._logger.error(
            f"job_id={job_id} filename={filename} error_type={error_type} "
            f"backend={backend} preset={preset} message={message}"
        )
        self._flush_handlers()
    
    def _flush_handlers(self) -> None:
        """Force flush all handlers to ensure logs are written immediately."""
        for handler in self._logger.handlers:
            handler.flush()

    def get_log_file_path(self) -> Path:
        """Return the path to the current log file so the UI can open it."""
        return self._log_path


# Module-level singleton — shared across the entire application.
_logger_instance: Logger | None = None


def get_logger() -> Logger:
    """Return the shared Logger singleton, creating it on first call."""
    global _logger_instance
    if _logger_instance is None:
        _logger_instance = Logger()
    return _logger_instance
