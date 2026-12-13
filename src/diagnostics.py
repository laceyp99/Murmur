"""Private application diagnostics, independent of training data collection."""

import logging
import math
import sys
import threading
from contextlib import suppress
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Literal, LiteralString, TypedDict, Unpack, override

from .config import get_app_data_dir

_NAME = "murmur.log"
_BACKUPS = 4
_MAX_BYTES = 1024 * 1024
_lock = threading.RLock()


class _Fields(TypedDict, total=False):
    count: int
    entry_index: int
    avg_latency_s: float | None
    max_latency_s: float | None
    segment_id: int
    attempts: int
    duration_s: float
    elapsed_s: float
    enabled: bool
    success: bool
    device: Literal["cpu", "cuda"]
    exception: BaseException


def _safe_value(key: str, value: object) -> str | None:
    # Never stringify unknown objects, including exception messages and subclasses.
    if type(value) is int and not 0 <= value <= sys.maxsize:
        return None
    if key in ("count", "entry_index", "segment_id", "attempts") and type(value) is int:
        return str(value)
    if (
        key in ("duration_s", "elapsed_s", "avg_latency_s", "max_latency_s")
        and (type(value) is int or type(value) is float)
        and math.isfinite(value)
    ):
        return f"{value:.2f}"
    if key in ("enabled", "success") and type(value) is bool:
        return str(value)
    if key == "device" and type(value) is str and value in ("cpu", "cuda"):
        return value
    if key == "exception" and isinstance(value, BaseException):
        for family in (TimeoutError, OSError, ValueError, TypeError, RuntimeError):
            if isinstance(value, family):
                return family.__name__
        return "Exception"
    return None


class _DiagnosticFile(RotatingFileHandler):
    @override
    def handleError(self, record: logging.LogRecord) -> None:
        # The default logging error handler can print private traceback details.
        return


_file: _DiagnosticFile | None = None


def log_directory() -> Path:
    directory = get_app_data_dir() / "logs"
    if not directory.is_absolute():
        raise OSError("No absolute application data directory is available.")
    return directory


def configure(*, enabled: bool, debug: bool) -> None:
    """Apply the privacy settings immediately, even mid-session."""
    global _file
    with _lock:
        if _file is not None:
            previous, _file = _file, None
            with suppress(OSError):
                previous.close()
        if not enabled:
            return
        with suppress(OSError, ValueError):
            directory = log_directory()
            directory.mkdir(parents=True, exist_ok=True)
            handler = _DiagnosticFile(
                directory / _NAME,
                maxBytes=_MAX_BYTES,
                backupCount=_BACKUPS,
                encoding="utf-8",
                delay=True,
            )
            handler.setLevel(logging.DEBUG if debug else logging.INFO)
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            )
            _file = handler


def delete_logs() -> None:
    """Delete only Murmur's active log and its backups, preserving consent."""
    with _lock:
        directory = log_directory()
        handler = _file
        if handler is not None:
            configure(enabled=False, debug=False)
        try:
            (directory / _NAME).unlink(missing_ok=True)
            for index in range(1, _BACKUPS + 1):
                (directory / f"{_NAME}.{index}").unlink(missing_ok=True)
        finally:
            if handler is not None:
                configure(enabled=True, debug=handler.level == logging.DEBUG)


def _log(level: int, message: LiteralString, fields: _Fields) -> None:
    with _lock:
        if level < logging.INFO and (_file is None or level < _file.level):
            return
        parts = [message]
        for key, value in fields.items():
            safe = _safe_value(key, value)
            if safe is not None:
                parts.append(f"{key}={safe}")
        text = " ".join(parts)
        if level >= logging.INFO and sys.stdout is not None:
            prefix = {logging.WARNING: "Warning: ", logging.ERROR: "Error: "}.get(
                level, ""
            )
            with suppress(OSError, ValueError):
                sys.stdout.write(prefix + text + "\n")
        if _file is not None:
            # Dispatch directly so no library or root logger can bypass the field checks.
            record = logging.LogRecord(__name__, level, __file__, 0, text, (), None)
            _file.handle(record)


def debug(message: LiteralString, **fields: Unpack[_Fields]) -> None:
    _log(logging.DEBUG, message, fields)


def info(message: LiteralString, **fields: Unpack[_Fields]) -> None:
    _log(logging.INFO, message, fields)


def warning(message: LiteralString, **fields: Unpack[_Fields]) -> None:
    _log(logging.WARNING, message, fields)


def error(message: LiteralString, **fields: Unpack[_Fields]) -> None:
    _log(logging.ERROR, message, fields)
