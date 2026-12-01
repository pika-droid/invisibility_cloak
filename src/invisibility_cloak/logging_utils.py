"""Centralized rotating file logging, crash reports, and native fault capture."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from datetime import datetime
import faulthandler
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import threading
import traceback
from types import TracebackType
from typing import TextIO

LOG_DIR = Path("logs")

_LOG_LOCK = threading.Lock()
_CRASH_LOCK = threading.Lock()
_configured_dir: Path | None = None
_file_handler: RotatingFileHandler | None = None
_hooks_installed = False
_fault_file: TextIO | None = None
_orig_sys_excepthook: (
    Callable[[type[BaseException], BaseException, TracebackType | None], object] | None
) = None
_orig_thread_excepthook: Callable[[threading.ExceptHookArgs], object] | None = None


def setup_logging(log_dir: Path | str = LOG_DIR, level: int = logging.INFO) -> logging.Logger:
    """Configure rotating file logging under ``log_dir/cloak.log`` and return the logger."""
    global _configured_dir, _file_handler
    target_dir = Path(log_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cloak")

    with _LOG_LOCK:
        logger.setLevel(level)
        logger.propagate = False
        if _configured_dir == target_dir and _file_handler is not None:
            return logger

        if _file_handler is not None:
            logger.removeHandler(_file_handler)
            with suppress(OSError):
                _file_handler.close()
            _file_handler = None

        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(threadName)s %(name)s: %(message)s")
        handler = RotatingFileHandler(
            target_dir / "cloak.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        _file_handler = handler
        _configured_dir = target_dir
        return logger


def write_crash_report(
    context: str,
    exc: BaseException,
    log_dir: Path | str = LOG_DIR,
) -> Path:
    """Write a timestamped crash log file with traceback and environment info."""
    target_dir = Path(log_dir)
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    now = datetime.now()
    lines = [
        f"Timestamp: {now.isoformat()}",
        f"Context: {context}",
        f"Python: {sys.version}",
        f"Platform: {sys.platform}",
        f"Exception: {type(exc).__name__}: {exc}",
        "",
        "Traceback:",
        tb,
    ]
    payload = "\n".join(lines)

    with _CRASH_LOCK:
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = now.strftime("%Y%m%d_%H%M%S_%f")
        crash_path = target_dir / f"crash_{stamp}.log"
        counter = 1
        while crash_path.exists():
            crash_path = target_dir / f"crash_{stamp}_{counter}.log"
            counter += 1
        crash_path.write_text(payload, encoding="utf-8")

    logging.getLogger("cloak").error(
        "Crash report written to %s (%s: %s)", crash_path, type(exc).__name__, exc
    )
    return crash_path


def install_crash_hooks(log_dir: Path | str = LOG_DIR) -> logging.Logger:
    """Install sys, threading, and native faulthandler crash hooks idempotently."""
    global _hooks_installed, _fault_file, _orig_sys_excepthook, _orig_thread_excepthook
    logger = setup_logging(log_dir)
    target_dir = Path(log_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    with _LOG_LOCK:
        if _hooks_installed:
            return logger

        if _fault_file is None:
            # Kept open for process lifetime so faulthandler can flush on native crashes.
            _fault_file = open(target_dir / "fatal_native.log", "a", encoding="utf-8")  # noqa: SIM115
            faulthandler.enable(file=_fault_file, all_threads=True)

        _orig_sys_excepthook = sys.excepthook
        _orig_thread_excepthook = threading.excepthook

        def _sys_hook(
            exc_type: type[BaseException],
            exc_val: BaseException,
            exc_tb: TracebackType | None,
        ) -> None:
            if issubclass(exc_type, KeyboardInterrupt):
                if _orig_sys_excepthook is not None:
                    _orig_sys_excepthook(exc_type, exc_val, exc_tb)
                else:
                    sys.__excepthook__(exc_type, exc_val, exc_tb)
                return
            write_crash_report("sys.excepthook", exc_val, target_dir)
            if _orig_sys_excepthook is not None:
                _orig_sys_excepthook(exc_type, exc_val, exc_tb)
            else:
                sys.__excepthook__(exc_type, exc_val, exc_tb)

        def _thread_hook(args: threading.ExceptHookArgs) -> None:
            if issubclass(args.exc_type, SystemExit):
                return
            exc_val = (
                args.exc_value
                if args.exc_value is not None
                else RuntimeError("Unknown thread error")
            )
            tname = args.thread.name if args.thread is not None else "unknown"
            write_crash_report(f"threading.excepthook ({tname})", exc_val, target_dir)

        sys.excepthook = _sys_hook
        threading.excepthook = _thread_hook
        _hooks_installed = True

    logger.info(
        "Logging and crash hooks initialized (Python %s on %s)",
        sys.version.split()[0],
        sys.platform,
    )
    return logger


def uninstall_crash_hooks() -> None:
    """Restore original exception hooks, disable faulthandler, and close native fault log."""
    global _hooks_installed, _fault_file, _orig_sys_excepthook, _orig_thread_excepthook
    with _LOG_LOCK:
        if _orig_sys_excepthook is not None:
            sys.excepthook = _orig_sys_excepthook
            _orig_sys_excepthook = None
        if _orig_thread_excepthook is not None:
            threading.excepthook = _orig_thread_excepthook
            _orig_thread_excepthook = None
        if _fault_file is not None:
            with suppress(Exception):
                faulthandler.disable()
            with suppress(OSError):
                _fault_file.close()
            _fault_file = None
        _hooks_installed = False
