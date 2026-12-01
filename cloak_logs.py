"""Centralized rotating file logging, crash reports, and native fault capture."""
from datetime import datetime
import faulthandler
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
import threading
import traceback

LOG_DIR = Path("logs")
_CONFIGURED = False
_FAULT_FILE = None


def setup_logging(log_dir=LOG_DIR, level=logging.INFO):
    """Configure rotating file logging under logs/cloak.log and return the root logger."""
    global _CONFIGURED
    target_dir = Path(log_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("cloak")
    if _CONFIGURED:
        return logger

    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(threadName)s %(name)s: %(message)s")
    handler = RotatingFileHandler(
        target_dir / "cloak.log",
        maxBytes=2 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.setFormatter(fmt)
    logger.addHandler(handler)
    _CONFIGURED = True
    return logger


def write_crash_report(context, exc, log_dir=LOG_DIR):
    """Write a timestamped crash log file with traceback and environment info."""
    target_dir = Path(log_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    crash_path = target_dir / f"crash_{stamp}.log"
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    lines = [
        f"Timestamp: {datetime.now().isoformat()}",
        f"Context: {context}",
        f"Python: {sys.version}",
        f"Platform: {sys.platform}",
        f"Exception: {type(exc).__name__}: {exc}",
        "",
        "Traceback:",
        tb,
    ]
    crash_path.write_text("\n".join(lines), encoding="utf-8")
    logging.getLogger("cloak").error("Crash report written to %s (%s: %s)", crash_path, type(exc).__name__, exc)
    return crash_path


def install_crash_hooks(log_dir=LOG_DIR):
    """Install sys, threading, and native faulthandler crash hooks."""
    global _FAULT_FILE
    logger = setup_logging(log_dir)
    target_dir = Path(log_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    if _FAULT_FILE is None:
        _FAULT_FILE = open(target_dir / "fatal_native.log", "a", encoding="utf-8")
        faulthandler.enable(file=_FAULT_FILE, all_threads=True)

    def _sys_hook(exc_type, exc_val, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_val, exc_tb)
            return
        write_crash_report("sys.excepthook", exc_val, target_dir)
        sys.__excepthook__(exc_type, exc_val, exc_tb)

    def _thread_hook(args):
        if issubclass(args.exc_type, SystemExit):
            return
        write_crash_report(f"threading.excepthook ({args.thread.name})", args.exc_value, target_dir)

    sys.excepthook = _sys_hook
    threading.excepthook = _thread_hook
    logger.info("Logging and crash hooks initialized (Python %s on %s)", sys.version.split()[0], sys.platform)
    return logger
