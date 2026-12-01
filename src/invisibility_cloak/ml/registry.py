"""ML model registry, device detection, and atomic weight caching."""
from __future__ import annotations

from collections.abc import Callable
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any
import urllib.request

# transformers 5.x parallel safetensors materialization triggers a Windows access violation on Python 3.15.
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from invisibility_cloak import logging_utils

_LOGGER = logging.getLogger("cloak.ml")

CACHE_DIR = Path.home() / ".cache" / "invisibility_cloak"
SELFIE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)


def _ensure_cached_file(filename: str, url: str) -> str:
    """Atomically download ``url`` into ``CACHE_DIR / filename`` if not already present."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / filename
    if target.exists() and target.stat().st_size > 0:
        return str(target)

    tmp_path = CACHE_DIR / f".{filename}.{os.getpid()}.tmp"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp, open(tmp_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty weight file from {url}")
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return str(target)


def resolve_weight_path(filename: str) -> str:
    """Resolve a ``.pt`` weight file from CWD, repo root, or ``CACHE_DIR``."""
    candidate = Path(filename)
    if candidate.is_absolute():
        return str(candidate)
    cwd_path = Path.cwd() / candidate
    if cwd_path.exists():
        return str(cwd_path)
    repo_root_path = Path(__file__).resolve().parents[3] / candidate
    if repo_root_path.exists():
        return str(repo_root_path)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return str(CACHE_DIR / candidate)


def get_device_info() -> tuple[str, str]:
    """Return (device_str, human_label) without requiring torch at module import."""
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return "cuda", f"CUDA ({name})"
    except Exception:
        pass
    return "cpu", "CPU"


class MLRegistry:
    """Thread-safe lazy loader & cache for all ML models."""

    def __init__(
        self,
        retry_cooldown: float = 5.0,
        log_dir: Path | str | None = None,
        crash_reporter: Callable[[str, BaseException], Any] | None = None,
    ) -> None:
        self.device, self.device_label = get_device_info()
        self.retry_cooldown = float(retry_cooldown)
        self._log_dir = Path(log_dir) if log_dir is not None else None
        self._crash_reporter = crash_reporter
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self._loading: set[str] = set()
        self._errors: dict[str, tuple[str, float]] = {}
        self.status_text = ""

    def _report_crash(self, context: str, exc: BaseException) -> None:
        if self._crash_reporter is not None:
            self._crash_reporter(context, exc)
            return
        if self._log_dir is not None:
            logging_utils.write_crash_report(context, exc, log_dir=self._log_dir)
            return
        logging_utils.write_crash_report(context, exc)

    def get_error(self, key: str) -> str | None:
        with self._lock:
            entry = self._errors.get(key)
            return entry[0] if entry else None

    def clear_error(self, key: str) -> None:
        with self._lock:
            self._errors.pop(key, None)

    def is_loading(self, key: str) -> bool:
        with self._lock:
            return key in self._loading

    def get_or_load(
        self,
        key: str,
        factory: Callable[[str], Any],
        label: str | None = None,
    ) -> Any:
        """Load and cache model on the calling thread (avoids cross-thread CUDA/PyTorch faults)."""
        now = time.perf_counter()
        with self._lock:
            if key in self._models:
                return self._models[key]
            err = self._errors.get(key)
            if err is not None and (now - err[1]) < self.retry_cooldown:
                return None
            self._errors.pop(key, None)
            self.status_text = f"Loading {label or key} on {self.device.upper()}..."

        t0 = time.perf_counter()
        _LOGGER.info("Loading %s on %s", label or key, self.device)
        try:
            model = factory(self.device)
            elapsed = time.perf_counter() - t0
            _LOGGER.info("Loaded %s on %s in %.2fs", label or key, self.device, elapsed)
            with self._lock:
                self._models[key] = model
                self._errors.pop(key, None)
                self.status_text = f"{label or key} ready on {self.device.upper()}"
            return model
        except Exception as exc:
            self._report_crash(f"MLRegistry.load({label or key})", exc)
            with self._lock:
                self._errors[key] = (str(exc), time.perf_counter())
                self.status_text = f"{label or key} error: {exc}"
            return None

    def get_or_load_async(
        self,
        key: str,
        factory: Callable[[str], Any],
        label: str | None = None,
    ) -> Any:
        """Return loaded model or None while loading asynchronously in a daemon thread."""
        now = time.perf_counter()
        with self._lock:
            if key in self._models:
                return self._models[key]
            if key in self._loading:
                return None
            err = self._errors.get(key)
            if err is not None and (now - err[1]) < self.retry_cooldown:
                return None
            self._errors.pop(key, None)
            self._loading.add(key)
            self.status_text = f"Loading {label or key} on {self.device.upper()}..."

        def _worker() -> None:
            t0 = time.perf_counter()
            _LOGGER.info("Loading %s on %s", label or key, self.device)
            try:
                model = factory(self.device)
                elapsed = time.perf_counter() - t0
                _LOGGER.info("Loaded %s on %s in %.2fs", label or key, self.device, elapsed)
                with self._lock:
                    self._models[key] = model
                    self._errors.pop(key, None)
                    self.status_text = f"{label or key} ready on {self.device.upper()}"
            except Exception as exc:
                self._report_crash(f"MLRegistry.load({label or key})", exc)
                with self._lock:
                    self._errors[key] = (str(exc), time.perf_counter())
                    self.status_text = f"{label or key} error: {exc}"
            finally:
                with self._lock:
                    self._loading.discard(key)

        threading.Thread(target=_worker, daemon=True).start()
        return None

    def close_all(self) -> None:
        """Release any closeable models held in the registry."""
        with self._lock:
            models = list(self._models.values())
            self._models.clear()
        for model in models:
            close_fn = getattr(model, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
