"""Lazy-loaded GPU ML backends for Invisibility Cloak Studio."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from invisibility_cloak.ml.gestures import GestureController
from invisibility_cloak.ml.inpaint import LamaInpainter
from invisibility_cloak.ml.registry import (
    CACHE_DIR,
    HAND_MODEL_URL,
    SELFIE_MODEL_URL,
    MLRegistry,
    _ensure_cached_file,
    get_device_info,
    resolve_weight_path,
)
from invisibility_cloak.ml.segmenters import (
    ClothingSegmenter,
    DepthGatedDetector,
    PersonSegmenter,
    SAMClickSegmenter,
    TextPromptSegmenter,
)


def preload_all_models(progress: Callable[[str], Any] = print) -> None:
    """Pre-download and verify all ML model weights into the local cache."""
    device, label = get_device_info()
    progress(f"Preloading ML models for {label}...")
    loaders: tuple[tuple[str, Callable[[], Any]], ...] = (
        ("SAM 2 Tiny", lambda: SAMClickSegmenter(device)),
        ("YOLO-World", lambda: TextPromptSegmenter(device)),
        ("MediaPipe Person", PersonSegmenter),
        ("MediaPipe Hands", lambda: GestureController()._ensure_hands()),
        ("SegFormer Clothes", lambda: ClothingSegmenter(device)),
        ("Depth Anything V2", lambda: DepthGatedDetector(device)),
        ("LaMa Inpaint", lambda: LamaInpainter(device)),
    )
    for name, fn in loaders:
        progress(f"  -> {name}...")
        obj = fn()
        close_fn = getattr(obj, "close", None)
        if callable(close_fn):
            close_fn()
    progress("All ML models cached and ready.")


__all__ = [
    "CACHE_DIR",
    "HAND_MODEL_URL",
    "SELFIE_MODEL_URL",
    "ClothingSegmenter",
    "DepthGatedDetector",
    "GestureController",
    "LamaInpainter",
    "MLRegistry",
    "PersonSegmenter",
    "SAMClickSegmenter",
    "TextPromptSegmenter",
    "_ensure_cached_file",
    "get_device_info",
    "preload_all_models",
    "resolve_weight_path",
]
