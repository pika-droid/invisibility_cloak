"""Invisibility Cloak Studio package."""
from __future__ import annotations

from collections.abc import Sequence
import sys

from invisibility_cloak import cli as _cli
from invisibility_cloak.core import (
    CORAL,
    DARK,
    DEFAULT_KEY,
    MASK,
    MINT,
    PRESETS,
    WHITE,
    WINDOW,
    AlphaSmoother,
    BackgroundCapture,
    ColorKey,
    FpsMeter,
    camera_help,
    chip,
    cloth_alpha,
    composite,
    key_from_bgr_patch,
    load_background,
    make_export_path,
    open_camera,
    save_background,
    self_test,
    visible,
)

__version__ = "0.2.0"


def run(argv: Sequence[str] | None = None) -> int:
    """Delegate CLI execution while preserving module-level test patch targets."""
    return _cli.run(argv, core=sys.modules[__name__])


def main() -> int:
    """Entry point for console script."""
    return run()


__all__ = [
    "CORAL",
    "DARK",
    "DEFAULT_KEY",
    "MASK",
    "MINT",
    "PRESETS",
    "WHITE",
    "WINDOW",
    "AlphaSmoother",
    "BackgroundCapture",
    "ColorKey",
    "FpsMeter",
    "__version__",
    "camera_help",
    "chip",
    "cloth_alpha",
    "composite",
    "key_from_bgr_patch",
    "load_background",
    "main",
    "make_export_path",
    "open_camera",
    "run",
    "save_background",
    "self_test",
    "visible",
]
