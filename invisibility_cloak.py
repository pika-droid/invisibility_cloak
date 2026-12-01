"""Compatibility shim & public API re-exports for Invisibility Cloak Studio."""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import sys

_SRC = Path(__file__).resolve().parent / "src"
_PKG_DIR = _SRC / "invisibility_cloak"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if "__path__" not in globals():
    __path__ = [str(_PKG_DIR)]

from invisibility_cloak import cli as _cli  # noqa: E402
from invisibility_cloak.core import (  # noqa: E402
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


def run(argv: Sequence[str] | None = None) -> int:
    """Delegate CLI execution while preserving module-level test patch targets."""
    return _cli.run(argv, core=sys.modules[__name__])


def main() -> int:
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

if __name__ == "__main__":
    raise SystemExit(run())
