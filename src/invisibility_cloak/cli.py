"""Command-line entry point for Invisibility Cloak Studio."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
import sys
from typing import Any

import cv2

from invisibility_cloak import classic
from invisibility_cloak import core as core_mod
from invisibility_cloak import logging_utils


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments and record which overrideable flags were explicitly passed."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Live invisibility cloak using a clean background and configurable chroma key."
    )
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--countdown", type=float, default=7, help="seconds to leave the frame")
    parser.add_argument("--samples", type=int, default=20, help="background frames to combine")
    parser.add_argument(
        "--color", choices=sorted(core_mod.PRESETS), default="red", help="cloth color preset"
    )
    parser.add_argument(
        "--min-area", type=int, default=300, help="minimum cloth blob area in pixels"
    )
    parser.add_argument(
        "--shadow-boost", action="store_true", help="boost shadowed red detection via CIELAB"
    )
    parser.add_argument(
        "--no-half-res", action="store_true", help="run mask detection at full resolution"
    )
    parser.add_argument("--no-smooth", action="store_true", help="disable temporal alpha smoothing")
    parser.add_argument(
        "--save-bg", type=str, default=None, help="save captured background image to path"
    )
    parser.add_argument(
        "--load-bg", type=str, default=None, help="load saved background image from path"
    )
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument(
        "--classic", action="store_true", help="launch classic OpenCV HighGUI window"
    )
    parser.add_argument(
        "--download-models", action="store_true", help="pre-download all ML weights and exit"
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(raw_argv)

    if args.width < 160 or args.height < 120:
        parser.error("camera dimensions must be at least 160 x 120")
    if not math.isfinite(args.countdown) or not 0 <= args.countdown <= 60:
        parser.error("countdown must be between 0 and 60 seconds")
    if not 1 <= args.samples <= 60:
        parser.error("samples must be between 1 and 60")
    if args.min_area < 0:
        parser.error("min-area must be non-negative")

    explicit: set[str] = set()
    flag_map = {
        "--color": "color",
        "--min-area": "min_area",
        "--shadow-boost": "shadow_boost",
        "--no-half-res": "no_half_res",
        "--no-smooth": "no_smooth",
    }
    for token in raw_argv:
        flag = token.split("=", 1)[0]
        if flag in flag_map:
            explicit.add(flag_map[flag])
    args.explicit_flags = explicit
    return args


def run(argv: Sequence[str] | None = None, core: Any = core_mod) -> int:
    """Run Invisibility Cloak CLI."""
    args = parse_args(argv)
    try:
        if args.self_test:
            core.self_test()
            return 0
        logging_utils.install_crash_hooks()
        if args.download_models:
            from invisibility_cloak import ml

            ml.preload_all_models()
            return 0
        if not args.classic:
            from invisibility_cloak import ui

            return ui.launch_studio(core, args)
        return classic.run_classic(args, core=core)
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        print(f"Invisibility cloak: {exc}", file=sys.stderr)
        return 1


def main() -> int:
    """Console script entry point."""
    return run()
