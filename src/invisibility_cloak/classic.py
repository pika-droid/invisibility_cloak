"""Classic OpenCV HighGUI loop for Invisibility Cloak."""
from __future__ import annotations

from contextlib import suppress
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from invisibility_cloak import core as core_mod
from invisibility_cloak import effects as fx


def _attach_mouse(window: str, callback: Any) -> None:
    with suppress(cv2.error):
        cv2.setMouseCallback(window, callback)


def _attach_trackbars(window: str, key: core_mod.ColorKey) -> None:
    try:
        cv2.createTrackbar("Min S", window, key.min_sat, 255, lambda _: None)
        cv2.createTrackbar("Min V", window, key.min_val, 255, lambda _: None)
    except cv2.error:
        pass


def _read_trackbars(window: str, key: core_mod.ColorKey) -> core_mod.ColorKey:
    try:
        min_sat = cv2.getTrackbarPos("Min S", window)
        min_val = cv2.getTrackbarPos("Min V", window)
        if min_sat >= 0 and min_val >= 0:
            return key.with_thresholds(min_sat=min_sat, min_val=min_val)
    except cv2.error:
        pass
    return key


def run_classic(args: Any, core: Any = core_mod) -> int:
    """Run the classic OpenCV HighGUI loop with PacedVideoRecorder and exports/ routing."""
    camera: cv2.VideoCapture | None = None
    recorder: fx.PacedVideoRecorder | None = None
    rec_path: Path | None = None
    try:
        loaded_bg = core.load_background(args.load_bg) if args.load_bg else None
        camera = core.open_camera(args.camera, args.width, args.height)
        cv2.namedWindow(core.WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(core.WINDOW, args.width, args.height)

        key_config = core.PRESETS[args.color]
        latest_frame: core_mod.U8Array | None = None
        notice_text = ""
        notice_until = 0.0

        capture = core.BackgroundCapture(args.countdown, args.samples)
        smoother = core.AlphaSmoother()

        def on_mouse(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
            nonlocal key_config, notice_text, notice_until
            if latest_frame is None:
                return
            if event == cv2.EVENT_LBUTTONDOWN:
                h, w = latest_frame.shape[:2]
                patch = latest_frame[max(0, y - 4) : min(h, y + 5), max(0, x - 4) : min(w, x + 5)]
                key_config = core.key_from_bgr_patch(patch)
                smoother.reset()
                notice_text = f"CALIBRATED  S>={key_config.min_sat}  V>={key_config.min_val}"
                notice_until = time.perf_counter() + 2.5
            elif event == cv2.EVENT_RBUTTONDOWN:
                key_config = core.PRESETS[args.color]
                smoother.reset()
                notice_text = f"RESET COLOR ({args.color.upper()})"
                notice_until = time.perf_counter() + 2.0

        _attach_mouse(core.WINDOW, on_mouse)
        show_mask = False
        first_frame = True
        meter = core.FpsMeter()
        print(
            "Automatic setup: step out with the cloth until READY appears. "
            "Then return and hold it up."
        )
        print(
            "Click cloth to calibrate | Right-click: reset | B: recapture | "
            "M: mask | S: snapshot | R: record | Q/Esc: quit"
        )

        while True:
            ok, original = camera.read()
            if not ok or original is None:
                raise RuntimeError(core.camera_help(args.camera))
            original_u8 = fx.fit_hd(np.asarray(original, dtype=np.uint8))
            frame = (
                original_u8
                if args.no_mirror
                else cv2.flip(original_u8, 1).astype(np.uint8, copy=False)
            )
            latest_frame = frame
            now = time.perf_counter()
            if first_frame:
                if loaded_bg is not None and loaded_bg.shape == frame.shape:
                    capture.background = loaded_bg
                else:
                    capture.start(now)
                first_frame = False
            if capture.background is not None and capture.background.shape != frame.shape:
                capture.background = None
                capture.start(now)
            if capture.update(frame, now) and args.save_bg:
                core.save_background(args.save_bg, capture.background)
                notice_text = f"SAVED BG -> {Path(args.save_bg).name}"
                notice_until = now + 2.5

            active_key = _read_trackbars(core.MASK, key_config) if show_mask else key_config
            alpha = core.cloth_alpha(
                frame,
                active_key,
                half_res=not args.no_half_res,
                min_area=args.min_area,
                lab_boost=args.shadow_boost,
            )
            if not args.no_smooth:
                alpha = smoother.update(alpha)

            output = frame.copy()
            if capture.background is not None and not capture.active:
                output = core.composite(frame, capture.background, alpha)
            if recorder is not None:
                recorder.write(output, now)

            fps = meter.tick(now)
            h, w = frame.shape[:2]
            core.chip(output, "INVISIBILITY CLOAK", 20, 20)
            core.chip(output, f"{fps:04.1f} FPS", max(20, w - 145), 20)
            if recorder is not None and rec_path is not None:
                core.chip(output, f"REC  {rec_path.name}", max(20, w - 260), 66, color=core.CORAL)
            core.chip(
                output,
                "CLICK CLOTH: CALIBRATE  /  B: BG  /  M: MASK  /  S: SNAP  /  R: REC  /  Q: EXIT",
                20,
                h - 48,
                scale=0.40,
            )
            if capture.active:
                core.chip(output, capture.message(now), 20, h // 2)
            elif now < notice_until and notice_text:
                core.chip(output, notice_text, 20, 66)
            else:
                core.chip(output, f"READY ({active_key.name.upper()}) / HOLD UP CLOTH", 20, 66)

            if show_mask:
                if core.visible(core.MASK):
                    cv2.imshow(core.MASK, (alpha * 255).astype(np.uint8))
                else:
                    show_mask = False
            cv2.imshow(core.WINDOW, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or not core.visible(core.WINDOW):
                break
            if key in (ord("b"), ord("B")):
                capture.start(time.perf_counter())
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
                if show_mask:
                    cv2.namedWindow(core.MASK, cv2.WINDOW_NORMAL)
                    _attach_trackbars(core.MASK, key_config)
                    cv2.imshow(core.MASK, (alpha * 255).astype(np.uint8))
                elif core.visible(core.MASK):
                    cv2.destroyWindow(core.MASK)
            elif key in (ord("s"), ord("S")):
                snap = core.make_export_path("cloak", "png")
                if cv2.imwrite(str(snap), output):
                    notice_text = f"SAVED {snap.name}"
                    notice_until = time.perf_counter() + 2.5
            elif key in (ord("r"), ord("R")):
                if recorder is None:
                    rec_path = core.make_export_path("cloak", "mp4")
                    recorder = fx.PacedVideoRecorder(rec_path, w, h, fps=fps or 30.0)
                    notice_text = f"RECORDING {rec_path.name}"
                else:
                    recorder.release()
                    saved_name = rec_path.name if rec_path is not None else "video.mp4"
                    recorder = None
                    rec_path = None
                    notice_text = f"SAVED {saved_name}"
                notice_until = time.perf_counter() + 2.5
        return 0
    finally:
        if recorder is not None:
            recorder.release()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()
