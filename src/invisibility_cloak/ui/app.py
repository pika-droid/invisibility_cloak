"""Tkinter Studio desktop window managing capture thread and UI widgets."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import logging
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from invisibility_cloak import core as core_mod
from invisibility_cloak import effects as fx
from invisibility_cloak import logging_utils
from invisibility_cloak.config import BackgroundMode, DetectionMode
from invisibility_cloak.core import F32Array, FpsMeter, U8Array
from invisibility_cloak.ui.controller import (
    BACKGROUND_MODES,
    DETECTION_MODES,
    EFFECT_MODES,
    StudioController,
)

_LOGGER = logging.getLogger("cloak.ui")


class StudioApp:
    """Tkinter Studio desktop window managing capture thread and UI widgets."""

    def __init__(self, core: Any, args: Any, camera: cv2.VideoCapture) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        from PIL import Image, ImageTk

        self._tk = tk
        self._ttk = ttk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self._Image = Image
        self._ImageTk = ImageTk

        self.core = core
        self.args = args
        self.camera = camera
        self.ctrl = StudioController(core, args)
        if self.ctrl.capture.background is None:
            self.ctrl.start_recapture(time.perf_counter())

        self.root = tk.Tk()
        self.root.title("Invisibility Cloak Studio")
        self.root.geometry("1220x820")
        self.root.configure(bg="#14171c")
        self.root.report_callback_exception = self._report_tk_exception

        self.stop_event = threading.Event()
        self.frame_lock = threading.Lock()
        self.latest: dict[str, Any] = {
            "raw": None,
            "output": None,
            "alpha": None,
            "fps": 0.0,
            "error": None,
            "seq": 0,
        }
        self._last_rendered_seq = -1
        self.display_state: dict[str, Any] = {
            "photo": None,
            "render_w": 1,
            "render_h": 1,
            "split": False,
        }

        self._build_top_bar()
        self._build_action_bar()
        self._build_toggles()
        self._build_sliders()
        self._build_canvas_and_status()

        self.worker = threading.Thread(target=self._capture_loop, daemon=True)
        self.worker.start()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(15, self._ui_tick)

    def _build_top_bar(self) -> None:
        ttk = self._ttk
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill=self._tk.X)

        ttk.Label(top, text="Detection:").pack(side=self._tk.LEFT, padx=(0, 4))
        self.det_var = self._tk.StringVar(value=self.ctrl.detection_mode)
        det_cb = ttk.Combobox(
            top, textvariable=self.det_var, values=DETECTION_MODES, state="readonly", width=28
        )
        det_cb.pack(side=self._tk.LEFT, padx=(0, 10))

        ttk.Label(top, text="Background:").pack(side=self._tk.LEFT, padx=(0, 4))
        self.bg_var = self._tk.StringVar(value=self.ctrl.background_mode)
        bg_cb = ttk.Combobox(
            top, textvariable=self.bg_var, values=BACKGROUND_MODES, state="readonly", width=28
        )
        bg_cb.pack(side=self._tk.LEFT, padx=(0, 10))

        ttk.Label(top, text="Effect:").pack(side=self._tk.LEFT, padx=(0, 4))
        self.eff_var = self._tk.StringVar(value=self.ctrl.effect_mode)
        eff_cb = ttk.Combobox(
            top, textvariable=self.eff_var, values=EFFECT_MODES, state="readonly", width=20
        )
        eff_cb.pack(side=self._tk.LEFT, padx=(0, 10))

        self.prompt_frame = ttk.Frame(top)
        ttk.Label(self.prompt_frame, text="Prompt:").pack(side=self._tk.LEFT, padx=(0, 4))
        self.prompt_var = self._tk.StringVar(value=self.ctrl.text_prompt)
        ttk.Entry(self.prompt_frame, textvariable=self.prompt_var, width=16).pack(
            side=self._tk.LEFT, padx=(0, 4)
        )
        ttk.Button(self.prompt_frame, text="Apply", command=self._apply_prompt).pack(
            side=self._tk.LEFT
        )
        if self.ctrl.detection_mode == DetectionMode.ML_YOLOWORLD.label:
            self.prompt_frame.pack(side=self._tk.LEFT, padx=(4, 0))

        det_cb.bind("<<ComboboxSelected>>", self._on_det_change)
        bg_cb.bind("<<ComboboxSelected>>", self._on_bg_change)
        eff_cb.bind(
            "<<ComboboxSelected>>",
            lambda _e: self.ctrl.set_effect_mode(self.eff_var.get()),
        )

    def _build_action_bar(self) -> None:
        ttk = self._ttk
        actions = ttk.Frame(self.root, padding=(6, 2))
        actions.pack(fill=self._tk.X)
        ttk.Button(
            actions, text="Capture BG", command=lambda: self.ctrl.start_recapture()
        ).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(actions, text="Skip", command=self._skip_cmd).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(
            actions, text="Load Portal/BG", command=self._pick_portal
        ).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(actions, text="Save BG", command=self._save_bg_cmd).pack(
            side=self._tk.LEFT, padx=2
        )
        ttk.Button(actions, text="Snapshot", command=self._snapshot_cmd).pack(
            side=self._tk.LEFT, padx=2
        )
        self.rec_btn = ttk.Button(actions, text="Record", command=self._record_cmd)
        self.rec_btn.pack(side=self._tk.LEFT, padx=2)
        ttk.Button(
            actions, text="Save Config", command=self.ctrl.save_current_config
        ).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(
            actions, text="Reset Color", command=self._reset_color_cmd
        ).pack(side=self._tk.LEFT, padx=2)

    def _build_toggles(self) -> None:
        toggles = self._ttk.Frame(self.root, padding=(6, 2))
        toggles.pack(fill=self._tk.X)
        specs = (
            ("Shadow Boost", "shadow_boost"),
            ("Spill Suppress", "spill_suppression"),
            ("Exposure Match", "exposure_match"),
            ("Single Cloak", "single_cloak"),
            ("BG Diff Gate", "bg_diff_gate"),
            ("Skin Guard", "skin_guard"),
            ("Hand Gestures", "hand_gestures"),
            ("Show Mask", "show_mask"),
        )
        for label, attr in specs:
            var = self._tk.BooleanVar(value=bool(getattr(self.ctrl, attr)))

            def _on_toggle(a: str = attr, v: Any = var) -> None:
                self.ctrl.set_toggle(a, bool(v.get()))

            self._ttk.Checkbutton(
                toggles,
                text=label,
                variable=var,
                command=_on_toggle,
            ).pack(side=self._tk.LEFT, padx=4)

    def _build_sliders(self) -> None:
        sliders = self._ttk.Frame(self.root, padding=(6, 2))
        sliders.pack(fill=self._tk.X)
        self.min_s_var = self._tk.IntVar(value=self.ctrl.min_sat)
        self.min_v_var = self._tk.IntVar(value=self.ctrl.min_val)
        self.depth_var = self._tk.DoubleVar(value=self.ctrl.depth_cutoff)
        self.ghost_var = self._tk.DoubleVar(value=self.ctrl.ghost_opacity)
        specs = (
            (
                "Min S",
                self.min_s_var,
                0,
                255,
                lambda v: self.ctrl.set_threshold("min_sat", int(float(v))),
            ),
            (
                "Min V",
                self.min_v_var,
                0,
                255,
                lambda v: self.ctrl.set_threshold("min_val", int(float(v))),
            ),
            (
                "Depth Cutoff",
                self.depth_var,
                0.1,
                1.0,
                lambda v: self.ctrl.set_depth_cutoff(float(v)),
            ),
            (
                "Ghost Opacity",
                self.ghost_var,
                0.1,
                1.0,
                lambda v: self.ctrl.set_ghost_opacity(float(v)),
            ),
        )
        for label, var, lo, hi, setter in specs:
            self._ttk.Label(sliders, text=label).pack(side=self._tk.LEFT, padx=(6, 2))

            def _on_slide(_v: str, s: Callable[[Any], None] = setter, vr: Any = var) -> None:
                s(vr.get())

            self._ttk.Scale(
                sliders,
                from_=lo,
                to=hi,
                variable=var,
                command=_on_slide,
                length=110,
            ).pack(side=self._tk.LEFT, padx=(0, 8))

    def _build_canvas_and_status(self) -> None:
        self.canvas = self._tk.Label(self.root, bg="#0d0f13")
        self.canvas.pack(fill=self._tk.BOTH, expand=True, padx=6, pady=4)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        self.status_var = self._tk.StringVar(value=f"Device: {self.ctrl.ml_registry.device_label}")
        self._ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief=self._tk.SUNKEN,
            anchor=self._tk.W,
            padding=(6, 3),
        ).pack(fill=self._tk.X, side=self._tk.BOTTOM)

    def _apply_prompt(self) -> None:
        self.ctrl.set_text_prompt(self.prompt_var.get())

    def _on_det_change(self, _e: Any = None) -> None:
        mode = self.det_var.get()
        self.ctrl.set_detection_mode(mode)
        if mode == DetectionMode.ML_YOLOWORLD.label:
            self.prompt_frame.pack(side=self._tk.LEFT, padx=(4, 0))
        else:
            self.prompt_frame.pack_forget()
        self.min_s_var.set(self.ctrl.min_sat)
        self.min_v_var.set(self.ctrl.min_val)

    def _on_bg_change(self, _e: Any = None) -> None:
        mode = self.bg_var.get()
        if (
            mode == BackgroundMode.CUSTOM_PORTAL.label
            and self.ctrl.portal is None
            and not self._pick_portal()
        ):
            self.bg_var.set(self.ctrl.background_mode)
            return
        self.ctrl.set_background_mode(mode)

    def _pick_portal(self) -> bool:
        path = self._filedialog.askopenfilename(
            title="Select Portal Image or Video",
            filetypes=[
                ("Media", "*.png *.jpg *.jpeg *.bmp *.webp *.mp4 *.mov *.avi *.mkv"),
                ("All", "*.*"),
            ],
        )
        if not path:
            return False
        try:
            self.ctrl.set_portal_path(path)
            self.bg_var.set(self.ctrl.background_mode)
            return True
        except Exception as exc:
            self._messagebox.showerror("Portal Error", str(exc))
            return False

    def _save_bg_cmd(self) -> None:
        bg = self.ctrl.capture.background
        if bg is None:
            self.ctrl.set_notice("NO BACKGROUND TO SAVE", 2.0)
            return
        path = self._filedialog.asksaveasfilename(
            defaultextension=".png", filetypes=[("PNG", "*.png")]
        )
        if path:
            self.core.save_background(path, bg)
            self.ctrl.set_notice(f"SAVED BG: {Path(path).name}", 2.0)

    def _snapshot_cmd(self) -> None:
        with self.frame_lock:
            out = None if self.latest["output"] is None else self.latest["output"].copy()
        self.ctrl.save_snapshot(out)

    def _record_cmd(self) -> None:
        with self.frame_lock:
            raw = self.latest["raw"]
        if raw is None:
            return
        recording = self.ctrl.toggle_recording(raw.shape[1], raw.shape[0])
        self.rec_btn.config(text="Stop Rec" if recording else "Record")

    def _skip_cmd(self) -> None:
        with self.frame_lock:
            raw = None if self.latest["raw"] is None else self.latest["raw"].copy()
        self.ctrl.skip_countdown(raw)

    def _reset_color_cmd(self) -> None:
        self.ctrl.reset_color()
        self.det_var.set(self.ctrl.detection_mode)
        self.min_s_var.set(self.ctrl.min_sat)
        self.min_v_var.set(self.ctrl.min_val)

    def _map_canvas_to_frame(
        self,
        event_x: int,
        event_y: int,
        frame_shape: tuple[int, ...],
    ) -> tuple[int, int] | None:
        rh, rw = frame_shape[:2]
        lw = max(1, int(self.canvas.winfo_width()))
        lh = max(1, int(self.canvas.winfo_height()))
        rw_disp = int(self.display_state["render_w"])
        rh_disp = int(self.display_state["render_h"])
        x_rel = event_x - max(0, (lw - rw_disp) // 2)
        y_rel = event_y - max(0, (lh - rh_disp) // 2)
        if x_rel < 0 or y_rel < 0 or x_rel >= rw_disp or y_rel >= rh_disp:
            return None
        eff_w = rw_disp // 2 if self.display_state["split"] else rw_disp
        if x_rel >= eff_w:
            x_rel -= eff_w
        return int(x_rel * rw / max(1, eff_w)), int(y_rel * rh / max(1, rh_disp))

    def _on_canvas_click(self, event: Any) -> None:
        with self.frame_lock:
            raw = None if self.latest["raw"] is None else self.latest["raw"].copy()
        if raw is None:
            return
        coords = self._map_canvas_to_frame(event.x, event.y, raw.shape)
        if coords is None:
            return
        self.ctrl.handle_click(raw, coords[0], coords[1])
        self.min_s_var.set(self.ctrl.min_sat)
        self.min_v_var.set(self.ctrl.min_val)
        self.det_var.set(self.ctrl.detection_mode)

    def _capture_loop(self) -> None:
        meter = FpsMeter()
        try:
            while not self.stop_event.is_set():
                ok, original = self.camera.read()
                if not ok or original is None:
                    raise RuntimeError(self.core.camera_help(self.args.camera))
                original_u8 = fx.fit_hd(np.asarray(original, dtype=np.uint8))
                frame = (
                    original_u8
                    if self.args.no_mirror
                    else cv2.flip(original_u8, 1).astype(np.uint8, copy=False)
                )
                now = time.perf_counter()
                output, alpha = self.ctrl.process_frame(frame, now)
                self.ctrl.consume_pending_actions(output, frame.shape, now=now)

                fps = meter.tick(now)
                with self.frame_lock:
                    self.latest["raw"] = frame
                    self.latest["output"] = output
                    self.latest["alpha"] = alpha
                    self.latest["fps"] = fps
                    self.latest["seq"] = int(self.latest["seq"]) + 1
        except Exception as exc:
            logging_utils.write_crash_report("StudioApp._capture_loop", exc)
            with self.frame_lock:
                self.latest["error"] = str(exc)
        finally:
            with suppress(Exception):
                self.camera.release()

    def _report_tk_exception(self, _exc_type: Any, exc_value: BaseException, _exc_tb: Any) -> None:
        logging_utils.write_crash_report("Tkinter callback", exc_value)
        _LOGGER.exception("Unhandled Tkinter callback error", exc_info=exc_value)

    def _render_frame_to_canvas(
        self,
        out: U8Array,
        alpha: F32Array | None,
        status: dict[str, Any],
        now: float,
    ) -> None:
        if status["capture_active"]:
            self.core.chip(out, self.ctrl.capture.message(now), 20, out.shape[0] // 2)
        elif now < status["notice_until"] and status["notice_text"]:
            self.core.chip(out, status["notice_text"], 20, 20)

        split = bool(status["show_mask"] and alpha is not None)
        if split and alpha is not None:
            mask_u8 = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
            mask_bgr = cv2.cvtColor(mask_u8, cv2.COLOR_GRAY2BGR)
            view = np.hstack([out, mask_bgr])
        else:
            view = out

        cw = max(160, int(self.canvas.winfo_width()))
        ch = max(120, int(self.canvas.winfo_height()))
        vh, vw = view.shape[:2]
        scale = min(cw / vw, ch / vh)
        nw, nh = max(1, int(vw * scale)), max(1, int(vh * scale))
        resized = cv2.resize(view, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = self._ImageTk.PhotoImage(self._Image.fromarray(rgb))
        self.display_state.update({"photo": photo, "render_w": nw, "render_h": nh, "split": split})
        self.canvas.configure(image=photo)

    def _ui_tick(self) -> None:
        if self.stop_event.is_set():
            return
        with self.frame_lock:
            err = self.latest["error"]
            seq = int(self.latest["seq"])
            has_new = seq != self._last_rendered_seq and self.latest["output"] is not None
            out = self.latest["output"].copy() if has_new else None
            raw_alpha = self.latest["alpha"]
            alpha = raw_alpha.copy() if (has_new and raw_alpha is not None) else None
            fps = float(self.latest["fps"])

        if err:
            self._messagebox.showerror("Camera Error", err)
            self._on_close()
            return

        status = self.ctrl.get_status_snapshot()
        if has_new and out is not None:
            self._last_rendered_seq = seq
            self._render_frame_to_canvas(out, alpha, status, time.perf_counter())

        rec_label = "Stop Rec" if status["recording"] else "Record"
        if str(self.rec_btn.cget("text")) != rec_label:
            self.rec_btn.config(text=rec_label)

        parts = [
            f"{fps:04.1f} FPS",
            f"Device: {status['device_label']}",
            f"Mode: {status['detection_mode']}",
        ]
        if status["ml_status"]:
            parts.append(status["ml_status"])
        if status["shift_warning"]:
            parts.append(f"WARN: {status['shift_warning']}")
        if status["recording"] and status["rec_name"]:
            parts.append(f"REC: {status['rec_name']}")
        self.status_var.set("  |  ".join(parts))
        self.root.after(15, self._ui_tick)

    def _on_close(self) -> None:
        self.stop_event.set()
        self.worker.join(timeout=1.5)
        self.ctrl.close()
        self.root.destroy()

    def run(self) -> int:
        self.root.mainloop()
        return 0


def launch_studio(core: Any = core_mod, args: Any = None) -> int:
    """Launch the Tkinter Studio desktop application."""
    camera = core.open_camera(args.camera, args.width, args.height)
    return StudioApp(core, args, camera).run()
