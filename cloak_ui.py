"""Tkinter Studio UI and testable controller for Invisibility Cloak."""
from datetime import datetime
import logging
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np

import cloak_effects as fx
import cloak_logs
import cloak_ml as ml

_LOGGER = logging.getLogger("cloak.ui")

CONFIG_PATH = Path(".cloak_config.json")

DETECTION_MODES = (
    "Color: Red Felt",
    "Color: Green Screen",
    "Color: Blue Screen",
    "Color: Custom (Click Cloth)",
    "ML: Click Any Cloth (SAM 2)",
    "ML: Text Prompt (YOLO-World)",
    "ML: Person Removal (MediaPipe)",
    "ML: Clothing Only (SegFormer)",
    "ML: Depth-Gated Color",
)

BACKGROUND_MODES = (
    "Empty Room (Countdown)",
    "AI Inpaint (LaMa - No Countdown)",
    "Custom Portal (Image / Video)",
)

EFFECT_MODES = (
    "Invisible (Clean)",
    "Predator Shimmer",
    "Ghost (Translucent)",
    "Edge Glow (Portal)",
)

_COLOR_MODE_MAP = {
    "Color: Red Felt": "red",
    "Color: Green Screen": "green",
    "Color: Blue Screen": "blue",
}


class StudioController:
    """Thread-safe frame-processing state machine independent of Tkinter widgets."""

    def __init__(self, core, args=None, config_path=CONFIG_PATH):
        self.core = core
        self.config_path = Path(config_path)
        self._lock = threading.RLock()

        self.detection_mode = "Color: Red Felt"
        self.background_mode = "Empty Room (Countdown)"
        self.effect_mode = "Invisible (Clean)"
        self.text_prompt = "blanket"

        self.shadow_boost = bool(getattr(args, "shadow_boost", False))
        self.spill_suppression = True
        self.exposure_match = True
        self.single_cloak = False
        self.bg_diff_gate = False
        self.skin_guard = False
        self.hand_gestures = False
        self.show_mask = False

        self.min_area = int(getattr(args, "min_area", 300))
        self.half_res = not bool(getattr(args, "no_half_res", False))
        self.use_smooth = not bool(getattr(args, "no_smooth", False))
        self.depth_cutoff = 0.55
        self.ghost_opacity = 0.70

        color_name = getattr(args, "color", "red")
        if color_name == "green":
            self.detection_mode = "Color: Green Screen"
        elif color_name == "blue":
            self.detection_mode = "Color: Blue Screen"
        self.color_key = core.PRESETS.get(color_name, core.DEFAULT_KEY)
        self.min_sat = self.color_key.min_sat
        self.min_val = self.color_key.min_val

        countdown = float(getattr(args, "countdown", 7.0))
        samples = int(getattr(args, "samples", 20))
        self.capture = core.BackgroundCapture(countdown, samples)
        self.smoother = core.AlphaSmoother()
        self.ml_registry = ml.MLRegistry()
        self.portal = None
        self.recorder = None
        self.rec_path = None

        self.notice_text = ""
        self.notice_until = 0.0
        self.shift_warning = ""
        self._phase = 0.0
        self._gesture_ctrl = None
        self._frame_count = 0
        self._pending_snapshot = False
        self._pending_record_toggle = False
        self._pending_sam_point = None

        self._load_saved_config()
        load_bg_path = getattr(args, "load_bg", None) if args else None
        if load_bg_path:
            self.capture.background = core.load_background(load_bg_path)

    def _load_saved_config(self):
        cfg = fx.load_config(self.config_path)
        if not cfg:
            return
        ck = cfg.get("color_key")
        if isinstance(ck, dict):
            try:
                ranges = tuple(tuple(int(x) for x in r) for r in ck["hue_ranges"])
                self.color_key = self.core.ColorKey(
                    ranges,
                    min_sat=int(ck.get("min_sat", 200)),
                    min_val=int(ck.get("min_val", 25)),
                    name=str(ck.get("name", "custom")),
                    lab_red_boost=bool(ck.get("lab_red_boost", False)),
                )
            except (KeyError, TypeError, ValueError):
                pass
        self.min_sat = int(cfg.get("min_sat", self.color_key.min_sat))
        self.min_val = int(cfg.get("min_val", self.color_key.min_val))
        for attr in (
            "shadow_boost",
            "spill_suppression",
            "exposure_match",
            "single_cloak",
            "bg_diff_gate",
            "skin_guard",
            "hand_gestures",
        ):
            if attr in cfg:
                setattr(self, attr, bool(cfg[attr]))

    def save_current_config(self):
        with self._lock:
            fx.save_config(
                self.config_path,
                {
                    "color_key": self.color_key.with_thresholds(self.min_sat, self.min_val),
                    "min_sat": self.min_sat,
                    "min_val": self.min_val,
                    "shadow_boost": self.shadow_boost,
                    "spill_suppression": self.spill_suppression,
                    "exposure_match": self.exposure_match,
                    "single_cloak": self.single_cloak,
                    "bg_diff_gate": self.bg_diff_gate,
                    "skin_guard": self.skin_guard,
                    "hand_gestures": self.hand_gestures,
                },
            )
            self.set_notice("SAVED CONFIG", 2.5)

    def set_notice(self, text, duration=2.5, now=None):
        t = time.perf_counter() if now is None else float(now)
        with self._lock:
            self.notice_text = text
            self.notice_until = t + duration

    def set_detection_mode(self, mode):
        with self._lock:
            self.detection_mode = mode
            preset_name = _COLOR_MODE_MAP.get(mode)
            if preset_name is not None:
                self.color_key = self.core.PRESETS[preset_name]
                self.min_sat, self.min_val = self.color_key.min_sat, self.color_key.min_val
            self.smoother.reset()
        _LOGGER.info("Detection mode -> %s", mode)
        for key in ("sam2", "yoloworld", "person", "clothes", "depth"):
            self.ml_registry.clear_error(key)

    def set_portal_path(self, path):
        new_portal = fx.PortalSource(path)
        with self._lock:
            if self.portal is not None:
                self.portal.release()
            self.portal = new_portal
            self.background_mode = "Custom Portal (Image / Video)"
            self.set_notice(f"PORTAL: {Path(path).name}", 2.5)

    def handle_click(self, frame, x, y, now=None):
        if frame is None:
            return
        h, w = frame.shape[:2]
        cx = max(0, min(w - 1, int(x)))
        cy = max(0, min(h - 1, int(y)))
        with self._lock:
            if self.detection_mode == "ML: Click Any Cloth (SAM 2)":
                self._pending_sam_point = (cx, cy)
                _LOGGER.info("SAM 2 click point queued at (%d, %d)", cx, cy)
                self.set_notice(f"SAM POINT ({cx}, {cy})", 2.0, now)
                return

            patch = frame[max(0, cy - 4):min(h, cy + 5), max(0, cx - 4):min(w, cx + 5)]
            self.color_key = self.core.key_from_bgr_patch(patch)
            self.min_sat = self.color_key.min_sat
            self.min_val = self.color_key.min_val
            if self.detection_mode.startswith("Color:"):
                self.detection_mode = "Color: Custom (Click Cloth)"
            self.smoother.reset()
            self.set_notice(f"CALIBRATED S>={self.min_sat} V>={self.min_val}", 2.5, now)

    def reset_color(self):
        with self._lock:
            self.color_key = self.core.PRESETS["red"]
            self.min_sat = self.color_key.min_sat
            self.min_val = self.color_key.min_val
            self.detection_mode = "Color: Red Felt"
            self.smoother.reset()
            self.set_notice("RESET COLOR (RED)", 2.0)

    def start_recapture(self, now=None):
        t = time.perf_counter() if now is None else float(now)
        with self._lock:
            self.capture.start(t)

    def skip_countdown(self, frame):
        if frame is None:
            return
        with self._lock:
            self.capture.background = frame.copy()
            self.capture.deadline = None
            self.capture.frames.clear()
            self.set_notice("BACKGROUND CAPTURED", 2.0)

    def save_snapshot(self, frame):
        """Write a PNG snapshot and update notice text; returns saved Path or None."""
        if frame is None:
            return None
        snap = Path(f"cloak_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        if cv2.imwrite(str(snap), frame):
            self.set_notice(f"SAVED {snap.name}", 2.5)
            return snap
        return None

    def toggle_recording(self, width, height):
        with self._lock:
            if self.recorder is None:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = Path(f"cloak_{stamp}.mp4")
                self.recorder = fx.PacedVideoRecorder(path, width, height, fps=30.0)
                self.rec_path = path
                self.set_notice(f"RECORDING {path.name}", 2.5)
                return True
            self.recorder.release()
            name = self.rec_path.name if self.rec_path else "video.mp4"
            self.recorder = None
            self.rec_path = None
            self.set_notice(f"SAVED {name}", 2.5)
            return False

    def consume_pending_actions(self, output, frame_shape):
        """Execute gesture-triggered snapshot or recording toggle."""
        with self._lock:
            snap = self._pending_snapshot
            rec = self._pending_record_toggle
            self._pending_snapshot = False
            self._pending_record_toggle = False
        if snap:
            self.save_snapshot(output)
        if rec:
            self.toggle_recording(frame_shape[1], frame_shape[0])

    def _compute_alpha(self, frame):
        mode = self.detection_mode
        active_key = self.color_key.with_thresholds(self.min_sat, self.min_val)
        if mode.startswith("Color:") or mode == "ML: Depth-Gated Color":
            alpha = self.core.cloth_alpha(
                frame,
                active_key,
                half_res=self.half_res,
                min_area=self.min_area,
                lab_boost=self.shadow_boost,
            )
            if mode != "ML: Depth-Gated Color":
                return alpha
            depth = self.ml_registry.get_or_load("depth", lambda d: ml.DepthGatedDetector(d), "Depth Anything V2")
            return depth.gate_alpha(frame, alpha, self.depth_cutoff) if depth is not None else alpha

        if mode == "ML: Click Any Cloth (SAM 2)":
            seg = self.ml_registry.get_or_load("sam2", lambda d: ml.SAMClickSegmenter(d), "SAM 2")
            if seg is None:
                return np.zeros(frame.shape[:2], dtype=np.float32)
            if self._pending_sam_point is not None:
                px, py = self._pending_sam_point
                self._pending_sam_point = None
                seg.set_point(px, py)
                _LOGGER.info("Applied SAM 2 point (%d, %d)", px, py)
                self.set_notice(f"SAM POINT ({px}, {py})", 2.0)
            out = seg.segment(frame)
            return np.zeros(frame.shape[:2], dtype=np.float32) if out is None else out

        if mode == "ML: Text Prompt (YOLO-World)":
            seg = self.ml_registry.get_or_load("yoloworld", lambda d: ml.TextPromptSegmenter(d), "YOLO-World")
            if seg is None:
                return np.zeros(frame.shape[:2], dtype=np.float32)
            seg.set_prompt(self.text_prompt)
            return seg.segment(frame)

        if mode == "ML: Person Removal (MediaPipe)":
            seg = self.ml_registry.get_or_load("person", lambda _d: ml.PersonSegmenter(), "MediaPipe Person")
            return np.zeros(frame.shape[:2], dtype=np.float32) if seg is None else seg.segment(frame)

        if mode == "ML: Clothing Only (SegFormer)":
            seg = self.ml_registry.get_or_load("clothes", lambda d: ml.ClothingSegmenter(d), "SegFormer Clothes")
            return np.zeros(frame.shape[:2], dtype=np.float32) if seg is None else seg.segment(frame)

        return np.zeros(frame.shape[:2], dtype=np.float32)

    def _resolve_background(self, frame, alpha, now):
        bg_mode = self.background_mode
        if bg_mode == "Custom Portal (Image / Video)" and self.portal is not None:
            h, w = frame.shape[:2]
            return self.portal.read_frame(w, h), True

        if bg_mode == "AI Inpaint (LaMa - No Countdown)":
            lama = self.ml_registry.get_or_load("lama", lambda d: ml.LamaInpainter(d), "LaMa Inpaint")
            return (None, False) if lama is None else (lama.inpaint(frame, alpha), False)

        if self.capture.background is not None and self.capture.background.shape != frame.shape:
            self.capture.background = None
            self.capture.start(now)
        self.capture.update(frame, now)
        if self.capture.background is not None and not self.capture.active:
            return self.capture.background, False
        return None, False

    def _process_gestures(self, frame, now):
        if not self.hand_gestures:
            return
        ctrl = self.ml_registry.get_or_load(
            "gestures", lambda _d: ml.GestureController(), "Hand Gestures"
        )
        if ctrl is None:
            return
        self._gesture_ctrl = ctrl
        try:
            action = ctrl.process(frame, now)
            if action == "recapture":
                self.start_recapture(now)
                self.set_notice("GESTURE: RECAPTURE BG", 2.0, now)
            elif action == "snapshot":
                self.set_notice("GESTURE: SNAPSHOT", 2.0, now)
                self._pending_snapshot = True
            elif action == "record":
                self._pending_record_toggle = True
        except Exception as exc:
            self.hand_gestures = False
            self.set_notice(f"GESTURE ERR: {exc}", 3.0, now)

    def process_frame(self, frame, now=None):
        """Process one camera frame, returning (output_bgr, alpha)."""
        t = time.perf_counter() if now is None else float(now)
        with self._lock:
            self._frame_count += 1
            self._phase += 0.35
            self._process_gestures(frame, t)

            try:
                alpha = self._compute_alpha(frame)
            except Exception as exc:
                cloak_logs.write_crash_report(f"Detection ({self.detection_mode})", exc)
                self.set_notice(f"DETECTION ERR: {exc}", 3.0, t)
                alpha = np.zeros(frame.shape[:2], dtype=np.float32)
            if self.single_cloak:
                alpha = fx.largest_component_mask(alpha, min_area=max(1, self.min_area))
            if self.skin_guard:
                alpha = fx.apply_skin_guard(alpha, frame)

            try:
                bg, is_portal = self._resolve_background(frame, alpha, t)
            except Exception as exc:
                cloak_logs.write_crash_report(f"Background ({self.background_mode})", exc)
                self.set_notice(f"BG ERR: {exc}", 3.0, t)
                bg, is_portal = None, False
            is_empty_room = self.background_mode == "Empty Room (Countdown)"
            if bg is not None and not is_portal and self.bg_diff_gate and is_empty_room:
                alpha = fx.bg_diff_gate(frame, bg, alpha)

            if self.use_smooth:
                alpha = self.smoother.update(alpha)

            self.shift_warning = ""
            output = frame.copy()
            if bg is not None:
                if not is_portal and (self._frame_count % 15) == 0 and is_empty_room:
                    _, _, mag = fx.estimate_camera_shift(frame, bg, alpha)
                    if mag > 4.0:
                        self.shift_warning = f"Camera shifted ({mag:.1f}px) - press Capture BG"
                if not is_portal and self.exposure_match:
                    bg = fx.match_exposure(frame, bg, alpha)
                fg = fx.suppress_spill(frame, alpha) if self.spill_suppression else frame
                output = fx.apply_effect(
                    fg,
                    bg,
                    alpha,
                    self.effect_mode,
                    opacity=self.ghost_opacity,
                    phase=self._phase,
                )

            if self.recorder is not None:
                self.recorder.write(output, t)
            return output, alpha

    def close(self):
        with self._lock:
            if self.recorder is not None:
                self.recorder.release()
                self.recorder = None
                self.rec_path = None
            if self.portal is not None:
                self.portal.release()
                self.portal = None


class StudioApp:
    """Tkinter Studio desktop window managing capture thread and UI widgets."""

    def __init__(self, core, args, camera):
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
        self.latest = {"raw": None, "output": None, "alpha": None, "fps": 0.0, "error": None}
        self.display_state = {"photo": None, "render_w": 1, "render_h": 1, "split": False}

        self._build_top_bar()
        self._build_action_bar()
        self._build_toggles()
        self._build_sliders()
        self._build_canvas_and_status()

        self.worker = threading.Thread(target=self._capture_loop, daemon=True)
        self.worker.start()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(15, self._ui_tick)

    def _build_top_bar(self):
        ttk = self._ttk
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill=self._tk.X)

        ttk.Label(top, text="Detection:").pack(side=self._tk.LEFT, padx=(0, 4))
        self.det_var = self._tk.StringVar(value=self.ctrl.detection_mode)
        det_cb = ttk.Combobox(top, textvariable=self.det_var, values=DETECTION_MODES, state="readonly", width=28)
        det_cb.pack(side=self._tk.LEFT, padx=(0, 10))

        ttk.Label(top, text="Background:").pack(side=self._tk.LEFT, padx=(0, 4))
        self.bg_var = self._tk.StringVar(value=self.ctrl.background_mode)
        bg_cb = ttk.Combobox(top, textvariable=self.bg_var, values=BACKGROUND_MODES, state="readonly", width=28)
        bg_cb.pack(side=self._tk.LEFT, padx=(0, 10))

        ttk.Label(top, text="Effect:").pack(side=self._tk.LEFT, padx=(0, 4))
        self.eff_var = self._tk.StringVar(value=self.ctrl.effect_mode)
        eff_cb = ttk.Combobox(top, textvariable=self.eff_var, values=EFFECT_MODES, state="readonly", width=20)
        eff_cb.pack(side=self._tk.LEFT, padx=(0, 10))

        self.prompt_frame = ttk.Frame(top)
        ttk.Label(self.prompt_frame, text="Prompt:").pack(side=self._tk.LEFT, padx=(0, 4))
        self.prompt_var = self._tk.StringVar(value=self.ctrl.text_prompt)
        ttk.Entry(self.prompt_frame, textvariable=self.prompt_var, width=16).pack(side=self._tk.LEFT, padx=(0, 4))
        ttk.Button(self.prompt_frame, text="Apply", command=self._apply_prompt).pack(side=self._tk.LEFT)

        det_cb.bind("<<ComboboxSelected>>", self._on_det_change)
        bg_cb.bind("<<ComboboxSelected>>", self._on_bg_change)
        eff_cb.bind("<<ComboboxSelected>>", lambda _e: setattr(self.ctrl, "effect_mode", self.eff_var.get()))

    def _build_action_bar(self):
        ttk = self._ttk
        actions = ttk.Frame(self.root, padding=(6, 2))
        actions.pack(fill=self._tk.X)
        ttk.Button(actions, text="Capture BG", command=lambda: self.ctrl.start_recapture()).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(actions, text="Skip", command=self._skip_cmd).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(actions, text="Load Portal/BG", command=self._pick_portal).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(actions, text="Save BG", command=self._save_bg_cmd).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(actions, text="Snapshot", command=self._snapshot_cmd).pack(side=self._tk.LEFT, padx=2)
        self.rec_btn = ttk.Button(actions, text="Record", command=self._record_cmd)
        self.rec_btn.pack(side=self._tk.LEFT, padx=2)
        ttk.Button(actions, text="Save Config", command=self.ctrl.save_current_config).pack(side=self._tk.LEFT, padx=2)
        ttk.Button(actions, text="Reset Color", command=self._reset_color_cmd).pack(side=self._tk.LEFT, padx=2)

    def _build_toggles(self):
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
            var = self._tk.BooleanVar(value=getattr(self.ctrl, attr))
            self._ttk.Checkbutton(
                toggles,
                text=label,
                variable=var,
                command=lambda a=attr, v=var: setattr(self.ctrl, a, v.get()),
            ).pack(side=self._tk.LEFT, padx=4)

    def _build_sliders(self):
        sliders = self._ttk.Frame(self.root, padding=(6, 2))
        sliders.pack(fill=self._tk.X)
        self.min_s_var = self._tk.IntVar(value=self.ctrl.min_sat)
        self.min_v_var = self._tk.IntVar(value=self.ctrl.min_val)
        self.depth_var = self._tk.DoubleVar(value=self.ctrl.depth_cutoff)
        self.ghost_var = self._tk.DoubleVar(value=self.ctrl.ghost_opacity)
        specs = (
            ("Min S", self.min_s_var, 0, 255, lambda v: setattr(self.ctrl, "min_sat", int(float(v)))),
            ("Min V", self.min_v_var, 0, 255, lambda v: setattr(self.ctrl, "min_val", int(float(v)))),
            ("Depth Cutoff", self.depth_var, 0.1, 1.0, lambda v: setattr(self.ctrl, "depth_cutoff", float(v))),
            ("Ghost Opacity", self.ghost_var, 0.1, 1.0, lambda v: setattr(self.ctrl, "ghost_opacity", float(v))),
        )
        for label, var, lo, hi, setter in specs:
            self._ttk.Label(sliders, text=label).pack(side=self._tk.LEFT, padx=(6, 2))
            self._ttk.Scale(
                sliders,
                from_=lo,
                to=hi,
                variable=var,
                command=lambda _v, s=setter, vr=var: s(vr.get()),
                length=110,
            ).pack(side=self._tk.LEFT, padx=(0, 8))

    def _build_canvas_and_status(self):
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

    def _apply_prompt(self):
        self.ctrl.text_prompt = self.prompt_var.get().strip() or "blanket"
        self.ctrl.set_notice(f"PROMPT: {self.ctrl.text_prompt}", 2.0)

    def _on_det_change(self, _e=None):
        mode = self.det_var.get()
        self.ctrl.set_detection_mode(mode)
        if mode == "ML: Text Prompt (YOLO-World)":
            self.prompt_frame.pack(side=self._tk.LEFT, padx=(4, 0))
        else:
            self.prompt_frame.pack_forget()
        self.min_s_var.set(self.ctrl.min_sat)
        self.min_v_var.set(self.ctrl.min_val)

    def _on_bg_change(self, _e=None):
        mode = self.bg_var.get()
        if mode == "Custom Portal (Image / Video)" and self.ctrl.portal is None:
            if not self._pick_portal():
                self.bg_var.set(self.ctrl.background_mode)
                return
        self.ctrl.background_mode = mode

    def _pick_portal(self):
        path = self._filedialog.askopenfilename(
            title="Select Portal Image or Video",
            filetypes=[("Media", "*.png *.jpg *.jpeg *.bmp *.webp *.mp4 *.mov *.avi *.mkv"), ("All", "*.*")],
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

    def _save_bg_cmd(self):
        if self.ctrl.capture.background is None:
            self.ctrl.set_notice("NO BACKGROUND TO SAVE", 2.0)
            return
        path = self._filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png")])
        if path:
            self.core.save_background(path, self.ctrl.capture.background)
            self.ctrl.set_notice(f"SAVED BG: {Path(path).name}", 2.0)

    def _snapshot_cmd(self):
        with self.frame_lock:
            out = None if self.latest["output"] is None else self.latest["output"].copy()
        self.ctrl.save_snapshot(out)

    def _record_cmd(self):
        with self.frame_lock:
            raw = self.latest["raw"]
        if raw is None:
            return
        recording = self.ctrl.toggle_recording(raw.shape[1], raw.shape[0])
        self.rec_btn.config(text="Stop Rec" if recording else "Record")

    def _skip_cmd(self):
        with self.frame_lock:
            raw = None if self.latest["raw"] is None else self.latest["raw"].copy()
        self.ctrl.skip_countdown(raw)

    def _reset_color_cmd(self):
        self.ctrl.reset_color()
        self.det_var.set(self.ctrl.detection_mode)
        self.min_s_var.set(self.ctrl.min_sat)
        self.min_v_var.set(self.ctrl.min_val)

    def _map_canvas_to_frame(self, event_x, event_y, frame_shape):
        rh, rw = frame_shape[:2]
        lw = max(1, self.canvas.winfo_width())
        lh = max(1, self.canvas.winfo_height())
        rw_disp = self.display_state["render_w"]
        rh_disp = self.display_state["render_h"]
        x_rel = event_x - max(0, (lw - rw_disp) // 2)
        y_rel = event_y - max(0, (lh - rh_disp) // 2)
        if x_rel < 0 or y_rel < 0 or x_rel >= rw_disp or y_rel >= rh_disp:
            return None
        eff_w = rw_disp // 2 if self.display_state["split"] else rw_disp
        if x_rel >= eff_w:
            x_rel -= eff_w
        return int(x_rel * rw / max(1, eff_w)), int(y_rel * rh / max(1, rh_disp))

    def _on_canvas_click(self, event):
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

    def _capture_loop(self):
        prev = time.perf_counter()
        fps = 0.0
        try:
            while not self.stop_event.is_set():
                ok, original = self.camera.read()
                if not ok or original is None:
                    raise RuntimeError(self.core.camera_help(self.args.camera))
                original = fx.fit_hd(original)
                frame = original if self.args.no_mirror else cv2.flip(original, 1)
                now = time.perf_counter()
                output, alpha = self.ctrl.process_frame(frame, now)
                self.ctrl.consume_pending_actions(output, frame.shape)

                cur = 1.0 / max(now - prev, 1e-6)
                fps = cur if not fps else 0.9 * fps + 0.1 * cur
                prev = now
                with self.frame_lock:
                    self.latest["raw"] = frame
                    self.latest["output"] = output
                    self.latest["alpha"] = alpha
                    self.latest["fps"] = fps
        except Exception as exc:
            cloak_logs.write_crash_report("StudioApp._capture_loop", exc)
            with self.frame_lock:
                self.latest["error"] = str(exc)

    def _report_tk_exception(self, _exc_type, exc_value, _exc_tb):
        cloak_logs.write_crash_report("Tkinter callback", exc_value)
        _LOGGER.exception("Unhandled Tkinter callback error", exc_info=exc_value)

    def _render_frame_to_canvas(self, out, alpha, now):
        if self.ctrl.capture.active:
            self.core.chip(out, self.ctrl.capture.message(now), 20, out.shape[0] // 2)
        elif now < self.ctrl.notice_until and self.ctrl.notice_text:
            self.core.chip(out, self.ctrl.notice_text, 20, 20)

        split = bool(self.ctrl.show_mask and alpha is not None)
        if split:
            mask_bgr = cv2.cvtColor((np.clip(alpha, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
            view = np.hstack([out, mask_bgr])
        else:
            view = out

        cw = max(160, self.canvas.winfo_width())
        ch = max(120, self.canvas.winfo_height())
        vh, vw = view.shape[:2]
        scale = min(cw / vw, ch / vh)
        nw, nh = max(1, int(vw * scale)), max(1, int(vh * scale))
        resized = cv2.resize(view, (nw, nh), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = self._ImageTk.PhotoImage(self._Image.fromarray(rgb))
        self.display_state.update({"photo": photo, "render_w": nw, "render_h": nh, "split": split})
        self.canvas.configure(image=photo)

    def _ui_tick(self):
        if self.stop_event.is_set():
            return
        with self.frame_lock:
            err = self.latest["error"]
            out = None if self.latest["output"] is None else self.latest["output"].copy()
            alpha = None if self.latest["alpha"] is None else self.latest["alpha"].copy()
            fps = self.latest["fps"]

        if err:
            self._messagebox.showerror("Camera Error", err)
            self._on_close()
            return

        if out is not None:
            self._render_frame_to_canvas(out, alpha, time.perf_counter())

        rec_label = "Stop Rec" if self.ctrl.recorder is not None else "Record"
        if str(self.rec_btn.cget("text")) != rec_label:
            self.rec_btn.config(text=rec_label)

        parts = [f"{fps:04.1f} FPS", f"Device: {self.ctrl.ml_registry.device_label}", f"Mode: {self.ctrl.detection_mode}"]
        if self.ctrl.ml_registry.status_text:
            parts.append(self.ctrl.ml_registry.status_text)
        if self.ctrl.shift_warning:
            parts.append(f"WARN: {self.ctrl.shift_warning}")
        if self.ctrl.recorder is not None and self.ctrl.rec_path is not None:
            parts.append(f"REC: {self.ctrl.rec_path.name}")
        self.status_var.set("  |  ".join(parts))
        self.root.after(15, self._ui_tick)

    def _on_close(self):
        self.stop_event.set()
        self.worker.join(timeout=1.5)
        self.ctrl.close()
        self.camera.release()
        self.root.destroy()

    def run(self):
        self.root.mainloop()
        return 0


def launch_studio(core, args):
    """Launch the Tkinter Studio desktop application."""
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    camera = cv2.VideoCapture(args.camera, backend)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(core.camera_help(args.camera))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, 30)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return StudioApp(core, args, camera).run()
