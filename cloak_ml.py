"""Lazy-loaded GPU ML backends for Invisibility Cloak Studio."""
import logging
import os
from pathlib import Path
import threading
import time
import urllib.request

# transformers 5.x parallel safetensors materialization triggers a Windows access violation on Python 3.15.
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import cv2
import numpy as np

import cloak_logs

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


def _ensure_cached_file(filename, url):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / filename
    if not target.exists():
        urllib.request.urlretrieve(url, target)
    return str(target)


def get_device_info():
    """Return (device_str, human_label) without requiring torch at module import."""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return "cuda", f"CUDA ({name})"
    except Exception:
        pass
    return "cpu", "CPU"


def _feather_mask(binary_mask, ksize=5):
    alpha = (binary_mask > 0).astype(np.float32)
    return cv2.GaussianBlur(alpha, (ksize, ksize), 0)


def _prepare_half_res_inputs(processor, frame, device):
    """Resize BGR frame to half-res RGB PIL image and move processor tensors to device."""
    from PIL import Image
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    return {k: v.to(device) for k, v in inputs.items()}, (h, w)


class SAMClickSegmenter:
    """Click-to-track any object/cloth using Ultralytics SAM 2 Tiny."""

    def __init__(self, device="cpu", model_name="sam2_t.pt"):
        from ultralytics import SAM
        self.device = device
        self.model = SAM(model_name)
        try:
            self.model.to(device)
        except Exception:
            pass
        self.point = None
        self.last_box = None

    def set_point(self, x, y):
        self.point = (int(x), int(y))
        self.last_box = None

    def clear(self):
        self.point = None
        self.last_box = None

    def segment(self, frame):
        if self.point is None and self.last_box is None:
            return None
        h, w = frame.shape[:2]
        kwargs = {"verbose": False, "device": self.device}
        if self.last_box is not None:
            kwargs["bboxes"] = [self.last_box]
        else:
            kwargs["points"] = [[self.point[0], self.point[1]]]
            kwargs["labels"] = [1]

        results = self.model(frame, **kwargs)
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            if self.last_box is not None and self.point is not None:
                self.last_box = None
            return np.zeros((h, w), dtype=np.float32)

        mask_tensor = results[0].masks.data[0]
        mask_np = mask_tensor.detach().cpu().numpy() if hasattr(mask_tensor, "detach") else np.asarray(mask_tensor)
        if mask_np.shape != (h, w):
            mask_np = cv2.resize(mask_np.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        binary = (mask_np > 0.5).astype(np.uint8)
        ys, xs = np.where(binary > 0)
        if len(xs) > 0:
            pad = 12
            self.last_box = [
                max(0, int(xs.min()) - pad),
                max(0, int(ys.min()) - pad),
                min(w - 1, int(xs.max()) + pad),
                min(h - 1, int(ys.max()) + pad),
            ]
        elif self.last_box is not None and self.point is not None:
            self.last_box = None
        return _feather_mask(binary, 5)


class TextPromptSegmenter:
    """Text-prompted object segmentation via YOLO-World + GrabCut refinement."""

    def __init__(self, device="cpu", model_name="yolov8s-worldv2.pt"):
        from ultralytics import YOLOWorld
        self.device = device
        self.model = YOLOWorld(model_name)
        try:
            self.model.to(device)
        except Exception:
            pass
        self.prompt = "blanket"
        self.model.set_classes([self.prompt])

    def set_prompt(self, text):
        cleaned = (text or "").strip() or "blanket"
        if cleaned != self.prompt:
            self.prompt = cleaned
            self.model.set_classes([self.prompt])

    def segment(self, frame):
        h, w = frame.shape[:2]
        results = self.model.predict(frame, conf=0.25, verbose=False, device=self.device)
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return np.zeros((h, w), dtype=np.float32)

        out_mask = np.zeros((h, w), dtype=np.uint8)
        if results[0].masks is not None and len(results[0].masks.data) > 0:
            for m in results[0].masks.data:
                m_np = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
                if m_np.shape != (h, w):
                    m_np = cv2.resize(m_np.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
                out_mask = np.maximum(out_mask, (m_np > 0.5).astype(np.uint8))
            return _feather_mask(out_mask, 5)

        # Refine bounding boxes with fast GrabCut at half-res for crisp object mask.
        small = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        small_mask = np.zeros((sh, sw), dtype=np.uint8)
        boxes = results[0].boxes.xyxy.detach().cpu().numpy()
        for x1, y1, x2, y2 in boxes[:3]:
            rx1 = max(1, int(x1 * 0.5))
            ry1 = max(1, int(y1 * 0.5))
            rx2 = min(sw - 2, int(x2 * 0.5))
            ry2 = min(sh - 2, int(y2 * 0.5))
            if rx2 - rx1 < 8 or ry2 - ry1 < 8:
                continue
            gc_mask = np.zeros((sh, sw), dtype=np.uint8)
            bgd = np.zeros((1, 65), dtype=np.float64)
            fgd = np.zeros((1, 65), dtype=np.float64)
            try:
                cv2.grabCut(small, gc_mask, (rx1, ry1, rx2 - rx1, ry2 - ry1), bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
                fg = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), np.uint8(1), np.uint8(0))
                small_mask = np.maximum(small_mask, fg)
            except cv2.error:
                small_mask[ry1:ry2, rx1:rx2] = 1
        out_mask = cv2.resize(small_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return _feather_mask(out_mask > 0.5, 5)


class PersonSegmenter:
    """Cloth-free full-person segmentation using MediaPipe."""

    def __init__(self):
        import mediapipe as mp
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "selfie_segmentation"):
            self._mode = "solutions"
            self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
            return

        from mediapipe.tasks.python import BaseOptions, vision
        model_path = _ensure_cached_file("selfie_segmenter.tflite", SELFIE_MODEL_URL)
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            output_confidence_masks=True,
        )
        self._mode = "tasks"
        self._seg = vision.ImageSegmenter.create_from_options(options)

    def segment(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._mode == "solutions":
            res = self._seg.process(rgb)
            if res.segmentation_mask is None:
                return np.zeros(frame.shape[:2], dtype=np.float32)
            mask = np.clip(res.segmentation_mask.astype(np.float32), 0.0, 1.0)
            return cv2.GaussianBlur(mask, (5, 5), 0)

        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._seg.segment(mp_img)
        if not res.confidence_masks:
            return np.zeros(frame.shape[:2], dtype=np.float32)
        raw = np.squeeze(res.confidence_masks[-1].numpy_view()).astype(np.float32)
        return cv2.GaussianBlur(np.clip(raw, 0.0, 1.0), (5, 5), 0)


class ClothingSegmenter:
    """Part-based clothing segmentation (hides shirt/jacket/pants, keeps head/hands)."""

    CLOTH_LABELS = (4, 5, 6, 7, 8, 17)

    def __init__(self, device="cpu", model_id="mattmdjaga/segformer_b2_clothes"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_id).to(device)
        self.model.eval()

    def segment(self, frame):
        inputs, (h, w) = _prepare_half_res_inputs(self.processor, frame, self.device)
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
            up = self.torch.nn.functional.interpolate(
                logits, size=(h, w), mode="bilinear", align_corners=False
            )
            preds = up.argmax(dim=1)[0].detach().cpu().numpy()
        return _feather_mask(np.isin(preds, self.CLOTH_LABELS).astype(np.uint8), 5)


class DepthGatedDetector:
    """Depth Anything V2 Small depth estimator for distance-gated masking."""

    def __init__(self, device="cpu", model_id="depth-anything/Depth-Anything-V2-Small-hf"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(device)
        self.model.eval()

    def estimate_closeness(self, frame):
        """Return float32 map in [0, 1] where 1.0 is closest and 0.0 is farthest."""
        inputs, (h, w) = _prepare_half_res_inputs(self.processor, frame, self.device)
        with self.torch.no_grad():
            depth = self.model(**inputs).predicted_depth
            depth = self.torch.nn.functional.interpolate(
                depth.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
            ).squeeze()
        d = depth.detach().cpu().numpy().astype(np.float32)
        d_min, d_max = float(d.min()), float(d.max())
        if d_max - d_min < 1e-6:
            return np.ones((h, w), dtype=np.float32)
        return (d - d_min) / (d_max - d_min)

    def gate_alpha(self, frame, alpha, depth_cutoff=0.55):
        """Keep only alpha pixels whose relative closeness >= (1.0 - depth_cutoff)."""
        closeness = self.estimate_closeness(frame)
        min_closeness = 1.0 - float(np.clip(depth_cutoff, 0.05, 1.0))
        return np.where(closeness >= min_closeness, alpha, np.float32(0.0)).astype(np.float32)


class LamaInpainter:
    """No-countdown AI background inpainting using LaMa on GPU/CPU."""

    def __init__(self, device="cpu"):
        import torch
        from simple_lama_inpainting import SimpleLama
        self.device = device
        self.model = SimpleLama(device=torch.device(device))
        self._cached_bg = None
        self._last_mask = None
        self._frame_counter = 0

    def inpaint(self, frame, alpha, refresh_every=4):
        from PIL import Image
        h, w = frame.shape[:2]
        binary = (alpha > 0.25).astype(np.uint8) * 255
        if int(np.count_nonzero(binary)) < 16:
            return frame if self._cached_bg is None else self._cached_bg

        self._frame_counter += 1
        need_refresh = self._cached_bg is None or self._cached_bg.shape != frame.shape
        if not need_refresh and self._last_mask is not None and (self._frame_counter % refresh_every) != 0:
            inter = np.count_nonzero((binary > 0) & (self._last_mask > 0))
            union = max(1, np.count_nonzero((binary > 0) | (self._last_mask > 0)))
            if (inter / union) > 0.85:
                return self._cached_bg

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        dilated = cv2.dilate(binary, kernel)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result_pil = self.model(Image.fromarray(rgb), Image.fromarray(dilated))
        result_bgr = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)
        if result_bgr.shape[:2] != (h, w):
            result_bgr = cv2.resize(result_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        self._cached_bg = result_bgr
        self._last_mask = binary
        return result_bgr


class GestureController:
    """MediaPipe Hands gesture recognizer with hold-time and cooldown debouncing."""

    HOLD_SECONDS = {
        "snapshot": 0.6,
        "recapture": 1.0,
        "record": 0.8,
    }

    def __init__(self, cooldown=3.0, throttle_frames=3):
        self.cooldown = float(cooldown)
        self.throttle_frames = max(1, int(throttle_frames))
        self._frame_idx = 0
        self._active_gesture = None
        self._gesture_since = 0.0
        self._last_trigger = -1e9
        self._hands = None

    def _ensure_hands(self):
        if self._hands is not None:
            return
        import mediapipe as mp
        self._mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._mode = "solutions"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            return
        from mediapipe.tasks.python import BaseOptions, vision
        model_path = _ensure_cached_file("hand_landmarker.task", HAND_MODEL_URL)
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            num_hands=1,
        )
        self._mode = "tasks"
        self._hands = vision.HandLandmarker.create_from_options(options)

    @staticmethod
    def classify_landmarks(landmarks):
        """Classify 21 normalized hand landmarks into 'snapshot', 'recapture', 'record', or None."""
        if not landmarks or len(landmarks) < 21:
            return None
        # Finger tip vs PIP y-coordinates (smaller y = higher in image)
        index_up = landmarks[8].y < landmarks[6].y
        middle_up = landmarks[12].y < landmarks[10].y
        ring_up = landmarks[16].y < landmarks[14].y
        pinky_up = landmarks[20].y < landmarks[18].y
        thumb_up = landmarks[4].y < landmarks[3].y and landmarks[4].y < landmarks[5].y

        if index_up and middle_up and ring_up and pinky_up:
            return "recapture"
        if index_up and middle_up and not ring_up and not pinky_up:
            return "snapshot"
        if thumb_up and not index_up and not middle_up and not ring_up and not pinky_up:
            return "record"
        return None

    def update_gesture(self, gesture, now):
        """State machine returning triggered action name or None."""
        if gesture is None:
            self._active_gesture = None
            return None
        if now - self._last_trigger < self.cooldown:
            return None
        if gesture != self._active_gesture:
            self._active_gesture = gesture
            self._gesture_since = now
            return None
        required = self.HOLD_SECONDS.get(gesture, 0.8)
        if now - self._gesture_since >= required:
            self._last_trigger = now
            self._active_gesture = None
            return gesture
        return None

    def process(self, frame, now=None):
        t = time.perf_counter() if now is None else float(now)
        self._frame_idx += 1
        if (self._frame_idx % self.throttle_frames) != 0:
            return None
        self._ensure_hands()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._mode == "solutions":
            res = self._hands.process(rgb)
            if not res.multi_hand_landmarks:
                return self.update_gesture(None, t)
            landmarks = res.multi_hand_landmarks[0].landmark
        else:
            mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._hands.detect(mp_img)
            if not res.hand_landmarks:
                return self.update_gesture(None, t)
            landmarks = res.hand_landmarks[0]
        return self.update_gesture(self.classify_landmarks(landmarks), t)


class MLRegistry:
    """Thread-safe lazy loader & cache for all ML models."""

    def __init__(self, retry_cooldown=5.0):
        self.device, self.device_label = get_device_info()
        self.retry_cooldown = float(retry_cooldown)
        self._lock = threading.Lock()
        self._models = {}
        self._loading = set()
        self._errors = {}
        self.status_text = ""

    def get_error(self, key):
        with self._lock:
            entry = self._errors.get(key)
            return entry[0] if entry else None

    def clear_error(self, key):
        with self._lock:
            self._errors.pop(key, None)

    def is_loading(self, key):
        with self._lock:
            return key in self._loading

    def get_or_load(self, key, factory, label=None):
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
            cloak_logs.write_crash_report(f"MLRegistry.load({label or key})", exc)
            with self._lock:
                self._errors[key] = (str(exc), time.perf_counter())
                self.status_text = f"{label or key} error: {exc}"
            return None

    def get_or_load_async(self, key, factory, label=None):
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

        def _worker():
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
                cloak_logs.write_crash_report(f"MLRegistry.load({label or key})", exc)
                with self._lock:
                    self._errors[key] = (str(exc), time.perf_counter())
                    self.status_text = f"{label or key} error: {exc}"
            finally:
                with self._lock:
                    self._loading.discard(key)

        threading.Thread(target=_worker, daemon=True).start()
        return None


def preload_all_models(progress=print):
    """Pre-download and verify all ML model weights into the local cache."""
    device, label = get_device_info()
    progress(f"Preloading ML models for {label}...")
    loaders = (
        ("SAM 2 Tiny", lambda: SAMClickSegmenter(device)),
        ("YOLO-World", lambda: TextPromptSegmenter(device)),
        ("MediaPipe Person", lambda: PersonSegmenter()),
        ("MediaPipe Hands", lambda: GestureController()._ensure_hands()),
        ("SegFormer Clothes", lambda: ClothingSegmenter(device)),
        ("Depth Anything V2", lambda: DepthGatedDetector(device)),
        ("LaMa Inpaint", lambda: LamaInpainter(device)),
    )
    for name, fn in loaders:
        progress(f"  -> {name}...")
        fn()
    progress("All ML models cached and ready.")
