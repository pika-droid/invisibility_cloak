"""Hand gesture recognition controller using MediaPipe Hands."""
from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any, ClassVar

import cv2

from invisibility_cloak.core import U8Array
from invisibility_cloak.ml.registry import HAND_MODEL_URL, _ensure_cached_file


class GestureController:
    """MediaPipe Hands gesture recognizer with hold-time and cooldown debouncing."""

    HOLD_SECONDS: ClassVar[dict[str, float]] = {
        "snapshot": 0.6,
        "recapture": 1.0,
        "record": 0.8,
    }

    def __init__(self, cooldown: float = 3.0, throttle_frames: int = 3) -> None:
        self.cooldown = float(cooldown)
        self.throttle_frames = max(1, int(throttle_frames))
        self._frame_idx = 0
        self._active_gesture: str | None = None
        self._gesture_since = 0.0
        self._last_trigger = -1e9
        self._hands: Any = None
        self._mp: Any = None
        self._mode = "solutions"

    def _ensure_hands(self) -> None:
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
    def classify_landmarks(landmarks: Sequence[Any]) -> str | None:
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

    def update_gesture(self, gesture: str | None, now: float) -> str | None:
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

    def process(self, frame: U8Array, now: float | None = None) -> str | None:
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

    def close(self) -> None:
        if self._hands is not None:
            close_fn = getattr(self._hands, "close", None)
            if callable(close_fn):
                close_fn()
            self._hands = None
