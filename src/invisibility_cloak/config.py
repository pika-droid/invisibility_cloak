"""Configuration models, mode enums, and atomic JSON persistence."""
from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Self


class _LabeledModeEnum(str, Enum):
    """String-backed Enum carrying a human-readable UI label."""

    label: str

    def __new__(cls, value: str, label: str) -> Self:
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj.label = label
        return obj

    @classmethod
    def labels(cls) -> tuple[str, ...]:
        return tuple(member.label for member in cls)

    @classmethod
    def from_value(cls, value: str) -> Self:
        norm = value.strip().lower()
        for member in cls:
            if member.value == norm:
                return member
        raise ValueError(f"Unknown {cls.__name__} value: {value!r}")

    @classmethod
    def from_label(cls, label: str) -> Self:
        norm = label.strip().lower()
        for member in cls:
            if member.label.lower() == norm:
                return member
        raise ValueError(f"Unknown {cls.__name__} label: {label!r}")

    @classmethod
    def parse(cls, raw: Self | str) -> Self:
        if isinstance(raw, cls):
            return raw
        norm = str(raw).strip().lower()
        for member in cls:
            if member.value == norm or member.label.lower() == norm:
                return member
        raise ValueError(f"Unknown {cls.__name__}: {raw!r}")


class DetectionMode(_LabeledModeEnum):
    """Supported cloak detection backends."""

    COLOR_RED = ("color_red", "Color: Red Felt")
    COLOR_GREEN = ("color_green", "Color: Green Screen")
    COLOR_BLUE = ("color_blue", "Color: Blue Screen")
    COLOR_CUSTOM = ("color_custom", "Color: Custom (Click Cloth)")
    ML_SAM2 = ("ml_sam2", "ML: Click Any Cloth (SAM 2)")
    ML_YOLOWORLD = ("ml_yoloworld", "ML: Text Prompt (YOLO-World)")
    ML_PERSON = ("ml_person", "ML: Person Removal (MediaPipe)")
    ML_CLOTHES = ("ml_clothes", "ML: Clothing Only (SegFormer)")
    ML_DEPTH_COLOR = ("ml_depth_color", "ML: Depth-Gated Color")

    @property
    def is_color(self) -> bool:
        return self in (
            DetectionMode.COLOR_RED,
            DetectionMode.COLOR_GREEN,
            DetectionMode.COLOR_BLUE,
            DetectionMode.COLOR_CUSTOM,
        )

    @property
    def preset_name(self) -> str | None:
        return {
            DetectionMode.COLOR_RED: "red",
            DetectionMode.COLOR_GREEN: "green",
            DetectionMode.COLOR_BLUE: "blue",
        }.get(self)

    @classmethod
    def from_color_name(cls, color_name: str) -> DetectionMode:
        return {
            "red": cls.COLOR_RED,
            "green": cls.COLOR_GREEN,
            "blue": cls.COLOR_BLUE,
        }.get(color_name.lower(), cls.COLOR_CUSTOM)


class BackgroundMode(_LabeledModeEnum):
    """Supported background source modes."""

    EMPTY_ROOM = ("empty_room", "Empty Room (Countdown)")
    AI_INPAINT = ("ai_inpaint", "AI Inpaint (LaMa - No Countdown)")
    CUSTOM_PORTAL = ("custom_portal", "Custom Portal (Image / Video)")


class EffectMode(_LabeledModeEnum):
    """Supported compositing visual effect modes."""

    INVISIBLE = ("invisible", "Invisible (Clean)")
    PREDATOR = ("predator", "Predator Shimmer")
    GHOST = ("ghost", "Ghost (Translucent)")
    EDGE_GLOW = ("edge_glow", "Edge Glow (Portal)")

    @classmethod
    def parse(cls, raw: Self | str) -> EffectMode:
        if isinstance(raw, cls):
            return raw
        aliases = {
            "invisible": cls.INVISIBLE,
            "invisible (clean)": cls.INVISIBLE,
            "predator": cls.PREDATOR,
            "predator shimmer": cls.PREDATOR,
            "ghost": cls.GHOST,
            "ghost (translucent)": cls.GHOST,
            "edge_glow": cls.EDGE_GLOW,
            "edge glow": cls.EDGE_GLOW,
            "edge glow (portal)": cls.EDGE_GLOW,
        }
        norm = str(raw).strip().lower()
        if norm in aliases:
            return aliases[norm]
        raise ValueError(f"Unknown effect mode: {raw}")


@dataclass
class StudioConfig:
    """Persistent Studio configuration."""

    color_key: dict[str, Any] | None = None
    min_sat: int = 200
    min_val: int = 25
    shadow_boost: bool = False
    spill_suppression: bool = True
    exposure_match: bool = True
    single_cloak: bool = False
    bg_diff_gate: bool = False
    skin_guard: bool = False
    hand_gestures: bool = False
    detection_mode: str = DetectionMode.COLOR_RED.value
    background_mode: str = BackgroundMode.EMPTY_ROOM.value
    effect_mode: str = EffectMode.INVISIBLE.value
    text_prompt: str = "blanket"
    depth_cutoff: float = 0.55
    ghost_opacity: float = 0.70


def save_config(path: Path | str, data: dict[str, Any] | StudioConfig) -> None:
    """Atomically save UI/calibration settings to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = asdict(data) if is_dataclass(data) and not isinstance(data, type) else dict(data)
    serializable: dict[str, Any] = {}
    for key, val in raw.items():
        if isinstance(val, Enum):
            serializable[key] = val.value
        elif is_dataclass(val) and not isinstance(val, type):
            serializable[key] = asdict(val)
        else:
            serializable[key] = val

    payload = json.dumps(serializable, indent=2)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = handle.name
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass
        raise


def load_config(path: Path | str) -> dict[str, Any]:
    """Load UI/calibration settings from a JSON file, returning {} if missing/invalid."""
    target = Path(path)
    if not target.exists():
        return {}
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}
