# Invisibility Cloak Studio

A real-time webcam invisibility cloak studio built with Python, OpenCV, NumPy, Tkinter, and optional CUDA-accelerated ML models. Switch live between classic chroma-keying, click-to-track **SAM 2**, text-prompted **YOLO-World**, **MediaPipe** person removal & hand gestures, **SegFormer** clothing segmentation, **Depth Anything V2**, and **LaMa** no-countdown background inpainting.

## Features

### 1. Detection Modes (Dropdown)
- **Color: Red Felt / Green Screen / Blue Screen / Custom (Click Cloth)** — HSV chroma-keying with hue-wraparound support, morphological cleanup, and click-to-calibrate eyedropper.
- **ML: Click Any Cloth (SAM 2)** — Click any patterned blanket, jacket, or object to segment and track it.
- **ML: Text Prompt (YOLO-World)** — Type an object name (e.g. `blanket`, `pillow`, `jacket`) to detect and mask it.
- **ML: Person Removal (MediaPipe)** — Cloth-free full-person invisibility.
- **ML: Clothing Only (SegFormer)** — Hides shirts/jackets/pants while keeping your head and hands visible.
- **ML: Depth-Gated Color** — Uses Depth Anything V2 to ignore distant background objects.

### 2. Background Sources (Dropdown)
- **Empty Room (Countdown)** — Non-blocking 7-second median capture of the empty room.
- **AI Inpaint (LaMa - No Countdown)** — Automatically inpaints what is behind the masked region without leaving the room.
- **Custom Portal (Image / Video)** — Replace the cloak with any `.png`/`.jpg` image or looping `.mp4`/`.mov` video.

### 3. Visual Effects & Enhancements
- **Effects:** `Invisible (Clean)`, `Predator Shimmer` (refractive displacement), `Ghost (Translucent)`, and `Edge Glow (Portal)`.
- **Enhancements:** `Shadow Boost (LAB)`, `Spill Suppression`, `Exposure Match`, `Single Cloak` (largest blob), `BG Diff Gate`, `Skin Guard`, `Hand Gestures` (Peace sign = snapshot, Open palm = recapture BG, Thumbs up = record), and split `Show Mask` preview.
- **WhatsApp-ready Recording:** Constant-FPS H.264 (`libx264`, `yuv420p`, `+faststart`) MP4 recording and PNG snapshots.

---

## Setup and Run

### 1. Core Setup (Non-ML Modes)
From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

*(macOS/Linux: `source .venv/bin/activate`)*

### 2. Optional GPU ML Setup (NVIDIA CUDA)
To enable all ML dropdown modes on an NVIDIA GPU (tested on RTX 4070):

```powershell
python -m pip install -r requirements-ml.txt
python invisibility_cloak.py --download-models
```

### 3. Launch
- **Windows:** Double-click `Start.bat` or run `python invisibility_cloak.py`
- **macOS:** Double-click `Start.command` or run `python invisibility_cloak.py`
- **Classic OpenCV-only window:** `python invisibility_cloak.py --classic`

---

## CLI Options

```bash
python invisibility_cloak.py --camera 1
python invisibility_cloak.py --classic --color green --shadow-boost
python invisibility_cloak.py --save-bg room.png
python invisibility_cloak.py --load-bg room.png
python invisibility_cloak.py --download-models
python invisibility_cloak.py --self-test
```

## Tests

```bash
python invisibility_cloak.py --self-test
python -m unittest discover -s tests -v
```

## Project Files
- `invisibility_cloak.py` — CLI entry point, core color-keying, and `--classic` OpenCV loop.
- `cloak_ui.py` — Tkinter Studio UI (`StudioApp`) and thread-safe `StudioController`.
- `cloak_effects.py` — Non-ML effects, exposure matching, spill suppression, `PacedVideoRecorder`, and `PortalSource`.
- `cloak_ml.py` — GPU ML backends (`SAM 2`, `YOLO-World`, `MediaPipe`, `SegFormer`, `Depth Anything V2`, `LaMa`).
- `cloak_logs.py` — Rotating logs (`logs/cloak.log`) and crash/native fault reports (`logs/crash_*.log`, `logs/fatal_native.log`).
- `requirements.txt` / `requirements-ml.txt` — Core and CUDA ML dependencies.
- `Start.bat` / `Start.command` — Windows and macOS launchers.
- `tests/` — Camera-free unit and integration tests.
