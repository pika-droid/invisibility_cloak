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

For editable installation and developer tooling (`ruff`, `mypy`, `pytest`):

```powershell
python -m pip install -e ".[dev]"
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
- **Installed CLI / module:** `invisibility-cloak` or `python -m invisibility_cloak`
- **Classic OpenCV-only window:** `python invisibility_cloak.py --classic`

*(Snapshots and H.264 MP4 recordings are saved under `exports/` with millisecond-unique filenames.)*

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

## Tests & Quality Checks

```bash
python invisibility_cloak.py --self-test
python -m unittest discover -s tests -v
pytest -v
ruff check .
mypy src
```

## Project Structure
- `invisibility_cloak.py` — Backwards-compatible CLI entry point and public API shim.
- `src/invisibility_cloak/` — Core package:
  - `core.py` — Color-keying (`ColorKey`, `cloth_alpha`), `AlphaSmoother`, `BackgroundCapture`, `open_camera`, and `FpsMeter`.
  - `effects.py` — ROI-optimized visual effects, `suppress_spill`, `match_exposure`, `PacedVideoRecorder`, and `PortalSource`.
  - `config.py` — `DetectionMode`, `BackgroundMode`, and `EffectMode` enums plus atomic `.cloak_config.json` persistence.
  - `logging_utils.py` — Rotating logs (`logs/cloak.log`) and thread-safe crash/native fault reports (`logs/crash_*.log`, `logs/fatal_native.log`).
  - `ml/` — Lazy-loaded ML backends (`registry.py`, `segmenters.py`, `inpaint.py`, `gestures.py`).
  - `ui/` — Thread-safe `StudioController` (snapshot-based concurrency) and Tkinter `StudioApp`.
  - `classic.py` & `cli.py` — `--classic` OpenCV loop and CLI argument parser.
- `pyproject.toml` / `requirements.txt` / `requirements-ml.txt` — Package metadata, dev tools (`ruff`, `mypy`, `pytest`), and CUDA ML dependencies.
- `.github/workflows/ci.yml` — Automated CI checks (`ruff`, `mypy`, `unittest`, `--self-test`).
- `Start.bat` / `Start.command` — Windows and macOS launchers.
- `tests/` — Camera-free unit and integration tests.

## Known Issues & Future Fixes

- **Post-refactor live hardware verification pending:** Automated unit tests, `ruff`, `mypy`, and `--self-test` pass, but live webcam capture, Tkinter GUI interaction, and real GPU inference (`SAM 2`, `YOLO-World`, `SegFormer`, `Depth Anything V2`, `LaMa`) still need end-to-end manual verification on physical hardware.
- **Capture-thread ML throttling:** Heavy ML models (`LaMa`, `SegFormer`, `Depth Anything V2`) run synchronously on the capture thread to keep PyTorch/CUDA initialization single-threaded; while the Tkinter UI no longer freezes, live preview FPS drops during heavy inference until a dedicated async ML worker queue is added.
- **`SAMClickSegmenter` fast-motion box drift:** After the initial click locks `last_box`, fast cloth movement out of that bounding box can cause SAM 2 to track another object inside the box until you click again.
- **Upright hand-gesture assumption:** `GestureController` classifies MediaPipe landmarks using vertical coordinates (`y`), so gestures assume an upright hand orientation.
- **Duplicate public re-export list:** `invisibility_cloak.py` and `src/invisibility_cloak/__init__.py` both list re-exported `core` symbols; `invisibility_cloak.py` can be simplified to re-export directly from `invisibility_cloak.__init__`.
- **Windows `bash` test skip:** `test_launcher_has_valid_shell_syntax` in `tests/test_delivery.py` is skipped on Windows when `bash` is not installed (covered on Linux/macOS CI).
