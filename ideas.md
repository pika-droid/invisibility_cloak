# Invisibility Cloak — Future Ideas & Roadmap

A collection of potential improvements for [invisibility_cloak.py](invisibility_cloak.py), split into lightweight **non-ML computer vision upgrades** (fast, zero model weights) and **ML-powered capabilities** (any-cloth tracking, gesture control, no-countdown background inpainting).

---

## Part 1: Non-ML Improvements (Fast, Zero Dependencies)

### 1. Lighting & Realism
- **Live exposure & white-balance matching:** Webcams often shift auto-exposure and white balance after you step back into the frame, creating a brightness/color seam around the cloak. Compare stationary non-cloak pixels against the saved background to compute a per-frame gain/color correction (and optionally try locking `CAP_PROP_AUTO_EXPOSURE` / `CAP_PROP_AUTO_WB`).
- **Color spill suppression:** Bright red/green fabric reflects colored light onto fingers and edges. Desaturate or clamp dominant key-channel spill in the feathered boundary band (`0 < alpha < 1`) to eliminate halos.
- **Camera-shake warning / alignment:** Detect global frame shift (via sparse optical flow or phase correlation on border pixels) and either auto-align the saved background with an affine shift or warn the user to press `B` to recapture.

### 2. Smarter Masking & Calibration
- **Single-cloak / largest-component mode (`--single-cloak`):** Keep only the largest connected component (or components above a % of frame area) so small red accents, lips, or background objects never flicker.
- **Background-difference gating:** Skip or down-weight pixels that already match the empty-room background, preventing static red room objects from triggering false detections.
- **Skin-tone exclusion:** Guard against warm skin tones or lips accidentally overlapping custom calibrated ranges.
- **Persistent calibration config:** Save the last click-calibrated `ColorKey` and trackbar thresholds (`Min S`, `Min V`) to a local JSON file (e.g., `.cloak_config.json`) so they persist across launches.

### 3. Recording & UX Polish
- **Constant-FPS recording sync:** `cv2.VideoWriter` currently initializes with an instantaneous FPS estimate; fluctuating webcam frame rates can make `.mp4` playback speed drift. Pace/duplicate/drop frames against `time.perf_counter()` to keep playback at true real-time speed.
- **Optional HUD recording (`--record-hud`):** Keep clean recordings by default, with an opt-in flag to include status chips.
- **Standalone packaging:** Bundle with PyInstaller for sharing as a single executable without requiring Python setup.

### 4. Creative Visual Modes
- **Refractive / Predator shimmer:** Warp/displace the background inside the cloak mask using `alpha` gradients or sine ripples instead of flat replacement.
- **Ghost / semi-transparent mode (`--opacity`):** Scale `alpha` (e.g., `0.7`) for a translucent silhouette.
- **Magic portal mode:** Replace the detected cloth with a custom image or looping video instead of the saved room background.

---

## Part 2: What We Can Do with ML

### 1. Any Cloth, Any Pattern (No Solid Color Required)
- **Click-to-track any object (MobileSAM / EdgeSAM / FastSAM / SAM 2):** Instead of requiring solid red/green/blue felt, click *any* patterned blanket, jacket, or pillow once and segment it cleanly regardless of texture, folds, or shadows.
- **Text-prompted cloak (YOLO-World / Grounded-SAM / CLIPSeg):** Launch with `--prompt "blanket"` or `"umbrella"` and automatically detect and mask that object without clicking or color calibration.
- **Video object memory tracking (Cutie / XMem / SAM 2 Video):** Maintain temporal identity across fast motion, partial occlusions, and lighting changes far more reliably than per-frame HSV thresholding.

### 2. True Cloth-Free Invisibility & Body Parsing
- **Person removal (Robust Video Matting / MODNet / MediaPipe Selfie Segmentation):** Remove a person completely without holding any cloth at all—or invert it to keep only specific regions visible.
- **Clothing / part parsing (SegFormer / BiSeNet):** Hide *only* a shirt, jacket, or torso while keeping your head and hands visible—no props needed.

### 3. Skip the 7-Second Empty-Room Countdown
- **Background inpainting (LaMa / ProPainter):** Instead of stepping out of the room to capture an empty background, let an inpainting model fill in what's behind the cloak or person automatically—even outdoors, in cafés, or with a moving camera.
- **Progressive background stitching:** Fill unseen background regions with LaMa initially, then replace hallucinated patches with real pixels whenever the person moves aside.

### 4. Hands-Free Controls & Smarter Edges
- **Gesture triggers (MediaPipe Hands):** Trigger background recapture (`B`), recording (`R`), or snapshot (`S`) with a hand gesture (e.g., peace sign or pinch) instead of walking back to the keyboard.
- **Neural trimap matting (ViTMatte / PP-Matting):** Feed the rough HSV or SAM mask as a coarse trimap into a lightweight matting model for crisp fabric-fuzz and edge alpha transitions.
- **Depth-aware masking (Depth Anything V2 Small):** Limit invisibility to objects within a depth range (e.g., `< 1.8 m`) so distant red/colored objects in the room are automatically ignored.
- **Neural color harmonization (CDTNet / DoveNet):** Automatically match lighting and color tone between the live frame and saved background.

---

## Practical Trade-offs (CPU vs. GPU)

| Capability | Suggested Model | Typical Runtime | Real-time on CPU? |
| --- | --- | --- | --- |
| Gesture triggers / person mask | MediaPipe Hands / Selfie Segmentation | TFLite / ONNX | Yes (30+ FPS) |
| Cloth-free video matting | Robust Video Matting (RVM) / MODNet | ONNX Runtime | ~15–30 FPS CPU, 60+ FPS GPU |
| Click-any-cloth segmentation | EdgeSAM / MobileSAM / FastSAM | ONNX / PyTorch | ~5–15 FPS CPU, 30+ FPS GPU |
| Depth-gated cloak | Depth Anything V2 (Small) | ONNX / PyTorch | ~10–20 FPS CPU, 45+ FPS GPU |
| No-countdown inpainting | LaMa (single-frame) / ProPainter (video) | ONNX / PyTorch | Slow on CPU; interactive on GPU |
