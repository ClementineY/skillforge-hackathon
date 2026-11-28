## Fastest Practical Implementation: Dependency-Light Python Screen-Recording Action Extractor

### Recommended Architecture (Under 1 Hour to Prototype)

**Core stack:** `ffmpeg` (screen capture + encoding) + `opencv-python` (frame differencing) + `pytesseract` (OCR) + `python-xlib` (cursor tracking). Minimal pip dependencies; ffmpeg is a system package.

---

### 1. Frame Capture & Differencing (OpenCV/ffmpeg)

**Fastest path:** Use `ffmpeg` via `subprocess` to capture the X11 display directly, then process frames with OpenCV:

```bash
# Capture (install: sudo apt install ffmpeg)
ffmpeg -f x11grab -r 15 -s 1920x1080 -i :0.0 output.mp4
```

**Frame differencing with OpenCV:**
```python
import cv2, numpy as np
cap = cv2.VideoCapture('output.mp4')
ret, prev = cap.read()
prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(prev_gray, gray)
    mask = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)[1]
    # find contours → bounding boxes of changed regions
    prev_gray = gray
```

- **Threshold:** 30–50 works well for screen content; [Medium guide](https://medium.com/@itberrios6/introduction-to-motion-detection-part-1-e031b0bb9bb2), [LearnOpenCV](https://learnopencv.com/simple-background-estimation-in-videos-using-opencv-c-python/)
- **Alternative:** `cv2.createBackgroundSubtractorMOG2()` for adaptive background modeling
- **Performance:** ~10–30 FPS on CPU for 1080p; use `frame_skip` (analyze 1 in N frames) to reduce load

---

### 2. Cursor Tracking

**Best option on Ubuntu/X11:** `python-xlib` (pure Python, no C compilation):
```python
from Xlib import display
d = display.Display()
coord = d.screen().root.query_pointer()._data
x, y = coord["root_x"], coord["root_y"]
```
- Lightweight, no extra system packages beyond `libX11` (always present on X11 desktops)
- **Caveat:** Does not work on Wayland sessions (GNOME/KDE Wayland block global pointer queries)
- **Alternative:** `xdotool getmouselocation --shell` via subprocess (requires `xdotool` package)
- For cursor *image* tracking within frames: template match the cursor sprite against the diff mask

---

### 3. OCR Options on Ubuntu

**Primary: Tesseract + pytesseract**
```bash
sudo apt install tesseract-ocr   # system package
pip install pytesseract opencv-python pillow
```
```python
import pytesseract
from PIL import Image
text = pytesseract.image_to_string(cropped_region, config='--psm 7')  # single line
```

- **Best PSM modes:** `--psm 7` (single line), `--psm 6` (uniform block), `--psm 3` (auto)
- **Performance:** 0.5–2s per complex frame on CPU; crop to regions of interest to speed up
- **Preprocessing:** Binarize with OpenCV (`cv2.threshold`) for better accuracy on low-contrast UI text
- **Alternative OCR engines:** [EasyOCR](https://github.com/JaidedAI/EasyOCR) (lighter DL model, pip install only, no system deps) — good for multi-language but heavier

---

### 4. Keyboard/Text Inference Limitations

**Critical constraint:** Frame differencing CANNOT reliably detect keyboard input. Limitations:

- **No keyboard events visible** in screen frames — typing produces no visual change unless text appears in an input field
- **Workaround:** Infer keystrokes from text changes in specific regions (e.g., compare text in a search box between frames via OCR) — but this is lossy (can't distinguish "a" from "b" without OCR, and OCR on tiny input fields is unreliable)
- **Cursor position alone is insufficient:** A click at (x,y) could be a button press, link click, or drag start — context is needed
- **Double-click vs single-click, modifier keys (Ctrl+C, Alt+Tab):** Indistinguishable from video alone
- **Research finding:** The [Sharingan paper](https://arxiv.org/abs/2411.08768) (VLM-based action extraction) achieved only 70–80% accuracy on operation type, and explicit frame-differencing (DiffF) performed *worse* than feeding raw frames directly to the model — suggesting visual-only action inference has hard limits

---

### 5. Validation Approach

- **Ground truth:** Manually annotate a short screencast (5–10 min) with expected actions (click coordinates, text entered, scrolls)
- **Metrics:** Precision/recall on detected action regions (IoU > 0.5 for bounding boxes), OCR character accuracy vs. known text
- **Automated sanity check:** Replay extracted actions with `pyautogui` on a fresh session and verify end-state matches
- **Benchmark reference:** [ScreenPR](https://www.alphaxiv.org/abs/2406.19263) (650 annotated screenshots, 1,500 target points) for region-detection evaluation

---

### Minimal Dependency List
| Package | Purpose | Install |
|---|---|---|
| `opencv-python` | Frame capture, differencing, contours | `pip install opencv-python` |
| `ffmpeg` (system) | Screen capture, video encoding | `sudo apt install ffmpeg` |
| `pytesseract` + `tesseract-ocr` | OCR | `pip install pytesseract` + `apt install tesseract-ocr` |
| `python-xlib` | Cursor position | `pip install python-xlib` |
| `numpy`, `Pillow` | Array/image handling | `pip install numpy pillow` |

**Total unique Python deps: 5.** Prototype in under an hour using the ffmpeg+OpenCV capture pipeline above.
