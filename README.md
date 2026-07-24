# EmotiCam — Real-Time Facial Emotion Detection with Confidence Scores

Detect faces in your webcam feed and classify emotional expressions using a deep learning model trained on FER2013. Each face gets a bounding box, a top-emotion label, and a live sidebar showing the full percentage breakdown for all seven emotion classes.

## Features

- Real-time face detection via **MediaPipe Face Mesh** (robust to pose/lighting)
- Emotion classification using **DeepFace** (ensemble of CNN models trained on FER2013)
- Per-face bounding box with dominant emotion + confidence label
- Live sidebar overlay with full **percentage breakdown** of all 7 emotions
- **Multi-face support** — each face tracked independently across frames
- **Rolling-window smoothing** — averages predictions over the last 5 frames to prevent flickering
- "No face detected" grace state
- FPS counter in the corner

## Demo

<!-- Replace with a real GIF once you have one -->
```
[Screenshot or GIF placeholder — run the app to see it live]
```

## Requirements

- Python 3.10+
- A webcam

## Installation (Windows)

### 1. Create a virtual environment (recommended)

```powershell
python -m venv venv
.\venv\Scripts\Activate
```

### 2. Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

DeepFace will automatically download its pre-trained model weights (~200 MB) to `~/.deepface/weights/` on first use.

### 3. Download the MediaPipe face landmarker model

```powershell
mkdir -p models
python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task', 'models/face_landmarker.task')"
```

```powershell
python -c "import urllib.request; urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task', 'models/face_landmarker.task')"
```

### 4. Run

```powershell
python main.py
```

Press **`q`** to quit.

> **Note:** The first run will take longer as DeepFace downloads model files (ArcFace, emotion, age, gender models) to `~/.deepface/weights/`.

## Expected Performance

| Setup | Approx. FPS |
|-------|-------------|
| 1 face, 720p | 2–5 FPS |
| 3 faces | proportionally slower |

Emotion inference runs every 3 frames (`EMOTION_EVERY = 3` in `main.py`); face detection runs every frame. You can tune this value to trade accuracy for speed.

## Controls

| Key | Action |
|-----|--------|
| `q` | Quit the application |

## Project Structure

```
emoticam/
├── main.py              # Webcam loop, orchestrates modules
├── face_tracker.py      # MediaPipe Face Mesh wrapper + face matching
├── emotion_model.py     # DeepFace backend + rolling-window smoother
├── overlay.py           # Bounding boxes, labels, sidebar rendering
├── requirements.txt     # Python dependencies
└── README.md
```

## How It Works

1. **Face detection** — Each frame is passed to MediaPipe Face Mesh (via the Tasks API), which returns up to 5 sets of 468 3D face landmarks. A padded bounding box is computed from the landmark extremes.
2. **Face matching** — Detected faces are matched to previous frames by center-point proximity (100 px threshold), so a face keeps its ID across frames.
3. **Emotion classification** — Every 3 frames, each face ROI is passed to DeepFace's Emotion model (a CNN trained on FER2013). The model outputs percentage scores for `[angry, disgust, fear, happy, sad, surprise, neutral]`.
4. **Smoothing** — Raw predictions are pushed into a per-face deque (maxlen = 5). The displayed value is the mean over the window, preventing flickering.
5. **Overlay** — OpenCV draws bounding boxes, top-emotion labels behind a filled rectangle for readability, and a semi-transparent sidebar with the complete emotion breakdown + horizontal bars.

## Disclaimer

**EmotiCam performs statistical facial-expression pattern matching using a model trained on the FER2013 dataset (posed, lab-collected faces under controlled conditions).**

It is **not** a clinically validated measure of emotion, mood, or mental state. The predictions should be treated as rough, entertainment-grade estimates. Do not use this software for medical, psychological, security, or safety-critical applications.

The author assumes no liability for any use or misuse of this software.

## License

MIT License — see the [LICENSE](LICENSE) file for details (or note that this project is distributed under the MIT terms: you may freely use, modify, and distribute it, subject to the license terms).
