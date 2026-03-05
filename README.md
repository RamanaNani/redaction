# MiniGuard — On-Device Video Redaction

Real-time person and face detection with automatic blurring/pixelation. Uses **YOLO26n** for person detection, **YOLOv8n-face** for face detection, **BoT-SORT** for tracking, and **ONNX Runtime** for CPU inference.

![MiniGuard](https://img.shields.io/badge/YOLO-ONNX-green) ![Python](https://img.shields.io/badge/Python-3.10+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-teal)

## Features

- **Live webcam** redaction with person (Gaussian blur) and face (pixelation) detection
- **Video upload** support for processing recorded videos
- **BoT-SORT** tracking for consistent IDs across frames
- **ONNX Runtime** for fast CPU inference (no GPU required)

## Project Structure

```
redaction/
├── api/
│   ├── main.py          # FastAPI app, routes
│   └── stream.py        # Video frame generator
├── core/
│   ├── detector.py      # YOLO person + face detection
│   └── redactor.py      # Blur & pixelation
├── models/
│   ├── scripts.py       # Model download & ONNX export
│   ├── yolo26n.onnx     # Person detector (generated)
│   └── yolov8n-face.onnx # Face detector (generated)
├── static/
│   └── index.html       # Web UI
├── requirements.txt
└── README.md
```

## Prerequisites

- **Python 3.10+**
- **Webcam** (for live mode) or video file
- **macOS / Linux / Windows**

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/RamanaNani/redaction.git
cd redaction
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
# or: venv\Scripts\activate   # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download and export models

Run from the project root:

```bash
# Download YOLOv8n-face weights (face detection)
curl -L -o models/yolov8n-face.pt \
  https://github.com/lindevs/yolov8-face/releases/download/1.0.1/yolov8n-face-lindevs.pt

# Export face model to ONNX
python models/scripts.py

# Download and export YOLO26n (person detection) - Ultralytics auto-downloads
python -c "
from ultralytics import YOLO
m = YOLO('yolo26n.pt')
m.export(format='onnx', imgsz=640, simplify=True, opset=17)
import shutil
from pathlib import Path
shutil.move('yolo26n.onnx', 'models/yolo26n.onnx')
"
```

**Note:** Run the YOLO26n export from the project root so `yolo26n.onnx` is moved correctly.

## Running the Application

Start the server from the project root:

```bash
python -m uvicorn api.main:app --reload --port 8000
```

Open in browser: **http://127.0.0.1:8000**

### UI Controls

| Button | Action |
|--------|--------|
| **Start Webcam** | Start live webcam stream with redaction |
| **Stop Webcam** | Stop the stream |
| **Upload Video** | Upload and process a video file |

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/stream/webcam` | GET | MJPEG stream (webcam) |
| `/stream/video` | POST | MJPEG stream (uploaded video) |
| `/health` | GET | Health check |

## Pushing to GitHub

### First-time setup

```bash
# Initialize (if not already)
git init

# Add remote
git remote add origin https://github.com/RamanaNani/redaction.git

# Add all files (respects .gitignore)
git add .

# Commit
git commit -m "Initial commit: MiniGuard video redaction"

# Push
git branch -M main
git push -u origin main
```

### Subsequent pushes

```bash
git add .
git commit -m "Your commit message"
git push
```

### Authentication

- **HTTPS:** Use a [Personal Access Token](https://github.com/settings/tokens) instead of password
- **SSH:** Use `git@github.com:RamanaNani/redaction.git` as remote

## What Gets Pushed

The `.gitignore` excludes:

- `venv/` — virtual environment
- `models/*.pt`, `models/*.onnx` — model weights (download via scripts)
- `model_repository/` — generated model repo
- `.cursor/`, `__pycache__/` — IDE and Python cache

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: ultralytics` | Run with `python -m uvicorn` (not `uvicorn` directly) |
| Camera fails to initialize | Check webcam permissions; on macOS, grant camera access in System Preferences |
| Models not found | Run the model download/export steps from the project root |
| `FileNotFoundError` for models | Ensure you run commands from the project root directory |

## License

MIT
