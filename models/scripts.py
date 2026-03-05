from pathlib import Path
from ultralytics import YOLO
import shutil

MODELS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODELS_DIR.parent

face_model = YOLO(str(MODELS_DIR / 'yolov8n-face.pt'))
face_model.export(format='onnx', imgsz=640, simplify=True, opset=17)

# Export saves to cwd; when run from models/, file is already in models/
onnx_file = MODELS_DIR / 'yolov8n-face.onnx'
if not onnx_file.exists():
    onnx_file = Path('yolov8n-face.onnx')  # fallback if cwd differs

model_repo_dir = PROJECT_ROOT / 'model_repository' / 'face_detector' / '1'
model_repo_dir.mkdir(parents=True, exist_ok=True)
shutil.copy(str(onnx_file), str(model_repo_dir / 'model.onnx'))

print('Models exported successfully!')
print(f'  {MODELS_DIR / "yolov8n-face.onnx"}')