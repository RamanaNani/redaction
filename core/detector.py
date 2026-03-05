from pathlib import Path
from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parent.parent / 'models'

class MiniGuardDetector:
    def __init__(self):
        self.person_model = YOLO(str(MODELS_DIR / 'yolo26n.onnx'))
        self.face_model   = YOLO(str(MODELS_DIR / 'yolov8n-face.onnx'))

    def detect(self, frame):
        person_results = self.person_model.track(
            frame,
            tracker="botsort.yaml",
            persist=True,
            verbose=False,
            conf=0.4,
            iou=0.5
        )
        face_results = self.face_model.track(
            frame,
            tracker="botsort.yaml",
            persist=True,
            verbose=False,
            conf=0.5,
            iou=0.4
        )
        persons = self._extract_boxes(person_results)
        faces   = self._extract_boxes(face_results)
        return persons, faces

    def _extract_boxes(self, results):
        boxes = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                track_id = int(box.id[0]) if box.id is not None else -1
                boxes.append((int(x1), int(y1), int(x2), int(y2), track_id))
        return boxes