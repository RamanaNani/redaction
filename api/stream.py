import cv2
from core.detector import MiniGuardDetector
from core.redactor import MiniGuardRedactor

detector = MiniGuardDetector()
redactor = MiniGuardRedactor()

def generate_frames(source=0):
    cap = cv2.VideoCapture(source)
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            persons, faces = detector.detect(frame)
            redacted = redactor.redact_frame(frame, persons, faces)
            _, buffer = cv2.imencode('.jpg', redacted,
                                     [cv2.IMWRITE_JPEG_QUALITY, 85])
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                buffer.tobytes() +
                b'\r\n'
            )
    finally:
        cap.release()