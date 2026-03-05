from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import tempfile, os
from api.stream import generate_frames

app = FastAPI(title='MiniGuard')
app.mount('/static', StaticFiles(directory='static'), name='static')

@app.get('/')
async def index():
    with open('static/index.html') as f:
        return HTMLResponse(f.read())

@app.get('/stream/webcam')
async def webcam_stream():
    return StreamingResponse(
        generate_frames(source=0),
        media_type='multipart/x-mixed-replace; boundary=frame'
    )

@app.post('/stream/video')
async def video_stream(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    return StreamingResponse(
        generate_frames(source=tmp_path),
        media_type='multipart/x-mixed-replace; boundary=frame'
    )

@app.get('/health')
async def health():
    return {'status': 'ok', 'models': ['yolo26n', 'yolov8n-face']}