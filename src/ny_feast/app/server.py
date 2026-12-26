import fastapi
from fastapi.responses import FileResponse
from ny_feast.inference.detector import DummyDetector
from ny_feast.paths import STATIC_PATH
import asyncio
import time

app = fastapi.FastAPI()
detector = DummyDetector()

@app.get("/")
async def index():
    return FileResponse(STATIC_PATH / "index.html")

@app.websocket("/ws")
async def ws_detect(websocket: fastapi.WebSocket):
    await websocket.accept()
    try:
        while True:
            img_bytes = await websocket.receive_bytes()
            t0 = time.perf_counter()
            result = await asyncio.to_thread(detector.predict, img_bytes)
            result["server_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            await websocket.send_json(result)
    except fastapi.WebSocketDisconnect:
        pass
