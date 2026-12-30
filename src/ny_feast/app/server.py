import fastapi
from fastapi.responses import FileResponse
from ny_feast.inference.detector import DummyDetector, AnchorFreeDetectorPytorch
from ny_feast.paths import STATIC_PATH, WEIGHTS_PATH, CONFIGS_PATH
import asyncio
import json
import time

app = fastapi.FastAPI()
#detector = DummyDetector()
detector = AnchorFreeDetectorPytorch(
    weights_path=WEIGHTS_PATH / "anchor_free_cnn" / "v5" / "anchor_free_cnn_ema.pt",
    classes_config_path=CONFIGS_PATH / "classes_config.yaml",
    score_threshold=0.40,
    agnostic_nms_iou=0.80,
)


@app.get("/")
async def index():
    return FileResponse(STATIC_PATH / "index.html")

@app.websocket("/ws")
async def ws_detect(websocket: fastapi.WebSocket):
    await websocket.accept()
    score_threshold = detector.score_threshold
    agnostic_nms = False
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if "text" in message and message["text"] is not None:
                try:
                    cfg = json.loads(message["text"])
                    if cfg.get("type") == "config":
                        if "score_threshold" in cfg:
                            score_threshold = max(0.15, min(0.95, float(cfg["score_threshold"])))
                        if "agnostic_nms" in cfg:
                            agnostic_nms = bool(cfg["agnostic_nms"])
                except (ValueError, TypeError):
                    pass
                continue
            img_bytes = message.get("bytes")
            if not img_bytes:
                continue
            t0 = time.perf_counter()
            result = await asyncio.to_thread(
                detector.predict, img_bytes, score_threshold, agnostic_nms
            )
            result["server_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            await websocket.send_json(result)
    except fastapi.WebSocketDisconnect:
        pass
