from PIL import Image
import io

class DummyDetector:

    def predict(self, img_bytes):
        img = Image.open(io.BytesIO(img_bytes))
        w, h = img.size
        return {
            "frame_h": h,
            "frame_w": w,
            "detections": [{"box": [0.05, 0.05, 0.95, 0.95], "label": f"frame_ok ({w}x{h})", "score": 1.0, "class_id": 0}]
        }