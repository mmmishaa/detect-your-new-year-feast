from PIL import Image
import io
import yaml
import timm
import torch
import torchvision.transforms.v2 as v2
from ny_feast.model.anchor_free_cnn import AnchorFreeCnn

class DummyDetector:

    def predict(self, img_bytes):
        img = Image.open(io.BytesIO(img_bytes))
        w, h = img.size
        return {
            "frame_h": h,
            "frame_w": w,
            "detections": [{"box": [0.05, 0.05, 0.95, 0.95], "label": f"frame_ok ({w}x{h})", "score": 1.0, "class_id": 0}]
        }

class AnchorFreeDetectorPytorch:

    def __init__(self, weights_path, classes_config_path, score_threshold=0.5, nms_iou_threshold=0.5, device="cpu"):

        with open(classes_config_path, "r", encoding="utf-8") as f: 
            self.classes_config = yaml.safe_load(f)

        self.device = device

        backbone = timm.create_model("mobilenetv4_conv_medium", pretrained=False, features_only=True, out_indices=(2, 3, 4))

        self.model = AnchorFreeCnn(
            backbone=backbone, 
            num_classes=12, 
            score_threshold=score_threshold, 
            nms_iou_threshold=nms_iou_threshold, 
            max_boxes=50, 
            fpn_ch=128
        )

        self.model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))

        self.model.to(device).eval()

        #torch.set_num_threads(6)

        self.transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

    def predict(self, img_bytes):
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = img.size
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            img = v2.functional.pad(img, padding=[0, 0, pad_w, pad_h], fill=114)
        img = self.transform(img).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            output = self.model(img)[0]

        pred_boxes = output["boxes"].detach().cpu().clone()
        pred_labels = output["labels"].detach().cpu().tolist()
        pred_scores = output["scores"].detach().cpu().tolist()

        pred_boxes[:, [0, 2]] = (pred_boxes[:, [0, 2]] / w).clamp(min=0.0, max=1.0)
        pred_boxes[:, [1, 3]] = (pred_boxes[:, [1, 3]] / h).clamp(min=0.0, max=1.0)
        pred_boxes = pred_boxes.tolist()

        detections = []

        for box, label, score in zip(pred_boxes, pred_labels, pred_scores):
            detections.append({
                "box": box,
                "label": self.classes_config["classes"][label],
                "score": score,
                "class_id": label
            })

        return {
            "frame_h": h,
            "frame_w": w,
            "detections": detections
        }
