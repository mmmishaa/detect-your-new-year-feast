from PIL import Image
import io
import yaml
import timm
import torch
import torchvision.transforms.v2 as v2
from torchvision.ops import nms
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

    def __init__(
        self,
        weights_path,
        classes_config_path,
        score_threshold=0.40,
        nms_iou_threshold=0.5,
        agnostic_nms_iou=0.80,
        backbone_name="mobilenetv4_conv_medium",
        fpn_ch=192,
        use_panet=True,
        use_ctr=False,
        device="cpu",
    ):

        with open(classes_config_path, "r", encoding="utf-8") as f: 
            self.classes_config = yaml.safe_load(f)

        self.device = device
        self.score_threshold = score_threshold
        self.agnostic_nms_iou = agnostic_nms_iou

        backbone = timm.create_model(backbone_name, pretrained=False, features_only=True, out_indices=(2, 3, 4))

        self.model = AnchorFreeCnn(
            backbone=backbone, 
            num_classes=12, 
            score_threshold=min(score_threshold, 0.15), 
            nms_iou_threshold=nms_iou_threshold, 
            max_boxes=50, 
            fpn_ch=fpn_ch,
            use_ctr=use_ctr,
            use_panet=use_panet
        )

        self.model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))

        self.model.to(device).eval()

        #torch.set_num_threads(6)

        self.transform = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        ])

    def predict(self, img_bytes, score_threshold=None, agnostic_nms=False):
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        w, h = img.size
        pad_h = (32 - h % 32) % 32
        pad_w = (32 - w % 32) % 32
        if pad_h > 0 or pad_w > 0:
            img = v2.functional.pad(img, padding=[0, 0, pad_w, pad_h], fill=114)
        img = self.transform(img).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            output = self.model(img)[0]

        thr = self.score_threshold if score_threshold is None else float(score_threshold)
        pred_boxes = output["boxes"].detach().cpu().clone()
        pred_labels = output["labels"].detach().cpu().clone()
        pred_scores = output["scores"].detach().cpu().clone()

        keep = pred_scores >= thr
        pred_boxes = pred_boxes[keep]
        pred_labels = pred_labels[keep]
        pred_scores = pred_scores[keep]

        if agnostic_nms and pred_boxes.shape[0] > 1:
            keep_idx = nms(pred_boxes, pred_scores, self.agnostic_nms_iou)
            pred_boxes = pred_boxes[keep_idx]
            pred_labels = pred_labels[keep_idx]
            pred_scores = pred_scores[keep_idx]

        pred_boxes[:, [0, 2]] = (pred_boxes[:, [0, 2]] / w).clamp(min=0.0, max=1.0)
        pred_boxes[:, [1, 3]] = (pred_boxes[:, [1, 3]] / h).clamp(min=0.0, max=1.0)
        pred_boxes = pred_boxes.tolist()
        pred_labels = pred_labels.tolist()
        pred_scores = pred_scores.tolist()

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
