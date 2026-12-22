from ny_feast.evaluation.metrics import mean_average_precision
import torch
from tqdm.auto import tqdm

@torch.inference_mode()
def evaluate(model, classes, test_loader, iou_threshold, label_offset, device):
    model.eval()
    gts = {class_id: [] for class_id in classes}
    preds = {class_id: [] for class_id in classes}
    for images, targets in tqdm(test_loader, desc="Evaluation", leave=False):
        images = [img.to(device) for img in images]
        outputs = model(images)
        for output, target in zip(outputs, targets):
            pred_boxes = output["boxes"].detach().cpu().tolist()
            pred_labels = output["labels"].detach().cpu().tolist()
            pred_scores = output["scores"].detach().cpu().tolist()

            true_boxes = target["boxes"].tolist()
            true_labels = target["labels"].tolist()
            image_id = target["image_id"]

            for box, label, score in zip(pred_boxes, pred_labels, pred_scores):
                preds[label - label_offset].append({
                    "image_id": image_id,
                    "conf": score,
                    "bbox": box
                })

            for box, label in zip(true_boxes, true_labels):
                gts[label - label_offset].append({
                    "image_id": image_id,
                    "bbox": box
                })

    per_class_ap, m_ap = mean_average_precision(classes=classes, gts=gts, preds=preds, iou_threshold=iou_threshold)
    return per_class_ap, m_ap


