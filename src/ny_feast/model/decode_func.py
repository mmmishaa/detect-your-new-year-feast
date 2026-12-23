import torch

def decode_boxes(pred_boxes, points, strides):
    pred_boxes = pred_boxes * strides.unsqueeze(-1)
    x1 = points[:, 0] - pred_boxes[:, 0]
    y1 = points[:, 1] - pred_boxes[:, 1]
    x2 = points[:, 0] + pred_boxes[:, 2]
    y2 = points[:, 1] + pred_boxes[:, 3]

    boxes = torch.stack([x1, y1, x2, y2], dim=1)

    return boxes
