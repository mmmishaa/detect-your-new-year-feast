import torch
from torchvision.ops import batched_nms

def decode_boxes(pred_boxes, points, strides):
    pred_boxes = pred_boxes * strides.unsqueeze(-1)
    x1 = points[:, 0] - pred_boxes[:, 0]
    y1 = points[:, 1] - pred_boxes[:, 1]
    x2 = points[:, 0] + pred_boxes[:, 2]
    y2 = points[:, 1] + pred_boxes[:, 3]

    boxes = torch.stack([x1, y1, x2, y2], dim=1)

    return boxes

def box_checking(reg_boxes, img_h, img_w):
    reg_boxes[:, 0] = torch.clamp(reg_boxes[:, 0], min=0, max=img_w)
    reg_boxes[:, 1] = torch.clamp(reg_boxes[:, 1], min=0, max=img_h)
    reg_boxes[:, 2] = torch.clamp(reg_boxes[:, 2], min=0, max=img_w)
    reg_boxes[:, 3] = torch.clamp(reg_boxes[:, 3], min=0, max=img_h)

    valid_boxes_bool = (reg_boxes[:, 0] < reg_boxes[:, 2]) & (reg_boxes[:, 1] < reg_boxes[:, 3])
    reg_boxes = reg_boxes[valid_boxes_bool]

    return reg_boxes, valid_boxes_bool

def decode_and_nms(cls_all, reg_all, ctr_all, points, strides, score_thresh, nms_iou_threshold, img_h, img_w, max_boxes=100):
    output_list = []
    ctr_iter = [None] * cls_all.shape[0] if ctr_all is None else ctr_all
    for cls_logits, reg_ltrb, ctr_logit in zip(cls_all, reg_all, ctr_iter):
        reg_boxes = decode_boxes(reg_ltrb, points, strides)

        if ctr_all is None:
            scores = torch.sigmoid(cls_logits)
        else:
            scores = torch.sqrt(torch.sigmoid(cls_logits) * torch.sigmoid(ctr_logit))
            
        scores_valid_bool = scores > score_thresh

        row_ids, col_ids = torch.where(scores_valid_bool)

        scores_valid = scores[row_ids, col_ids]
        reg_boxes_valid = reg_boxes[row_ids]

        reg_boxes_out, reg_boxes_valid_bool = box_checking(reg_boxes_valid, img_h, img_w)
        scores_out = scores_valid[reg_boxes_valid_bool]
        labels_out = col_ids[reg_boxes_valid_bool]

        if labels_out.numel() == 0:
            output = {
                "boxes": reg_boxes_out,
                "labels": labels_out,
                "scores": scores_out
            }
            output_list.append(output)
            continue
        
        nms_boxes_ids = batched_nms(boxes=reg_boxes_out, scores=scores_out, idxs=labels_out, iou_threshold=nms_iou_threshold)[:max_boxes]

        boxes = reg_boxes_out[nms_boxes_ids]
        scores = scores_out[nms_boxes_ids]
        labels = labels_out[nms_boxes_ids]

        output = {
            "boxes": boxes,
            "labels": labels,
            "scores": scores
        }

        output_list.append(output)

    return output_list
