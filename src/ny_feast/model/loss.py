import torch
import torch.nn as nn
from torchvision.ops import sigmoid_focal_loss, generalized_box_iou_loss
from torch.nn import BCEWithLogitsLoss
from ny_feast.model.decode_func import decode_boxes

def assign_targets(points, strides, gt_boxes, gt_labels, size_ranges, num_classes, valid_radius=1.5):
    if len(gt_boxes) == 0:
        pos_mask = torch.zeros((points.shape[0],), dtype=torch.bool, device=points.device)
        target_cls = torch.zeros((points.shape[0], num_classes), dtype=torch.float32, device=points.device)
        target_boxes = torch.zeros((0, 4), dtype=torch.float32, device=points.device)
        target_ctr = torch.zeros((0,), dtype=torch.float32, device=points.device)

        return pos_mask, target_cls, target_boxes, target_ctr

    xc = points[:, 0].unsqueeze(1) # (N, 1)
    yc = points[:, 1].unsqueeze(1) # (N, 1)

    gt_boxes_x1 = gt_boxes[:, 0].unsqueeze(0) # (1, G)
    gt_boxes_y1 = gt_boxes[:, 1].unsqueeze(0) # (1, G)
    gt_boxes_x2 = gt_boxes[:, 2].unsqueeze(0) # (1, G)
    gt_boxes_y2 = gt_boxes[:, 3].unsqueeze(0) # (1, G)

    max_sizes = torch.zeros_like(strides)
    min_sizes = torch.zeros_like(strides)

    for s, (low, high) in size_ranges.items():
        mask = (strides == s)
        max_sizes[mask] = high
        min_sizes[mask] = low

    l = xc - gt_boxes_x1
    r = -(xc - gt_boxes_x2)
    t = yc - gt_boxes_y1
    b = -(yc - gt_boxes_y2)

    max_dist = torch.max(torch.stack([l, t, r, b], dim=-1), dim=-1).values # (N, G)

    in_level_check = (max_dist >= min_sizes.unsqueeze(1)) & (max_dist < max_sizes.unsqueeze(1))

    boxes_area = ((gt_boxes_x2 - gt_boxes_x1) * (gt_boxes_y2 - gt_boxes_y1)).expand(points.shape[0], -1) # (N, G) fake!
    boxes_xc, boxes_yc = (gt_boxes_x2 + gt_boxes_x1) / 2, (gt_boxes_y2 + gt_boxes_y1) / 2 # (1, G) (1, G)

    left_check = l > 0 # (N, G)
    right_check = r > 0 # (N, G)
    top_check = t > 0 # (N, G)
    bottom_check = b > 0 # (N, G)

    radius = (valid_radius * strides).unsqueeze(1)
    center_check = (torch.abs(xc - boxes_xc) <= radius) & (torch.abs(yc - boxes_yc) <= radius) # (N, G)

    true_point_mask = left_check & right_check & top_check & bottom_check & center_check & in_level_check # (N, G)
    valid_boxes = torch.where(condition=true_point_mask, input=boxes_area, other=float("+inf"))
    areas, indices = valid_boxes.min(dim=1)

    pos_mask = areas < float("+inf") # (N,)
    target_boxes_ids = indices[pos_mask] # (P,)
    target_boxes = gt_boxes[target_boxes_ids] # (P, 4)

    target_cls = torch.zeros((points.shape[0], num_classes), dtype=torch.float32, device=points.device)
    target_cls[pos_mask, gt_labels[target_boxes_ids]] = 1.0

    l_pos = l[pos_mask, target_boxes_ids]
    r_pos = r[pos_mask, target_boxes_ids]
    t_pos = t[pos_mask, target_boxes_ids]
    b_pos = b[pos_mask, target_boxes_ids]

    target_ctr = torch.sqrt((torch.minimum(l_pos, r_pos) / torch.maximum(l_pos, r_pos).clamp(min=1e-6)) * (torch.minimum(t_pos, b_pos) / torch.maximum(t_pos, b_pos).clamp(min=1e-6)))

    return pos_mask, target_cls, target_boxes, target_ctr

def pairwise_iou(pred_boxes, target_boxes):
    ix1 = torch.maximum(pred_boxes[:, 0], target_boxes[:, 0])
    iy1 = torch.maximum(pred_boxes[:, 1], target_boxes[:, 1])
    ix2 = torch.minimum(pred_boxes[:, 2], target_boxes[:, 2])
    iy2 = torch.minimum(pred_boxes[:, 3], target_boxes[:, 3])

    area1 = (pred_boxes[:, 2] - pred_boxes[:, 0]) * (pred_boxes[:, 3] - pred_boxes[:, 1])
    area2 = (target_boxes[:, 2] - target_boxes[:, 0]) * (target_boxes[:, 3] - target_boxes[:, 1])

    intersection = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)
    union = area1 + area2 - intersection

    iou_score = (intersection / union.clamp(min=1e-6)).clamp(min=0.0, max=1.0)

    return iou_score

def quality_focal_loss(inputs, targets, bce_loss, qfl_beta=2):
    # inputs, targets (B, N, 12)
    cls_loss = (torch.pow(torch.abs(targets - torch.sigmoid(inputs)), qfl_beta) * bce_loss(inputs, targets)).sum()
    return cls_loss

class AnchorFreeLoss(nn.Module):

    def __init__(self, cls_loss_cf, reg_loss_cf, ctr_loss_cf, size_ranges, num_classes, valid_radius, use_qfl=False):

        super().__init__()

        self.use_qfl = use_qfl
        self.cls_loss_cf = cls_loss_cf
        self.reg_loss_cf = reg_loss_cf
        self.ctr_loss_cf = ctr_loss_cf 
        self.size_ranges = size_ranges
        self.num_classes = num_classes
        self.valid_radius = valid_radius

        self.bce_loss_sum = BCEWithLogitsLoss(reduction="sum")
        self.bce_loss_none = BCEWithLogitsLoss(reduction="none")

    def forward(self, preds, targets):
        cls_all = preds["cls"].float()
        reg_all = preds["reg"].float()
        ctr_all = preds["ctr"].float() if preds["ctr"] is not None else None
        points = preds["points"].float()
        strides = preds["strides"].float()

        with torch.autocast(device_type=cls_all.device.type, dtype=torch.float32, enabled=False):
            pos_mask_all = []
            target_cls_all = []
            target_boxes_all = []
            target_ctr_all = []
            points_all = []
            strides_all = []
            for target in targets:
                gt_boxes, gt_labels = target["boxes"], target["labels"]
                pos_mask, target_cls, target_boxes, target_ctr = assign_targets(
                    points, 
                    strides, 
                    gt_boxes, 
                    gt_labels, 
                    self.size_ranges, 
                    self.num_classes, 
                    self.valid_radius
                )
                pos_mask_all.append(pos_mask)
                target_cls_all.append(target_cls)
                target_boxes_all.append(target_boxes)
                target_ctr_all.append(target_ctr)
                points_all.append(points[pos_mask])
                strides_all.append(strides[pos_mask])

            pos_mask_all = torch.stack(pos_mask_all, dim=0)
            target_cls_all = torch.stack(target_cls_all, dim=0)
            target_boxes_all = torch.cat(target_boxes_all, dim=0)
            target_ctr_all = torch.cat(target_ctr_all, dim=0)
            points_all = torch.cat(points_all, dim=0)
            strides_all = torch.cat(strides_all, dim=0)

            total_pos = target_boxes_all.shape[0]

            if self.use_qfl:
                if total_pos == 0:
                    reg_loss = reg_all.sum() * 0.0
                else:
                    pos_reg = reg_all[pos_mask_all]
                    pred_boxes = decode_boxes(pos_reg, points_all, strides_all)

                    reg_loss_per_point = generalized_box_iou_loss(boxes1=pred_boxes, boxes2=target_boxes_all, reduction="none")
                    reg_loss = (reg_loss_per_point * target_ctr_all).sum() / target_ctr_all.sum().clamp(min=1e-6)

                    iou_preds_gts = pairwise_iou(pred_boxes, target_boxes_all).detach()
                    target_cls_all[pos_mask_all] = target_cls_all[pos_mask_all] * iou_preds_gts.unsqueeze(-1)

                cls_loss = quality_focal_loss(inputs=cls_all, targets=target_cls_all, bce_loss=self.bce_loss_none) / max(1, total_pos)

                return {
                    "cls": self.cls_loss_cf * cls_loss,
                    "reg": self.reg_loss_cf * reg_loss
                }   
            
            else:
                cls_loss = sigmoid_focal_loss(inputs=cls_all, targets=target_cls_all, reduction="sum") / max(1, total_pos)
                if total_pos == 0:
                    reg_loss = reg_all.sum() * 0.0
                    ctr_loss = ctr_all.sum() * 0.0
                else:
                    pos_reg = reg_all[pos_mask_all]
                    pred_boxes = decode_boxes(pos_reg, points_all, strides_all)

                    reg_loss_per_point = generalized_box_iou_loss(boxes1=pred_boxes, boxes2=target_boxes_all, reduction="none")
                    reg_loss = (reg_loss_per_point * target_ctr_all).sum() / target_ctr_all.sum().clamp(min=1e-6)
                    ctr_loss = self.bce_loss_sum(ctr_all[pos_mask_all].squeeze(-1), target_ctr_all) / max(1, total_pos)

                return {
                    "cls": self.cls_loss_cf * cls_loss,
                    "reg": self.reg_loss_cf * reg_loss,
                    "ctr": self.ctr_loss_cf * ctr_loss,
                }   