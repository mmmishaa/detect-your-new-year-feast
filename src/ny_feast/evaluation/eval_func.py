from collections import defaultdict

def iou(pred_bbox, true_bbox):
    ix1 = max(pred_bbox[0], true_bbox[0])
    iy1 = max(pred_bbox[1], true_bbox[1])
    ix2 = min(pred_bbox[2], true_bbox[2])
    iy2 = min(pred_bbox[3], true_bbox[3])

    area1 = (pred_bbox[2] - pred_bbox[0]) * (pred_bbox[3] - pred_bbox[1])
    area2 = (true_bbox[2] - true_bbox[0]) * (true_bbox[3] - true_bbox[1])

    intersection = max(0, (ix2 - ix1)) * max(0, (iy2 - iy1))
    union = area1 + area2 - intersection

    iou_score = intersection / union if union != 0.0 else 0.0

    return iou_score

def mean_average_precision(classes, gts, preds, iou_threshold, mode="macro"):
    result = {}
    for cls in classes:
        ap = 0
        tp = 0
        fp = 0
        precisions = []
        recalls = []
        preds_cls = sorted(preds[cls], key=lambda x: x["conf"], reverse=True)
        gts_cls = gts[cls]

        if len(gts_cls) == 0:
            result[cls] = None
            continue

        gts_dict = defaultdict(list)
        for gt_prediction in gts_cls:
            gts_dict[gt_prediction["image_id"]].append(gt_prediction["bbox"])

        is_used = set()
        
        for prediction in preds_cls:
            gt_bboxes = gts_dict[prediction["image_id"]]
            best_iou_match = 0
            best_match = None
            for pred_idx, gt_bbox in enumerate(gt_bboxes):
                iou_score = iou(prediction["bbox"], gt_bbox)
                if iou_score >= best_iou_match:
                    best_iou_match = iou_score
                    best_match = (prediction["image_id"], pred_idx)

            if best_match is not None and best_iou_match >= iou_threshold and best_match not in is_used:
                tp += 1
                is_used.add(best_match)
            else:
                fp += 1

            precisions.append(tp / (tp + fp))
            recalls.append(tp / len(gts_cls))

        for i in range(len(precisions) - 2, -1, -1):
            precisions[i] = max(precisions[i], precisions[i + 1])

        prev_r = 0.0
        for p, r in zip(precisions, recalls):
            ap += p * (r - prev_r)
            prev_r = r

        result[cls] = ap

    valid_res = [val for val in result.values() if val is not None] 
    
    return result, sum(valid_res) / len(valid_res) if valid_res else 0.0


