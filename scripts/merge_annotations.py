from __future__ import annotations

import argparse
import gc
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from ny_feast.paths import BASE_PATH, CONFIGS_PATH

ANNOTATIONS_DIR = BASE_PATH / "data" / "annotations"
PROCESSED_DIR = BASE_PATH / "data" / "processed"
CLASSES_CONFIG_PATH = CONFIGS_PATH / "classes_config.yaml"

DEFAULT_SOURCES: tuple[tuple[str, str], ...] = (
    ("lvis", "lvis_v1_train.json"),
    ("lvis", "lvis_v1_val.json"),
    ("coco", "instances_train2017.json"),
    ("coco", "instances_val2017.json"),
)


def load_classes_config(config_path: Path = CLASSES_CONFIG_PATH) -> tuple[dict[int, str], dict[str, dict[str, int]]]:
    """Return (target_id -> name, source -> {raw_name: target_id})."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    classes = {int(idx): name for idx, name in cfg["classes"].items()}
    name_to_target_id = {name: idx for idx, name in classes.items()}

    source_maps: dict[str, dict[str, int]] = {}
    for source in ("coco", "lvis"):
        mapping: dict[str, int] = {}
        for target_name, raw_names in cfg["sources"][source].items():
            target_id = name_to_target_id[target_name]
            for raw_name in raw_names:
                if raw_name in mapping:
                    raise ValueError(f"Duplicate category '{raw_name}' in source '{source}'")
                mapping[raw_name] = target_id
        source_maps[source] = mapping

    return classes, source_maps


def bbox_iou_xywh(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU between two boxes in [x, y, w, h] format."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0

    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def clip_bbox_xywh(bbox: list[float], img_w: float, img_h: float, min_side: float) -> list[float] | None:
    """Clip [x, y, w, h] to [0, img_w] x [0, img_h] and drop degenerate/tiny boxes."""
    x, y, w, h = bbox
    if w <= 0.0 or h <= 0.0:
        return None

    x1 = max(0.0, min(float(x), img_w))
    y1 = max(0.0, min(float(y), img_h))
    x2 = max(0.0, min(float(x + w), img_w))
    y2 = max(0.0, min(float(y + h), img_h))
    nw, nh = x2 - x1, y2 - y1

    if nw < min_side or nh < min_side:
        return None

    return [round(x1, 2), round(y1, 2), round(nw, 2), round(nh, 2)]


def _extract_rel_path(img: dict[str, Any]) -> str:
    coco_url = img.get("coco_url")
    if coco_url:
        return "/".join(coco_url.split("/")[-2:])
    return img["file_name"]


def merge_annotations(
    annotations_dir: Path = ANNOTATIONS_DIR,
    output_path: Path = PROCESSED_DIR / "coco_lvis_pool.json",
    config_path: Path = CLASSES_CONFIG_PATH,
    min_box_side: float = 12.0,
    iou_dedup_thr: float = 0.75,
    max_same_class_per_img: int = 20,
) -> dict[str, Any]:
    """Merge LVIS v1 (train+val) and COCO 2017 (train+val) into one clean pool JSON."""
    classes, source_maps = load_classes_config(config_path)

    images_meta: dict[int, dict[str, Any]] = {}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    stats = Counter()
    checked_missing: set[str] = set()

    for source, filename in DEFAULT_SOURCES:
        file_path = annotations_dir / filename
        print(f"Loading {file_path.name} ({source})...")
        with open(file_path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        name_map = source_maps[source]
        cat_id_to_target = {
            cat["id"]: name_map[cat["name"]]
            for cat in raw["categories"]
            if cat["name"] in name_map
        }

        if source not in checked_missing:
            found_names = {cat["name"] for cat in raw["categories"]}
            missing = sorted(set(name_map) - found_names)
            if missing:
                print(f"  [WARN] [{source}] missing in JSON categories: {missing}")
            checked_missing.add(source)

        for img in raw["images"]:
            img_id = int(img["id"])
            if img_id not in images_meta:
                images_meta[img_id] = {
                    "id": img_id,
                    "file_name": _extract_rel_path(img),
                    "width": int(img["width"]),
                    "height": int(img["height"]),
                    "source": "coco_lvis",
                }

        added = 0
        skipped_crowd = 0
        skipped_tiny = 0
        skipped_dedup = 0

        for ann in raw["annotations"]:
            target_id = cat_id_to_target.get(ann["category_id"])
            if target_id is None:
                continue

            if ann.get("iscrowd", 0) == 1:
                skipped_crowd += 1
                continue

            img_id = int(ann["image_id"])
            meta = images_meta.get(img_id)
            if meta is None:
                stats["skipped_missing_img"] += 1
                continue

            bbox = clip_bbox_xywh(ann["bbox"], meta["width"], meta["height"], min_box_side)
            if bbox is None:
                skipped_tiny += 1
                continue

            if source == "coco":
                existing = anns_by_img.get(img_id)
                if existing and any(
                    prev["source"] == "lvis" and bbox_iou_xywh(bbox, prev["bbox"]) >= iou_dedup_thr
                    for prev in existing
                ):
                    skipped_dedup += 1
                    continue

            anns_by_img[img_id].append(
                {
                    "image_id": img_id,
                    "category_id": target_id,
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "source": source,
                }
            )
            added += 1

        print(
            f"  added={added}, crowd={skipped_crowd}, tiny/degen={skipped_tiny}, "
            f"dedup_vs_lvis={skipped_dedup}"
        )
        stats[f"{source}_added"] += added
        stats["skipped_crowd"] += skipped_crowd
        stats["skipped_tiny"] += skipped_tiny
        stats["skipped_dedup"] += skipped_dedup

        del raw
        gc.collect()

    final_images: list[dict[str, Any]] = []
    final_annotations: list[dict[str, Any]] = []
    dropped_stalls = 0
    ann_id = 1

    for img_id in sorted(anns_by_img):
        img_anns = anns_by_img[img_id]
        if not img_anns:
            continue

        class_counts = Counter(a["category_id"] for a in img_anns)
        if max_same_class_per_img > 0 and max(class_counts.values()) > max_same_class_per_img:
            dropped_stalls += 1
            continue

        final_images.append(images_meta[img_id])
        for ann in img_anns:
            final_annotations.append({"id": ann_id, **ann})
            ann_id += 1

    categories = [
        {"id": idx, "name": classes[idx], "supercategory": ""}
        for idx in sorted(classes)
    ]

    result = {
        "info": {
            "description": "Merged LVIS v1 + COCO 2017 clean pool",
            "min_box_side": min_box_side,
            "iou_dedup_thr": iou_dedup_thr,
            "max_same_class_per_img": max_same_class_per_img,
        },
        "licenses": [],
        "categories": categories,
        "images": final_images,
        "annotations": final_annotations,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f)

    _verify_and_print_summary(result, classes, dropped_stalls, stats, output_path)
    return result


def _verify_and_print_summary(
    data: dict[str, Any],
    classes: dict[int, str],
    dropped_stalls: int,
    stats: Counter,
    output_path: Path,
) -> None:
    img_ids = [im["id"] for im in data["images"]]
    ann_ids = [a["id"] for a in data["annotations"]]
    assert len(img_ids) == len(set(img_ids)), "Duplicate image IDs found!"
    assert len(ann_ids) == len(set(ann_ids)), "Duplicate annotation IDs found!"

    valid_cat_ids = set(classes)
    box_total = Counter()
    box_lvis = Counter()
    box_coco = Counter()
    img_sets: dict[int, set[int]] = defaultdict(set)

    for a in data["annotations"]:
        cid = a["category_id"]
        assert cid in valid_cat_ids, f"Invalid category_id: {cid}"
        box_total[cid] += 1
        img_sets[cid].add(a["image_id"])
        if a["source"] == "lvis":
            box_lvis[cid] += 1
        else:
            box_coco[cid] += 1

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved: {output_path} ({size_mb:.1f} MB)")
    print(
        f"Images: {len(data['images'])}, Annotations: {len(data['annotations'])}, "
        f"Dropped stalls: {dropped_stalls}, Deduped COCO boxes: {stats['skipped_dedup']}"
    )
    print(f"\n{'class':<11} | {'boxes':>7} | {'images':>6} | {'lvis':>7} | {'coco':>7}")
    print("-" * 52)
    for cid in sorted(classes):
        print(
            f"{classes[cid]:<11} | {box_total[cid]:>7} | {len(img_sets[cid]):>6} | "
            f"{box_lvis[cid]:>7} | {box_coco[cid]:>7}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge LVIS v1 and COCO 2017 annotations.")
    parser.add_argument("--annotations-dir", type=Path, default=ANNOTATIONS_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR / "coco_lvis_pool.json")
    parser.add_argument("--config", type=Path, default=CLASSES_CONFIG_PATH)
    parser.add_argument("--min-box-side", type=float, default=12.0)
    parser.add_argument("--iou-dedup-thr", type=float, default=0.75)
    parser.add_argument("--max-same-class-per-img", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_annotations(
        annotations_dir=args.annotations_dir,
        output_path=args.output,
        config_path=args.config,
        min_box_side=args.min_box_side,
        iou_dedup_thr=args.iou_dedup_thr,
        max_same_class_per_img=args.max_same_class_per_img,
    )


if __name__ == "__main__":
    main()
