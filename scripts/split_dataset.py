"""Split unified COCO+LVIS pool and train_ny_clean into train_v0, val_v0, and test_ny_tables."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

from ny_feast.paths import BASE_PATH, CONFIGS_PATH

ANNOTATIONS_DIR = BASE_PATH / "data" / "annotations"
PROCESSED_DIR = BASE_PATH / "data" / "processed"
CLASSES_CONFIG_PATH = CONFIGS_PATH / "classes_config.yaml"


def load_classes(config_path: Path = CLASSES_CONFIG_PATH) -> dict[int, str]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {int(idx): name for idx, name in cfg["classes"].items()}


def _group_anns_by_image(data: dict[str, Any]) -> dict[int, list[dict[str, Any]]]:
    by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in data["annotations"]:
        by_img[int(ann["image_id"])].append(ann)
    return by_img


def _remap_ny_dataset(
    data: dict[str, Any],
    classes: dict[int, str],
    source_label: str,
) -> tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    name_to_target = {name: idx for idx, name in classes.items()}
    raw_id_to_target = {
        int(cat["id"]): name_to_target[cat["name"]]
        for cat in data["categories"]
    }

    images: list[dict[str, Any]] = []
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    raw_by_img = _group_anns_by_image(data)

    for img in data["images"]:
        img_id = int(img["id"])
        img_anns = raw_by_img.get(img_id, [])
        if not img_anns:
            continue

        images.append(
            {
                "id": img_id,
                "orig_image_id": img_id,
                "file_name": img["file_name"],
                "width": int(img["width"]),
                "height": int(img["height"]),
                "source": source_label,
            }
        )
        for ann in img_anns:
            bbox = [round(float(v), 2) for v in ann["bbox"]]
            anns_by_img[img_id].append(
                {
                    "image_id": img_id,
                    "category_id": raw_id_to_target[int(ann["category_id"])],
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "source": source_label,
                }
            )

    return images, anns_by_img


def _stratified_val_split(
    images: list[dict[str, Any]],
    anns_by_img: dict[int, list[dict[str, Any]]],
    val_size: int,
    seed: int,
    max_class_frac: float = 0.25,
    min_per_class: int = 1,
    prefer_prefix: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Greedy rare-first image-level stratified split."""
    rng = random.Random(seed)

    img_classes: dict[int, set[int]] = {
        im["id"]: {a["category_id"] for a in anns_by_img[im["id"]]}
        for im in images
    }
    class_to_imgs: dict[int, list[int]] = defaultdict(list)
    for im in images:
        iid = im["id"]
        for cid in img_classes[iid]:
            class_to_imgs[cid].append(iid)

    img_by_id = {im["id"]: im for im in images}

    def _shuffle_with_pref(ids: list[int]) -> list[int]:
        if prefer_prefix is None:
            out = list(ids)
            rng.shuffle(out)
            return out
        pref = [i for i in ids if Path(img_by_id[i]["file_name"]).name.startswith(prefer_prefix)]
        rest = [i for i in ids if not Path(img_by_id[i]["file_name"]).name.startswith(prefer_prefix)]
        rng.shuffle(pref)
        rng.shuffle(rest)
        return pref + rest

    # Per-class target counts proportional to val_size / total, with floor for rare classes.
    total_imgs = len(images)
    base_frac = val_size / total_imgs if total_imgs else 0.0
    class_order = sorted(class_to_imgs, key=lambda c: len(class_to_imgs[c]))

    selected: set[int] = set()
    selected_class_counts = Counter()

    for cid in class_order:
        avail = len(class_to_imgs[cid])
        target = max(min_per_class, round(avail * base_frac))
        target = min(target, max(1, int(avail * max_class_frac)))

        if selected_class_counts[cid] >= target:
            continue

        candidates = _shuffle_with_pref([i for i in class_to_imgs[cid] if i not in selected])
        for iid in candidates:
            if selected_class_counts[cid] >= target or len(selected) >= val_size:
                break
            selected.add(iid)
            for c in img_classes[iid]:
                selected_class_counts[c] += 1

    # Top up to exact val_size if rare-first pass stopped early.
    if len(selected) < val_size:
        remaining = _shuffle_with_pref([im["id"] for im in images if im["id"] not in selected])
        for iid in remaining:
            if len(selected) >= val_size:
                break
            selected.add(iid)
            for c in img_classes[iid]:
                selected_class_counts[c] += 1

    val_imgs = [im for im in images if im["id"] in selected]
    train_imgs = [im for im in images if im["id"] not in selected]
    return train_imgs, val_imgs


def _pack_coco_json(
    description: str,
    classes: dict[int, str],
    parts: list[tuple[list[dict[str, Any]], dict[int, list[dict[str, Any]]]]],
) -> dict[str, Any]:
    categories = [
        {"id": idx, "name": classes[idx], "supercategory": ""}
        for idx in sorted(classes)
    ]
    out_images: list[dict[str, Any]] = []
    out_anns: list[dict[str, Any]] = []
    new_img_id = 1
    new_ann_id = 1

    for imgs, anns_by_img in parts:
        for im in imgs:
            old_id = int(im["id"])
            out_images.append(
                {
                    "id": new_img_id,
                    "orig_image_id": int(im.get("orig_image_id", old_id)),
                    "file_name": im["file_name"],
                    "width": int(im["width"]),
                    "height": int(im["height"]),
                    "source": im["source"],
                }
            )
            for ann in anns_by_img[old_id]:
                out_anns.append(
                    {
                        "id": new_ann_id,
                        "image_id": new_img_id,
                        "category_id": int(ann["category_id"]),
                        "bbox": ann["bbox"],
                        "area": ann["area"],
                        "iscrowd": 0,
                        "source": ann.get("source", im["source"]),
                    }
                )
                new_ann_id += 1
            new_img_id += 1

    return {
        "info": {"description": description},
        "licenses": [],
        "categories": categories,
        "images": out_images,
        "annotations": out_anns,
    }


def _class_stats(
    data: dict[str, Any],
    source_filter: str | None = None,
) -> tuple[int, Counter, dict[int, int]]:
    img_ids = {
        im["id"]
        for im in data["images"]
        if source_filter is None or im["source"] == source_filter
    }
    boxes = Counter()
    img_sets: dict[int, set[int]] = defaultdict(set)
    for ann in data["annotations"]:
        if ann["image_id"] not in img_ids:
            continue
        cid = ann["category_id"]
        boxes[cid] += 1
        img_sets[cid].add(ann["image_id"])
    return len(img_ids), boxes, {k: len(v) for k, v in img_sets.items()}


def _verify_and_print(
    train_v0: dict[str, Any],
    val_v0: dict[str, Any],
    test_ny: dict[str, Any],
    classes: dict[int, str],
) -> None:
    def _files(d: dict[str, Any]) -> set[str]:
        return {im["file_name"] for im in d["images"]}

    tr_f, va_f, te_f = _files(train_v0), _files(val_v0), _files(test_ny)
    assert not (tr_f & va_f), f"Leak train<->val: {len(tr_f & va_f)}"
    assert not (tr_f & te_f), f"Leak train<->test: {len(tr_f & te_f)}"
    assert not (va_f & te_f), f"Leak val<->test: {len(va_f & te_f)}"

    valid_cids = set(classes)
    for name, d in (("train_v0", train_v0), ("val_v0", val_v0), ("test_ny_tables", test_ny)):
        img_ids = {im["id"] for im in d["images"]}
        ann_img_ids = {a["image_id"] for a in d["annotations"]}
        assert img_ids == ann_img_ids, f"{name}: empty or orphaned images found!"
        assert all(a["category_id"] in valid_cids for a in d["annotations"]), f"{name}: bad category_id!"
        assert len(d["images"]) == len(_files(d)), f"{name}: duplicate file_name!"

    n_trg, b_trg, i_trg = _class_stats(train_v0, "coco_lvis")
    n_trn, b_trn, i_trn = _class_stats(train_v0, "train_ny")
    n_vag, b_vag, i_vag = _class_stats(val_v0, "coco_lvis")
    n_van, b_van, i_van = _class_stats(val_v0, "train_ny")
    n_te, b_te, i_te = _class_stats(test_ny)

    print(
        f"\nSplit sizes: "
        f"train_v0={len(train_v0['images'])} (gen={n_trg}, ny={n_trn}) | "
        f"val_v0={len(val_v0['images'])} (gen={n_vag}, ny={n_van}) | "
        f"test_ny={n_te}"
    )
    print("Leak checks: train∩val=0, train∩test=0, val∩test=0")

    header = (
        f"\n{'class':<10} | {'train_gen (b/i)':>15} | {'train_ny (b/i)':>14} | "
        f"{'val_gen (b/i)':>13} | {'val_ny (b/i)':>12} | {'test_ny (b/i)':>13}"
    )
    print(header)
    print("-" * len(header))
    for cid in sorted(classes):
        print(
            f"{classes[cid]:<10} | "
            f"{str(b_trg[cid]) + '/' + str(i_trg.get(cid, 0)):>15} | "
            f"{str(b_trn[cid]) + '/' + str(i_trn.get(cid, 0)):>14} | "
            f"{str(b_vag[cid]) + '/' + str(i_vag.get(cid, 0)):>13} | "
            f"{str(b_van[cid]) + '/' + str(i_van.get(cid, 0)):>12} | "
            f"{str(b_te[cid]) + '/' + str(i_te.get(cid, 0)):>13}"
        )


def split_dataset(
    pool_path: Path = PROCESSED_DIR / "coco_lvis_pool.json",
    train_ny_path: Path = ANNOTATIONS_DIR / "train_ny_clean.json",
    test_ny_path: Path = ANNOTATIONS_DIR / "val_ny_tables_clean.json",
    output_dir: Path = PROCESSED_DIR,
    config_path: Path = CLASSES_CONFIG_PATH,
    val_general_size: int = 700,
    val_general_min_per_class: int = 20,
    val_ny_size: int = 32,
    seed: int = 42,
) -> None:
    classes = load_classes(config_path)

    with open(pool_path, "r", encoding="utf-8") as f:
        pool_data = json.load(f)
    with open(train_ny_path, "r", encoding="utf-8") as f:
        train_ny_raw = json.load(f)
    with open(test_ny_path, "r", encoding="utf-8") as f:
        test_ny_raw = json.load(f)

    pool_imgs = pool_data["images"]
    pool_anns = _group_anns_by_image(pool_data)
    train_gen_imgs, val_gen_imgs = _stratified_val_split(
        pool_imgs,
        pool_anns,
        val_size=val_general_size,
        seed=seed,
        max_class_frac=0.25,
        min_per_class=val_general_min_per_class,
    )

    ny_imgs, ny_anns = _remap_ny_dataset(train_ny_raw, classes, source_label="train_ny")
    train_ny_imgs, val_ny_imgs = _stratified_val_split(
        ny_imgs,
        ny_anns,
        val_size=val_ny_size,
        seed=seed,
        max_class_frac=0.25,
        min_per_class=4,
        prefer_prefix="general_",
    )

    test_ny_imgs, test_ny_anns = _remap_ny_dataset(test_ny_raw, classes, source_label="ny_test")

    train_v0 = _pack_coco_json(
        "ny-feast train_v0 (COCO+LVIS + train_ny)",
        classes,
        [(train_gen_imgs, pool_anns), (train_ny_imgs, ny_anns)],
    )
    val_v0 = _pack_coco_json(
        "ny-feast val_v0 (val_general + val_ny)",
        classes,
        [(val_gen_imgs, pool_anns), (val_ny_imgs, ny_anns)],
    )
    test_ny = _pack_coco_json(
        "ny-feast golden test_ny_tables (76 untouched tables)",
        classes,
        [(test_ny_imgs, test_ny_anns)],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in (
        ("train_v0.json", train_v0),
        ("val_v0.json", val_v0),
        ("test_ny_tables.json", test_ny),
    ):
        out_path = output_dir / filename
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"Saved: {out_path} ({size_mb:.2f} MB)")

    _verify_and_print(train_v0, val_v0, test_ny, classes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split merged pool and NY annotations into v0 splits.")
    parser.add_argument("--pool", type=Path, default=PROCESSED_DIR / "coco_lvis_pool.json")
    parser.add_argument("--train-ny", type=Path, default=ANNOTATIONS_DIR / "train_ny_clean.json")
    parser.add_argument("--test-ny", type=Path, default=ANNOTATIONS_DIR / "val_ny_tables_clean.json")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--config", type=Path, default=CLASSES_CONFIG_PATH)
    parser.add_argument("--val-general-size", type=int, default=700)
    parser.add_argument("--val-general-min-per-class", type=int, default=20)
    parser.add_argument("--val-ny-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_dataset(
        pool_path=args.pool,
        train_ny_path=args.train_ny,
        test_ny_path=args.test_ny,
        output_dir=args.output_dir,
        config_path=args.config,
        val_general_size=args.val_general_size,
        val_general_min_per_class=args.val_general_min_per_class,
        val_ny_size=args.val_ny_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
