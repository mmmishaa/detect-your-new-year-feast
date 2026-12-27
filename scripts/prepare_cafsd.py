"""Curate CAFSD via 3-bucket filter, download selected images via Git LFS Batch API, and build train_v1.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
import yaml
from huggingface_hub import get_token
from PIL import Image

from merge_annotations import bbox_iou_xywh, clip_bbox_xywh, load_classes_config
from ny_feast.paths import BASE_PATH, CONFIGS_PATH

CAFSD_DIR = BASE_PATH / "data" / "cafsd"
SELECTED_DIR = BASE_PATH / "data" / "cafsd_selected"
SELECTED_ZIP = BASE_PATH / "data" / "cafsd_selected.zip"
PROCESSED_DIR = BASE_PATH / "data" / "processed"
CLASSES_CONFIG_PATH = CONFIGS_PATH / "classes_config.yaml"

LFS_BATCH_URL = "https://huggingface.co/datasets/issai/Central_Asian_Food_Scenes_Dataset.git/info/lfs/objects/batch"
VIDEO_FRAME_RE = re.compile(r"^(.+_mp4)-(\d+)_")


def load_cafsd_mapping(
    config_path: Path,
    data_yaml_path: Path,
) -> tuple[dict[int, str], list[str], dict[int, int], set[int], set[int], set[int]]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        cafsd_yaml = yaml.safe_load(f)

    classes = {int(idx): name for idx, name in cfg["classes"].items()}
    name_to_target = {name: idx for idx, name in classes.items()}
    cafsd_names: list[str] = list(cafsd_yaml["names"])
    cafsd_name_to_id = {name: idx for idx, name in enumerate(cafsd_names)}

    mapped_names: dict[str, int] = {}
    for target_name, raw_names in cfg["sources"]["cafsd"].items():
        target_id = name_to_target[target_name]
        for raw_name in raw_names:
            if raw_name in mapped_names:
                raise ValueError(f"Duplicate mapped CAFSD class: '{raw_name}'")
            mapped_names[raw_name] = target_id

    filt = cfg["cafsd_filter"]
    ignore_names = list(filt["ignore"])
    heavy_ignore_names = list(filt["heavy_ignore"])
    drop_names = list(filt["drop"])

    # Check duplicates within filter lists
    for label, lst in (("ignore", ignore_names), ("heavy_ignore", heavy_ignore_names), ("drop", drop_names)):
        if len(lst) != len(set(lst)):
            dups = [k for k, v in Counter(lst).items() if v > 1]
            raise ValueError(f"Duplicate entries in cafsd_filter.{label}: {dups}")

    s_map = set(mapped_names)
    s_ign = set(ignore_names)
    s_hign = set(heavy_ignore_names)
    s_drop = set(drop_names)

    # Check pairwise disjointness
    buckets = (("mapped", s_map), ("ignore", s_ign), ("heavy_ignore", s_hign), ("drop", s_drop))
    for i in range(len(buckets)):
        n1, a = buckets[i]
        for j in range(i + 1, len(buckets)):
            n2, b = buckets[j]
            inter = a & b
            if inter:
                raise ValueError(f"Overlap between {n1} and {n2}: {sorted(inter)}")

    # Check exact cover of data.yaml
    all_cfg = s_map | s_ign | s_hign | s_drop
    all_yaml = set(cafsd_names)
    missing = sorted(all_yaml - all_cfg)
    extra = sorted(all_cfg - all_yaml)
    if missing or extra:
        raise ValueError(f"CAFSD class partition mismatch! missing={missing}, extra={extra}")

    mapped_id_to_target = {cafsd_name_to_id[n]: tid for n, tid in mapped_names.items()}
    ignore_ids = {cafsd_name_to_id[n] for n in s_ign}
    heavy_ignore_ids = {cafsd_name_to_id[n] for n in s_hign}
    drop_ids = {cafsd_name_to_id[n] for n in s_drop}

    print(
        f"Verified CAFSD 239-class partition: "
        f"mapped={len(mapped_id_to_target)}, ignore={len(ignore_ids)}, "
        f"heavy_ignore={len(heavy_ignore_ids)}, drop={len(drop_ids)} "
        f"(total={len(mapped_id_to_target) + len(ignore_ids) + len(heavy_ignore_ids) + len(drop_ids)})"
    )
    return classes, cafsd_names, mapped_id_to_target, ignore_ids, heavy_ignore_ids, drop_ids


def collect_label_image_pairs(cafsd_root: Path) -> list[tuple[str, Path, Path]]:
    pairs: list[tuple[str, Path, Path]] = []
    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    for split in ("train", "valid", "test"):
        split_dir = cafsd_root / split
        if not split_dir.exists():
            continue
        lbl_dirs = sorted(d for d in split_dir.iterdir() if d.is_dir() and d.name.startswith("labels"))
        for lbl_dir in lbl_dirs:
            img_dir = split_dir / lbl_dir.name.replace("labels", "images", 1)
            if not img_dir.exists():
                continue
            img_map = {p.stem: p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in img_exts}
            for lp in sorted(lbl_dir.glob("*.txt")):
                ip = img_map.get(lp.stem)
                if ip is not None:
                    pairs.append((split, lp, ip))
    return pairs


def is_lfs_pointer(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(64).startswith(b"version https://git-lfs.github.com/spec/v1")


def parse_lfs_pointer(path: Path) -> tuple[str, int]:
    oid = ""
    size = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("oid sha256:"):
            oid = line.split(":", 1)[1].strip()
        elif line.startswith("size "):
            size = int(line.split(" ", 1)[1].strip())
    if not oid or size <= 0:
        raise ValueError(f"Invalid LFS pointer: {path}")
    return oid, size


def fetch_lfs_batch_urls(
    objects: list[dict[str, Any]],
    session: requests.Session,
    batch_size: int = 200,
) -> dict[str, tuple[str, dict[str, str]]]:
    headers = {
        "Accept": "application/vnd.git-lfs+json",
        "Content-Type": "application/vnd.git-lfs+json",
    }
    token = get_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    urls: dict[str, tuple[str, dict[str, str]]] = {}
    for start in range(0, len(objects), batch_size):
        chunk = objects[start : start + batch_size]
        payload = {"operation": "download", "transfers": ["basic"], "objects": chunk}
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = session.post(LFS_BATCH_URL, json=payload, headers=headers, timeout=45)
                resp.raise_for_status()
                data = resp.json()
                for obj in data.get("objects", []):
                    dl = obj.get("actions", {}).get("download")
                    if dl:
                        urls[obj["oid"]] = (dl["href"], dl.get("header", {}))
                break
            except Exception as e:
                last_err = e
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"LFS Batch API failed for chunk {start}:{start+len(chunk)}: {last_err}")
        if (start // batch_size + 1) % 10 == 0 or start + batch_size >= len(objects):
            print(f"  LFS URLs fetched: {len(urls)}/{len(objects)}", flush=True)
    return urls


def download_selected_images(
    candidates: list[dict[str, Any]],
    selected_dir: Path,
    max_workers: int = 24,
) -> int:
    selected_dir.mkdir(parents=True, exist_ok=True)
    to_copy: list[tuple[Path, Path]] = []
    need_dl: list[tuple[str, int, Path]] = []
    oid_map: dict[str, list[Path]] = defaultdict(list)
    oid_size: dict[str, int] = {}
    already_present = 0

    for item in candidates:
        dst = selected_dir / item["dst_name"]
        if dst.exists() and dst.stat().st_size > 512:
            # Verify it's not accidentally a pointer
            if not is_lfs_pointer(dst):
                already_present += 1
                continue
        src: Path = item["img_path"]
        if is_lfs_pointer(src):
            oid, size = parse_lfs_pointer(src)
            if oid not in oid_size:
                oid_size[oid] = size
                need_dl.append((oid, size, dst))
            oid_map[oid].append(dst)
        else:
            to_copy.append((src, dst))

    print(
        f"Image staging: already_present={already_present}, local_copy={len(to_copy)}, "
        f"unique_lfs_downloads={len(need_dl)} (total_targets={sum(len(v) for v in oid_map.values())})",
        flush=True,
    )

    for src, dst in to_copy:
        shutil.copy2(src, dst)

    if not need_dl:
        return 0

    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers * 2, pool_maxsize=max_workers * 2)
    session.mount("https://", adapter)

    objects = [{"oid": oid, "size": size} for oid, size, _ in need_dl]
    print(f"Requesting presigned URLs from Git LFS Batch API ({len(objects)} objects)...", flush=True)
    urls = fetch_lfs_batch_urls(objects, session=session, batch_size=200)

    missing_urls = [oid for oid, _, _ in need_dl if oid not in urls]
    if missing_urls:
        print(f"  [WARN] {len(missing_urls)} OIDs missing download URLs", flush=True)

    t0 = time.time()
    bytes_dl = 0
    done_cnt = 0
    fail_cnt = 0

    def _dl_one(oid: str, expected_size: int) -> tuple[str, int, bool]:
        if oid not in urls:
            return oid, 0, False
        href, hdrs = urls[oid]
        targets = oid_map[oid]
        primary_dst = targets[0]
        tmp_dst = primary_dst.with_suffix(primary_dst.suffix + ".part")
        for attempt in range(3):
            try:
                resp = session.get(href, headers=hdrs, timeout=45)
                resp.raise_for_status()
                content = resp.content
                if len(content) < 256:
                    raise ValueError(f"Tiny payload ({len(content)} bytes)")
                tmp_dst.write_bytes(content)
                tmp_dst.replace(primary_dst)
                for extra_dst in targets[1:]:
                    shutil.copy2(primary_dst, extra_dst)
                return oid, len(content), True
            except Exception:
                if tmp_dst.exists():
                    tmp_dst.unlink()
                time.sleep(1.5 ** attempt)
        return oid, 0, False

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_dl_one, oid, size) for oid, size, _ in need_dl]
        for fut in as_completed(futs):
            _, nbytes, ok = fut.result()
            done_cnt += 1
            if ok:
                bytes_dl += nbytes
            else:
                fail_cnt += 1
            if done_cnt % 1000 == 0 or done_cnt == len(futs):
                elapsed = max(1e-3, time.time() - t0)
                mb = bytes_dl / (1024 * 1024)
                print(
                    f"  Downloaded {done_cnt}/{len(futs)} | {mb:.1f} MB | "
                    f"{mb/elapsed:.2f} MB/s | {done_cnt/elapsed:.1f} imgs/s | fail={fail_cnt}",
                    flush=True,
                )

    return fail_cnt


def dedup_same_class_xywh(
    boxes: list[tuple[int, list[float]]],
    iou_thr: float = 0.85,
) -> tuple[list[tuple[int, list[float]]], int]:
    if len(boxes) <= 1:
        return boxes, 0
    # Sort descending by area so we keep the larger box on near-exact duplicates
    ordered = sorted(boxes, key=lambda x: x[1][2] * x[1][3], reverse=True)
    kept: list[tuple[int, list[float]]] = []
    removed = 0
    for cid, bbox in ordered:
        if any(prev_cid == cid and bbox_iou_xywh(bbox, prev_bbox) >= iou_thr for prev_cid, prev_bbox in kept):
            removed += 1
            continue
        kept.append((cid, bbox))
    return kept, removed


def filter_candidates(
    pairs: list[tuple[str, Path, Path]],
    cafsd_names: list[str],
    mapped_id_to_target: dict[int, int],
    ignore_ids: set[int],
    heavy_ignore_ids: set[int],
    drop_ids: set[int],
    max_frames_per_video: int = 3,
) -> list[dict[str, Any]]:
    stats = Counter()
    drop_reasons = Counter()
    kept_raw: list[dict[str, Any]] = []

    for split, lp, ip in pairs:
        txt = lp.read_text(encoding="utf-8", errors="ignore")
        if txt.startswith("version https://git-lfs.github.com/spec/v1"):
            stats["lfs_pointer_label"] += 1
            continue

        mapped_boxes: list[tuple[int, list[float]]] = []
        heavy_area = 0.0
        heavy_cnt = 0
        has_drop = False
        dropped_on_img = set()

        for line in txt.splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            xc, yc, bw, bh = (float(v) for v in parts[1:5])
            if cid in drop_ids:
                has_drop = True
                dropped_on_img.add(cid)
                continue
            if cid in mapped_id_to_target:
                mapped_boxes.append((mapped_id_to_target[cid], [xc, yc, bw, bh]))
            elif cid in heavy_ignore_ids:
                heavy_cnt += 1
                heavy_area += max(0.0, bw) * max(0.0, bh)
            elif cid in ignore_ids:
                pass
            else:
                raise ValueError(f"Unclassified CAFSD class id={cid} ({cafsd_names[cid]})")

        if has_drop:
            stats["dropped_bucket_c"] += 1
            for dcid in dropped_on_img:
                drop_reasons[cafsd_names[dcid]] += 1
            continue

        if not mapped_boxes:
            stats["dropped_no_mapped"] += 1
            continue

        if heavy_cnt > 0:
            mapped_area = sum(max(0.0, b[2]) * max(0.0, b[3]) for _, b in mapped_boxes)
            if len(mapped_boxes) < 2 or mapped_area < heavy_area:
                stats["dropped_heavy_ignore"] += 1
                continue

        kept_raw.append(
            {
                "split": split,
                "lbl_path": lp,
                "img_path": ip,
                "dst_name": f"{split}_{ip.name}",
                "yolo_boxes": mapped_boxes,
            }
        )

    # Deduplicate 1-fps video frames (keep up to 3 evenly spaced per video group)
    video_groups: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    non_video: list[dict[str, Any]] = []
    for item in kept_raw:
        m = VIDEO_FRAME_RE.match(item["img_path"].stem)
        if m:
            video_groups[m.group(1)].append((int(m.group(2)), item))
        else:
            non_video.append(item)

    final_candidates = list(non_video)
    vid_removed = 0
    for group_name, frames in sorted(video_groups.items()):
        frames.sort(key=lambda x: x[0])
        if len(frames) <= max_frames_per_video:
            final_candidates.extend(item for _, item in frames)
        else:
            n = len(frames)
            idxs = sorted({round(i * (n - 1) / (max_frames_per_video - 1)) for i in range(max_frames_per_video)})
            for idx in idxs:
                final_candidates.append(frames[idx][1])
            vid_removed += n - len(idxs)

    print(f"\nPre-download filter summary (from {len(pairs)} matched pairs):")
    print(f"  Dropped (Bucket C):     {stats['dropped_bucket_c']}")
    print(f"  Dropped (no mapped):    {stats['dropped_no_mapped']}")
    print(f"  Dropped (heavy_ignore): {stats['dropped_heavy_ignore']}")
    print(f"  Dropped (video dedup):  {vid_removed}")
    print(f"  -> KEPT candidates:     {len(final_candidates)}")
    print(f"  By split: {dict(Counter(x['split'] for x in final_candidates))}")
    print("\nTop 15 Bucket C drop reasons (images containing class):")
    for cname, cnt in drop_reasons.most_common(15):
        print(f"  {cname:35s}: {cnt}")

    return final_candidates


def build_cafsd_pool_json(
    candidates: list[dict[str, Any]],
    selected_dir: Path,
    classes: dict[int, str],
    output_path: Path,
    min_box_side: float = 12.0,
    iou_dedup_thr: float = 0.85,
    max_same_class_per_img: int = 20,
) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    out_images: list[dict[str, Any]] = []
    out_anns: list[dict[str, Any]] = []
    meta_by_fname: dict[str, dict[str, str]] = {}
    img_id = 1
    ann_id = 1

    stats = Counter()
    seen_names = set()
    seen_sha256: set[str] = set()

    # Process valid first so cross-split byte-identical duplicates stay in valid if eligible
    ordered_candidates = sorted(
        candidates,
        key=lambda x: (0 if x["split"] == "valid" else 1 if x["split"] == "train" else 2, x["dst_name"]),
    )

    for item in ordered_candidates:
        dst_name = item["dst_name"]
        img_file = selected_dir / dst_name
        if not img_file.exists():
            stats["missing_file"] += 1
            continue
        if dst_name in seen_names:
            raise ValueError(f"Duplicate dst_name: {dst_name}")

        raw_bytes = img_file.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        if digest in seen_sha256:
            stats["sha256_duplicate"] += 1
            img_file.unlink(missing_ok=True)
            continue

        try:
            with Image.open(img_file) as im:
                w, h = im.size
                im.verify()
        except Exception:
            stats["corrupt_image"] += 1
            img_file.unlink(missing_ok=True)
            continue

        pixel_boxes: list[tuple[int, list[float]]] = []
        for target_cid, (xc, yc, bw, bh) in item["yolo_boxes"]:
            x1 = (xc - bw / 2.0) * w
            y1 = (yc - bh / 2.0) * h
            bw_px = bw * w
            bh_px = bh * h
            clipped = clip_bbox_xywh([x1, y1, bw_px, bh_px], float(w), float(h), min_box_side)
            if clipped is None:
                stats["tiny_or_degen_box"] += 1
                continue
            pixel_boxes.append((target_cid, clipped))

        pixel_boxes, dedup_rm = dedup_same_class_xywh(pixel_boxes, iou_thr=iou_dedup_thr)
        stats["dedup_same_class"] += dedup_rm

        if not pixel_boxes:
            stats["empty_after_clip"] += 1
            img_file.unlink(missing_ok=True)
            continue

        class_counts = Counter(cid for cid, _ in pixel_boxes)
        if max_same_class_per_img > 0 and max(class_counts.values()) > max_same_class_per_img:
            stats["dropped_stall_cap"] += 1
            img_file.unlink(missing_ok=True)
            continue

        seen_names.add(dst_name)
        seen_sha256.add(digest)
        m = VIDEO_FRAME_RE.match(item["img_path"].stem)
        meta_by_fname[dst_name] = {
            "cafsd_split": item["split"],
            "sha256": digest,
            "video_group": m.group(1) if m else "",
        }
        out_images.append(
            {
                "id": img_id,
                "orig_image_id": img_id,
                "file_name": dst_name,
                "width": int(w),
                "height": int(h),
                "source": "cafsd",
            }
        )
        for target_cid, bbox in pixel_boxes:
            out_anns.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(target_cid),
                    "bbox": bbox,
                    "area": round(bbox[2] * bbox[3], 2),
                    "iscrowd": 0,
                    "source": "cafsd",
                }
            )
            ann_id += 1
        img_id += 1

    categories = [{"id": idx, "name": classes[idx], "supercategory": ""} for idx in sorted(classes)]
    result = {
        "info": {
            "description": "Curated CAFSD pool (3-bucket visual audit filter, video-deduped, SHA-256 deduped)",
            "min_box_side": min_box_side,
            "iou_dedup_thr": iou_dedup_thr,
            "max_same_class_per_img": max_same_class_per_img,
        },
        "licenses": [],
        "categories": categories,
        "images": out_images,
        "annotations": out_anns,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f)

    print(
        f"\nSaved {output_path}: images={len(out_images)}, anns={len(out_anns)} | "
        f"sha256_dup={stats['sha256_duplicate']}, missing={stats['missing_file']}, "
        f"corrupt={stats['corrupt_image']}, empty_after_clip={stats['empty_after_clip']}, "
        f"stall_cap={stats['dropped_stall_cap']}, tiny_boxes={stats['tiny_or_degen_box']}, "
        f"dedup_boxes={stats['dedup_same_class']}"
    )
    return result, meta_by_fname


def split_cafsd_train_val(
    cafsd_pool: dict[str, Any],
    meta_by_fname: dict[str, dict[str, str]],
    classes: dict[int, str],
    val_size: int = 500,
    seed: int = 42,
    min_per_class: int = 20,
    max_class_frac: float = 0.6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Carve leak-free stratified val_cafsd strictly from CAFSD valid, isolating video groups."""
    rng = random.Random(seed)
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in cafsd_pool["annotations"]:
        anns_by_img[int(ann["image_id"])].append(ann)

    # Identify video groups present in train/test so we never put a shared video group in val
    non_val_video_groups = {
        meta_by_fname[im["file_name"]]["video_group"]
        for im in cafsd_pool["images"]
        if meta_by_fname[im["file_name"]]["cafsd_split"] != "valid"
        and meta_by_fname[im["file_name"]]["video_group"]
    }

    eligible_val_imgs: list[dict[str, Any]] = []
    skipped_cross_video = 0
    for im in cafsd_pool["images"]:
        meta = meta_by_fname[im["file_name"]]
        if meta["cafsd_split"] != "valid":
            continue
        vg = meta["video_group"]
        if vg and vg in non_val_video_groups:
            skipped_cross_video += 1
            continue
        eligible_val_imgs.append(im)

    if len(eligible_val_imgs) < val_size:
        raise ValueError(f"Only {len(eligible_val_imgs)} eligible valid images for val_size={val_size}")

    img_classes = {
        im["id"]: {a["category_id"] for a in anns_by_img[im["id"]]}
        for im in eligible_val_imgs
    }
    class_to_imgs: dict[int, list[int]] = defaultdict(list)
    for im in eligible_val_imgs:
        for cid in img_classes[im["id"]]:
            class_to_imgs[cid].append(im["id"])

    base_frac = val_size / len(eligible_val_imgs)
    class_order = sorted(class_to_imgs, key=lambda c: len(class_to_imgs[c]))

    selected: set[int] = set()
    selected_class_counts = Counter()

    for cid in class_order:
        avail = len(class_to_imgs[cid])
        target = max(min_per_class, round(avail * base_frac))
        target = min(target, max(1, int(avail * max_class_frac)))
        if selected_class_counts[cid] >= target:
            continue
        cands = [i for i in class_to_imgs[cid] if i not in selected]
        rng.shuffle(cands)
        for iid in cands:
            if selected_class_counts[cid] >= target or len(selected) >= val_size:
                break
            selected.add(iid)
            for c in img_classes[iid]:
                selected_class_counts[c] += 1

    if len(selected) < val_size:
        rem = [im["id"] for im in eligible_val_imgs if im["id"] not in selected]
        rng.shuffle(rem)
        for iid in rem:
            if len(selected) >= val_size:
                break
            selected.add(iid)
            for c in img_classes[iid]:
                selected_class_counts[c] += 1

    def _subset(img_list: list[dict[str, Any]], desc: str) -> dict[str, Any]:
        sub_anns: list[dict[str, Any]] = []
        for im in img_list:
            sub_anns.extend(anns_by_img[int(im["id"])])
        return {
            "info": {"description": desc},
            "licenses": [],
            "categories": cafsd_pool["categories"],
            "images": img_list,
            "annotations": sub_anns,
        }

    val_imgs = [im for im in cafsd_pool["images"] if im["id"] in selected]
    val_vgs = {
        meta_by_fname[im["file_name"]]["video_group"]
        for im in val_imgs
        if meta_by_fname[im["file_name"]]["video_group"]
    }
    train_imgs = []
    dropped_val_siblings = 0
    for im in cafsd_pool["images"]:
        if im["id"] in selected:
            continue
        vg = meta_by_fname[im["file_name"]]["video_group"]
        if vg and vg in val_vgs:
            dropped_val_siblings += 1
            continue
        train_imgs.append(im)

    # Strict SHA-256 and video-group isolation assertions
    val_shas = {meta_by_fname[im["file_name"]]["sha256"] for im in val_imgs}
    train_shas = {meta_by_fname[im["file_name"]]["sha256"] for im in train_imgs}
    assert not (val_shas & train_shas), f"SHA-256 leak train<->val CAFSD: {len(val_shas & train_shas)}"

    train_vgs = {
        meta_by_fname[im["file_name"]]["video_group"]
        for im in train_imgs
        if meta_by_fname[im["file_name"]]["video_group"]
    }
    assert not (val_vgs & train_vgs), f"Video group leak train<->val CAFSD: {val_vgs & train_vgs}"

    print(
        f"\nCAFSD split: train_cafsd={len(train_imgs)}, val_cafsd={len(val_imgs)} "
        f"(eligible_valid={len(eligible_val_imgs)}, excluded_cross_split_video={skipped_cross_video}, "
        f"dropped_val_video_siblings={dropped_val_siblings})"
    )
    print(f"Leak checks: sha256_overlap=0, video_group_overlap=0")

    return (
        _subset(train_imgs, "CAFSD train split (excluding val_cafsd)"),
        _subset(val_imgs, "CAFSD valid holdout split (val_cafsd)"),
    )


def merge_splits(
    base_json_path: Path,
    cafsd_part: dict[str, Any],
    output_path: Path,
    classes: dict[int, str],
    description: str,
    domain_order: tuple[str, str, str],
) -> dict[str, Any]:
    with open(base_json_path, "r", encoding="utf-8") as f:
        base_data = json.load(f)

    out_images: list[dict[str, Any]] = []
    out_anns: list[dict[str, Any]] = []
    new_img_id = 1
    new_ann_id = 1

    for dataset in (base_data, cafsd_part):
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in dataset["annotations"]:
            anns_by_img[int(ann["image_id"])].append(ann)

        for im in dataset["images"]:
            old_id = int(im["id"])
            img_anns = anns_by_img[old_id]
            if not img_anns:
                raise ValueError(f"Empty image found in {im['source']}: {im['file_name']}")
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
            for ann in img_anns:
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

    # Strict integrity checks
    fnames = [(im["source"], im["file_name"]) for im in out_images]
    assert len(fnames) == len(set(fnames)), f"Duplicate (source, file_name) in {output_path.name}!"
    img_ids = {im["id"] for im in out_images}
    ann_img_ids = {a["image_id"] for a in out_anns}
    assert img_ids == ann_img_ids, f"Image/annotation ID mismatch in {output_path.name}!"
    valid_cids = set(classes)
    assert all(a["category_id"] in valid_cids for a in out_anns), f"Invalid category_id in {output_path.name}!"

    categories = [{"id": idx, "name": classes[idx], "supercategory": ""} for idx in sorted(classes)]
    result = {
        "info": {"description": description},
        "licenses": [],
        "categories": categories,
        "images": out_images,
        "annotations": out_anns,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved {output_path} ({size_mb:.2f} MB): images={len(out_images)}, anns={len(out_anns)}")
    _print_comparison_table(result, classes, domain_order)
    return result


def verify_cross_split_leaks(
    train_v1: dict[str, Any],
    val_v1: dict[str, Any],
    val_v0_path: Path,
    test_ny_path: Path,
) -> None:
    def _keys(d: dict[str, Any]) -> set[tuple[str, str]]:
        return {(im["source"], im["file_name"]) for im in d["images"]}

    def _fnames(d: dict[str, Any]) -> set[str]:
        return {im["file_name"] for im in d["images"]}

    val_v0 = json.loads(val_v0_path.read_text(encoding="utf-8"))
    test_ny = json.loads(test_ny_path.read_text(encoding="utf-8"))

    assert not (_keys(train_v1) & _keys(val_v1)), "Leak: train_v1 <-> val_v1!"
    assert not (_keys(train_v1) & _keys(val_v0)), "Leak: train_v1 <-> val_v0!"
    assert not (_fnames(train_v1) & _fnames(test_ny)), "Leak: train_v1 <-> test_ny_tables!"
    assert not (_fnames(val_v1) & _fnames(test_ny)), "Leak: val_v1 <-> test_ny_tables!"
    print("\nCross-split leak checks PASSED: train_v1∩val_v1=0, train_v1∩val_v0=0, train_v1∩test_ny=0, val_v1∩test_ny=0")


def _print_comparison_table(
    data: dict[str, Any],
    classes: dict[int, str],
    domain_order: tuple[str, str, str],
) -> None:
    by_src_imgs: dict[str, Counter] = defaultdict(Counter)
    by_src_boxes: dict[str, Counter] = defaultdict(Counter)
    src_totals = Counter()
    img_src = {im["id"]: im["source"] for im in data["images"]}
    for im in data["images"]:
        src_totals[im["source"]] += 1

    seen_img_cls: dict[tuple[str, int], set[int]] = defaultdict(set)
    for ann in data["annotations"]:
        src = img_src[ann["image_id"]]
        cid = ann["category_id"]
        by_src_boxes[src][cid] += 1
        seen_img_cls[(src, cid)].add(ann["image_id"])

    for (src, cid), s in seen_img_cls.items():
        by_src_imgs[src][cid] = len(s)

    d0, d1, d2 = domain_order
    print(f"Sources: {dict(src_totals)}")
    hdr = f"{'class':<10} | {d0 + ' (b/i)':>16} | {d1 + ' (b/i)':>14} | {d2 + ' (b/i)':>14} | {'TOTAL (b/i)':>16}"
    print(hdr)
    print("-" * len(hdr))
    for cid in sorted(classes):
        tb = sum(by_src_boxes[s][cid] for s in domain_order)
        ti = sum(by_src_imgs[s][cid] for s in domain_order)
        print(
            f"{classes[cid]:<10} | "
            f"{str(by_src_boxes[d0][cid]) + '/' + str(by_src_imgs[d0][cid]):>16} | "
            f"{str(by_src_boxes[d1][cid]) + '/' + str(by_src_imgs[d1][cid]):>14} | "
            f"{str(by_src_boxes[d2][cid]) + '/' + str(by_src_imgs[d2][cid]):>14} | "
            f"{str(tb) + '/' + str(ti):>16}"
        )


def create_selected_zip(selected_dir: Path, zip_path: Path, keep_names: set[str]) -> None:
    # Ensure exact 1:1 with cafsd_pool.json before zipping
    existing_files = sorted(p for p in selected_dir.iterdir() if p.is_file())
    extras = [p for p in existing_files if p.name not in keep_names]
    for p in extras:
        p.unlink()
    valid_files = [p for p in existing_files if p.name in keep_names]
    assert len(valid_files) == len(keep_names), (
        f"Mismatch between folder ({len(valid_files)}) and cafsd_pool.json ({len(keep_names)})"
    )

    tmp_zip = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in valid_files:
            zf.write(p, arcname=p.name)
    tmp_zip.replace(zip_path)
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nCreated {zip_path}: {len(valid_files)} images, {size_mb:.1f} MB ({size_mb/1024:.2f} GB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Filter CAFSD, download kept images via LFS Batch API, build train_v1.json.")
    parser.add_argument("--cafsd-dir", type=Path, default=CAFSD_DIR)
    parser.add_argument("--selected-dir", type=Path, default=SELECTED_DIR)
    parser.add_argument("--zip-path", type=Path, default=SELECTED_ZIP)
    parser.add_argument("--config", type=Path, default=CLASSES_CONFIG_PATH)
    parser.add_argument("--train-v0", type=Path, default=PROCESSED_DIR / "train_v0.json")
    parser.add_argument("--val-v0", type=Path, default=PROCESSED_DIR / "val_v0.json")
    parser.add_argument("--test-ny", type=Path, default=PROCESSED_DIR / "test_ny_tables.json")
    parser.add_argument("--cafsd-pool", type=Path, default=PROCESSED_DIR / "cafsd_pool.json")
    parser.add_argument("--train-v1", type=Path, default=PROCESSED_DIR / "train_v1.json")
    parser.add_argument("--val-v1", type=Path, default=PROCESSED_DIR / "val_v1.json")
    parser.add_argument("--val-cafsd-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading if images are already staged.")
    parser.add_argument("--dry-run", action="store_true", help="Only run filtering and print stats without downloading.")
    parser.add_argument("--max-workers", type=int, default=24)
    parser.add_argument("--max-frames-per-video", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Sanity-check existing merge_annotations loader still works
    _ = load_classes_config(args.config)

    classes, cafsd_names, mapped_id_to_target, ignore_ids, heavy_ignore_ids, drop_ids = load_cafsd_mapping(
        args.config,
        args.cafsd_dir / "data.yaml",
    )
    pairs = collect_label_image_pairs(args.cafsd_dir / "CAFSD")
    print(f"Found {len(pairs)} matched (label, image) pairs under {args.cafsd_dir / 'CAFSD'}")

    candidates = filter_candidates(
        pairs=pairs,
        cafsd_names=cafsd_names,
        mapped_id_to_target=mapped_id_to_target,
        ignore_ids=ignore_ids,
        heavy_ignore_ids=heavy_ignore_ids,
        drop_ids=drop_ids,
        max_frames_per_video=args.max_frames_per_video,
    )

    if args.dry_run:
        return

    if len(candidates) < 6000:
        raise RuntimeError(
            f"Only {len(candidates)} CAFSD images survived filtering (< 6000 threshold). Stopping for re-plan!"
        )

    if not args.skip_download:
        download_selected_images(candidates, args.selected_dir, max_workers=args.max_workers)
    cafsd_pool, meta_by_fname = build_cafsd_pool_json(candidates, args.selected_dir, classes, args.cafsd_pool)
    train_cafsd, val_cafsd = split_cafsd_train_val(
        cafsd_pool,
        meta_by_fname,
        classes,
        val_size=args.val_cafsd_size,
        seed=args.seed,
    )
    train_v1 = merge_splits(
        args.train_v0,
        train_cafsd,
        args.train_v1,
        classes,
        description="ny-feast train_v1 (COCO+LVIS + train_ny + curated CAFSD train split)",
        domain_order=("coco_lvis", "train_ny", "cafsd"),
    )
    val_v1 = merge_splits(
        args.val_v0,
        val_cafsd,
        args.val_v1,
        classes,
        description="ny-feast val_v1 (val_v0 + leak-free stratified val_cafsd)",
        domain_order=("coco_lvis", "train_ny", "cafsd"),
    )
    verify_cross_split_leaks(train_v1, val_v1, args.val_v0, args.test_ny)
    keep_names = {im["file_name"] for im in train_cafsd["images"]} | {im["file_name"] for im in val_cafsd["images"]}
    create_selected_zip(args.selected_dir, args.zip_path, keep_names)


if __name__ == "__main__":
    main()
