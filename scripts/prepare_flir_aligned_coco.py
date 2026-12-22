#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare standard Zhang et al. FLIR-align-3class_clean dataset for DEIM RGB-T:
  1) Zero-disk symlink mirror in ./data/FLIR_Aligned/{visible,infrared}/{train,test}/
     with unified filenames (infrared .jpeg symlinked as .jpg matching visible filename).
  2) Strict YOLO -> COCO JSON conversion in ./annotations/flir/:
       - instances_test.json       (official 1,013 test pairs, untouched)
       - instances_train_sub.json  (3,629 train pairs)
       - instances_val_sub.json    (last 500 contiguous pairs of train for lower frame leakage)
       - split_manifest.json       (full counts, boundaries, class counts, disjointness assertions)
"""

import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image

SRC_ROOT = Path("<DATASET_ROOT>/FLIR-align-3class_clean")
DST_ROOT = Path("./data/FLIR_Aligned")
ANN_DIR = Path("./annotations/flir")

CATEGORIES = [
    {"id": 0, "name": "person", "supercategory": "object"},
    {"id": 1, "name": "car", "supercategory": "object"},
    {"id": 2, "name": "bicycle", "supercategory": "object"},
]
VALID_CAT_IDS = {0, 1, 2}
VAL_COUNT = 500


def ensure_symlink(src: Path, dst: Path):
    if dst.is_symlink():
        if os.readlink(dst) == str(src):
            return
        dst.unlink()
    elif dst.exists():
        raise RuntimeError(f"Refusing to overwrite non-symlink file: {dst}")
    os.symlink(str(src), str(dst))


def build_split_coco(split_name: str, pairs: list, img_id_start: int = 1, ann_id_start: int = 1):
    images = []
    annotations = []
    cat_counts = Counter()
    skipped_boxes = 0
    bad_cats = 0
    img_id = img_id_start
    ann_id = ann_id_start

    for fname, w, h, lbl_path in pairs:
        images.append({
            "id": img_id,
            "file_name": fname,
            "width": w,
            "height": h,
        })
        txt = lbl_path.read_text(encoding="utf-8", errors="replace").strip()
        if txt:
            for line in txt.splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    skipped_boxes += 1
                    continue
                cid = int(float(parts[0]))
                if cid not in VALID_CAT_IDS:
                    bad_cats += 1
                    continue
                cx, cy, bw, bh = map(float, parts[1:5])
                x1 = (cx - bw * 0.5) * w
                y1 = (cy - bh * 0.5) * h
                x2 = (cx + bw * 0.5) * w
                y2 = (cy + bh * 0.5) * h
                x1 = max(0.0, min(float(w), x1))
                y1 = max(0.0, min(float(h), y1))
                x2 = max(0.0, min(float(w), x2))
                y2 = max(0.0, min(float(h), y2))
                box_w = x2 - x1
                box_h = y2 - y1
                if box_w <= 0.5 or box_h <= 0.5:
                    skipped_boxes += 1
                    continue
                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": [round(x1, 2), round(y1, 2), round(box_w, 2), round(box_h, 2)],
                    "area": round(box_w * box_h, 2),
                    "iscrowd": 0,
                })
                cat_counts[cid] += 1
                ann_id += 1
        img_id += 1

    coco_obj = {
        "info": {
            "description": f"FLIR-align-3class_clean ({split_name})",
            "source": str(SRC_ROOT),
        },
        "licenses": [],
        "categories": CATEGORIES,
        "images": images,
        "annotations": annotations,
    }
    stats = {
        "num_images": len(images),
        "num_annotations": len(annotations),
        "first_file": pairs[0][0] if pairs else None,
        "last_file": pairs[-1][0] if pairs else None,
        "per_category": {CATEGORIES[k]["name"]: int(cat_counts[k]) for k in sorted(VALID_CAT_IDS)},
        "skipped_tiny_or_invalid_boxes": skipped_boxes,
        "invalid_category_boxes": bad_cats,
    }
    return coco_obj, stats, img_id, ann_id


def index_and_symlink(split: str):
    vis_src = SRC_ROOT / "visible" / split
    ir_src = SRC_ROOT / "infrared" / split
    lbl_src = SRC_ROOT / "labels" / split

    vis_dst = DST_ROOT / "visible" / split
    ir_dst = DST_ROOT / "infrared" / split
    vis_dst.mkdir(parents=True, exist_ok=True)
    ir_dst.mkdir(parents=True, exist_ok=True)

    ir_by_stem = {p.stem: p for p in sorted(ir_src.iterdir()) if p.is_file()}
    lbl_by_stem = {p.stem: p for p in sorted(lbl_src.iterdir()) if p.is_file()}

    pairs = []
    size_mismatches = 0
    missing_ir = 0
    missing_lbl = 0

    for vp in sorted(vis_src.iterdir()):
        if not vp.is_file():
            continue
        stem = vp.stem
        if stem not in ir_by_stem:
            missing_ir += 1
            continue
        if stem not in lbl_by_stem:
            missing_lbl += 1
            continue
        ip = ir_by_stem[stem]
        lp = lbl_by_stem[stem]

        with Image.open(vp) as im_v, Image.open(ip) as im_i:
            wv, hv = im_v.size
            wi, hi = im_i.size
        if (wv, hv) != (wi, hi):
            size_mismatches += 1
            continue

        # Unified filename matches visible filename (.jpg)
        fname = vp.name
        ensure_symlink(vp, vis_dst / fname)
        ensure_symlink(ip, ir_dst / fname)
        pairs.append((fname, wv, hv, lp))

    assert missing_ir == 0, f"{split}: missing_ir={missing_ir}"
    assert missing_lbl == 0, f"{split}: missing_lbl={missing_lbl}"
    assert size_mismatches == 0, f"{split}: size_mismatches={size_mismatches}"
    return pairs


def main():
    assert SRC_ROOT.exists(), f"Missing source dataset: {SRC_ROOT}"
    ANN_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== Preparing FLIR-Aligned from {SRC_ROOT} ===")
    train_pairs = index_and_symlink("train")
    test_pairs = index_and_symlink("test")
    print(f"Indexed train={len(train_pairs)}, test={len(test_pairs)}")

    assert len(train_pairs) > VAL_COUNT, f"Not enough train pairs ({len(train_pairs)}) for val={VAL_COUNT}"
    train_sub_pairs = train_pairs[:-VAL_COUNT]
    val_sub_pairs = train_pairs[-VAL_COUNT:]

    s_train = {x[0] for x in train_sub_pairs}
    s_val = {x[0] for x in val_sub_pairs}
    s_test = {x[0] for x in test_pairs}
    assert len(s_train & s_val) == 0, "train_sub / val_sub overlap!"
    assert len(s_train & s_test) == 0, "train_sub / test overlap!"
    assert len(s_val & s_test) == 0, "val_sub / test overlap!"

    train_coco, train_stats, nid, naid = build_split_coco("train_sub", train_sub_pairs, 1, 1)
    val_coco, val_stats, nid, naid = build_split_coco("val_sub", val_sub_pairs, nid, naid)
    test_coco, test_stats, nid, naid = build_split_coco("test", test_pairs, nid, naid)

    assert train_stats["invalid_category_boxes"] == 0, f"Invalid train cats: {train_stats}"
    assert val_stats["invalid_category_boxes"] == 0, f"Invalid val cats: {val_stats}"
    assert test_stats["invalid_category_boxes"] == 0, f"Invalid test cats: {test_stats}"

    (ANN_DIR / "instances_train_sub.json").write_text(json.dumps(train_coco, ensure_ascii=False), encoding="utf-8")
    (ANN_DIR / "instances_val_sub.json").write_text(json.dumps(val_coco, ensure_ascii=False), encoding="utf-8")
    (ANN_DIR / "instances_test.json").write_text(json.dumps(test_coco, ensure_ascii=False), encoding="utf-8")

    # Quick readability assertion on first & last symlink in each split
    for split, pairs in (("train", train_pairs), ("test", test_pairs)):
        for fname in (pairs[0][0], pairs[-1][0]):
            with Image.open(DST_ROOT / "visible" / split / fname) as iv, Image.open(DST_ROOT / "infrared" / split / fname) as ii:
                assert iv.size == ii.size

    manifest = {
        "source_root": str(SRC_ROOT),
        "symlink_root": str(DST_ROOT),
        "annotation_dir": str(ANN_DIR),
        "split_rule": "Official FLIR-align-3class_clean test (1,013) untouched; last 500 contiguous sorted train frames held out as val_sub.",
        "categories": CATEGORIES,
        "disjoint_assertions": {
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
        },
        "splits": {
            "train_sub": train_stats,
            "val_sub": val_stats,
            "test": test_stats,
        },
    }
    manifest_p = ANN_DIR / "split_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("FLIR_ALIGNED_PREP_OK")


if __name__ == "__main__":
    main()
