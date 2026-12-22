#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit M3FD RGB-T pairs and build leak-free 0-indexed COCO JSONs using M3FD-zxSplit."""

import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

CATEGORIES = [
    {"id": 0, "name": "People", "supercategory": "person"},
    {"id": 1, "name": "Car", "supercategory": "vehicle"},
    {"id": 2, "name": "Bus", "supercategory": "vehicle"},
    {"id": 3, "name": "Motorcycle", "supercategory": "vehicle"},
    {"id": 4, "name": "Lamp", "supercategory": "traffic"},
    {"id": 5, "name": "Truck", "supercategory": "vehicle"},
]
CAT_NAME_TO_ID = {c["name"]: c["id"] for c in CATEGORIES}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args():
    p = argparse.ArgumentParser(description="Audit M3FD and generate 0-indexed COCO JSONs.")
    p.add_argument("--data-root", type=Path, default=Path("./data/M3FD"))
    p.add_argument("--ann-dir", type=Path, default=Path("./annotations/m3fd"))
    p.add_argument("--val-ratio", type=float, default=0.15)
    return p.parse_args()


def read_split_stems(txt_path: Path):
    stems = []
    for line in txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s:
            stems.append(Path(s).stem)
    return stems


def parse_voc_xml(xml_path: Path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size_node = root.find("size")
    xml_w = int(float(size_node.findtext("width", "0"))) if size_node is not None else 0
    xml_h = int(float(size_node.findtext("height", "0"))) if size_node is not None else 0

    objs = []
    unknown_names = Counter()
    bad_boxes = 0
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip()
        if raw_name not in CAT_NAME_TO_ID:
            unknown_names[raw_name] += 1
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            bad_boxes += 1
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        w = xmax - xmin
        h = ymax - ymin
        if w <= 0.0 or h <= 0.0:
            bad_boxes += 1
            continue
        objs.append((CAT_NAME_TO_ID[raw_name], raw_name, [xmin, ymin, w, h]))
    return xml_w, xml_h, objs, unknown_names, bad_boxes


def segment_train_stems(train_stems, records):
    """Group train stems into contiguous temporal segments (separated by zxSplit test gaps)."""
    sorted_stems = sorted(train_stems, key=lambda s: int(s) if s.isdigit() else s)
    segments = []
    cur = []
    prev_num = None
    for s in sorted_stems:
        num = int(s) if s.isdigit() else None
        if cur and (num is None or prev_num is None or num != prev_num + 1):
            segments.append(cur)
            cur = []
        cur.append(s)
        prev_num = num
    if cur:
        segments.append(cur)

    # Also build per-segment class histograms
    seg_info = []
    total_counts = Counter()
    for idx, seg in enumerate(segments):
        c = Counter()
        for s in seg:
            for cid, _, _ in records[s]["objs"]:
                c[cid] += 1
                total_counts[cid] += 1
        seg_info.append({"idx": idx, "stems": seg, "n_imgs": len(seg), "cls_counts": c})
    return seg_info, total_counts


def select_val_segments(seg_info, total_counts, n_train_total, val_ratio=0.15):
    """Select whole contiguous segments into val_sub matching class ratios and target image count."""
    target_imgs = int(round(n_train_total * val_ratio))
    target_cls = {cid: total_counts[cid] * val_ratio for cid in range(len(CATEGORIES))}

    # Greedy whole-segment selection minimizing normalized L2 error across class ratios + image count
    selected_idx = set()
    cur_imgs = 0
    cur_cls = Counter()

    def score(cand_imgs, cand_cls):
        img_err = ((cand_imgs - target_imgs) / max(1.0, float(target_imgs))) ** 2
        cls_err = 0.0
        for cid in range(len(CATEGORIES)):
            t = max(1.0, target_cls[cid])
            # Slightly prioritize rare classes (Bus=2, Truck=5, Motorcycle=3)
            w = 1.5 if total_counts[cid] < 2000 else 1.0
            cls_err += w * (((cand_cls[cid] - target_cls[cid]) / t) ** 2)
        return img_err * 2.0 + cls_err / len(CATEGORIES)

    # Avoid giant single segment > 250 imgs dominating alone if smaller segments exist
    while cur_imgs < target_imgs:
        best_i = None
        best_sc = score(cur_imgs, cur_cls)
        for seg in seg_info:
            i = seg["idx"]
            if i in selected_idx:
                continue
            cand_imgs = cur_imgs + seg["n_imgs"]
            if cand_imgs > target_imgs * 1.28 and len(selected_idx) > 0:
                continue
            cand_cls = cur_cls.copy()
            cand_cls.update(seg["cls_counts"])
            sc = score(cand_imgs, cand_cls)
            if sc < best_sc:
                best_sc = sc
                best_i = i
        if best_i is None:
            break
        selected_idx.add(best_i)
        cur_imgs += seg_info[best_i]["n_imgs"]
        cur_cls.update(seg_info[best_i]["cls_counts"])

    val_stems = []
    train_sub_stems = []
    for seg in seg_info:
        if seg["idx"] in selected_idx:
            val_stems.extend(seg["stems"])
        else:
            train_sub_stems.extend(seg["stems"])
    return sorted(train_sub_stems), sorted(val_stems), sorted(selected_idx)


def build_coco_dict(stems, records):
    images = []
    annotations = []
    ann_id = 1
    cls_counts = Counter()
    empty_images = 0

    for img_id, s in enumerate(stems, start=1):
        rec = records[s]
        images.append(
            {
                "id": img_id,
                "file_name": rec["vi_name"],
                "ir_file_name": rec["ir_name"],
                "width": rec["width"],
                "height": rec["height"],
                "stem": s,
            }
        )
        if not rec["objs"]:
            empty_images += 1
        for cid, cname, bbox in rec["objs"]:
            x, y, w, h = bbox
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid,
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "area": round(w * h, 2),
                    "iscrowd": 0,
                }
            )
            ann_id += 1
            cls_counts[cname] += 1

    return {
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
    }, {
        "num_images": len(images),
        "num_annotations": len(annotations),
        "empty_images": empty_images,
        "class_counts": {c["name"]: int(cls_counts[c["name"]]) for c in CATEGORIES},
    }


def main():
    args = parse_args()
    vi_dir = args.data_root / "vi"
    ir_dir = args.data_root / "ir"
    xml_dir = args.data_root / "Annotation"

    assert vi_dir.is_dir() and ir_dir.is_dir() and xml_dir.is_dir(), (
        f"Missing expected dirs under {args.data_root}: vi={vi_dir.is_dir()}, ir={ir_dir.is_dir()}, Annotation={xml_dir.is_dir()}"
    )

    vi_map = {p.stem: p for p in vi_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS}
    ir_map = {p.stem: p for p in ir_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS}
    xml_map = {p.stem: p for p in xml_dir.iterdir() if p.is_file() and p.suffix.lower() == ".xml"}

    assert len(vi_map) == len(ir_map) == len(xml_map), (
        f"Count mismatch: vi={len(vi_map)}, ir={len(ir_map)}, xml={len(xml_map)}"
    )
    assert set(vi_map.keys()) == set(ir_map.keys()) == set(xml_map.keys()), "Stem mismatch between vi/ir/Annotation!"

    resolutions = Counter()
    ext_pairs = Counter()
    unknown_classes = Counter()
    total_bad_boxes = 0
    size_mismatches = 0
    records = {}

    for stem in sorted(vi_map.keys()):
        vp, ip, xp = vi_map[stem], ir_map[stem], xml_map[stem]
        ext_pairs[(vp.suffix.lower(), ip.suffix.lower())] += 1
        with Image.open(vp) as im_v, Image.open(ip) as im_i:
            vw, vh = im_v.size
            iw, ih = im_i.size
            im_v.verify()
            im_i.verify()
        if (vw, vh) != (iw, ih):
            size_mismatches += 1
        resolutions[f"{vw}x{vh}"] += 1

        xml_w, xml_h, objs, unk, bad = parse_voc_xml(xp)
        unknown_classes.update(unk)
        total_bad_boxes += bad
        # Clamp boxes defensively to image dimensions
        cleaned_objs = []
        for cid, cname, (bx, by, bw, bh) in objs:
            x1 = max(0.0, min(float(vw), bx))
            y1 = max(0.0, min(float(vh), by))
            x2 = max(0.0, min(float(vw), bx + bw))
            y2 = max(0.0, min(float(vh), by + bh))
            if x2 - x1 <= 0.0 or y2 - y1 <= 0.0:
                total_bad_boxes += 1
                continue
            cleaned_objs.append((cid, cname, [x1, y1, x2 - x1, y2 - y1]))

        records[stem] = {
            "vi_name": vp.name,
            "ir_name": ip.name,
            "width": vw,
            "height": vh,
            "objs": cleaned_objs,
        }

    if unknown_classes:
        raise RuntimeError(f"Found unexpected class names in XMLs: {dict(unknown_classes)}")
    assert size_mismatches == 0, f"Found {size_mismatches} RGB/IR size mismatches!"

    train_txt = args.ann_dir / "train.txt"
    test_txt = args.ann_dir / "test.txt"
    zx_train = read_split_stems(train_txt)
    zx_test = read_split_stems(test_txt)

    assert len(set(zx_train) & set(zx_test)) == 0, "Overlap between zxSplit train and test!"
    assert set(zx_train) | set(zx_test) == set(records.keys()), "zxSplit union does not equal all stems!"

    seg_info, train_cls_totals = segment_train_stems(zx_train, records)
    train_sub_stems, val_sub_stems, val_seg_ids = select_val_segments(
        seg_info, train_cls_totals, len(zx_train), val_ratio=args.val_ratio
    )
    test_stems = sorted(zx_test)

    assert len(set(train_sub_stems) & set(val_sub_stems)) == 0
    assert len(set(train_sub_stems) & set(test_stems)) == 0
    assert len(set(val_sub_stems) & set(test_stems)) == 0
    assert len(train_sub_stems) + len(val_sub_stems) == len(zx_train)

    split_summaries = {}
    for split_name, stems in [
        ("train_sub", train_sub_stems),
        ("val_sub", val_sub_stems),
        ("test", test_stems),
    ]:
        coco_obj, summary = build_coco_dict(stems, records)
        out_json = args.ann_dir / f"instances_{split_name}.json"
        out_json.write_text(json.dumps(coco_obj, ensure_ascii=False), encoding="utf-8")
        split_summaries[split_name] = summary
        print(f"[SAVED] {out_json}: imgs={summary['num_images']}, anns={summary['num_annotations']}, cls={summary['class_counts']}")

    audit_report = {
        "dataset": "M3FD",
        "split_protocol": "M3FD-zxSplit (2905 train / 1295 test) + contiguous-segment val_sub",
        "data_root": str(args.data_root),
        "total_pairs": len(records),
        "file_extensions": {f"{k[0]}|{k[1]}": v for k, v in ext_pairs.items()},
        "resolutions": dict(resolutions),
        "size_mismatches": size_mismatches,
        "filtered_bad_boxes": total_bad_boxes,
        "categories": CATEGORIES,
        "num_contiguous_train_segments": len(seg_info),
        "val_segment_indices": val_seg_ids,
        "splits": split_summaries,
    }
    report_path = args.ann_dir / "m3fd_audit_report.json"
    report_path.write_text(json.dumps(audit_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[AUDIT_SAVED]", report_path)


if __name__ == "__main__":
    main()
