#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate LLVIP predictions with faster_coco_eval (overall 12 stats + per-sequence stats)."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from faster_coco_eval import COCO, COCOeval_faster


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate LLVIP COCO predictions.")
    p.add_argument("--model-name", type=str, required=True)
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--gt", type=Path, required=True)
    p.add_argument("--pred", type=Path, required=True)
    p.add_argument("--train-log", type=Path, required=True)
    p.add_argument("--jsonl-log", type=Path, required=True)
    p.add_argument("--export-log", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def extract_stats(ev):
    s = [float(x) for x in ev.stats]
    return {
        "AP": round(s[0], 6),
        "AP50": round(s[1], 6),
        "AP75": round(s[2], 6),
        "APs": round(s[3], 6),
        "APm": round(s[4], 6),
        "APl": round(s[5], 6),
        "AR1": round(s[6], 6),
        "AR10": round(s[7], 6),
        "AR100": round(s[8], 6),
        "ARs": round(s[9], 6),
        "ARm": round(s[10], 6),
        "ARl": round(s[11], 6),
    }


def main():
    args = parse_args()
    coco_gt = COCO(str(args.gt))
    with args.pred.open("r", encoding="utf-8") as fh:
        pred_list = json.load(fh)
    coco_dt = coco_gt.loadRes(pred_list) if pred_list else coco_gt.loadRes([])

    ev_all = COCOeval_faster(coco_gt, coco_dt, "bbox")
    ev_all.evaluate()
    ev_all.accumulate()
    ev_all.summarize()
    overall = extract_stats(ev_all)

    gt_raw = json.loads(args.gt.read_text(encoding="utf-8"))
    img_ann_counts = Counter(int(ann["image_id"]) for ann in gt_raw["annotations"])
    seq_to_img_ids = defaultdict(list)
    for im in gt_raw["images"]:
        seq = Path(im["file_name"]).stem[:2]
        seq_to_img_ids[seq].append(int(im["id"]))

    per_sequence = {}
    for seq in sorted(seq_to_img_ids.keys()):
        seq_img_ids = seq_to_img_ids[seq]
        ev_s = COCOeval_faster(coco_gt, coco_dt, "bbox")
        ev_s.params.imgIds = seq_img_ids
        ev_s.evaluate()
        ev_s.accumulate()
        ev_s.summarize()
        st = extract_stats(ev_s)
        per_sequence[seq] = {
            "num_imgs": len(seq_img_ids),
            "num_anns": int(sum(img_ann_counts[i] for i in seq_img_ids)),
            "AP": st["AP"],
            "AP50": st["AP50"],
            "AP75": st["AP75"],
            "APs": st["APs"],
            "APm": st["APm"],
            "APl": st["APl"],
            "AR100": st["AR100"],
        }

    log_text = args.train_log.read_text(encoding="utf-8", errors="replace") if args.train_log.exists() else ""
    t_matches = re.findall(r"Training time\s+([^\r\n]+)", log_text)
    training_time = t_matches[-1].strip() if t_matches else None
    b_matches = re.findall(r"best_stat:\s*(\{[^\r\n]+\})", log_text)
    best_stat_log = b_matches[-1] if b_matches else None

    val_curve = []
    if args.jsonl_log.exists():
        for line in args.jsonl_log.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            ep = rec.get("epoch")
            bbox_stats = rec.get("test_coco_eval_bbox")
            if ep is not None and isinstance(bbox_stats, list) and len(bbox_stats) >= 3:
                val_curve.append(
                    {
                        "epoch": ep,
                        "AP": round(float(bbox_stats[0]), 6),
                        "AP50": round(float(bbox_stats[1]), 6),
                        "AP75": round(float(bbox_stats[2]), 6),
                        "APs": round(float(bbox_stats[3]), 6) if len(bbox_stats) > 3 else None,
                        "APm": round(float(bbox_stats[4]), 6) if len(bbox_stats) > 4 else None,
                        "APl": round(float(bbox_stats[5]), 6) if len(bbox_stats) > 5 else None,
                    }
                )

    infer_meta = {}
    if args.export_log and args.export_log.exists():
        exp_txt = args.export_log.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"num_preds=(\d+),\s*num_images=(\d+),\s*avg_infer=([\d.]+)ms,\s*FPS=([\d.]+)", exp_txt)
        if m:
            infer_meta = {
                "num_preds": int(m.group(1)),
                "num_images": int(m.group(2)),
                "avg_infer_ms": float(m.group(3)),
                "fps_bs1": float(m.group(4)),
            }

    result = {
        "model": args.model_name,
        "checkpoint": args.ckpt,
        "config": args.config,
        "gt_file": str(args.gt),
        "num_images": len(gt_raw["images"]),
        "num_annotations": len(gt_raw["annotations"]),
        "num_predictions": len(pred_list),
        "inference": infer_meta,
        "overall_coco": overall,
        "per_sequence": per_sequence,
        "training_time": training_time,
        "best_stat_log": best_stat_log,
        "val_sub_curve": val_curve,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[LLVIP_EVAL_SAVED]", args.out)
    print("[OVERALL]", json.dumps(overall))
    if "20" in per_sequence:
        print("[SEQ_20]", json.dumps(per_sequence["20"]))


if __name__ == "__main__":
    main()
