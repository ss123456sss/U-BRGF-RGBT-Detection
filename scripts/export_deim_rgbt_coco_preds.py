#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export dual-stream RGB-T DEIM / D-FINE predictions in exact 0-indexed COCO JSON format."""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser(description="Export paired RGB-T DEIM/D-FINE detections aligned with COCO GT JSON.")
    p.add_argument("--deim-repo", type=Path, required=True, help="Path to DEIM repository root.")
    p.add_argument("--config", type=Path, required=True, help="Path to DEIM config .yml.")
    p.add_argument("--ckpt", type=Path, required=True, help="Path to checkpoint (.pth).")
    p.add_argument("--gt", type=Path, required=True, help="Path to COCO GT JSON (e.g. instances_test.json).")
    p.add_argument("--rgb-dir", type=Path, required=True, help="Path to visible RGB test image folder.")
    p.add_argument("--ir-dir", type=Path, required=True, help="Path to infrared IR test image folder.")
    p.add_argument("--out-pred", type=Path, required=True, help="Output COCO predictions JSON.")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--score-thr", type=float, default=0.001)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    sys.path.insert(0, str(args.deim_repo.resolve()))
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(args.config), resume=str(args.ckpt))
    for key in ("HGNetv2", "DualHGNetv2"):
        if key in cfg.yaml_cfg and isinstance(cfg.yaml_cfg[key], dict):
            cfg.yaml_cfg[key]["pretrained"] = False

    checkpoint = torch.load(str(args.ckpt), map_location="cpu")
    if "ema" in checkpoint and isinstance(checkpoint["ema"], dict) and "module" in checkpoint["ema"]:
        state = checkpoint["ema"]["module"]
    elif "model" in checkpoint:
        state = checkpoint["model"]
    else:
        state = checkpoint
    cfg.model.load_state_dict(state)

    class DeployModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()

        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            return self.postprocessor(outputs, orig_target_sizes)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = DeployModel().to(device).eval()

    transforms = T.Compose([
        T.Resize((args.imgsz, args.imgsz)),
        T.ToTensor(),
    ])

    with args.gt.open("r", encoding="utf-8") as fh:
        gt = json.load(fh)

    preds = []
    infer_times = []
    with torch.no_grad():
        for idx, im_meta in enumerate(gt["images"]):
            rgb_path = args.rgb_dir / im_meta["file_name"]
            ir_path = args.ir_dir / im_meta["file_name"]
            with Image.open(rgb_path) as rgb_pil, Image.open(ir_path) as ir_pil:
                im_rgb = rgb_pil.convert("RGB")
                im_ir = ir_pil.convert("RGB")
                if im_rgb.size != im_ir.size:
                    raise ValueError(f"Size mismatch for {im_meta['file_name']}: rgb={im_rgb.size}, ir={im_ir.size}")
                w, h = im_rgb.size
                t_rgb = transforms(im_rgb)
                t_ir = transforms(im_ir)
                im_data = torch.cat([t_rgb, t_ir], dim=0).unsqueeze(0).to(device)
            orig_size = torch.tensor([[w, h]], device=device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            labels, boxes, scores = model(im_data, orig_size)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            if idx >= 10:
                infer_times.append(t1 - t0)

            sc_arr = scores[0].detach().cpu().numpy()
            lb_arr = labels[0].detach().cpu().numpy()
            bx_arr = boxes[0].detach().cpu().numpy()

            for lb, bx, sc in zip(lb_arr, bx_arr, sc_arr):
                if float(sc) < args.score_thr:
                    continue
                x1, y1, x2, y2 = map(float, bx)
                x1 = max(0.0, min(float(w), x1))
                y1 = max(0.0, min(float(h), y1))
                x2 = max(0.0, min(float(w), x2))
                y2 = max(0.0, min(float(h), y2))
                bw, bh = x2 - x1, y2 - y1
                if bw <= 0.0 or bh <= 0.0:
                    continue
                preds.append(
                    {
                        "image_id": int(im_meta["id"]),
                        "category_id": int(lb),
                        "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                        "score": round(float(sc), 6),
                    }
                )

    args.out_pred.parent.mkdir(parents=True, exist_ok=True)
    with args.out_pred.open("w", encoding="utf-8") as fh:
        json.dump(preds, fh)

    avg_ms = (sum(infer_times) / len(infer_times) * 1000.0) if infer_times else 0.0
    fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0
    print(
        f"[SAVED] {args.out_pred} (num_preds={len(preds)}, num_images={len(gt['images'])}, "
        f"avg_infer={avg_ms:.2f}ms, FPS={fps:.1f})"
    )


if __name__ == "__main__":
    main()
