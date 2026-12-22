#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lightweight val_sub-only diagnostic probe for RGB-T DEIM models:
  1) Deterministic modality dropout robustness: clean / rgb_zero / ir_zero
  2) BRGFFusion gate response (alpha_rgb / alpha_ir) globally & per-class GT ROI across S3/S4/S5
  3) Learned residual gate magnitude |gamma| per scale

STRICTLY reads val_sub only (never touches test).
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T

from faster_coco_eval import COCO, COCOeval_faster

DEIM_DIR = Path("<DEIM_ROOT>")
OUT_ROOT = Path("./outputs")
OUT_JSON = OUT_ROOT / "v1_gate_robustness_probe.json"

IMGSZ = 640
BATCH_SIZE = 16
SCORE_THR = 0.001
NUM_WORKERS = 4


class PairValDataset(Dataset):
    def __init__(self, gt_json: Path, rgb_dir: Path, ir_dir: Path, imgsz: int = 640):
        self.rgb_dir = rgb_dir
        self.ir_dir = ir_dir
        self.gt = json.loads(gt_json.read_text(encoding="utf-8"))
        self.images = self.gt["images"]
        self.tf = T.Compose([T.Resize((imgsz, imgsz)), T.ToTensor()])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        meta = self.images[idx]
        fname = meta["file_name"]
        with Image.open(self.rgb_dir / fname) as rgb_pil, Image.open(self.ir_dir / fname) as ir_pil:
            im_rgb = rgb_pil.convert("RGB")
            im_ir = ir_pil.convert("RGB")
            w, h = im_rgb.size
            t_rgb = self.tf(im_rgb)
            t_ir = self.tf(im_ir)
        pair = torch.cat([t_rgb, t_ir], dim=0)
        return pair, int(meta["id"]), w, h


def load_deploy_model(config_path: Path, ckpt_path: Path, device: torch.device):
    sys.path.insert(0, str(DEIM_DIR.resolve()))
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(config_path), resume=str(ckpt_path))
    for key in ("HGNetv2", "DualHGNetv2"):
        if key in cfg.yaml_cfg and isinstance(cfg.yaml_cfg[key], dict):
            cfg.yaml_cfg[key]["pretrained"] = False

    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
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

    model = DeployModel().to(device).eval()
    return model


def eval_coco_overall(coco_gt: COCO, pred_list: list):
    if not pred_list:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0, "AR100": 0.0}
    coco_dt = coco_gt.loadRes(pred_list)
    ev = COCOeval_faster(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = [float(x) for x in ev.stats]
    return {
        "AP": round(s[0], 6),
        "AP50": round(s[1], 6),
        "AP75": round(s[2], 6),
        "APs": round(s[3], 6),
        "APm": round(s[4], 6),
        "APl": round(s[5], 6),
        "AR100": round(s[8], 6),
    }


def eval_one_mode(model, loader, coco_gt, gt_by_img, cat_names, device, mode: str):
    fusion_blocks = getattr(model.model.backbone, "fusion_blocks", None)
    has_brgf = fusion_blocks is not None and len(fusion_blocks) > 0

    preds = []
    # Accumulators per scale index (0=S3, 1=S4, 2=S5)
    n_scales = len(fusion_blocks) if has_brgf else 0
    glob_sum_rgb = [0.0] * n_scales
    glob_sum_ir = [0.0] * n_scales
    glob_cnt = [0] * n_scales
    # roi_sum[scale][cat_name] = [sum_rgb, sum_ir, count]
    roi_acc = [defaultdict(lambda: [0.0, 0.0, 0]) for _ in range(n_scales)]

    t0 = time.perf_counter()
    with torch.no_grad():
        for pairs, img_ids, ws, hs in loader:
            x = pairs.to(device, non_blocking=True)
            if mode == "rgb_zero":
                x = x.clone()
                x[:, :3] = 0.0
            elif mode == "ir_zero":
                x = x.clone()
                x[:, 3:6] = 0.0
            elif mode != "clean":
                raise ValueError(f"Unknown mode: {mode}")

            orig_sizes = torch.stack([ws, hs], dim=1).to(device, dtype=torch.float32)
            labels, boxes, scores = model(x, orig_sizes)

            bsz = x.shape[0]
            if has_brgf:
                for si, blk in enumerate(fusion_blocks):
                    a_rgb = blk._last_alpha_rgb
                    a_ir = blk._last_alpha_ir
                    if a_rgb is None or a_ir is None:
                        continue
                    a_rgb_np = a_rgb.float().cpu()  # [B, 1, Hs, Ws]
                    a_ir_np = a_ir.float().cpu()
                    _, _, hs_f, ws_f = a_rgb_np.shape
                    glob_sum_rgb[si] += float(a_rgb_np.mean(dim=(1, 2, 3)).sum().item())
                    glob_sum_ir[si] += float(a_ir_np.mean(dim=(1, 2, 3)).sum().item())
                    glob_cnt[si] += bsz

                    for bi in range(bsz):
                        imid = int(img_ids[bi])
                        iw = float(ws[bi])
                        ih = float(hs[bi])
                        anns = gt_by_img.get(imid, [])
                        if not anns:
                            continue
                        map_rgb = a_rgb_np[bi, 0]
                        map_ir = a_ir_np[bi, 0]
                        for ann in anns:
                            bx, by, bw, bh = ann["bbox"]
                            cx1 = max(0.0, min(1.0, bx / iw))
                            cy1 = max(0.0, min(1.0, by / ih))
                            cx2 = max(0.0, min(1.0, (bx + bw) / iw))
                            cy2 = max(0.0, min(1.0, (by + bh) / ih))
                            fx1 = int(cx1 * ws_f)
                            fy1 = int(cy1 * hs_f)
                            fx2 = int(cx2 * ws_f)
                            fy2 = int(cy2 * hs_f)
                            if fx2 <= fx1:
                                cx = min(ws_f - 1, max(0, int(0.5 * (cx1 + cx2) * ws_f)))
                                fx1, fx2 = cx, cx + 1
                            if fy2 <= fy1:
                                cy = min(hs_f - 1, max(0, int(0.5 * (cy1 + cy2) * hs_f)))
                                fy1, fy2 = cy, cy + 1
                            fx2 = min(ws_f, fx2)
                            fy2 = min(hs_f, fy2)
                            v_rgb = float(map_rgb[fy1:fy2, fx1:fx2].mean().item())
                            v_ir = float(map_ir[fy1:fy2, fx1:fx2].mean().item())
                            cname = cat_names[int(ann["category_id"])]
                            slot = roi_acc[si][cname]
                            slot[0] += v_rgb
                            slot[1] += v_ir
                            slot[2] += 1

            sc_cpu = scores.detach().cpu().numpy()
            lb_cpu = labels.detach().cpu().numpy()
            bx_cpu = boxes.detach().cpu().numpy()

            for bi in range(bsz):
                imid = int(img_ids[bi])
                iw = float(ws[bi])
                ih = float(hs[bi])
                for lb, bx, sc in zip(lb_cpu[bi], bx_cpu[bi], sc_cpu[bi]):
                    sc_f = float(sc)
                    if sc_f < SCORE_THR:
                        continue
                    x1, y1, x2, y2 = map(float, bx)
                    x1 = max(0.0, min(iw, x1))
                    y1 = max(0.0, min(ih, y1))
                    x2 = max(0.0, min(iw, x2))
                    y2 = max(0.0, min(ih, y2))
                    bw, bh = x2 - x1, y2 - y1
                    if bw <= 0.0 or bh <= 0.0:
                        continue
                    preds.append(
                        {
                            "image_id": imid,
                            "category_id": int(lb),
                            "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                            "score": round(sc_f, 6),
                        }
                    )

    elapsed = round(time.perf_counter() - t0, 2)
    stats = eval_coco_overall(coco_gt, preds)

    gate_info = None
    if has_brgf:
        scale_labels = [f"S{i+3}" for i in range(n_scales)]
        global_means = {}
        roi_means = {}
        for si, sl in enumerate(scale_labels):
            cnt = max(glob_cnt[si], 1)
            global_means[sl] = {
                "alpha_rgb": round(glob_sum_rgb[si] / cnt, 4),
                "alpha_ir": round(glob_sum_ir[si] / cnt, 4),
            }
            per_cat = {}
            for cname in sorted(roi_acc[si].keys()):
                sr, si_v, c = roi_acc[si][cname]
                if c > 0:
                    per_cat[cname] = {
                        "count": c,
                        "alpha_rgb": round(sr / c, 4),
                        "alpha_ir": round(si_v / c, 4),
                    }
            roi_means[sl] = per_cat
        gate_info = {
            "global": global_means,
            "per_class_roi": roi_means,
        }

    return {
        "metrics": stats,
        "num_preds": len(preds),
        "elapsed_s": elapsed,
        "gates": gate_info,
    }


def get_gamma_stats(model):
    fusion_blocks = getattr(model.model.backbone, "fusion_blocks", None)
    if fusion_blocks is None or len(fusion_blocks) == 0:
        return None
    out = {}
    for i, blk in enumerate(fusion_blocks):
        if hasattr(blk, "gamma"):
            g = blk.gamma.detach().float()
            out[f"S{i+3}"] = {
                "abs_mean": round(float(g.abs().mean().item()), 5),
                "abs_max": round(float(g.abs().max().item()), 5),
                "mean": round(float(g.mean().item()), 5),
            }
    return out


def run_suite(suite_name, gt_json, rgb_dir, ir_dir, models_spec, device):
    print(f"\n==================== SUITE: {suite_name} ====================")
    gt_raw = json.loads(gt_json.read_text(encoding="utf-8"))
    cat_names = {int(c["id"]): c["name"] for c in gt_raw["categories"]}
    gt_by_img = defaultdict(list)
    for ann in gt_raw["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    coco_gt = COCO(str(gt_json))
    ds = PairValDataset(gt_json, rgb_dir, ir_dir, imgsz=IMGSZ)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    results = {}
    for tag, cfg_path, ckpt_path in models_spec:
        cfg_p = Path(cfg_path)
        ckpt_p = Path(ckpt_path)
        assert cfg_p.exists(), f"Missing config: {cfg_p}"
        assert ckpt_p.exists(), f"Missing ckpt: {ckpt_p}"
        print(f"\n--- Loading {tag}: {ckpt_p.name} ---")
        model = load_deploy_model(cfg_p, ckpt_p, device)
        gamma_stats = get_gamma_stats(model)
        if gamma_stats:
            print(f"  gamma: {gamma_stats}")
        entry = {
            "config": str(cfg_p),
            "checkpoint": str(ckpt_p),
            "gamma": gamma_stats,
            "modes": {},
        }
        for mode in ("clean", "rgb_zero", "ir_zero"):
            res = eval_one_mode(model, loader, coco_gt, gt_by_img, cat_names, device, mode)
            entry["modes"][mode] = res
            m = res["metrics"]
            g_str = ""
            if res["gates"]:
                g = res["gates"]["global"]
                g_str = " | aRGB=" + "/".join(f"{s}:{g[s]['alpha_rgb']:.3f}" for s in sorted(g.keys()))
            print(
                f"  [{mode:8s}] AP={m['AP']*100:5.2f}%  AP50={m['AP50']*100:5.2f}%  AP75={m['AP75']*100:5.2f}%  "
                f"({res['elapsed_s']:.1f}s){g_str}"
            )
        results[tag] = entry
        del model
        torch.cuda.empty_cache()

    return {
        "gt_file": str(gt_json),
        "num_images": len(gt_raw["images"]),
        "num_annotations": len(gt_raw["annotations"]),
        "categories": cat_names,
        "models": results,
    }


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"PROBE_DEVICE={device}")

    llvip_spec = [
        (
            "LLVIP_Concat_best",
            "<DEIM_ROOT>/configs/deim_dfine/deim_hgnetv2_s_llvip_rgbt_concat.yml",
            "./outputs/deim_dfine_s_llvip_rgbt_concat_24e/best_stg2.pth",
        ),
        (
            "LLVIP_V1a_best_ep1",
            "<DEIM_ROOT>/configs/deim_dfine/deim_hgnetv2_s_llvip_brgf_v1a.yml",
            "./outputs/deim_dfine_s_llvip_brgf_v1a_24e/best_stg1.pth",
        ),
        (
            "LLVIP_V1a_last_ep23",
            "<DEIM_ROOT>/configs/deim_dfine/deim_hgnetv2_s_llvip_brgf_v1a.yml",
            "./outputs/deim_dfine_s_llvip_brgf_v1a_24e/last.pth",
        ),
        (
            "LLVIP_V1b_last_ep23",
            "<DEIM_ROOT>/configs/deim_dfine/deim_hgnetv2_s_llvip_brgf_v1b.yml",
            "./outputs/deim_dfine_s_llvip_brgf_v1b_24e/last.pth",
        ),
    ]

    m3fd_spec = [
        (
            "M3FD_Concat_best",
            "<DEIM_ROOT>/configs/deim_dfine/deim_hgnetv2_s_m3fd_rgbt_concat.yml",
            "./outputs/deim_dfine_s_m3fd_rgbt_concat_36e/best_stg1.pth",
        ),
        (
            "M3FD_V1a_best",
            "<DEIM_ROOT>/configs/deim_dfine/deim_hgnetv2_s_m3fd_brgf_v1a.yml",
            "./outputs/deim_dfine_s_m3fd_brgf_v1a_36e/best_stg2.pth",
        ),
        (
            "M3FD_V1b_best",
            "<DEIM_ROOT>/configs/deim_dfine/deim_hgnetv2_s_m3fd_brgf_v1b.yml",
            "./outputs/deim_dfine_s_m3fd_brgf_v1b_36e/best_stg1.pth",
        ),
    ]

    full_out = {
        "protocol": "val_sub_only_deterministic_probe",
        "imgsz": IMGSZ,
        "batch_size": BATCH_SIZE,
        "score_thr": SCORE_THR,
        "LLVIP_val_sub": run_suite(
            "LLVIP_val_sub",
            Path("./annotations/llvip/instances_val_sub.json"),
            Path("./data/LLVIP/visible/train"),
            Path("./data/LLVIP/infrared/train"),
            llvip_spec,
            device,
        ),
        "M3FD_val_sub": run_suite(
            "M3FD_val_sub",
            Path("./annotations/m3fd/instances_val_sub.json"),
            Path("./data/M3FD/vi"),
            Path("./data/M3FD/ir"),
            m3fd_spec,
            device,
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(full_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PROBE_SAVED] {OUT_JSON}")

    print("\n=== M3FD clean PER-CLASS ROI alpha_rgb (V1a vs V1b) ===")
    for tag in ("M3FD_V1a_best", "M3FD_V1b_best"):
        roi = full_out["M3FD_val_sub"]["models"][tag]["modes"]["clean"]["gates"]["per_class_roi"]
        print(f"  {tag}:")
        for cname in ("People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"):
            parts = []
            for sl in ("S3", "S4", "S5"):
                if cname in roi[sl]:
                    parts.append(f"{sl}:{roi[sl][cname]['alpha_rgb']:.3f}")
            print(f"    {cname:10s}: " + "  ".join(parts))


if __name__ == "__main__":
    main()
