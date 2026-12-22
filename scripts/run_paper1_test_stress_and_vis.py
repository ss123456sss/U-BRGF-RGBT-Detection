#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paper 1 official test-set expanded deterministic stress test
+ exact model complexity (Params / GFLOPs / GMACs via FlopCounterMode, with optional thop/fvcore)
+ inference-time use_u_mod=False sensitivity probe
+ automatic qualitative detection & S5 gate alpha_rgb heatmap panels.

All cross-config evaluations run inside fresh OS-level subprocess workers
(--worker-complexity / --worker-stress / --worker-vis) to guarantee ZERO
DEIM YAMLConfig / GLOBAL_CONFIG state leakage across models.

Outputs:
  - ./outputs/paper1_model_complexity.json
  - ./outputs/paper1_official_test_stress.json
  - ./outputs/paper1_qualitative_vis/*.png
"""

import argparse
import copy
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
import torchvision.transforms as T

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

sys.path.insert(0, "./scripts")
import probe_v1_gates_and_robustness as pr
from faster_coco_eval import COCO

DEIM_DIR = Path("<DEIM_ROOT>")
CFG_DIR = DEIM_DIR / "configs" / "deim_dfine"
OUT_ROOT = Path("./outputs")
VIS_DIR = OUT_ROOT / "paper1_qualitative_vis"
OUT_JSON = OUT_ROOT / "paper1_official_test_stress.json"
OUT_COMPLEXITY_JSON = OUT_ROOT / "paper1_model_complexity.json"
TMP_DIR = Path("/tmp/paper1_stress_tmp")

LLVIP_GT = Path("./annotations/llvip/instances_test.json")
LLVIP_RGB = Path("./data/LLVIP/visible/test")
LLVIP_IR = Path("./data/LLVIP/infrared/test")

M3FD_GT = Path("./annotations/m3fd/instances_test.json")
M3FD_RGB = Path("./data/M3FD/vi")
M3FD_IR = Path("./data/M3FD/ir")

IMGSZ = 640
BATCH_SIZE = 16
SCORE_THR = 0.001

# Core 10 modes evaluated on every model
CORE_MODES = (
    "clean",
    "rgb_dark_050",
    "rgb_dark_025",
    "rgb_dark_010",
    "rgb_zero",
    "ir_blur",
    "ir_zero",
    "rgb_patch_occ",
    "ir_patch_occ",
    "dual_deg",
)

# Mild spatial misalignment shift boundary (Concat-1x1 vs U-BRGF_Final_s42)
SHIFT_MODES = ("ir_shift_2px", "ir_shift_4px", "ir_shift_6px")

# Inference-time use_u_mod=False sensitivity probe (does NOT replace training ablation)
U_MOD_SENS_MODES = ("clean", "rgb_zero", "ir_zero", "dual_deg")

ALL_MODES = CORE_MODES + SHIFT_MODES


def _ensure_deim_path():
    deim_str = str(DEIM_DIR.resolve())
    if deim_str not in sys.path:
        sys.path.insert(0, deim_str)


def _get_fusion_signature(model) -> dict:
    backbone = getattr(model, "backbone", None)
    if backbone is None and hasattr(model, "model"):
        backbone = getattr(model.model, "backbone", None)
    fbs = getattr(backbone, "fusion_blocks", None) or []
    return {
        "num_fusion_blocks": len(fbs),
        "use_u_mod": [bool(getattr(b, "use_u_mod", None)) for b in fbs] if fbs else [],
        "use_hf": [bool(getattr(b, "use_hf", None)) for b in fbs] if fbs else [],
        "use_u_comp": [bool(getattr(b, "use_u_comp", None)) for b in fbs] if fbs else [],
        "use_global": [bool(getattr(b, "use_global", None)) for b in fbs] if fbs else [],
    }


def _build_yaml_cfg(config_path: Path, ckpt_path: Path = None):
    _ensure_deim_path()
    from engine.core import YAMLConfig

    kwargs = {}
    if ckpt_path is not None:
        kwargs["resume"] = str(ckpt_path)
    cfg = YAMLConfig(str(config_path), **kwargs)
    for key in ("HGNetv2", "DualHGNetv2"):
        if key in cfg.yaml_cfg and isinstance(cfg.yaml_cfg[key], dict):
            cfg.yaml_cfg[key]["pretrained"] = False
    return cfg


def load_deploy_model_isolated(config_path: Path, ckpt_path: Path, device: torch.device):
    cfg = _build_yaml_cfg(config_path, ckpt_path=ckpt_path)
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
    n_params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    sig = _get_fusion_signature(model)
    print(
        f"  [LOAD] {config_path.name} | ckpt={ckpt_path.name} | "
        f"deploy_params={n_params_m:.3f}M | use_u_mod={sig['use_u_mod']} | use_hf={sig['use_hf']}"
    )
    return model


def _count_flops_flopcounter(deploy_model: nn.Module, dummy_input: torch.Tensor):
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = deploy_model(dummy_input)
    return int(fc.get_total_flops())


def _try_thop_profile(deploy_model: nn.Module, dummy_input: torch.Tensor):
    try:
        import thop
    except Exception:
        return None
    try:
        m_copy = copy.deepcopy(deploy_model).eval()
        macs, params = thop.profile(m_copy, inputs=(dummy_input,), verbose=False)
        del m_copy
        return {
            "gmacs": round(float(macs) / 1e9, 4),
            "gflops_2x": round(float(macs) * 2.0 / 1e9, 4),
            "params_m": round(float(params) / 1e6, 4),
        }
    except Exception as e:
        return {"error": str(e)}


def _try_fvcore_flops(deploy_model: nn.Module, dummy_input: torch.Tensor):
    try:
        from fvcore.nn import FlopCountAnalysis
    except Exception:
        return None
    try:
        fca = FlopCountAnalysis(deploy_model, (dummy_input,))
        fca.unsupported_ops_warnings(False)
        fca.uncalled_modules_warnings(False)
        total = float(fca.total())
        return {
            "gflops_fvcore": round(total / 1e9, 4),
            "gflops_2x": round(total * 2.0 / 1e9, 4),
            "unsupported_ops": {k: int(v) for k, v in dict(fca.unsupported_ops()).items()},
        }
    except Exception as e:
        return {"error": str(e)}


def measure_model_complexity(config_path: Path, imgsz: int = IMGSZ) -> dict:
    """Measure exact train/deploy params and forward FLOPs/GMACs on CPU at (1, 6, imgsz, imgsz)."""
    cfg = _build_yaml_cfg(config_path, ckpt_path=None)
    raw_model = cfg.model.cpu().eval()
    train_params = sum(p.numel() for p in raw_model.parameters())
    train_sig = _get_fusion_signature(raw_model)

    deploy_model = raw_model.deploy().cpu().eval()
    deploy_params = sum(p.numel() for p in deploy_model.parameters())
    deploy_sig = _get_fusion_signature(deploy_model)

    dummy = torch.randn(1, 6, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        total_flops = _count_flops_flopcounter(deploy_model, dummy)

    entry = {
        "config": str(config_path),
        "input_shape": [1, 6, imgsz, imgsz],
        "scope": "deploy_model_forward_only_excludes_postprocessor_and_io",
        "train_params": int(train_params),
        "train_params_m": round(train_params / 1e6, 4),
        "deploy_params": int(deploy_params),
        "deploy_params_m": round(deploy_params / 1e6, 4),
        "total_flops_flopcounter": int(total_flops),
        "gflops_flopcounter": round(total_flops / 1e9, 4),
        "gmacs_half_flopcounter": round(total_flops / 2e9, 4),
        "fusion_signature_train": train_sig,
        "fusion_signature_deploy": deploy_sig,
    }
    thop_res = _try_thop_profile(deploy_model, dummy)
    if thop_res is not None:
        entry["thop"] = thop_res
    fv_res = _try_fvcore_flops(deploy_model, dummy)
    if fv_res is not None:
        entry["fvcore"] = fv_res

    del deploy_model, raw_model, cfg
    return entry


def get_complexity_specs():
    return [
        ("M3FD_Concat-1x1", CFG_DIR / "deim_hgnetv2_s_m3fd_rgbt_concat.yml"),
        ("M3FD_U-BRGF_Final", CFG_DIR / "deim_hgnetv2_s_m3fd_brgf_v1c_noglob.yml"),
        ("M3FD_U-BRGF_noUMod", CFG_DIR / "deim_hgnetv2_s_m3fd_ubrgf_noumod.yml"),
        ("M3FD_U-BRGF_noUComp", CFG_DIR / "deim_hgnetv2_s_m3fd_ubrgf_noucomp.yml"),
        ("M3FD_U-BRGF_noHF", CFG_DIR / "deim_hgnetv2_s_m3fd_ubrgf_nohf.yml"),
        ("LLVIP_Concat-1x1", CFG_DIR / "deim_hgnetv2_s_llvip_rgbt_concat.yml"),
        ("LLVIP_U-BRGF_Final", CFG_DIR / "deim_hgnetv2_s_llvip_ubrgf_final_s42.yml"),
    ]


def get_dataset_paths(dataset_name: str):
    if dataset_name == "llvip":
        return LLVIP_GT, LLVIP_RGB, LLVIP_IR
    if dataset_name == "m3fd":
        return M3FD_GT, M3FD_RGB, M3FD_IR
    raise ValueError(f"Unknown dataset: {dataset_name}")


def pick_best_ckpt(run_dir: Path):
    p2 = run_dir / "best_stg2.pth"
    if p2.exists():
        return p2
    p1 = run_dir / "best_stg1.pth"
    if p1.exists():
        return p1
    return None


def _apply_rgb_dark(rgb: torch.Tensor, scale: float, sigma: float, gen: torch.Generator) -> torch.Tensor:
    noise = torch.randn(rgb.shape, generator=gen, device=rgb.device, dtype=rgb.dtype) * sigma
    return (rgb * scale + noise).clamp_(0.0, 1.0)


def _apply_ir_blur(ir: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    ir_b = F.avg_pool2d(ir, kernel_size=5, stride=1, padding=2)
    mean_val = ir_b.mean(dim=(2, 3), keepdim=True)
    noise = torch.randn(ir.shape, generator=gen, device=ir.device, dtype=ir.dtype) * 0.02
    return (mean_val + 0.20 * (ir_b - mean_val) + noise).clamp_(0.0, 1.0)


def _apply_patch_occlusion(tensor: torch.Tensor, gen: torch.Generator, frac: float = 0.35) -> torch.Tensor:
    """Zero a deterministic per-image rectangular patch (35% x 35%) centered inside [0.15, 0.85]."""
    b, _, h, w = tensor.shape
    ph = max(1, int(round(h * frac)))
    pw = max(1, int(round(w * frac)))
    cy_lo = int(round(h * 0.15))
    cy_hi = max(cy_lo + 1, int(round(h * 0.85)))
    cx_lo = int(round(w * 0.15))
    cx_hi = max(cx_lo + 1, int(round(w * 0.85)))
    out = tensor.clone()
    for i in range(b):
        cy = int(torch.randint(cy_lo, cy_hi, (1,), generator=gen, device=tensor.device).item())
        cx = int(torch.randint(cx_lo, cx_hi, (1,), generator=gen, device=tensor.device).item())
        y1 = max(0, min(h - ph, cy - ph // 2))
        x1 = max(0, min(w - pw, cx - pw // 2))
        out[i, :, y1 : y1 + ph, x1 : x1 + pw] = 0.0
    return out


def _apply_ir_shift_right(ir: torch.Tensor, shift_px: int) -> torch.Tensor:
    """Shift IR tensor right by shift_px columns and zero-fill the exposed left edge."""
    if shift_px <= 0:
        return ir
    shifted = torch.roll(ir, shifts=shift_px, dims=3)
    shifted[:, :, :, :shift_px] = 0.0
    return shifted


def apply_corruption(pair: torch.Tensor, mode: str, gen: torch.Generator) -> torch.Tensor:
    if mode == "clean":
        return pair
    out = pair.clone()
    if mode == "rgb_zero":
        out[:, :3].zero_()
        return out
    if mode == "ir_zero":
        out[:, 3:6].zero_()
        return out
    if mode == "rgb_dark_050":
        out[:, :3] = _apply_rgb_dark(out[:, :3], scale=0.50, sigma=0.02, gen=gen)
        return out
    if mode == "rgb_dark_025":
        out[:, :3] = _apply_rgb_dark(out[:, :3], scale=0.25, sigma=0.03, gen=gen)
        return out
    if mode == "rgb_dark_010":
        out[:, :3] = _apply_rgb_dark(out[:, :3], scale=0.10, sigma=0.04, gen=gen)
        return out
    if mode == "rgb_dark":
        out[:, :3] = _apply_rgb_dark(out[:, :3], scale=0.15, sigma=0.04, gen=gen)
        return out
    if mode == "ir_blur":
        out[:, 3:6] = _apply_ir_blur(out[:, 3:6], gen=gen)
        return out
    if mode == "rgb_patch_occ":
        out[:, :3] = _apply_patch_occlusion(out[:, :3], gen=gen, frac=0.35)
        return out
    if mode == "ir_patch_occ":
        out[:, 3:6] = _apply_patch_occlusion(out[:, 3:6], gen=gen, frac=0.35)
        return out
    if mode == "dual_deg":
        out[:, :3] = _apply_rgb_dark(out[:, :3], scale=0.25, sigma=0.03, gen=gen)
        out[:, 3:6] = _apply_ir_blur(out[:, 3:6], gen=gen)
        return out
    if mode == "ir_shift_2px":
        out[:, 3:6] = _apply_ir_shift_right(out[:, 3:6], 2)
        return out
    if mode == "ir_shift_4px":
        out[:, 3:6] = _apply_ir_shift_right(out[:, 3:6], 4)
        return out
    if mode == "ir_shift_6px":
        out[:, 3:6] = _apply_ir_shift_right(out[:, 3:6], 6)
        return out
    raise ValueError(f"Unknown mode: {mode}")


@torch.no_grad()
def eval_model_on_mode(model, loader, coco_gt, device, mode: str, valid_cat_ids=None):
    gen = torch.Generator(device=device)
    gen.manual_seed(12345)
    preds = []
    t0 = time.time()
    fbs = getattr(model.model.backbone, "fusion_blocks", None) or []
    u_sums = [0.0] * len(fbs)
    u_cnts = [0] * len(fbs)
    a_sums = [0.0] * len(fbs)

    for pair, img_ids, ws, hs in loader:
        pair = pair.to(device, non_blocking=True)
        pair = apply_corruption(pair, mode, gen)
        orig_sizes = torch.stack([ws, hs], dim=1).to(device, non_blocking=True)

        labels, boxes, scores = model(pair, orig_sizes)

        for si, blk in enumerate(fbs):
            ar = getattr(blk, "_last_alpha_rgb", None)
            if ar is not None:
                a_sums[si] += float(ar.float().mean().item())
            u_t = getattr(blk, "_last_u", None)
            if u_t is not None:
                u_sums[si] += float(u_t.float().mean().item())
                u_cnts[si] += 1

        labels_np = labels.detach().cpu().numpy()
        boxes_np = boxes.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy()
        ids_np = img_ids.numpy()

        for b in range(len(ids_np)):
            iid = int(ids_np[b])
            for l, box, sc in zip(labels_np[b], boxes_np[b], scores_np[b]):
                if sc < SCORE_THR:
                    continue
                cid = int(l)
                if valid_cat_ids is not None and cid not in valid_cat_ids:
                    continue
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                preds.append({
                    "image_id": iid,
                    "category_id": cid,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(float(sc), 5),
                })

    metrics = pr.eval_coco_overall(coco_gt, preds)
    out = {
        "metrics": metrics,
        "num_preds": len(preds),
        "elapsed_s": round(time.time() - t0, 2),
    }
    if fbs:
        out["alpha_rgb_mean"] = {f"S{i+3}": round(a_sums[i] / max(u_cnts[i], 1), 4) for i in range(len(fbs))}
        out["u_mean"] = {f"S{i+3}": round(u_sums[i] / max(u_cnts[i], 1), 4) for i in range(len(fbs))}
    return out


def eval_u_mod_inference_sensitivity(model, loader, coco_gt, device, dataset_label: str) -> dict:
    """Temporarily disable use_u_mod at inference time; sensitivity check only."""
    fbs = getattr(model.model.backbone, "fusion_blocks", None) or []
    if not fbs:
        return {}
    saved_flags = [bool(getattr(b, "use_u_mod", True)) for b in fbs]
    sens = {}
    try:
        for b in fbs:
            b.use_u_mod = False
        for mode in U_MOD_SENS_MODES:
            res = eval_model_on_mode(model, loader, coco_gt, device, mode)
            sens[mode] = res
            m = res["metrics"]
            print(
                f"  [{dataset_label:5s} U_MOD_OFF_SENS   {mode:13s}] "
                f"AP={m['AP']*100:5.2f}% AP50={m['AP50']*100:5.2f}% AP75={m['AP75']*100:5.2f}%"
            )
    finally:
        for b, flag in zip(fbs, saved_flags):
            b.use_u_mod = flag
    return sens


def box_iou_xyxy(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(ua + ub - inter, 1e-6)


def count_tp(gt_anns, dets, score_thr=0.35, iou_thr=0.50):
    used = set()
    tp = 0
    for d in sorted(dets, key=lambda x: -x["score"]):
        if d["score"] < score_thr:
            break
        best_iou = 0.0
        best_j = -1
        for j, g in enumerate(gt_anns):
            if j in used or int(g["category_id"]) != int(d["category_id"]):
                continue
            gx, gy, gw, gh = g["bbox"]
            iou = box_iou_xyxy(d["box"], [gx, gy, gx + gw, gy + gh])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_thr:
            used.add(best_j)
            tp += 1
    return tp


@torch.no_grad()
def predict_single(model, rgb_path: Path, ir_path: Path, device):
    tf = T.Compose([T.Resize((IMGSZ, IMGSZ)), T.ToTensor()])
    with Image.open(rgb_path) as r_pil, Image.open(ir_path) as i_pil:
        im_r = r_pil.convert("RGB")
        im_i = i_pil.convert("RGB")
        w, h = im_r.size
        t_r = tf(im_r)
        t_i = tf(im_i)
        r_np = np.array(im_r)
        i_np = np.array(im_i)
    pair = torch.cat([t_r, t_i], dim=0).unsqueeze(0).to(device)
    orig_sizes = torch.tensor([[w, h]], device=device)
    labels, boxes, scores = model(pair, orig_sizes)
    dets = []
    for l, box, sc in zip(labels[0].cpu().numpy(), boxes[0].cpu().numpy(), scores[0].cpu().numpy()):
        if sc < 0.25:
            continue
        dets.append({"category_id": int(l), "box": [float(v) for v in box], "score": float(sc)})
    gate_s5 = None
    fbs = getattr(model.model.backbone, "fusion_blocks", None) or []
    if len(fbs) >= 3 and getattr(fbs[2], "_last_alpha_rgb", None) is not None:
        g = fbs[2]._last_alpha_rgb[0, 0].detach().float().cpu().numpy()
        gate_s5 = np.array(Image.fromarray((np.clip(g, 0.0, 1.0) * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)) / 255.0
    return r_np, i_np, dets, gate_s5


def draw_boxes(ax, img, dets, cat_names, color="#00E676", score_thr=0.35):
    ax.imshow(img)
    for d in dets:
        if d["score"] < score_thr:
            continue
        x1, y1, x2, y2 = d["box"]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.6, edgecolor=color, facecolor="none")
        ax.add_patch(rect)
        cname = cat_names.get(d["category_id"], str(d["category_id"]))
        ax.text(x1, max(y1 - 3, 2), f"{cname[:4]} {d['score']:.2f}",
                fontsize=5.8, color="black",
                bbox=dict(boxstyle="square,pad=0.1", fc=color, ec="none", alpha=0.82))
    ax.axis("off")


def generate_qualitative_panels(dataset_name, gt_path, rgb_dir, ir_dir, concat_cfg, concat_ckpt, ubrgf_cfg, ubrgf_ckpt, device, max_panels=3):
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    gt_raw = json.loads(gt_path.read_text(encoding="utf-8"))
    cat_names = {int(c["id"]): c["name"] for c in gt_raw["categories"]}
    gt_by_img = defaultdict(list)
    for ann in gt_raw["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    candidates = []
    for meta in gt_raw["images"]:
        iid = int(meta["id"])
        anns = gt_by_img[iid]
        fname = meta["file_name"]
        if dataset_name == "llvip":
            seq = str(meta.get("sequence", fname.split("_")[0][:2]))
            is_s20 = (seq == "20") or fname.startswith("20") or ("/20/" in fname)
            if is_s20 and len(anns) >= 2:
                candidates.append((len(anns), meta, anns))
        else:
            cats = {int(a["category_id"]) for a in anns}
            if 4 in cats and (0 in cats or 1 in cats):
                candidates.append((len(anns), meta, anns))

    candidates.sort(key=lambda x: -x[0])
    scan_list = candidates[:40]
    if not scan_list:
        print(f"[VIS_WARN] No candidate images found for {dataset_name}")
        return []

    # Load U-BRGF FIRST and assert its fusion signature before loading Concat
    m_ubrgf = load_deploy_model_isolated(ubrgf_cfg, ubrgf_ckpt, device)
    u_sig = _get_fusion_signature(m_ubrgf)
    assert u_sig["use_u_mod"] == [True, True, True], f"Unexpected use_u_mod on {dataset_name} U-BRGF: {u_sig}"
    assert u_sig["use_hf"] == [True, True, True], f"Unexpected use_hf on {dataset_name} U-BRGF: {u_sig}"

    m_concat = load_deploy_model_isolated(concat_cfg, concat_ckpt, device)

    scored = []
    for _, meta, anns in scan_list:
        fname = meta["file_name"]
        rp = rgb_dir / fname
        ip = ir_dir / fname
        if not rp.exists() or not ip.exists():
            continue
        r_np, i_np, d_c, _ = predict_single(m_concat, rp, ip, device)
        _, _, d_u, g_s5 = predict_single(m_ubrgf, rp, ip, device)
        tp_c = count_tp(anns, d_c, score_thr=0.35)
        tp_u = count_tp(anns, d_u, score_thr=0.35)
        gain = tp_u - tp_c
        scored.append((gain, tp_u, len(anns), fname, r_np, i_np, d_c, d_u, g_s5, tp_c))

    scored.sort(key=lambda x: (-x[0], -x[1], -x[2]))
    chosen = scored[:max_panels]
    saved = []
    for rank, (gain, tp_u, n_gt, fname, r_np, i_np, d_c, d_u, g_s5, tp_c) in enumerate(chosen, 1):
        fig, axes = plt.subplots(1, 5, figsize=(17.5, 3.6))
        axes[0].imshow(r_np)
        axes[0].set_title(f"RGB Input ({Path(fname).name})", fontsize=8.5, fontweight="bold")
        axes[0].axis("off")

        axes[1].imshow(i_np)
        axes[1].set_title("IR Input", fontsize=8.5, fontweight="bold")
        axes[1].axis("off")

        draw_boxes(axes[2], i_np if dataset_name == "llvip" else r_np, d_c, cat_names, color="#FF5252")
        axes[2].set_title(f"Concat-1x1 (TP={tp_c}/{n_gt})", fontsize=8.5, fontweight="bold", color="#C0392B")

        draw_boxes(axes[3], i_np if dataset_name == "llvip" else r_np, d_u, cat_names, color="#00E676")
        axes[3].set_title(f"U-BRGF (TP={tp_u}/{n_gt})", fontsize=8.5, fontweight="bold", color="#1F7A5C")

        base_img = i_np if dataset_name == "llvip" else r_np
        axes[4].imshow(base_img)
        if g_s5 is not None:
            im = axes[4].imshow(g_s5, cmap="RdYlBu_r", alpha=0.55, vmin=0.0, vmax=1.0)
            cbar = plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.02)
            cbar.ax.tick_params(labelsize=6)
        axes[4].set_title("S5 Gate alpha_rgb (Red=RGB, Blue=IR)", fontsize=8.0, fontweight="bold")
        axes[4].axis("off")

        plt.tight_layout(pad=0.35)
        out_png = VIS_DIR / f"{dataset_name}_sample{rank}_{Path(fname).stem}.png"
        fig.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append({"file": str(out_png), "source": fname, "gt": n_gt, "tp_concat": tp_c, "tp_ubrgf": tp_u, "gain": gain})
        print(f"[VIS_SAVED] {out_png} (TP Concat={tp_c}/{n_gt} -> U-BRGF={tp_u}/{n_gt})")

    del m_concat, m_ubrgf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return saved


# ---------------------------------------------------------------------------
# Isolated Subprocess Worker Entrypoints
# ---------------------------------------------------------------------------

def _worker_complexity(cfg_path: Path, out_tmp: Path):
    res = measure_model_complexity(cfg_path, imgsz=IMGSZ)
    out_tmp.parent.mkdir(parents=True, exist_ok=True)
    out_tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


def _worker_stress(dataset_name: str, model_name: str, cfg_path: Path, ckpt_path: Path, out_tmp: Path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gt_p, rgb_dir, ir_dir = get_dataset_paths(dataset_name)
    coco_gt = COCO(str(gt_p))
    ds = pr.PairValDataset(gt_p, rgb_dir, ir_dir, imgsz=IMGSZ)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    print(f"--- {dataset_name.upper()} Stress [isolated worker]: {model_name} ({ckpt_path.name}) ---")
    model = load_deploy_model_isolated(cfg_path, ckpt_path, device)
    sig = _get_fusion_signature(model)
    modes_to_run = CORE_MODES + (SHIFT_MODES if model_name in ("Concat-1x1", "U-BRGF_Final_s42") else ())
    entry = {
        "config": str(cfg_path),
        "checkpoint": str(ckpt_path),
        "deploy_params_m": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 4),
        "fusion_signature": sig,
        "modes": {},
    }
    for mode in modes_to_run:
        res = eval_model_on_mode(model, loader, coco_gt, device, mode)
        entry["modes"][mode] = res
        m = res["metrics"]
        print(
            f"  [{dataset_name.upper():5s} {model_name:16s} {mode:13s}] "
            f"AP={m['AP']*100:5.2f}% AP50={m['AP50']*100:5.2f}% AP75={m['AP75']*100:5.2f}%"
        )

    payload = {"entry": entry, "u_mod_inference_sensitivity": None}
    if model_name == "U-BRGF_Final_s42":
        payload["u_mod_inference_sensitivity"] = eval_u_mod_inference_sensitivity(
            model, loader, coco_gt, device, dataset_name.upper()
        )

    out_tmp.parent.mkdir(parents=True, exist_ok=True)
    out_tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _worker_vis(dataset_name: str, out_tmp: Path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gt_p, rgb_dir, ir_dir = get_dataset_paths(dataset_name)
    if dataset_name == "llvip":
        concat_cfg = CFG_DIR / "deim_hgnetv2_s_llvip_rgbt_concat.yml"
        concat_ckpt = pick_best_ckpt(OUT_ROOT / "deim_dfine_s_llvip_rgbt_concat_24e")
        ubrgf_cfg = CFG_DIR / "deim_hgnetv2_s_llvip_ubrgf_final_s42.yml"
        ubrgf_ckpt = pick_best_ckpt(OUT_ROOT / "deim_dfine_s_llvip_ubrgf_final_s42_24e")
    else:
        concat_cfg = CFG_DIR / "deim_hgnetv2_s_m3fd_rgbt_concat.yml"
        concat_ckpt = pick_best_ckpt(OUT_ROOT / "deim_dfine_s_m3fd_rgbt_concat_36e")
        ubrgf_cfg = CFG_DIR / "deim_hgnetv2_s_m3fd_brgf_v1c_noglob.yml"
        ubrgf_ckpt = pick_best_ckpt(OUT_ROOT / "deim_dfine_s_m3fd_brgf_v1c_noglob_36e")

    if not concat_ckpt or not ubrgf_ckpt:
        saved = []
        print(f"[VIS_SKIP] {dataset_name}: missing ckpt (concat={concat_ckpt}, ubrgf={ubrgf_ckpt})")
    else:
        saved = generate_qualitative_panels(
            dataset_name, gt_p, rgb_dir, ir_dir,
            concat_cfg, concat_ckpt, ubrgf_cfg, ubrgf_ckpt,
            device, max_panels=3,
        )
    out_tmp.parent.mkdir(parents=True, exist_ok=True)
    out_tmp.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Parent Orchestrator (spawns fresh subprocess per model)
# ---------------------------------------------------------------------------

def collect_all_complexity_isolated(imgsz: int = IMGSZ) -> dict:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "protocol": "cpu_deploy_complexity_bs1_640x640_subprocess_isolated",
        "note": "FlopCounterMode counts 1 MAC = 2 FLOPs; gmacs_half_flopcounter = gflops_flopcounter / 2 for literature alignment.",
        "models": {},
    }
    print(f"=== Measuring Exact Model Complexity (1x6x{imgsz}x{imgsz}, CPU, subprocess-isolated) ===")
    for name, cfg_p in get_complexity_specs():
        if not cfg_p.exists():
            print(f"  [COMPLEXITY_SKIP] {name}: missing {cfg_p}")
            continue
        tmp_json = TMP_DIR / f"complexity_{name}.json"
        if tmp_json.exists():
            tmp_json.unlink()
        subprocess.run(
            [sys.executable, __file__, "--worker-complexity", "--cfg", str(cfg_p), "--out-tmp", str(tmp_json)],
            check=True,
        )
        res = json.loads(tmp_json.read_text(encoding="utf-8"))
        tmp_json.unlink(missing_ok=True)
        out["models"][name] = res
        sig = res["fusion_signature_deploy"]
        extra = ""
        if "thop" in res and "gmacs" in res["thop"]:
            extra += f" | thop={res['thop']['gmacs']:.2f} GMACs"
        if "fvcore" in res and "gflops_fvcore" in res["fvcore"]:
            extra += f" | fvcore={res['fvcore']['gflops_fvcore']:.2f} G"
        print(
            f"  [COMPLEXITY] {name:20s} | train={res['train_params_m']:6.3f}M | "
            f"deploy={res['deploy_params_m']:6.3f}M | FlopCounter={res['gflops_flopcounter']:6.2f} GFLOPs "
            f"({res['gmacs_half_flopcounter']:6.2f} GMACs) | use_u_mod={sig['use_u_mod']} | use_hf={sig['use_hf']}{extra}"
        )
    return out


def main():
    parser = argparse.ArgumentParser(description="Paper 1 stress test, complexity measurement & qualitative vis.")
    parser.add_argument("--measure-complexity-only", action="store_true", help="Only measure exact Params/FLOPs on CPU and save JSON.")
    # Internal isolated worker modes
    parser.add_argument("--worker-complexity", action="store_true")
    parser.add_argument("--worker-stress", action="store_true")
    parser.add_argument("--worker-vis", action="store_true")
    parser.add_argument("--dataset", type=str, choices=["llvip", "m3fd"])
    parser.add_argument("--model-name", type=str)
    parser.add_argument("--cfg", type=str)
    parser.add_argument("--ckpt", type=str)
    parser.add_argument("--out-tmp", type=str)
    args = parser.parse_args()

    if args.worker_complexity:
        _worker_complexity(Path(args.cfg), Path(args.out_tmp))
        return
    if args.worker_stress:
        _worker_stress(args.dataset, args.model_name, Path(args.cfg), Path(args.ckpt), Path(args.out_tmp))
        return
    if args.worker_vis:
        _worker_vis(args.dataset, Path(args.out_tmp))
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    complexity = collect_all_complexity_isolated(imgsz=IMGSZ)
    OUT_COMPLEXITY_JSON.write_text(json.dumps(complexity, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[COMPLEXITY_JSON_SAVED] {OUT_COMPLEXITY_JSON}")

    if args.measure_complexity_only:
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        print("PAPER1_COMPLEXITY_ONLY_DONE")
        return

    print("=== Paper 1 Official Test Expanded Stress & Qualitative Vis (subprocess-isolated) ===")

    result = {
        "protocol": "official_test_expanded_stress_deterministic_seed12345_subprocess_isolated",
        "imgsz": IMGSZ,
        "batch_size": BATCH_SIZE,
        "score_thr": SCORE_THR,
        "core_modes": list(CORE_MODES),
        "shift_modes": list(SHIFT_MODES),
        "u_mod_inference_sensitivity_note": (
            "Inference-time toggling of use_u_mod=False on trained U-BRGF_Final_s42 weights. "
            "Sensitivity check only; does NOT replace paired training ablation (noUMod)."
        ),
        "model_complexity": complexity["models"],
        "llvip": {},
        "m3fd": {},
        "u_mod_inference_sensitivity": {},
        "qualitative_vis": {},
    }

    datasets_models = [
        (
            "llvip",
            [
                ("Concat-1x1", CFG_DIR / "deim_hgnetv2_s_llvip_rgbt_concat.yml", OUT_ROOT / "deim_dfine_s_llvip_rgbt_concat_24e"),
                ("U-BRGF_noAMDA", CFG_DIR / "deim_hgnetv2_s_llvip_ubrgf_noamda.yml", OUT_ROOT / "deim_dfine_s_llvip_ubrgf_noamda_24e"),
                ("U-BRGF_Final_s42", CFG_DIR / "deim_hgnetv2_s_llvip_ubrgf_final_s42.yml", OUT_ROOT / "deim_dfine_s_llvip_ubrgf_final_s42_24e"),
            ],
        ),
        (
            "m3fd",
            [
                ("Concat-1x1", CFG_DIR / "deim_hgnetv2_s_m3fd_rgbt_concat.yml", OUT_ROOT / "deim_dfine_s_m3fd_rgbt_concat_36e"),
                ("Concat+AMDA", CFG_DIR / "deim_hgnetv2_s_m3fd_concat_amda.yml", OUT_ROOT / "deim_dfine_s_m3fd_concat_amda_36e"),
                ("U-BRGF_noAMDA", CFG_DIR / "deim_hgnetv2_s_m3fd_ubrgf_noamda.yml", OUT_ROOT / "deim_dfine_s_m3fd_ubrgf_noamda_36e"),
                ("U-BRGF_noUMod", CFG_DIR / "deim_hgnetv2_s_m3fd_ubrgf_noumod.yml", OUT_ROOT / "deim_dfine_s_m3fd_ubrgf_noumod_36e"),
                ("U-BRGF_Final_s42", CFG_DIR / "deim_hgnetv2_s_m3fd_brgf_v1c_noglob.yml", OUT_ROOT / "deim_dfine_s_m3fd_brgf_v1c_noglob_36e"),
            ],
        ),
    ]

    for ds_name, model_list in datasets_models:
        for name, cfg_p, run_dir in model_list:
            ckpt = pick_best_ckpt(run_dir)
            if not cfg_p.exists() or ckpt is None:
                print(f"[SKIP] {ds_name.upper()} {name} (missing cfg or ckpt: {ckpt})")
                continue
            tmp_json = TMP_DIR / f"stress_{ds_name}_{name}.json"
            if tmp_json.exists():
                tmp_json.unlink()
            subprocess.run(
                [
                    sys.executable, __file__,
                    "--worker-stress",
                    "--dataset", ds_name,
                    "--model-name", name,
                    "--cfg", str(cfg_p),
                    "--ckpt", str(ckpt),
                    "--out-tmp", str(tmp_json),
                ],
                check=True,
            )
            payload = json.loads(tmp_json.read_text(encoding="utf-8"))
            tmp_json.unlink(missing_ok=True)
            result[ds_name][name] = payload["entry"]
            if payload.get("u_mod_inference_sensitivity") is not None:
                result["u_mod_inference_sensitivity"][ds_name] = payload["u_mod_inference_sensitivity"]
            OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[STRESS_JSON_SAVED] {OUT_JSON}")

    # --- Qualitative Visualization Panels (isolated subprocess per dataset) ---
    for ds_name in ("llvip", "m3fd"):
        tmp_vis = TMP_DIR / f"vis_{ds_name}.json"
        if tmp_vis.exists():
            tmp_vis.unlink()
        try:
            subprocess.run(
                [sys.executable, __file__, "--worker-vis", "--dataset", ds_name, "--out-tmp", str(tmp_vis)],
                check=True,
            )
            result["qualitative_vis"][ds_name] = json.loads(tmp_vis.read_text(encoding="utf-8"))
            tmp_vis.unlink(missing_ok=True)
        except Exception as e:
            print(f"[VIS_WARN] {ds_name.upper()} vis error: {e}")

    OUT_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print("PAPER1_TEST_STRESS_AND_VIS_DONE")


if __name__ == "__main__":
    main()
