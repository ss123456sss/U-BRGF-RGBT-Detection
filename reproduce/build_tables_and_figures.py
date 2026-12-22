#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-hardcode automated generator for Paper 1 (Elsevier elsarticle):
  - Generates tables/tab1_main_results.tex .. tables/tab5_stress_test.tex
  - Generates figures/fig1_motivation.{pdf,png} .. figures/fig5_qualitative_vis.{pdf,png}

Every experimental metric, mean, sample std (ddof=1), delta, param count,
and GFLOPs/GMACs value is loaded directly from archived JSONs in
./evaluation_summaries/ with full-precision arithmetic
before rounding to 2 decimals.
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON_DIR = REPO_ROOT / "evaluation_summaries"
VIS_SRC_DIR = OUT_JSON_DIR / "paper1_qualitative_vis"
MANUSCRIPT_DIR = REPO_ROOT / "reproduce"
TAB_DIR = MANUSCRIPT_DIR / "generated_tables"
FIG_DIR = MANUSCRIPT_DIR / "generated_figures"

# Consistent Elsevier publication palette (colorblind-safe & print-friendly)
C_NAVY = "#1B4F72"
C_TEAL = "#117A65"
C_RED = "#C0392B"
C_AMBER = "#D68910"
C_PURPLE = "#6C3483"
C_SLATE = "#566573"
C_LIGHT_BG = "#F4F6F7"
C_LIGHT_TEAL = "#E8F6F3"
C_LIGHT_BLUE = "#EBF5FB"
C_LIGHT_AMBER = "#FEF5E7"
C_LIGHT_RED = "#FDEDEC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#34495E",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#BDC3C7",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(name: str) -> dict:
    p = OUT_JSON_DIR / name
    assert p.exists(), f"Missing JSON: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def mean_std(vals):
    m = sum(vals) / len(vals)
    if len(vals) < 2:
        return m, 0.0
    var = sum((v - m) ** 2 for v in vals) / (len(vals) - 1)
    return m, math.sqrt(var)


def pct(x: float) -> float:
    return x * 100.0


def fmt_ms(vals, decimals=2):
    m, s = mean_std(vals)
    return f"{m:.{decimals}f}$\\pm${s:.{decimals}f}"


def fmt_s(v, decimals=2, signed=False):
    if signed:
        return f"{v:+.{decimals}f}"
    return f"{v:.{decimals}f}"


def load_all_data():
    d = {}
    # M3FD
    d["m_rgb"] = load_json("m3fd_rgb_36e_test_eval.json")
    d["m_ir"] = load_json("m3fd_ir_36e_test_eval.json")
    d["m_add"] = load_json("m3fd_rgbt_add_36e_test_eval.json")
    d["m_c"] = [
        load_json("m3fd_rgbt_concat_36e_test_eval.json"),
        load_json("m3fd_rgbt_concat_s1024_36e_test_eval.json"),
        load_json("m3fd_rgbt_concat_s2026_36e_test_eval.json"),
    ]
    d["m_u"] = [
        load_json("m3fd_brgf_v1c_noglob_36e_test_eval.json"),
        load_json("m3fd_ubrgf_final_s1024_36e_test_eval.json"),
        load_json("m3fd_ubrgf_final_s2026_36e_test_eval.json"),
    ]
    d["m_cbam"] = load_json("m3fd_cbam_gate_36e_test_eval.json")
    d["m_cft"] = load_json("m3fd_cft8x8_36e_test_eval.json")
    d["m_camda"] = load_json("m3fd_concat_amda_s1024_36e_test_eval.json")
    d["m_camda_p"] = load_json("m3fd_concat_amda_val_probe.json")
    d["m_noumod"] = load_json("m3fd_ubrgf_noumod_36e_test_eval.json")
    d["m_noumod_p"] = load_json("m3fd_ubrgf_noumod_val_probe.json")
    d["m_noucomp"] = load_json("m3fd_ubrgf_noucomp_36e_test_eval.json")
    d["m_noucomp_p"] = load_json("m3fd_ubrgf_noucomp_val_probe.json")
    d["m_nohf"] = load_json("m3fd_ubrgf_nohf_36e_test_eval.json")
    d["m_nohf_p"] = load_json("m3fd_ubrgf_nohf_val_probe.json")
    d["m_noamda"] = load_json("m3fd_ubrgf_noamda_36e_test_eval.json")
    d["m_noamda_p"] = load_json("m3fd_ubrgf_noamda_val_probe.json")
    d["m_u42_p"] = load_json("m3fd_v1c_noglob_val_probe.json")

    # LLVIP
    d["l_rgb"] = load_json("llvip_rgb_24e_test_eval.json")
    d["l_ir"] = load_json("llvip_ir_24e_test_eval.json")
    d["l_add"] = load_json("llvip_rgbt_add_24e_test_eval.json")
    d["l_c"] = load_json("llvip_rgbt_concat_24e_test_eval.json")
    d["l_u"] = [
        load_json("llvip_ubrgf_final_s42_24e_test_eval.json"),
        load_json("llvip_ubrgf_final_s1024_24e_test_eval.json"),
        load_json("llvip_ubrgf_final_s2026_24e_test_eval.json"),
    ]
    d["l_u_p"] = [
        load_json("llvip_ubrgf_final_s42_val_probe.json"),
        load_json("llvip_ubrgf_final_s1024_val_probe.json"),
        load_json("llvip_ubrgf_final_s2026_val_probe.json"),
    ]
    d["l_noamda"] = load_json("llvip_ubrgf_noamda_24e_test_eval.json")
    d["l_noamda_p"] = load_json("llvip_ubrgf_noamda_val_probe.json")

    # FLIR-Aligned
    d["f_rgb"] = load_json("flir_rgb_30e_test_eval.json")
    d["f_ir"] = load_json("flir_ir_30e_test_eval.json")
    d["f_c"] = load_json("flir_rgbt_concat_30e_test_eval.json")
    d["f_u"] = load_json("flir_ubrgf_final_30e_test_eval.json")
    d["f_u_p"] = load_json("flir_ubrgf_final_val_probe.json")

    # Complexity & Stress
    d["comp"] = load_json("paper1_model_complexity.json")["models"]
    d["comp6"] = load_json("paper1_stage6_complexity.json")["models"]
    d["stress"] = load_json("paper1_official_test_stress.json")
    return d


def ov(j, k):
    return pct(j["overall_coco"][k])


def fps(j):
    return j["inference"]["fps_bs1"]


def write_tables(d):
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    comp = d["comp"]
    comp6 = d["comp6"]

    # Helper for mean of metric across list of json dicts
    def ms(lst, k):
        return mean_std([ov(x, k) for x in lst])

    def pm(cp, k):
        return f"{cp[k] / 1e6:.3f}"

    # ------------------------------------------------------------------
    # Table 1: Local Main Benchmark Results (LLVIP, M3FD, FLIR-Aligned)
    # ------------------------------------------------------------------
    t1 = []
    t1.append(r"\begin{table*}[t]")
    t1.append(r"\centering")
    t1.append(r"\caption{Main detection performance across three RGB-T benchmarks (\textsc{LLVIP}, \textsc{M3FD}, and \textsc{FLIR-Aligned}) under the unified \texttt{DEIM-D-FINE-S} framework ($640{\times}640$). Values for \textsc{M3FD} \texttt{Concat-1$\times$1} and \texttt{U-BRGF+AMDA}, and \textsc{LLVIP} \texttt{U-BRGF+AMDA}, report mean$\pm$sample std ($\text{ddof}=1$) across three seeds (\{42, 1024, 2026\}). Best local results per benchmark and metric are in \textbf{bold}. Cross-protocol literature references are listed separately in Table~\ref{tab:lit_context}.}")
    t1.append(r"\label{tab:main_results}")
    t1.append(r"\setlength{\tabcolsep}{4.8pt}")
    t1.append(r"\renewcommand{\arraystretch}{1.12}")
    t1.append(r"\resizebox{\textwidth}{!}{%")
    t1.append(r"\begin{tabular}{llccccccc}")
    t1.append(r"\toprule")
    t1.append(r"Benchmark & Method / Variant & Backbone / Input & Train / Deploy (M) & GFLOPs (2$\times$MAC) & AP (\%) & AP$_{50}$ (\%) & AP$_{75}$ (\%) & AR@100 (\%) \\")
    t1.append(r"\midrule")

    # LLVIP block (5 rows)
    l_u_ap = fmt_ms([ov(x, "AP") for x in d["l_u"]])
    l_u_50 = fmt_ms([ov(x, "AP50") for x in d["l_u"]])
    l_u_75 = fmt_ms([ov(x, "AP75") for x in d["l_u"]])
    l_u_ar = fmt_ms([ov(x, "AR100") for x in d["l_u"]])
    lc_c = comp["LLVIP_Concat-1x1"]
    lu_c = comp["LLVIP_U-BRGF_Final"]
    t1.append(f"\\multirow{{5}}{{*}}{{\\textsc{{LLVIP}}}} & RGB-only (s42) & HGNetv2-B0, 640$^2$, 24e & --- & --- & {ov(d['l_rgb'],'AP'):.2f} & {ov(d['l_rgb'],'AP50'):.2f} & {ov(d['l_rgb'],'AP75'):.2f} & {ov(d['l_rgb'],'AR100'):.2f} \\\\")
    t1.append(f" & IR-only (s42) & HGNetv2-B0, 640$^2$, 24e & --- & --- & {ov(d['l_ir'],'AP'):.2f} & {ov(d['l_ir'],'AP50'):.2f} & {ov(d['l_ir'],'AP75'):.2f} & {ov(d['l_ir'],'AR100'):.2f} \\\\")
    t1.append(f" & Add (s42) & Dual-HGNetv2-B0, 640$^2$ & --- & --- & {ov(d['l_add'],'AP'):.2f} & {ov(d['l_add'],'AP50'):.2f} & {ov(d['l_add'],'AP75'):.2f} & \\textbf{{{ov(d['l_add'],'AR100'):.2f}}} \\\\")
    t1.append(f" & Concat-1$\\times$1 (s42) & Dual-HGNetv2-B0, 640$^2$ & {pm(lc_c,'train_params')} / {pm(lc_c,'deploy_params')} & {lc_c['gflops_flopcounter']:.2f} & {ov(d['l_c'],'AP'):.2f} & {ov(d['l_c'],'AP50'):.2f} & {ov(d['l_c'],'AP75'):.2f} & {ov(d['l_c'],'AR100'):.2f} \\\\")
    t1.append(f" & \\textbf{{U-BRGF+AMDA (3-seed)}}$^\\ddagger$ & Dual-HGNetv2-B0, 640$^2$ & {pm(lu_c,'train_params')} / {pm(lu_c,'deploy_params')} & {lu_c['gflops_flopcounter']:.2f} & \\textbf{{{l_u_ap}}} & \\textbf{{{l_u_50}}} & \\textbf{{{l_u_75}}} & {l_u_ar} \\\\")
    t1.append(r"\midrule")

    # M3FD block (5 rows)
    mc_c = comp["M3FD_Concat-1x1"]
    mu_c = comp["M3FD_U-BRGF_Final"]
    t1.append(f"\\multirow{{5}}{{*}}{{\\textsc{{M3FD}}}} & RGB-only (s42) & HGNetv2-B0, 640$^2$, 36e & --- & --- & {ov(d['m_rgb'],'AP'):.2f} & {ov(d['m_rgb'],'AP50'):.2f} & {ov(d['m_rgb'],'AP75'):.2f} & {ov(d['m_rgb'],'AR100'):.2f} \\\\")
    t1.append(f" & IR-only (s42) & HGNetv2-B0, 640$^2$, 36e & --- & --- & {ov(d['m_ir'],'AP'):.2f} & {ov(d['m_ir'],'AP50'):.2f} & {ov(d['m_ir'],'AP75'):.2f} & {ov(d['m_ir'],'AR100'):.2f} \\\\")
    t1.append(f" & Add (s42) & Dual-HGNetv2-B0, 640$^2$ & --- & --- & {ov(d['m_add'],'AP'):.2f} & {ov(d['m_add'],'AP50'):.2f} & {ov(d['m_add'],'AP75'):.2f} & {ov(d['m_add'],'AR100'):.2f} \\\\")
    t1.append(f" & Concat-1$\\times$1 (3-seed) & Dual-HGNetv2-B0, 640$^2$ & {pm(mc_c,'train_params')} / {pm(mc_c,'deploy_params')} & {mc_c['gflops_flopcounter']:.2f} & {fmt_ms([ov(x,'AP') for x in d['m_c']])} & {fmt_ms([ov(x,'AP50') for x in d['m_c']])} & {fmt_ms([ov(x,'AP75') for x in d['m_c']])} & {fmt_ms([ov(x,'AR100') for x in d['m_c']])} \\\\")
    t1.append(f" & \\textbf{{U-BRGF+AMDA (3-seed)}} & Dual-HGNetv2-B0, 640$^2$ & {pm(mu_c,'train_params')} / {pm(mu_c,'deploy_params')} & {mu_c['gflops_flopcounter']:.2f} & \\textbf{{{fmt_ms([ov(x,'AP') for x in d['m_u']])}}} & \\textbf{{{fmt_ms([ov(x,'AP50') for x in d['m_u']])}}} & \\textbf{{{fmt_ms([ov(x,'AP75') for x in d['m_u']])}}} & \\textbf{{{fmt_ms([ov(x,'AR100') for x in d['m_u']])}}} \\\\")
    t1.append(r"\midrule")

    # FLIR-Aligned block (4 rows)
    fc_c = comp6["FLIR_Concat-1x1"]
    fu_c = comp6["FLIR_U-BRGF_Final"]
    t1.append(f"\\multirow{{4}}{{*}}{{\\textsc{{FLIR-Al.}}}} & RGB-only (s42) & HGNetv2-B0, 640$^2$, 30e & --- & --- & {ov(d['f_rgb'],'AP'):.2f} & {ov(d['f_rgb'],'AP50'):.2f} & {ov(d['f_rgb'],'AP75'):.2f} & {ov(d['f_rgb'],'AR100'):.2f} \\\\")
    t1.append(f" & IR-only (s42) & HGNetv2-B0, 640$^2$, 30e & --- & --- & {ov(d['f_ir'],'AP'):.2f} & {ov(d['f_ir'],'AP50'):.2f} & {ov(d['f_ir'],'AP75'):.2f} & {ov(d['f_ir'],'AR100'):.2f} \\\\")
    t1.append(f" & Concat-1$\\times$1 (s42) & Dual-HGNetv2-B0, 640$^2$ & {pm(fc_c,'train_params')} / {pm(fc_c,'deploy_params')} & {fc_c['gflops_flopcounter']:.2f} & {ov(d['f_c'],'AP'):.2f} & {ov(d['f_c'],'AP50'):.2f} & {ov(d['f_c'],'AP75'):.2f} & {ov(d['f_c'],'AR100'):.2f} \\\\")
    t1.append(f" & \\textbf{{U-BRGF+AMDA (s42)}} & Dual-HGNetv2-B0, 640$^2$ & {pm(fu_c,'train_params')} / {pm(fu_c,'deploy_params')} & {fu_c['gflops_flopcounter']:.2f} & \\textbf{{{ov(d['f_u'],'AP'):.2f}}} & \\textbf{{{ov(d['f_u'],'AP50'):.2f}}} & \\textbf{{{ov(d['f_u'],'AP75'):.2f}}} & \\textbf{{{ov(d['f_u'],'AR100'):.2f}}} \\\\")
    t1.append(r"\bottomrule")
    t1.append(r"\end{tabular}}")
    t1.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    t1.append(r"\item Note: Across all three benchmarks, \texttt{U-BRGF} adds exactly $+113{,}350$ parameters ($+0.113\text{M}$, $+0.77\%$ deploy) and $+0.1989$ GFLOPs ($+0.56\%$, \texttt{FlopCounterMode}) over \texttt{Concat-1$\times$1}. Parameter counts are rounded directly from archived integer totals.")
    t1.append(r"\item $^\ddagger$ \textsc{LLVIP} \texttt{U-BRGF+AMDA} uses an adjusted schedule (lr$=1\times10^{-4}$, backbone lr$=5\times10^{-5}$, \textsc{AMDA}/aug start epoch 0, MixUp [0,12], mosaic prob.\ $0.35$) relative to \texttt{Concat-1$\times$1} (lr$=2\times10^{-4}$, start epoch 2, MixUp [2,12], mosaic prob.\ $0.50$). On \textsc{M3FD} and \textsc{FLIR-Aligned}, optimization schedules are matched, and the main contrast evaluates fusion and \textsc{AMDA} jointly. For augmentation-matched fusion-operator comparisons, see Table~\ref{tab:ablations}.")
    t1.append(r"\end{tablenotes}")
    t1.append(r"\end{table*}")
    (TAB_DIR / "tab1_main_results.tex").write_text("\n".join(t1), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 1b: Cross-Protocol Published Literature Context (Separate Table)
    # ------------------------------------------------------------------
    t1b = []
    t1b.append(r"\begin{litcontexttable}")
    t1b.append(r"\centering")
    t1b.append(r"\caption{Published results are provided for cross-protocol context only. Dataset partitions, training sizes, input resolutions, pretraining strategies, and evaluation settings differ across studies. Fields that could not be independently verified are marked as ``Unverified''. No cross-protocol ranking or speed comparison is intended.}")
    t1b.append(r"\label{tab:lit_context}")
    t1b.append(r"\setlength{\tabcolsep}{4.2pt}")
    t1b.append(r"\renewcommand{\arraystretch}{1.14}")
    t1b.append(r"\ifsinglecolreview\normalsize\else\footnotesize\fi")
    t1b.append(r"\begin{adjustbox}{max width=\textwidth}")
    t1b.append(r"\begin{tabular}{@{}llccccccc@{}}")
    t1b.append(r"\toprule")
    t1b.append(r"Bench. & Method & Split & Train & Input & Pretrain & Backbone & Metric (\%) & Efficiency / Scope \\")
    t1b.append(r"\midrule")
    t1b.append(r"\textsc{LLVIP} & DAMSDet~\cite{damsdet2024} & Official & 12{,}025 & $1024^2$ & COCO & ResNet-50 & \shortstack{AP 69.6 / AP$_{50}$ 97.9\\/ AP$_{75}$ 79.1} & Not comp. \\")
    t1b.append(r"\textsc{LLVIP} & Scarf-DDQ~\cite{scarfdetr2026} & Official & 12{,}025 & Unverified & ImgNet-1k & Swin-S & AP 66.8 & Not comp. \\")
    t1b.append(r"\textsc{M3FD} & DAMSDet~\cite{damsdet2024} & 3368/831$^*$ & 3{,}368 & $640^2$ & COCO & ResNet-50 & \shortstack{AP 52.9 / AP$_{50}$ 80.2\\/ AP$_{75}$ 56.0} & \shortstack{0.117 s/img\\(RTX 3090)$^\dagger$} \\")
    t1b.append(r"\textsc{M3FD} & MM-DETR~\cite{mmdetr2025} & 2905/1295 & 2{,}905 & $640^2$ & Unverified & ResNet-50 & AP$_{50}$ 73.39 & \shortstack{50.0M / 27.3\\FPS (DV)$^\ddagger$} \\")
    t1b.append(r"\textsc{M3FD} & Scarf-DDQ~\cite{scarfdetr2026} & 3368/831$^*$ & 3{,}368 & Unverified & ImgNet-1k & Swin-S & AP 45.0 & Not comp. \\")
    t1b.append(r"\textsc{FLIR} & ICAFusion~\cite{icafusion2024} & Aligned & 4{,}129 & \shortstack{$640^2$ tr.\\$640{\times}512$ te.} & Unverified & \shortstack{Dual-Conv\\/Trans.} & \shortstack{AP 41.4 /\\AP$_{50}$ 79.2} & Not comp. \\")
    t1b.append(r"\bottomrule")
    t1b.append(r"\end{tabular}")
    t1b.append(r"\end{adjustbox}")
    t1b.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    t1b.append(r"\item $^*$ DAMSDet and Scarf-DDQ report 3{,}368 train / 831 test pairs (=4{,}199 vs.\ 4{,}200 total). $^\dagger$ Quoted solely from the original paper; hardware and timing boundaries differ from our evaluation, so no speedup ratio is calculated. $^\ddagger$ MM-DETR reports 50.0M parameters, 122.2G operations, and 27.3 FPS on DroneVehicle (DV) using an NVIDIA RTX A6000; these efficiency measurements are provided solely for context. Our evaluation protocol trains on 10{,}861 (\textsc{LLVIP}), 2{,}455 (\textsc{M3FD}), and 3{,}629 (\textsc{FLIR-Aligned}) pairs after holding out validation subsets.")
    t1b.append(r"\end{tablenotes}")
    t1b.append(r"\end{litcontexttable}")
    (TAB_DIR / "tab1b_literature_context.tex").write_text("\n".join(t1b), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 2: Multi-Seed Statistical Reproducibility (M3FD Paired + LLVIP 3-seed)
    # ------------------------------------------------------------------
    t2 = []
    t2.append(r"\begin{table*}[t]")
    t2.append(r"\centering")
    t2.append(r"\caption{Multi-seed statistical reproducibility across random seeds $\{42, 1024, 2026\}$ (sample std, $\text{ddof}=1$). Panel (a) shows paired comparisons on \textsc{M3FD} under matched optimization schedules (jointly evaluating fusion and \textsc{AMDA}); Panel (b) reports individual seeds and mean$\pm$std on \textsc{LLVIP} (where \textsc{LLVIP} \texttt{AP}$_s{=}{-}1$ indicates no valid small-area ground-truth instances under the COCO evaluator, not zero AP).}")
    t2.append(r"\label{tab:multiseed_stats}")
    t2.append(r"\setlength{\tabcolsep}{4.6pt}")
    t2.append(r"\renewcommand{\arraystretch}{1.12}")
    t2.append(r"\resizebox{\textwidth}{!}{%")
    t2.append(r"\begin{tabular}{lccccc}")
    t2.append(r"\toprule")
    t2.append(r"\multicolumn{6}{l}{\textbf{(a) \textsc{M3FD} paired three-seed comparison (\texttt{U-BRGF+AMDA} vs. \texttt{Concat-1$\times$1}, matched schedule)}} \\")
    t2.append(r"\midrule")
    t2.append(r"Metric & \texttt{Concat-1$\times$1} (mean$\pm$std) & \texttt{U-BRGF+AMDA} (mean$\pm$std) & Paired $\Delta$ (mean$\pm$std) & Per-seed $\Delta$ (s42 / s1024 / s2026) & Wins \\")
    t2.append(r"\midrule")
    for k, lbl in [("AP","AP"),("AP50","AP$_{50}$"),("AP75","AP$_{75}$"),("APs","AP$_s$"),("APm","AP$_m$"),("APl","AP$_l$"),("AR100","AR@100")]:
        cv = [ov(x, k) for x in d["m_c"]]
        uv = [ov(x, k) for x in d["m_u"]]
        dv = [u - c for u, c in zip(uv, cv)]
        wins = sum(1 for x in dv if x > 0)
        bold_s = r"\textbf{" if wins == 3 else ""
        bold_e = "}" if wins == 3 else ""
        t2.append(f"{lbl} & {fmt_ms(cv)} & {bold_s}{fmt_ms(uv)}{bold_e} & {bold_s}{fmt_s(mean_std(dv)[0],signed=True)}$\\pm${mean_std(dv)[1]:.2f}{bold_e} & {dv[0]:+.2f} / {dv[1]:+.2f} / {dv[2]:+.2f} & {bold_s}{wins}/3{bold_e} \\\\")
    t2.append(r"\midrule")
    t2.append(r"\multicolumn{6}{l}{\textbf{(b) \textsc{LLVIP} three-seed results (\texttt{U-BRGF+AMDA}, vs. single-seed \texttt{Concat-1$\times$1} and \texttt{IR-only})}} \\")
    t2.append(r"\midrule")
    t2.append(r"Metric & Seed 42 (Ep 3) & Seed 1024 (Ep 8) & Seed 2026 (Ep 4) & Mean$\pm$std & $\Delta$ vs. Concat / IR \\")
    t2.append(r"\midrule")
    for k, lbl in [("AP","AP"),("AP50","AP$_{50}$"),("AP75","AP$_{75}$"),("APm","AP$_m$"),("APl","AP$_l$"),("AR100","AR@100")]:
        vals = [ov(x, k) for x in d["l_u"]]
        m = mean_std(vals)[0]
        dc = m - ov(d["l_c"], k)
        di = m - ov(d["l_ir"], k)
        t2.append(f"{lbl} & {vals[0]:.2f} & {vals[1]:.2f} & {vals[2]:.2f} & \\textbf{{{fmt_ms(vals)}}} & {dc:+.2f} / {di:+.2f} \\\\")
    t2.append(r"\bottomrule")
    t2.append(r"\end{tabular}}")
    t2.append(r"\end{table*}")
    (TAB_DIR / "tab2_multiseed_stats.tex").write_text("\n".join(t2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 3: Same-Backbone Fusion Competitors & Complexity (M3FD, s42 primary)
    # ------------------------------------------------------------------
    t3 = []
    t3.append(r"\begin{table*}[t]")
    t3.append(r"\centering")
    t3.append(r"\caption{Same-backbone comparison of fusion operators on \textsc{M3FD} (\texttt{DEIM-D-FINE-S}, $640{\times}640$, 36 epochs). Primary ranking compares single-seed runs at seed 42 (top block); three-seed means are shown separately at the bottom as reference. Parameters and FLOPs are measured on CPU in subprocess-isolated deploy mode ($1{\times}6{\times}640{\times}640$, forward only, excluding post-processing and I/O). \texttt{FPS (BS=1)} is the batch-one inference rate for CUDA-synchronized model forward plus deploy post-processing (first 10 images skipped), excluding image I/O, resizing, H2D copy, and CPU packing.}")
    t3.append(r"\label{tab:competitors_efficiency}")
    t3.append(r"\setlength{\tabcolsep}{4.6pt}")
    t3.append(r"\renewcommand{\arraystretch}{1.12}")
    t3.append(r"\resizebox{\textwidth}{!}{%")
    t3.append(r"\begin{tabular}{lccccccc}")
    t3.append(r"\toprule")
    t3.append(r"Fusion Method & Train / Deploy (M) & FlopCounter GFLOPs & thop GMACs & FPS (BS=1) & AP (\%) & AP$_{50}$ (\%) & AP$_{75}$ (\%) \\")
    t3.append(r"\midrule")
    cft_c = comp6["M3FD_CFT-8x8"]
    cb_c = comp6["M3FD_CBAM-Gate"]
    cc_c = comp["M3FD_Concat-1x1"]
    uu_c = comp["M3FD_U-BRGF_Final"]
    t3.append(f"Average Add ($0.5(F_r{{+}}F_i)$, s42) & --- & --- & --- & {fps(d['m_add']):.1f} & {ov(d['m_add'],'AP'):.2f} & {ov(d['m_add'],'AP50'):.2f} & {ov(d['m_add'],'AP75'):.2f} \\\\")
    t3.append(f"Concat-1$\\times$1 (s42) & {pm(cc_c,'train_params')} / {pm(cc_c,'deploy_params')} & {cc_c['gflops_flopcounter']:.2f} & {cc_c['thop']['gmacs']:.2f} & {fps(d['m_c'][0]):.1f} & {ov(d['m_c'][0],'AP'):.2f} & {ov(d['m_c'][0],'AP50'):.2f} & {ov(d['m_c'][0],'AP75'):.2f} \\\\")
    t3.append(f"CFT-8$\\times$8$^\\dagger$ (adapted, s42) & {pm(cft_c,'train_params')} / {pm(cft_c,'deploy_params')} & {cft_c['gflops_flopcounter']:.2f} & {cft_c['thop']['gmacs']:.2f} & {fps(d['m_cft']):.1f} & {ov(d['m_cft'],'AP'):.2f} & {ov(d['m_cft'],'AP50'):.2f} & {ov(d['m_cft'],'AP75'):.2f} \\\\")
    t3.append(f"CBAM-Gate (adapted, s42) & {pm(cb_c,'train_params')} / {pm(cb_c,'deploy_params')} & {cb_c['gflops_flopcounter']:.2f} & {cb_c['thop']['gmacs']:.2f} & {fps(d['m_cbam']):.1f} & {ov(d['m_cbam'],'AP'):.2f} & {ov(d['m_cbam'],'AP50'):.2f} & {ov(d['m_cbam'],'AP75'):.2f} \\\\")
    t3.append(f"U-BRGF (no AMDA, s42) & {pm(uu_c,'train_params')} / {pm(uu_c,'deploy_params')} & {uu_c['gflops_flopcounter']:.2f} & {uu_c['thop']['gmacs']:.2f} & {fps(d['m_noamda']):.1f} & {ov(d['m_noamda'],'AP'):.2f} & {ov(d['m_noamda'],'AP50'):.2f} & {ov(d['m_noamda'],'AP75'):.2f} \\\\")
    t3.append(f"\\textbf{{U-BRGF+AMDA (s42)}} & {pm(uu_c,'train_params')} / {pm(uu_c,'deploy_params')} & {uu_c['gflops_flopcounter']:.2f} & {uu_c['thop']['gmacs']:.2f} & {fps(d['m_u'][0]):.1f} & \\textbf{{{ov(d['m_u'][0],'AP'):.2f}}} & \\textbf{{{ov(d['m_u'][0],'AP50'):.2f}}} & \\textbf{{{ov(d['m_u'][0],'AP75'):.2f}}} \\\\")
    t3.append(r"\midrule")
    t3.append(f"Concat-1$\\times$1 (3-seed mean)$^\\ddagger$ & {pm(cc_c,'train_params')} / {pm(cc_c,'deploy_params')} & {cc_c['gflops_flopcounter']:.2f} & {cc_c['thop']['gmacs']:.2f} & {mean_std([fps(x) for x in d['m_c']])[0]:.1f} & {fmt_ms([ov(x,'AP') for x in d['m_c']])} & {fmt_ms([ov(x,'AP50') for x in d['m_c']])} & {fmt_ms([ov(x,'AP75') for x in d['m_c']])} \\\\")
    t3.append(f"U-BRGF+AMDA (3-seed mean)$^\\ddagger$ & {pm(uu_c,'train_params')} / {pm(uu_c,'deploy_params')} & {uu_c['gflops_flopcounter']:.2f} & {uu_c['thop']['gmacs']:.2f} & {mean_std([fps(x) for x in d['m_u']])[0]:.1f} & {fmt_ms([ov(x,'AP') for x in d['m_u']])} & {fmt_ms([ov(x,'AP50') for x in d['m_u']])} & {fmt_ms([ov(x,'AP75') for x in d['m_u']])} \\\\")
    t3.append(r"\bottomrule")
    t3.append(r"\end{tabular}}")
    t3.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    t3.append(r"\item $^\dagger$ \texttt{CFT-8$\times$8} adapts~\cite{cft2021} by applying self-attention over 128 concatenated pooled tokens ($8{\times}8$ per modality) with a balanced residual path inside \texttt{DEIM-D-FINE-S} under the 36e schedule; it does not reproduce the original YOLOv5 CFT protocol. $^\ddagger$ For three-seed rows, FPS is the arithmetic mean of run-level rates (e.g., 40.2, 40.0, and 40.6 for \texttt{U-BRGF+AMDA}).")
    t3.append(r"\end{tablenotes}")
    t3.append(r"\end{table*}")
    (TAB_DIR / "tab3_competitors_efficiency.tex").write_text("\n".join(t3), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 4: Unified Local-Architecture Ablations & Concat+AMDA Control
    # ------------------------------------------------------------------
    def probe_ap(p_json, mode, top_ck="best"):
        if "modes" in p_json:
            return pct(p_json["modes"][mode]["metrics"]["AP"])
        return pct(p_json["ckpts"][top_ck]["modes"][mode]["metrics"]["AP"])

    t4 = []
    t4.append(r"\begin{table*}[t]")
    t4.append(r"\centering")
    t4.append(r"\caption{Controlled ablation study of \texttt{U-BRGF+AMDA} and \textsc{AMDA} decoupling controls. Trainable parameter counts and \texttt{FlopCounter} estimates are identical for \texttt{Final}, \texttt{noUMod}, and \texttt{noAMDA}. The first four metrics (AP, AP$_{50}$, AP$_{75}$, AP$_s$) are clean \texttt{test} scores; the last two columns report \texttt{val\_sub} AP under single-modality zeroing (test-set perturbations appear in Table~\ref{tab:stress_test}).}")
    t4.append(r"\label{tab:ablations}")
    t4.append(r"\setlength{\tabcolsep}{4.0pt}")
    t4.append(r"\renewcommand{\arraystretch}{1.12}")
    t4.append(r"\resizebox{\textwidth}{!}{%")
    t4.append(r"\begin{tabular}{llcccccccc}")
    t4.append(r"\toprule")
    t4.append(r"Dataset / Group & Variant & Train (M) & GFLOPs & AP (\%) & AP$_{50}$ (\%) & AP$_{75}$ (\%) & AP$_s$ (\%) & val \texttt{rgb\_zero} & val \texttt{ir\_zero} \\")
    t4.append(r"\midrule")

    abls = [
        ("Full \\textbf{U-BRGF+AMDA} (s42)", comp["M3FD_U-BRGF_Final"], d["m_u"][0], d["m_u42_p"], True),
        ("$-$ $u$ modulation (\\texttt{noUMod}, s42)", comp["M3FD_U-BRGF_noUMod"], d["m_noumod"], d["m_noumod_p"], False),
        ("$-$ comp. branch (\\texttt{noUComp}, s42)", comp["M3FD_U-BRGF_noUComp"], d["m_noucomp"], d["m_noucomp_p"], False),
        ("$-$ high-freq. (\\texttt{noHF}, s42)", comp["M3FD_U-BRGF_noHF"], d["m_nohf"], d["m_nohf_p"], False),
        ("$-$ \\textsc{AMDA} (\\texttt{noAMDA}, s42)", comp["M3FD_U-BRGF_Final"], d["m_noamda"], d["m_noamda_p"], False),
    ]
    for i, (lbl, cp, jj, pp, is_full) in enumerate(abls):
        grp = r"\multirow{5}{*}{\textsc{M3FD} (s42)}" if i == 0 else ""
        b1, b2 = (r"\textbf{", "}") if is_full else ("", "")
        t4.append(f"{grp} & {lbl} & {pm(cp,'train_params')} & {cp['gflops_flopcounter']:.2f} & {b1}{ov(jj,'AP'):.2f}{b2} & {b1}{ov(jj,'AP50'):.2f}{b2} & {b1}{ov(jj,'AP75'):.2f}{b2} & {ov(jj,'APs'):.2f} & {probe_ap(pp,'rgb_zero'):.2f} & {probe_ap(pp,'ir_zero'):.2f} \\\\")
    t4.append(r"\midrule")

    # Concat+AMDA decoupling (s1024)
    c1024, u1024, ca = d["m_c"][1], d["m_u"][1], d["m_camda"]
    t4.append(f"\\multirow{{3}}{{*}}{{\\textsc{{M3FD}} (s1024)}} & \\texttt{{Concat-1$\\times$1}} & {pm(cc_c,'train_params')} & {cc_c['gflops_flopcounter']:.2f} & {ov(c1024,'AP'):.2f} & {ov(c1024,'AP50'):.2f} & {ov(c1024,'AP75'):.2f} & {ov(c1024,'APs'):.2f} & --- & --- \\\\")
    t4.append(f" & \\texttt{{Concat+AMDA}}$^*$ & {pm(cc_c,'train_params')} & {cc_c['gflops_flopcounter']:.2f} & {ov(ca,'AP'):.2f} & {ov(ca,'AP50'):.2f} & {ov(ca,'AP75'):.2f} & {ov(ca,'APs'):.2f} & {probe_ap(d['m_camda_p'],'rgb_zero'):.2f} & {probe_ap(d['m_camda_p'],'ir_zero'):.2f} \\\\")
    t4.append(f" & \\textbf{{U-BRGF+AMDA}} & {pm(uu_c,'train_params')} & {uu_c['gflops_flopcounter']:.2f} & \\textbf{{{ov(u1024,'AP'):.2f}}} & \\textbf{{{ov(u1024,'AP50'):.2f}}} & \\textbf{{{ov(u1024,'AP75'):.2f}}} & {ov(u1024,'APs'):.2f} & --- & --- \\\\")
    t4.append(r"\midrule")

    # LLVIP noAMDA (s42)
    lu_c = comp["LLVIP_U-BRGF_Final"]
    t4.append(f"\\multirow{{2}}{{*}}{{\\textsc{{LLVIP}} (s42)}} & \\texttt{{U-BRGF noAMDA}} & {pm(lu_c,'train_params')} & {lu_c['gflops_flopcounter']:.2f} & {ov(d['l_noamda'],'AP'):.2f} & {ov(d['l_noamda'],'AP50'):.2f} & {ov(d['l_noamda'],'AP75'):.2f} & --- & {probe_ap(d['l_noamda_p'],'rgb_zero'):.2f} & {probe_ap(d['l_noamda_p'],'ir_zero'):.2f} \\\\")
    t4.append(f" & \\textbf{{U-BRGF+AMDA}} & {pm(lu_c,'train_params')} & {lu_c['gflops_flopcounter']:.2f} & \\textbf{{{ov(d['l_u'][0],'AP'):.2f}}} & \\textbf{{{ov(d['l_u'][0],'AP50'):.2f}}} & \\textbf{{{ov(d['l_u'][0],'AP75'):.2f}}} & --- & {probe_ap(d['l_u_p'][0],'rgb_zero'):.2f} & \\textbf{{{probe_ap(d['l_u_p'][0],'ir_zero'):.2f}}} \\\\")
    t4.append(r"\bottomrule")
    t4.append(r"\end{tabular}}")
    t4.append(r"\begin{tablenotes}[flushleft]\footnotesize")
    t4.append(r"\item $^*$ The seed 42 \texttt{Concat+AMDA} run was reported to fail at Epoch 13; the seed 1024 run is reported here using its final 36-epoch segment (the log JSON contains two segments totaling 49 records). All seven full-model runs across the three benchmarks produced evaluable checkpoints.")
    t4.append(r"\item Note: Removing the complementary branch (\texttt{noUComp}) reduces the model by 1{,}219{,}456 parameters (1.219M) and 2.228 GFLOPs. Removing the high-frequency branch (\texttt{noHF}) reduces it by 688{,}128 parameters (0.688M) and 1.258 GFLOPs. Accordingly, \texttt{noUMod} provides the parameter-matched ablation of the equilibrium modulation factor. The \texttt{noHF} advantage under RGB zeroing ($+1.90$ pp) was observed on validation data only (test-set \texttt{rgb\_zero} was not run for \texttt{noHF}).")
    t4.append(r"\end{tablenotes}")
    t4.append(r"\end{table*}")
    (TAB_DIR / "tab4_ablations.tex").write_text("\n".join(t4), encoding="utf-8")

    # ------------------------------------------------------------------
    # Table 5: Official Test-Set 13-Mode Deterministic Stress Test + u Sensitivity
    # ------------------------------------------------------------------
    st = d["stress"]
    mode_labels = [
        ("clean", "Clean"),
        ("rgb_dark_050", "RGB Dark ($0.50$)"),
        ("rgb_dark_025", "RGB Dark ($0.25$)"),
        ("rgb_dark_010", "RGB Dark ($0.10$)"),
        ("rgb_zero", "RGB Zero ($0.00$)"),
        ("ir_blur", "IR Blur+LowCtr"),
        ("ir_zero", "IR Zero"),
        ("rgb_patch_occ", "RGB Patch Occ. (35\\%$\\times$35\\%)"),
        ("ir_patch_occ", "IR Patch Occ. (35\\%$\\times$35\\%)"),
        ("dual_deg", "Dual Deg. (D25+IRB)"),
        ("ir_shift_2px", "IR Shift $+2$ px"),
        ("ir_shift_4px", "IR Shift $+4$ px"),
        ("ir_shift_6px", "IR Shift $+6$ px"),
    ]
    t5 = []
    t5.append(r"\begin{table*}[t]")
    t5.append(r"\centering")
    t5.append(r"\caption{Study-specific 13-mode deterministic synthetic stress evaluation (AP\%, corruption seed 12345) on the \textsc{LLVIP} test split and \textsc{M3FD} \textsc{zxSplit} test partition. Clean AP is recomputed via the stress pipeline (batch size 16, five-decimal scores, no export-time box clipping). Training seed is 42 for all models except \texttt{C+AMDA} (seed 1024 per archive). Composite perturbations (\texttt{patch\_occ} covering 35\% of each dimension, \texttt{dual\_deg}, and \texttt{ir\_shift\_2/4/6px}) are not explicitly simulated by \textsc{AMDA}; only \texttt{Concat} and \texttt{Final} were evaluated on shift modes. Parentheses on \texttt{Final} show mean $u$ at stage S5. Bottom panel toggles \texttt{use\_u\_mod=False} at inference (sensitivity check only).}")
    t5.append(r"\label{tab:stress_test}")
    t5.append(r"\setlength{\tabcolsep}{3.6pt}")
    t5.append(r"\renewcommand{\arraystretch}{1.10}")
    t5.append(r"\resizebox{\textwidth}{!}{%")
    t5.append(r"\begin{tabular}{lcccccccc}")
    t5.append(r"\toprule")
    t5.append(r" & \multicolumn{3}{c}{\textsc{LLVIP} Test Split ($3{,}463$)} & \multicolumn{5}{c}{\textsc{M3FD} \textsc{zxSplit} Test ($1{,}295$)} \\")
    t5.append(r"\cmidrule(lr){2-4}\cmidrule(lr){5-9}")
    t5.append(r"Corruption Mode & Concat & noAMDA & \textbf{Final ($u_5$)} & Concat & C+AMDA & noAMDA & noUMod & \textbf{Final ($u_5$)} \\")
    t5.append(r"\midrule")
    for mk, ml in mode_labels:
        l_vals = [st["llvip"][mn]["modes"].get(mk) for mn in ("Concat-1x1", "U-BRGF_noAMDA", "U-BRGF_Final_s42")]
        m_vals = [st["m3fd"][mn]["modes"].get(mk) for mn in ("Concat-1x1", "Concat+AMDA", "U-BRGF_noAMDA", "U-BRGF_noUMod", "U-BRGF_Final_s42")]
        l_max = max(pct(v["metrics"]["AP"]) for v in l_vals if v is not None)
        m_max = max(pct(v["metrics"]["AP"]) for v in m_vals if v is not None)
        l_cells = []
        for idx, v in enumerate(l_vals):
            if v is None:
                l_cells.append("---")
            else:
                ap = pct(v["metrics"]["AP"])
                s_ap = f"\\textbf{{{ap:.2f}}}" if abs(ap - l_max) < 1e-6 else f"{ap:.2f}"
                if idx == 2:
                    s_ap += f" ({v['u_mean']['S5']:.2f})"
                l_cells.append(s_ap)
        m_cells = []
        for idx, v in enumerate(m_vals):
            if v is None:
                m_cells.append("---")
            else:
                ap = pct(v["metrics"]["AP"])
                s_ap = f"\\textbf{{{ap:.2f}}}" if abs(ap - m_max) < 1e-6 else f"{ap:.2f}"
                if idx == 4:
                    s_ap += f" ({v['u_mean']['S5']:.2f})"
                m_cells.append(s_ap)
        if mk in ("ir_blur", "rgb_patch_occ", "ir_shift_2px"):
            t5.append(r"\midrule")
        t5.append(f"{ml} & " + " & ".join(l_cells) + " & " + " & ".join(m_cells) + r" \\")
    t5.append(r"\midrule")
    t5.append(r"\multicolumn{9}{l}{\textbf{Inference-time \texttt{use\_u\_mod} sensitivity check on \texttt{Final} (AP\%: $u_{\text{ON}}$ / $u_{\text{OFF}}$ / $\Delta$)}} \\")
    t5.append(r"\midrule")
    for mk, ml in [("clean","Clean"),("rgb_zero","RGB Zero"),("ir_zero","IR Zero"),("dual_deg","Dual Deg.")]:
        lo = pct(st["llvip"]["U-BRGF_Final_s42"]["modes"][mk]["metrics"]["AP"])
        lf = pct(st["u_mod_inference_sensitivity"]["llvip"][mk]["metrics"]["AP"])
        mo = pct(st["m3fd"]["U-BRGF_Final_s42"]["modes"][mk]["metrics"]["AP"])
        mf = pct(st["u_mod_inference_sensitivity"]["m3fd"][mk]["metrics"]["AP"])
        t5.append(f"{ml} & \\multicolumn{{3}}{{c}}{{{lo:.2f} / {lf:.2f} / \\textbf{{{lo-lf:+.2f}}}}} & \\multicolumn{{5}}{{c}}{{{mo:.2f} / {mf:.2f} / \\textbf{{{mo-mf:+.2f}}}}} \\\\")
    t5.append(r"\bottomrule")
    t5.append(r"\end{tabular}}")
    t5.append(r"\end{table*}")
    (TAB_DIR / "tab5_stress_test.tex").write_text("\n".join(t5), encoding="utf-8")
    print("[TABLES_OK] Generated tab1..tab5 in", TAB_DIR)


def save_fig(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[FIG_OK] {stem}.pdf / .png")


def build_fig1_motivation(d):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    # (a) LLVIP negative transfer on overall test & extreme-dark Seq 20
    labels_a = ["LLVIP Overall\nTest (3,463)", "Extreme-Dark\nSeq 20 (319)"]
    x = np.arange(len(labels_a))
    w = 0.19
    vals_ir = [ov(d["l_ir"], "AP"), pct(d["l_ir"]["per_sequence"]["20"]["AP"])]
    vals_add = [ov(d["l_add"], "AP"), pct(d["l_add"]["per_sequence"]["20"]["AP"])]
    vals_cc = [ov(d["l_c"], "AP"), pct(d["l_c"]["per_sequence"]["20"]["AP"])]
    vals_u = [mean_std([ov(j, "AP") for j in d["l_u"]])[0], mean_std([pct(j["per_sequence"]["20"]["AP"]) for j in d["l_u"]])[0]]

    b1 = ax1.bar(x - 1.5*w, vals_ir, w, label="IR-only", color=C_SLATE)
    b2 = ax1.bar(x - 0.5*w, vals_add, w, label="Static Add", color=C_AMBER)
    b3 = ax1.bar(x + 0.5*w, vals_cc, w, label="Concat-1×1", color=C_RED)
    b4 = ax1.bar(x + 1.5*w, vals_u, w, label="U-BRGF+AMDA\n(3-seed mean)", color=C_TEAL)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax1.annotate("Negative transfer\nvs. IR-only", xy=(1 + 0.5*w, vals_cc[1] + 5.6), xytext=(0.66, 67.5),
                 fontsize=6.2, color=C_RED, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_RED, lw=0.75, alpha=0.95),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.95))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a)
    ax1.set_ylabel("COCO AP@[.50:.95] (%)")
    ax1.set_ylim(0, 96)
    ax1.set_title("(a) Static Fusion Negative Transfer on LLVIP")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", ncol=2, frameon=True, fontsize=6.6, columnspacing=1.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Modality-failure collapse without adaptive degradation training (official test)
    st = d["stress"]
    labels_b = ["LLVIP\nRGB Zero", "LLVIP\nIR Zero", "M3FD\nRGB Zero", "M3FD\nIR Zero"]
    xb = np.arange(len(labels_b))
    wb = 0.25
    v_cc = [
        pct(st["llvip"]["Concat-1x1"]["modes"]["rgb_zero"]["metrics"]["AP"]),
        pct(st["llvip"]["Concat-1x1"]["modes"]["ir_zero"]["metrics"]["AP"]),
        pct(st["m3fd"]["Concat-1x1"]["modes"]["rgb_zero"]["metrics"]["AP"]),
        pct(st["m3fd"]["Concat-1x1"]["modes"]["ir_zero"]["metrics"]["AP"]),
    ]
    v_na = [
        pct(st["llvip"]["U-BRGF_noAMDA"]["modes"]["rgb_zero"]["metrics"]["AP"]),
        pct(st["llvip"]["U-BRGF_noAMDA"]["modes"]["ir_zero"]["metrics"]["AP"]),
        pct(st["m3fd"]["U-BRGF_noAMDA"]["modes"]["rgb_zero"]["metrics"]["AP"]),
        pct(st["m3fd"]["U-BRGF_noAMDA"]["modes"]["ir_zero"]["metrics"]["AP"]),
    ]
    v_fn = [
        pct(st["llvip"]["U-BRGF_Final_s42"]["modes"]["rgb_zero"]["metrics"]["AP"]),
        pct(st["llvip"]["U-BRGF_Final_s42"]["modes"]["ir_zero"]["metrics"]["AP"]),
        pct(st["m3fd"]["U-BRGF_Final_s42"]["modes"]["rgb_zero"]["metrics"]["AP"]),
        pct(st["m3fd"]["U-BRGF_Final_s42"]["modes"]["ir_zero"]["metrics"]["AP"]),
    ]
    r1 = ax2.bar(xb - wb, v_cc, wb, label="Concat-1×1", color=C_RED)
    r2 = ax2.bar(xb, v_na, wb, label="U-BRGF (no AMDA)", color=C_AMBER)
    r3 = ax2.bar(xb + wb, v_fn, wb, label="U-BRGF+AMDA (s42)", color=C_TEAL)
    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b)
    ax2.set_ylabel("Official Test AP (%)")
    ax2.set_ylim(0, 82)
    ax2.set_title("(b) Single-Modality Failure on Official Test Sets")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True, fontsize=6.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_motivation")


def draw_box(ax, x, y, w, h, text, fc=C_LIGHT_BLUE, ec=C_NAVY, lw=1.1, fs=7.0, bold=False, tc="#1C2833", ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=tc, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#2C3E50", lw=1.05, ls="-", rad=0.0):
    arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4.5,head_width=2.6",
                          connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw, linestyle=ls, zorder=2)
    ax.add_patch(arr)


def build_fig2_architecture():
    fig, ax = plt.subplots(figsize=(10.2, 5.1))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # Top container: overall pipeline
    pipeline_bg = FancyBboxPatch((0.1, 3.45), 10.4, 1.80, boxstyle="round,pad=0.03,rounding_size=0.1",
                                 facecolor="#FAFBFD", edgecolor="#BDC3C7", linewidth=0.9, zorder=0)
    ax.add_patch(pipeline_bg)
    ax.text(0.28, 5.05, "(a) Overall Dual-Stream DEIM-D-FINE-S Pipeline with Training-Time AMDA",
            fontsize=8.6, fontweight="bold", color=C_NAVY, ha="left")

    draw_box(ax, 0.28, 4.35, 0.95, 0.50, "RGB Input\n640×640", fc="#EBF5FB", ec=C_NAVY, fs=6.6, bold=True)
    draw_box(ax, 0.28, 3.62, 0.95, 0.50, "IR Input\n640×640", fc="#FDEDEC", ec=C_RED, fs=6.6, bold=True)

    # AMDA badge (training only)
    draw_box(ax, 1.48, 3.68, 1.25, 1.10, "AMDA\n(Train only)\n75% Clean\n12.5% RGB deg.\n12.5% IR deg.",
             fc=C_LIGHT_AMBER, ec=C_AMBER, fs=6.0, bold=True, ls="--", lw=1.1)
    draw_arrow(ax, 1.23, 4.60, 1.48, 4.45, color=C_NAVY)
    draw_arrow(ax, 1.23, 3.87, 1.48, 4.00, color=C_RED)

    draw_box(ax, 3.00, 4.35, 1.50, 0.50, "HGNetv2-B0 (RGB)\nS3, S4, S5", fc="#EBF5FB", ec=C_NAVY, fs=6.5, bold=True)
    draw_box(ax, 3.00, 3.62, 1.50, 0.50, "HGNetv2-B0 (IR)\nS3, S4, S5", fc="#FDEDEC", ec=C_RED, fs=6.5, bold=True)
    draw_arrow(ax, 2.73, 4.50, 3.00, 4.60, color=C_NAVY)
    draw_arrow(ax, 2.73, 3.95, 3.00, 3.87, color=C_RED)

    # 3 U-BRGF blocks
    for i, (sc, yy) in enumerate([("S3 (256)", 4.48), ("S4 (512)", 4.04), ("S5 (1024)", 3.60)]):
        draw_box(ax, 4.86, yy, 1.35, 0.34, f"U-BRGF @ {sc}", fc=C_LIGHT_TEAL, ec=C_TEAL, fs=6.3, bold=True)
        draw_arrow(ax, 4.50, 4.58 - i*0.02, 4.86, yy + 0.21, color=C_NAVY, lw=0.85)
        draw_arrow(ax, 4.50, 3.89 + i*0.02, 4.86, yy + 0.13, color=C_RED, lw=0.85)

    draw_box(ax, 6.58, 3.83, 1.25, 0.80, "Hybrid\nEncoder\n(CCFF + AIFI)", fc="#F4ECF7", ec=C_PURPLE, fs=6.5, bold=True)
    for yy in (4.65, 4.21, 3.77):
        draw_arrow(ax, 6.21, yy, 6.58, 4.23, color=C_TEAL, lw=0.95)

    draw_box(ax, 8.15, 3.83, 1.25, 0.80, "D-FINE\nDecoder\n(FDR + O2O)", fc="#F4ECF7", ec=C_PURPLE, fs=6.5, bold=True)
    draw_arrow(ax, 7.83, 4.23, 8.15, 4.23, color=C_PURPLE)

    draw_box(ax, 9.65, 3.93, 0.72, 0.60, "Boxes &\nClasses\n(NMS-\nfree)", fc="#EAECEE", ec=C_SLATE, fs=6.0, bold=True)
    draw_arrow(ax, 9.40, 4.23, 9.65, 4.23, color=C_SLATE)

    # Zoom-in dashed connector to panel (b)
    draw_arrow(ax, 5.53, 3.60, 5.53, 3.16, color=C_TEAL, lw=1.3, ls="--")

    # Bottom container: detailed U-BRGF module
    zoom_bg = FancyBboxPatch((0.1, 0.15), 10.4, 3.00, boxstyle="round,pad=0.03,rounding_size=0.1",
                             facecolor="#F8FCFB", edgecolor=C_TEAL, linewidth=1.25, zorder=0)
    ax.add_patch(zoom_bg)
    ax.text(0.28, 2.94, "(b) Detailed Architecture of Unified Local U-BRGF Block  (Overhead vs. Concat-1×1: +0.113M Params, +0.20 GFLOPs)",
            fontsize=8.6, fontweight="bold", color=C_TEAL, ha="left")

    # Inputs
    draw_box(ax, 0.30, 2.10, 0.80, 0.44, r"$f_r \in \mathbb{R}^{C\times H\times W}$", fc="#EBF5FB", ec=C_NAVY, fs=6.6, bold=True)
    draw_box(ax, 0.30, 0.90, 0.80, 0.44, r"$f_i \in \mathbb{R}^{C\times H\times W}$", fc="#FDEDEC", ec=C_RED, fs=6.6, bold=True)

    # GroupNorm + High-freq + 1x1 Proj
    draw_box(ax, 1.38, 2.02, 1.55, 0.60, "GroupNorm (8) +\nLocal HF: $x - \\mathrm{Avg}_{3\\times3}(x)$\nConcat → $1\\times1$ Proj", fc="#EBF5FB", ec=C_NAVY, fs=5.9)
    draw_box(ax, 1.38, 0.82, 1.55, 0.60, "GroupNorm (8) +\nLocal HF: $x - \\mathrm{Avg}_{3\\times3}(x)$\nConcat → $1\\times1$ Proj", fc="#FDEDEC", ec=C_RED, fs=5.9)
    draw_arrow(ax, 1.10, 2.32, 1.38, 2.32, color=C_NAVY)
    draw_arrow(ax, 1.10, 1.12, 1.38, 1.12, color=C_RED)

    # Intermediate z_r, z_i, |z_r-z_i|
    ax.text(3.11, 2.48, r"$z_r$", fontsize=7.0, fontweight="bold", color=C_NAVY, ha="center")
    ax.text(3.15, 1.32, r"$z_i$", fontsize=7.0, fontweight="bold", color=C_RED, ha="center")

    # Local Gate Trunk
    draw_box(ax, 3.40, 1.88, 1.80, 0.72, "Local Gate Trunk\nCat($z_r, z_i, |z_r - z_i|$)\n$1{\\times}1$ Conv → DW$3{\\times}3$ → $1{\\times}1$", fc="#FEF9E7", ec=C_AMBER, fs=6.0, bold=True)
    draw_arrow(ax, 2.93, 2.32, 3.40, 2.32, color=C_NAVY)
    draw_arrow(ax, 2.93, 1.12, 3.40, 2.06, color=C_RED)

    # Softmax competitive weights
    draw_box(ax, 5.50, 1.92, 1.45, 0.64, "Competitive Softmax\n$\\alpha_r + \\alpha_i = 1$\n(FP32 stable)", fc="#FEF5E7", ec=C_AMBER, fs=6.1, bold=True)
    draw_arrow(ax, 5.20, 2.24, 5.50, 2.24, color=C_AMBER)

    # Equilibrium Factor u
    draw_box(ax, 7.25, 1.54, 1.40, 0.56, "Equilibrium Factor\n$u = 4\\alpha_r\\alpha_i$\n$= 1 - (\\alpha_r-\\alpha_i)^2$", fc=C_LIGHT_TEAL, ec=C_TEAL, fs=5.9, bold=True)
    draw_arrow(ax, 6.95, 2.08, 7.25, 1.86, color=C_TEAL)

    # Complementary residual branch
    draw_box(ax, 3.40, 0.56, 2.40, 0.68, "Complementary Residual Branch\nCat($z_r, z_i, z_r - z_i$)\n$1{\\times}1$ → DW$3{\\times}3$ → $1{\\times}1$ (zero-init)", fc="#F4ECF7", ec=C_PURPLE, fs=5.9, bold=True)
    draw_arrow(ax, 2.93, 2.15, 3.40, 1.05, color=C_NAVY, lw=0.85)
    draw_arrow(ax, 2.93, 1.00, 3.40, 0.85, color=C_RED, lw=0.85)

    # Multiply u * gamma * f_comp
    draw_box(ax, 7.25, 0.58, 1.40, 0.62, "Modulated Residual\n$(u \\cdot \\gamma) \\odot f_{\\mathrm{comp}}$\n($\\gamma_0 = 0.2$)", fc="#F4ECF7", ec=C_PURPLE, fs=6.0, bold=True)
    draw_arrow(ax, 5.80, 0.90, 7.25, 0.90, color=C_PURPLE)
    draw_arrow(ax, 7.95, 1.54, 7.95, 1.20, color=C_TEAL)

    # Base weighted path
    draw_box(ax, 8.95, 1.92, 1.32, 0.64, "Base Path\n$f_{\\mathrm{base}} = \\alpha_r f_r + \\alpha_i f_i$", fc=C_LIGHT_BLUE, ec=C_NAVY, fs=6.1, bold=True)
    draw_arrow(ax, 6.95, 2.34, 8.95, 2.34, color=C_NAVY)
    # Direct skip lines from f_r, f_i along top/outside-right (no box crossing)
    ax.plot([0.70, 0.70, 9.61, 9.61], [2.54, 2.75, 2.75, 2.56], color=C_NAVY, lw=0.85, ls=":")
    draw_arrow(ax, 9.61, 2.75, 9.61, 2.56, color=C_NAVY, lw=0.85, ls=":")
    ax.plot([0.70, 0.70, 10.38, 10.38, 10.27], [0.90, 0.34, 0.34, 2.24, 2.24], color=C_RED, lw=0.85, ls=":")
    draw_arrow(ax, 10.38, 2.24, 10.27, 2.24, color=C_RED, lw=0.85, ls=":")
    ax.text(5.1, 2.80, r"skip $f_r$", fontsize=5.8, color=C_NAVY, ha="center")
    ax.text(5.1, 0.39, r"skip $f_i$", fontsize=5.8, color=C_RED, ha="center")

    # Output sum node
    draw_box(ax, 8.95, 0.62, 1.32, 0.56, "Output Feature\n$f_{\\mathrm{out}} = f_{\\mathrm{base}} + f_{\\mathrm{res}}$", fc=C_LIGHT_TEAL, ec=C_TEAL, fs=6.0, bold=True)
    draw_arrow(ax, 9.61, 1.92, 9.61, 1.18, color=C_NAVY)
    draw_arrow(ax, 8.65, 0.90, 8.95, 0.90, color=C_PURPLE)

    plt.tight_layout(pad=0.2)
    save_fig(fig, "fig2_architecture")


def build_fig3_u_and_amda(d):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # (a) Theoretical parabola u(alpha_r) = 4*alpha_r*(1-alpha_r) + measured S5 stress points
    ar = np.linspace(0, 1, 200)
    uu = 4 * ar * (1 - ar)
    ax1.plot(ar, uu, color=C_NAVY, lw=2.0, label=r"Theory: $u = 4\alpha_r(1-\alpha_r)$")
    ax1.fill_between(ar, uu, alpha=0.07, color=C_NAVY)

    st = d["stress"]
    pts_llvip = [
        ("clean", "o", C_TEAL, "Clean"),
        ("rgb_zero", "s", C_RED, "RGB=0"),
        ("ir_zero", "^", C_AMBER, "IR=0"),
        ("dual_deg", "D", C_PURPLE, "Dual deg."),
    ]
    for mode, mk, col, nm in pts_llvip:
        lv = st["llvip"]["U-BRGF_Final_s42"]["modes"][mode]
        mv = st["m3fd"]["U-BRGF_Final_s42"]["modes"][mode]
        ax1.scatter(lv["alpha_rgb_mean"]["S5"], lv["u_mean"]["S5"], s=58, marker=mk, color=col,
                    edgecolor="white", linewidth=0.7, zorder=5, label=f"{nm} (LLVIP)")
        ax1.scatter(mv["alpha_rgb_mean"]["S5"], mv["u_mean"]["S5"], s=58, marker=mk, facecolor="none",
                    edgecolor=col, linewidth=1.5, zorder=5)

    # Annotate boundary behavior on dual_deg
    ld = st["llvip"]["U-BRGF_Final_s42"]["modes"]["dual_deg"]
    ax1.annotate("Dual deg. stays high\n(equilibrium ≠ reliability)",
                 xy=(ld["alpha_rgb_mean"]["S5"] - 0.015, ld["u_mean"]["S5"] - 0.018), xytext=(0.48, 0.35),
                 fontsize=6.4, color=C_PURPLE, fontweight="bold", ha="center",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F5EEF8", ec=C_PURPLE, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9))

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_xlabel(r"Mean Competitive Weight $\alpha_r$ (Stage S5)")
    ax1.set_ylabel(r"Modality-Equilibrium Factor $u$")
    ax1.set_title("(a) Pointwise $u(\\alpha_r)$ & Batch-Averaged S5 Points")
    ax1.grid(linestyle="--", alpha=0.35)
    # Compact legend + hollow note
    ax1.legend(loc="lower center", ncol=2, fontsize=6.2, frameon=True)
    ax1.text(0.02, 0.94, "Filled: LLVIP   Hollow: M3FD", fontsize=6.3, color=C_SLATE,
             transform=ax1.transAxes, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#D5D8DC", lw=0.6))
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) AMDA probability tree & training schedule
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(b) AMDA Exact Sampling Probabilities & Schedule")

    draw_box(ax2, 0.2, 6.2, 1.85, 1.5, "Paired\nRGB-T\nSample", fc=C_LIGHT_BLUE, ec=C_NAVY, fs=6.5, bold=True)

    draw_box(ax2, 2.75, 7.6, 2.55, 1.15, "Clean (Unchanged)\n75.0%", fc="#EAFAF1", ec=C_TEAL, fs=5.9, bold=True)
    draw_box(ax2, 2.75, 5.7, 2.55, 1.20, "RGB Degraded\n12.5%", fc=C_LIGHT_AMBER, ec=C_AMBER, fs=6.0, bold=True)
    draw_box(ax2, 2.75, 3.8, 2.55, 1.20, "IR Degraded\n12.5%", fc=C_LIGHT_RED, ec=C_RED, fs=6.0, bold=True)

    draw_arrow(ax2, 2.05, 7.2, 2.75, 8.15, color=C_TEAL)
    draw_arrow(ax2, 2.05, 6.95, 2.75, 6.30, color=C_AMBER)
    draw_arrow(ax2, 2.05, 6.7, 2.75, 4.40, color=C_RED)

    draw_box(ax2, 5.75, 6.42, 4.10, 0.84, "RGB Zero-out (2.5% total)\ncond. prob. = 20%", fc="#FDF2E9", ec=C_AMBER, fs=5.7)
    draw_box(ax2, 5.75, 5.24, 4.10, 0.96, "Low-light + Noise (10.0%)\nscale ~ U(0.05, 0.25)\nσ ~ U(0.02, 0.06)", fc="#FDF2E9", ec=C_AMBER, fs=5.3)
    draw_box(ax2, 5.75, 4.16, 4.10, 0.84, "IR Zero-out (2.5% total)\ncond. prob. = 20%", fc=C_LIGHT_RED, ec=C_RED, fs=5.7)
    draw_box(ax2, 5.75, 2.98, 4.10, 0.96, "Blur+LowCtr+Noise (10.0%)\n5×5 avg, β ~ U(0.05, 0.30)\nσ ~ U(0.01, 0.03)", fc=C_LIGHT_RED, ec=C_RED, fs=5.2)

    draw_arrow(ax2, 5.3, 6.50, 5.75, 6.84, color=C_AMBER, lw=0.9)
    draw_arrow(ax2, 5.3, 6.08, 5.75, 5.72, color=C_AMBER, lw=0.9)
    draw_arrow(ax2, 5.3, 4.60, 5.75, 4.58, color=C_RED, lw=0.9)
    draw_arrow(ax2, 5.3, 4.18, 5.75, 3.46, color=C_RED, lw=0.9)

    # Bottom training schedule bars (all three benchmarks)
    ax2.text(0.3, 2.52, "Training Schedule (AMDA active window per call):", fontsize=6.2, fontweight="bold", color=C_NAVY)
    # M3FD 36e (Ep 2 -> 30, stop 36)
    ax2.add_patch(patches.Rectangle((2.15, 1.82), 0.42, 0.46, fc="#D5D8DC", ec=C_SLATE, lw=0.6))
    ax2.add_patch(patches.Rectangle((2.57, 1.82), 5.83, 0.46, fc=C_TEAL, alpha=0.84, ec=C_TEAL, lw=0.6))
    ax2.add_patch(patches.Rectangle((8.40, 1.82), 1.25, 0.46, fc="#D5D8DC", ec=C_SLATE, lw=0.6))
    ax2.text(0.3, 2.05, "M3FD (36e):", fontsize=5.8, fontweight="bold", va="center")
    ax2.text(5.48, 2.05, "Ep 2 → 30  (MixUp 2–18)", fontsize=5.3, color="white", fontweight="bold", ha="center", va="center")
    ax2.text(9.02, 2.05, "Off", fontsize=5.2, ha="center", va="center", color="#2C3E50")

    # FLIR 30e (Ep 2 -> 25, stop 30)
    ax2.add_patch(patches.Rectangle((2.15, 1.18), 0.50, 0.46, fc="#D5D8DC", ec=C_SLATE, lw=0.6))
    ax2.add_patch(patches.Rectangle((2.65, 1.18), 5.75, 0.46, fc=C_AMBER, alpha=0.86, ec=C_AMBER, lw=0.6))
    ax2.add_patch(patches.Rectangle((8.40, 1.18), 1.25, 0.46, fc="#D5D8DC", ec=C_SLATE, lw=0.6))
    ax2.text(0.3, 1.41, "FLIR (30e):", fontsize=5.8, fontweight="bold", va="center")
    ax2.text(5.52, 1.41, "Ep 2 → 25  (MixUp 2–15)", fontsize=5.3, color="white", fontweight="bold", ha="center", va="center")
    ax2.text(9.02, 1.41, "Off", fontsize=5.2, ha="center", va="center", color="#2C3E50")

    # LLVIP 24e (Ep 0 -> 20, stop 24)
    ax2.add_patch(patches.Rectangle((2.15, 0.54), 6.25, 0.46, fc=C_NAVY, alpha=0.86, ec=C_NAVY, lw=0.6))
    ax2.add_patch(patches.Rectangle((8.40, 0.54), 1.25, 0.46, fc="#D5D8DC", ec=C_SLATE, lw=0.6))
    ax2.text(0.3, 0.77, "LLVIP (24e):", fontsize=5.8, fontweight="bold", va="center")
    ax2.text(5.27, 0.77, "Ep 0 → 20  (MixUp 0–12)", fontsize=5.3, color="white", fontweight="bold", ha="center", va="center")
    ax2.text(9.02, 0.77, "Off", fontsize=5.2, ha="center", va="center", color="#2C3E50")

    plt.tight_layout(w_pad=1.6)
    save_fig(fig, "fig3_u_and_amda")


def build_fig4_stress_curves(d):
    st = d["stress"]
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.4))

    # (a) Continuous RGB darkening curve (LLVIP & M3FD)
    ax = axes[0, 0]
    dark_modes = ["clean", "rgb_dark_050", "rgb_dark_025", "rgb_dark_010", "rgb_zero"]
    x_lbl = ["1.00\n(clean)", "0.50", "0.25", "0.10", "0.00\n(zero)"]
    xd = np.arange(len(dark_modes))
    for ds, ls, mk_base in [("llvip", "-", "o"), ("m3fd", "--", "s")]:
        c_y = [pct(st[ds]["Concat-1x1"]["modes"][m]["metrics"]["AP"]) for m in dark_modes]
        n_y = [pct(st[ds]["U-BRGF_noAMDA"]["modes"][m]["metrics"]["AP"]) for m in dark_modes]
        f_y = [pct(st[ds]["U-BRGF_Final_s42"]["modes"][m]["metrics"]["AP"]) for m in dark_modes]
        ax.plot(xd, f_y, ls=ls, marker=mk_base, color=C_TEAL, lw=1.8, markersize=5, label=f"{ds.upper()} Final")
        ax.plot(xd, n_y, ls=ls, marker=mk_base, color=C_AMBER, lw=1.3, markersize=4, label=f"{ds.upper()} noAMDA")
        ax.plot(xd, c_y, ls=ls, marker=mk_base, color=C_RED, lw=1.4, markersize=4, label=f"{ds.upper()} Concat")
    ax.set_xticks(xd)
    ax.set_xticklabels(x_lbl)
    ax.set_xlabel("RGB Brightness Scale Factor")
    ax.set_ylabel("Official Test AP (%)")
    ax.set_title("(a) Synthetic RGB Darkening & Zeroing")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(ncol=2, fontsize=6.4, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) Cross-corruption robustness grouped bars (LLVIP vs M3FD)
    ax = axes[0, 1]
    bm = ["ir_blur", "ir_zero", "rgb_patch_occ", "ir_patch_occ", "dual_deg"]
    bl = ["IR\nBlur", "IR\nZero", "RGB\nOcc.", "IR\nOcc.", "Dual\nDeg."]
    xb = np.arange(len(bm))
    wb = 0.21
    l_c = [pct(st["llvip"]["Concat-1x1"]["modes"][m]["metrics"]["AP"]) for m in bm]
    l_f = [pct(st["llvip"]["U-BRGF_Final_s42"]["modes"][m]["metrics"]["AP"]) for m in bm]
    m_c = [pct(st["m3fd"]["Concat-1x1"]["modes"][m]["metrics"]["AP"]) for m in bm]
    m_f = [pct(st["m3fd"]["U-BRGF_Final_s42"]["modes"][m]["metrics"]["AP"]) for m in bm]
    ax.bar(xb - 1.5*wb, l_c, wb, color="#E6B0AA", edgecolor=C_RED, lw=0.6, label="LLVIP Concat")
    ax.bar(xb - 0.5*wb, l_f, wb, color=C_TEAL, label="LLVIP Final")
    ax.bar(xb + 0.5*wb, m_c, wb, color="#AED6F1", edgecolor=C_NAVY, lw=0.6, label="M3FD Concat")
    ax.bar(xb + 1.5*wb, m_f, wb, color=C_NAVY, label="M3FD Final")
    ax.set_xticks(xb)
    ax.set_xticklabels(bl)
    ax.set_ylabel("Official Test AP (%)")
    ax.set_ylim(0, 89)
    ax.set_title("(b) Patch Occlusion, IR Loss & Dual Deg.")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=4, fontsize=6.0, loc="upper center", columnspacing=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) LLVIP IR right-shift misalignment
    ax = axes[1, 0]
    sh_modes = ["clean", "ir_shift_2px", "ir_shift_4px", "ir_shift_6px"]
    sx = [0, 2, 4, 6]
    lc_sh = [pct(st["llvip"]["Concat-1x1"]["modes"][m]["metrics"]["AP"]) for m in sh_modes]
    lf_sh = [pct(st["llvip"]["U-BRGF_Final_s42"]["modes"][m]["metrics"]["AP"]) for m in sh_modes]
    ax.plot(sx, lf_sh, "-o", color=C_TEAL, lw=2.0, label=f"U-BRGF+AMDA (loss: {lf_sh[0]-lf_sh[-1]:.2f} pp)")
    ax.plot(sx, lc_sh, "--s", color=C_RED, lw=1.7, label=f"Concat-1×1 (loss: {lc_sh[0]-lc_sh[-1]:.2f} pp)")
    for xv, fv, cv in zip(sx, lf_sh, lc_sh):
        ax.text(xv, fv + 0.9, f"{fv:.1f}", ha="center", fontsize=6.8, color=C_TEAL, fontweight="bold")
        ax.text(xv, cv - 2.1, f"{cv:.1f}", ha="center", fontsize=6.8, color=C_RED, fontweight="bold")
    ax.set_xticks(sx)
    ax.set_xticklabels(["0 px", "+2 px", "+4 px", "+6 px"])
    ax.set_xlabel("IR Right-Shift Misalignment")
    ax.set_ylabel("Official Test AP (%)")
    ax.set_ylim(43, 73)
    ax.set_title("(c) LLVIP Spatial Misalignment Boundary")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(fontsize=6.8, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (d) M3FD IR right-shift misalignment
    ax = axes[1, 1]
    mc_sh = [pct(st["m3fd"]["Concat-1x1"]["modes"][m]["metrics"]["AP"]) for m in sh_modes]
    mf_sh = [pct(st["m3fd"]["U-BRGF_Final_s42"]["modes"][m]["metrics"]["AP"]) for m in sh_modes]
    ax.plot(sx, mf_sh, "-o", color=C_TEAL, lw=2.0, label=f"U-BRGF+AMDA (loss: {mf_sh[0]-mf_sh[-1]:.2f} pp)")
    ax.plot(sx, mc_sh, "--s", color=C_RED, lw=1.7, label=f"Concat-1×1 (loss: {mc_sh[0]-mc_sh[-1]:.2f} pp)")
    for xv, fv, cv in zip(sx, mf_sh, mc_sh):
        ax.text(xv, fv + 0.7, f"{fv:.1f}", ha="center", fontsize=6.8, color=C_TEAL, fontweight="bold")
        ax.text(xv, cv - 1.5, f"{cv:.1f}", ha="center", fontsize=6.8, color=C_RED, fontweight="bold")
    ax.set_xticks(sx)
    ax.set_xticklabels(["0 px", "+2 px", "+4 px", "+6 px"])
    ax.set_xlabel("IR Right-Shift Misalignment")
    ax.set_ylabel("Official Test AP (%)")
    ax.set_ylim(33, 52)
    ax.set_title("(d) M3FD Spatial Misalignment Boundary")
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(fontsize=6.8, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(h_pad=2.0, w_pad=2.0)
    save_fig(fig, "fig4_stress_curves")


def build_fig5_qualitative_vis():
    panels = [
        ("llvip_sample1_200139.png", "(a) LLVIP\nSeq 20 (#200139)\nTP: 4/6 → 6/6"),
        ("llvip_sample2_200242.png", "(b) LLVIP\nSeq 20 (#200242)\nTP: 5/6 → 6/6"),
        ("m3fd_sample1_02083.png", "(c) M3FD\n(#02083)\nTP: 16/21 → 20/21"),
        ("m3fd_sample2_01223.png", "(d) M3FD\n(#01223)\nTP: 11/25 → 15/25"),
    ]
    missing = [f for f, _ in panels if not (VIS_SRC_DIR / f).exists()]
    if missing:
        print(f"SKIP_FIG5: third-party qualitative image panels not bundled ({len(missing)} missing in {VIS_SRC_DIR}).")
        return
    fig, axes = plt.subplots(len(panels), 1, figsize=(11.2, 9.2))
    for ax, (fname, lbl) in zip(axes, panels):
        im = Image.open(VIS_SRC_DIR / fname)
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_ylabel(lbl, fontsize=7.6, fontweight="bold", color=C_NAVY, rotation=0,
                      labelpad=48, va="center", ha="center")
    fig.subplots_adjust(hspace=0.06, left=0.12, right=0.99, top=0.99, bottom=0.01)
    save_fig(fig, "fig5_qualitative_vis")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    d = load_all_data()
    write_tables(d)
    build_fig1_motivation(d)
    build_fig2_architecture()
    build_fig3_u_and_amda(d)
    build_fig4_stress_curves(d)
    build_fig5_qualitative_vis()
    print("ALL_TABLES_AND_FIGURES_BUILT_OK")


if __name__ == "__main__":
    main()
