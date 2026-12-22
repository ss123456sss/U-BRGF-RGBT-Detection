# U-BRGF + AMDA for Real-Time RGB-T Object Detection

Reproducible configuration, split definitions, evaluation summaries, and table/figure generation scripts accompanying the manuscript:

> **Local Competitive Fusion and Modality-Equilibrium Residual Modulation for Real-Time RGB-T Object Detection**

All experiments are built on **DEIM-D-FINE-S** (`DualHGNetv2-B0`, `640×640`). Third-party datasets (LLVIP, M3FD, FLIR-Aligned) and trained model checkpoints are **not** redistributed here; please obtain the datasets directly from their official providers under their original licenses.

## Repository Structure

```text
.
├── src/deim_extensions/       # U-BRGF, Concat-1x1, Add, CBAM-Gate, CFT-8x8, AMDA & dataset loader
├── configs/                   # 28 sanitized DEIM YAML configs (LLVIP, M3FD, FLIR-Aligned)
├── splits/                    # Split manifests, audit reports, and M3FD zxSplit train/test lists
├── scripts/                   # Data prep, COCO evaluation, gate probes, and 13-mode stress script
├── evaluation_summaries/      # Archived COCO test eval, val probe, complexity, and stress JSONs
└── reproduce/
    └── build_tables_and_figures.py   # Recomputes all 6 LaTeX tables and Figs. 1–4 from JSONs
```

## Quick Start: Reproducing All Tables & Figures

```bash
pip install numpy matplotlib pillow
python reproduce/build_tables_and_figures.py
```

Outputs are written to `reproduce/generated_tables/` (`tab1_main_results.tex` – `tab5_stress_test.tex`, including `tab1b_literature_context.tex`) and `reproduce/generated_figures/` (`fig1_motivation` – `fig4_stress_curves`). Figure 5 qualitative panels contain third-party dataset imagery and are automatically skipped unless generated locally via `scripts/run_paper1_test_stress_and_vis.py`.

## Dataset Preparation & DEIM Integration

1. Clone the official **DEIM** codebase (`https://github.com/Intellindust-AI-Lab/DEIM`) and copy `src/deim_extensions/*.py` into the DEIM source tree.
2. Obtain the public datasets under their original licenses:
   - **LLVIP** (official train/test split: 12,025 / 3,463 pairs)
   - **M3FD** (`zxSplit`: see `splits/m3fd_zxsplit_train.txt` and `splits/m3fd_zxsplit_test.txt`)
   - **FLIR-Aligned** (`FLIR-align-3class_clean`: see `splits/flir_split_manifest.json`)
3. Replace placeholder path tokens (`<DEIM_ROOT>`, `<DATASET_ROOT>`, `<WORK_ROOT>`, `./data/`) in `configs/*.yml` and `scripts/*.py` with your local paths.
4. Run evaluation or the 13-mode deterministic synthetic stress benchmark (`seed=12345`) using `scripts/run_paper1_test_stress_and_vis.py`.

## Summary of Key Local Results

| Benchmark | Method | AP (%) | AP50 (%) | AP75 (%) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| M3FD (3-seed paired) | Concat-1×1 | 46.58±0.39 | 71.33±0.40 | 48.35±0.19 | `{42, 1024, 2026}` |
| M3FD (3-seed paired) | U-BRGF+AMDA | **47.83±0.78** | **72.51±0.66** | **50.43±1.11** | `+1.25±0.81` AP, `+2.09±1.06` AP75 |
| LLVIP | Concat-1×1 (s42) | 63.31 | 95.53 | 71.09 | Single-seed baseline |
| LLVIP | U-BRGF+AMDA (3-seed) | **68.19±0.54** | **96.87±0.41** | **79.39±0.55** | Schedule differs from Concat (see paper) |
| FLIR-Aligned (s42) | Concat-1×1 | 45.08 | 81.90 | 41.97 | 30 epochs |
| FLIR-Aligned (s42) | U-BRGF+AMDA | **46.33** | **82.74** | **43.90** | `+1.26` AP, `+1.92` AP75 |

Overhead vs. Concat-1×1 (identical across all three benchmarks): **+113,350 parameters (+0.113M, +0.77% deploy)** and **~0.1989 GFLOPs (+0.56%)**.

## License

Code, configurations, scripts, and archived evaluation summaries are released under the MIT License (see `LICENSE`). Underlying datasets remain subject to their respective original licenses.

## Citation

Citation details will be added upon publication.
