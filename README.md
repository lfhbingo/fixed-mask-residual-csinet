# Sparse Residual Component Selection for Low-Complexity CSI Feedback in Massive MIMO

Official implementation of the paper:

> **Sparse Residual Component Selection for Low-Complexity CSI Feedback in Massive MIMO**  
> NAECON 2026

---

## Overview

We propose a CSI feedback compression scheme that decomposes each channel sample into a **quasi-static baseline** and a **dynamic residual**, then compresses only the residual values at a fixed set of high-importance angular-delay positions.

Key ideas:
- An **importance score map** is computed from training data by measuring expected absolute deviation from the channel mean — no spatial connectivity or gradient computation required.
- A **fixed mask** of the top-*K* positions is derived once and shared with the BS offline, eliminating per-sample index transmission overhead.
- Selected residuals are packed into a compact *n_s × n_s* grid and encoded by a **CsiNet-style autoencoder**, so FLOPs scale with *n_s²* and decrease automatically at higher compression ratios.

At γ = 1/64, the proposed method achieves up to **16× FLOPs reduction** over CsiNet while maintaining competitive NMSE on both COST 2100 indoor and outdoor benchmarks.

![Framework](figures/framework.png)

---

## Results

| γ | Method | Indoor NMSE (dB) | Indoor FLOPs (M) | Outdoor NMSE (dB) | Outdoor FLOPs (M) |
|---|--------|-----------------|-----------------|------------------|------------------|
| 1/4  | Proposed | −46.46 | 10.83 | −34.26 | 10.83 |
| 1/16 | Proposed | −38.94 |  1.92 | −29.45 |  1.92 |
| 1/32 | Proposed | −34.82 |  1.01 | −26.85 |  1.01 |
| 1/64 | Proposed | −32.00 |  0.43 | −26.58 |  0.43 |

Full results (including all baselines) are in [`fixed_mask_residual_results.csv`](fixed_mask_residual_results.csv).

---

## Requirements

```
torch>=2.0
numpy
scipy
matplotlib
```

Install with:
```bash
pip install -r requirements.txt
```

---

## Dataset

Download the **COST 2100** dataset (same split as CsiNet):

| File | Samples | Use |
|------|---------|-----|
| `DATA_Htrainin.mat` / `DATA_Htrainout.mat` | 100,000 | Training |
| `DATA_Hvalin.mat` / `DATA_Hvalout.mat` | 30,000 | Validation |
| `DATA_Htestin.mat` / `DATA_Htestout.mat` | 20,000 | Test |

Place all `.mat` files in a single directory, e.g. `./data/`.

---

## Training

Train on both indoor and outdoor scenarios across all compression ratios:

```bash
python train_fixed_mask_residual_csinet.py --root ./data
```

Key arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--root` | `.` | Path to directory containing `.mat` files |
| `--scenario` | `both` | `indoor`, `outdoor`, or `both` |
| `--ratios` | `1/4 1/16 1/32 1/64` | Compression ratios to train |
| `--epochs` | `50` | Number of training epochs |
| `--lr` | `0.001` | Learning rate |
| `--output-dir` | `fixed_mask_residual` | Directory for checkpoints and results |

Example — train only indoor at γ = 1/16 and 1/32:
```bash
python train_fixed_mask_residual_csinet.py \
    --root ./data \
    --scenario indoor \
    --ratios 1/16 1/32
```

Trained checkpoints and a results CSV are saved to `--output-dir`.

---

## Reproducing Paper Figures

After training (or using the provided checkpoints), generate the figures:

```bash
python generate_figures.py
```

This produces:
- `figures/fig2_scores.pdf` — Importance score map and selected positions (indoor)
- `figures/fig3_nmse_flops.pdf` — NMSE vs. FLOPs trade-off (indoor + outdoor)

> **Note:** `generate_figures.py` loads the indoor training data to compute the score map. Set the `DATA` path at the top of the file to your dataset directory.

---

## Pretrained Checkpoints

Pre-trained weights for all 8 configurations (2 scenarios × 4 ratios) are in [`checkpoints/`](checkpoints/).

To evaluate a specific checkpoint, load it inside `train_fixed_mask_residual_csinet.py` or adapt the evaluation loop from the training script.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{li2026sparse,
  title     = {Sparse Residual Component Selection for Low-Complexity {CSI} Feedback in Massive {MIMO}},
  booktitle = {Proc. IEEE NAECON},
  year      = {2026}
}
```
