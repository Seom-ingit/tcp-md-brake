# Validation-Free Overfitting Braking via Online Spectral Péclet Phase Detection and TCP-Style Multiplicative Decrease

Official open-source release ([GitHub](https://github.com/Seom-ingit/tcp-md-brake)) for **TCP-MD** (*TCP-Multiplicative Decrease*), a zero-tuning, validation-free online learning-rate braking protocol grounded in McKean–Vlasov drift-diffusion phase transitions.

---

## Overview

Modern horizon-aware schedulers (such as Cosine Annealing) degrade when the true overfitting transition occurs earlier than the presupposed budget <i>T</i><sub>max</sub> or when a held-out validation set is unavailable. **TCP-MD** monitors the singular-value Shannon entropy <i>S</i>(<i>t</i>) = ln <i>R</i><sub>eff</sub>(<i>H</i><sub><i>t</i></sub>) on a tiny fixed training anchor set (<i>N</i><sub>probe</sub> = 128), computes a dimensionless **Relative Péclet Ratio** 𝒫(<i>t</i>), and drives a four-state congestion controller (`WARMUP -> ACTIVE -> FLUSH -> FLOOR`) with six frozen dimensionless constants:

- <i>R</i><sub>arm</sub><sup>2</sup> = 0.85, <i>R</i><sub>th</sub><sup>2</sup> = 2/3, 𝒫<sub>th</sub> = 0.50, γ<sub>MD</sub> = 0.5, <i>T</i><sub>RTT</sub> = <i>w</i>, η<sub>min</sub> = 0.01 η<sub>0</sub>.

> **Proprietary Source Isolation Notice**: The internal OccamFlow V5 dense optical-flow training codebase is proprietary and excluded from this public release. Only its public evaluation report log ([`results/v5_tcp_md_report.json`](results/v5_tcp_md_report.json)) backing Table 5 is included.

---

## Core Results (Tables 1–5)

### Table 1: Synthetic 3-Layer MLP (20% Symmetric Label Noise, 800 Steps)

| Method | Best Val Loss (Step) | Final Val Loss (Step 799) | Final <i>R</i><sub>eff</sub> | Halvings |
|---|---:|---:|---:|---:|
| `mlp_overfit` (Constant η) | **0.5712** (176) | 1.1818 | 43.54 | 0 |
| `mlp_tcp_md` (Frozen TCP-MD) | 0.5822 (793) | **0.5822** | 60.02 | 7 |

### Table 2: ResNet-18 on Noisy CIFAR-100 (20% Label Noise, 3 Seeds Mean ± Std)

| Arm (<i>T</i><sub>max</sub>) | Peak Acc (%) | Lowest Loss | Final Acc (%) | Final Loss | Peak-to-Final Drop (%) | Overhead (%) |
|---|---:|---:|---:|---:|---:|---:|
| `cosine_wd_30` (30) | 60.94 ± 0.79 | 1.57 ± 0.04 | 59.48 ± 0.68 | 1.74 ± 0.02 | 1.46 ± 0.16 | 1.41 ± 0.01 |
| `tcp_md_30` (30) | **62.36 ± 1.32** | **1.50 ± 0.06** | **61.62 ± 1.08** | **1.56 ± 0.05** | **0.74 ± 0.27** | 1.42 ± 0.01 |
| `ls_tcp_md_30` (30) | **63.57 ± 0.91** | 1.56 ± 0.04 | **63.17 ± 0.95** | 1.60 ± 0.05 | **0.40 ± 0.06** | 1.40 ± 0.01 |
| `cosine_wd_60` (60) | 59.38 ± 0.76 | 1.62 ± 0.05 | 57.85 ± 1.23 | 2.58 ± 0.02 | 1.53 ± 0.85 | 1.41 ± 0.01 |
| `tcp_md_60` (60) | **62.36 ± 1.32** | **1.50 ± 0.06** | **60.87 ± 1.23** | **1.62 ± 0.06** | 1.49 ± 0.31 | 1.43 ± 0.01 |

### Table 3: Clean Small-Sample CIFAR-100 (10k Subset, 0% Noise, <i>T</i><sub>max</sub> = 60, 3 Seeds)

| Arm | Peak Acc (%) | Lowest Loss (NLL) | Final Acc (%) | Final Loss (NLL) | Drop (%) |
|---|---:|---:|---:|---:|---:|
| `overfit_clean` | 47.75 ± 0.74 | 2.33 ± 0.03 | 45.25 ± 0.39 | 3.40 ± 0.06 | 2.51 ± 0.46 |
| `cosine_wd_clean` | **51.15 ± 0.89** | 2.25 ± 0.06 | **50.99 ± 0.75** | 2.51 ± 0.02 | **0.16 ± 0.14** |
| `tcp_md_clean` | 48.35 ± 1.05 | **2.05 ± 0.03** | 48.15 ± 1.09 | **2.11 ± 0.01** | 0.20 ± 0.04 |

### Table 4: Sensitivity Ablation & Oracle Denoising Ceiling (ResNet-18 × CIFAR-100, Seed 42)

| Configuration | 𝒫<sub>th</sub> | <i>N</i><sub>probe</sub> | Peak Acc (Ep) | Final Acc | Drop (%) | Halvings |
|---|---:|---:|---:|---:|---:|---:|
| `tcp_md_30` (Default) | 0.50 | 128 | 61.95% (19) | 61.17% | 0.78% | 7 |
| `ablation_pth_40` | 0.40 | 128 | 62.01% (15) | 61.01% | 1.00% | 7 |
| `ablation_pth_60` | 0.60 | 128 | 62.01% (21) | 61.00% | 1.01% | 7 |
| `ablation_nprobe_64` | 0.50 | 64 | **62.81%** (22) | **62.58%** | **0.23%** | 7 |
| `ablation_nprobe_256` | 0.50 | 256 | 62.15% (15) | 61.00% | 1.15% | 7 |
| `oracle_clean_80` (39,997 clean) | — | — | 68.72% (29) | 68.49% | 0.23% | 0 |

### Table 5: Pretrained Warm-Start Regime Boundary (GPT-2 124M SFT & OccamFlow V5)

| Task | Arm | Best Metric | Final Metric | Degradation | Halvings |
|---|---|---:|---:|---:|---:|
| GPT-2 124M SFT (Val Loss ↓) | `tf_overfit` (Const `5e-5`) | 2.1428 ± 0.0141 | 2.2716 ± 0.0102 | +0.1289 | 0 / 0 / 0 |
| GPT-2 124M SFT (Val Loss ↓) | `tf_cosine` (`5e-5 -> 5e-7`) | 2.1523 ± 0.0171 | **2.1615 ± 0.0150** | +0.0092 | 0 / 0 / 0 |
| GPT-2 124M SFT (Val Loss ↓) | `tf_tcp_md` (Frozen TCP-MD) | 2.1428 ± 0.0141 | 2.2690 ± 0.0058 | +0.1263 | 0 / 0 / 2 |
| OccamFlow V5 (Endpoint Score ↑) | `V5_orig` (Baseline) | — | 35.174 | — | — |
| OccamFlow V5 (Endpoint Score ↑) | `V5_tcp_md` (On-Demand + TCP-MD) | **35.328** (Ep 3) | 35.110 | -0.218 | 0 |

---

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start (Drop-in Controller)

```python
from src.tcp_md_controller import TCPMDBrake, compute_effective_rank

brake = TCPMDBrake(w=16, init_lr=1e-3)

# Inside training loop (every probe_interval steps, in torch.no_grad()):
r_eff = compute_effective_rank(penultimate_features)
new_lr = brake.step_probe(r_eff, pos_label=f"ep{epoch}")
for g in optimizer.param_groups:
    g["lr"] = new_lr
```

## Reproducing Experiments & Figures

Run all commands from the repository root (`release_tcp_md_v1/`):

```bash
# 1. Regenerate all 4 publication figures (PDF + 300 DPI PNG) from ./results/
python src/generate_figures.py

# 2. Reproduce synthetic MLP closed-loop experiment (Table 1)
python src/exp_mlp_smoke.py

# 3. Reproduce CIFAR-100 Batch 1 experiments (Tables 2 & 3)
python src/exp_batch1_cifar100.py

# 4. Reproduce GPT-2 SFT + Ablation & Oracle Clean-80% (Tables 4 & 5)
python src/exp_batch2_final.py
```

---

## Citation

```bibtex
@article{liang2026tcpmd,
  title={Validation-Free Overfitting Braking via Online Spectral P{\'e}clet Phase Detection and TCP-Style Multiplicative Decrease},
  author={Liang, Zikang},
  year={2026},
  url={https://github.com/Seom-ingit/tcp-md-brake}
}
```

## License

MIT License (see [LICENSE](LICENSE)).
