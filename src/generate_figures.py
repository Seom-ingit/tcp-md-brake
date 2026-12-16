import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Publication-grade styling (IEEE / NeurIPS)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_YELLOW = "#E69F00"
C_GREY = "#555555"

OUT_DIR = "./figures"
os.makedirs(OUT_DIR, exist_ok=True)


def save_fig(fig, name: str):
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {pdf_path} & {png_path}")


def make_fig1(d_smoke):
    s2 = d_smoke["step2_resnet"]
    hist = s2["ep_history"]
    events = s2["events"]

    eps = np.array([h["ep"] for h in hist])
    r2_s = np.array([h["r2_smooth"] if h["r2_smooth"] is not None else np.nan for h in hist], dtype=float)
    p_rat = np.array([h["P_ratio"] if h["P_ratio"] is not None else np.nan for h in hist], dtype=float)
    lrs = np.array([h["lr"] for h in hist], dtype=float)
    acc = np.array([h["test_acc"] for h in hist], dtype=float)
    loss = np.array([h["test_loss"] for h in hist], dtype=float)

    ev_pos = [e["pos"] for e in events]
    armed_pos = 1.93

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel (a): R2_smooth & P_ratio
    ax1.plot(eps, r2_s, color=C_BLUE, lw=2.0, marker="o", ms=3.5, label=r"Window $\bar{R}_w^2$")
    ax1.plot(eps, p_rat, color=C_ORANGE, lw=2.0, marker="s", ms=3.5, label=r"Relative Péclet $\mathcal{P}(t)$")
    ax1.axhline(0.85, color=C_BLUE, ls="--", lw=1.0, alpha=0.6, label=r"$R_{\mathrm{arm}}^2 = 0.85$")
    ax1.axhline(2.0 / 3.0, color=C_BLUE, ls=":", lw=1.2, alpha=0.8, label=r"$R_{\mathrm{th}}^2 = 2/3$")
    ax1.axhline(0.50, color=C_ORANGE, ls=":", lw=1.2, alpha=0.8, label=r"$\mathcal{P}_{\mathrm{th}} = 0.50$")
    ax1.axvline(armed_pos, color=C_GREEN, ls="-.", lw=1.3, label="ARMED @ ep 1.93")

    for i, p in enumerate(ev_pos):
        ax1.axvline(p, color=C_GREY, ls="--", lw=0.8, alpha=0.45)
    if ev_pos:
        ax1.annotate("7 MD Halvings\n(ep 6.54 → FLOOR)", xy=(ev_pos[0], 0.50), xytext=(11.5, 0.25),
                     arrowprops=dict(arrowstyle="->", color=C_GREY, lw=1.0), fontsize=8.5, color=C_GREY)

    ax1.set_title("(a) Spectral Probe Dynamics (ResNet-18, Seed 42)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Dimensionless Ratio")
    ax1.set_ylim(-0.05, 1.12)
    ax1.set_xlim(1, 30)
    ax1.legend(loc="lower left", frameon=False, ncol=2)

    # Panel (b): Emergent Staircase LR + Test Acc / Loss
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    l1, = ax2.plot(eps, acc, color=C_BLUE, lw=2.2, label="Test Acc (%)")
    l2, = ax2_r.semilogy(eps, lrs, color=C_ORANGE, lw=1.8, drawstyle="steps-post", label="Emergent LR")
    ax2.set_title("(b) Emergent Staircase LR & Peak Locking")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Test Accuracy (%)", color=C_BLUE)
    ax2_r.set_ylabel("Learning Rate (log scale)", color=C_ORANGE)
    ax2.set_xlim(1, 30)
    ax2.set_ylim(12, 67)
    ax2_r.set_ylim(2.5e-6, 2.5e-3)

    peak_idx = int(np.argmax(acc))
    ax2.scatter([eps[peak_idx]], [acc[peak_idx]], color=C_GREEN, zorder=5, s=45)
    ax2.annotate(f"Peak {acc[peak_idx]:.2f}%\n(ep {eps[peak_idx]})",
                 xy=(eps[peak_idx], acc[peak_idx]), xytext=(10.5, 44.0),
                 arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.1), fontsize=8.5, color=C_GREEN)

    ax2.legend([l1, l2], [l1.get_label(), l2.get_label()],
               loc="lower center", bbox_to_anchor=(0.55, 0.08),
               frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    fig.tight_layout()
    save_fig(fig, "fig1_mechanism_dynamics")
    return f"Fig 1: Peak acc={acc[peak_idx]:.2f}% @ ep {eps[peak_idx]}, {len(events)} MD events"


def _agg_curves(exp_dict, arm_name, key="test_acc"):
    seeds = ["42", "43", "44"]
    arr = np.array([[h[key] for h in exp_dict[s][arm_name]["ep_history"]] for s in seeds], dtype=float)
    eps = np.array([h["ep"] for h in exp_dict["42"][arm_name]["ep_history"]], dtype=float)
    return eps, arr.mean(axis=0), arr.std(axis=0, ddof=1)


def make_fig2(d_b1):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)

    # Exp 1: T_max = 30
    for arm, label, col, ls in [
        ("cosine_wd_30", "Cosine ($T_{\\max}=30$)", C_ORANGE, "--"),
        ("tcp_md_30", "TCP-MD ($T_{\\max}=30$)", C_BLUE, "-"),
    ]:
        eps, m, s = _agg_curves(d_b1["Exp1"], arm, "test_acc")
        ax1.plot(eps, m, color=col, ls=ls, lw=2.0, label=f"{label} (Final: {m[-1]:.2f}%)")
        ax1.fill_between(eps, m - s, m + s, color=col, alpha=0.18)
    ax1.set_title("(a) Standard Horizon ($T_{\\max}=30$)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_xlim(1, 30)
    ax1.legend(loc="lower right", frameon=False)

    # Exp 2: T_max = 60
    for arm, label, col, ls in [
        ("cosine_wd_60", "Cosine ($T_{\\max}=60$)", C_ORANGE, "--"),
        ("tcp_md_60", "TCP-MD ($T_{\\max}=60$)", C_BLUE, "-"),
    ]:
        eps, m, s = _agg_curves(d_b1["Exp2"], arm, "test_acc")
        ax2.plot(eps, m, color=col, ls=ls, lw=2.0, label=f"{label} (Final: {m[-1]:.2f}%)")
        ax2.fill_between(eps, m - s, m + s, color=col, alpha=0.18)

    # Highlight FLOOR early-stop compute saving zone (mean floor ep 25.6 -> 60, 57.3% saved)
    ax2.axvspan(25.6, 60, color=C_GREEN, alpha=0.10, label="FLOOR Early-Stop Zone (~57% compute saved)")
    ax2.set_title("(b) Extended Horizon ($T_{\\max}=60$, Horizon-Agnostic)")
    ax2.set_xlabel("Epoch")
    ax2.set_xlim(1, 60)
    ax2.legend(loc="lower right", frameon=False)

    fig.tight_layout()
    save_fig(fig, "fig2_horizon_agnostic_cifar100")
    return "Fig 2: Exp 1 & Exp 2 (3-seed mean±std) plotted"


def make_fig3(d_b1):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    arms = [
        ("overfit_clean", "Const LR (Overfit)", C_GREY, ":"),
        ("cosine_wd_clean", "Cosine", C_ORANGE, "--"),
        ("tcp_md_clean", "TCP-MD", C_BLUE, "-"),
    ]
    for arm, label, col, ls in arms:
        eps, m_loss, s_loss = _agg_curves(d_b1["Exp3"], arm, "test_loss")
        ax1.plot(eps, m_loss, color=col, ls=ls, lw=2.0, label=f"{label} (Final: {m_loss[-1]:.2f})")
        ax1.fill_between(eps, m_loss - s_loss, m_loss + s_loss, color=col, alpha=0.15)

        _, m_acc, s_acc = _agg_curves(d_b1["Exp3"], arm, "test_acc")
        ax2.plot(eps, m_acc, color=col, ls=ls, lw=2.0, label=f"{label} (Final: {m_acc[-1]:.2f}%)")
        ax2.fill_between(eps, m_acc - s_acc, m_acc + s_acc, color=col, alpha=0.15)

    ax1.set_title("(a) Clean-10k Test NLL (Calibration)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Test Cross-Entropy Loss (NLL)")
    ax1.legend(loc="upper right", frameon=False)

    ax2.set_title("(b) Clean-10k Top-1 Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.legend(loc="lower right", frameon=False)

    fig.tight_layout()
    save_fig(fig, "fig3_clean_calibration_divergence")
    return "Fig 3: Exp 3 Clean-10k NLL vs Top-1 Acc plotted"


def make_fig4(d_b1, d_b2):
    exp6 = d_b2["exp6_ablation_oracle"]
    tcp30_s42 = d_b1["Exp1"]["42"]["tcp_md_30"]["ep_history"]
    tcp30_peak = max(h["test_acc"] for h in tcp30_s42)
    tcp30_final = tcp30_s42[-1]["test_acc"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Hyperparameter Tolerance (P_th and N_probe)
    labels_l = [
        r"$\mathcal{P}_{\mathrm{th}}=0.40$",
        r"$\mathcal{P}_{\mathrm{th}}=0.50$*",
        r"$\mathcal{P}_{\mathrm{th}}=0.60$",
        r"$N_{\mathrm{probe}}=64$",
        r"$N_{\mathrm{probe}}=256$",
    ]
    peaks_l = [
        exp6["ablation_pth_40"]["peak_val_acc"],
        tcp30_peak,
        exp6["ablation_pth_60"]["peak_val_acc"],
        exp6["ablation_nprobe_64"]["peak_val_acc"],
        exp6["ablation_nprobe_256"]["peak_val_acc"],
    ]
    finals_l = [
        exp6["ablation_pth_40"]["final_val_acc"],
        tcp30_final,
        exp6["ablation_pth_60"]["final_val_acc"],
        exp6["ablation_nprobe_64"]["final_val_acc"],
        exp6["ablation_nprobe_256"]["final_val_acc"],
    ]
    x = np.arange(len(labels_l))
    w = 0.38
    ax1.bar(x - w / 2, peaks_l, width=w, color=C_BLUE, alpha=0.85, label="Peak Acc (%)")
    ax1.bar(x + w / 2, finals_l, width=w, color=C_GREEN, alpha=0.85, label="Final Acc (%)")
    for xi, (pk, fn) in enumerate(zip(peaks_l, finals_l)):
        ax1.text(xi - w / 2, pk + 0.25, f"{pk:.2f}", ha="center", va="bottom", fontsize=6.8)
        ax1.text(xi + w / 2, fn + 0.25, f"{fn:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_l, rotation=15, ha="right")
    ax1.set_ylim(55, 66.5)
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("(a) Hyperparameter Tolerance (*Default)")
    ax1.legend(loc="upper right", frameon=False)

    # Right: Comparison vs Oracle Clean-80%
    cos30_s42 = d_b1["Exp1"]["42"]["cosine_wd_30"]["ep_history"][-1]["test_acc"]
    ls_tcp30_s42 = d_b1["Exp1"]["42"]["ls_tcp_md_30"]["ep_history"][-1]["test_acc"]
    oracle_final = exp6["oracle_clean_80"]["final_val_acc"]

    labels_r = ["Cosine-30\n(20% Noise)", "TCP-MD-30\n(20% Noise)", "LS+TCP-MD\n(20% Noise)", "Oracle Clean-80%\n(0% Noise)"]
    vals_r = [cos30_s42, tcp30_final, ls_tcp30_s42, oracle_final]
    cols_r = [C_ORANGE, C_BLUE, C_PURPLE, C_GREEN]
    xr = np.arange(len(labels_r))
    bars = ax2.bar(xr, vals_r, width=0.55, color=cols_r, alpha=0.88)
    for bar, v in zip(bars, vals_r):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.4, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax2.axhline(oracle_final, color=C_GREEN, ls="--", lw=1.0, alpha=0.6)
    ax2.set_xticks(xr)
    ax2.set_xticklabels(labels_r)
    ax2.set_ylim(50, 72)
    ax2.set_ylabel("Final Test Accuracy (%)")
    ax2.set_title("(b) Denoising Ceiling (Seed 42)")

    fig.tight_layout()
    save_fig(fig, "fig4_ablation_oracle")
    return f"Fig 4: Oracle Clean-80%={oracle_final:.2f}%, TCP-MD-30={tcp30_final:.2f}%"


def main():
    d_smoke = json.load(open("./results/_exp_tcp_md_brake_smoke.json", "r", encoding="utf-8"))
    d_b1 = json.load(open("./results/_exp_paper_batch1_cifar100.json", "r", encoding="utf-8"))
    d_b2 = json.load(open("./results/_exp_paper_batch2_final.json", "r", encoding="utf-8"))

    print(make_fig1(d_smoke))
    print(make_fig2(d_b1))
    print(make_fig3(d_b1))
    print(make_fig4(d_b1, d_b2))


if __name__ == "__main__":
    main()
