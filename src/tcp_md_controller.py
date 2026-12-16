"""Standalone Frozen TCP-MD (Multiplicative Decrease) Overfitting Brake.

Monitors the logarithmic effective rank S(t) = ln(R_eff(H_t)) on a fixed
training probe set (N_probe = 128) and drives a four-state controller:
WARMUP -> ACTIVE -> FLUSH -> FLOOR.

All universal constants are frozen (zero per-task hyperparameter tuning):
    - R_arm^2 = 0.85
    - R_th^2  = 2/3
    - P_th    = 0.50
    - gamma_MD = 0.5
    - ema_alpha = 0.5
    - T_RTT   = w
    - eta_min = 0.01 * init_lr
"""

import math
import numpy as np
import torch


@torch.no_grad()
def compute_effective_rank(activations: torch.Tensor, center: bool = False) -> float:
    """Compute singular-value Shannon-entropy effective rank R_eff = exp(H(p)).

    Args:
        activations: Penultimate representation tensor of shape (N_probe, D).
        center: Whether to subtract the batch mean across N_probe (recommended
            for Transformer post-LayerNorm hidden states).
    """
    h = activations.float()
    if center:
        h = h - h.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(h)
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 1.0
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


class TCPMDBrake:
    """Universal TCP-MD Multiplicative Decrease Brake (zero task-specific tuning)."""

    def __init__(self, w: int, init_lr: float, verbose: bool = True):
        self.w = w
        self.init_lr = init_lr
        self.eta_min = 0.01 * init_lr
        self.lr = init_lr
        self.verbose = verbose

        # Frozen universal dimensionless constants
        self.r2_arm = 0.85
        self.r2_th = 2.0 / 3.0
        self.p_th = 0.50
        self.gamma_md = 0.5
        self.ema_alpha = 0.5

        self.state = "WARMUP"
        self.flush_remaining = 0
        self.pe_max = 0.0
        self.x_series = []
        self.u_s = None
        self.d_s = None
        self.r2_s = None

        self.armed_pos = None
        self.events = []
        self.last_r2_smooth = None
        self.last_pe_smooth = None
        self.last_p_ratio = None

    def _window_stats(self, vals, eps: float = 1e-12):
        y = np.asarray(vals, dtype=np.float64)
        t = np.arange(len(y), dtype=np.float64)
        c1 = np.polyfit(t, y, 1)
        slope = float(c1[0])
        res1 = y - np.polyval(c1, t)
        v_t = float(np.var(res1))
        var_y = float(np.var(y))
        r2 = max(0.0, min(1.0, 1.0 - v_t / (var_y + eps)))
        u_t = len(y) * abs(slope)
        d_t = math.sqrt(v_t)
        return u_t, d_t, r2

    def step_probe(self, r_eff: float, pos_label) -> float:
        """Ingest one probe effective-rank measurement and return updated LR."""
        x_val = math.log(max(r_eff, 1e-12))
        self.x_series.append(x_val)
        if len(self.x_series) < self.w:
            return self.lr

        u_t, d_t, r2_raw = self._window_stats(self.x_series[-self.w :])
        self.u_s = u_t if self.u_s is None else self.ema_alpha * u_t + (1.0 - self.ema_alpha) * self.u_s
        self.d_s = d_t if self.d_s is None else self.ema_alpha * d_t + (1.0 - self.ema_alpha) * self.d_s
        self.r2_s = r2_raw if self.r2_s is None else self.ema_alpha * r2_raw + (1.0 - self.ema_alpha) * self.r2_s

        pe_smooth = self.u_s / (self.d_s + 1e-12)
        self.last_r2_smooth = round(self.r2_s, 4)
        self.last_pe_smooth = round(pe_smooth, 4)

        if self.state == "WARMUP":
            if self.r2_s >= self.r2_arm:
                self.state = "ACTIVE"
                self.pe_max = pe_smooth
                self.armed_pos = pos_label
                self.last_p_ratio = 1.0
                if self.verbose:
                    print(f"  [TCP-MD] ARMED at {pos_label} (r2={self.r2_s:.4f}, pe_max={self.pe_max:.4f})", flush=True)

        elif self.state == "ACTIVE":
            self.pe_max = max(self.pe_max, pe_smooth)
            p_ratio = pe_smooth / (self.pe_max + 1e-12)
            self.last_p_ratio = round(p_ratio, 4)

            reasons = []
            if p_ratio < self.p_th:
                reasons.append("p_ratio<0.50")
            if self.r2_s < self.r2_th:
                reasons.append("r2<2/3")

            if reasons:
                old_lr = self.lr
                new_lr = max(self.eta_min, self.gamma_md * old_lr)
                self.lr = new_lr
                ev = {
                    "pos": pos_label,
                    "reason": "+".join(reasons),
                    "old_lr": old_lr,
                    "new_lr": new_lr,
                    "r2_smooth": round(self.r2_s, 4),
                    "pe_smooth": round(pe_smooth, 4),
                    "pe_max": round(self.pe_max, 4),
                    "p_ratio": round(p_ratio, 4),
                    "post_flush": None,
                }
                self.events.append(ev)
                if self.verbose:
                    print(
                        f"  [TCP-MD] MD at {pos_label}: {ev['reason']} | {old_lr:.6g} -> {new_lr:.6g} "
                        f"(r2={self.r2_s:.4f}, P={p_ratio:.4f})",
                        flush=True,
                    )
                if self.lr <= self.eta_min + 1e-12:
                    self.state = "FLOOR"
                else:
                    self.state = "FLUSH"
                    self.flush_remaining = self.w

        elif self.state == "FLUSH":
            self.last_p_ratio = round(pe_smooth / (self.pe_max + 1e-12), 4)
            self.flush_remaining -= 1
            if self.flush_remaining <= 0:
                if self.r2_s >= self.r2_th:
                    self.pe_max = pe_smooth
                    self.state = "ACTIVE"
                    if self.events:
                        self.events[-1]["post_flush"] = f"recovered@{pos_label}(r2={self.r2_s:.4f},new_pe_max={self.pe_max:.4f})"
                    if self.verbose:
                        print(f"  [TCP-MD] FLUSH RECOVERED at {pos_label} (r2={self.r2_s:.4f}, new_pe_max={self.pe_max:.4f})", flush=True)
                else:
                    old_lr = self.lr
                    new_lr = max(self.eta_min, self.gamma_md * old_lr)
                    self.lr = new_lr
                    if self.events:
                        self.events[-1]["post_flush"] = f"timeout@{pos_label}(r2={self.r2_s:.4f})"
                    ev = {
                        "pos": pos_label,
                        "reason": "flush_timeout",
                        "old_lr": old_lr,
                        "new_lr": new_lr,
                        "r2_smooth": round(self.r2_s, 4),
                        "pe_smooth": round(pe_smooth, 4),
                        "pe_max": round(self.pe_max, 4),
                        "p_ratio": self.last_p_ratio,
                        "post_flush": None,
                    }
                    self.events.append(ev)
                    if self.verbose:
                        print(
                            f"  [TCP-MD] FLUSH TIMEOUT at {pos_label}: {old_lr:.6g} -> {new_lr:.6g} (r2={self.r2_s:.4f})",
                            flush=True,
                        )
                    if self.lr <= self.eta_min + 1e-12:
                        self.state = "FLOOR"
                    else:
                        self.flush_remaining = self.w

        elif self.state == "FLOOR":
            self.last_p_ratio = round(pe_smooth / (self.pe_max + 1e-12), 4)

        return self.lr
