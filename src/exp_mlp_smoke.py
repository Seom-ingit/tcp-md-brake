import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from _guess_overfit_collapse import make_data, SmallMLP, effective_rank
from _guess_cifar100_resnet18 import (
    DEVICE,
    ResNet18,
    batch_augment,
    compute_probe_reff,
    evaluate,
)
from _exp_day1_cifar100_lock_baselines import load_cifar100_with_seed


class TCPMDBrake:
    """Universal TCP-MD Multiplicative Decrease Brake (zero task-specific tuning)."""

    def __init__(self, w: int, init_lr: float):
        self.w = w
        self.init_lr = init_lr
        self.eta_min = 0.01 * init_lr
        self.lr = init_lr

        # Locked universal constants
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

    def _window_stats(self, vals, eps=1e-12):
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

    def step_probe(self, r_eff: float, pos_label):
        x_val = math.log(max(r_eff, 1e-12))
        self.x_series.append(x_val)
        if len(self.x_series) < self.w:
            return self.lr

        u_t, d_t, r2_raw = self._window_stats(self.x_series[-self.w :])
        self.u_s = u_t if self.u_s is None else self.ema_alpha * u_t + (1 - self.ema_alpha) * self.u_s
        self.d_s = d_t if self.d_s is None else self.ema_alpha * d_t + (1 - self.ema_alpha) * self.d_s
        self.r2_s = r2_raw if self.r2_s is None else self.ema_alpha * r2_raw + (1 - self.ema_alpha) * self.r2_s

        pe_smooth = self.u_s / (self.d_s + 1e-12)
        self.last_r2_smooth = round(self.r2_s, 4)
        self.last_pe_smooth = round(pe_smooth, 4)

        if self.state == "WARMUP":
            if self.r2_s >= self.r2_arm:
                self.state = "ACTIVE"
                self.pe_max = pe_smooth
                self.armed_pos = pos_label
                self.last_p_ratio = 1.0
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
                    # Link recovered -> re-anchor pe_max
                    self.pe_max = pe_smooth
                    self.state = "ACTIVE"
                    if self.events:
                        self.events[-1]["post_flush"] = f"recovered@{pos_label}(r2={self.r2_s:.4f},new_pe_max={self.pe_max:.4f})"
                    print(f"  [TCP-MD] FLUSH RECOVERED at {pos_label} (r2={self.r2_s:.4f}, new_pe_max={self.pe_max:.4f})", flush=True)
                else:
                    # Flush timeout -> halve again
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


def run_mlp_arm(use_brake: bool, steps: int = 800):
    torch.manual_seed(42)
    X_tr, y_tr, X_va, y_va = make_data()
    torch.manual_seed(42)
    model = SmallMLP()
    init_lr = 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=0.0)
    loss_fn = nn.BCEWithLogitsLoss()
    brake = TCPMDBrake(w=30, init_lr=init_lr) if use_brake else None

    history = []
    for step in range(steps):
        model.train()
        idx = torch.randint(0, X_tr.size(0), (32,))
        logits, _ = model(X_tr[idx])
        loss = loss_fn(logits, y_tr[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

        with torch.no_grad():
            model.eval()
            _, h2_probe = model(X_tr)
            r_eff = effective_rank(h2_probe)
            val_logits, _ = model(X_va)
            val_loss = float(loss_fn(val_logits, y_va).item())

        if brake is not None:
            new_lr = brake.step_probe(r_eff, step)
            for g in opt.param_groups:
                g["lr"] = new_lr

        history.append({
            "step": step,
            "train_loss": round(float(loss.item()), 4),
            "val_loss": round(val_loss, 4),
            "r_eff": round(r_eff, 4),
        })

    best_val = min(history, key=lambda x: x["val_loss"])
    return {
        "best_val": best_val,
        "final": history[-1],
        "armed_step": brake.armed_pos if brake else None,
        "events": brake.events if brake else [],
    }


def run_resnet_tcp_md():
    seed = 42
    epochs = 30
    bs = 128
    n_probe = 128
    probe_interval = 50
    w = 16
    init_lr = 1e-3
    fixed_wd = 1e-2

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)

    x_tr, y_tr, x_te, y_te = load_cifar100_with_seed(seed)
    x_tr, y_tr = x_tr.to(DEVICE), y_tr.to(DEVICE)
    x_te, y_te = x_te.to(DEVICE), y_te.to(DEVICE)

    model = ResNet18(100).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=fixed_wd)
    x_probe = x_tr[:n_probe]
    brake = TCPMDBrake(w=w, init_lr=init_lr)

    n_tr = len(x_tr)
    steps_per_ep = len(range(0, n_tr - bs + 1, bs))
    global_step = 0
    ep_history = []
    tot_train_time, tot_probe_time = 0.0, 0.0
    t_start = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        ep_loss, ep_correct, ep_samples, n_batches = 0.0, 0, 0, 0
        ep_probe_t = 0.0
        t_ep0 = time.time()

        for b_idx, i in enumerate(range(0, n_tr - bs + 1, bs)):
            idx = perm[i : i + bs]
            xb = batch_augment(x_tr[idx])
            yb = y_tr[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                logits, _ = model(xb)
                loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()

            ep_loss += float(loss.item())
            ep_correct += int((logits.argmax(dim=1) == yb).sum().item())
            ep_samples += len(yb)
            n_batches += 1

            if global_step % probe_interval == 0:
                tp0 = time.time()
                r_eff = compute_probe_reff(model, x_probe)
                ep_f = round((ep - 1) + (b_idx + 1) / steps_per_ep, 2)
                new_lr = brake.step_probe(r_eff, ep_f)
                for g in opt.param_groups:
                    g["lr"] = new_lr
                ep_probe_t += time.time() - tp0
            global_step += 1

        ep_tot_t = time.time() - t_ep0
        tot_probe_time += ep_probe_t
        tot_train_time += max(0.0, ep_tot_t - ep_probe_t)

        te_loss, te_acc = evaluate(model, x_te, y_te)
        ep_history.append({
            "ep": ep,
            "train_loss": round(ep_loss / max(1, n_batches), 4),
            "test_loss": round(te_loss, 4),
            "test_acc": round(te_acc * 100, 2),
            "lr": round(brake.lr, 6),
            "state": brake.state,
            "r2_smooth": brake.last_r2_smooth,
            "P_ratio": brake.last_p_ratio,
        })
        if ep in (5, 8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 30):
            print(
                f"[resnet_tcp_md|s=42] ep={ep:2d}/30 ({time.time()-t_start:5.1f}s) "
                f"state={brake.state} lr={brake.lr:.6f} te_loss={te_loss:.4f} te_acc={te_acc*100:.2f}%",
                flush=True,
            )

    best_acc = max(ep_history, key=lambda x: x["test_acc"])
    lowest_loss = min(ep_history, key=lambda x: x["test_loss"])
    final_ep = ep_history[-1]
    return {
        "meta": {
            "armed_ep": brake.armed_pos,
            "probe_overhead_pct": round(100.0 * tot_probe_time / max(1e-6, tot_train_time + tot_probe_time), 2),
            "best_acc": best_acc,
            "lowest_loss": lowest_loss,
            "final": final_ep,
            "peak_to_final_drop": round(best_acc["test_acc"] - final_ep["test_acc"], 2),
        },
        "events": brake.events,
        "ep_history": ep_history,
    }


def main():
    print("=== Step 1: 3L MLP (2 arms) ===", flush=True)
    mlp_overfit = run_mlp_arm(use_brake=False)
    mlp_tcp_md = run_mlp_arm(use_brake=True)
    print("mlp_overfit:", json.dumps(mlp_overfit, indent=2))
    print("mlp_tcp_md:", json.dumps(mlp_tcp_md, indent=2), flush=True)

    print("\n=== Step 2: ResNet-18 (Seed 42, 1 arm) ===", flush=True)
    res_tcp_md = run_resnet_tcp_md()

    out = {
        "step1_mlp": {"mlp_overfit": mlp_overfit, "mlp_tcp_md": mlp_tcp_md},
        "step2_resnet": res_tcp_md,
    }
    out_path = "./results/_exp_tcp_md_brake_smoke.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
