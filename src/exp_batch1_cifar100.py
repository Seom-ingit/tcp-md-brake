import json
import math
import os
import statistics
import time
import numpy as np
import torch
import torch.nn.functional as F

from _guess_cifar100_resnet18 import (
    DEVICE,
    ResNet18,
    batch_augment,
    compute_probe_reff,
    evaluate,
)
from _exp_day1_cifar100_lock_baselines import load_cifar100_with_seed, cosine_lr
from _exp_tcp_md_brake_smoke import TCPMDBrake


OUT_JSON = "./results/_exp_paper_batch1_cifar100.json"
OUT_MD = "./results/_exp_paper_batch1_summary.md"
SEEDS = [42, 43, 44]


def load_clean_subset_cifar100(seed: int, per_class: int = 100):
    """Load CIFAR-100 with 0% noise, sampling `per_class` images per class using `seed`."""
    import pickle
    from _guess_cifar100_resnet18 import DATA_DIR, download_and_load_cifar100

    extracted_dir = os.path.join(DATA_DIR, "cifar-100-python")
    if not os.path.isdir(extracted_dir):
        download_and_load_cifar100()

    with open(os.path.join(extracted_dir, "train"), "rb") as f:
        tr = pickle.load(f, encoding="bytes")
    with open(os.path.join(extracted_dir, "test"), "rb") as f:
        te = pickle.load(f, encoding="bytes")

    x_tr = torch.from_numpy(tr[b"data"].reshape(-1, 3, 32, 32)).float() / 255.0
    y_tr = torch.tensor(tr[b"fine_labels"], dtype=torch.long)
    x_te = torch.from_numpy(te[b"data"].reshape(-1, 3, 32, 32)).float() / 255.0
    y_te = torch.tensor(te[b"fine_labels"], dtype=torch.long)

    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(1, 3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761]).view(1, 3, 1, 1)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std

    rng = np.random.RandomState(seed)
    sel_idx = []
    y_np = y_tr.numpy()
    for c in range(100):
        c_idx = np.where(y_np == c)[0]
        chosen = rng.choice(c_idx, size=per_class, replace=False)
        sel_idx.append(chosen)
    sel_idx = np.concatenate(sel_idx)
    rng.shuffle(sel_idx)
    sel_t = torch.from_numpy(sel_idx).long()
    return x_tr[sel_t], y_tr[sel_t], x_te, y_te


def run_single_arm(
    exp_name: str,
    arm_name: str,
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    epochs: int,
    probe_interval: int,
    mode: str,
    label_smoothing: float = 0.0,
):
    bs = 128
    n_probe = 128
    w = 16
    init_lr = 1e-3
    fixed_wd = 1e-2

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = ResNet18(100).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=fixed_wd)
    x_probe = x_tr[:n_probe]
    brake = TCPMDBrake(w=w, init_lr=init_lr) if mode == "tcp_md" else None

    n_tr = len(x_tr)
    steps_per_ep = len(range(0, n_tr - bs + 1, bs))
    global_step = 0
    ep_history = []
    tot_train_time, tot_probe_time = 0.0, 0.0
    t_start = time.time()

    for ep in range(1, epochs + 1):
        if mode == "cosine":
            cur_lr = cosine_lr(ep - 1, epochs, init_lr, 1e-5)
            for g in opt.param_groups:
                g["lr"] = cur_lr
        elif mode == "const":
            cur_lr = init_lr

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
                loss = F.cross_entropy(logits, yb, label_smoothing=label_smoothing)
            loss.backward()
            opt.step()

            ep_loss += float(loss.item())
            ep_correct += int((logits.argmax(dim=1) == yb).sum().item())
            ep_samples += len(yb)
            n_batches += 1

            if global_step % probe_interval == 0:
                tp0 = time.time()
                r_eff = compute_probe_reff(model, x_probe)
                if brake is not None:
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
            "lr": round(brake.lr if brake else cur_lr, 6),
            "state": brake.state if brake else mode.upper(),
        })
        if ep in (1, 10, 20, 30, 40, 50, 60) or ep == epochs:
            print(
                f"[{exp_name}|{arm_name}|s={seed}] ep={ep:2d}/{epochs} ({time.time()-t_start:5.1f}s) "
                f"lr={ep_history[-1]['lr']:.6f} te_loss={te_loss:.4f} te_acc={te_acc*100:.2f}%",
                flush=True,
            )

    best_acc = max(ep_history, key=lambda x: x["test_acc"])
    lowest_loss = min(ep_history, key=lambda x: x["test_loss"])
    final_ep = ep_history[-1]
    return {
        "meta": {
            "exp": exp_name,
            "arm": arm_name,
            "seed": seed,
            "epochs": epochs,
            "elapsed_s": round(time.time() - t_start, 2),
            "armed_ep": brake.armed_pos if brake else None,
            "probe_overhead_pct": round(100.0 * tot_probe_time / max(1e-6, tot_train_time + tot_probe_time), 2),
            "best_acc": best_acc,
            "lowest_loss": lowest_loss,
            "final": final_ep,
            "peak_to_final_drop": round(best_acc["test_acc"] - final_ep["test_acc"], 2),
        },
        "events": brake.events if brake else [],
        "ep_history": ep_history,
    }


def write_summary(data: dict):
    def fmt(vals):
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{m:.2f} ± {sd:.2f}"

    lines = ["# 论文核心主表批量收割（Batch 1）— 冻结版 TCP-MD 刹车 3 种子全量验证\n"]
    exps = [
        ("Exp1", "Exp 1：标准周期主表（20% 噪声，T_max=30）", ["cosine_wd_30", "tcp_md_30", "ls_tcp_md_30"]),
        ("Exp2", "Exp 2：长程盲训对照（20% 噪声，T_max=60）", ["cosine_wd_60", "tcp_md_60"]),
        ("Exp3", "Exp 3：0% 噪声小样本自然过拟合（10k 干净子集，T_max=60）", ["overfit_clean", "cosine_wd_clean", "tcp_md_clean"]),
    ]

    for exp_key, title, arm_list in exps:
        if exp_key not in data or not data[exp_key]:
            continue
        lines.append(f"## {title}\n")
        lines.append("| Arm | Peak test_acc (%) | Lowest test_loss | Final test_acc (%) | Final test_loss | Peak-to-Final Drop (%) | Halving Count (First -> Floor Ep) | Probe Overhead (%) |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for arm in arm_list:
            p_acc, l_loss, f_acc, f_loss, drop, ovh = [], [], [], [], [], []
            h_strs = []
            for s in SEEDS:
                sk = str(s)
                if sk not in data[exp_key] or arm not in data[exp_key][sk]:
                    continue
                r = data[exp_key][sk][arm]
                m = r["meta"]
                p_acc.append(m["best_acc"]["test_acc"])
                l_loss.append(m["lowest_loss"]["test_loss"])
                f_acc.append(m["final"]["test_acc"])
                f_loss.append(m["final"]["test_loss"])
                drop.append(m["peak_to_final_drop"])
                ovh.append(m["probe_overhead_pct"])
                evs = r["events"]
                if evs:
                    first_p = evs[0]["pos"]
                    floor_p = evs[-1]["pos"] if m["final"]["state"] == "FLOOR" else "N/A"
                    h_strs.append(f"s{s}:{len(evs)}({first_p}->{floor_p})")
                else:
                    h_strs.append(f"s{s}:0")
            if not p_acc:
                continue
            lines.append(
                f"| `{arm}` | {fmt(p_acc)} | {fmt(l_loss)} | {fmt(f_acc)} | {fmt(f_loss)} | {fmt(drop)} | {'; '.join(h_strs)} | {fmt(ovh)} |"
            )
        lines.append("")

    # Consistency check
    lines.append("## 逐种子触发一致性检查\n")
    for exp_key, _, arm_list in exps:
        if exp_key not in data:
            continue
        for arm in arm_list:
            if "tcp_md" not in arm:
                continue
            for s in SEEDS:
                sk = str(s)
                if sk in data[exp_key] and arm in data[exp_key][sk]:
                    r = data[exp_key][sk][arm]
                    evs = r["events"]
                    st = r["meta"]["final"]["state"]
                    first_pos = evs[0]["pos"] if evs else None
                    lines.append(f"- `{exp_key}` / `{arm}` / `s={s}`: armed@{r['meta']['armed_ep']}, halvings={len(evs)}, first@{first_pos}, final_state=`{st}`")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    if os.path.isfile(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {}

    plan = [
        ("Exp3", 60, 10, "clean", [
            ("overfit_clean", "const", 0.0),
            ("cosine_wd_clean", "cosine", 0.0),
            ("tcp_md_clean", "tcp_md", 0.0),
        ]),
        ("Exp1", 30, 50, "noisy", [
            ("cosine_wd_30", "cosine", 0.0),
            ("tcp_md_30", "tcp_md", 0.0),
            ("ls_tcp_md_30", "tcp_md", 0.1),
        ]),
        ("Exp2", 60, 50, "noisy", [
            ("cosine_wd_60", "cosine", 0.0),
            ("tcp_md_60", "tcp_md", 0.0),
        ]),
    ]

    for exp_name, epochs, probe_interval, ds_type, arms in plan:
        data.setdefault(exp_name, {})
        for seed in SEEDS:
            sk = str(seed)
            data[exp_name].setdefault(sk, {})
            # Check if all arms for this seed are already done
            if all(a[0] in data[exp_name][sk] for a in arms):
                continue
            if ds_type == "clean":
                x_tr, y_tr, x_te, y_te = load_clean_subset_cifar100(seed, per_class=100)
            else:
                x_tr, y_tr, x_te, y_te = load_cifar100_with_seed(seed)
            x_tr, y_tr = x_tr.to(DEVICE), y_tr.to(DEVICE)
            x_te, y_te = x_te.to(DEVICE), y_te.to(DEVICE)

            for arm_name, mode, ls in arms:
                if arm_name in data[exp_name][sk]:
                    print(f"[SKIP] {exp_name} | {arm_name} | s={seed} already done.", flush=True)
                    continue
                print(f"\n=== Running {exp_name} | {arm_name} | seed={seed} ===", flush=True)
                res = run_single_arm(
                    exp_name, arm_name, seed, x_tr, y_tr, x_te, y_te,
                    epochs=epochs, probe_interval=probe_interval, mode=mode, label_smoothing=ls,
                )
                data[exp_name][sk][arm_name] = res
                os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
                with open(OUT_JSON, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2)
        write_summary(data)
        print(f"=== Finished {exp_name}, summary updated at {OUT_MD} ===", flush=True)


if __name__ == "__main__":
    main()
