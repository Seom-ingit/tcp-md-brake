import json
import math
import os
import statistics
import time
import glob
import numpy as np
import torch
import torch.nn as nn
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


OUT_JSON = "./results/_exp_paper_batch2_final.json"
SEEDS_EXP4 = [42, 43, 44]


def save_json_incremental(data: dict):
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    tmp_path = OUT_JSON + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, OUT_JSON)


def load_or_init_json():
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"exp4_transformer": {}, "exp6_ablation_oracle": {}}


def compute_centered_probe_reff(H: torch.Tensor) -> float:
    """Compute effective rank of (N_probe, D) after batch centering."""
    Hc = H.float() - H.float().mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(Hc)
    s = s[s > 1e-12]
    if s.numel() == 0:
        return 1.0
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def build_gpt2_text_chunks(tokenizer, n_train=2000, n_val=500, seq_len=64, seed=42):
    """Build deterministic short-text chunks from local workspace documents."""
    rng = np.random.RandomState(seed)
    files = sorted(glob.glob("./*.md") + glob.glob("./src/*.py"))
    texts = []
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            if len(txt) > 200:
                texts.append(txt)
        except Exception:
            pass
    full_text = "\n\n".join(texts)
    ids = tokenizer.encode(full_text)
    chunks = []
    stride = seq_len
    for i in range(0, len(ids) - seq_len - 1, stride):
        chunks.append(ids[i : i + seq_len + 1])
    if len(chunks) < n_train + n_val:
        # Repeat with offset if needed
        for i in range(seq_len // 2, len(ids) - seq_len - 1, stride):
            chunks.append(ids[i : i + seq_len + 1])
    chunks = np.array(chunks, dtype=np.int64)
    perm = rng.permutation(len(chunks))
    chunks = chunks[perm[: n_train + n_val]]
    tr_t = torch.from_numpy(chunks[:n_train]).long()
    va_t = torch.from_numpy(chunks[n_train : n_train + n_val]).long()
    return tr_t, va_t


@torch.no_grad()
def eval_gpt2(model, va_t, bs=32):
    model.eval()
    tot_loss = 0.0
    tot_tok = 0
    for i in range(0, len(va_t), bs):
        xb = va_t[i : i + bs].to(DEVICE)
        inp = xb[:, :-1]
        tgt = xb[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
            out = model(input_ids=inp)
            logits = out.logits
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_tok += tgt.numel()
    mean_loss = tot_loss / max(1, tot_tok)
    ppl = math.exp(min(20.0, mean_loss))
    return mean_loss, ppl


@torch.no_grad()
def probe_gpt2_reff(model, probe_inp):
    was_train = model.training
    model.eval()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
        out = model.transformer(input_ids=probe_inp.to(DEVICE))
        # Final LayerNorm output: last_hidden_state (B, L, D)
        h = out.last_hidden_state.mean(dim=1)  # (N_probe, D)
    r_eff = compute_centered_probe_reff(h)
    if was_train:
        model.train()
    return r_eff


def run_exp4_arm(model_dir: str, arm_name: str, mode: str, seed: int, tr_t: torch.Tensor, va_t: torch.Tensor):
    from transformers import AutoModelForCausalLM

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)

    epochs = 15
    bs = 16
    init_lr = 5e-5
    wd = 1e-2
    n_probe = 128
    w = 16  # 8 probes/epoch * 2 epochs

    model = AutoModelForCausalLM.from_pretrained(model_dir).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=wd)
    brake = TCPMDBrake(w=w, init_lr=init_lr) if mode == "tcp_md" else None

    probe_inp = tr_t[:n_probe, :-1].contiguous()
    n_tr = len(tr_t)
    steps_per_ep = max(1, n_tr // bs)
    probe_interval = max(1, steps_per_ep // 8)

    ep_history = []
    tot_train_t, tot_probe_t = 0.0, 0.0
    global_step = 0

    for ep in range(1, epochs + 1):
        if mode == "cosine":
            cur_lr = cosine_lr(ep - 1, epochs, init_lr, 0.01 * init_lr)
            for g in opt.param_groups:
                g["lr"] = cur_lr

        model.train()
        perm = torch.randperm(n_tr)
        t_ep0 = time.time()
        ep_probe_t = 0.0
        tr_loss_sum, tr_tok = 0.0, 0

        for b_idx, i in enumerate(range(0, n_tr - bs + 1, bs)):
            xb = tr_t[perm[i : i + bs]].to(DEVICE)
            inp, tgt = xb[:, :-1], xb[:, 1:]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                out = model(input_ids=inp)
                loss = F.cross_entropy(out.logits.reshape(-1, out.logits.size(-1)), tgt.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_loss_sum += float(loss.detach()) * tgt.numel()
            tr_tok += tgt.numel()

            if mode == "tcp_md" and (global_step % probe_interval == 0):
                t_p0 = time.time()
                r_eff = probe_gpt2_reff(model, probe_inp)
                new_lr = brake.step_probe(r_eff, f"ep{ep}_st{global_step}")
                for g in opt.param_groups:
                    g["lr"] = new_lr
                ep_probe_t += time.time() - t_p0
            global_step += 1

        ep_t = time.time() - t_ep0
        tot_train_t += ep_t - ep_probe_t
        tot_probe_t += ep_probe_t

        val_loss, val_ppl = eval_gpt2(model, va_t)
        cur_lr = opt.param_groups[0]["lr"]
        ep_history.append({
            "ep": ep,
            "lr": cur_lr,
            "train_loss": round(tr_loss_sum / max(1, tr_tok), 4),
            "val_loss": round(val_loss, 4),
            "val_ppl": round(val_ppl, 2),
        })
        print(f"  [{arm_name}|s={seed}] Ep {ep:2d}/{epochs} lr={cur_lr:.2e} val_loss={val_loss:.4f} ppl={val_ppl:.2f}", flush=True)

    best_ep_rec = min(ep_history, key=lambda x: x["val_loss"])
    final_rec = ep_history[-1]
    probe_overhead = (tot_probe_t / max(1e-9, tot_train_t + tot_probe_t)) * 100.0
    events = brake.events if brake else []
    halving_count = len(events)
    first_ep = events[0]["pos"].split("_")[0] if events else "-"
    floor_ep = events[-1]["pos"].split("_")[0] if (events and events[-1]["new_lr"] <= 0.01 * init_lr + 1e-12) else "-"

    del model, opt
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "seed": seed,
        "best_val_loss": best_ep_rec["val_loss"],
        "best_val_ppl": best_ep_rec["val_ppl"],
        "best_ep": best_ep_rec["ep"],
        "final_val_loss": final_rec["val_loss"],
        "final_val_ppl": final_rec["val_ppl"],
        "peak_to_final_drop": round(final_rec["val_loss"] - best_ep_rec["val_loss"], 4),
        "halving_count": halving_count,
        "first_to_floor": f"{first_ep}->{floor_ep}",
        "probe_overhead_pct": round(probe_overhead, 2),
        "events": events,
        "history": ep_history,
    }


def run_exp6_arm(
    arm_name: str,
    seed: int,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    mode: str,
    p_th: float = 0.50,
    n_probe: int = 128,
):
    bs = 128
    w = 16
    init_lr = 1e-3
    fixed_wd = 1e-2
    epochs = 30
    probe_interval = 50

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = ResNet18(100).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=init_lr, weight_decay=fixed_wd)
    x_probe = x_tr[:n_probe]
    brake = None
    if mode == "tcp_md":
        brake = TCPMDBrake(w=w, init_lr=init_lr)
        brake.p_th = p_th

    n_tr = len(x_tr)
    global_step = 0
    ep_history = []
    tot_train_t, tot_probe_t = 0.0, 0.0

    for ep in range(1, epochs + 1):
        if mode == "cosine":
            cur_lr = cosine_lr(ep - 1, epochs, init_lr, 1e-5)
            for g in opt.param_groups:
                g["lr"] = cur_lr

        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        t_ep0 = time.time()
        ep_probe_t = 0.0

        for i in range(0, n_tr - bs + 1, bs):
            idx = perm[i : i + bs]
            xb = batch_augment(x_tr[idx])
            yb = y_tr[idx]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE == "cuda")):
                logits, _ = model(xb)
                loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()

            if mode == "tcp_md" and (global_step % probe_interval == 0):
                t_p0 = time.time()
                r_eff = compute_probe_reff(model, x_probe)
                new_lr = brake.step_probe(r_eff, f"ep{ep}_st{global_step}")
                for g in opt.param_groups:
                    g["lr"] = new_lr
                ep_probe_t += time.time() - t_p0
            global_step += 1

        ep_t = time.time() - t_ep0
        tot_train_t += ep_t - ep_probe_t
        tot_probe_t += ep_probe_t

        val_loss, val_acc = evaluate(model, x_te, y_te)
        cur_lr = opt.param_groups[0]["lr"]
        ep_history.append({
            "ep": ep,
            "lr": cur_lr,
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc * 100.0, 2),
        })
        if ep % 5 == 0 or ep == epochs:
            print(f"  [{arm_name}|s={seed}] Ep {ep:2d}/{epochs} lr={cur_lr:.2e} val_acc={val_acc*100:.2f}%", flush=True)

    best_rec = max(ep_history, key=lambda x: x["val_acc"])
    final_rec = ep_history[-1]
    probe_overhead = (tot_probe_t / max(1e-9, tot_train_t + tot_probe_t)) * 100.0
    events = brake.events if brake else []

    del model, opt
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "seed": seed,
        "p_th": p_th,
        "n_probe": n_probe,
        "peak_val_acc": best_rec["val_acc"],
        "peak_ep": best_rec["ep"],
        "final_val_acc": final_rec["val_acc"],
        "peak_to_final_drop": round(best_rec["val_acc"] - final_rec["val_acc"], 2),
        "halving_count": len(events),
        "probe_overhead_pct": round(probe_overhead, 2),
        "events": events,
        "history": ep_history,
    }


def main():
    data = load_or_init_json()

    # ---------------- EXP 4: GPT-2 124M SFT ----------------
    print("=== EXP 4: GPT-2 124M SFT Overfitting ===", flush=True)
    from modelscope import snapshot_download
    from transformers import AutoTokenizer

    model_dir = snapshot_download("AI-ModelScope/gpt2")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    for seed in SEEDS_EXP4:
        tr_t, va_t = build_gpt2_text_chunks(tokenizer, n_train=2000, n_val=500, seq_len=64, seed=seed)
        for arm_name, mode in [("tf_overfit", "const"), ("tf_cosine", "cosine"), ("tf_tcp_md", "tcp_md")]:
            key = f"{arm_name}_s{seed}"
            if key in data["exp4_transformer"]:
                print(f"[SKIP] {key} already in JSON", flush=True)
                continue
            res = run_exp4_arm(model_dir, arm_name, mode, seed, tr_t, va_t)
            data["exp4_transformer"][key] = res
            save_json_incremental(data)

    # ---------------- EXP 6: Ablation + Oracle Clean-80% ----------------
    print("\n=== EXP 6: Ablation + Oracle Clean-80% (ResNet-18 x CIFAR-100, Seed 42) ===", flush=True)
    x_tr_noisy, y_tr_noisy, x_te, y_te = load_cifar100_with_seed(42)
    noise_mask = np.random.RandomState(42).rand(len(y_tr_noisy)) < 0.20
    x_tr_noisy = x_tr_noisy.to(DEVICE)
    y_tr_noisy = y_tr_noisy.to(DEVICE)
    x_te = x_te.to(DEVICE)
    y_te = y_te.to(DEVICE)

    arms_exp6 = [
        ("ablation_pth_40", "tcp_md", 0.40, 128, x_tr_noisy, y_tr_noisy),
        ("ablation_pth_60", "tcp_md", 0.60, 128, x_tr_noisy, y_tr_noisy),
        ("ablation_nprobe_64", "tcp_md", 0.50, 64, x_tr_noisy, y_tr_noisy),
        ("ablation_nprobe_256", "tcp_md", 0.50, 256, x_tr_noisy, y_tr_noisy),
    ]

    clean_idx = ~noise_mask
    x_tr_clean80 = x_tr_noisy[clean_idx]
    y_tr_clean80 = y_tr_noisy[clean_idx]
    print(f"Oracle Clean-80% samples: {len(x_tr_clean80)}", flush=True)
    arms_exp6.append(("oracle_clean_80", "cosine", 0.50, 128, x_tr_clean80, y_tr_clean80))

    for arm_name, mode, p_th, n_probe, x_t, y_t in arms_exp6:
        if arm_name in data["exp6_ablation_oracle"]:
            print(f"[SKIP] {arm_name} already in JSON", flush=True)
            continue
        res = run_exp6_arm(arm_name, 42, x_t, y_t, x_te, y_te, mode=mode, p_th=p_th, n_probe=n_probe)
        data["exp6_ablation_oracle"][arm_name] = res
        save_json_incremental(data)

    print("\n[ALL BATCH 2 EXP 4 & EXP 6 DONE]", flush=True)


if __name__ == "__main__":
    main()
