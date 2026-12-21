"""Paired ft_lr verification experiment: Waste (TrashNet) vs General (Imagenette-6).

Tests backbone fine-tune learning rate ft_lr in {0.0 (frozen), 1e-4, 1e-3, 1e-2, 5e-2}
while keeping classification head lr = 0.01 fixed (exact differential LR pattern of
src/training/trainer.py). Runs both domains on matched 1,768 Train / 759 Val splits.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import transforms

from src.experiments.common import EXP_RESULTS_DIR, PALETTE, get_device, save_json_clean, setup_matplotlib_style
from src.experiments.run_paired_ablations import (
    CachedImageDataset,
    MEAN,
    STD,
    build_domain_splits,
    preload_images,
)
from src.models.resnet18 import create_resnet18
from src.training.utils import seed_everything

IMG_SIZE = 128
EPOCHS = 30
WARMUP = 3
BATCH_SIZE = 64
HEAD_LR = 0.01
FT_LRS = [0.0, 1e-4, 1e-3, 1e-2, 5e-2]


def run_one_ftlr(domain_data, ft_lr: float, device: torch.device, seed: int = 2826) -> dict:
    seed_everything(seed)
    tr_imgs, tr_lbls, va_imgs, va_lbls = domain_data
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    tr_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomRotation(15),
        ]
        + norm
    )
    va_tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE))] + norm)

    tr_ld = DataLoader(CachedImageDataset(tr_imgs, tr_lbls, tr_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    va_ld = DataLoader(CachedImageDataset(va_imgs, va_lbls, va_tf), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

    model = create_resnet18("resnet18_fine_tune", num_classes=6, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()

    bb_params, hd_params, bb_bns = [], [], []
    for name, p in model.named_parameters():
        (hd_params if name.startswith("fc.") else bb_params).append(p)
    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d) and not name.startswith("fc"):
            bb_bns.append(m)

    if ft_lr == 0.0:
        # Strictly frozen backbone throughout
        for p in bb_params:
            p.requires_grad = False
        opt = SGD([{"params": hd_params, "lr": HEAD_LR}], momentum=0.9, weight_decay=1e-4)
    else:
        opt = SGD(
            [{"params": bb_params, "lr": ft_lr}, {"params": hd_params, "lr": HEAD_LR}],
            momentum=0.9,
            weight_decay=1e-4,
        )
    sched = CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_acc = -1.0
    best_ep = 0
    best_f1 = 0.0
    best_loss = 1e9
    curve_val_acc = []
    curve_val_loss = []
    curve_tr_acc = []
    t0 = time.perf_counter()

    for ep in range(1, EPOCHS + 1):
        model.train()
        if ft_lr == 0.0 or ep <= WARMUP:
            for p in bb_params:
                p.requires_grad = False
            for bn in bb_bns:
                bn.eval()
        else:
            for p in bb_params:
                p.requires_grad = True

        tr_c = tr_n = 0
        for xb, yb in tr_ld:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_c += (logits.argmax(1) == yb).sum().item()
            tr_n += xb.size(0)
        sched.step()

        model.eval()
        va_loss = 0.0
        preds, tgts = [], []
        with torch.inference_mode():
            for xb, yb in va_ld:
                xb_d, yb_d = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    out = model(xb_d)
                    l = criterion(out, yb_d)
                va_loss += l.item() * xb.size(0)
                preds.append(out.argmax(1).cpu().numpy())
                tgts.append(yb.numpy())
        pa, ta = np.concatenate(preds), np.concatenate(tgts)
        va_acc = float((pa == ta).mean())
        va_loss /= max(len(ta), 1)
        curve_tr_acc.append(tr_c / max(tr_n, 1))
        curve_val_acc.append(va_acc)
        curve_val_loss.append(va_loss)
        if va_acc > best_acc:
            best_acc = va_acc
            best_ep = ep
            best_f1 = float(f1_score(ta, pa, average="macro"))
        if va_loss < best_loss:
            best_loss = va_loss

    return {
        "ft_lr": ft_lr,
        "best_val_acc": best_acc,
        "best_val_macro_f1": best_f1,
        "best_val_loss": best_loss,
        "best_epoch": best_ep,
        "final_val_acc": curve_val_acc[-1],
        "final_train_acc": curve_tr_acc[-1],
        "elapsed_sec": time.perf_counter() - t0,
        "curve_val_acc": curve_val_acc,
        "curve_val_loss": curve_val_loss,
        "curve_tr_acc": curve_tr_acc,
    }


def main() -> None:
    setup_matplotlib_style()
    device = get_device()
    out_dir = EXP_RESULTS_DIR / "ftlr_paired_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "ftlr_results.json"

    print(f"Device={device} | Preloading matched Waste & General splits...", flush=True)
    (w_tr, w_va), (g_tr, g_va) = build_domain_splits(seed=2826)
    waste_data = (*preload_images(w_tr), *preload_images(w_va))
    gen_data = (*preload_images(g_tr), *preload_images(g_va))

    results = {"waste": {}, "general": {}}
    for lr in FT_LRS:
        key = f"{lr:g}"
        print(f"\n>>> Testing ft_lr = {key} (head lr = {HEAD_LR})", flush=True)
        rw = run_one_ftlr(waste_data, lr, device)
        rg = run_one_ftlr(gen_data, lr, device)
        results["waste"][key] = rw
        results["general"][key] = rg
        print(
            f"  Waste: best={rw['best_val_acc']*100:5.2f}% (ep {rw['best_epoch']:2d}, loss={rw['best_val_loss']:.3f}, {rw['elapsed_sec']:.1f}s) | "
            f"General: best={rg['best_val_acc']*100:5.2f}% (ep {rg['best_epoch']:2d}, loss={rg['best_val_loss']:.3f}, {rg['elapsed_sec']:.1f}s)",
            flush=True,
        )
        save_json_clean(results, res_path)

    # Summary table
    base_w = results["waste"]["0"]["best_val_acc"] * 100
    base_g = results["general"]["0"]["best_val_acc"] * 100
    rows = []
    for lr in FT_LRS:
        k = f"{lr:g}"
        wa = results["waste"][k]["best_val_acc"] * 100
        ga = results["general"][k]["best_val_acc"] * 100
        rows.append(
            {
                "ft_lr": k,
                "waste_acc": round(wa, 2),
                "waste_gain_vs_frozen": round(wa - base_w, 2),
                "waste_best_ep": results["waste"][k]["best_epoch"],
                "waste_min_loss": round(results["waste"][k]["best_val_loss"], 4),
                "gen_acc": round(ga, 2),
                "gen_gain_vs_frozen": round(ga - base_g, 2),
                "gen_best_ep": results["general"][k]["best_epoch"],
                "gen_min_loss": round(results["general"][k]["best_val_loss"], 4),
                "domain_gap_gain": round((wa - base_w) - (ga - base_g), 2),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ftlr_summary.csv", index=False)
    print("\n=== PAIRED ft_lr SUMMARY ===")
    print(df.to_string(index=False))

    # Plot 3-panel figure: (1) Accuracy vs ft_lr, (2) Gain vs Frozen, (3) Convergence Waste vs General
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    x_labels = ["0\n(Frozen)", "1e-4", "1e-3", "1e-2\n(repo)", "5e-2"]
    xs = np.arange(len(FT_LRS))
    w_accs = [r["waste_acc"] for r in rows]
    g_accs = [r["gen_acc"] for r in rows]
    axes[0].plot(xs, w_accs, marker="o", lw=2.3, color=PALETTE["green"], label="Ảnh Rác (TrashNet)")
    axes[0].plot(xs, g_accs, marker="s", lw=2.3, color=PALETTE["blue"], label="Ảnh Tổng quát (Imagenette-6)")
    for i in range(len(xs)):
        axes[0].text(xs[i], w_accs[i] - 3.6 if w_accs[i] < 85 else w_accs[i] + 1.1, f"{w_accs[i]:.1f}%", ha="center", fontsize=8, color=PALETTE["dark"], fontweight="bold")
        axes[0].text(xs[i], g_accs[i] + 1.1, f"{g_accs[i]:.1f}%", ha="center", fontsize=8, color=PALETTE["blue"], fontweight="bold")
    axes[0].set_xticks(xs); axes[0].set_xticklabels(x_labels)
    axes[0].set_xlabel("Backbone Fine-tune LR (Head LR cố định = 0,01)")
    axes[0].set_ylabel("Best Validation Accuracy (%)")
    axes[0].set_ylim(min(min(w_accs), min(g_accs)) - 7, 102)
    axes[0].set_title("Độ chính xác theo ft_lr")
    axes[0].legend(fontsize=8.2, loc="lower right")

    w_gains = [r["waste_gain_vs_frozen"] for r in rows]
    g_gains = [r["gen_gain_vs_frozen"] for r in rows]
    axes[1].bar(xs - 0.18, w_gains, 0.34, color=PALETTE["green"], alpha=0.88, label="Ảnh Rác (Δ vs Frozen)")
    axes[1].bar(xs + 0.18, g_gains, 0.34, color=PALETTE["blue"], alpha=0.82, label="Ảnh Tổng quát (Δ vs Frozen)")
    axes[1].axhline(0, color="#111827", lw=1.0)
    ymax = max(max(w_gains), max(g_gains)) + 4.0
    ymin = min(min(w_gains), min(g_gains), 0) - 2.0
    axes[1].set_ylim(ymin, ymax)
    for i in range(1, len(xs)):
        axes[1].text(xs[i] - 0.18, w_gains[i] + (0.6 if w_gains[i] >= 0 else -1.5), f"{w_gains[i]:+.1f}", ha="center", fontsize=7.6, fontweight="bold")
        axes[1].text(xs[i] + 0.18, g_gains[i] + (0.6 if g_gains[i] >= 0 else -1.5), f"{g_gains[i]:+.1f}", ha="center", fontsize=7.6, fontweight="bold")
    axes[1].set_xticks(xs); axes[1].set_xticklabels(x_labels)
    axes[1].set_xlabel("Backbone Fine-tune LR")
    axes[1].set_ylabel("Mức tăng so với Frozen (điểm %)")
    axes[1].set_title("Mức hưởng lợi từ mở khóa Backbone")
    axes[1].legend(fontsize=8, loc="upper left")

    ep_x = np.arange(1, EPOCHS + 1)
    clr_map = {"0.0001": PALETTE["gray"], "0.001": PALETTE["gold"], "0.01": PALETTE["green"], "0.05": PALETTE["red"]}
    for k, lbl in [("0.0001", "1e-4"), ("0.001", "1e-3"), ("0.01", "1e-2"), ("0.05", "5e-2")]:
        axes[2].plot(ep_x, [v * 100 for v in results["waste"][k]["curve_val_acc"]], lw=1.9, color=clr_map[k], label=f"Rác ({lbl})")
        axes[2].plot(ep_x, [v * 100 for v in results["general"][k]["curve_val_acc"]], lw=1.3, ls="--", color=clr_map[k], alpha=0.65)
    axes[2].set_xlabel("Epoch (nét liền: Rác | nét đứt: Tổng quát)")
    axes[2].set_ylabel("Validation Accuracy (%)")
    axes[2].set_title("Tốc độ hội tụ theo ft_lr")
    axes[2].legend(fontsize=7.5, loc="lower right", ncol=2)

    fig.suptitle(
        "Kiểm chứng Giả thuyết ft_lr = 0,01: Miền Rác (TrashNet) vs Miền Tổng quát (Imagenette-6)\n"
        "(Cùng 1.768 Train / 759 Val, ResNet-18 Pretrained, 128×128, 30 epochs, head LR=0,01)",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "ftlr_paired_comparison.png")
    plt.close(fig)
    print("Saved plot:", out_dir / "ftlr_paired_comparison.png")


if __name__ == "__main__":
    main()
