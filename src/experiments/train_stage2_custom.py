"""Flexible Stage 2 trainer for:
  1. Missing Stage 2 baseline: resnet18_fine_tune (no Attention) with exact repo config
  2. DomainOpt Stage 2: CBAM (L3) or Fine-tune with waste-specific augmentations discovered in H1-H4
Supports AMP fp16 for fast RTX 3050 or Kaggle T4 training, saving checkpoints & logs in results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ImagePathDataset, load_split
from src.experiments.common import CLASSES, get_device, save_json_clean
from src.models.resnet18 import create_resnet18, parameter_count
from src.training.utils import seed_everything

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_stage2_transforms(image_size: int, aug_profile: str):
    val_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    if aug_profile == "repo_default":
        # Exact src/data/dataset.py augmentation
        train_tf = transforms.Compose([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    elif aug_profile == "waste_domain_opt":
        # Empirical winner from paired H1-H4 ablations:
        # Keep repo GaussianBlur(3, 0.1-2.0) (+2.11% waste vs -0.53% general!),
        # add exact 90-deg discrete rotations + VFlip (+3.16% waste vs -1.19% general!),
        # and lighting-only B/C jitter (+1.19% waste, preserves material hue/saturation!).
        train_tf = transforms.Compose([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomChoice([
                transforms.RandomRotation((0, 0)),
                transforms.RandomRotation((90, 90)),
                transforms.RandomRotation((180, 180)),
                transforms.RandomRotation((270, 270)),
            ]),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.0, hue=0.0),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])
    else:
        raise ValueError(f"Unknown aug_profile: {aug_profile}")
    return train_tf, val_tf


def eval_loader(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    preds, tgts = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(xb)
                loss = criterion(logits, yb)
            total_loss += loss.item() * xb.size(0)
            preds.append(logits.argmax(dim=1).cpu().numpy())
            tgts.append(yb.cpu().numpy())
    p_all = np.concatenate(preds)
    t_all = np.concatenate(tgts)
    return (
        total_loss / max(len(t_all), 1),
        float((p_all == t_all).mean()),
        float(f1_score(t_all, p_all, average="macro")),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet18_fine_tune", choices=["resnet18_fine_tune", "resnet18_cbam", "resnet18_smm"])
    parser.add_argument("--attention-layer", type=int, default=3)
    parser.add_argument("--aug-profile", default="repo_default", choices=["repo_default", "waste_domain_opt"])
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--lr-patience", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2826)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    v3_root = PROJECT_ROOT / "data" / "raw" / "waste_merged_paper_trash_v3"
    splits_dir = PROJECT_ROOT / "data" / "splits"
    train_s = load_split(splits_dir / "train.txt", v3_root)
    val_s = load_split(splits_dir / "val.txt", v3_root)
    test_s = load_split(splits_dir / "test.txt", v3_root)

    train_tf, val_tf = build_stage2_transforms(args.image_size, args.aug_profile)
    tr_ld = DataLoader(ImagePathDataset(train_s, train_tf), batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    va_ld = DataLoader(ImagePathDataset(val_s, val_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    te_ld = DataLoader(ImagePathDataset(test_s, val_tf), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)

    attn_layer = None if args.model == "resnet18_fine_tune" else args.attention_layer
    model = create_resnet18(args.model, num_classes=6, pretrained=True, attention_layer=attn_layer).to(device)
    print(f"Device={device} | Model={args.model} (L={attn_layer}) | Params={parameter_count(model):,} | Aug={args.aug_profile} | Size={args.image_size}", flush=True)

    backbone_params, head_params, backbone_bns = [], [], []
    for name, p in model.named_parameters():
        if name.startswith("fc.") or ".smm." in name or ".attention." in name:
            head_params.append(p)
        else:
            backbone_params.append(p)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d) and not (name.startswith("fc") or ".smm" in name or ".attention" in name):
            backbone_bns.append(mod)

    opt = SGD([{"params": backbone_params, "lr": args.lr}, {"params": head_params, "lr": args.lr}], momentum=0.9, weight_decay=1e-4)
    sched = ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=args.lr_patience, min_lr=1e-6)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    ts = datetime.now().strftime("%d%m%Y_%H%M%S")
    suffix = f"_{args.tag}" if args.tag else ""
    run_name = f"{args.model}_stage2_{args.aug_profile}{suffix}_{ts}"
    res_dir = PROJECT_ROOT / "results" / "domain_experiments" / "stage2_runs" / run_name
    ckpt_dir = PROJECT_ROOT / "models" / run_name
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    save_json_clean(vars(args) | {"run_name": run_name, "device": str(device)}, res_dir / "config.json")

    best_acc = -1.0
    best_ep = 0
    no_imp = 0
    history = []
    t_start = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        is_wu = ep <= args.warmup_epochs
        for p in backbone_params:
            p.requires_grad = not is_wu
        if is_wu:
            for bn in backbone_bns:
                bn.eval()

        tr_loss, tr_correct, tr_n = 0.0, 0, 0
        for xb, yb in tr_ld:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += loss.item() * xb.size(0)
            tr_correct += (logits.argmax(dim=1) == yb).sum().item()
            tr_n += xb.size(0)

        va_loss, va_acc, va_f1 = eval_loader(model, va_ld, device)
        cur_lr = opt.param_groups[-1]["lr"]
        sched.step(va_acc)
        ep_sec = time.perf_counter() - t_ep
        row = {
            "epoch": ep,
            "lr": cur_lr,
            "train_loss": tr_loss / max(tr_n, 1),
            "train_acc": tr_correct / max(tr_n, 1),
            "val_loss": va_loss,
            "val_acc": va_acc,
            "val_f1": va_f1,
            "epoch_sec": ep_sec,
        }
        history.append(row)
        with open(res_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            w.writeheader()
            w.writerows(history)
        print(f"Ep {ep:3d}/{args.epochs} | lr={cur_lr:.5f} | tr_acc={row['train_acc']*100:5.2f}% | va_acc={va_acc*100:5.2f}% | va_f1={va_f1:.4f} | {ep_sec:.1f}s", flush=True)

        if va_acc > best_acc:
            best_acc = va_acc
            best_ep = ep
            no_imp = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "metadata": {
                        "model": args.model,
                        "run_name": run_name,
                        "stage": 2,
                        "classes": CLASSES,
                        "image_size": args.image_size,
                        "aug_profile": args.aug_profile,
                        "validation_accuracy": va_acc,
                        "epochs_completed": ep,
                    },
                },
                ckpt_dir / f"{args.model}_best_model.pt",
            )
            print(f"  --> BEST VAL {best_acc*100:.2f}% (ep {ep})", flush=True)
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"EarlyStop at ep {ep} (no improvement for {args.patience} epochs).", flush=True)
                break

    # Final evaluation on held-out Test set using best checkpoint
    best_ckpt = torch.load(ckpt_dir / f"{args.model}_best_model.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    te_loss, te_acc, te_f1 = eval_loader(model, te_ld, device)
    total_min = (time.perf_counter() - t_start) / 60.0
    summary = {
        "run_name": run_name,
        "model": args.model,
        "attention_layer": attn_layer,
        "aug_profile": args.aug_profile,
        "image_size": args.image_size,
        "epochs_completed": len(history),
        "best_epoch": best_ep,
        "best_val_acc": best_acc,
        "test_loss": te_loss,
        "test_acc": te_acc,
        "test_macro_f1": te_f1,
        "total_minutes": total_min,
        "best_checkpoint": str((ckpt_dir / f"{args.model}_best_model.pt").relative_to(PROJECT_ROOT)),
    }
    save_json_clean(summary, res_dir / "summary.json")
    print(f"\nDONE {run_name} | Best Val={best_acc*100:.2f}% (ep {best_ep}) | TEST={te_acc*100:.2f}% (F1={te_f1:.4f}) | {total_min:.1f} min", flush=True)


if __name__ == "__main__":
    main()
