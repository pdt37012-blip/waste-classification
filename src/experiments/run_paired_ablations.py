"""Paired Waste-vs-General Domain-Specificity Ablation Matrix (H1-H6).

Proves quantitatively which characteristics/augmentations help (or are critical for)
WASTE images while HURTING (or being unnecessary for) GENERAL natural images:
  Δ_domain(T) = (Acc_waste(T) - Acc_waste(BASE)) - (Acc_gen(T) - Acc_gen(BASE))

Uses matched dataset sizes (1,768 train / 759 val, 6 classes, seed=2826),
same ResNet-18 Pretrained backbone, AMP on GPU, and saves incremental JSON + charts.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data.dataset import discover_images
from src.experiments.common import (
    CLASSES,
    EXP_RESULTS_DIR,
    IMAGENETTE_6_MAP,
    IMAGENETTE_ROOT,
    PALETTE,
    PROJECT_ROOT,
    get_device,
    save_json_clean,
    setup_matplotlib_style,
)
from src.models.resnet18 import create_resnet18
from src.training.utils import seed_everything

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
IMG_SIZE = 128
EPOCHS = 30
WARMUP = 3
BATCH_SIZE = 64


class LetterboxSquare:
    """Pad image to square preserving aspect ratio (no geometric stretching)."""

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        m = max(w, h)
        pad_w, pad_h = m - w, m - h
        padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
        arr = np.asarray(img.convert("RGB"))
        fill = tuple(int(x) for x in np.median(arr[0:4, :, :].reshape(-1, 3), axis=0))
        return ImageOps.expand(img, border=padding, fill=fill)


class MaskRegion:
    """Controlled center-vs-border masking for fair H5 Foreground vs Background test."""

    def __init__(self, mode: str, border_frac: float = 0.20) -> None:
        self.mode = mode  # "fg_only" or "bg_only"
        self.border_frac = border_frac

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.asarray(img.convert("RGB")).copy()
        h, w, _ = arr.shape
        bh, bw = int(h * self.border_frac), int(w * self.border_frac)
        if self.mode == "fg_only":
            # Mask outer border ring to neutral mean gray (128)
            masked = np.full_like(arr, 128)
            masked[bh : h - bh, bw : w - bw] = arr[bh : h - bh, bw : w - bw]
            return Image.fromarray(masked)
        if self.mode == "bg_only":
            # Mask center object region to neutral mean gray (128), keeping only background border
            arr[bh : h - bh, bw : w - bw] = 128
            return Image.fromarray(arr)
        return Image.fromarray(arr)


class CachedImageDataset(Dataset):
    """RAM-cached PIL resized images (256px) for ultra-fast repeated GPU ablations."""

    def __init__(self, images: list[Image.Image], labels: list[int], transform=None) -> None:
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def preload_images(samples: list[tuple[Path, int]], cache_size: int = 192) -> tuple[list[Image.Image], list[int]]:
    imgs, lbls = [], []
    for p, l in samples:
        with Image.open(p) as im:
            imgs.append(im.convert("RGB").resize((cache_size, cache_size), Image.Resampling.BILINEAR))
        lbls.append(l)
    return imgs, lbls


def build_domain_splits(seed: int = 2826):
    # 1. Waste domain: TrashNet Stage 1 (exact 70/30 stratified: 1,768 train / 759 val)
    tn_samples = discover_images(PROJECT_ROOT / "data" / "raw" / "trashnet", CLASSES)
    tn_paths = [p for p, _ in tn_samples]
    tn_labels = [l for _, l in tn_samples]
    tr_p, va_p, tr_l, va_l = train_test_split(tn_paths, tn_labels, test_size=0.30, random_state=seed, stratify=tn_labels)
    waste_train = list(zip(tr_p, tr_l))
    waste_val = list(zip(va_p, va_l))

    # 2. General domain: Imagenette-6, EXACTLY matched sizes (1,768 train / 759 val)
    wnids = list(IMAGENETTE_6_MAP.keys())
    gen_all = []
    for idx, wnid in enumerate(wnids):
        for p in sorted((IMAGENETTE_ROOT / "train" / wnid).glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                gen_all.append((p, idx))
    rng = random.Random(seed)
    rng.shuffle(gen_all)
    # Stratified sample of total = len(tn_samples) = 2,527 matching ~421/class
    by_c: dict[int, list[tuple[Path, int]]] = {i: [] for i in range(6)}
    for p, l in gen_all:
        by_c[l].append((p, l))
    per_c = [421, 421, 421, 421, 421, 422]
    gen_subset = []
    for i in range(6):
        gen_subset.extend(by_c[i][: per_c[i]])
    gp = [p for p, _ in gen_subset]
    gl = [l for _, l in gen_subset]
    gtr_p, gva_p, gtr_l, gva_l = train_test_split(gp, gl, test_size=0.30, random_state=seed, stratify=gl)
    gen_train = list(zip(gtr_p, gtr_l))
    gen_val = list(zip(gva_p, gva_l))

    return (waste_train, waste_val), (gen_train, gen_val)


def make_transforms(cfg_name: str):
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    val_base = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE))] + norm)
    val_rot180 = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomVerticalFlip(p=1.0)] + norm)
    val_fg = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), MaskRegion("fg_only", 0.18)] + norm)
    val_bg = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), MaskRegion("bg_only", 0.18)] + norm)

    crop_scale = (0.7, 1.0)
    pre_ops: list = []
    post_ops: list = []
    use_letterbox = False

    if cfg_name == "BASE":
        pass
    # H1: Orientation / Gravity
    elif cfg_name == "H1_vflip":
        post_ops.append(transforms.RandomVerticalFlip(p=0.5))
    elif cfg_name == "H1_rot90":
        post_ops.append(transforms.RandomVerticalFlip(p=0.5))
        post_ops.append(transforms.RandomChoice([
            transforms.RandomRotation((0, 0)),
            transforms.RandomRotation((90, 90)),
            transforms.RandomRotation((180, 180)),
            transforms.RandomRotation((270, 270)),
        ]))
    elif cfg_name == "H1_rot180":
        post_ops.append(transforms.RandomVerticalFlip(p=0.5))
        post_ops.append(transforms.RandomRotation(180))
    # H2: Color sensitivity (decoupled from Blur!)
    elif cfg_name == "H2_grayscale":
        post_ops.append(transforms.Grayscale(num_output_channels=3))
    elif cfg_name == "H2_hue_sat_strong":
        post_ops.append(transforms.ColorJitter(brightness=0.0, contrast=0.0, saturation=0.85, hue=0.30))
    elif cfg_name == "H2_bright_contrast":
        post_ops.append(transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.0, hue=0.0))
    # H3: Blur & High-frequency texture
    elif cfg_name == "H3_blur_p02":
        pre_ops.append(transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.2))
    elif cfg_name == "H3_blur_p10_repo":
        pre_ops.append(transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)))
    elif cfg_name == "H3_blur_strong":
        pre_ops.append(transforms.GaussianBlur(kernel_size=7, sigma=(2.5, 4.0)))
    elif cfg_name == "H3_sharpen":
        pre_ops.append(transforms.RandomAdjustSharpness(sharpness_factor=2.5, p=0.5))
    # H4: Crop scale & aspect ratio
    elif cfg_name == "H4_crop_008":
        crop_scale = (0.08, 1.0)
    elif cfg_name == "H4_crop_040":
        crop_scale = (0.40, 1.0)
    elif cfg_name == "H4_crop_090":
        crop_scale = (0.90, 1.0)
    elif cfg_name == "H4_letterbox":
        use_letterbox = True
    # H5: Background-only vs Foreground-only training
    elif cfg_name == "H5_bg_only_train":
        pre_ops.append(MaskRegion("bg_only", 0.20))
    elif cfg_name == "H5_fg_only_train":
        pre_ops.append(MaskRegion("fg_only", 0.20))

    if use_letterbox:
        train_ops = pre_ops + [LetterboxSquare(), transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.RandomHorizontalFlip(0.5), transforms.RandomRotation(15)] + post_ops + norm
        val_base = transforms.Compose([LetterboxSquare(), transforms.Resize((IMG_SIZE, IMG_SIZE))] + norm)
    else:
        train_ops = (
            pre_ops
            + [
                transforms.RandomResizedCrop(IMG_SIZE, scale=crop_scale),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(15),
            ]
            + post_ops
            + norm
        )

    val_dict = {"clean": val_base, "vflip": val_rot180, "fg_only": val_fg, "bg_only": val_bg}
    if cfg_name == "H2_grayscale":
        val_dict["clean"] = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.Grayscale(3)] + norm)
    elif cfg_name == "H5_bg_only_train":
        val_dict["clean"] = val_bg
    elif cfg_name == "H5_fg_only_train":
        val_dict["clean"] = val_fg
    return transforms.Compose(train_ops), val_dict


def train_and_eval_one(
    domain_data: tuple[list[Image.Image], list[int], list[Image.Image], list[int]],
    cfg_name: str,
    model_name: str,
    attention_layer: int | None,
    device: torch.device,
    seed: int = 2826,
) -> dict:
    seed_everything(seed)
    tr_imgs, tr_lbls, va_imgs, va_lbls = domain_data
    train_tf, val_tfs = make_transforms(cfg_name)

    tr_loader = DataLoader(CachedImageDataset(tr_imgs, tr_lbls, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    va_loader = DataLoader(CachedImageDataset(va_imgs, va_lbls, val_tfs["clean"]), batch_size=128, shuffle=False, num_workers=0, pin_memory=True)

    model = create_resnet18(model_name, num_classes=6, pretrained=True, attention_layer=attention_layer).to(device)
    criterion = nn.CrossEntropyLoss()

    backbone_params, head_params = [], []
    backbone_bns = []
    for name, p in model.named_parameters():
        if name.startswith("fc.") or ".smm." in name or ".attention." in name:
            head_params.append(p)
        else:
            backbone_params.append(p)
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm2d) and not (name.startswith("fc") or ".smm" in name or ".attention" in name):
            backbone_bns.append(mod)

    opt = SGD([{"params": backbone_params, "lr": 0.01}, {"params": head_params, "lr": 0.01}], momentum=0.9, weight_decay=1e-4)
    sched = CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_acc = -1.0
    best_f1 = 0.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, EPOCHS + 1):
        model.train()
        is_wu = ep <= WARMUP
        for p in backbone_params:
            p.requires_grad = not is_wu
        if is_wu:
            for bn in backbone_bns:
                bn.eval()

        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        # Eval
        model.eval()
        preds, tgts = [], []
        with torch.inference_mode():
            for xb, yb in va_loader:
                with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    out = model(xb.to(device, non_blocking=True))
                preds.append(out.argmax(dim=1).cpu().numpy())
                tgts.append(yb.numpy())
        p_all = np.concatenate(preds)
        t_all = np.concatenate(tgts)
        acc = float((p_all == t_all).mean())
        if acc > best_acc:
            best_acc = acc
            best_f1 = float(f1_score(t_all, p_all, average="macro"))
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Extra zero-shot eval on VFlip & Fg/Bg for BASE / H1 / H5
    extra = {}
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        for key in ["vflip", "fg_only", "bg_only"]:
            if cfg_name in ("BASE", "H1_vflip", "H1_rot90", "H1_rot180"):
                ld = DataLoader(CachedImageDataset(va_imgs, va_lbls, val_tfs[key]), batch_size=128, shuffle=False, num_workers=0)
                ps, ts = [], []
                with torch.inference_mode():
                    for xb, yb in ld:
                        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                            ps.append(model(xb.to(device)).argmax(dim=1).cpu().numpy())
                        ts.append(yb.numpy())
                extra[f"val_{key}_acc"] = float((np.concatenate(ps) == np.concatenate(ts)).mean())

    elapsed = time.perf_counter() - t0
    return {
        "best_val_acc": best_acc,
        "best_val_macro_f1": best_f1,
        "elapsed_sec": elapsed,
        **extra,
    }


def main() -> None:
    setup_matplotlib_style()
    device = get_device()
    out_dir = EXP_RESULTS_DIR / "paired_ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_file = out_dir / "paired_ablation_results.json"

    existing = json.loads(results_file.read_text(encoding="utf-8")) if results_file.exists() else {}

    print(f"Device: {device} | Preloading matched Waste (TrashNet) & General (Imagenette-6) splits...", flush=True)
    (w_tr, w_va), (g_tr, g_va) = build_domain_splits(seed=2826)
    print(f"  Waste: train={len(w_tr)}, val={len(w_va)} | General: train={len(g_tr)}, val={len(g_va)}", flush=True)
    waste_data = (*preload_images(w_tr), *preload_images(w_va))
    gen_data = (*preload_images(g_tr), *preload_images(g_va))

    # Experiment list: (exp_id, group, cfg_name, model_name, attention_layer, label)
    experiments = [
        ("BASE", "BASE", "BASE", "resnet18_fine_tune", None, "BASE (RGB, No Blur, Crop 0.7, HFlip+Rot15)"),
        # H1: Orientation / Gravity
        ("H1_vflip", "H1_Orientation", "H1_vflip", "resnet18_fine_tune", None, "H1: + VerticalFlip"),
        ("H1_rot90", "H1_Orientation", "H1_rot90", "resnet18_fine_tune", None, "H1: + VFlip + Rot(90°×k)"),
        ("H1_rot180", "H1_Orientation", "H1_rot180", "resnet18_fine_tune", None, "H1: + VFlip + Rot(±180°)"),
        # H2: Color & Material
        ("H2_grayscale", "H2_Color", "H2_grayscale", "resnet18_fine_tune", None, "H2: Grayscale (no RGB)"),
        ("H2_hue_sat_strong", "H2_Color", "H2_hue_sat_strong", "resnet18_fine_tune", None, "H2: Strong Hue/Sat Jitter"),
        ("H2_bright_contrast", "H2_Color", "H2_bright_contrast", "resnet18_fine_tune", None, "H2: Lighting Only (B/C)"),
        # H3: Blur & Frequency
        ("H3_blur_p02", "H3_Frequency", "H3_blur_p02", "resnet18_fine_tune", None, "H3: GaussianBlur p=0.2"),
        ("H3_blur_p10_repo", "H3_Frequency", "H3_blur_p10_repo", "resnet18_fine_tune", None, "H3: GaussianBlur p=1.0 (repo)"),
        ("H3_blur_strong", "H3_Frequency", "H3_blur_strong", "resnet18_fine_tune", None, "H3: Heavy Blur (σ=2.5–4.0)"),
        ("H3_sharpen", "H3_Frequency", "H3_sharpen", "resnet18_fine_tune", None, "H3: AdjustSharpness (HF boost)"),
        # H4: Crop Scale & Aspect Ratio
        ("H4_crop_008", "H4_Crop", "H4_crop_008", "resnet18_fine_tune", None, "H4: Crop (0.08, 1.0) [ImageNet]"),
        ("H4_crop_040", "H4_Crop", "H4_crop_040", "resnet18_fine_tune", None, "H4: Crop (0.40, 1.0)"),
        ("H4_crop_090", "H4_Crop", "H4_crop_090", "resnet18_fine_tune", None, "H4: Crop (0.90, 1.0)"),
        ("H4_letterbox", "H4_Crop", "H4_letterbox", "resnet18_fine_tune", None, "H4: Letterbox Square Pad"),
        # H5: Background vs Foreground only
        ("H5_bg_only_train", "H5_Background", "H5_bg_only_train", "resnet18_fine_tune", None, "H5: Background-only (no object!)"),
        ("H5_fg_only_train", "H5_Background", "H5_fg_only_train", "resnet18_fine_tune", None, "H5: Foreground-only (no border)"),
        # H6: Attention Layer Depth
        ("H6_cbam_l3", "H6_Attention", "BASE", "resnet18_cbam", 3, "H6: CBAM (Layer 3)"),
        ("H6_cbam_l4", "H6_Attention", "BASE", "resnet18_cbam", 4, "H6: CBAM (Layer 4)"),
        ("H6_smm_l3", "H6_Attention", "BASE", "resnet18_smm", 3, "H6: SMM (Layer 3)"),
        ("H6_smm_l4", "H6_Attention", "BASE", "resnet18_smm", 4, "H6: SMM (Layer 4)"),
    ]

    for exp_id, grp, cfg_name, mname, layer, label in experiments:
        if exp_id in existing and "waste" in existing[exp_id] and "general" in existing[exp_id]:
            print(f"[SKIP cached] {exp_id}", flush=True)
            continue
        print(f"\n>>> Running {exp_id}: {label}", flush=True)
        res_w = train_and_eval_one(waste_data, cfg_name, mname, layer, device, seed=2826)
        res_g = train_and_eval_one(gen_data, cfg_name, mname, layer, device, seed=2826)
        existing[exp_id] = {
            "group": grp,
            "label": label,
            "cfg_name": cfg_name,
            "model_name": mname,
            "attention_layer": layer,
            "waste": res_w,
            "general": res_g,
        }
        print(
            f"  [DONE] Waste={res_w['best_val_acc']*100:5.2f}% ({res_w['elapsed_sec']:.1f}s) | "
            f"General={res_g['best_val_acc']*100:5.2f}% ({res_g['elapsed_sec']:.1f}s)",
            flush=True,
        )
        save_json_clean(existing, results_file)

    # Build summary table & Domain Specificity Gap Δ_domain = Δ_waste - Δ_gen
    base_w = existing["BASE"]["waste"]["best_val_acc"] * 100.0
    base_g = existing["BASE"]["general"]["best_val_acc"] * 100.0
    rows = []
    for exp_id, grp, _, _, _, label in experiments:
        w_acc = existing[exp_id]["waste"]["best_val_acc"] * 100.0
        g_acc = existing[exp_id]["general"]["best_val_acc"] * 100.0
        dw = w_acc - base_w
        dg = g_acc - base_g
        rows.append(
            {
                "exp_id": exp_id,
                "group": grp,
                "label": label,
                "waste_acc": round(w_acc, 2),
                "waste_f1": round(existing[exp_id]["waste"]["best_val_macro_f1"], 4),
                "delta_waste": round(dw, 2),
                "general_acc": round(g_acc, 2),
                "general_f1": round(existing[exp_id]["general"]["best_val_macro_f1"], 4),
                "delta_general": round(dg, 2),
                "domain_gap_dw_minus_dg": round(dw - dg, 2),
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "paired_ablation_summary.csv", index=False)
    print("\n=== PAIRED ABLATION SUMMARY ===")
    print(df.to_string(index=False))

    # Plot 1: Diverging Horizontal Bar Chart of Δ_waste vs Δ_general (excluding H5_bg_only scale outlier)
    plot_df = df[(df["exp_id"] != "BASE") & (df["exp_id"] != "H5_bg_only_train") & (df["exp_id"] != "H5_fg_only_train")].copy()
    plot_df = plot_df.iloc[::-1]
    y = np.arange(len(plot_df))
    h = 0.36
    fig, ax = plt.subplots(figsize=(12.0, 8.2))
    ax.barh(y + h / 2, plot_df["delta_waste"], h, color=PALETTE["green"], alpha=0.88, label="Δ Accuracy — Ảnh Rác (TrashNet)")
    ax.barh(y - h / 2, plot_df["delta_general"], h, color=PALETTE["blue"], alpha=0.82, label="Δ Accuracy — Ảnh Tổng quát (Imagenette-6)")
    ax.axvline(0, color="#111827", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"], fontsize=8.8)
    ax.set_xlabel("Thay đổi Validation Accuracy so với BASE (điểm %)")
    ax.legend(loc="lower left", fontsize=9)
    for i, (_, r) in enumerate(plot_df.iterrows()):
        vw, vg = r["delta_waste"], r["delta_general"]
        ax.text(vw + (0.15 if vw >= 0 else -0.15), i + h / 2, f"{vw:+.2f}", va="center", ha="left" if vw >= 0 else "right", fontsize=7.2, color=PALETTE["dark"])
        ax.text(vg + (0.15 if vg >= 0 else -0.15), i - h / 2, f"{vg:+.2f}", va="center", ha="left" if vg >= 0 else "right", fontsize=7.2, color=PALETTE["blue"])
    ax.set_title(
        f"Thực nghiệm Đối chứng Hai Miền (BASE: Rác={base_w:.2f}% | Tổng quát={base_g:.2f}%)\n"
        "Đặc điểm phù hợp Ảnh Rác nhưng KHÔNG phù hợp Ảnh Tổng quát",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "paired_delta_waste_vs_general.png")
    plt.close(fig)

    # Plot 2: H5 Background Shortcut & H1 Zero-shot VFlip Robustness
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    # Left: H5 Full vs Fg-only vs Bg-only (Train+Eval)
    h5_labels = ["Full Image\n(BASE)", "Foreground-only\n(Che nền viền)", "Background-only\n(Che vật thể tâm)"]
    h5_w = [existing["BASE"]["waste"]["best_val_acc"] * 100, existing["H5_fg_only_train"]["waste"]["best_val_acc"] * 100, existing["H5_bg_only_train"]["waste"]["best_val_acc"] * 100]
    h5_g = [existing["BASE"]["general"]["best_val_acc"] * 100, existing["H5_fg_only_train"]["general"]["best_val_acc"] * 100, existing["H5_bg_only_train"]["general"]["best_val_acc"] * 100]
    xh = np.arange(3)
    axes[0].bar(xh - 0.18, h5_w, 0.34, color=PALETTE["green"], alpha=0.88, label="Ảnh Rác (TrashNet)")
    axes[0].bar(xh + 0.18, h5_g, 0.34, color=PALETTE["blue"], alpha=0.82, label="Ảnh Tổng quát (Imagenette-6)")
    axes[0].axhline(16.67, color=PALETTE["red"], linestyle="--", linewidth=1.1, label="Ngẫu nhiên (16.7%)")
    for i in range(3):
        axes[0].text(xh[i] - 0.18, h5_w[i] + 1.2, f"{h5_w[i]:.1f}%", ha="center", fontsize=8)
        axes[0].text(xh[i] + 0.18, h5_g[i] + 1.2, f"{h5_g[i]:.1f}%", ha="center", fontsize=8)
    axes[0].set_xticks(xh); axes[0].set_xticklabels(h5_labels, fontsize=8.5)
    axes[0].set_ylabel("Validation Accuracy (%)"); axes[0].set_ylim(0, 110)
    axes[0].set_title("H5: Thông tin Vật thể vs Phông nền\n(Background Shortcut Audit)", fontsize=10.5)
    axes[0].legend(fontsize=8)

    # Right: Zero-shot VFlip drop (BASE model evaluated upright vs upside-down!)
    b_w_up = existing["BASE"]["waste"]["best_val_acc"] * 100
    b_w_vf = existing["BASE"]["waste"].get("val_vflip_acc", 0) * 100
    b_g_up = existing["BASE"]["general"]["best_val_acc"] * 100
    b_g_vf = existing["BASE"]["general"].get("val_vflip_acc", 0) * 100
    r90_w_vf = existing["H1_rot90"]["waste"].get("val_vflip_acc", 0) * 100
    r90_g_vf = existing["H1_rot90"]["general"].get("val_vflip_acc", 0) * 100
    xl = ["BASE\n(Xuôi)", "BASE\n(Lật dọc VFlip)", "Train+VFlip+Rot90\n(Lật dọc VFlip)"]
    axes[1].bar(xh - 0.18, [b_w_up, b_w_vf, r90_w_vf], 0.34, color=PALETTE["green"], alpha=0.88, label="Ảnh Rác (TrashNet)")
    axes[1].bar(xh + 0.18, [b_g_up, b_g_vf, r90_g_vf], 0.34, color=PALETTE["blue"], alpha=0.82, label="Ảnh Tổng quát (Imagenette-6)")
    for i, (vw, vg) in enumerate([(b_w_up, b_g_up), (b_w_vf, b_g_vf), (r90_w_vf, r90_g_vf)]):
        axes[1].text(xh[i] - 0.18, vw + 1.2, f"{vw:.1f}%", ha="center", fontsize=8)
        axes[1].text(xh[i] + 0.18, vg + 1.2, f"{vg:.1f}%", ha="center", fontsize=8)
    axes[1].set_xticks(xh); axes[1].set_xticklabels(xl, fontsize=8.5)
    axes[1].set_ylim(0, 110)
    axes[1].set_title("H1: Tính bất biến lật dọc (Gravity Sensitivity)\nZero-shot VFlip vs Train+VFlip+Rot90", fontsize=10.5)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "paired_h1_h5_deep_dive.png")
    plt.close(fig)

    print("Saved paired ablation artifacts to:", out_dir)


if __name__ == "__main__":
    main()
