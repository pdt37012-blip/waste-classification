"""Generate all high-resolution figures for the comprehensive Vietnamese LaTeX report.
Strictly excludes any frozen model variant. Includes Stage 2 SMM-L3 as 'Chờ cập nhật'
where experimental metrics are pending.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import build_transforms, load_split
from src.explainability.gradcam import GradCAM
from src.models.resnet18 import (
    create_resnet18,
    infer_attention_layer,
    load_resnet18_state_dict,
)
from src.training.utils import load_config

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

OUT_DIR = PROJECT_ROOT / "report" / "stage2_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_LABELS_VI = [
    "Cardboard\n(Bìa các-tông)",
    "Glass\n(Thủy tinh)",
    "Metal\n(Kim loại)",
    "Paper\n(Giấy)",
    "Plastic\n(Nhựa)",
    "Trash\n(Rác khác)",
]


def fig_dataset_distribution(stats: dict) -> None:
    s1_counts = {"cardboard": 403, "glass": 501, "metal": 410, "paper": 594, "plastic": 482, "trash": 137}
    s2_tr = stats["stage2_splits"]["counts"]["train"]
    s2_va = stats["stage2_splits"]["counts"]["val"]
    s2_te = stats["stage2_splits"]["counts"]["test"]
    s2_total = {c: s2_tr[c] + s2_va[c] + s2_te[c] for c in CLASSES}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)
    x = np.arange(len(CLASSES))

    # Left: Stage 1 (70/30)
    s1_train = [round(s1_counts[c] * 0.7) for c in CLASSES]
    s1_val = [s1_counts[c] - tr for c, tr in zip(CLASSES, s1_train)]
    axes[0].bar(x, s1_train, color="#2563EB", label="Train (70%, 1.768)")
    axes[0].bar(x, s1_val, bottom=s1_train, color="#60A5FA", label="Validation (30%, 759)")
    for i, c in enumerate(CLASSES):
        axes[0].text(i, s1_counts[c] + 15, f"{s1_counts[c]}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_title("Stage 1: TrashNet gốc (2.527 ảnh, lệch 4,34×)", fontsize=11, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.capitalize() for c in CLASSES], fontsize=9.5)
    axes[0].set_ylabel("Số lượng ảnh", fontsize=10)
    axes[0].set_ylim(0, 700)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper right", fontsize=8.5)

    # Right: Stage 2 (70/15/15)
    tr_vals = [s2_tr[c] for c in CLASSES]
    va_vals = [s2_va[c] for c in CLASSES]
    te_vals = [s2_te[c] for c in CLASSES]
    axes[1].bar(x, tr_vals, color="#0F766E", label=f"Train (70%, {stats['stage2_splits']['counts']['total_train']:,})")
    axes[1].bar(x, va_vals, bottom=tr_vals, color="#14B8A6", label=f"Validation (15%, {stats['stage2_splits']['counts']['total_val']:,})")
    axes[1].bar(x, te_vals, bottom=np.array(tr_vals) + np.array(va_vals), color="#F59E0B", label=f"Test (15%, {stats['stage2_splits']['counts']['total_test']:,})")
    for i, c in enumerate(CLASSES):
        axes[1].text(i, s2_total[c] + 80, f"{s2_total[c]:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_title("Stage 2: Waste Merged V3 (22.750 ảnh, lệch 1,16×)", fontsize=11, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([c.capitalize() for c in CLASSES], fontsize=9.5)
    axes[1].set_ylabel("Số lượng ảnh", fontsize=10)
    axes[1].set_ylim(0, 4700)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage1_vs_stage2_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_stage2_source_breakdown() -> None:
    # Exact counts from report/data_preparation_report.md & dataset_report.json
    base = np.array([3678, 3667, 3712, 2565, 4033, 2179])
    realwaste_calheta = np.array([0, 0, 0, 504, 0, 1657])
    nextech = np.array([0, 0, 0, 105, 0, 113])
    click = np.array([0, 0, 0, 377, 0, 160])
    totals = base + realwaste_calheta + nextech + click

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=220)
    x = np.arange(len(CLASSES))
    ax.bar(x, base, label="Bộ nền Curated sau lọc (TrashBusters + RealWaste + 33 ảnh thực)", color="#334155")
    ax.bar(x, realwaste_calheta, bottom=base, label="UCI RealWaste + Calheta (CC BY 4.0)", color="#0284C7")
    ax.bar(x, nextech, bottom=base + realwaste_calheta, label="NexTech14 gốc (CC BY-NC 4.0)", color="#D97706")
    ax.bar(x, click, bottom=base + realwaste_calheta + nextech, label="CLICK Trash (Polygon crop / Cảnh rác)", color="#16A34A")

    ax.axhline(3500, color="#DC2626", linestyle="--", linewidth=1.2, label="Ngưỡng tối thiểu mục tiêu (3.500 ảnh/lớp)")
    for i, tot in enumerate(totals):
        ax.text(i, tot + 75, f"{tot:,}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_title("Cơ cấu nguồn gốc dữ liệu Stage 2 (waste_merged_paper_trash_v3 — Tổng 22.750 ảnh)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c.capitalize() for c in CLASSES], fontsize=10)
    ax.set_ylabel("Số lượng ảnh hợp lệ sau khử trùng", fontsize=10)
    ax.set_ylim(0, 5200)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage2_source_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def fig_stage1_vs_stage2_samples() -> None:
    s1_dir = PROJECT_ROOT / "data" / "raw" / "trashnet"
    s2_dir = PROJECT_ROOT / "data" / "raw" / "waste_merged_paper_trash_v3"

    fig, axes = plt.subplots(6, 4, figsize=(11.5, 13.5), dpi=200)
    for row_idx, cls in enumerate(CLASSES):
        s1_imgs = sorted((s1_dir / cls).glob("*"))[:2]
        # Pick diverse Stage 2 images (e.g., from middle/end so we see non-trashnet contexts)
        s2_all = sorted((s2_dir / cls).glob("*"))
        step = max(1, len(s2_all) // 5)
        s2_imgs = [s2_all[min(len(s2_all) - 1, step * 2)], s2_all[min(len(s2_all) - 1, step * 4)]]

        row_files = s1_imgs + s2_imgs
        for col_idx, img_path in enumerate(row_files):
            ax = axes[row_idx, col_idx]
            with Image.open(img_path) as im:
                ax.imshow(im.convert("RGB").resize((256, 256)))
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                titles = [
                    "Stage 1 (TrashNet #1)",
                    "Stage 1 (TrashNet #2)",
                    "Stage 2 (Đa nguồn #1)",
                    "Stage 2 (Đa nguồn #2)",
                ]
                ax.set_title(titles[col_idx], fontsize=10, fontweight="bold", pad=6)
            if col_idx == 0:
                ax.set_ylabel(cls.capitalize(), fontsize=10.5, fontweight="bold", rotation=90, labelpad=8)

    fig.suptitle("Đối chiếu trực quan 6 lớp giữa Stage 1 (TrashNet nền trắng) và Stage 2 (Đa nguồn thực tế)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage1_vs_stage2_samples.png", bbox_inches="tight")
    plt.close(fig)


def fig_augmentation_demo() -> None:
    s2_dir = PROJECT_ROOT / "data" / "raw" / "waste_merged_paper_trash_v3" / "plastic"
    sample_path = sorted(s2_dir.glob("*"))[len(list(s2_dir.glob("*"))) // 2]
    with Image.open(sample_path) as im:
        orig = im.convert("RGB")

    torch.manual_seed(42)
    t_blur = transforms.GaussianBlur(kernel_size=3, sigma=(1.4, 1.4))(orig)
    t_crop = transforms.RandomResizedCrop(256, scale=(0.7, 0.75))(orig)
    t_flip = transforms.RandomHorizontalFlip(p=1.0)(orig)
    t_rot = transforms.RandomRotation((15, 15))(orig)

    train_tf, _ = build_transforms(256)
    t_norm = train_tf(orig)
    # Rescale Z-score tensor to [0,1] for visualization
    t_vis = t_norm.permute(1, 2, 0).numpy()
    t_vis = (t_vis - t_vis.min()) / (t_vis.max() - t_vis.min() + 1e-8)

    items = [
        ("1. Ảnh gốc (RGB)", orig.resize((256, 256))),
        ("2. GaussianBlur (k=3)", t_blur.resize((256, 256))),
        ("3. RandomResizedCrop\nscale=(0.7, 1.0)", t_crop),
        ("4. RandomHorizontalFlip\n(p=0.5)", t_flip.resize((256, 256))),
        ("5. RandomRotation\n(±15°)", t_rot.resize((256, 256))),
        ("6. Tensor Z-score\n(ImageNet Mean/Std)", t_vis),
    ]

    fig, axes = plt.subplots(1, 6, figsize=(15, 3.0), dpi=200)
    for ax, (title, img) in zip(axes, items):
        ax.imshow(img)
        ax.set_title(title, fontsize=9, fontweight="bold")
        ax.axis("off")

    fig.suptitle("Minh họa chuỗi biến đổi tiền xử lý và tăng cường dữ liệu trực tuyến (src/data/dataset.py)", fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "augmentation_pipeline_demo.png", bbox_inches="tight")
    plt.close(fig)


def load_history(run_name: str) -> dict[str, list[float]]:
    hist_path = PROJECT_ROOT / "results" / run_name / "history.csv"
    cols = defaultdict(list)
    with open(hist_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                cols[k].append(float(v))
    return dict(cols)


def fig_stage2_convergence() -> None:
    runs = [
        ("CBAM (Layer 4) — Val 90,71%", "resnet18_finetune_cbam_layer4_stage2_06122026_140203", "#DC2626", "-"),
        ("SMM (Layer 4) — Val 90,36%", "resnet18_finetune_smm_layer4_stage2_07122026_085631", "#2563EB", "-"),
        ("CBAM (Layer 3) — Val 89,89%", "resnet18_finetune_cbam_layer3_stage2_07122026_003556", "#059669", "--"),
    ]
    histories = [(lbl, load_history(r), col, ls) for lbl, r, col, ls in runs]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=220)
    for lbl, h, col, ls in histories:
        ep = np.array(h["epoch"])
        tr_acc = np.array(h["train_accuracy"]) * 100.0
        va_acc = np.array(h["validation_accuracy"]) * 100.0
        va_loss = np.array(h["validation_loss"])
        gap = tr_acc - va_acc

        axes[0, 0].plot(ep, va_acc, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        axes[0, 1].plot(ep, va_loss, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        axes[1, 0].plot(ep, tr_acc, label=lbl, color=col, linestyle=ls, linewidth=1.8)
        axes[1, 1].plot(ep, gap, label=lbl, color=col, linestyle=ls, linewidth=1.8)

    axes[0, 0].set_title("(a) Validation Accuracy theo Epoch (%)", fontsize=10.5, fontweight="bold")
    axes[0, 0].set_ylabel("Validation Accuracy (%)", fontsize=9.5)
    axes[0, 0].set_ylim(68, 93)

    axes[0, 1].set_title("(b) Validation Loss theo Epoch", fontsize=10.5, fontweight="bold")
    axes[0, 1].set_ylabel("Cross-Entropy Loss", fontsize=9.5)
    axes[0, 1].set_ylim(0.35, 1.05)

    axes[1, 0].set_title("(c) Training Accuracy theo Epoch (%)", fontsize=10.5, fontweight="bold")
    axes[1, 0].set_ylabel("Train Accuracy (%)", fontsize=9.5)
    axes[1, 0].set_ylim(68, 101)

    axes[1, 1].set_title("(d) Khoảng cách tổng quát hóa (Train Acc − Val Acc)", fontsize=10.5, fontweight="bold")
    axes[1, 1].set_ylabel("Generalization Gap (điểm %)", fontsize=9.5)
    axes[1, 1].axhline(0, color="#64748B", linestyle=":", linewidth=1.0)

    for ax in axes.flat:
        ax.set_xlabel("Epoch", fontsize=9.5)
        ax.axvline(5, color="#94A3B8", linestyle=":", linewidth=1.1)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.5)

    axes[0, 0].text(6.5, 70.5, "Warm-up\n(5 ep)", fontsize=8, color="#475569")
    fig.suptitle("Động thái hội tụ Stage 2 (22.750 ảnh, 256×256) — SMM (Layer 3): Chờ cập nhật", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage2_convergence.png", bbox_inches="tight")
    plt.close(fig)


def fig_stage2_efficiency() -> None:
    labels = ["CBAM (L4)", "CBAM (L3)", "SMM (L4)\n[085631]", "SMM (L4)\n[044049]", "SMM (L3)\n[Chờ cập nhật]"]
    best_ep = [87, 99, 103, 103, 0]
    total_ep = [127, 139, 143, 143, 0]
    time_min = [214.97, 244.51, 237.25, 244.63, 0]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=220)
    x = np.arange(len(labels))
    w = 0.35

    axes[0].bar(x - w / 2, best_ep, w, label="Epoch đạt đỉnh Val Acc", color="#0284C7")
    axes[0].bar(x + w / 2, total_ep, w, label="Tổng Epoch (Early Stopping)", color="#94A3B8")
    for i in range(4):
        axes[0].text(i - w / 2, best_ep[i] + 2, f"{best_ep[i]}", ha="center", fontsize=8.5, fontweight="bold")
        axes[0].text(i + w / 2, total_ep[i] + 2, f"{total_ep[i]}", ha="center", fontsize=8.5)
    axes[0].text(4, 25, "Chờ\ncập nhật", ha="center", fontsize=9, color="#B45309", fontweight="bold")
    axes[0].set_title("Số Epoch đạt đỉnh và dừng sớm (patience=40)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Epoch", fontsize=9.5)
    axes[0].set_ylim(0, 170)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    colors = ["#DC2626", "#059669", "#2563EB", "#60A5FA", "#E2E8F0"]
    bars = axes[1].bar(x, time_min, color=colors)
    for i in range(4):
        s_ep = time_min[i] * 60 / total_ep[i]
        axes[1].text(i, time_min[i] + 4, f"{time_min[i]:.1f}p\n({s_ep:.0f}s/ep)", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].text(4, 25, "Chờ\ncập nhật", ha="center", fontsize=9, color="#B45309", fontweight="bold")
    axes[1].set_title("Tổng thời gian huấn luyện Stage 2 (phút)", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylabel("Thời gian (phút)", fontsize=9.5)
    axes[1].set_ylim(0, 290)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage2_training_efficiency.png", bbox_inches="tight")
    plt.close(fig)


def fig_stage2_per_class_and_cross_stage(stats: dict) -> None:
    # Exact Test F1-scores from results/*_test_analysis/metrics.json
    cbam_l3_f1 = [91.66, 92.79, 91.74, 88.99, 86.09, 90.31]
    smm_l4_f1 = [91.84, 92.12, 90.39, 88.97, 85.40, 90.55]
    cbam_l4_f1 = [91.18, 92.24, 89.58, 90.41, 85.15, 89.79]

    fig, ax = plt.subplots(figsize=(12.2, 5.2), dpi=220)
    x = np.arange(len(CLASSES))
    w = 0.25

    b1 = ax.bar(x - w, cbam_l3_f1, w, label="CBAM (Layer 3) — Test Acc 90,21%", color="#059669")
    b2 = ax.bar(x, smm_l4_f1, w, label="SMM (Layer 4) — Test Acc 89,86%", color="#2563EB")
    b3 = ax.bar(x + w, cbam_l4_f1, w, label="CBAM (Layer 4) — Test Acc 89,66%", color="#DC2626")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.35, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_title("F1-score từng lớp trên tập Test Stage 2 (N = 3.413) — SMM (Layer 3): Chờ cập nhật", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Cardboard (552)", "Glass (550)", "Metal (557)", "Paper (532)", "Plastic (605)", "Trash (617)"], fontsize=9.5)
    ax.set_ylabel("F1-score (%)", fontsize=10)
    ax.set_ylim(78, 97.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, fontsize=8.8, frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage2_per_class_f1.png", bbox_inches="tight")
    plt.close(fig)

    # Cross-stage comparison (Macro F1 & Trash F1)
    models = ["CBAM (L4)", "CBAM (L3)", "SMM (L4)", "SMM (L3)"]
    s1_macro = [93.64, 92.33, 92.03, 92.87]
    s2_macro = [89.73, 90.26, 89.88, 0.0]  # SMM L3 S2 pending
    s1_trash = [91.76, 83.95, 83.15, 84.34]
    s2_trash = [89.79, 90.31, 90.55, 0.0]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=220)
    xm = np.arange(len(models))
    wm = 0.34
    axes[0].bar(xm - wm / 2, s1_macro, wm, label="Stage 1 (TrashNet Val, N=759)", color="#64748B")
    axes[0].bar(xm[:3] + wm / 2, s2_macro[:3], wm, label="Stage 2 (Merged V3 Test, N=3.413)", color="#0284C7")
    for i in range(4):
        axes[0].text(i - wm / 2, s1_macro[i] + 0.5, f"{s1_macro[i]:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
        if i < 3:
            axes[0].text(i + wm / 2, s2_macro[i] + 0.5, f"{s2_macro[i]:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
        else:
            axes[0].text(i + wm / 2, 76, "Chờ\ncập nhật", ha="center", fontsize=8.5, color="#B45309", fontweight="bold")
    axes[0].set_title("Macro-F1 giữa Stage 1 (nền trắng) & Stage 2 (đa nguồn)", fontsize=10.5, fontweight="bold")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(models, fontsize=9.5)
    axes[0].set_ylim(72, 98)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5, loc="lower left")

    axes[1].bar(xm - wm / 2, s1_trash, wm, label="Stage 1 (Trash Val, N=41)", color="#64748B")
    axes[1].bar(xm[:3] + wm / 2, s2_trash[:3], wm, label="Stage 2 (Trash Test, N=617)", color="#16A34A")
    for i in range(4):
        axes[1].text(i - wm / 2, s1_trash[i] + 0.5, f"{s1_trash[i]:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
        if i < 3:
            axes[1].text(i + wm / 2, s2_trash[i] + 0.5, f"{s2_trash[i]:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
        else:
            axes[1].text(i + wm / 2, 76, "Chờ\ncập nhật", ha="center", fontsize=8.5, color="#B45309", fontweight="bold")
    axes[1].set_title("F1-score lớp Trash: cải thiện mạnh độ ổn định ở Stage 2", fontsize=10.5, fontweight="bold")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(models, fontsize=9.5)
    axes[1].set_ylim(72, 96)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "cross_stage_f1_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_stage2_calibration(stats: dict) -> None:
    models_eval = stats["stage2_eval"]["models"]
    order = [("cbam_l3", "CBAM (L3)", "#059669"), ("cbam_l4", "CBAM (L4)", "#DC2626"), ("smm_l4", "SMM (L4)", "#2563EB")]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=220)

    # Panel 1: Reliability Diagram
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Hiệu chỉnh hoàn hảo")
    for key, lbl, col in order:
        bins = models_eval[key]["calibration"]["bins"]
        confs = [b["conf"] for b in bins if b["count"] >= 5]
        accs = [b["acc"] for b in bins if b["count"] >= 5]
        ece = models_eval[key]["calibration"]["ece"]
        axes[0].plot(confs, accs, marker="o", markersize=4.5, linewidth=1.8, color=col, label=f"{lbl} (ECE={ece:.4f})")
    axes[0].set_title("(a) Reliability Diagram (15 bins, Test N=3.413)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Độ tự tin dự đoán trung bình", fontsize=9.5)
    axes[0].set_ylabel("Độ chính xác thực nghiệm", fontsize=9.5)
    axes[0].set_xlim(0.25, 1.02)
    axes[0].set_ylim(0.25, 1.02)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel 2: ECE & Brier
    x = np.arange(4)
    lbls = ["CBAM\n(L3)", "CBAM\n(L4)", "SMM\n(L4)", "SMM (L3)\n[Chờ CN]"]
    eces = [models_eval[k]["calibration"]["ece"] for k, _, _ in order] + [0.0]
    briers = [models_eval[k]["calibration"]["brier"] for k, _, _ in order] + [0.0]
    w = 0.35
    axes[1].bar(x[:3] - w / 2, eces[:3], w, label="15-bin ECE", color="#0284C7")
    axes[1].bar(x[:3] + w / 2, briers[:3], w, label="Brier Score", color="#F59E0B")
    for i in range(3):
        axes[1].text(i - w / 2, eces[i] + 0.004, f"{eces[i]:.4f}", ha="center", fontsize=8)
        axes[1].text(i + w / 2, briers[i] + 0.004, f"{briers[i]:.4f}", ha="center", fontsize=8)
    axes[1].text(3, 0.05, "Chờ\ncập nhật", ha="center", fontsize=8.5, color="#B45309", fontweight="bold")
    axes[1].set_title("(b) ECE và Brier Score (thấp hơn là tốt hơn)", fontsize=10, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(lbls, fontsize=8.5)
    axes[1].set_ylim(0, 0.22)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)

    # Panel 3: High-confidence errors
    err90 = [models_eval[k]["calibration"]["errors_ge_90"] for k, _, _ in order] + [0]
    err99 = [models_eval[k]["calibration"]["errors_ge_99"] for k, _, _ in order] + [0]
    axes[2].bar(x[:3] - w / 2, err90[:3], w, label="Ca sai Softmax ≥ 90%", color="#F97316")
    axes[2].bar(x[:3] + w / 2, err99[:3], w, label="Ca sai Softmax ≥ 99%", color="#B91C1C")
    for i in range(3):
        axes[2].text(i - w / 2, err90[i] + 3, f"{err90[i]}", ha="center", fontsize=8.5, fontweight="bold")
        axes[2].text(i + w / 2, err99[i] + 3, f"{err99[i]}", ha="center", fontsize=8.5, fontweight="bold")
    axes[2].text(3, 40, "Chờ\ncập nhật", ha="center", fontsize=8.5, color="#B45309", fontweight="bold")
    axes[2].set_title("(c) Số ca dự đoán sai tự tin cao (Test N=3.413)", fontsize=10, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(lbls, fontsize=8.5)
    axes[2].set_ylim(0, 175)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage2_calibration_reliability.png", bbox_inches="tight")
    plt.close(fig)


def fig_cpu_latency(stats: dict) -> None:
    b256 = stats["cpu_benchmark_256"]
    b128 = stats["cpu_benchmark_128"]
    labels = [r["label"].replace("ResNet-18 + ", "").replace("ResNet-18 (Gốc / Fine-tune)", "ResNet-18 gốc") for r in b256]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=220)
    x = np.arange(len(labels))
    w = 0.36

    fwd256 = [r["fwd_p50_ms"] for r in b256]
    cam256 = [r["cam_p50_ms"] for r in b256]
    axes[0].bar(x - w / 2, fwd256, w, label="Forward p50 (ms)", color="#0284C7")
    axes[0].bar(x + w / 2, cam256, w, label="Forward + Grad-CAM p50 (ms)", color="#EA580C")
    for i in range(len(labels)):
        axes[0].text(i - w / 2, fwd256[i] + 0.8, f"{fwd256[i]:.1f}", ha="center", fontsize=7.8)
        axes[0].text(i + w / 2, cam256[i] + 0.8, f"{cam256[i]:.1f}", ha="center", fontsize=7.8)
    axes[0].set_title("(a) Độ trễ suy luận CPU ở đầu vào 256×256 (Stage 1 & Stage 2)", fontsize=10, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5, rotation=15, ha="right")
    axes[0].set_ylabel("Độ trễ trung vị p50 (ms/ảnh)", fontsize=9.5)
    axes[0].set_ylim(0, max(cam256) * 1.22)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5)

    fwd128 = [r["fwd_p50_ms"] for r in b128]
    cam128 = [r["cam_p50_ms"] for r in b128]
    axes[1].bar(x - w / 2, fwd128, w, label="Forward p50 (ms)", color="#0D9488")
    axes[1].bar(x + w / 2, cam128, w, label="Forward + Grad-CAM p50 (ms)", color="#DC2626")
    for i in range(len(labels)):
        axes[1].text(i - w / 2, fwd128[i] + 0.4, f"{fwd128[i]:.1f}", ha="center", fontsize=7.8)
        axes[1].text(i + w / 2, cam128[i] + 0.4, f"{cam128[i]:.1f}", ha="center", fontsize=7.8)
    axes[1].set_title("(b) Độ trễ suy luận CPU ở đầu vào 128×128 (cấu hình mặc định nhẹ)", fontsize=10, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5, rotation=15, ha="right")
    axes[1].set_ylabel("Độ trễ trung vị p50 (ms/ảnh)", fontsize=9.5)
    axes[1].set_ylim(0, max(cam128) * 1.25)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "cpu_latency_comparison.png", bbox_inches="tight")
    plt.close(fig)


def fig_stage2_gradcam_and_cbam_l3() -> None:
    cfg = load_config(stage=2)
    raw_dir = cfg["paths"]["raw_data_dir"]
    splits_dir = cfg["paths"]["splits_dir"]
    test_samples = load_split(splits_dir / "test.txt", raw_dir)
    _, val_tf = build_transforms(256)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("CBAM (L3)", "resnet18_cbam", "models/resnet18_finetune_cbam_layer3_stage2_07122026_003556/resnet18_cbam_best_model.pt"),
        ("CBAM (L4)", "resnet18_cbam", "models/resnet18_finetune_cbam_layer4_stage2_06122026_140203/resnet18_cbam_best_model.pt"),
        ("SMM (L4)", "resnet18_smm", "models/resnet18_finetune_smm_layer4_stage2_07122026_085631/resnet18_smm_best_model.pt"),
    ]

    models = []
    for title, mname, ckpt_rel in specs:
        ckpt = torch.load(PROJECT_ROOT / ckpt_rel, map_location=device, weights_only=True)
        sd = ckpt["model_state_dict"]
        layer = infer_attention_layer(mname, sd)
        m = create_resnet18(mname, num_classes=6, pretrained=False, attention_layer=layer).to(device)
        load_resnet18_state_dict(m, sd)
        m.eval()
        models.append((title, m))

    # Read test_predictions.csv of CBAM (L3) to pick canonical examples
    pred_csv = PROJECT_ROOT / "results" / "resnet18_finetune_cbam_layer3_stage2_07122026_003556_test_analysis" / "test_predictions.csv"
    rows = []
    with open(pred_csv, "r", encoding="utf-8-sig") as f:
        for idx, r in enumerate(csv.DictReader(f)):
            rows.append((idx, r["path"], r["target"], r["prediction"], float(r["confidence"])))

    correct_rows = sorted([r for r in rows if r[2] == r[3]], key=lambda x: x[4], reverse=True)
    # Pick diverse classes for correct
    picked_correct = []
    seen_cls = set()
    for r in correct_rows:
        if r[2] not in seen_cls:
            picked_correct.append(r)
            seen_cls.add(r[2])
        if len(picked_correct) == 2:
            break

    incorrect_rows = sorted([r for r in rows if r[2] != r[3]], key=lambda x: x[4], reverse=True)
    # Pick 2 distinct classes for high-confidence errors
    picked_incorrect = []
    seen_err_cls = set()
    for r in incorrect_rows:
        if r[2] not in seen_err_cls:
            picked_incorrect.append(r)
            seen_err_cls.add(r[2])
        if len(picked_incorrect) == 2:
            break

    used_paths = {r[1] for r in picked_correct + picked_incorrect}
    plastic_confused = sorted(
        [r for r in rows if r[2] == "plastic" and r[3] != "plastic" and r[1] not in used_paths],
        key=lambda x: x[4],
        reverse=True,
    )

    # 1) Save 6-panel Grad-CAM figure for CBAM (L3) on Stage 2 Test
    cbam_l3_model = models[0][1]
    cam_l3 = GradCAM(cbam_l3_model, cbam_l3_model.layer4[-1])
    chosen_6 = [
        ("Đúng #1", picked_correct[0]),
        ("Đúng #2", picked_correct[1]),
        ("Sai tự tin cao #1", picked_incorrect[0]),
        ("Sai tự tin cao #2", picked_incorrect[1]),
        ("Nhầm Plastic #1", plastic_confused[0]),
        ("Nhầm Plastic #2", plastic_confused[1]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6), dpi=200)
    cmap = plt.get_cmap("jet")
    for ax, (tag, rec) in zip(axes.flat, chosen_6):
        img_path = raw_dir / rec[1]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((256, 256))
        x_in = val_tf(rgb).unsqueeze(0).to(device)
        hm = cam_l3.generate(x_in)
        heat_rgb = (cmap(hm)[:, :, :3] * 255).astype(np.uint8)
        overlay = (0.58 * np.asarray(rgb) + 0.42 * heat_rgb).astype(np.uint8)
        ax.imshow(overlay)
        is_ok = rec[2] == rec[3]
        col_title = "#065F46" if is_ok else "#991B1B"
        ax.set_title(
            f"{tag}: Thực={rec[2]} | Dự đoán={rec[3]} ({rec[4]*100:.1f}%)",
            fontsize=9.5,
            fontweight="bold",
            color=col_title,
        )
        ax.axis("off")
    cam_l3.close()
    fig.suptitle("Phân tích Grad-CAM của ResNet-18 + CBAM (Layer 3) trên tập Test Stage 2 (N = 3.413)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage2_gradcam_cbam_l3_test.png", bbox_inches="tight")
    plt.close(fig)

    # 2) Multi-model comparison on 4 Stage 2 Test images (2 correct, 2 distinct hard/incorrect)
    comp_cases = [picked_correct[0], picked_correct[1], picked_incorrect[0], picked_incorrect[1]]
    fig, axes = plt.subplots(4, 4, figsize=(13.2, 13.5), dpi=200)
    for row_i, rec in enumerate(comp_cases):
        img_path = raw_dir / rec[1]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB").resize((256, 256))
        axes[row_i, 0].imshow(rgb)
        axes[row_i, 0].set_title(f"Ảnh gốc ({rec[2]})", fontsize=9.5, fontweight="bold")
        axes[row_i, 0].axis("off")

        x_in = val_tf(rgb).unsqueeze(0).to(device)
        for col_i, (mtitle, m) in enumerate(models, start=1):
            cam = GradCAM(m, m.layer4[-1])
            with torch.no_grad():
                probs = torch.softmax(m(x_in), dim=1)[0].cpu().numpy()
            pred_idx = int(probs.argmax())
            pred_lbl = CLASSES[pred_idx]
            conf = probs[pred_idx] * 100.0
            hm = cam.generate(x_in)
            cam.close()

            heat_rgb = (cmap(hm)[:, :, :3] * 255).astype(np.uint8)
            overlay = (0.58 * np.asarray(rgb) + 0.42 * heat_rgb).astype(np.uint8)
            ax = axes[row_i, col_i]
            ax.imshow(overlay)
            ok = pred_lbl == rec[2]
            ax.set_title(
                f"{mtitle}: {pred_lbl} ({conf:.1f}%)",
                fontsize=9.2,
                fontweight="bold",
                color="#065F46" if ok else "#991B1B",
            )
            ax.axis("off")

    fig.suptitle("Đối chứng Grad-CAM đa mô hình trên tập Test Stage 2 (SMM Layer 3: Chờ cập nhật)", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "stage2_gradcam_multimodel.png", bbox_inches="tight")
    plt.close(fig)


def fig_ecosort_architecture() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=220)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    boxes = [
        (0.4, 2.8, 2.5, 1.7, "#EFF6FF", "#2563EB", "1. Giao diện Client\n(HTML/CSS/JS nhúng)", "Kéo-thả ảnh (≤10MB)\nhoặc Camera WebRTC\n(HTTPS cổng 8443)"),
        (3.4, 2.8, 2.7, 1.7, "#F0FDFA", "#0D9488", "2. Máy chủ Web\n(ThreadingHTTPServer)", "REST API:\nGET /api/health, /api/status\nPOST /api/predict"),
        (6.6, 2.8, 3.0, 1.7, "#FEF3C7", "#D97706", "3. Nạp & Cache Mô hình\n(src/app.py + ResNet-18)", "infer_attention_layer()\nCache RAM theo mtime\nMặc định: CBAM (L4)"),
        (10.1, 2.8, 3.0, 1.7, "#FEF2F2", "#DC2626", "4. Suy luận & Grad-CAM\n(layer4[-1] + Jet Overlay)", "Softmax 6 lớp + Base64\nCảnh báo nếu Conf < 60%\nGợi ý 6 thùng rác chuẩn"),
    ]
    for x, y, w, h, fc, ec, title, desc in boxes:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.38, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + 0.55, desc, ha="center", va="center", fontsize=8.3, color="#334155")

    for x0, x1 in [(3.02, 3.30), (6.22, 6.50), (9.72, 10.00)]:
        ax.annotate("", xy=(x1, 3.65), xytext=(x0, 3.65), arrowprops=dict(arrowstyle="->", lw=2.0, color="#334155"))

    # Bottom bar: 6 bins
    bins_info = [
        ("Cardboard", "Thùng Giấy (Xanh dương)", "#2F6BFF"),
        ("Paper", "Thùng Giấy (Xanh dương)", "#2F6BFF"),
        ("Plastic", "Nhựa & Kim loại (Vàng)", "#D97706"),
        ("Metal", "Nhựa & Kim loại (Vàng)", "#D97706"),
        ("Glass", "Thủy tinh (Xanh ngọc)", "#14A37F"),
        ("Trash", "Sinh hoạt còn lại (Xám)", "#5B6478"),
    ]
    for idx, (cls, bname, col) in enumerate(bins_info):
        bx = 0.4 + idx * 2.15
        rect = patches.FancyBboxPatch((bx, 0.55), 1.95, 1.35, boxstyle="round,pad=0.08,rounding_size=0.14", facecolor="#F8FAFC", edgecolor=col, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(bx + 0.975, 1.55, cls, ha="center", va="center", fontsize=9.2, fontweight="bold", color=col)
        ax.text(bx + 0.975, 1.0, bname, ha="center", va="center", fontsize=7.8, color="#334155")

    ax.annotate("", xy=(6.75, 2.02), xytext=(11.6, 2.68), arrowprops=dict(arrowstyle="->", lw=1.6, color="#64748B", connectionstyle="arc3,rad=0.05"))
    ax.text(6.75, 4.9, "Kiến trúc hệ thống ứng dụng web WasteVision AI (src/app.py — Triển khai cục bộ & Streamlit)", ha="center", va="center", fontsize=12, fontweight="bold", color="#0F172A")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "ecosort_ui_architecture.png", bbox_inches="tight")
    plt.close(fig)


def fig_end_to_end_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(14.0, 5.5), dpi=220)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    ax.text(7.0, 5.15, "Pipeline tổng thể từ đầu đến cuối dự án Phân loại rác thải (Stage 1 & Stage 2)", ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")

    stages = [
        (0.3, 2.7, 2.0, 2.0, "#EFF6FF", "#2563EB", "1. Dữ liệu\n(Stage 1 & 2)", "• S1: TrashNet (2.527)\n• S2: Merged V3 (22.750)\n• Khử trùng pHash/SHA256\n• 6 lớp cân bằng"),
        (2.6, 2.7, 2.0, 2.0, "#F0FDFA", "#0D9488", "2. Chia tập &\nTiền xử lý", "• Stratified seed=2826\n• S1: 70/30 | S2: 70/15/15\n• Blur, Crop(0.7-1.0), Flip\n• Rot(15°), Z-score 256px"),
        (4.9, 2.7, 2.0, 2.0, "#FEF3C7", "#D97706", "3. Kiến trúc\nResNet-18 + Attn", "• Scratch & Fine-tune\n• AttentionBasicBlock\n• SMM, CBAM, ECA, SE\n• Identity Init 2σ(0)=1.0"),
        (7.2, 2.7, 2.0, 2.0, "#FEF2F2", "#DC2626", "4. Huấn luyện\nSGD & Warm-up", "• 5 ep warm-up head+attn\n• Fine-tune toàn mạng\n• ReduceLROnPlateau\n• EarlyStop (patience=40)"),
        (9.5, 2.7, 2.0, 2.0, "#F5F3FF", "#7C3AED", "5. Đánh giá &\nGiải thích XAI", "• Val/Test Accuracy & F1\n• Confusion Matrix\n• 15-bin ECE & McNemar\n• Grad-CAM (layer4[-1])"),
        (11.8, 2.7, 1.9, 2.0, "#ECFDF5", "#059669", "6. Triển khai\nWasteVision AI", "• 1-file Web (src/app.py)\n• HTTP / Streamlit / HTTPS\n• Cache model & Grad-CAM\n• Gợi ý 6 thùng rác"),
    ]
    for x, y, w, h, fc, ec, title, desc in stages:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.35, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#0F172A")
        ax.text(x + 0.1, y + 0.72, desc, ha="left", va="center", fontsize=7.8, color="#334155")

    for i in range(5):
        x0 = stages[i][0] + stages[i][2] + 0.08
        x1 = stages[i + 1][0] - 0.08
        ax.annotate("", xy=(x1, 3.7), xytext=(x0, 3.7), arrowprops=dict(arrowstyle="->", lw=1.8, color="#334155"))

    # Bottom summary bar
    summary = patches.FancyBboxPatch((0.3, 0.45), 13.4, 1.7, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.3)
    ax.add_patch(summary)
    ax.text(7.0, 1.82, "Kết quả nổi bật đạt được qua hai giai đoạn thực nghiệm", ha="center", va="center", fontsize=10, fontweight="bold", color="#0F172A")
    ax.text(3.5, 1.05, "• Stage 1 (TrashNet, Val N=759):\n  SMM (L3) đạt 94,07% Acc | CBAM (L4) đạt 93,94% Acc,\n  Macro-F1 cao nhất 0,9364, Trash Recall 95,12%, ECE 0,0339", ha="center", va="center", fontsize=8.5, color="#1E293B")
    ax.text(10.3, 1.05, "• Stage 2 (Merged V3, Test N=3.413):\n  CBAM (L3) đạt 90,21% Test Acc (F1 0,9026) | SMM (L4) đạt 89,86%\n  CBAM (L4) đạt 90,71% Val / 89,66% Test | SMM (L3): Chờ cập nhật", ha="center", va="center", fontsize=8.5, color="#1E293B")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "end_to_end_pipeline.png", bbox_inches="tight")
    plt.close(fig)


def fig_gradcam_pipeline_diagram() -> None:
    fig, ax = plt.subplots(figsize=(13.5, 4.0), dpi=220)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    ax.text(6.75, 3.65, "Quy trình 5 bước tính bản đồ giải thích Grad-CAM tại layer4[-1] (đầu vào 256×256 → lưới 8×8×512)", ha="center", va="center", fontsize=11, fontweight="bold", color="#0F172A")

    steps = [
        (0.3, 0.7, 2.2, 2.3, "#EFF6FF", "#2563EB", "Bước 1: Truyền xuôi", "Đưa ảnh X (3×256×256)\nqua ResNet-18 + Attention.\nForward Hook lưu bản đồ\nkích hoạt A (512×8×8)\nvà tính logit thô y^c."),
        (2.9, 0.7, 2.2, 2.3, "#F0FDFA", "#0D9488", "Bước 2: Truyền ngược", "Tính đạo hàm riêng của\nlogit mục tiêu y^c theo\ntừng phần tử A^k_{i,j}.\nBackward Hook lưu tensor\ngradient (512×8×8)."),
        (5.5, 0.7, 2.3, 2.3, "#FEF3C7", "#D97706", "Bước 3: Trọng số kênh", "Global Avg Pooling trên\nkhông gian (u×v = 8×8):\nα_k^c = (1/64) Σ ∂y^c/∂A^k\nThu được 512 trọng số\ntầm quan trọng vô hướng."),
        (8.2, 0.7, 2.3, 2.3, "#FEF2F2", "#DC2626", "Bước 4: Tổ hợp & ReLU", "Tính tổng có trọng số:\nL^c = ReLU(Σ α_k^c A^k)\nLoại bỏ đóng góp âm,\ngiữ lại vùng tăng cường\nxác suất lớp mục tiêu c."),
        (10.9, 0.7, 2.3, 2.3, "#ECFDF5", "#059669", "Bước 5: Nội suy & Phủ", "Nội suy song tuyến\n8×8 → 256×256;\nchuẩn hóa Min-Max [0,1]\nvà phủ colormap Jet lên\nảnh gốc trong WasteVision AI."),
    ]
    for x, y, w, h, fc, ec, title, desc in steps:
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1,rounding_size=0.15", facecolor=fc, edgecolor=ec, linewidth=1.7)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + 0.95, desc, ha="center", va="center", fontsize=8.0, color="#334155")

    for i in range(4):
        x0 = steps[i][0] + steps[i][2] + 0.08
        x1 = steps[i + 1][0] - 0.08
        ax.annotate("", xy=(x1, 1.85), xytext=(x0, 1.85), arrowprops=dict(arrowstyle="->", lw=1.8, color="#334155"))

    plt.tight_layout()
    plt.savefig(OUT_DIR / "gradcam_pipeline_diagram.png", bbox_inches="tight")
    plt.close(fig)


def main():
    stats_path = Path(__file__).resolve().parent / "computed_stage2_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    print("Generating figures in", OUT_DIR)
    fig_dataset_distribution(stats)
    fig_stage2_source_breakdown()
    fig_stage1_vs_stage2_samples()
    fig_augmentation_demo()
    fig_stage2_convergence()
    fig_stage2_efficiency()
    fig_stage2_per_class_and_cross_stage(stats)
    fig_stage2_calibration(stats)
    fig_cpu_latency(stats)
    fig_stage2_gradcam_and_cbam_l3()
    fig_ecosort_architecture()
    fig_end_to_end_pipeline()
    fig_gradcam_pipeline_diagram()
    print("All Stage 2 figures generated successfully.")


if __name__ == "__main__":
    main()
