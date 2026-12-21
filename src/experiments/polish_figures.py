"""Polish paired ablation figures and rebuild G7 Grad-CAM panel using ONLY
genuinely uniform white-border TrashNet images (no full-frame cardboard GrabCut artifacts).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.dataset import build_transforms
from src.experiments.common import (
    CLASSES,
    CONFUSING_DIR,
    EXP_RESULTS_DIR,
    LOCAL_STAGE2_RUNS,
    PALETTE,
    get_device,
    load_stage_checkpoint,
    setup_matplotlib_style,
)
from src.explainability.gradcam import GradCAM


def polish_paired_plots() -> None:
    setup_matplotlib_style()
    out_dir = EXP_RESULTS_DIR / "paired_ablations"
    existing = json.loads((out_dir / "paired_ablation_results.json").read_text(encoding="utf-8"))
    df = pd.read_csv(out_dir / "paired_ablation_summary.csv")
    base_w = existing["BASE"]["waste"]["best_val_acc"] * 100.0
    base_g = existing["BASE"]["general"]["best_val_acc"] * 100.0

    # 1. Diverging chart with extra x-margin so labels never hug spines
    plot_df = df[(df["exp_id"] != "BASE") & (df["exp_id"] != "H5_bg_only_train") & (df["exp_id"] != "H5_fg_only_train")].copy()
    plot_df = plot_df.iloc[::-1]
    y = np.arange(len(plot_df))
    h = 0.36
    fig, ax = plt.subplots(figsize=(12.2, 8.2))
    ax.barh(y + h / 2, plot_df["delta_waste"], h, color=PALETTE["green"], alpha=0.88, label="Δ Accuracy — Ảnh Rác (TrashNet)")
    ax.barh(y - h / 2, plot_df["delta_general"], h, color=PALETTE["blue"], alpha=0.82, label="Δ Accuracy — Ảnh Tổng quát (Imagenette-6)")
    ax.axvline(0, color="#111827", linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"], fontsize=8.8)
    ax.set_xlim(-3.95, 3.95)
    ax.set_xlabel("Thay đổi Validation Accuracy so với BASE (điểm %)")
    ax.legend(loc="lower left", fontsize=9, framealpha=0.95)
    for i, (_, r) in enumerate(plot_df.iterrows()):
        vw, vg = r["delta_waste"], r["delta_general"]
        ax.text(vw + (0.09 if vw >= 0 else -0.09), i + h / 2, f"{vw:+.2f}", va="center", ha="left" if vw >= 0 else "right", fontsize=7.4, color=PALETTE["dark"], fontweight="bold")
        ax.text(vg + (0.09 if vg >= 0 else -0.09), i - h / 2, f"{vg:+.2f}", va="center", ha="left" if vg >= 0 else "right", fontsize=7.4, color=PALETTE["blue"])
    ax.set_title(
        f"Thực nghiệm Đối chứng Hai Miền (BASE: Rác={base_w:.2f}% | Tổng quát={base_g:.2f}%)\n"
        "Đặc điểm phù hợp Ảnh Rác nhưng KHÔNG phù hợp Ảnh Tổng quát",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_dir / "paired_delta_waste_vs_general.png")
    plt.close(fig)

    # 2. H1 & H5 deep dive with legend headroom above bars
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    h5_labels = ["Full Image\n(BASE)", "Foreground-only\n(Che nền viền)", "Background-only\n(Che vật thể tâm)"]
    h5_w = [existing["BASE"]["waste"]["best_val_acc"] * 100, existing["H5_fg_only_train"]["waste"]["best_val_acc"] * 100, existing["H5_bg_only_train"]["waste"]["best_val_acc"] * 100]
    h5_g = [existing["BASE"]["general"]["best_val_acc"] * 100, existing["H5_fg_only_train"]["general"]["best_val_acc"] * 100, existing["H5_bg_only_train"]["general"]["best_val_acc"] * 100]
    xh = np.arange(3)
    axes[0].bar(xh - 0.18, h5_w, 0.34, color=PALETTE["green"], alpha=0.88, label="Ảnh Rác (TrashNet)")
    axes[0].bar(xh + 0.18, h5_g, 0.34, color=PALETTE["blue"], alpha=0.82, label="Ảnh Tổng quát (Imagenette-6)")
    axes[0].axhline(16.67, color=PALETTE["red"], linestyle="--", linewidth=1.1, label="Ngẫu nhiên (16.7%)")
    for i in range(3):
        axes[0].text(xh[i] - 0.18, h5_w[i] + 1.5, f"{h5_w[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(xh[i] + 0.18, h5_g[i] + 1.5, f"{h5_g[i]:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(xh)
    axes[0].set_xticklabels(h5_labels, fontsize=8.5)
    axes[0].set_ylabel("Validation Accuracy (%)")
    axes[0].set_ylim(0, 128)
    axes[0].set_title("H5: Thông tin Vật thể vs Phông nền\n(Background Shortcut Audit)", fontsize=10.5)
    axes[0].legend(fontsize=7.8, loc="upper right", ncol=2, framealpha=0.95)

    b_w_up = existing["BASE"]["waste"]["best_val_acc"] * 100
    b_w_vf = existing["BASE"]["waste"].get("val_vflip_acc", 0) * 100
    b_g_up = existing["BASE"]["general"]["best_val_acc"] * 100
    b_g_vf = existing["BASE"]["general"].get("val_vflip_acc", 0) * 100
    r90_w_vf = existing["H1_rot90"]["waste"].get("val_vflip_acc", 0) * 100
    r90_g_vf = existing["H1_rot90"]["general"].get("val_vflip_acc", 0) * 100
    xl = ["BASE\n(Ảnh xuôi)", "BASE\n(Lật dọc VFlip)", "Train+VFlip+Rot90\n(Lật dọc VFlip)"]
    axes[1].bar(xh - 0.18, [b_w_up, b_w_vf, r90_w_vf], 0.34, color=PALETTE["green"], alpha=0.88, label="Ảnh Rác (TrashNet)")
    axes[1].bar(xh + 0.18, [b_g_up, b_g_vf, r90_g_vf], 0.34, color=PALETTE["blue"], alpha=0.82, label="Ảnh Tổng quát (Imagenette-6)")
    for i, (vw, vg) in enumerate([(b_w_up, b_g_up), (b_w_vf, b_g_vf), (r90_w_vf, r90_g_vf)]):
        axes[1].text(xh[i] - 0.18, vw + 1.5, f"{vw:.1f}%", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(xh[i] + 0.18, vg + 1.5, f"{vg:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_xticks(xh)
    axes[1].set_xticklabels(xl, fontsize=8.5)
    axes[1].set_ylim(0, 124)
    axes[1].set_title("H1: Tính bất biến lật dọc (Gravity Sensitivity)\nZero-shot VFlip vs Train+VFlip+Rot90", fontsize=10.5)
    axes[1].legend(fontsize=8, loc="upper right", ncol=2, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_dir / "paired_h1_h5_deep_dive.png")
    plt.close(fig)
    print("Polished paired_delta_waste_vs_general.png & paired_h1_h5_deep_dive.png")


def rebuild_clean_g7_panel() -> None:
    setup_matplotlib_style()
    device = get_device()
    cc_dir = EXP_RESULTS_DIR / "confusing_and_calibration"
    manifest = list(csv.DictReader(open(CONFUSING_DIR / "manifest_confusing.csv", encoding="utf-8-sig")))
    orig_rows = [r for r in manifest if r["group"] == "G7_bg_orig_white"]
    swap_rows = [r for r in manifest if r["group"] == "G7_counterfactual_bg_swap"]

    m_cam, _ = load_stage_checkpoint(LOCAL_STAGE2_RUNS[0]["checkpoint"], LOCAL_STAGE2_RUNS[0]["model_name"], device=device)
    gcam = GradCAM(m_cam, m_cam.layer4[-1])
    _, val_tf = build_transforms(256)

    # Filter strictly to uniform white-border recyclables (metal/glass/plastic/paper, border std < 18)
    clean_pairs = []
    for ro, rs in zip(orig_rows, swap_rows):
        if ro["primary_label"] not in ("metal", "glass", "plastic", "paper"):
            continue
        op = CONFUSING_DIR / ro["rel_path"]
        arr = cv2.imread(str(op))
        border = np.concatenate([arr[:10, :].reshape(-1, 3), arr[-10:, :].reshape(-1, 3), arr[:, :10].reshape(-1, 3), arr[:, -10:].reshape(-1, 3)], axis=0)
        if border.std(axis=0).mean() < 18.0:
            clean_pairs.append((ro, rs))
    print(f"Found {len(clean_pairs)} clean uniform-border recyclable G7 pairs")

    # Compute exact accuracy drop on those clean pairs
    flips = []
    kept = []
    orig_ok = swap_ok = 0
    for ro, rs in clean_pairs:
        gt = CLASSES.index(ro["primary_label"])
        with Image.open(CONFUSING_DIR / ro["rel_path"]) as io_im, Image.open(CONFUSING_DIR / rs["rel_path"]) as is_im:
            xo = val_tf(io_im.convert("RGB")).unsqueeze(0).to(device)
            xs = val_tf(is_im.convert("RGB")).unsqueeze(0).to(device)
            with torch.inference_mode():
                po = torch.softmax(m_cam(xo), dim=1)[0]
                ps = torch.softmax(m_cam(xs), dim=1)[0]
            if int(po.argmax()) == gt:
                orig_ok += 1
            if int(ps.argmax()) == gt:
                swap_ok += 1
            cam_o = gcam.generate(xo, class_idx=int(po.argmax()))
            cam_s = gcam.generate(xs, class_idx=int(ps.argmax()))
            a, b = cam_o.flatten(), cam_s.flatten()
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            item = (io_im.convert("RGB"), is_im.convert("RGB"), cam_o, cam_s, ro["primary_label"], CLASSES[int(po.argmax())], float(po.max()), CLASSES[int(ps.argmax())], float(ps.max()), cos)
            if int(po.argmax()) == gt and int(ps.argmax()) != gt:
                flips.append(item)
            elif int(po.argmax()) == gt and int(ps.argmax()) == gt:
                kept.append(item)
    gcam.close()
    print(f"Clean-border recyclable subset (N={len(clean_pairs)}): Orig={orig_ok}/{len(clean_pairs)} ({100*orig_ok/max(1,len(clean_pairs)):.1f}%) -> Swap={swap_ok}/{len(clean_pairs)} ({100*swap_ok/max(1,len(clean_pairs)):.1f}%) | Flips={len(flips)}")

    rows_to_plot = (flips[:3] + kept[:2])[:5]
    if rows_to_plot:
        n_r = len(rows_to_plot)
        fig, axes = plt.subplots(n_r, 4, figsize=(11.6, 2.75 * n_r))
        if n_r == 1:
            axes = axes[None, :]
        for r_idx, (io_im, is_im, cam_o, cam_s, gt, po_c, po_p, ps_c, ps_p, cos) in enumerate(rows_to_plot):
            axes[r_idx, 0].imshow(io_im)
            axes[r_idx, 0].set_title(f"Gốc nền sáng ({gt})", fontsize=9)
            axes[r_idx, 1].imshow(io_im); axes[r_idx, 1].imshow(cam_o, cmap="jet", alpha=0.45)
            axes[r_idx, 1].set_title(f"Pred: {po_c} ({po_p:.0%})", fontsize=9, color=PALETTE["green"] if po_c == gt else PALETTE["red"])
            axes[r_idx, 2].imshow(is_im)
            axes[r_idx, 2].set_title("Đổi nền bãi rác/ngoài trời", fontsize=9)
            axes[r_idx, 3].imshow(is_im); axes[r_idx, 3].imshow(cam_s, cmap="jet", alpha=0.45)
            axes[r_idx, 3].set_title(f"Pred: {ps_c} ({ps_p:.0%}) | cos={cos:.2f}", fontsize=9, color=PALETTE["green"] if ps_c == gt else PALETTE["red"])
            for c_idx in range(4):
                axes[r_idx, c_idx].axis("off")
        fig.suptitle("Chẩn đoán Grad-CAM khi Hoán đổi Phông nền Sạch (CBAM L3 — vật thể nền đồng nhất)", fontsize=12, fontweight="bold", y=1.01)
        fig.tight_layout()
        fig.savefig(cc_dir / "gradcam_g7_bg_swap_panel_clean.png")
        plt.close(fig)
        print("Saved clean G7 panel: gradcam_g7_bg_swap_panel_clean.png")


if __name__ == "__main__":
    polish_paired_plots()
    rebuild_clean_g7_panel()
