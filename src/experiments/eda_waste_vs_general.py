"""H7 EDA: Quantitative comparison of visual/physical image characteristics
between Waste datasets (TrashNet Stage 1, Stage 2 V3 by source) and General images (Imagenette-6).
Outputs summary CSV, JSON (KS tests), and publication-quality figures.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.experiments.common import (
    CLASSES,
    EXP_RESULTS_DIR,
    IMAGENETTE_6_MAP,
    IMAGENETTE_ROOT,
    MANIFEST_V3_PATH,
    PALETTE,
    PROJECT_ROOT,
    save_json_clean,
    setup_matplotlib_style,
)


def compute_image_features(img_path: Path, size: int = 256) -> dict[str, float] | None:
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return None
    bgr = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    # 1. Specular highlight ratio (bright & desaturated -> glare/reflection)
    sat = hsv[:, :, 1] / 255.0
    val = hsv[:, :, 2] / 255.0
    specular_ratio = float(np.mean((val > 0.90) & (sat < 0.20)))

    # 2. Hasler-Süsstrunk colorfulness
    rg = rgb[:, :, 0] - rgb[:, :, 1]
    yb = 0.5 * (rgb[:, :, 0] + rgb[:, :, 1]) - rgb[:, :, 2]
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    # 3. Edge density (Canny) & High-frequency texture (Laplacian variance)
    gray_u8 = (gray * 255).astype(np.uint8)
    edges = cv2.Canny(gray_u8, 80, 180)
    edge_density = float(np.mean(edges > 0))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())

    # 4. FFT High-frequency energy ratio (outside central radius = 15% of size)
    fft = np.fft.fftshift(np.fft.fft2(gray - gray.mean()))
    mag2 = (np.abs(fft) ** 2).astype(np.float64)
    yy, xx = np.ogrid[:size, :size]
    cy, cx = size / 2.0, size / 2.0
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    hf_mask = r2 >= (0.15 * size) ** 2
    hf_energy_ratio = float(mag2[hf_mask].sum() / (mag2.sum() + 1e-12))

    # 5. Border uniformity (low std at 12% outer border -> uniform studio/landfill background)
    b = int(size * 0.12)
    border_mask = np.ones((size, size), dtype=bool)
    border_mask[b : size - b, b : size - b] = False
    border_rgb_std = float(rgb[border_mask].std(axis=0).mean())
    center_rgb_std = float(rgb[~border_mask].std(axis=0).mean())
    bg_fg_std_ratio = float(border_rgb_std / (center_rgb_std + 1e-6))

    # 6. Top-vs-Bottom asymmetry (gravity/orientation cue: sky above vs ground below in general images)
    top_rgb = rgb[: size // 3].mean(axis=(0, 1))
    bot_rgb = rgb[2 * size // 3 :].mean(axis=(0, 1))
    top_bot_color_diff = float(np.linalg.norm(top_rgb - bot_rgb))
    top_bot_lum_diff = float(gray[: size // 3].mean() - gray[2 * size // 3 :].mean())

    return {
        "specular_ratio": specular_ratio,
        "mean_saturation": float(sat.mean()),
        "colorfulness": colorfulness,
        "edge_density": edge_density,
        "laplacian_var": lap_var,
        "hf_energy_ratio": hf_energy_ratio,
        "border_rgb_std": border_rgb_std,
        "bg_fg_std_ratio": bg_fg_std_ratio,
        "top_bot_color_diff": top_bot_color_diff,
        "top_bot_lum_diff": top_bot_lum_diff,
    }


def main() -> None:
    rng = random.Random(2826)
    out_dir = EXP_RESULTS_DIR / "eda_waste_vs_general"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_matplotlib_style()

    groups: dict[str, list[Path]] = {}

    # 1. TrashNet Stage 1 (balanced 137 or up to 160/class -> ~900 images)
    tn_paths = []
    for c in CLASSES:
        c_dir = PROJECT_ROOT / "data" / "raw" / "trashnet" / c
        files = sorted(c_dir.glob("*"))
        rng.shuffle(files)
        tn_paths.extend(files[:150])
    groups["TrashNet (S1)"] = tn_paths

    # 2. Stage 2 V3 (stratified by class and by key sources)
    manifest_rows = list(csv.DictReader(open(MANIFEST_V3_PATH, encoding="utf-8-sig")))
    v3_root = PROJECT_ROOT / "data" / "raw" / "waste_merged_paper_trash_v3"
    by_class: dict[str, list[Path]] = {c: [] for c in CLASSES}
    by_src: dict[str, list[Path]] = {}
    for r in manifest_rows:
        p = v3_root / r["filename"]
        by_class[r["label"]].append(p)
        by_src.setdefault(r["source_dataset"], []).append(p)

    v3_sample = []
    for c in CLASSES:
        arr = list(by_class[c])
        rng.shuffle(arr)
        v3_sample.extend(arr[:150])
    groups["Waste V3 (All)"] = v3_sample

    for src_name, label in [
        ("realwaste_uci", "V3: realwaste_uci"),
        ("household_garbage", "V3: household_garbage"),
        ("tricascade", "V3: tricascade"),
        ("garbage_dataset", "V3: garbage_dataset"),
        ("click_trash_mendeley", "V3: click_trash"),
    ]:
        arr = list(by_src.get(src_name, []))
        rng.shuffle(arr)
        groups[label] = arr[:500]

    # 3. General images (Imagenette-6 train)
    gen_paths = []
    for wnid in IMAGENETTE_6_MAP:
        d = IMAGENETTE_ROOT / "train" / wnid
        files = sorted(d.glob("*"))
        rng.shuffle(files)
        gen_paths.extend(files[:150])
    groups["Imagenette-6 (General)"] = gen_paths

    records = []
    for gname, paths in groups.items():
        print(f"Extracting features for {gname} ({len(paths)} imgs)...", flush=True)
        for p in paths:
            feats = compute_image_features(p, size=256)
            if feats is not None:
                feats["group"] = gname
                records.append(feats)

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "image_features_raw.csv", index=False)

    feature_cols = [
        "specular_ratio",
        "mean_saturation",
        "colorfulness",
        "edge_density",
        "laplacian_var",
        "hf_energy_ratio",
        "border_rgb_std",
        "bg_fg_std_ratio",
        "top_bot_color_diff",
        "top_bot_lum_diff",
    ]
    summary = df.groupby("group")[feature_cols].agg(["mean", "median", "std"])
    summary.to_csv(out_dir / "image_features_summary.csv")

    # KS tests: Waste V3 (All) vs Imagenette-6, and TrashNet vs Imagenette-6
    ks_results = {}
    for w_group in ["TrashNet (S1)", "Waste V3 (All)", "V3: realwaste_uci", "V3: household_garbage"]:
        ks_results[w_group] = {}
        df_w = df[df["group"] == w_group]
        df_g = df[df["group"] == "Imagenette-6 (General)"]
        for col in feature_cols:
            stat, pval = ks_2samp(df_w[col].values, df_g[col].values)
            ks_results[w_group][col] = {
                "waste_mean": float(df_w[col].mean()),
                "waste_median": float(df_w[col].median()),
                "general_mean": float(df_g[col].mean()),
                "general_median": float(df_g[col].median()),
                "ks_stat": float(stat),
                "p_value": float(pval),
            }
    save_json_clean(ks_results, out_dir / "ks_tests_vs_general.json")

    # Figure 1: Main Waste vs General physical feature distributions (6 key metrics)
    plot_groups = ["TrashNet (S1)", "Waste V3 (All)", "Imagenette-6 (General)"]
    plot_colors = [PALETTE["gold"], PALETTE["green"], PALETTE["blue"]]
    key_metrics = [
        ("specular_ratio", "Specular Highlight Ratio\n(Lóa sáng / phản xạ gương)"),
        ("colorfulness", "Colorfulness (Hasler-Süsstrunk)\n(Độ đa sắc màu sắc)"),
        ("hf_energy_ratio", "FFT High-Frequency Energy Ratio\n(Năng lượng tần số cao / kết cấu vi mô)"),
        ("edge_density", "Canny Edge Density\n(Mật độ biên cạnh)"),
        ("bg_fg_std_ratio", "Border / Center RGB Std Ratio\n(Tỷ lệ biến thiên nền / vật thể)"),
        ("top_bot_color_diff", "Top vs Bottom RGB Distance\n(Dấu hiệu trọng lực trời-đất)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6))
    for ax, (col, title) in zip(axes.flat, key_metrics):
        data = [df[df["group"] == g][col].values for g in plot_groups]
        # Clip extreme 99th percentile only for visual clarity on boxplots
        hi = np.percentile(np.concatenate(data), 99)
        bp = ax.boxplot(
            data,
            tick_labels=["TrashNet\n(S1)", "Waste V3\n(S2)", "Imagenette-6\n(General)"],
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#111827", linewidth=1.6),
        )
        for patch, color in zip(bp["boxes"], plot_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
        ax.set_title(title)
        # Add mean markers
        for i, d in enumerate(data, start=1):
            ax.scatter(i, np.mean(d), color="#DC2626", zorder=4, s=28, marker="D", label="Mean" if i == 1 else "")
        ax.set_ylim(bottom=0, top=max(hi * 1.12, max(np.mean(d) for d in data) * 1.25))
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(
        "EDA H7: So sánh đặc trưng vật lý ảnh — Miền Rác (TrashNet / Waste V3) vs Ảnh Tổng quát (Imagenette-6)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "eda_waste_vs_general_features.png")
    plt.close(fig)

    # Figure 2: Background & Color signature across Stage 2 sources (explaining 2.34% vs 12.79% error!)
    src_groups = [
        "V3: realwaste_uci",
        "V3: click_trash",
        "V3: garbage_dataset",
        "V3: tricascade",
        "V3: household_garbage",
        "Imagenette-6 (General)",
    ]
    short_labels = ["RealWaste\n(2.34% err)", "CLICK\n(3.33% err)", "GarbageDS\n(7.81% err)", "TriCascade\n(11.33% err)", "Household\n(12.79% err)", "Imagenette-6\n(General)"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    for ax, (col, title) in zip(
        axes,
        [
            ("border_rgb_std", "Độ biến thiên viền nền (Border RGB Std)\n(thấp = nền đồng nhất dễ học shortcut)"),
            ("bg_fg_std_ratio", "Tỷ lệ Std Viền / Tâm (Bg / Fg Ratio)"),
            ("specular_ratio", "Tỷ lệ vùng lóa sáng (Specular Highlight)"),
        ],
    ):
        means = [df[df["group"] == g][col].mean() for g in src_groups]
        stds = [df[df["group"] == g][col].std() / np.sqrt(max(1, (df["group"] == g).sum())) for g in src_groups]
        colors = [PALETTE["teal"], PALETTE["teal"], PALETTE["gold"], PALETTE["red"], PALETTE["red"], PALETTE["blue"]]
        ax.bar(range(len(src_groups)), means, yerr=stds, color=colors, alpha=0.85, capsize=3)
        ax.set_xticks(range(len(src_groups)))
        ax.set_xticklabels(short_labels, fontsize=7.6, rotation=24, ha="right")
        ax.set_title(title, fontsize=10.5)
    fig.suptitle(
        "Chữ ký phông nền & quang học giữa các nguồn trong Stage 2 V3 (kèm tỷ lệ lỗi Test CBAM L3)",
        fontsize=12.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout(w_pad=2.2)
    fig.savefig(out_dir / "eda_stage2_source_signatures.png")
    plt.close(fig)

    print("Saved EDA results to:", out_dir)
    for col in ["specular_ratio", "colorfulness", "hf_energy_ratio", "edge_density", "bg_fg_std_ratio", "top_bot_color_diff"]:
        s = ks_results["Waste V3 (All)"][col]
        print(f"  {col:20s} | V3 mean={s['waste_mean']:.4f} | Gen mean={s['general_mean']:.4f} | KS={s['ks_stat']:.3f} (p={s['p_value']:.2e})")


if __name__ == "__main__":
    main()
