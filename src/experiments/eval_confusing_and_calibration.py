"""Comprehensive zero-train evaluation on:
1. Temperature Scaling (fitted on Stage 2 Val) -> Clean Test & confusing_waste_v1
2. All 8 confusing groups (Top-1, Top-2, ΔAcc, flip-to-trash on G7 bg swap, G8 OOD AUROC & 60% alert)
3. Continuous Robustness Curves (Rotation, Desaturation, Blur, Crop, Specular Glare)
4. Quantitative Grad-CAM (Insertion/Deletion AUC + G7 Counterfactual Heatmap shift + visual panels)
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.dataset import ImagePathDataset, build_transforms, load_split
from src.experiments.common import (
    CLASSES,
    CONFUSING_DIR,
    EXP_RESULTS_DIR,
    LOCAL_STAGE2_RUNS,
    PALETTE,
    PROJECT_ROOT,
    compute_calibration_metrics,
    compute_ood_metrics,
    fit_temperature,
    get_device,
    load_stage_checkpoint,
    save_json_clean,
    setup_matplotlib_style,
    softmax_np,
)
from src.explainability.gradcam import GradCAM


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_logits(
    model: torch.nn.Module,
    samples: list[tuple[Path, int]],
    tf,
    device: torch.device,
    batch_size: int = 96,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ImagePathDataset(samples, tf), batch_size=batch_size, shuffle=False, num_workers=0)
    logits_all = []
    targets_all = []
    with torch.inference_mode():
        for imgs, lbls in loader:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out = model(imgs.to(device))
            logits_all.append(out.float().cpu().numpy())
            targets_all.extend(lbls.numpy().tolist())
    return np.concatenate(logits_all, axis=0), np.array(targets_all, dtype=np.int64)


def run_insertion_deletion(
    model: torch.nn.Module,
    gradcam: GradCAM,
    img_pil: Image.Image,
    target_cls: int,
    device: torch.device,
    val_tf,
    steps: int = 16,
) -> tuple[float, float, np.ndarray]:
    """Compute Insertion AUC (higher=better) & Deletion AUC (lower=better) for Grad-CAM."""
    img_resized = img_pil.convert("RGB").resize((256, 256))
    x = val_tf(img_resized).unsqueeze(0).to(device)
    cam = gradcam.generate(x, class_idx=target_cls)

    # Blurred baseline image (standard RISE/Petsiuk metric)
    blurred_pil = img_resized.filter(ImageFilter.GaussianBlur(radius=11))
    x_blur = val_tf(blurred_pil).unsqueeze(0).to(device)

    order = np.argsort(cam.flatten())[::-1].copy()  # most important pixels first
    total_px = order.size
    fracs = np.linspace(0.0, 1.0, steps + 1)

    ins_scores = []
    del_scores = []
    flat_orig = x.view(1, 3, -1)
    flat_blur = x_blur.view(1, 3, -1)

    with torch.inference_mode():
        for f in fracs:
            k = int(f * total_px)
            idx = torch.tensor(order[:k], dtype=torch.long, device=device)

            # Insertion: start from blur, reveal top-k important pixels
            ins = flat_blur.clone()
            if k > 0:
                ins[:, :, idx] = flat_orig[:, :, idx]
            p_ins = torch.softmax(model(ins.view(1, 3, 256, 256)), dim=1)[0, target_cls].item()
            ins_scores.append(p_ins)

            # Deletion: start from orig, blur top-k important pixels
            dl = flat_orig.clone()
            if k > 0:
                dl[:, :, idx] = flat_blur[:, :, idx]
            p_del = torch.softmax(model(dl.view(1, 3, 256, 256)), dim=1)[0, target_cls].item()
            del_scores.append(p_del)

    ins_auc = float(np.trapezoid(ins_scores, fracs))
    del_auc = float(np.trapezoid(del_scores, fracs))
    return ins_auc, del_auc, cam


def evaluate_robustness_curves(
    models: dict[str, torch.nn.Module],
    base_samples: list[tuple[Path, int]],
    device: torch.device,
    out_dir: Path,
) -> dict:
    """Zero-train robustness curves across 5 domain-relevant perturbations."""
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def apply_and_eval(tf_fn) -> dict[str, float]:
        accs = {}
        # Pre-transform PIL images once for all models
        tensors = []
        targets = []
        for p, lbl in base_samples:
            with Image.open(p) as im:
                im_r = im.convert("RGB").resize((256, 256))
                tensors.append(norm(tf_fn(im_r)))
                targets.append(lbl)
        X = torch.stack(tensors)
        y = np.array(targets)
        for mid, m in models.items():
            preds = []
            with torch.inference_mode():
                for i in range(0, len(X), 96):
                    xb = X[i : i + 96].to(device)
                    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                        preds.append(m(xb).argmax(dim=1).cpu().numpy())
            p_all = np.concatenate(preds)
            accs[mid] = float((p_all == y).mean())
        return accs

    def make_glare(im: Image.Image, strength: float) -> Image.Image:
        if strength <= 0:
            return im
        arr = np.asarray(im, dtype=np.float32)
        h, w, _ = arr.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        blob = np.exp(-0.5 * (((xx - 0.52 * w) / (0.14 * w)) ** 2 + ((yy - 0.46 * h) / (0.22 * h)) ** 2))
        arr = arr + blob[:, :, None] * (230.0 * strength)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    def make_desat(im: Image.Image, sat: float) -> Image.Image:
        arr = np.asarray(im, dtype=np.float32)
        g = arr.mean(axis=2, keepdims=True)
        return Image.fromarray(np.clip(arr * sat + g * (1.0 - sat), 0, 255).astype(np.uint8))

    def make_crop(im: Image.Image, area_frac: float) -> Image.Image:
        if area_frac >= 0.999:
            return im
        side = int(256 * np.sqrt(area_frac))
        off = (256 - side) // 2
        return im.crop((off, off, off + side, off + side)).resize((256, 256), Image.Resampling.BICUBIC)

    def make_rot(im: Image.Image, deg: float) -> Image.Image:
        if deg == 0:
            return im
        if deg == -1:  # sentinel for VFlip
            return im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        arr = np.asarray(im)
        fill = tuple(int(x) for x in np.median(arr[0:6, :, :].reshape(-1, 3), axis=0))
        return im.rotate(deg, resample=Image.Resampling.BICUBIC, fillcolor=fill)

    suites = {
        "rotation_deg": (
            [0, 15, 45, 90, 135, 180],
            lambda v: (lambda im: make_rot(im, v)),
            "Góc xoay ảnh (độ)",
        ),
        "saturation": (
            [1.0, 0.75, 0.50, 0.25, 0.0],
            lambda v: (lambda im: make_desat(im, v)),
            "Mức bão hòa màu (1.0=RGB → 0.0=Gray)",
        ),
        "gaussian_blur_sigma": (
            [0.0, 0.5, 1.0, 2.0, 3.0, 4.0],
            lambda v: (lambda im: im if v == 0 else im.filter(ImageFilter.GaussianBlur(radius=v))),
            "Độ mờ Gaussian (σ)",
        ),
        "center_crop_area": (
            [1.0, 0.70, 0.50, 0.35, 0.25],
            lambda v: (lambda im: make_crop(im, v)),
            "Tỷ lệ diện tích giữ lại (Center Crop)",
        ),
        "specular_glare": (
            [0.0, 0.25, 0.50, 0.75, 1.0],
            lambda v: (lambda im: make_glare(im, v)),
            "Cường độ lóa sáng (Specular Glare)",
        ),
    }

    results = {}
    fig, axes = plt.subplots(1, 5, figsize=(18.5, 3.9), sharey=True)
    color_map = {"cbam_l3": PALETTE["green"], "cbam_l4": PALETTE["blue"], "smm_l4": PALETTE["gold"]}
    label_map = {"cbam_l3": "CBAM (L3)", "cbam_l4": "CBAM (L4)", "smm_l4": "SMM (L4)"}

    for ax, (sname, (vals, builder, xlabel)) in zip(axes, suites.items()):
        print(f"Robustness curve: {sname} ({vals})...", flush=True)
        series = {mid: [] for mid in models}
        for v in vals:
            accs = apply_and_eval(builder(v))
            for mid in models:
                series[mid].append(accs[mid] * 100.0)
        results[sname] = {"values": vals, "accuracy_pct": series}
        x_idx = range(len(vals))
        for mid in models:
            ax.plot(x_idx, series[mid], marker="o", linewidth=2.0, color=color_map[mid], label=label_map[mid])
        ax.set_xticks(x_idx)
        ax.set_xticklabels([str(v) for v in vals], fontsize=8.5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(sname.replace("_", " ").title(), fontsize=10)
        ax.set_ylim(25, 102)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle(
        f"Đường cong độ bền Zero-train trên tập Test Stage 2 (N={len(base_samples)} ảnh, 100/lớp)",
        fontsize=12.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "robustness_curves_stage2.png")
    plt.close(fig)

    # Also test exact VFlip accuracy separately
    vflip_accs = apply_and_eval(lambda im: im.transpose(Image.Transpose.FLIP_TOP_BOTTOM))
    results["vflip_accuracy_pct"] = {k: v * 100.0 for k, v in vflip_accs.items()}
    print("VFlip accuracy (%):", results["vflip_accuracy_pct"], flush=True)
    return results


def main() -> None:
    setup_matplotlib_style()
    device = get_device()
    rng = random.Random(2826)
    out_dir = EXP_RESULTS_DIR / "confusing_and_calibration"
    out_dir.mkdir(parents=True, exist_ok=True)

    v3_root = PROJECT_ROOT / "data" / "raw" / "waste_merged_paper_trash_v3"
    splits_dir = PROJECT_ROOT / "data" / "splits"
    val_samples = load_split(splits_dir / "val.txt", v3_root)
    test_samples = load_split(splits_dir / "test.txt", v3_root)
    _, val_tf = build_transforms(256)

    # Load all 3 local Stage 2 models
    models = {}
    for entry in LOCAL_STAGE2_RUNS:
        m, _ = load_stage_checkpoint(entry["checkpoint"], entry["model_name"], device=device)
        models[entry["id"]] = m
        print(f"Loaded {entry['label']} on {device}", flush=True)

    # ------------------------------------------------------------------
    # 1. Fit Temperature Scaling on Stage 2 Val & evaluate Clean Test
    # ------------------------------------------------------------------
    temperatures = {}
    clean_test_eval = {}
    clean_test_probs_raw = {}
    clean_test_probs_ts = {}

    for entry in LOCAL_STAGE2_RUNS:
        mid = entry["id"]
        print(f"\n[{entry['label']}] Extracting Val & Test logits...", flush=True)
        val_logits, val_y = get_logits(models[mid], val_samples, val_tf, device)
        test_logits, test_y = get_logits(models[mid], test_samples, val_tf, device)

        T = fit_temperature(val_logits, val_y)
        temperatures[mid] = T
        p_raw = softmax_np(test_logits, 1.0)
        p_ts = softmax_np(test_logits, T)
        clean_test_probs_raw[mid] = p_raw
        clean_test_probs_ts[mid] = p_ts

        m_raw = compute_calibration_metrics(p_raw, test_y)
        m_ts = compute_calibration_metrics(p_ts, test_y)
        clean_test_eval[mid] = {"temperature": T, "raw": m_raw, "temp_scaled": m_ts}
        print(
            f"  T={T:.3f} | Acc={m_raw['top1_acc']*100:.2f}% | "
            f"ECE {m_raw['ece']:.4f} -> {m_ts['ece']:.4f} | "
            f"MCE {m_raw['mce']:.4f} -> {m_ts['mce']:.4f} | "
            f"NLL {m_raw['nll']:.4f} -> {m_ts['nll']:.4f} | "
            f"Err>=99% {m_raw['errors_ge_99']} -> {m_ts['errors_ge_99']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2. Evaluate ALL confusing_waste_v1 groups
    # ------------------------------------------------------------------
    manifest_rows = list(csv.DictReader(open(CONFUSING_DIR / "manifest_confusing.csv", encoding="utf-8-sig")))
    by_group: dict[str, list[dict]] = {}
    for r in manifest_rows:
        by_group.setdefault(r["group"], []).append(r)

    group_results = {}
    ood_results = {}

    for gname, rows in sorted(by_group.items()):
        if gname == "G8_ood_non_waste":
            samples_ood = [(CONFUSING_DIR / r["rel_path"], 0) for r in rows]
            ood_results[gname] = {}
            for entry in LOCAL_STAGE2_RUNS:
                mid = entry["id"]
                logits_o, _ = get_logits(models[mid], samples_ood, val_tf, device)
                p_o_raw = softmax_np(logits_o, 1.0)
                p_o_ts = softmax_np(logits_o, temperatures[mid])
                ood_results[gname][mid] = {
                    "raw": compute_ood_metrics(clean_test_probs_raw[mid], p_o_raw, threshold=0.60),
                    "temp_scaled": compute_ood_metrics(clean_test_probs_ts[mid], p_o_ts, threshold=0.60),
                }
            print(f"[G8 OOD] CBAM L3 raw AUROC={ood_results[gname]['cbam_l3']['raw']['auroc_msp']:.3f} | "
                  f"flagged<60%: {ood_results[gname]['cbam_l3']['raw']['ood_flagged_below_thr']*100:.1f}% -> "
                  f"TS: {ood_results[gname]['cbam_l3']['temp_scaled']['ood_flagged_below_thr']*100:.1f}%", flush=True)
            continue

        # Labeled group
        samples = [(CONFUSING_DIR / r["rel_path"], CLASSES.index(r["primary_label"])) for r in rows]
        sec_labels = [CLASSES.index(r["secondary_label"]) if r["secondary_label"] in CLASSES else -1 for r in rows]
        group_results[gname] = {}
        for entry in LOCAL_STAGE2_RUNS:
            mid = entry["id"]
            logits_g, y_g = get_logits(models[mid], samples, val_tf, device)
            p_raw = softmax_np(logits_g, 1.0)
            p_ts = softmax_np(logits_g, temperatures[mid])
            mr = compute_calibration_metrics(p_raw, y_g)
            mt = compute_calibration_metrics(p_ts, y_g)

            preds = p_raw.argmax(axis=1)
            extra = {}
            if gname == "G6_multi_object_collage":
                # Count how often Top-1 matches EITHER primary or secondary object, and Top-2 covers BOTH
                top2 = np.argsort(p_raw, axis=1)[:, -2:]
                hit_either = np.mean([preds[i] in (y_g[i], sec_labels[i]) for i in range(len(y_g))])
                cover_both = np.mean([y_g[i] in top2[i] and sec_labels[i] in top2[i] for i in range(len(y_g))])
                extra["top1_matches_either"] = float(hit_either)
                extra["top2_covers_both"] = float(cover_both)
            if gname == "G7_counterfactual_bg_swap":
                # Crucial shortcut test: how often non-trash recyclables FLIP to 'trash' when placed on landfill bg!
                trash_idx = CLASSES.index("trash")
                non_trash = y_g != trash_idx
                extra["non_trash_flipped_to_trash_pct"] = float((preds[non_trash] == trash_idx).mean() * 100.0)
            if gname == "G7_bg_orig_white":
                trash_idx = CLASSES.index("trash")
                non_trash = y_g != trash_idx
                extra["non_trash_flipped_to_trash_pct"] = float((preds[non_trash] == trash_idx).mean() * 100.0)

            group_results[gname][mid] = {"raw": mr, "temp_scaled": mt, "extra": extra}
        c3 = group_results[gname]["cbam_l3"]["raw"]
        print(
            f"[{gname:26s}] N={c3['n']:3d} | CBAM-L3 Top1={c3['top1_acc']*100:5.2f}% | "
            f"Top2={c3['top2_acc']*100:5.2f}% | ECE={c3['ece']:.4f} | Err>=99%={c3['errors_ge_99']}",
            flush=True,
        )

    # Also evaluate G7 bg-only (pure landfill/outdoor background with object masked to mean gray)
    bg_only_dir = CONFUSING_DIR / "C_controlled_perturbations" / "G7_bg_only_mask"
    if bg_only_dir.exists():
        bgo_samples = [(p, CLASSES.index(p.parent.name)) for p in sorted(bg_only_dir.rglob("*.jpg"))]
        trash_idx = CLASSES.index("trash")
        bg_only_stats = {}
        for entry in LOCAL_STAGE2_RUNS:
            mid = entry["id"]
            logits_b, y_b = get_logits(models[mid], bgo_samples, val_tf, device)
            preds_b = logits_b.argmax(axis=1)
            bg_only_stats[mid] = {
                "acc_original_label": float((preds_b == y_b).mean()),
                "predicted_as_trash_pct": float((preds_b == trash_idx).mean() * 100.0),
                "class_dist": {CLASSES[i]: int((preds_b == i).sum()) for i in range(6)},
            }
        group_results["G7_bg_only_mask_diagnostic"] = bg_only_stats
        print("[G7 bg-only masked fg] CBAM-L3 predicted as 'trash':",
              f"{bg_only_stats['cbam_l3']['predicted_as_trash_pct']:.1f}%", bg_only_stats["cbam_l3"]["class_dist"], flush=True)

    # ------------------------------------------------------------------
    # 3. Robustness curves (100 images/class = 600 Test images)
    # ------------------------------------------------------------------
    by_cls: dict[str, list[tuple[Path, int]]] = {c: [] for c in CLASSES}
    for p, l in test_samples:
        by_cls[CLASSES[l]].append((p, l))
    rob_samples = []
    for c in CLASSES:
        arr = list(by_cls[c])
        rng.shuffle(arr)
        rob_samples.extend(arr[:100])
    robustness = evaluate_robustness_curves(models, rob_samples, device, out_dir)

    # ------------------------------------------------------------------
    # 4. Quantitative Grad-CAM (Insertion/Deletion AUC) on CBAM L3
    # ------------------------------------------------------------------
    print("\nComputing Grad-CAM Insertion/Deletion AUC (CBAM L3, G0 vs G1 vs G4)...", flush=True)
    m_cam = models["cbam_l3"]
    gcam = GradCAM(m_cam, m_cam.layer4[-1])
    cam_metrics = {}
    for gname in ["G0_clean_ref", "G1_optical_glare_desat", "G4_extreme_crop_closeup"]:
        rows = by_group[gname]
        # 5 per class = 30 images per group (fast & balanced)
        picked = []
        for c in CLASSES:
            c_rows = [r for r in rows if r["primary_label"] == c][:5]
            picked.extend(c_rows)
        ins_list, del_list = [], []
        for r in picked:
            with Image.open(CONFUSING_DIR / r["rel_path"]) as im:
                ia, da, _ = run_insertion_deletion(m_cam, gcam, im, CLASSES.index(r["primary_label"]), device, val_tf, steps=12)
                ins_list.append(ia)
                del_list.append(da)
        cam_metrics[gname] = {
            "n": len(picked),
            "insertion_auc_mean": float(np.mean(ins_list)),
            "insertion_auc_std": float(np.std(ins_list)),
            "deletion_auc_mean": float(np.mean(del_list)),
            "deletion_auc_std": float(np.std(del_list)),
        }
        print(f"  [{gname}] Ins AUC={cam_metrics[gname]['insertion_auc_mean']:.3f} | Del AUC={cam_metrics[gname]['deletion_auc_mean']:.3f}", flush=True)

    # Paired Grad-CAM visual comparison: G7 White BG vs Landfill BG Swap!
    g7_orig_rows = by_group["G7_bg_orig_white"]
    g7_swap_rows = by_group["G7_counterfactual_bg_swap"]
    cam_corrs = []
    fig_rows = []
    for i in range(len(g7_orig_rows)):
        ro, rs = g7_orig_rows[i], g7_swap_rows[i]
        cls_idx = CLASSES.index(ro["primary_label"])
        with Image.open(CONFUSING_DIR / ro["rel_path"]) as io_im, Image.open(CONFUSING_DIR / rs["rel_path"]) as is_im:
            xo = val_tf(io_im.convert("RGB")).unsqueeze(0).to(device)
            xs = val_tf(is_im.convert("RGB")).unsqueeze(0).to(device)
            with torch.inference_mode():
                po = torch.softmax(m_cam(xo), dim=1)[0]
                ps = torch.softmax(m_cam(xs), dim=1)[0]
            cam_o = gcam.generate(xo, class_idx=int(po.argmax()))
            cam_s = gcam.generate(xs, class_idx=int(ps.argmax()))
            # Cosine similarity between heatmaps
            a, b = cam_o.flatten(), cam_s.flatten()
            cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            cam_corrs.append(cos)
            if len(fig_rows) < 6 and ro["primary_label"] in ("plastic", "metal", "cardboard", "paper", "glass") and po.argmax() == cls_idx and ps.argmax() != cls_idx:
                fig_rows.append((io_im.convert("RGB"), is_im.convert("RGB"), cam_o, cam_s, ro["primary_label"], CLASSES[int(po.argmax())], float(po.max()), CLASSES[int(ps.argmax())], float(ps.max()), cos))
    # Fallback if fewer than 4 flips found
    if len(fig_rows) < 4:
        for i in range(0, len(g7_orig_rows), 30):
            if len(fig_rows) >= 5:
                break
            ro, rs = g7_orig_rows[i], g7_swap_rows[i]
            with Image.open(CONFUSING_DIR / ro["rel_path"]) as io_im, Image.open(CONFUSING_DIR / rs["rel_path"]) as is_im:
                xo = val_tf(io_im.convert("RGB")).unsqueeze(0).to(device)
                xs = val_tf(is_im.convert("RGB")).unsqueeze(0).to(device)
                with torch.inference_mode():
                    po = torch.softmax(m_cam(xo), dim=1)[0]
                    ps = torch.softmax(m_cam(xs), dim=1)[0]
                cam_o = gcam.generate(xo, class_idx=int(po.argmax()))
                cam_s = gcam.generate(xs, class_idx=int(ps.argmax()))
                a, b = cam_o.flatten(), cam_s.flatten()
                cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
                fig_rows.append((io_im.convert("RGB"), is_im.convert("RGB"), cam_o, cam_s, ro["primary_label"], CLASSES[int(po.argmax())], float(po.max()), CLASSES[int(ps.argmax())], float(ps.max()), cos))

    cam_metrics["g7_bg_swap_cam_cosine_mean"] = float(np.mean(cam_corrs))
    cam_metrics["g7_bg_swap_cam_cosine_std"] = float(np.std(cam_corrs))
    gcam.close()
    print(f"  [G7 bg swap] Mean Grad-CAM cosine similarity={cam_metrics['g7_bg_swap_cam_cosine_mean']:.3f}", flush=True)

    # Save visual panel for G7 counterfactual bg-swap Grad-CAM
    if fig_rows:
        n_r = len(fig_rows)
        fig, axes = plt.subplots(n_r, 4, figsize=(11.5, 2.7 * n_r))
        if n_r == 1:
            axes = axes[None, :]
        for r_idx, (io_im, is_im, cam_o, cam_s, gt, po_c, po_p, ps_c, ps_p, cos) in enumerate(fig_rows):
            axes[r_idx, 0].imshow(io_im)
            axes[r_idx, 0].set_title(f"Gốc ({gt})", fontsize=9)
            axes[r_idx, 1].imshow(io_im); axes[r_idx, 1].imshow(cam_o, cmap="jet", alpha=0.45)
            axes[r_idx, 1].set_title(f"Pred: {po_c} ({po_p:.0%})", fontsize=9, color=PALETTE["green"] if po_c == gt else PALETTE["red"])
            axes[r_idx, 2].imshow(is_im)
            axes[r_idx, 2].set_title(f"Đổi nền bãi rác", fontsize=9)
            axes[r_idx, 3].imshow(is_im); axes[r_idx, 3].imshow(cam_s, cmap="jet", alpha=0.45)
            axes[r_idx, 3].set_title(f"Pred: {ps_c} ({ps_p:.0%}) | cos={cos:.2f}", fontsize=9, color=PALETTE["green"] if ps_c == gt else PALETTE["red"])
            for c_idx in range(4):
                axes[r_idx, c_idx].axis("off")
        fig.suptitle("Chẩn đoán Grad-CAM khi Hoán đổi Phông nền Đối nghịch (CBAM L3: Trắng → Bãi rác)", fontsize=12, fontweight="bold", y=1.01)
        fig.tight_layout()
        fig.savefig(out_dir / "gradcam_g7_bg_swap_panel.png")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Summary Bar Chart: Accuracy across Confusing Groups G0..G7
    # ------------------------------------------------------------------
    ordered_groups = [
        ("G0_clean_ref", "G0\nClean Ref"),
        ("G5_orientation_flip_rot", "G5\nFlip/Rot"),
        ("G2_color_cast_grayscale", "G2\nMất/Ám màu"),
        ("G1_optical_glare_desat", "G1\nLóa sáng"),
        ("G3_blur_lowres_jpeg", "G3\nMờ/JPEG"),
        ("G4_extreme_crop_closeup", "G4\nCận cảnh"),
        ("G6_multi_object_collage", "G6\nĐa vật thể\n(Top-1 prim.)"),
        ("G7_bg_orig_white", "G7a\nTrashNet\nnền trắng"),
        ("G7_counterfactual_bg_swap", "G7b\nĐổi nền\nbãi rác"),
    ]
    x = np.arange(len(ordered_groups))
    w = 0.25
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    for i, (mid, lbl, clr) in enumerate([("cbam_l3", "CBAM (L3)", PALETTE["green"]), ("cbam_l4", "CBAM (L4)", PALETTE["blue"]), ("smm_l4", "SMM (L4)", PALETTE["gold"])]):
        vals = [group_results[g][mid]["raw"]["top1_acc"] * 100.0 for g, _ in ordered_groups]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=clr, alpha=0.88)
        for b, v in zip(bars, vals):
            if i == 0:
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["dark"])
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in ordered_groups], fontsize=8.8)
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_ylim(0, 112)
    ax.legend(loc="upper right", ncol=3)
    ax.set_title("Hiệu năng 3 mô hình Stage 2 trên từng nhóm dữ liệu gây nhầm lẫn (confusing_waste_v1)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "confusing_groups_accuracy.png")
    plt.close(fig)

    # Save Calibration Before/After Temperature Scaling bar chart
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    m_ids = ["cbam_l3", "cbam_l4", "smm_l4"]
    m_lbls = ["CBAM (L3)", "CBAM (L4)", "SMM (L4)"]
    xm = np.arange(3)
    for ax, (metric, title) in zip(axes, [("ece", "15-bin ECE (thấp hơn = tốt hơn)"), ("mce", "MCE (thấp hơn = tốt hơn)"), ("errors_ge_99", "Số ca sai tự tin ≥99% (Test N=3.413)")]):
        raw_v = [clean_test_eval[m]["raw"][metric] for m in m_ids]
        ts_v = [clean_test_eval[m]["temp_scaled"][metric] for m in m_ids]
        ax.bar(xm - 0.18, raw_v, 0.34, label="Trước TS (T=1.0)", color=PALETTE["red"], alpha=0.82)
        ax.bar(xm + 0.18, ts_v, 0.34, label="Sau Temp. Scaling", color=PALETTE["green"], alpha=0.88)
        for i in range(3):
            ax.text(xm[i] - 0.18, raw_v[i] * 1.02, f"{raw_v[i]:.3f}" if metric != "errors_ge_99" else f"{int(raw_v[i])}", ha="center", va="bottom", fontsize=8)
            ax.text(xm[i] + 0.18, ts_v[i] * 1.02, f"{ts_v[i]:.3f}" if metric != "errors_ge_99" else f"{int(ts_v[i])}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xm); ax.set_xticklabels(m_lbls)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("Hiệu quả Temperature Scaling (khớp T trên Val Stage 2) đánh giá trên Test (N=3.413)", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_dir / "temperature_scaling_comparison.png")
    plt.close(fig)

    # Save full JSON
    full_out = {
        "temperatures": temperatures,
        "clean_test_eval": clean_test_eval,
        "confusing_groups": group_results,
        "ood_detection": ood_results,
        "robustness_curves": robustness,
        "gradcam_quantitative": cam_metrics,
    }
    save_json_clean(full_out, out_dir / "confusing_and_calibration_results.json")
    print("\nDONE! All results saved to:", out_dir, flush=True)


if __name__ == "__main__":
    main()
