"""Generate a crisp Grad-CAM grid on hard & confusing waste images using CBAM (L3)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.common import (
    CLASSES,
    CONFUSING_DIR,
    EXP_RESULTS_DIR,
    LOCAL_STAGE2_RUNS,
    get_device,
    load_stage_checkpoint,
)
from src.explainability.gradcam import GradCAM

TEMP_CBAM_L3 = 2.391  # Fitted on Stage 2 Validation NLL


def make_transform(img_size: int = 256):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def infer_group(model, df_sub: pd.DataFrame, tfm, device: torch.device, max_scan: int = 180) -> list[dict]:
    records = []
    scan_df = df_sub.iloc[:max_scan] if len(df_sub) > max_scan else df_sub
    with torch.no_grad():
        for _, row in scan_df.iterrows():
            p = CONFUSING_DIR / row["rel_path"]
            if not p.exists():
                continue
            with Image.open(p) as im:
                im = im.convert("RGB")
                x = tfm(im).unsqueeze(0).to(device)
            logits = model(x)[0]
            probs_raw = torch.softmax(logits, dim=0).cpu().numpy()
            probs_cal = torch.softmax(logits / TEMP_CBAM_L3, dim=0).cpu().numpy()
            pred_idx = int(probs_raw.argmax())
            pred_label = CLASSES[pred_idx]
            true_label = str(row["primary_label"])
            sec_label = str(row["secondary_label"]) if pd.notna(row["secondary_label"]) else ""
            records.append({
                "rel_path": row["rel_path"],
                "path": p,
                "group": row["group"],
                "true_label": true_label,
                "sec_label": sec_label,
                "pred_label": pred_label,
                "pred_idx": pred_idx,
                "correct": pred_label == true_label,
                "conf_raw": float(probs_raw[pred_idx]),
                "conf_cal": float(probs_cal[pred_idx]),
                "source_dataset": str(row["source_dataset"]) if pd.notna(row["source_dataset"]) else "",
                "perturbation": str(row["perturbation"]) if pd.notna(row["perturbation"]) else "",
                "origin_path": str(row["origin_path"]) if pd.notna(row["origin_path"]) else "",
            })
    return records


def pick_diverse_natural_hard(records: list[dict], n: int = 4) -> list[dict]:
    """Pick 4 real Stage 2 Test errors covering diverse true classes and confident predictions."""
    # Prefer distinct primary classes and interesting material/optical confusions
    df = pd.DataFrame(records)
    df = df[~df["correct"]].copy()
    # Focus on high-signal confusions (confidence 0.72..0.995, avoid extreme tiny icons or blank)
    df["score"] = df["conf_raw"]
    preferred_order = ["plastic", "glass", "metal", "paper"]
    exclude_paths = {"A_natural_hard/metal/metal_000046.jpg"}  # 3D UVW checkerboard texture
    chosen = []
    used_pairs = set()
    for cls in preferred_order:
        sub = df[(df["true_label"] == cls) & (~df["rel_path"].isin(exclude_paths))].sort_values("score", ascending=False)
        for _, r in sub.iterrows():
            pair = (r["true_label"], r["pred_label"])
            # Avoid picking paper->cardboard if another exists; keep diverse pairs
            if pair not in used_pairs:
                # Filter valid image dimensions
                try:
                    with Image.open(r["path"]) as im:
                        w, h = im.size
                    if min(w, h) < 120:
                        continue
                except Exception:
                    continue
                chosen.append(r.to_dict())
                used_pairs.add(pair)
                break
        if len(chosen) >= n:
            break
    # Fallback if < n
    if len(chosen) < n:
        for _, r in df.sort_values("score", ascending=False).iterrows():
            if r["rel_path"] not in {c["rel_path"] for c in chosen}:
                chosen.append(r.to_dict())
            if len(chosen) >= n:
                break
    return chosen[:n]


def pick_perturbation_error(records: list[dict], used_origins: set[str], prefer_sec_match: bool = False) -> dict:
    wrong = [r for r in records if not r["correct"] and r["origin_path"] not in used_origins]
    if prefer_sec_match:
        sec_hit = [r for r in wrong if r["sec_label"] and r["pred_label"] == r["sec_label"]]
        if sec_hit:
            sec_hit.sort(key=lambda r: r["conf_raw"], reverse=True)
            return sec_hit[0]
    if wrong:
        wrong.sort(key=lambda r: r["conf_raw"], reverse=True)
        return wrong[0]
    # Fallback to lowest confidence sample
    records.sort(key=lambda r: r["conf_raw"])
    return records[0]


def overlay_cam(img_rgb_256: np.ndarray, cam_01: np.ndarray, alpha: float = 0.48) -> np.ndarray:
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * np.clip(cam_01, 0, 1)), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    base = img_rgb_256.astype(np.float32) / 255.0
    blended = (1.0 - alpha) * base + alpha * heatmap_rgb
    return np.clip(blended, 0.0, 1.0)


def main():
    device = get_device()
    run = LOCAL_STAGE2_RUNS[0]  # CBAM (L3)
    model, meta = load_stage_checkpoint(run["checkpoint"], run["model_name"], num_classes=6, device=device)
    img_size = int(meta.get("image_size", 256))
    tfm = make_transform(img_size)
    print(f"Loaded {run['label']} on {device} (img_size={img_size})")

    manifest = pd.read_csv(CONFUSING_DIR / "manifest_confusing.csv", encoding="utf-8-sig")

    # 1. Real natural hard (Test Stage 2 all-4-wrong)
    nat_records = infer_group(model, manifest[manifest["group"] == "G0_all4_wrong_natural"], tfm, device, max_scan=200)
    chosen_nat = pick_diverse_natural_hard(nat_records, n=4)
    used_origins = {r["origin_path"] for r in chosen_nat}

    # 2. Controlled perturbations: G1, G3, G4, G6
    g1_rec = infer_group(model, manifest[manifest["group"] == "G1_optical_glare_desat"], tfm, device, max_scan=360)
    g3_rec = infer_group(model, manifest[manifest["group"] == "G3_blur_lowres_jpeg"], tfm, device, max_scan=360)
    g4_rec = infer_group(model, manifest[manifest["group"] == "G4_extreme_crop_closeup"], tfm, device, max_scan=360)
    g6_rec = infer_group(model, manifest[manifest["group"] == "G6_multi_object_collage"], tfm, device, max_scan=150)

    p_g1 = pick_perturbation_error(g1_rec, used_origins)
    used_origins.add(p_g1["origin_path"])
    p_g3 = pick_perturbation_error(g3_rec, used_origins)
    used_origins.add(p_g3["origin_path"])
    p_g4 = pick_perturbation_error(g4_rec, used_origins)
    used_origins.add(p_g4["origin_path"])
    p_g6 = pick_perturbation_error(g6_rec, used_origins, prefer_sec_match=True)

    selected = [
        ("Ảnh khó tự nhiên (Test S2)", chosen_nat[0]),
        ("Ảnh khó tự nhiên (Test S2)", chosen_nat[1]),
        ("Ảnh khó tự nhiên (Test S2)", chosen_nat[2]),
        ("Ảnh khó tự nhiên (Test S2)", chosen_nat[3]),
        ("G1: Lóa sáng / giảm màu", p_g1),
        ("G3: Mờ / nén JPEG thấp", p_g3),
        ("G4: Cắt cận cảnh", p_g4),
        ("G6: Ghép 2 vật thể", p_g6),
    ]

    # Compute Grad-CAM maps at layer4[-1]
    gradcam = GradCAM(model, model.layer4[-1])
    rows_meta = []
    fig, axes = plt.subplots(4, 4, figsize=(13.2, 13.6), gridspec_kw={"wspace": 0.08, "hspace": 0.34})
    fig.patch.set_facecolor("white")

    try:
        for idx, (tag, rec) in enumerate(selected):
            row = idx // 2
            col_pair = (idx % 2) * 2
            with Image.open(rec["path"]) as im:
                im_rgb = im.convert("RGB").resize((img_size, img_size), Image.Resampling.BILINEAR)
            img_np = np.asarray(im_rgb)
            x = tfm(im_rgb).unsqueeze(0).to(device)
            cam = gradcam.generate(x, class_idx=rec["pred_idx"])
            ov = overlay_cam(img_np, cam, alpha=0.48)

            ax_orig = axes[row, col_pair]
            ax_cam = axes[row, col_pair + 1]
            ax_orig.imshow(img_np)
            ax_cam.imshow(ov)
            for ax in (ax_orig, ax_cam):
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor("#CBD5E1")
                    sp.set_linewidth(0.8)

            if rec["group"] == "G6_multi_object_collage" and rec["sec_label"]:
                gt_txt = f"{rec['true_label']}+{rec['sec_label']}"
            else:
                gt_txt = rec["true_label"]

            ax_orig.set_title(f"{tag}\nGốc | Nhãn: {gt_txt}", fontsize=9.0, fontweight="bold", color="#16372A", pad=4)
            ax_cam.set_title(
                f"Dự đoán: {rec['pred_label']}\n"
                f"Conf: {rec['conf_raw']*100:.1f}% → {rec['conf_cal']*100:.1f}% (T*)",
                fontsize=9.0,
                color="#B91C1C" if not rec["correct"] else "#15803D",
                fontweight="bold",
                pad=4,
            )

            # Calculate activation concentration stats (fraction of pixels > 0.5 and border activation ratio)
            high_area = float((cam > 0.5).mean())
            border_mask = np.zeros_like(cam, dtype=bool)
            m = max(1, img_size // 10)
            border_mask[:m, :] = True
            border_mask[-m:, :] = True
            border_mask[:, :m] = True
            border_mask[:, -m:] = True
            border_mean = float(cam[border_mask].mean())
            center_mean = float(cam[~border_mask].mean())

            rows_meta.append({
                "idx": idx + 1,
                "tag": tag,
                "rel_path": rec["rel_path"],
                "group": rec["group"],
                "source_dataset": rec["source_dataset"],
                "true_label": rec["true_label"],
                "sec_label": rec["sec_label"],
                "pred_label": rec["pred_label"],
                "conf_raw": round(rec["conf_raw"], 4),
                "conf_cal": round(rec["conf_cal"], 4),
                "cam_high_area": round(high_area, 3),
                "cam_border_mean": round(border_mean, 3),
                "cam_center_mean": round(center_mean, 3),
            })
            print(
                f"[{idx+1}] {tag} | {rec['rel_path']} | {gt_txt} -> {rec['pred_label']} "
                f"| raw={rec['conf_raw']*100:.1f}% cal={rec['conf_cal']*100:.1f}% "
                f"| area>0.5={high_area:.2f} border={border_mean:.2f} center={center_mean:.2f}"
            )
    finally:
        gradcam.close()

    fig.suptitle(
        "Grad-CAM trên ảnh rác khó và gây nhầm lẫn — CBAM (Layer 3), tầng layer4[-1]\n"
        "Hàng 1–2: 4 ca sai chung tự nhiên (Test Stage 2)   |   Hàng 3–4: 4 ca sai do biến đổi có kiểm soát (G1, G3, G4, G6)",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        y=0.985,
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02)

    out1 = EXP_RESULTS_DIR / "confusing_and_calibration" / "gradcam_hard_waste_grid.png"
    out2 = PROJECT_ROOT / "report" / "comprehensive_report" / "domain_figures" / "gradcam_hard_waste_grid.png"
    out_json = EXP_RESULTS_DIR / "confusing_and_calibration" / "gradcam_hard_waste_meta.json"
    out1.parent.mkdir(parents=True, exist_ok=True)
    out2.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out1, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    fig.savefig(out2, dpi=180, facecolor="white", bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)

    out_json.write_text(json.dumps(rows_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved:\n  {out1}\n  {out2}\n  {out_json}")


if __name__ == "__main__":
    main()
