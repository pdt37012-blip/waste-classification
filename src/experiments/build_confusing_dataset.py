"""Build confusing_waste_v1 evaluation dataset, completely isolated from Stage 1/2 splits.

Structure under data/eval_sets/confusing_waste_v1/:
  - manifest_confusing.csv
  - A_natural_hard/            (reference copies of the 141 all-4-wrong Stage 2 test images + dual annotation sheet)
  - B_real_captured/           (empty class folders + CAPTURE_CHECKLIST.md for optional real phone photos)
  - C_controlled_perturbations/
      G1_optical_glare_desat/
      G2_color_cast_grayscale/
      G3_blur_lowres_jpeg/
      G4_extreme_crop_closeup/
      G5_orientation_flip_rot/
      G6_multi_object_collage/
      G7_counterfactual_bg_swap/   (TrashNet white-bg objects placed onto landfill/outdoor/random backgrounds)
      G8_ood_non_waste/            (Imagenette-6 natural non-waste images for OOD & 60% alert audit)
"""

from __future__ import annotations

import csv
import io
import random
import shutil
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader
from torchvision import transforms

from src.data.dataset import ImagePathDataset, build_transforms, load_split
from src.experiments.common import (
    CLASSES,
    CONFUSING_DIR,
    IMAGENETTE_6_MAP,
    IMAGENETTE_ROOT,
    LOCAL_STAGE2_RUNS,
    MANIFEST_V3_PATH,
    PROJECT_ROOT,
    compute_dhash,
    compute_sha256,
    get_device,
    load_stage_checkpoint,
    save_json_clean,
)


# ---------------------------------------------------------------------------
# Controlled Perturbation Functions (deterministic given seed / rng)
# ---------------------------------------------------------------------------

def apply_specular_glare_and_desat(img: Image.Image, rng: random.Random) -> Image.Image:
    """Simulate harsh flash specular glare + partial desaturation (plastic <-> glass/metal)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    # Partial desaturation
    gray = arr.mean(axis=2, keepdims=True)
    alpha_desat = rng.uniform(0.45, 0.75)
    arr = arr * (1.0 - alpha_desat) + gray * alpha_desat
    # Add 1-2 Gaussian specular highlight blobs
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for _ in range(rng.randint(1, 2)):
        cx = rng.uniform(0.25 * w, 0.75 * w)
        cy = rng.uniform(0.20 * h, 0.75 * h)
        sx = rng.uniform(0.06 * w, 0.16 * w)
        sy = rng.uniform(0.10 * h, 0.28 * h)
        blob = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        strength = rng.uniform(140.0, 210.0)
        arr = arr + blob[:, :, None] * strength
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def apply_color_cast_or_gray(img: Image.Image, rng: random.Random) -> Image.Image:
    """Remove or distort material color cues (grayscale or strong warm/cool cast)."""
    mode = rng.choice(["gray", "warm", "cool", "hue_shift"])
    if mode == "gray":
        return img.convert("L").convert("RGB")
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    if mode == "warm":
        arr *= np.array([1.28, 1.05, 0.62], dtype=np.float32)
    elif mode == "cool":
        arr *= np.array([0.68, 0.96, 1.32], dtype=np.float32)
    else:
        hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.int32)
        hsv[:, :, 0] = (hsv[:, :, 0] + rng.choice([25, 45, 75])) % 180
        arr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def apply_blur_lowres_jpeg(img: Image.Image, rng: random.Random) -> Image.Image:
    """Simulate real capture degradation: defocus blur, motion blur, or heavy JPEG compression."""
    mode = rng.choice(["defocus", "motion", "jpeg", "lowres"])
    if mode == "defocus":
        return img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.0, 3.2)))
    if mode == "motion":
        arr = np.asarray(img.convert("RGB"))
        k = rng.choice([9, 13, 17])
        kernel = np.zeros((k, k), dtype=np.float32)
        kernel[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1.0)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        kernel /= kernel.sum() + 1e-8
        return Image.fromarray(cv2.filter2D(arr, -1, kernel))
    if mode == "jpeg":
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=rng.randint(8, 16))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    small = img.resize((rng.choice([40, 56]), rng.choice([40, 56])), Image.Resampling.BILINEAR)
    return small.resize((256, 256), Image.Resampling.BILINEAR)


def apply_extreme_crop(img: Image.Image, rng: random.Random) -> Image.Image:
    """Extreme close-up crop (25-35% area) destroying 3D object silhouette (texture-only)."""
    w, h = img.size
    frac = rng.uniform(0.50, 0.58)  # 0.50^2=25%, 0.58^2=33.6% area
    cw, ch = int(w * frac), int(h * frac)
    cx = w // 2 + rng.randint(-int(w * 0.12), int(w * 0.12))
    cy = h // 2 + rng.randint(-int(h * 0.12), int(h * 0.12))
    x0 = max(0, min(w - cw, cx - cw // 2))
    y0 = max(0, min(h - ch, cy - ch // 2))
    return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((256, 256), Image.Resampling.BICUBIC)


def apply_orientation_change(img: Image.Image, rng: random.Random) -> tuple[Image.Image, str]:
    mode = rng.choice(["vflip", "rot90", "rot135", "rot180"])
    if mode == "vflip":
        return img.transpose(Image.Transpose.FLIP_TOP_BOTTOM), "vflip"
    if mode == "rot90":
        return img.rotate(90, expand=False), "rot90"
    if mode == "rot180":
        return img.rotate(180, expand=False), "rot180"
    # Fill border with edge-mean color to avoid harsh black corners
    arr = np.asarray(img.convert("RGB"))
    fill = tuple(int(x) for x in np.median(arr[0:6, :, :].reshape(-1, 3), axis=0))
    return img.rotate(135, resample=Image.Resampling.BICUBIC, fillcolor=fill), "rot135"


def make_multi_object_collage(img_a: Image.Image, img_b: Image.Image, mode: str) -> Image.Image:
    a = img_a.convert("RGB").resize((256, 256))
    b = img_b.convert("RGB").resize((256, 256))
    canvas = Image.new("RGB", (256, 256))
    if mode == "side_by_side":
        canvas.paste(a.resize((128, 256)), (0, 0))
        canvas.paste(b.resize((128, 256)), (128, 0))
    else:
        # CutMix center patch (secondary object occupies 40% center or top-left)
        canvas.paste(a, (0, 0))
        patch = b.resize((132, 132))
        canvas.paste(patch, (62, 62))
    return canvas


def extract_white_bg_foreground(img_rgb: np.ndarray) -> np.ndarray:
    """Extract soft alpha mask [0,1] for TrashNet uniform white/light studio background."""
    h, w, _ = img_rgb.shape
    # Sample border color median
    border = np.concatenate(
        [img_rgb[:12, :].reshape(-1, 3), img_rgb[-12:, :].reshape(-1, 3),
         img_rgb[:, :12].reshape(-1, 3), img_rgb[:, -12:].reshape(-1, 3)],
        axis=0,
    )
    bg_color = np.median(border, axis=0)
    dist = np.linalg.norm(img_rgb.astype(np.float32) - bg_color.astype(np.float32), axis=2)

    # Initial GrabCut mask seeded with distance from border color
    gc_mask = np.full((h, w), cv2.GC_PR_FGD, dtype=np.uint8)
    gc_mask[dist < 18.0] = cv2.GC_BGD
    gc_mask[dist < 30.0] = np.where(gc_mask[dist < 30.0] == cv2.GC_BGD, cv2.GC_BGD, cv2.GC_PR_BGD)
    # Border 4px is definitely background
    gc_mask[:4, :] = cv2.GC_BGD
    gc_mask[-4:, :] = cv2.GC_BGD
    gc_mask[:, :4] = cv2.GC_BGD
    gc_mask[:, -4:] = cv2.GC_BGD

    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    except cv2.error:
        mask = (dist >= 28.0).astype(np.float32)

    # Clean tiny noise & feather edges slightly
    mask_u8 = (mask * 255).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    mask = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (5, 5), 1.0)
    # Fallback if GrabCut collapsed
    if mask.mean() < 0.05 or mask.mean() > 0.92:
        mask = cv2.GaussianBlur((dist >= 28.0).astype(np.float32), (5, 5), 1.0)
    return np.clip(mask, 0.0, 1.0)


def composite_on_background(fg_rgb: np.ndarray, mask: np.ndarray, bg_rgb: np.ndarray) -> Image.Image:
    h, w, _ = fg_rgb.shape
    bg = cv2.resize(bg_rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    out = fg_rgb.astype(np.float32) * mask[:, :, None] + bg * (1.0 - mask[:, :, None])
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def main() -> None:
    rng = random.Random(2826)
    device = get_device()
    if CONFUSING_DIR.exists():
        shutil.rmtree(CONFUSING_DIR)
    CONFUSING_DIR.mkdir(parents=True, exist_ok=True)

    # Create B_real_captured scaffold + checklist
    real_cap_dir = CONFUSING_DIR / "B_real_captured"
    for c in CLASSES + ["ood_non_waste"]:
        (real_cap_dir / c).mkdir(parents=True, exist_ok=True)
    (real_cap_dir / "CAPTURE_CHECKLIST.md").write_text(
        """# Checklist chụp ảnh thật gây nhầm lẫn (tùy chọn bổ sung)

Chụp ~20-30 ảnh mỗi lớp bằng điện thoại (tối đa 1080p, đặt thẳng vào thư mục lớp tương ứng),
ưu tiên các tình huống khó chưa có trong Train/Val/Test:

- **cardboard/**: hộp giấy mỏng dễ nhầm `paper`, bìa dính dầu mỡ, cận cảnh chỉ thấy mặt nâu phẳng.
- **glass/**: chai thủy tinh màu nâu/xanh giống nhựa, hũ thủy tinh có nắp nhựa (`composite`), chụp ngược sáng.
- **metal/**: lon nhôm bẹp méo, hộp kim loại dán kín nhãn giấy/nhựa, nắp tráng bạc lóa flash.
- **paper/**: giấy Kraft nâu (dễ nhầm `cardboard`), giấy ăn ướt/vò nát, cốc giấy tráng nhựa, túi trà.
- **plastic/**: chai PET trong suốt (giống `glass`), chai bơm hổ phách, túi nilon đen/vò nhàu, khay nhựa xếp chồng.
- **trash/**: rác hỗn hợp nhiều vật liệu, khẩu trang, găng tay bẩn, túi rác lẫn vỏ chai.
- **ood_non_waste/**: thức ăn/rau quả tươi, bát sứ sạch, pin, bóng đèn, sản phẩm mới nguyên tem trên kệ siêu thị.

**Quy tắc chất lượng:** 2 người gán nhãn độc lập (rubric: vật liệu chính + trạng thái đã thải bỏ) và chạy kiểm tra trùng SHA-256/dHash trước khi đánh giá.
""",
        encoding="utf-8",
    )

    # Check overlap of existing data/raw/real/ and data/raw/demo/ against V3
    v3_root = PROJECT_ROOT / "data" / "raw" / "waste_merged_paper_trash_v3"
    manifest_v3 = list(csv.DictReader(open(MANIFEST_V3_PATH, encoding="utf-8-sig")))
    v3_shas = {r["output_sha256"] for r in manifest_v3}
    v3_by_path = {r["filename"]: r for r in manifest_v3}

    audit_extra = {}
    for folder_name in ["real", "demo"]:
        fdir = PROJECT_ROOT / "data" / "raw" / folder_name
        total = dup_sha = 0
        for p in sorted(fdir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                total += 1
                if compute_sha256(p) in v3_shas:
                    dup_sha += 1
        audit_extra[folder_name] = {"total_images": total, "exact_sha256_in_v3": dup_sha}
    print("Audit existing real/demo overlap with V3:", audit_extra, flush=True)

    # Load Stage 2 Test split and find images ALL 3 local models predict CORRECTLY
    splits_dir = PROJECT_ROOT / "data" / "splits"
    test_samples = load_split(splits_dir / "test.txt", v3_root)
    _, val_tf = build_transforms(256)
    test_loader = DataLoader(ImagePathDataset(test_samples, val_tf), batch_size=95, shuffle=False, num_workers=0)

    print("Running 3 local Stage 2 checkpoints on Test split (N=3,413) to pick clean base images...", flush=True)
    all_preds = {}
    all_confs = {}
    all_margins = {}
    targets = np.array([lbl for _, lbl in test_samples], dtype=np.int64)
    for entry in LOCAL_STAGE2_RUNS:
        model, _ = load_stage_checkpoint(entry["checkpoint"], entry["model_name"], device=device)
        probs_list = []
        with torch.inference_mode():
            for imgs, _ in test_loader:
                probs_list.append(torch.softmax(model(imgs.to(device)), dim=1).cpu().numpy())
        probs = np.concatenate(probs_list, axis=0)
        all_preds[entry["id"]] = probs.argmax(axis=1)
        s = np.sort(probs, axis=1)
        all_confs[entry["id"]] = s[:, -1]
        all_margins[entry["id"]] = s[:, -1] - s[:, -2]

    correct_all3 = np.ones(len(test_samples), dtype=bool)
    wrong_all3 = np.ones(len(test_samples), dtype=bool)
    for entry in LOCAL_STAGE2_RUNS:
        c = all_preds[entry["id"]] == targets
        correct_all3 &= c
        wrong_all3 &= ~c

    # Also read SMM L3 test_predictions.csv to identify exact 141 all-4-wrong
    smm3_csv = PROJECT_ROOT / "results" / "resnet18_finetune_smm_layer3_stage2_07122026_220414_test_analysis" / "test_predictions.csv"
    smm3_wrong = {}
    if smm3_csv.exists():
        for r in csv.DictReader(open(smm3_csv, encoding="utf-8-sig")):
            smm3_wrong[r["path"].replace("\\", "/")] = (r["target"] != r["prediction"])

    manifest_rows = []

    # ------------------------------------------------------------------
    # Tier A: A_natural_hard (141 all-4-wrong + dual annotation template)
    # ------------------------------------------------------------------
    tier_a_dir = CONFUSING_DIR / "A_natural_hard"
    tier_a_dir.mkdir(parents=True, exist_ok=True)
    dual_ann_rows = []
    for idx, (img_path, lbl) in enumerate(test_samples):
        rel = img_path.relative_to(v3_root).as_posix()
        is_all4 = bool(wrong_all3[idx]) and smm3_wrong.get(rel, False)
        if not is_all4:
            continue
        cls_name = CLASSES[lbl]
        dst = tier_a_dir / cls_name / img_path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, dst)
        meta = v3_by_path.get(rel, {})
        cbam3_pred = CLASSES[int(all_preds["cbam_l3"][idx])]
        manifest_rows.append(
            {
                "rel_path": dst.relative_to(CONFUSING_DIR).as_posix(),
                "tier": "A_natural_hard",
                "group": "G0_all4_wrong_natural",
                "primary_label": cls_name,
                "secondary_label": cbam3_pred,
                "perturbation": "none_natural",
                "origin_path": rel,
                "source_dataset": meta.get("source_dataset", "unknown"),
                "original_label": meta.get("original_label", ""),
                "notes": f"All 4 Stage2 models mispredicted (CBAM L3 -> {cbam3_pred} @ {all_confs['cbam_l3'][idx]:.2f})",
            }
        )
        dual_ann_rows.append(
            {
                "rel_path": dst.relative_to(CONFUSING_DIR).as_posix(),
                "v3_label": cls_name,
                "cbam_l3_pred": cbam3_pred,
                "source_dataset": meta.get("source_dataset", ""),
                "original_label": meta.get("original_label", ""),
                "annotator_1": "",
                "annotator_2": "",
                "is_ambiguous_or_multi": "",
                "note": "",
            }
        )

    with open(tier_a_dir / "dual_annotation_sheet.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(dual_ann_rows[0].keys()))
        w.writeheader()
        w.writerows(dual_ann_rows)
    print(f"Tier A (all-4-wrong natural hard): {len(dual_ann_rows)} images", flush=True)

    # ------------------------------------------------------------------
    # Select 60 clean base images per class (all 3 local models correct & conf>=0.90)
    # ------------------------------------------------------------------
    base_by_class: dict[str, list[tuple[Path, str]]] = {c: [] for c in CLASSES}
    for idx, (img_path, lbl) in enumerate(test_samples):
        if correct_all3[idx] and all_confs["cbam_l3"][idx] >= 0.90:
            rel = img_path.relative_to(v3_root).as_posix()
            base_by_class[CLASSES[lbl]].append((img_path, rel))
    for c in CLASSES:
        rng.shuffle(base_by_class[c])
        base_by_class[c] = base_by_class[c][:60]
    print("Clean base images selected:", {c: len(v) for c, v in base_by_class.items()}, flush=True)

    # Also save clean reference copies for paired Clean-vs-Perturbed ΔAcc & Grad-CAM!
    clean_ref_dir = CONFUSING_DIR / "C_controlled_perturbations" / "G0_clean_ref"
    for c in CLASSES:
        (clean_ref_dir / c).mkdir(parents=True, exist_ok=True)
        for p, rel in base_by_class[c]:
            dst = clean_ref_dir / c / p.name
            with Image.open(p) as im:
                im.convert("RGB").resize((256, 256)).save(dst, quality=95)
            manifest_rows.append(
                {
                    "rel_path": dst.relative_to(CONFUSING_DIR).as_posix(),
                    "tier": "C_controlled",
                    "group": "G0_clean_ref",
                    "primary_label": c,
                    "secondary_label": "",
                    "perturbation": "clean_ref",
                    "origin_path": rel,
                    "source_dataset": v3_by_path.get(rel, {}).get("source_dataset", ""),
                    "original_label": v3_by_path.get(rel, {}).get("original_label", ""),
                    "notes": "All 3 local Stage2 models correct (conf>=0.90)",
                }
            )

    def save_perturbed_group(group_name: str, transform_fn) -> None:
        for c in CLASSES:
            gdir = CONFUSING_DIR / "C_controlled_perturbations" / group_name / c
            gdir.mkdir(parents=True, exist_ok=True)
            for p, rel in base_by_class[c]:
                with Image.open(p) as im:
                    im_rgb = im.convert("RGB").resize((256, 256))
                    res = transform_fn(im_rgb, rng)
                    if isinstance(res, tuple):
                        out_im, tag = res
                    else:
                        out_im, tag = res, group_name
                dst = gdir / f"{p.stem}.jpg"
                out_im.save(dst, quality=95)
                manifest_rows.append(
                    {
                        "rel_path": dst.relative_to(CONFUSING_DIR).as_posix(),
                        "tier": "C_controlled",
                        "group": group_name,
                        "primary_label": c,
                        "secondary_label": "",
                        "perturbation": tag,
                        "origin_path": rel,
                        "source_dataset": v3_by_path.get(rel, {}).get("source_dataset", ""),
                        "original_label": v3_by_path.get(rel, {}).get("original_label", ""),
                        "notes": "",
                    }
                )

    print("Generating G1..G5 perturbations (360 images each)...", flush=True)
    save_perturbed_group("G1_optical_glare_desat", apply_specular_glare_and_desat)
    save_perturbed_group("G2_color_cast_grayscale", apply_color_cast_or_gray)
    save_perturbed_group("G3_blur_lowres_jpeg", apply_blur_lowres_jpeg)
    save_perturbed_group("G4_extreme_crop_closeup", apply_extreme_crop)
    save_perturbed_group("G5_orientation_flip_rot", apply_orientation_change)

    # G6: Multi-object collage (25 pairs x 6 primary classes = 150 images)
    print("Generating G6 multi-object collages (150 images)...", flush=True)
    confusing_pairs = {
        "plastic": ["glass", "metal", "trash"],
        "glass": ["plastic", "metal"],
        "metal": ["plastic", "glass"],
        "paper": ["cardboard", "trash"],
        "cardboard": ["paper", "plastic"],
        "trash": ["plastic", "paper", "metal"],
    }
    for c in CLASSES:
        gdir = CONFUSING_DIR / "C_controlled_perturbations" / "G6_multi_object_collage" / c
        gdir.mkdir(parents=True, exist_ok=True)
        for i in range(25):
            pa, rela = base_by_class[c][i]
            cb = rng.choice(confusing_pairs[c])
            pb, relb = rng.choice(base_by_class[cb])
            mode = "side_by_side" if i % 2 == 0 else "cutmix_center"
            with Image.open(pa) as ima, Image.open(pb) as imb:
                out_im = make_multi_object_collage(ima, imb, mode=mode)
            dst = gdir / f"{c}_{i:02d}_with_{cb}.jpg"
            out_im.save(dst, quality=95)
            manifest_rows.append(
                {
                    "rel_path": dst.relative_to(CONFUSING_DIR).as_posix(),
                    "tier": "C_controlled",
                    "group": "G6_multi_object_collage",
                    "primary_label": c,
                    "secondary_label": cb,
                    "perturbation": mode,
                    "origin_path": f"{rela} + {relb}",
                    "source_dataset": "collage_stage2_test",
                    "original_label": "",
                    "notes": "Multi-object image: Top-2 covers primary+secondary",
                }
            )

    # G7: Counterfactual Background Swap (TrashNet white-bg objects -> landfill/outdoor/white/bg-only)
    print("Generating G7 counterfactual background swaps...", flush=True)
    tn_root = PROJECT_ROOT / "data" / "raw" / "trashnet"
    # Gather landfill/outdoor background textures from RealWaste & CLICK crops? Use outer borders / landfill scenes
    rw_trash_paths = [
        v3_root / r["filename"]
        for r in manifest_v3
        if r["source_dataset"] == "realwaste_uci" and r["label"] == "trash"
    ]
    click_trash_paths = [
        v3_root / r["filename"]
        for r in manifest_v3
        if r["source_dataset"] == "click_trash_mendeley" and r["label"] == "trash"
    ]
    rng.shuffle(rw_trash_paths)
    rng.shuffle(click_trash_paths)
    # Use Imagenette outdoor textures (blurred slightly) as natural non-trash backgrounds
    gen_bg_paths = list((IMAGENETTE_ROOT / "val" / "n03028079").glob("*")) + list(
        (IMAGENETTE_ROOT / "val" / "n01440764").glob("*")
    )
    rng.shuffle(gen_bg_paths)

    bg_swap_dir = CONFUSING_DIR / "C_controlled_perturbations" / "G7_counterfactual_bg_swap"
    bg_orig_dir = CONFUSING_DIR / "C_controlled_perturbations" / "G7_bg_orig_white"
    bg_only_dir = CONFUSING_DIR / "C_controlled_perturbations" / "G7_bg_only_mask"
    for d in [bg_swap_dir, bg_orig_dir, bg_only_dir]:
        for c in CLASSES:
            (d / c).mkdir(parents=True, exist_ok=True)

    bg_swap_samples = []
    for c in CLASSES:
        files = sorted((tn_root / c).glob("*.jpg"))
        rng.shuffle(files)
        for i, p in enumerate(files[:30]):
            with Image.open(p) as im:
                fg = np.asarray(im.convert("RGB").resize((256, 256)))
            mask = extract_white_bg_foreground(fg)
            # Save original white-bg reference
            dst_orig = bg_orig_dir / c / p.name
            Image.fromarray(fg).save(dst_orig, quality=95)
            manifest_rows.append(
                {
                    "rel_path": dst_orig.relative_to(CONFUSING_DIR).as_posix(),
                    "tier": "C_controlled",
                    "group": "G7_bg_orig_white",
                    "primary_label": c,
                    "secondary_label": "",
                    "perturbation": "orig_white_bg",
                    "origin_path": p.relative_to(PROJECT_ROOT).as_posix(),
                    "source_dataset": "trashnet",
                    "original_label": c,
                    "notes": "Paired TrashNet white-bg baseline for G7 swap",
                }
            )
            # Save background-swap onto heavily blurred/cropped landfill/outdoor scene (tests shortcut!)
            bg_src = rw_trash_paths[i % len(rw_trash_paths)] if i < 20 else click_trash_paths[i % len(click_trash_paths)]
            bg_tag = "landfill_realwaste_bg" if i < 20 else "outdoor_click_bg"
            with Image.open(bg_src) as bim:
                bg_arr = np.asarray(bim.convert("RGB").resize((256, 256)))
                # Crop a corner/region or lightly blur so it acts as background texture, not a competing object
                bg_arr = cv2.GaussianBlur(bg_arr, (11, 11), 3.0)
            swapped = composite_on_background(fg, mask, bg_arr)
            dst_swap = bg_swap_dir / c / f"{p.stem}_{bg_tag}.jpg"
            swapped.save(dst_swap, quality=95)
            manifest_rows.append(
                {
                    "rel_path": dst_swap.relative_to(CONFUSING_DIR).as_posix(),
                    "tier": "C_controlled",
                    "group": "G7_counterfactual_bg_swap",
                    "primary_label": c,
                    "secondary_label": "trash",
                    "perturbation": bg_tag,
                    "origin_path": f"{p.relative_to(PROJECT_ROOT).as_posix()} | bg={bg_src.name}",
                    "source_dataset": "trashnet+realwaste_bg",
                    "original_label": c,
                    "notes": "Counterfactual swap: does landfill bg flip recyclable -> trash?",
                }
            )
            # Save bg-only (foreground replaced by mean gray)
            gray_fg = np.full_like(fg, 128)
            bg_only = composite_on_background(gray_fg, mask, bg_arr)
            dst_bgo = bg_only_dir / c / f"{p.stem}_bgonly.jpg"
            bg_only.save(dst_bgo, quality=95)
            bg_swap_samples.append((Image.fromarray(fg), swapped, c, bg_tag))

    # G8: OOD / Non-waste images (Imagenette-6 val, 40 images per class = 240 OOD)
    print("Building G8 OOD non-waste set (240 Imagenette-6 val images)...", flush=True)
    ood_dir = CONFUSING_DIR / "C_controlled_perturbations" / "G8_ood_non_waste"
    ood_dir.mkdir(parents=True, exist_ok=True)
    for wnid, cname in IMAGENETTE_6_MAP.items():
        files = sorted((IMAGENETTE_ROOT / "val" / wnid).glob("*"))
        rng.shuffle(files)
        for p in files[:40]:
            dst = ood_dir / f"{cname}_{p.stem}.jpg"
            with Image.open(p) as im:
                im.convert("RGB").resize((256, 256)).save(dst, quality=95)
            manifest_rows.append(
                {
                    "rel_path": dst.relative_to(CONFUSING_DIR).as_posix(),
                    "tier": "C_controlled",
                    "group": "G8_ood_non_waste",
                    "primary_label": "ood_non_waste",
                    "secondary_label": cname,
                    "perturbation": "ood_imagenet",
                    "origin_path": p.relative_to(PROJECT_ROOT).as_posix(),
                    "source_dataset": "imagenette_val",
                    "original_label": cname,
                    "notes": "Non-waste image to test 60% alert & AUROC",
                }
            )

    # Write master manifest
    manifest_path = CONFUSING_DIR / "manifest_confusing.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    # Create a clean visual showcase grid of the confusing dataset groups!
    showcase_groups = [
        ("G0_clean_ref", "G0: Clean Ref\n(Baseline đúng)"),
        ("G1_optical_glare_desat", "G1: Lóa sáng &\nGiảm bão hòa"),
        ("G2_color_cast_grayscale", "G2: Mất màu /\nÁm màu"),
        ("G3_blur_lowres_jpeg", "G3: Mờ / Nén\nJPEG nặng"),
        ("G4_extreme_crop_closeup", "G4: Cận cảnh\n(mất khối 3D)"),
        ("G5_orientation_flip_rot", "G5: Lật dọc /\nXoay 90–180°"),
        ("G6_multi_object_collage", "G6: Đa vật thể\n(Collage)"),
        ("G7_counterfactual_bg_swap", "G7: Đổi nền\nbãi rác"),
        ("G8_ood_non_waste", "G8: OOD\n(Ngoài rác)"),
    ]
    fig, axes = plt.subplots(3, 9, figsize=(16.5, 5.8))
    for col, (gname, gtitle) in enumerate(showcase_groups):
        gdir = CONFUSING_DIR / "C_controlled_perturbations" / gname
        imgs = sorted(gdir.rglob("*.jpg"))
        rng.shuffle(imgs)
        for row in range(3):
            ax = axes[row, col]
            if row < len(imgs):
                ax.imshow(Image.open(imgs[row]))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if row == 0:
                ax.set_title(gtitle, fontsize=8.5, fontweight="bold")
    fig.suptitle(
        "Minh họa Bộ Dữ liệu Kiểm thử Gây Nhầm Lẫn (confusing_waste_v1 — Tầng C: Biến đổi Có Kiểm soát)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig_out = PROJECT_ROOT / "results" / "domain_experiments" / "confusing_dataset_showcase.png"
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Summary JSON
    counts = {}
    for r in manifest_rows:
        counts[r["group"]] = counts.get(r["group"], 0) + 1
    summary = {"total_images": len(manifest_rows), "counts_by_group": counts, "existing_real_demo_overlap": audit_extra}
    save_json_clean(summary, CONFUSING_DIR / "summary.json")
    print("DONE! Saved confusing_waste_v1:", summary, flush=True)


if __name__ == "__main__":
    main()
