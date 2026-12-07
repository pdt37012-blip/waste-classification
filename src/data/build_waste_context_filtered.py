"""Build a conservative, context-filtered waste dataset without touching raw data."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "processed" / "trashnet6_curated_rebuilt"
DEST = ROOT / "data" / "processed" / "waste_context_filtered_v1"
MENDELEY_ZIP = ROOT / "data" / "external_sources" / "mendeley_recyclable_waste_v1.zip"
MANIFEST = SOURCE / "manifest.csv"
ALLOWED_CONTEXTS = {"real_world", "landfill"}
EXCLUDE_LABELS = {
    # These source labels contain meals, fresh ingredients, clean dishes, or
    # non-municipal animal remains, so they cannot safely represent residual waste.
    "trash": {"A_Foods", "H_Porcelin", "B_Animal Dead Body", "food_waste", "biological"},
    # Composite beverage/food packaging is not a reliable paper-only label.
    "paper": {"S_Tetra Pak", "paper_cups", "E_Paper Cups", "styrofoam_cups", "styrofoam_food_containers"},
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def phash(data: bytes) -> int:
    image = Image.open(io.BytesIO(data)).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    transformed = cv2.dct(np.asarray(image, dtype=np.float32))[:8, :8]
    values = transformed.flatten()[1:]
    median = float(np.median(values))
    return sum((1 << bit) for bit, value in enumerate(values) if value > median)


def main() -> None:
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8-sig", newline="")))
    decisions = []
    for row in rows:
        excluded_label = row["original_label"] in EXCLUDE_LABELS.get(row["label"], set())
        if excluded_label:
            decision, reason = "exclude", "source label is outside the waste/material scope"
        elif row["image_context"] not in ALLOWED_CONTEXTS:
            decision, reason = "quarantine", "no real_world/landfill context recorded"
        else:
            decision, reason = "keep", "allowed context and label policy"
        decisions.append({
            "source_file": row["filename"],
            "label": row["label"],
            "original_label": row["original_label"],
            "image_context": row["image_context"],
            "source_dataset": row["source_dataset"],
            "decision": decision,
            "reason": reason,
        })
    chosen = [
        row for row in rows
        if row["image_context"] in ALLOWED_CONTEXTS
        and row["original_label"] not in EXCLUDE_LABELS.get(row["label"], set())
    ]
    if DEST.exists():
        raise SystemExit(f"Output already exists; move it aside before rebuilding: {DEST}")
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / "screening_decisions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(decisions[0]))
        writer.writeheader()
        writer.writerows(decisions)
    for label in sorted({row["label"] for row in chosen}):
        (DEST / label).mkdir(parents=True, exist_ok=True)

    out_rows = []
    counters: Counter[str] = Counter()
    existing_source_hashes = {row["source_sha256"] for row in chosen}
    existing_phashes = [int(row["source_phash63_hex"], 16) for row in chosen]
    for row in chosen:
        counters[row["label"]] += 1
        source_path = SOURCE / Path(row["filename"])
        out_name = f"{row['label']}_{counters[row['label']]:06d}.jpg"
        target = DEST / row["label"] / out_name
        shutil.copy2(source_path, target)
        out_rows.append({
            "filename": f"{row['label']}/{out_name}",
            "label": row["label"],
            "source_dataset": row["source_dataset"],
            "original_label": row["original_label"],
            "image_context": row["image_context"],
            "license_note": (
                "CC BY 4.0; UCI RealWaste"
                if row["source_dataset"] == "realwaste_uci"
                else "MIT declared by TrashBusters/combined; upstream image-level rights not independently verified"
            ),
            "source_file": row["filename"],
            "source_sha256": row["source_sha256"],
            "output_sha256": sha256(target),
            "filter_decision": "keep_context_and_label_policy",
        })

    external_decisions = []
    external_added = Counter()
    if MENDELEY_ZIP.exists():
        category_map = {
            "Cardboard": "cardboard", "Glass": "glass", "Metal": "metal",
            "Paper": "paper", "Plastic": "plastic",
        }
        external_hashes = set()
        external_phashes = []
        with zipfile.ZipFile(MENDELEY_ZIP) as archive:
            paths = [name for name in archive.namelist() if name.lower().endswith((".jpg", ".jpeg", ".png"))]
            for path in paths:
                parts = path.split("/")
                if len(parts) < 6 or parts[3] != "Calheta Waste Management Facility":
                    external_decisions.append({"source_file": path, "decision": "exclude", "reason": "not photographed at the waste-management facility"})
                    continue
                label = category_map.get(parts[4])
                if not label:
                    external_decisions.append({"source_file": path, "decision": "exclude", "reason": "unmapped source class"})
                    continue
                data = archive.read(path)
                source_hash = hashlib.sha256(data).hexdigest()
                image_hash = phash(data)
                if source_hash in existing_source_hashes or source_hash in external_hashes:
                    external_decisions.append({"source_file": path, "decision": "exclude", "reason": "exact duplicate"})
                    continue
                if any((image_hash ^ other).bit_count() <= 2 for other in existing_phashes + external_phashes):
                    external_decisions.append({"source_file": path, "decision": "exclude", "reason": "near duplicate within pHash distance 2/63"})
                    continue
                counters[label] += 1
                out_name = f"{label}_{counters[label]:06d}.jpg"
                target = DEST / label / out_name
                image = Image.open(io.BytesIO(data)).convert("RGB")
                image = ImageOps.pad(image, (256, 256), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
                image.save(target, format="JPEG", quality=95, optimize=True, subsampling=0)
                output_hash = sha256(target)
                external_hashes.add(source_hash)
                external_phashes.append(image_hash)
                external_added[label] += 1
                external_decisions.append({"source_file": path, "decision": "keep", "reason": "waste-management-facility photo; unique after exact and pHash screening"})
                out_rows.append({
                    "filename": f"{label}/{out_name}",
                    "label": label,
                    "source_dataset": "recyclable_waste_image_dataset_mendeley_v1",
                    "original_label": parts[4],
                    "image_context": "waste_management_facility",
                    "license_note": "CC BY 4.0; Alves, Mendeley Data v1, DOI 10.17632/h5pxbsdz4m.1",
                    "source_file": path,
                    "source_sha256": source_hash,
                    "source_phash63_hex": f"{image_hash:016x}",
                    "output_sha256": output_hash,
                    "filter_decision": "keep_facility_context_and_unique",
                })

    columns = list(dict.fromkeys(key for row in out_rows for key in row))
    with (DEST / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(out_rows)
    if external_decisions:
        with (DEST / "external_source_decisions.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["source_file", "decision", "reason"])
            writer.writeheader()
            writer.writerows(external_decisions)
    counts = Counter(row["label"] for row in out_rows)
    summary = {
        "version": 1,
        "purpose": "conservative subset with real_world or landfill context",
        "source_manifest": "data/processed/trashnet6_curated_rebuilt/manifest.csv",
        "allowed_contexts": sorted(ALLOWED_CONTEXTS),
        "excluded_original_labels": {k: sorted(v) for k, v in EXCLUDE_LABELS.items()},
        "external_added_by_class": dict(sorted(external_added.items())),
        "external_source_decision_counts": dict(Counter(row["decision"] for row in external_decisions)),
        "count_per_class": dict(sorted(counts.items())),
        "total_images": len(out_rows),
        "minimum_per_class": min(counts.values()) if counts else 0,
        "target_minimum": 3500,
        "target_met": bool(counts) and min(counts.values()) >= 3500,
        "limitations": [
            "Context metadata is a screening signal, not manual image-by-image confirmation.",
            "MIT is the aggregate dataset card declaration; upstream image-level rights were not independently verified.",
            "Original data under data/raw was left unchanged.",
        ],
    }
    (DEST / "dataset_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (DEST / "README.md").write_text(
        "# Waste context-filtered dataset v1\n\n"
        "Built as a separate copy from `data/processed/trashnet6_curated_rebuilt`; raw files remain untouched. "
        "Kept only `real_world`/`landfill` contexts and removed source-label groups that clearly "
        "contain meals/fresh food, clean porcelain tableware, non-municipal animal remains, or "
        "composite packaging mislabeled as paper. Review `manifest.csv` and `dataset_report.json` "
        "for per-image provenance, filtering, counts, and license caveats. Context metadata is not "
        "a substitute for human review of each image. The current sources do not meet 3,500 unique "
        "images in every class after this conservative screen.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
