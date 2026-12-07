from __future__ import annotations

import concurrent.futures
import argparse
import csv
import hashlib
import io
import json
import random
import re
import struct
import threading
import urllib.request
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "data/processed/trashnet6_curated_rebuilt"
V2 = ROOT / "data/processed/waste_verified_context_v2"
NEXTECH = ROOT / "data/external_sources/nextech14_waste_inner.zip"
CLICK_URL = "https://huggingface.co/datasets/manjt/click_trash_dataset/resolve/main/data.zip"
CLICK_SIZE = 5_571_902_652
OUT = ROOT / "data/raw/waste_merged_paper_trash_v3"
METADATA_OUT = ROOT / "report/dataset_metadata/waste_merged_paper_trash_v3_rebuilt"
LABELS = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PAPER_EXCLUDE = {"S_Tetra Pak", "paper_cups", "E_Paper Cups", "styrofoam_cups", "styrofoam_food_containers"}
TRASH_EXCLUDE = {"A_Foods", "H_Porcelin"}
CLICK_LICENSE = "CC BY 4.0 (Mendeley Data record)"
NEXTECH_LICENSE = "CC BY-NC 4.0"


class RangeReader:
    def __init__(self):
        self.pos = 0
        self.cache: dict[int, bytes] = {}

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, pos, whence=0):
        self.pos = pos if whence == 0 else self.pos + pos if whence == 1 else CLICK_SIZE + pos
        return self.pos

    def tell(self):
        return self.pos

    def read(self, length=-1):
        if length < 0:
            length = CLICK_SIZE - self.pos
        end = min(self.pos + length, CLICK_SIZE)
        result = bytearray()
        while self.pos < end:
            start = self.pos // 1_048_576 * 1_048_576
            stop = min(start + 1_048_576, CLICK_SIZE)
            if start not in self.cache:
                request = urllib.request.Request(CLICK_URL, headers={"Range": f"bytes={start}-{stop-1}"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    self.cache[start] = response.read()
            block = self.cache[start]
            take = min(end - self.pos, start + len(block) - self.pos)
            result.extend(block[self.pos-start:self.pos-start+take])
            self.pos += take
        return bytes(result)


def phash(data: bytes) -> int:
    image = Image.open(io.BytesIO(data)).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    values = cv2.dct(np.asarray(image, dtype=np.float32))[:8, :8].flatten()[1:]
    median = float(np.median(values))
    return sum(1 << index for index, value in enumerate(values) if value > median)


def square256(data: bytes) -> bytes:
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    image.thumbnail((256, 256), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (256, 256), (0, 0, 0))
    canvas.paste(image, ((256-image.width)//2, (256-image.height)//2))
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def validate_manifest_tree(dataset_dir: Path, rows, dataset_name: str) -> None:
    expected = {row["filename"] for row in rows}
    actual = {
        path.relative_to(dataset_dir).as_posix()
        for label in LABELS
        for path in (dataset_dir / label).rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    }
    if expected != actual:
        missing, untracked = sorted(expected-actual), sorted(actual-expected)
        raise RuntimeError(f"{dataset_name} manifest mismatch: missing={missing[:5]}, untracked={untracked[:5]}")


def parse_click(archive):
    wanted_names = {"crumbled paper", "paper cup", "paper pack"}
    records = {}
    trash_names = set()
    paper_scenes = set()
    for name in archive.namelist():
        if not name.startswith("multi class/annotations/instances_") or not name.endswith(".json"):
            continue
        doc = json.loads(archive.read(name))
        cats = {c["id"]: c["name"] for c in doc["categories"]}
        paper_ids = {i for i, label in cats.items() if label.lower() in wanted_names}
        imgmap = {im["id"]: im for im in doc["images"]}
        for ann in doc["annotations"]:
            image = imgmap[ann["image_id"]]
            filename = image["file_name"]
            trash_names.add(filename)
            if ann["category_id"] not in paper_ids:
                continue
            paper_scenes.add(filename)
            x, y, w, h = ann["bbox"]
            if w < 32 or h < 32:
                continue
            ratio = w*h/(image["width"]*image["height"])
            current = records.get(filename)
            if current is None or ratio > current[0]:
                records[filename] = (ratio, x, y, w, h, cats[ann["category_id"]])
    return records, trash_names - paper_scenes


def fetch_signed_url():
    request = urllib.request.Request(CLICK_URL, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        response.read()
        return response.geturl()


def fetch_member(signed_url: str, info: zipfile.ZipInfo):
    header_request = urllib.request.Request(signed_url, headers={"Range": f"bytes={info.header_offset}-{info.header_offset+511}"})
    with urllib.request.urlopen(header_request, timeout=90) as response:
        header = response.read()
    fields = struct.unpack("<4s5H3I2H", header[:30])
    if fields[0] != b"PK\x03\x04":
        raise ValueError(f"Bad local ZIP header: {info.filename}")
    name_len, extra_len = fields[-2], fields[-1]
    start = info.header_offset + 30 + name_len + extra_len
    end = start + info.compress_size - 1
    request = urllib.request.Request(signed_url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=180) as response:
        packed = response.read()
    if info.compress_type == zipfile.ZIP_STORED:
        raw = packed
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompress(packed, -15)
    else:
        raise ValueError(f"Unsupported compression {info.compress_type}: {info.filename}")
    if len(raw) != info.file_size or (zlib.crc32(raw) & 0xFFFFFFFF) != info.CRC:
        raise ValueError(f"ZIP integrity check failed: {info.filename}")
    return raw


def main():
    parser = argparse.ArgumentParser(description="Merge paper/trash sources into the curated legacy dataset.")
    parser.add_argument("--base-dataset", type=Path, default=OLD, help="Dataset folder with class directories and manifest.csv")
    parser.add_argument("--verified-dataset", type=Path, default=V2, help="Intermediate landfill/facility dataset with manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=OUT, help="Image-only output folder; existing folders are never overwritten")
    parser.add_argument("--metadata-dir", type=Path, default=METADATA_OUT, help="Metadata output outside data/; existing folders are never overwritten")
    args = parser.parse_args()
    base_dir = args.base_dataset if args.base_dataset.is_absolute() else ROOT / args.base_dataset
    verified_dir = args.verified_dataset if args.verified_dataset.is_absolute() else ROOT / args.verified_dataset
    out_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    metadata_dir = args.metadata_dir if args.metadata_dir.is_absolute() else ROOT / args.metadata_dir
    if not (base_dir / "manifest.csv").is_file():
        raise FileNotFoundError(f"Base dataset manifest not found: {base_dir / 'manifest.csv'}")
    if not (verified_dir / "manifest.csv").is_file():
        raise FileNotFoundError(f"Verified dataset manifest not found: {verified_dir / 'manifest.csv'}")
    old_rows = read_csv(base_dir / "manifest.csv")
    v2_rows = read_csv(verified_dir / "manifest.csv")
    validate_manifest_tree(base_dir, old_rows, "Base dataset")
    validate_manifest_tree(verified_dir, v2_rows, "Verified intermediate dataset")
    if out_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {out_dir}")
    if metadata_dir.exists():
        raise SystemExit(f"Refusing to overwrite existing metadata: {metadata_dir}")
    out_dir.mkdir(parents=True)
    for label in LABELS:
        (out_dir / label).mkdir()
    rows = []
    hashes_by_label = {label: [] for label in LABELS}
    next_id = Counter()

    def add(label, source_bytes, *, source_dataset, source_label, source_file, source_split="", license, source_url, context, original_label="", crop_note="", preserve_output=False):
        source_hash = hashlib.sha256(source_bytes).hexdigest()
        source_phash = phash(source_bytes)
        deduplicate = label in {"paper", "trash"}
        nearest = min(((source_phash ^ candidate).bit_count() for candidate in hashes_by_label[label]), default=64) if deduplicate else 64
        if deduplicate and nearest <= 5:
            return False
        output_bytes = source_bytes if preserve_output else square256(source_bytes)
        output_hash = hashlib.sha256(output_bytes).hexdigest()
        next_id[label] += 1
        filename = f"{label}_{next_id[label]:06d}.jpg"
        (out_dir / label / filename).write_bytes(output_bytes)
        if deduplicate:
            hashes_by_label[label].append(source_phash)
        rows.append({"filename":f"{label}/{filename}","label":label,"source_dataset":source_dataset,"source_label":source_label,"original_label":original_label,"source_split":source_split,"source_file":source_file,"license":license,"source_url":source_url,"image_context":context,"source_sha256":source_hash,"source_phash63_hex":f"{source_phash:016x}","output_sha256":output_hash,"min_prior_same_class_phash_distance":nearest,"filter_note":crop_note})
        return True

    for row in old_rows:
        label = row["label"]
        if label == "paper" and row["original_label"] in PAPER_EXCLUDE:
            continue
        if label == "trash" and row["original_label"] in TRASH_EXCLUDE:
            continue
        source_path = base_dir / row["filename"]
        data = source_path.read_bytes()
        add(label,data,source_dataset=row["source_dataset"],source_label=row["original_label"],original_label=row["original_label"],source_file=row["filename"],source_split=row.get("source_split",""),license="Original curated dataset; see source report",source_url="",context="retained from old dataset",crop_note="Old curated image retained",preserve_output=True)

    for row in v2_rows:
        if row["label"] not in {"paper", "trash"}:
            continue
        data = (verified_dir / row["filename"]).read_bytes()
        add(row["label"],data,source_dataset=row["source_dataset"],source_label=row["source_label"],source_file=row["source_file"],license=row["license"],source_url=row["source_url"],context=row["image_context"],crop_note="Verified landfill/facility image; previous exclusions applied",preserve_output=True)

    nextech = zipfile.ZipFile(NEXTECH)
    for info in nextech.infolist():
        if not info.filename.lower().endswith((".jpg", ".jpeg", ".png")) or "_aug" in info.filename.lower():
            continue
        base = Path(info.filename).name.lower()
        match = re.match(r"(paper|trash)-\d+\.(?:jpg|jpeg|png)$", base)
        if not match:
            continue
        label = match.group(1)
        data = nextech.read(info)
        add(label,data,source_dataset="nextech14_mendeley",source_label=label,source_file=info.filename,source_split=info.filename.split("/")[1],license=NEXTECH_LICENSE,source_url="https://data.mendeley.com/datasets/p6hgv27jh4/1",context="source dataset waste classification; original non-augmentation file",crop_note="Augmentation filename variants excluded")

    archive = zipfile.ZipFile(RangeReader())
    paper_records, trash_files = parse_click(archive)
    infos = {item.filename.split("/")[-1]:item for item in archive.infolist() if item.filename.startswith("images/") and item.file_size}
    selected = {}
    for filename, bbox in paper_records.items():
        if filename in infos:
            selected[filename] = ("paper", bbox)
    # Add a representative set of litter scenes without a paper annotation to trash.
    trash_sample = random.Random(42).sample(sorted(trash_files), min(160, len(trash_files)))
    for filename in trash_sample:
        if filename in infos:
            selected[filename] = ("trash", None)
    signed_url = fetch_signed_url()
    print(f"CLICK selected {len(selected)} images (paper crops {len(paper_records)}, trash scenes 160); downloading in parallel", flush=True)
    infos_to_fetch = [(name, infos[name], selected[name]) for name in selected]
    lock = threading.Lock()
    completed = 0

    def process(item):
        nonlocal completed
        name, info, (label, bbox) = item
        raw = fetch_member(signed_url, info)
        if label == "paper":
            image = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
            ratio, x, y, w, h, sublabel = bbox
            pad_x, pad_y = int(w*0.08), int(h*0.08)
            x0, y0 = max(0,int(x)-pad_x), max(0,int(y)-pad_y)
            x1, y1 = min(image.width,int(x+w)+pad_x), min(image.height,int(y+h)+pad_y)
            crop_buffer = io.BytesIO()
            image.crop((x0,y0,x1,y1)).save(crop_buffer,format="JPEG",quality=95)
            data = crop_buffer.getvalue()
            note = f"CLICK instance crop, bbox ratio={ratio:.6f}; class={sublabel}; padding=8%"
            source_label = sublabel
        else:
            data = raw
            note = "CLICK annotated litter scene, non-paper material scene"
            source_label = "trash"
        result = (label,data,source_label,name,note)
        with lock:
            completed += 1
            if completed % 25 == 0:
                print(f"downloaded {completed}/{len(infos_to_fetch)} CLICK images", flush=True)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for label,data,source_label,name,note in pool.map(process, infos_to_fetch):
            add(label,data,source_dataset="click_trash_mendeley",source_label=source_label,source_file=f"images/{name}",source_split="",license=CLICK_LICENSE,source_url="https://data.mendeley.com/datasets/htcvvz6fm2/1",context="outdoor litter on ground; manually verified polygons",crop_note=note)

    metadata_dir.mkdir(parents=True)
    manifest = metadata_dir / "manifest.csv"
    with manifest.open("w",encoding="utf-8-sig",newline="") as handle:
        writer = csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    counts = Counter(row["label"] for row in rows)
    actual_count = sum(1 for label in LABELS for path in (out_dir/label).iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    output_hashes = [row["output_sha256"] for row in rows]
    if actual_count != len(rows) or len(output_hashes) != len(set(output_hashes)):
        raise RuntimeError(f"Output validation failed: files={actual_count}, manifest={len(rows)}, unique output hashes={len(set(output_hashes))}")
    if min(counts[label] for label in ("paper", "trash")) < 3500:
        raise RuntimeError(f"Target minimum not met after filtering: paper={counts['paper']}, trash={counts['trash']}")
    report = {
        "dataset":"waste_merged_paper_trash_v3",
        "base_dataset_dir":str(base_dir.relative_to(ROOT)) if base_dir.is_relative_to(ROOT) else str(base_dir),
        "verified_dataset_dir":str(verified_dir.relative_to(ROOT)) if verified_dir.is_relative_to(ROOT) else str(verified_dir),
        "output_dir":str(out_dir.relative_to(ROOT)) if out_dir.is_relative_to(ROOT) else str(out_dir),
        "metadata_dir":str(metadata_dir.relative_to(ROOT)) if metadata_dir.is_relative_to(ROOT) else str(metadata_dir),
        "target_minimum_per_class":3500,
        "total_images":len(rows),
        "counts":dict(counts),
        "removed_old_subclasses":{"paper":sorted(PAPER_EXCLUDE),"trash":sorted(TRASH_EXCLUDE)},
        "phash_hamming_dedup_threshold":5,
        "nextech_augmentation_variants":"excluded by filename suffix _aug",
        "click_paper_source_scenes":len(paper_records),
        "click_trash_source_scenes_selected":160,
        "click_paper_crops_kept":sum(1 for row in rows if row["source_dataset"]=="click_trash_mendeley" and row["label"]=="paper"),
        "click_trash_images_kept":sum(1 for row in rows if row["source_dataset"]=="click_trash_mendeley" and row["label"]=="trash"),
        "nextech_kept":{"paper":sum(1 for row in rows if row["source_dataset"]=="nextech14_mendeley" and row["label"]=="paper"),"trash":sum(1 for row in rows if row["source_dataset"]=="nextech14_mendeley" and row["label"]=="trash")},
        "licenses":"Mixed: old curated sources, CC BY 4.0 RealWaste/Mendeley/CLICK, CC BY-NC 4.0 NexTech14. Non-commercial restriction applies to NexTech14-derived items. CLICK Mendeley record says CC BY 4.0 while the mirrored archive README says license to be added; verify source record before redistribution.",
        "source_attribution":["UCI RealWaste, https://archive.ics.uci.edu/dataset/908/realwaste","Mendeley Recyclable Waste, https://data.mendeley.com/datasets/h5pxbsdz4m/1","Mendeley NexTech14, https://data.mendeley.com/datasets/p6hgv27jh4/1","Mendeley CLICK Trash, https://data.mendeley.com/datasets/htcvvz6fm2/1"]
    }
    (metadata_dir/"dataset_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    readme = ["# Merged waste dataset — paper/trash supplement", "", "This dataset retains the old curated classes, removes the agreed noisy paper/trash subgroups, and adds only paper/trash from RealWaste, the Calheta facility subset, NexTech14, and CLICK.", "", "| Class | Images | Gap to 3,500 |", "|---|---:|---:|"]
    for label in LABELS:
        readme.append(f"| {label} | {counts[label]} | {max(0,3500-counts[label])} |")
    readme += ["", "CLICK paper crops come from manually reviewed instance polygons; CLICK trash additions are annotated outdoor litter scenes without paper annotations. NexTech14 augmentation variants were excluded. Exact and near duplicates within each target class were filtered by source pHash (Hamming distance ≤5).", "", "Licenses are mixed. NexTech14-derived images carry CC BY-NC 4.0 and a non-commercial restriction. The Mendeley CLICK record says CC BY 4.0 while the mirrored archive README says license to be added; verify the source record before redistribution. Per-image source, license, source/crop hashes and filtering notes are in manifest.csv. See dataset_report.json for class and source totals."]
    (metadata_dir/"README.md").write_text("\n".join(readme)+"\n",encoding="utf-8")
    print("FINAL COUNTS",json.dumps(dict(counts),ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
