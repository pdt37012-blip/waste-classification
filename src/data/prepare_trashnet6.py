#!/usr/bin/env python3
"""Download, deduplicate, balance, and export TrashBusters/combined."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sys
import time
import urllib.request
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "data" / "external_sources" / ".trash6_work"
OUT = ROOT / "data" / "processed" / "trashnet6_curated_256_staging"
FINAL_OUT = ROOT / "data" / "processed" / "trashnet6_curated_rebuilt"
if (ROOT / ".dataset_tools").is_dir():
    sys.path.insert(0, str(ROOT / ".dataset_tools"))
REPO = "https://huggingface.co/datasets/TrashBusters/combined/resolve/main/data/{}"
REALWASTE_CARD_URL = "https://archive.ics.uci.edu/dataset/908/realwaste"
REALWASTE_MIRROR = "https://huggingface.co/datasets/shahzaibvohra/realwaste"
LABELS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SPLITS = ["train", "validation", "test"]
SPLIT_PRIORITY = {"test": 0, "validation": 1, "train": 2, "supplemental": 3}


def import_deps():
    try:
        import cv2
        import numpy as np
        import pyarrow.parquet as pq
        from PIL import Image
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency. Install with: python -m pip install pyarrow pillow numpy opencv-python"
        ) from exc
    return cv2, np, pq, Image


def download(name: str, dst: Path) -> None:
    download_url(REPO.format(name), dst, name)


def download_url(url: str, dst: Path, name: str) -> None:
    if dst.exists() and dst.stat().st_size:
        print(f"Using cached {name} ({dst.stat().st_size:,} bytes)", flush=True)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "trashnet6-curator/1.0"}
    head = urllib.request.urlopen(urllib.request.Request(url, headers=headers, method="HEAD"), timeout=90)
    total = int(head.headers.get("Content-Length", "0"))
    if not total:
        probe = urllib.request.Request(url, headers={**headers, "Range": "bytes=0-0"})
        with urllib.request.urlopen(probe, timeout=90) as response:
            content_range = response.headers.get("Content-Range", "")
            if response.status == 206 and "/" in content_range:
                total = int(content_range.rsplit("/", 1)[1])
            else:
                total = int(response.headers.get("Content-Length", "0"))
    temp = dst.with_suffix(dst.suffix + ".part")
    if not total:
        print(f"Downloading {name} (server does not provide size or byte ranges)", flush=True)
        request = urllib.request.Request(url, headers=headers)
        received = 0
        last_print = time.monotonic()
        with urllib.request.urlopen(request, timeout=180) as response, temp.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
                received += len(chunk)
                if time.monotonic() - last_print > 5:
                    print(f"  {received:,} bytes", flush=True)
                    last_print = time.monotonic()
        temp.replace(dst)
        print(f"  Saved {dst.stat().st_size:,} bytes", flush=True)
        return
    chunk_size = 16 * 1024 * 1024
    chunks = [(start, min(start + chunk_size, total) - 1) for start in range(0, total, chunk_size)]
    chunk_dir = dst.parent / (dst.name + ".chunks")
    chunk_dir.mkdir(exist_ok=True)
    print(f"Downloading {name}", flush=True)
    def fetch(bounds):
        start, end = bounds
        part = chunk_dir / f"{start:012d}.part"
        expected = end - start + 1
        if part.exists() and part.stat().st_size == expected:
            return part
        request = urllib.request.Request(url, headers={**headers, "Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(request, timeout=180) as response:
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                raise RuntimeError(f"Server did not honor byte range {start}-{end} for {name}")
            with part.open("wb") as handle:
                shutil.copyfileobj(response, handle, length=1024 * 1024)
        if part.stat().st_size != expected:
            raise RuntimeError(f"Incomplete byte range {start}-{end} for {name}")
        return part

    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(fetch, bounds) for bounds in chunks]
        for future in as_completed(futures):
            future.result()
            done += 1
            if done % 4 == 0 or done == len(chunks):
                print(f"  completed {done}/{len(chunks)} ranges", flush=True)
    with temp.open("wb") as output:
        for start, _ in chunks:
            with (chunk_dir / f"{start:012d}.part").open("rb") as part:
                shutil.copyfileobj(part, output, length=1024 * 1024)
    if temp.stat().st_size != total:
        raise RuntimeError(f"Incomplete file {name}: {temp.stat().st_size}/{total}")
    temp.replace(dst)
    shutil.rmtree(chunk_dir)
    print(f"  Saved {dst.stat().st_size:,} bytes", flush=True)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class BKTree:
    def __init__(self):
        self.root = None

    def add(self, value: int, row_index: int) -> None:
        if self.root is None:
            self.root = [value, [row_index], {}]
            return
        node = self.root
        while True:
            distance = hamming(value, node[0])
            if distance == 0:
                node[1].append(row_index)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [row_index], {}]
                return
            node = node[2][distance]

    def query(self, value: int, radius: int):
        if self.root is None:
            return []
        found = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = hamming(value, node[0])
            if distance <= radius:
                found.extend(node[1])
            low, high = distance - radius, distance + radius
            pending.extend(child for edge, child in node[2].items() if low <= edge <= high)
        return found


def perceptual_hash(data: bytes, cv2, np, Image) -> int:
    import io
    image = Image.open(io.BytesIO(data)).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(image, dtype=np.float32)
    transformed = cv2.dct(pixels)[:8, :8]
    values = transformed.flatten()[1:]
    median = float(np.median(values))
    result = 0
    for bit, value in enumerate(values):
        if value > median:
            result |= 1 << bit
    return result


def get_realwaste_images(cv2, np, Image):
    """Fetch the compatible Cardboard and Glass files from the public HF mirror."""
    headers = {"User-Agent": "trashnet6-curator/1.0"}
    url = "https://huggingface.co/api/datasets/shahzaibvohra/realwaste/tree/main?recursive=true&expand=false"
    files = []
    while url:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=90) as response:
            page = json.loads(response.read())
            link_header = response.headers.get("Link", "")
        for entry in page:
            path = entry.get("path", "")
            if Path(path).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            stem = "".join(char.lower() for char in Path(path).stem if char.isalnum())
            label = "cardboard" if stem.startswith("cardboard") else "glass" if stem.startswith("glass") else None
            if label:
                files.append((path, label, entry.get("size", 0)))
        match = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
        url = match.group(1) if match else ""
    print(f"RealWaste compatible source candidates: {Counter(label for _, label, _ in files)}", flush=True)

    def fetch(entry):
        path, label, _ = entry
        asset_url = f"{REALWASTE_MIRROR}/resolve/main/{quote(path, safe='/')}"
        last_error = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(asset_url, headers=headers), timeout=90) as response:
                    return path, label, response.read()
            except Exception as exc:
                last_error = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Could not download RealWaste file {path}: {last_error}")

    output = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(fetch, entry) for entry in files]
        for index, future in enumerate(as_completed(futures), 1):
            path, label, data = future.result()
            try:
                phash = perceptual_hash(data, cv2, np, Image)
                fmt = Image.open(__import__("io").BytesIO(data)).format
            except Exception:
                continue
            ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(fmt, ".jpg")
            output.append({
                "split": "supplemental", "label": label, "label_id": LABELS.index(label),
                "source_dataset": "realwaste_uci", "original_label": Path(path).stem.rsplit("_", 1)[0],
                "image_context": "landfill", "bytes": data,
                "sha256": hashlib.sha256(data).hexdigest(), "phash": phash,
                "ext": ext, "keep": True, "removed_as": "",
            })
            if index % 200 == 0 or index == len(files):
                print(f"  downloaded {index}/{len(files)} RealWaste images", flush=True)
    return output


def choose_balanced(rows, counts, seed):
    minimum = min(counts.values())
    if minimum < 3500:
        raise RuntimeError(f"Deduplicated minimum class count is {minimum}, below required 3500")
    cap = math.floor(minimum * 1.10)
    rng = random.Random(seed)
    chosen = set()
    for label in LABELS:
        candidates = [i for i, row in enumerate(rows) if row["label"] == label and row["keep"]]
        total = len(candidates)
        target = min(total, cap)
        rng.shuffle(candidates)
        chosen.update(candidates[:target])
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phash-distance", type=int, default=2, help="Near-duplicate Hamming distance (default: 2/63)")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--output-dir", type=Path, default=FINAL_OUT, help="New output folder; existing folders are never overwritten")
    args = parser.parse_args()
    final_out = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if final_out.exists():
        raise SystemExit(f"Refusing to overwrite existing rebuilt dataset: {final_out}")
    cv2, np, pq, Image = import_deps()

    filenames = {
        "train": [f"train-0000{i}-of-00003.parquet" for i in range(3)],
        "validation": ["validation-00000-of-00001.parquet"],
        "test": ["test-00000-of-00001.parquet"],
    }
    for files in filenames.values():
        for filename in files:
            download(filename, WORK / "source" / filename)

    rows = []
    for split in ["test", "validation", "train"]:
        for filename in filenames[split]:
            path = WORK / "source" / filename
            print(f"Reading {filename}", flush=True)
            parquet = pq.ParquetFile(path)
            for batch in parquet.iter_batches(batch_size=128):
                columns = {name: batch.column(name).to_pylist() for name in batch.schema.names}
                for i, image in enumerate(columns["image"]):
                    image_data = image.get("bytes") if isinstance(image, dict) else None
                    if not image_data:
                        continue
                    label = columns["label_name"][i]
                    if label not in LABELS:
                        continue
                    try:
                        phash = perceptual_hash(image_data, cv2, np, Image)
                        fmt = Image.open(__import__("io").BytesIO(image_data)).format
                    except Exception:
                        continue
                    ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "BMP": ".bmp", "GIF": ".gif"}.get(fmt, ".jpg")
                    rows.append({
                        "split": split,
                        "label": label,
                        "label_id": LABELS.index(label),
                        "source_dataset": columns["source_dataset"][i],
                        "original_label": columns["original_label"][i],
                        "image_context": columns["image_context"][i],
                        "bytes": image_data,
                        "sha256": hashlib.sha256(image_data).hexdigest(),
                        "phash": phash,
                        "ext": ext,
                        "keep": True,
                        "removed_as": "",
                    })
            print(f"  Parsed rows so far: {len(rows):,}", flush=True)

    # Add compatible real-landfill images to restore the two under-represented classes.
    rows.extend(get_realwaste_images(cv2, np, Image))
    print(f"Rows including RealWaste candidates: {len(rows):,}", flush=True)

    original_count = len(rows)
    # Exact content duplicates first. Prefer test, then validation, then train.
    split_order = {"train": 0, "validation": 1, "test": 2, "supplemental": 3}
    def pair_key(left, right):
        if left == right:
            return f"within_{left}"
        return "|".join(sorted((left, right), key=lambda value: split_order[value]))
    exact_split_pairs = Counter()
    near_split_pairs = Counter()
    exact_source_pairs = Counter()
    near_source_pairs = Counter()
    exact_by_label = Counter()
    near_by_label = Counter()
    removed_by_source_split = Counter()
    exact_seen = {}
    for i, row in enumerate(rows):
        prior = exact_seen.get(row["sha256"])
        if prior is None:
            exact_seen[row["sha256"]] = i
        else:
            row["keep"] = False
            row["removed_as"] = "exact_sha256"
            keeper = rows[prior]
            exact_split_pairs[pair_key(keeper["split"], row["split"])] += 1
            exact_source_pairs["|".join(sorted((keeper["source_dataset"], row["source_dataset"])))] += 1
            exact_by_label[row["label"]] += 1
            removed_by_source_split[row["split"]] += 1
    exact_counts = Counter(row["label"] for row in rows if row["keep"])

    # Perceptual near-duplicates, compared across all classes and splits.
    tree = BKTree()
    near_removed = 0
    conflict_removed = 0
    for i, row in enumerate(rows):
        if not row["keep"]:
            continue
        matches = tree.query(row["phash"], args.phash_distance)
        if matches:
            row["keep"] = False
            row["removed_as"] = "near_phash"
            near_removed += 1
            keeper = rows[min(matches)]
            near_split_pairs[pair_key(keeper["split"], row["split"])] += 1
            near_source_pairs["|".join(sorted((keeper["source_dataset"], row["source_dataset"])))] += 1
            near_by_label[row["label"]] += 1
            removed_by_source_split[row["split"]] += 1
            if any(rows[j]["label"] != row["label"] for j in matches):
                conflict_removed += 1
        else:
            tree.add(row["phash"], i)

    dedup_counts = Counter(row["label"] for row in rows if row["keep"])
    print(f"Counts after exact SHA-256 dedup: {dict(exact_counts)}", flush=True)
    print(f"Counts after exact + pHash dedup: {dict(dedup_counts)}", flush=True)
    selected = choose_balanced(rows, dedup_counts, args.seed)
    selected_rows = [rows[i] for i in selected]
    final_counts = Counter(row["label"] for row in selected_rows)

    if OUT.exists():
        raise SystemExit(f"Staging output already exists: {OUT}. Remove that incomplete staging folder before rerunning.")
    for label in LABELS:
        (OUT / label).mkdir(parents=True, exist_ok=True)

    # One class directory per label; keep old split information only in the manifest.
    selected_rows.sort(key=lambda row: (LABELS.index(row["label"]), row["sha256"]))
    label_sequence = Counter()
    manifest_path = OUT / "manifest.csv"
    import csv
    import io
    from PIL import ImageOps
    output_hashes = set()
    post_resize_duplicates = 0
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "filename", "label", "label_id", "source_split", "source_dataset", "original_label",
            "image_context", "source_sha256", "source_phash63_hex", "output_sha256"
        ])
        writer.writeheader()
        for row in selected_rows:
            label_sequence[row["label"]] += 1
            filename = f"{row['label']}_{label_sequence[row['label']]:06d}.jpg"
            image = Image.open(io.BytesIO(row["bytes"])).convert("RGB")
            image = ImageOps.pad(image, (256, 256), method=Image.Resampling.LANCZOS, color=(0, 0, 0))
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=95, optimize=True, subsampling=0)
            output_bytes = output.getvalue()
            output_sha256 = hashlib.sha256(output_bytes).hexdigest()
            if output_sha256 in output_hashes:
                post_resize_duplicates += 1
            output_hashes.add(output_sha256)
            (OUT / row["label"] / filename).write_bytes(output_bytes)
            writer.writerow({
                "filename": f"{row['label']}/{filename}",
                "label": row["label"],
                "label_id": row["label_id"],
                "source_split": row["split"],
                "source_dataset": row["source_dataset"],
                "original_label": row["original_label"],
                "image_context": row["image_context"],
                "source_sha256": row["sha256"],
                "source_phash63_hex": f"{row['phash']:016x}",
                "output_sha256": output_sha256,
            })

    final_counts = Counter(row["label"] for row in selected_rows)
    image_count = sum(1 for path in OUT.glob("*/*") if path.is_file())
    if image_count != len(selected_rows) or post_resize_duplicates:
        raise RuntimeError(f"Output verification failed: {image_count} files, {len(selected_rows)} manifest rows, {post_resize_duplicates} resized exact duplicates")
    if min(final_counts.values()) < 3500 or max(final_counts.values()) / min(final_counts.values()) > 1.1:
        raise RuntimeError(f"Resize output no longer satisfies count/imbalance limits: {dict(final_counts)}")

    old_split_pairs = {}
    for key in sorted(set(exact_split_pairs) | set(near_split_pairs)):
        if "supplemental" in key:
            continue
        exact_count = exact_split_pairs[key]
        near_count = near_split_pairs[key]
        old_split_pairs[key] = {"exact_sha256": exact_count, "near_phash": near_count, "total_removed": exact_count + near_count}
    split_cross_pairs = {key: value for key, value in old_split_pairs.items() if key.count("|") == 1}
    source_pairs = {}
    for key in sorted(set(exact_source_pairs) | set(near_source_pairs)):
        source_pairs[key] = {
            "exact_sha256": exact_source_pairs[key],
            "near_phash": near_source_pairs[key],
            "total_removed": exact_source_pairs[key] + near_source_pairs[key],
        }
    candidate_counts = Counter(row["label"] for row in rows)
    source_counts_final = Counter(row["source_dataset"] for row in selected_rows)
    report = {
        "source": "TrashBusters/combined (Hugging Face)",
        "source_url": "https://huggingface.co/datasets/TrashBusters/combined",
        "license": "MIT (as stated on source dataset card)",
        "additional_source": "RealWaste: compatible Cardboard and Glass images (UCI; CC BY 4.0)",
        "additional_source_url": REALWASTE_CARD_URL,
        "additional_source_download_mirror": REALWASTE_MIRROR,
        "source_rows_expected": 29849,
        "rows_parsed": original_count,
        "candidate_counts_by_label": dict(candidate_counts),
        "duplicate_exact_sha256_removed": sum(1 for row in rows if row["removed_as"] == "exact_sha256"),
        "duplicate_near_phash_removed": near_removed,
        "cross_label_near_duplicate_removed": conflict_removed,
        "duplicates_removed_by_old_split_pair": old_split_pairs,
        "cross_old_split_duplicate_rows_removed": sum(value["total_removed"] for value in split_cross_pairs.values()),
        "cross_old_split_pair_counts": split_cross_pairs,
        "duplicates_removed_by_source_dataset_pair": source_pairs,
        "duplicate_rows_removed_by_source_split": dict(removed_by_source_split),
        "duplicate_rows_removed_by_label": {
            label: {"exact_sha256": exact_by_label[label], "near_phash": near_by_label[label], "total": exact_by_label[label] + near_by_label[label]}
            for label in LABELS
        },
        "rows_after_dedup": sum(dedup_counts.values()),
        "deduplicated_counts": dict(dedup_counts),
        "rows_removed_by_balancing": sum(dedup_counts.values()) - len(selected_rows),
        "final_counts": dict(final_counts),
        "final_total": sum(final_counts.values()),
        "min_per_class": min(final_counts.values()),
        "max_min_ratio": max(final_counts.values()) / min(final_counts.values()),
        "source_counts_final": dict(source_counts_final),
        "source_split_counts_final": dict(Counter(row["split"] for row in selected_rows)),
        "output_exact_duplicates_after_resize": post_resize_duplicates,
        "output_width": 256,
        "output_height": 256,
        "output_format": "JPEG RGB quality=95",
        "resize_method": "fit inside 256x256 with LANCZOS; preserve aspect ratio and black letterbox padding",
        "phash_method": "Pillow grayscale 32x32, OpenCV DCT top-left 8x8 excluding DC (63 bits), median threshold; Hamming distance <= configured threshold",
        "phash_distance": args.phash_distance,
        "duplicate_priority": "test > validation > train > supplemental; first kept image wins",
        "balance_seed": args.seed,
        "output_has_split_folders": False,
        "label_id_mapping": {str(i): name for i, name in enumerate(LABELS)},
    }
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# TrashNet-style waste images — 256×256\n\n"
        f"Contains {sum(final_counts.values()):,} deduplicated JPEG RGB images in six label folders. "
        "Images are fitted to 256×256 with LANCZOS, preserving aspect ratio with black letterbox padding. "
        "The output is not split into train, validation, or test folders.\n\n"
        "Folders: `cardboard/`, `glass/`, `metal/`, `paper/`, `plastic/`, `trash/`. "
        "Names use `{label}_{six-digit-sequence}.jpg`. `manifest.csv` preserves the original source split "
        "and records source/output hashes. `report.json` contains duplicate counts by old split and source pair.\n\n"
        "See `../../../report/data_preparation_report.md` for sources, license attribution, methods, and detailed counts.\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    final_out.parent.mkdir(parents=True, exist_ok=True)
    OUT.rename(final_out)
    print(f"Exported {sum(final_counts.values()):,} resized images to {final_out}", flush=True)


if __name__ == "__main__":
    main()
