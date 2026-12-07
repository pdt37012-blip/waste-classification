"""Build a strict licensed dataset from landfill/facility-context waste photos."""
from __future__ import annotations
import csv, hashlib, io, json, re, time, zipfile
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote
import cv2, numpy as np, requests
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "external_sources" / "realwaste_uci_images"
MENDELEY_ZIP = ROOT / "data" / "external_sources" / "mendeley_recyclable_waste_v1.zip"
OUT = ROOT / "data" / "processed" / "waste_verified_context_v2"
TREE = "https://huggingface.co/api/datasets/shahzaibvohra/realwaste/tree/main?recursive=true&expand=false"
RESOLVE = "https://huggingface.co/datasets/shahzaibvohra/realwaste/resolve/main/"
LABELS = ("cardboard", "glass", "metal", "paper", "plastic", "trash")

def source_label(path):
    stem = re.sub(r"[^a-z0-9]", "", Path(path).stem.lower())
    for prefix, label in (("cardboard","cardboard"),("glass","glass"),("metal","metal"),
                          ("paper","paper"),("plastic","plastic"),("miscellaneoustrash","trash"),
                          ("foodorganics","trash"),("vegetation","trash"),("textiletrash","trash")):
        if stem.startswith(prefix):
            return label
    return None

def phash(data):
    im = Image.open(io.BytesIO(data)).convert("L").resize((32,32), Image.Resampling.LANCZOS)
    vals = cv2.dct(np.asarray(im,dtype=np.float32))[:8,:8].flatten()[1:]
    med = float(np.median(vals))
    return sum((1 << i) for i,v in enumerate(vals) if v > med)

def fetch_page(url):
    return requests.get(url,headers={"User-Agent":"waste-curator/2.0"},timeout=90)

def download_one(entry):
    path=entry["path"]; label=source_label(path)
    target=CACHE/label/Path(path).name; target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and target.stat().st_size==entry.get("size",-1): return path,target
    last=None
    for attempt in range(4):
        try:
            r=requests.get(RESOLVE+quote(path,safe="/"),headers={"User-Agent":"waste-curator/2.0"},timeout=120)
            r.raise_for_status(); target.write_bytes(r.content); return path,target
        except Exception as exc:
            last=exc; time.sleep(attempt+1)
    raise RuntimeError(f"Download failed for {path}: {last}")

def collect_realwaste():
    url= TREE; entries=[]
    while url:
        r=fetch_page(url); r.raise_for_status(); entries.extend(r.json())
        url=r.links.get("next",{}).get("url")
    selected=[]; decisions=[]
    for e in entries:
        path=e.get("path","")
        if Path(path).suffix.lower() not in {".jpg",".jpeg",".png",".webp"}: continue
        if source_label(path): selected.append(e)
        else: decisions.append({"source_dataset":"realwaste_uci","source_file":path,"decision":"exclude","reason":"outside six target classes"})
    print(f"Downloading {len(selected)} UCI landfill images.",flush=True)
    candidates=[]
    with ThreadPoolExecutor(max_workers=32) as pool:
        futures=[pool.submit(download_one,e) for e in selected]
        for i,f in enumerate(as_completed(futures),1):
            path,file=f.result(); candidates.append(("realwaste_uci",source_label(path),path,file.read_bytes()))
            if i%250==0: print(f"Downloaded {i}/{len(selected)}.",flush=True)
    return candidates,decisions

def collect_mendeley():
    candidates=[]; decisions=[]
    mapping={"Cardboard":"cardboard","Glass":"glass","Metal":"metal","Paper":"paper","Plastic":"plastic"}
    with zipfile.ZipFile(MENDELEY_ZIP) as z:
        for path in (n for n in z.namelist() if n.lower().endswith((".jpg",".jpeg",".png"))):
            parts=path.split("/")
            if len(parts)<6 or parts[3]!="Calheta Waste Management Facility":
                decisions.append({"source_dataset":"mendeley_recyclable_v1","source_file":path,"decision":"exclude","reason":"urban/household context does not prove disposal"})
                continue
            label=mapping.get(parts[4])
            if not label:
                decisions.append({"source_dataset":"mendeley_recyclable_v1","source_file":path,"decision":"exclude","reason":"outside six target classes"})
                continue
            candidates.append(("mendeley_recyclable_v1",label,path,z.read(path)))
    return candidates,decisions

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUT,help="New destination; existing folders are never overwritten")
    args=parser.parse_args()
    out_dir=args.output_dir if args.output_dir.is_absolute() else ROOT/args.output_dir
    if not MENDELEY_ZIP.exists(): raise FileNotFoundError(MENDELEY_ZIP)
    uci,decisions=collect_realwaste(); mend,md=collect_mendeley(); decisions.extend(md)
    if out_dir.exists(): raise SystemExit(f"Output already exists; choose a new destination: {out_dir}")
    out_dir.mkdir(parents=True)
    for label in LABELS: (out_dir/label).mkdir()
    counts=Counter(); seen_sha=set(); seen_hashes=[]; manifest=[]
    licenses={
        "realwaste_uci":"CC BY 4.0; UCI ML Repository dataset 908; DOI 10.24432/C5SS4G",
        "mendeley_recyclable_v1":"CC BY 4.0; Alves, Mendeley Data v1; DOI 10.17632/h5pxbsdz4m.1"
    }
    source_urls={
        "realwaste_uci":"https://archive.ics.uci.edu/dataset/908/realwaste",
        "mendeley_recyclable_v1":"https://data.mendeley.com/datasets/h5pxbsdz4m/1"
    }
    # RealWaste comes first so its original landfill images take duplicate priority.
    for source,label,path,data in uci+mend:
        sh=hashlib.sha256(data).hexdigest(); ph=phash(data)
        if sh in seen_sha:
            decisions.append({"source_dataset":source,"source_file":path,"decision":"exclude","reason":"exact duplicate"})
            continue
        if any((ph^old).bit_count()<=2 for old in seen_hashes):
            decisions.append({"source_dataset":source,"source_file":path,"decision":"exclude","reason":"near duplicate; pHash distance <= 2/63"})
            continue
        seen_sha.add(sh); seen_hashes.append(ph); counts[label]+=1
        name=f"{label}_{counts[label]:06d}.jpg"; target=out_dir/label/name
        im=Image.open(io.BytesIO(data)).convert("RGB")
        im=ImageOps.pad(im,(256,256),method=Image.Resampling.LANCZOS,color=(0,0,0))
        im.save(target,format="JPEG",quality=95,optimize=True,subsampling=0)
        oh=hashlib.sha256(target.read_bytes()).hexdigest()
        decisions.append({"source_dataset":source,"source_file":path,"decision":"keep","reason":"licensed landfill/facility context; unique after exact and near-duplicate screening"})
        manifest.append({
            "filename":f"{label}/{name}","label":label,"label_id":LABELS.index(label),
            "source_dataset":source,
            "source_label":Path(path).parent.name or re.sub(r"_\d+$","",Path(path).stem),
            "image_context":"landfill" if source=="realwaste_uci" else "waste_management_facility",
            "source_file":path,"source_url":source_urls[source],
            "download_mirror":("https://huggingface.co/datasets/shahzaibvohra/realwaste" if source=="realwaste_uci" else "https://data.mendeley.com/datasets/h5pxbsdz4m/1"),
            "license":licenses[source],"source_sha256":sh,
            "source_phash63_hex":f"{ph:016x}","output_sha256":oh
        })
    with (out_dir/"manifest.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
    with (out_dir/"filter_decisions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["source_dataset","source_file","decision","reason"]);w.writeheader();w.writerows(decisions)
    cc=Counter(r["label"] for r in manifest)
    report={
        "version":2,"purpose":"licensed images recorded at landfill or a waste-management facility",
        "source_image_count_before_filtering":len(decisions),
        "candidate_image_count_before_deduplication":len(uci)+len(mend),
        "count_per_class":dict(sorted(cc.items())),"total_images":len(manifest),
        "minimum_per_class":min(cc.values()) if cc else 0,"target_minimum":3500,
        "target_met":bool(cc) and min(cc.values())>=3500,
        "decision_counts":dict(Counter(x["decision"] for x in decisions)),
        "duplicate_images_removed":sum(x["decision"]=="exclude" and "duplicate" in x["reason"] for x in decisions),
        "licenses":["CC BY 4.0 (UCI RealWaste)","CC BY 4.0 (Mendeley; facility photos only)"],
        "limitations":["Food Organics, Vegetation, and Textile Trash map to trash because their source context is landfill; source_label preserves the original subcategory.",
                       "All Mendeley urban/household-context images were excluded.",
                       "Near duplicates screened by 63-bit DCT pHash, Hamming distance <= 2."]
    }
    (out_dir/"dataset_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    table = "| Class | Images | Gap to 3,500 |\n|---|---:|---:|\n"
    for label in LABELS:
        table += f"| {label} | {cc[label]} | {max(0, 3500-cc[label]):,} |\n"
    table += f"| **Total** | **{len(manifest):,}** | — |\n"
    (out_dir/"README.md").write_text(
        "# Licensed waste-context dataset v2\n\n"
        "Contains RealWaste images photographed at landfill reception (UCI, CC BY 4.0) and "
        "author-collected images from the Calheta Waste Management Facility (Mendeley, CC BY 4.0). "
        "Mapping: Cardboard, Glass, Metal, Paper, Plastic keep their material label; Miscellaneous "
        "Trash, Food Organics, Vegetation and Textile Trash map to trash, with source_label preserved. All Mendeley "
        "urban/household images were excluded because a clean object in a domestic setting does not "
        "prove disposal. The residual class includes discarded organic scraps photographed at landfill, "
        "not meals or clean food products.\n\n" + table + "\n"
        "Images are deduplicated by SHA-256 and near pHash, then padded to 256x256. "
        "See manifest.csv and filter_decisions.csv for attribution and per-image decisions. The six "
        "classes do not meet the requested 3,500-image minimum.\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
