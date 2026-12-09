"""Compute comprehensive Stage 2 statistics: split counts, dHash/SHA-256 overlap,
full softmax calibration (ECE/MCE/NLL/Brier), McNemar tests, and CPU/MACs benchmarks.
Excludes any frozen model completely.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import chi2
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ImagePathDataset, build_transforms, load_split
from src.explainability.gradcam import GradCAM
from src.models.resnet18 import (
    create_resnet18,
    infer_attention_layer,
    load_resnet18_state_dict,
    parameter_count,
)
from src.training.utils import load_config


STAGE2_MODELS = [
    {
        "id": "cbam_l4",
        "label": "ResNet-18 + CBAM (L4)",
        "run_name": "resnet18_finetune_cbam_layer4_stage2_06122026_140203",
        "checkpoint": "models/resnet18_finetune_cbam_layer4_stage2_06122026_140203/resnet18_cbam_best_model.pt",
        "model_name": "resnet18_cbam",
        "layer": 4,
    },
    {
        "id": "cbam_l3",
        "label": "ResNet-18 + CBAM (L3)",
        "run_name": "resnet18_finetune_cbam_layer3_stage2_07122026_003556",
        "checkpoint": "models/resnet18_finetune_cbam_layer3_stage2_07122026_003556/resnet18_cbam_best_model.pt",
        "model_name": "resnet18_cbam",
        "layer": 3,
    },
    {
        "id": "smm_l4",
        "label": "ResNet-18 + SMM (L4)",
        "run_name": "resnet18_finetune_smm_layer4_stage2_07122026_085631",
        "checkpoint": "models/resnet18_finetune_smm_layer4_stage2_07122026_085631/resnet18_smm_best_model.pt",
        "model_name": "resnet18_smm",
        "layer": 4,
    },
]


def compute_dhash(image_path: Path, hash_size: int = 8) -> int:
    with Image.open(image_path) as img:
        gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def compute_sha256(image_path: Path) -> str:
    h = hashlib.sha256()
    with open(image_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def analyze_splits_and_duplicates(cfg: dict) -> dict:
    raw_dir = cfg["paths"]["raw_data_dir"]
    splits_dir = cfg["paths"]["splits_dir"]
    classes = list(cfg["dataset"]["classes"])

    train_s = load_split(splits_dir / "train.txt", raw_dir)
    val_s = load_split(splits_dir / "val.txt", raw_dir)
    test_s = load_split(splits_dir / "test.txt", raw_dir)

    def count_by_class(samples):
        counts = {c: 0 for c in classes}
        for _, lbl in samples:
            counts[classes[lbl]] += 1
        return counts

    print("Computing dHash & SHA-256 across 22,750 Stage 2 images...", flush=True)
    def _hash_item(item):
        p, lbl = item
        return lbl, compute_dhash(p), compute_sha256(p)

    with ThreadPoolExecutor(max_workers=8) as ex:
        tr_hashes = list(ex.map(_hash_item, train_s))
        va_hashes = list(ex.map(_hash_item, val_s))
        te_hashes = list(ex.map(_hash_item, test_s))

    train_dhash = {}
    train_sha = set()
    for lbl, dh, sh in tr_hashes:
        train_dhash.setdefault(dh, set()).add(lbl)
        train_sha.add(sh)

    val_dhash = {}
    val_sha = set()
    for lbl, dh, sh in va_hashes:
        val_dhash.setdefault(dh, set()).add(lbl)
        val_sha.add(sh)

    test_in_train_dhash = []
    test_in_train_same_label = 0
    test_in_tv_dhash = []
    test_in_train_sha = 0
    test_in_tv_sha = 0

    for lbl, dh, sh in te_hashes:
        in_tr_dh = dh in train_dhash
        in_va_dh = dh in val_dhash
        test_in_train_dhash.append(in_tr_dh)
        test_in_tv_dhash.append(in_tr_dh or in_va_dh)
        if in_tr_dh and lbl in train_dhash[dh]:
            test_in_train_same_label += 1
        if sh in train_sha:
            test_in_train_sha += 1
        if sh in train_sha or sh in val_sha:
            test_in_tv_sha += 1
    print(f"Hashing done: dHash Test-in-Train = {sum(test_in_train_dhash)}/{len(test_s)}", flush=True)

    return {
        "counts": {
            "train": count_by_class(train_s),
            "val": count_by_class(val_s),
            "test": count_by_class(test_s),
            "total_train": len(train_s),
            "total_val": len(val_s),
            "total_test": len(test_s),
            "total_all": len(train_s) + len(val_s) + len(test_s),
        },
        "duplicates": {
            "sha256_test_in_train": test_in_train_sha,
            "sha256_test_in_train_or_val": test_in_tv_sha,
            "dhash_test_in_train": sum(test_in_train_dhash),
            "dhash_test_in_train_same_label": test_in_train_same_label,
            "dhash_test_in_train_pct": sum(test_in_train_dhash) / len(test_s),
            "dhash_test_in_train_or_val": sum(test_in_tv_dhash),
            "dhash_clean_train_count": len(test_s) - sum(test_in_train_dhash),
            "dhash_clean_tv_count": len(test_s) - sum(test_in_tv_dhash),
            "test_in_train_mask": test_in_train_dhash,
            "test_in_tv_mask": test_in_tv_dhash,
        },
        "test_samples": test_s,
    }


def compute_calibration(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> dict:
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)
    correct = (preds == targets).astype(np.float64)
    n = len(targets)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bin_stats = []
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        if b == 0:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_b = float(correct[mask].mean())
            conf_b = float(confs[mask].mean())
            gap = abs(acc_b - conf_b)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            acc_b = 0.0
            conf_b = 0.0
            gap = 0.0
        bin_stats.append({
            "bin_low": float(lo),
            "bin_high": float(hi),
            "count": cnt,
            "acc": acc_b,
            "conf": conf_b,
            "gap": gap,
        })

    eps = 1e-12
    true_probs = np.clip(probs[np.arange(n), targets], eps, 1.0)
    nll = float(-np.log(true_probs).mean())
    one_hot = np.eye(probs.shape[1])[targets]
    brier = float(((probs - one_hot) ** 2).sum(axis=1).mean())

    err_mask = preds != targets
    err_90 = int((err_mask & (confs >= 0.90)).sum())
    err_99 = int((err_mask & (confs >= 0.99)).sum())

    return {
        "accuracy": float(correct.mean()),
        "ece": float(ece),
        "mce": float(mce),
        "nll": nll,
        "brier": brier,
        "total_errors": int(err_mask.sum()),
        "errors_ge_90": err_90,
        "errors_ge_99": err_99,
        "bins": bin_stats,
    }


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    b = int((correct_a & (~correct_b)).sum())
    c = int(((~correct_a) & correct_b).sum())
    if b + c == 0:
        return {"b": b, "c": c, "chi2_cc": 0.0, "p_value": 1.0}
    chi2_cc = ((abs(b - c) - 1) ** 2) / (b + c)
    p_val = float(chi2.sf(chi2_cc, df=1))
    return {"b": b, "c": c, "chi2_cc": float(chi2_cc), "p_value": p_val}


def evaluate_stage2_models(cfg: dict, test_samples: list, dup_info: dict) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes = list(cfg["dataset"]["classes"])
    _, val_tf = build_transforms(256)  # All Stage 2 checkpoints trained at 256x256
    loader = DataLoader(
        ImagePathDataset(test_samples, val_tf),
        batch_size=95,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    targets = np.array([lbl for _, lbl in test_samples], dtype=np.int64)
    in_tr = np.array(dup_info["test_in_train_mask"], dtype=bool)
    in_tv = np.array(dup_info["test_in_tv_mask"], dtype=bool)

    model_results = {}
    correct_vectors = {}
    all_probs_dict = {}

    for entry in STAGE2_MODELS:
        ckpt_path = PROJECT_ROOT / entry["checkpoint"]
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        sd = ckpt["model_state_dict"]
        layer = infer_attention_layer(entry["model_name"], sd)
        model = create_resnet18(
            entry["model_name"], num_classes=len(classes), pretrained=False, attention_layer=layer
        ).to(device)
        load_resnet18_state_dict(model, sd)
        model.eval()

        probs_list = []
        with torch.inference_mode():
            for imgs, _ in loader:
                logits = model(imgs.to(device))
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                probs_list.append(probs)
        probs_all = np.concatenate(probs_list, axis=0)
        preds_all = probs_all.argmax(axis=1)
        correct = preds_all == targets
        correct_vectors[entry["id"]] = correct
        all_probs_dict[entry["id"]] = probs_all

        cal = compute_calibration(probs_all, targets, n_bins=15)
        acc_dup_tr = float(correct[in_tr].mean()) if in_tr.any() else 0.0
        acc_clean_tr = float(correct[~in_tr].mean()) if (~in_tr).any() else 0.0
        acc_clean_tv = float(correct[~in_tv].mean()) if (~in_tv).any() else 0.0

        # Macro F1 on clean train subset
        from sklearn.metrics import f1_score
        f1_clean_tr = float(f1_score(targets[~in_tr], preds_all[~in_tr], average="macro"))
        f1_clean_tv = float(f1_score(targets[~in_tv], preds_all[~in_tv], average="macro"))

        model_results[entry["id"]] = {
            "label": entry["label"],
            "run_name": entry["run_name"],
            "attention_layer": layer,
            "calibration": cal,
            "dedup_sensitivity": {
                "acc_overlap_train": acc_dup_tr,
                "acc_clean_train": acc_clean_tr,
                "macro_f1_clean_train": f1_clean_tr,
                "acc_clean_train_val": acc_clean_tv,
                "macro_f1_clean_train_val": f1_clean_tv,
            },
        }
        print(
            f"[{entry['label']}] Test Acc={cal['accuracy']*100:.2f}% | "
            f"ECE={cal['ece']:.4f} | MCE={cal['mce']:.4f} | NLL={cal['nll']:.4f} | "
            f"Brier={cal['brier']:.4f} | Err>=99%={cal['errors_ge_99']} | "
            f"Clean(Train)={acc_clean_tr*100:.2f}%"
        )

    # McNemar pairwise tests
    mcnemar = {}
    pairs = [("cbam_l3", "cbam_l4"), ("cbam_l3", "smm_l4"), ("smm_l4", "cbam_l4")]
    for a, b in pairs:
        res_all = mcnemar_test(correct_vectors[a], correct_vectors[b])
        res_clean = mcnemar_test(correct_vectors[a][~in_tr], correct_vectors[b][~in_tr])
        mcnemar[f"{a}_vs_{b}"] = {"all_test": res_all, "clean_train": res_clean}

    return {"models": model_results, "mcnemar": mcnemar}


def measure_macs_and_activations(model: nn.Module, input_size: int) -> dict:
    macs = 0
    act_bytes = 0
    peak_act_bytes = 0
    hooks = []

    def conv_hook(mod: nn.Conv2d, inp, out):
        nonlocal macs
        b, c_out, h_out, w_out = out.shape
        c_in = mod.in_channels
        kh, kw = mod.kernel_size
        groups = mod.groups
        macs += b * h_out * w_out * c_out * (c_in // groups) * kh * kw

    def linear_hook(mod: nn.Linear, inp, out):
        nonlocal macs
        macs += inp[0].shape[0] * mod.in_features * mod.out_features

    def act_hook(mod: nn.Module, inp, out):
        nonlocal act_bytes, peak_act_bytes
        if isinstance(out, torch.Tensor):
            sz = out.numel() * 4  # FP32
            act_bytes += sz
            if sz > peak_act_bytes:
                peak_act_bytes = sz

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(linear_hook))
        if len(list(m.children())) == 0:
            hooks.append(m.register_forward_hook(act_hook))

    x = torch.randn(1, 3, input_size, input_size)
    with torch.no_grad():
        _ = model(x)

    for h in hooks:
        h.remove()

    # Add SMM bmm MACs if SelfMonitoringModule exists
    for m in model.modules():
        if m.__class__.__name__ == "SelfMonitoringModule":
            # Determine spatial size at layer3 or layer4
            pass

    params = parameter_count(model)
    return {
        "params": params,
        "weights_mb": params * 4 / (1024 ** 2),
        "macs_m": macs / 1e6,
        "flops_g": (2 * macs) / 1e9,
        "total_act_mb": act_bytes / (1024 ** 2),
        "peak_act_mb": peak_act_bytes / (1024 ** 2),
    }


def benchmark_cpu(input_size: int = 256, n_runs: int = 30, warmup: int = 5) -> list[dict]:
    torch.set_num_threads(8)
    configs = [
        ("ResNet-18 (Gốc / Fine-tune)", "resnet18_fine_tune", None),
        ("ResNet-18 + ECA (Layer 3)", "resnet18_eca", 3),
        ("ResNet-18 + ECA (Layer 4)", "resnet18_eca", 4),
        ("ResNet-18 + CBAM (Layer 3)", "resnet18_cbam", 3),
        ("ResNet-18 + CBAM (Layer 4)", "resnet18_cbam", 4),
        ("ResNet-18 + SMM (Layer 3)", "resnet18_smm", 3),
        ("ResNet-18 + SMM (Layer 4)", "resnet18_smm", 4),
    ]
    x = torch.randn(1, 3, input_size, input_size)
    results = []
    for label, mname, layer in configs:
        m = create_resnet18(mname, num_classes=6, pretrained=False, attention_layer=layer).eval()
        cost = measure_macs_and_activations(m, input_size)

        # Forward only
        with torch.no_grad():
            for _ in range(warmup):
                _ = m(x)
            fwd_times = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = m(x)
                fwd_times.append((time.perf_counter() - t0) * 1000.0)

        # Forward + Grad-CAM
        cam = GradCAM(m, m.layer4[-1])
        for _ in range(warmup):
            _ = cam.generate(x)
        cam_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = cam.generate(x)
            cam_times.append((time.perf_counter() - t0) * 1000.0)
        cam.close()

        fwd_p50 = float(np.percentile(fwd_times, 50))
        fwd_p95 = float(np.percentile(fwd_times, 95))
        cam_p50 = float(np.percentile(cam_times, 50))
        cam_p95 = float(np.percentile(cam_times, 95))

        row = {
            "label": label,
            "model_name": mname,
            "layer": layer,
            "input_size": input_size,
            **cost,
            "fwd_p50_ms": fwd_p50,
            "fwd_p95_ms": fwd_p95,
            "cam_p50_ms": cam_p50,
            "cam_p95_ms": cam_p95,
        }
        results.append(row)
        print(
            f"[CPU {input_size}px] {label:28s} | Params={cost['params']:,} | "
            f"MACs={cost['macs_m']:.1f}M | Fwd p50={fwd_p50:.2f}ms | Fwd+CAM p50={cam_p50:.2f}ms"
        )
    return results


def main():
    cfg = load_config(stage=2)
    split_data = analyze_splits_and_duplicates(cfg)
    test_samples = split_data.pop("test_samples")
    eval_data = evaluate_stage2_models(cfg, test_samples, split_data["duplicates"])
    # Remove large boolean masks before saving JSON
    split_data["duplicates"].pop("test_in_train_mask", None)
    split_data["duplicates"].pop("test_in_tv_mask", None)

    bench_256 = benchmark_cpu(input_size=256, n_runs=20, warmup=3)
    bench_128 = benchmark_cpu(input_size=128, n_runs=20, warmup=3)

    out = {
        "stage2_splits": split_data,
        "stage2_eval": eval_data,
        "cpu_benchmark_256": bench_256,
        "cpu_benchmark_128": bench_128,
    }
    out_path = Path(__file__).resolve().parent / "computed_stage2_stats.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
