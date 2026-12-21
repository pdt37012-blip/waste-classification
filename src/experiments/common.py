"""Shared utilities for waste-vs-general domain experiments and confusing dataset eval."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, f1_score
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.resnet18 import (
    create_resnet18,
    infer_attention_layer,
    load_resnet18_state_dict,
)
from src.training.utils import seed_everything

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# 6 Imagenette classes with strong gravity/orientation and distinctive natural backgrounds.
IMAGENETTE_6_MAP = {
    "n01440764": "tench",
    "n02102040": "english_springer",
    "n03028079": "church",
    "n03417042": "garbage_truck",
    "n03425413": "gas_pump",
    "n03888257": "parachute",
}
IMAGENETTE_ROOT = PROJECT_ROOT / "data" / "external_sources" / "imagenette2-320"
MANIFEST_V3_PATH = (
    PROJECT_ROOT / "report" / "dataset_metadata" / "waste_merged_paper_trash_v3" / "manifest.csv"
)
CONFUSING_DIR = PROJECT_ROOT / "data" / "eval_sets" / "confusing_waste_v1"
EXP_RESULTS_DIR = PROJECT_ROOT / "results" / "domain_experiments"

# Local Stage 2 checkpoints (SMM L3 was trained on Kaggle and is not stored locally).
LOCAL_STAGE2_RUNS = [
    {
        "id": "cbam_l3",
        "label": "CBAM (L3)",
        "run_name": "resnet18_finetune_cbam_layer3_stage2_07122026_003556",
        "checkpoint": "models/resnet18_finetune_cbam_layer3_stage2_07122026_003556/resnet18_cbam_best_model.pt",
        "model_name": "resnet18_cbam",
        "layer": 3,
    },
    {
        "id": "cbam_l4",
        "label": "CBAM (L4)",
        "run_name": "resnet18_finetune_cbam_layer4_stage2_06122026_140203",
        "checkpoint": "models/resnet18_finetune_cbam_layer4_stage2_06122026_140203/resnet18_cbam_best_model.pt",
        "model_name": "resnet18_cbam",
        "layer": 4,
    },
    {
        "id": "smm_l4",
        "label": "SMM (L4)",
        "run_name": "resnet18_finetune_smm_layer4_stage2_07122026_085631",
        "checkpoint": "models/resnet18_finetune_smm_layer4_stage2_07122026_085631/resnet18_smm_best_model.pt",
        "model_name": "resnet18_smm",
        "layer": 4,
    },
]

# Report / VNU-HUS color palette
PALETTE = {
    "dark": "#16372A",
    "green": "#18704C",
    "blue": "#1D63B8",
    "gold": "#EBAE37",
    "red": "#D9534F",
    "gray": "#4B5563",
    "purple": "#7C3AED",
    "teal": "#0D9488",
}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_stage_checkpoint(
    ckpt_rel_or_abs: str | Path,
    model_name: str,
    num_classes: int = 6,
    device: torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    device = device or get_device()
    ckpt_path = Path(ckpt_rel_or_abs)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    sd = ckpt["model_state_dict"]
    layer = infer_attention_layer(model_name, sd)
    model = create_resnet18(
        model_name, num_classes=num_classes, pretrained=False, attention_layer=layer
    ).to(device)
    load_resnet18_state_dict(model, sd)
    model.eval()
    return model, ckpt.get("metadata", {})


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


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    ex = np.exp(scaled)
    return ex / ex.sum(axis=1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_targets: np.ndarray) -> float:
    logits64 = val_logits.astype(np.float64)
    targets_idx = np.arange(len(val_targets))

    def nll_obj(t: float) -> float:
        probs = softmax_np(logits64, temperature=t)
        p_true = np.clip(probs[targets_idx, val_targets], 1e-12, 1.0)
        return float(-np.log(p_true).mean())

    res = minimize_scalar(nll_obj, bounds=(0.2, 6.0), method="bounded")
    return float(res.x)


def compute_calibration_metrics(
    probs: np.ndarray, targets: np.ndarray, n_bins: int = 15
) -> dict[str, Any]:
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
        mask = (confs >= lo) & (confs <= hi) if b == 0 else (confs > lo) & (confs <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_b = float(correct[mask].mean())
            conf_b = float(confs[mask].mean())
            gap = abs(acc_b - conf_b)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            acc_b = conf_b = gap = 0.0
        bin_stats.append(
            {"bin_low": float(lo), "bin_high": float(hi), "count": cnt, "acc": acc_b, "conf": conf_b}
        )

    p_true = np.clip(probs[np.arange(n), targets], 1e-12, 1.0)
    nll = float(-np.log(p_true).mean())
    one_hot = np.eye(probs.shape[1])[targets]
    brier = float(((probs - one_hot) ** 2).sum(axis=1).mean())
    err_mask = preds != targets
    top2 = np.argsort(probs, axis=1)[:, -2:]
    top2_acc = float(np.mean([targets[i] in top2[i] for i in range(n)]))
    return {
        "n": int(n),
        "top1_acc": float(correct.mean()),
        "top2_acc": top2_acc,
        "macro_f1": float(f1_score(targets, preds, average="macro")),
        "ece": float(ece),
        "mce": float(mce),
        "nll": nll,
        "brier": brier,
        "errors": int(err_mask.sum()),
        "errors_ge_90": int((err_mask & (confs >= 0.90)).sum()),
        "errors_ge_99": int((err_mask & (confs >= 0.99)).sum()),
        "pct_below_60": float((confs < 0.60).mean()),
        "mean_conf": float(confs.mean()),
        "mean_conf_errors": float(confs[err_mask].mean()) if err_mask.any() else 0.0,
        "bins": bin_stats,
    }


def compute_ood_metrics(
    id_probs: np.ndarray, ood_probs: np.ndarray, threshold: float = 0.60
) -> dict[str, float]:
    """Compute AUROC / FPR@95TPR for detecting OOD (label=1) via uncertainty = 1 - max_prob."""
    id_scores = 1.0 - id_probs.max(axis=1)
    ood_scores = 1.0 - ood_probs.max(axis=1)
    y_true = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    auroc_msp = float(roc_auc_score(y_true, scores))

    # Entropy score
    def entropy(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-12, 1.0)
        return -(pc * np.log(pc)).sum(axis=1)

    ent_scores = np.concatenate([entropy(id_probs), entropy(ood_probs)])
    auroc_ent = float(roc_auc_score(y_true, ent_scores))

    # FPR when 95% of OOD are caught
    thr_95 = float(np.percentile(ood_scores, 5))
    fpr95 = float((id_scores >= thr_95).mean())

    return {
        "auroc_msp": auroc_msp,
        "auroc_entropy": auroc_ent,
        "fpr_at_95_tpr": fpr95,
        "id_flagged_below_thr": float((id_probs.max(axis=1) < threshold).mean()),
        "ood_flagged_below_thr": float((ood_probs.max(axis=1) < threshold).mean()),
        "ood_high_conf_ge_90": float((ood_probs.max(axis=1) >= 0.90).mean()),
        "ood_high_conf_ge_99": float((ood_probs.max(axis=1) >= 0.99).mean()),
    }


def save_json_clean(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def setup_matplotlib_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )
