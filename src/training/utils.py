"""Các hàm tiện ích dùng chung và đọc trực tiếp config.yml."""

import csv
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Từ src/training/utils.py lùi ra 2 cấp là thư mục gốc
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "src" / "config.yml"

def load_config(config_path=DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    # Đọc thẳng file config.yml và chuẩn hóa đường dẫn
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Tự động chuyển các đường dẫn tương đối trong paths thành đường dẫn tuyệt đối chuẩn
    cfg["paths"] = {
        k: PROJECT_ROOT / v for k, v in cfg.get("paths", {}).items()
    }
    cfg["project_root"] = PROJECT_ROOT
    return cfg

def seed_everything(seed=2826) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def save_json(data, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def save_csv(rows, path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def measure_training_time(start, end) -> float:
    return end - start