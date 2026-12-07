"""Các hàm tiện ích dùng chung và đọc trực tiếp config.yml."""

import csv
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Từ src/training/utils.py lùi ra 2 cấp là thư mục gốc
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "src" / "config.yml"


def configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(errors="backslashreplace")


def load_config(config_path=DEFAULT_CONFIG_PATH, stage: int | None = None) -> dict[str, Any]:
    # Đọc thẳng file config.yml và chuẩn hóa đường dẫn
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dataset_cfg = cfg["dataset"]
    selected_stage = int(stage if stage is not None else dataset_cfg["stage"])
    stages = dataset_cfg.get("stages", {})
    if selected_stage not in stages:
        raise ValueError(
            f"Giai đoạn dữ liệu không hợp lệ: {selected_stage}. "
            f"Các giai đoạn được hỗ trợ: {', '.join(map(str, sorted(stages)))}."
        )
    stage_cfg = stages[selected_stage]
    dataset_cfg["stage"] = selected_stage
    dataset_cfg["source_url"] = stage_cfg["source_url"]
    dataset_cfg["validation_ratio"] = float(stage_cfg["validation_ratio"])
    dataset_cfg["test_ratio"] = float(stage_cfg["test_ratio"])
    cfg.setdefault("paths", {})["raw_data_dir"] = stage_cfg["raw_data_dir"]

    # Tự động chuyển các đường dẫn tương đối trong paths thành đường dẫn tuyệt đối chuẩn
    cfg["paths"] = {
        k: PROJECT_ROOT / Path(v) for k, v in cfg.get("paths", {}).items()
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