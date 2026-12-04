"""Ứng dụng Web Phân Loại Rác Thông Minh (FastAPI + PyTorch / Mock Fallback).

Chạy ứng dụng:
    python src/app.py
hoặc:
    uvicorn src.app:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import math
import sys
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.utils import load_config

try:
    import torch
    import torch.nn.functional as F
    from torchvision import transforms

    from src.models.resnet18 import create_resnet18

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    TORCH_AVAILABLE = False

WEB_DIR = Path(__file__).resolve().parent / "web"
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

CLASS_METADATA: dict[str, dict[str, str]] = {
    "cardboard": {
        "vi_name": "Bìa các-tông",
        "category": "Tái chế",
        "tip": "Gấp phẳng hộp giấy và giữ khô ráo trước khi bỏ vào thùng rác tái chế.",
    },
    "glass": {
        "vi_name": "Thủy tinh",
        "category": "Tái chế",
        "tip": "Tráng sạch chai/lọ thủy tinh, tránh làm vỡ và tách riêng nắp kim loại.",
    },
    "metal": {
        "vi_name": "Kim loại",
        "category": "Tái chế",
        "tip": "Rửa sạch và ép gọn lon nhôm, vỏ hộp thiếc để tối ưu không gian thu gom.",
    },
    "paper": {
        "vi_name": "Giấy",
        "category": "Tái chế",
        "tip": "Thu gom giấy sạch, khô; tách riêng giấy dính dầu mỡ hoặc thức ăn.",
    },
    "plastic": {
        "vi_name": "Nhựa",
        "category": "Tái chế",
        "tip": "Đổ hết chất lỏng bên trong, bóp dẹt chai nhựa và đậy lại nắp nếu có thể.",
    },
    "trash": {
        "vi_name": "Rác thải khác",
        "category": "Không tái chế",
        "tip": "Bỏ vào thùng rác sinh hoạt thông thường theo quy định thu gom địa phương.",
    },
}

MODEL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "resnet18_cbam",
        "name": "ResNet18 + CBAM",
        "short_name": "ResNet18-CBAM",
        "description": "Kết hợp tuần tự Channel Attention và Spatial Attention (7x7) tại tầng Conv4_x.",
        "badge": "Tốt nhất",
    },
    {
        "id": "resnet18_eca",
        "name": "ResNet18 + ECA-Net",
        "short_name": "ResNet18-ECA",
        "description": "Chú ý theo kênh siêu nhẹ dùng Conv1D thích ứng, không nén kênh giúp hạn chế overfit.",
        "badge": "Siêu nhẹ",
    },
    {
        "id": "resnet18_se",
        "name": "ResNet18 + SE-Block",
        "short_name": "ResNet18-SE",
        "description": "Squeeze-and-Excitation chú ý theo kênh chuẩn mực tại tầng Conv4_x.",
        "badge": "Attention",
    },
    {
        "id": "resnet18_smm_layer4",
        "name": "ResNet18 + SMM (Layer 4)",
        "short_name": "ResNet18-SMM-L4",
        "description": "Di chuyển SMM sang tầng Conv5_x (8x8, 512 kênh), ma trận không gian gọn hơn 16 lần.",
        "badge": "SMM-L4",
    },
    {
        "id": "resnet18_smm",
        "name": "ResNet18 + SMM",
        "short_name": "ResNet18-SMM",
        "description": "Tích hợp Self-Monitoring Module (Zhang et al., 2021) ở tầng Conv4_x tăng cường chú ý không gian & kênh.",
        "badge": "SMM-L3",
    },
    {
        "id": "resnet18_fine_tune",
        "name": "ResNet18 Fine-Tune",
        "short_name": "ResNet18-FT",
        "description": "Tinh chỉnh toàn bộ trọng số ImageNet với Differential Learning Rate.",
        "badge": "Ổn định",
    },
    {
        "id": "resnet18_scratch",
        "name": "ResNet18 Scratch",
        "short_name": "ResNet18-Scratch",
        "description": "Huấn luyện từ đầu trên tập dữ liệu phân loại rác làm mốc so sánh (baseline).",
        "badge": "Baseline",
    },
    {
        "id": "resnet18_frozen",
        "name": "ResNet18 Frozen",
        "short_name": "ResNet18-Frozen",
        "description": "Đóng băng backbone pretrained, chỉ huấn luyện lớp tuyến tính cuối gọn nhẹ.",
        "badge": "Nhẹ",
    },
]

MODEL_BY_ID: dict[str, dict[str, Any]] = {m["id"]: m for m in MODEL_CATALOG}

cfg = load_config()
CLASSES: list[str] = list(cfg["dataset"]["classes"])
IMAGE_SIZE: int = int(cfg["dataset"]["image_size"])
MODEL_DIR: Path = Path(cfg["paths"]["model_dir"])

# Cache mô hình PyTorch đã nạp để suy luận nhanh giữa các lần gọi
_LOADED_MODELS: dict[str, tuple[Any, Path]] = {}


def find_checkpoint_for_model(model_id: str) -> Path | None:
    """Tìm checkpoint best_model.pt mới nhất cho model_id trong thư mục models/."""
    if not MODEL_DIR.exists():
        return None
    pattern = f"{model_id}_*/{model_id}_best_model.pt"
    candidates = sorted(MODEL_DIR.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


def get_inference_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def load_pytorch_model(model_id: str) -> tuple[Any, Path] | None:
    """Nạp checkpoint PyTorch thật nếu tồn tại trên đĩa."""
    if not TORCH_AVAILABLE:
        return None
    if model_id in _LOADED_MODELS:
        return _LOADED_MODELS[model_id]

    ckpt_path = find_checkpoint_for_model(model_id)
    if ckpt_path is None:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device)
    model = create_resnet18(model_id, num_classes=len(CLASSES)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    _LOADED_MODELS[model_id] = (model, ckpt_path)
    return _LOADED_MODELS[model_id]


def run_mock_prediction(image_bytes: bytes, model_id: str) -> list[dict[str, Any]]:
    """Tạo phân phối xác suất mô phỏng ổn định theo nội dung ảnh và model_id."""
    digest = hashlib.sha256(image_bytes + model_id.encode("utf-8")).digest()
    top_idx = digest[0] % len(CLASSES)

    # Tạo logit giả lập có phân phối thực tế (top class ~82% - 96%)
    raw_scores: list[float] = []
    for idx in range(len(CLASSES)):
        byte_val = digest[idx + 2] / 255.0
        if idx == top_idx:
            raw_scores.append(3.4 + byte_val * 1.4)
        else:
            raw_scores.append(-0.6 + byte_val * 1.6)

    max_score = max(raw_scores)
    exps = [math.exp(s - max_score) for s in raw_scores]
    total = sum(exps)
    probs = [e / total for e in exps]

    predictions = []
    for cls_name, prob in zip(CLASSES, probs):
        meta = CLASS_METADATA.get(cls_name, {"vi_name": cls_name, "category": "Khác", "tip": ""})
        predictions.append(
            {
                "label": cls_name,
                "display_name": meta["vi_name"],
                "category": meta["category"],
                "tip": meta["tip"],
                "probability": round(prob * 100.0, 2),
            }
        )
    predictions.sort(key=lambda item: item["probability"], reverse=True)
    return predictions


def run_real_prediction(image: Image.Image, model_id: str, loaded: tuple[Any, Path]) -> list[dict[str, Any]]:
    """Chạy suy luận PyTorch thật từ checkpoint đã nạp."""
    model, _ = loaded
    device = next(model.parameters()).device
    tf = get_inference_transform(IMAGE_SIZE)
    tensor = tf(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().tolist()

    predictions = []
    for cls_name, prob in zip(CLASSES, probs):
        meta = CLASS_METADATA.get(cls_name, {"vi_name": cls_name, "category": "Khác", "tip": ""})
        predictions.append(
            {
                "label": cls_name,
                "display_name": meta["vi_name"],
                "category": meta["category"],
                "tip": meta["tip"],
                "probability": round(float(prob) * 100.0, 2),
            }
        )
    predictions.sort(key=lambda item: item["probability"], reverse=True)
    return predictions


app = FastAPI(
    title="WasteVision AI — Phân loại rác thông minh",
    description="Ứng dụng web phân loại rác 6 lớp với ResNet18 & Self-Monitoring Module (SMM).",
    version="1.0.0",
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Không tìm thấy giao diện src/web/index.html.")
    return FileResponse(index_path)


@app.get("/api/models")
async def list_models() -> dict[str, Any]:
    """Trả về danh sách mô hình kèm trạng thái checkpoint thực tế."""
    items = []
    for m in MODEL_CATALOG:
        ckpt = find_checkpoint_for_model(m["id"])
        items.append(
            {
                **m,
                "has_checkpoint": ckpt is not None,
                "mode": "pytorch" if ckpt is not None else "mock",
            }
        )
    return {
        "models": items,
        "default_model": cfg.get("model", {}).get("name", "resnet18_smm"),
        "classes": CLASSES,
    }


@app.post("/api/predict")
async def predict_endpoint(
    image: UploadFile = File(...),
    model_id: str = Form("resnet18_smm"),
) -> dict[str, Any]:
    """Nhận ảnh và model_id, trả về xác suất phân loại 6 lớp rác."""
    if model_id not in MODEL_BY_ID:
        raise HTTPException(status_code=400, detail=f"Mô hình '{model_id}' không hợp lệ.")

    filename = (image.filename or "").lower()
    ext = Path(filename).suffix
    if image.content_type and image.content_type not in ALLOWED_CONTENT_TYPES:
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Định dạng tệp không hợp lệ. Vui lòng tải ảnh JPG, PNG hoặc WEBP.",
            )

    raw_bytes = await image.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Tệp ảnh trống. Vui lòng chọn ảnh khác.")
    if len(raw_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Dung lượng ảnh vượt quá giới hạn 10 MB. Vui lòng chọn ảnh nhỏ hơn.",
        )

    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Không thể đọc dữ liệu ảnh. Tệp có thể bị hỏng hoặc không phải hình ảnh hợp lệ.",
        )

    start_time = time.perf_counter()
    loaded = load_pytorch_model(model_id)

    if loaded is not None:
        predictions = run_real_prediction(pil_image, model_id, loaded)
        mode = "pytorch"
        inference_seconds = round(time.perf_counter() - start_time, 3)
    else:
        await asyncio.sleep(1.2)
        predictions = run_mock_prediction(raw_bytes, model_id)
        mode = "mock"
        inference_seconds = round(time.perf_counter() - start_time, 2)

    model_info = MODEL_BY_ID[model_id]
    return {
        "model_id": model_id,
        "model_name": model_info["name"],
        "mode": mode,
        "inference_time_seconds": inference_seconds,
        "top_prediction": predictions[0],
        "predictions": predictions,
    }


if __name__ == "__main__":
    import uvicorn

    print("Đang khởi chạy WasteVision AI tại http://127.0.0.1:8000 ...")
    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=True)
