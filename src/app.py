"""EcoSort AI – ứng dụng phân loại rác bằng AI (1 file duy nhất, không cần thư mục frontend).

File này gồm 3 phần rõ ràng:
  1. UI_CONFIG      : cấu hình chữ trang mở đầu, danh sách mô hình, loại rác & khuyến nghị xử lý.
  2. Mô hình PyTorch: nạp checkpoint ResNet18 cục bộ, tiền xử lý và dự đoán.
  3. Máy chủ + UI   : phục vụ giao diện HTML/CSS/JS nhúng sẵn + API /api/health, /api/predict
                      (tự nhận diện khi chạy bằng `streamlit run` hoặc `python app.py`).

Cách chạy:
    .\\.venv\\Scripts\\python.exe src\\app.py --port 8080 --open
    .\\.venv\\Scripts\\python.exe -m streamlit run src\\app.py --server.address 0.0.0.0
    .\\.venv\\Scripts\\python.exe src\\app.py --host 0.0.0.0 --https --port 8443   (điện thoại cùng Wi-Fi)

Lưu ý: camera trên trình duyệt chỉ hoạt động trên HTTPS hoặc localhost/127.0.0.1.
Khi chạy streamlit, app tự mở thêm cổng HTTPS (chứng chỉ tự ký) để điện thoại cùng mạng dùng được camera.
"""

from __future__ import annotations

import argparse
import base64
import io
import datetime
import html
import ipaddress
import json
import socket
import ssl
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Mapping
from email import policy
from email.parser import BytesParser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torch.nn import functional as func
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

PROJECT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PROJECT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.gradcam import GradCAM  # noqa: E402
from src.models.resnet18 import (  # noqa: E402
    SUPPORTED_MODELS,
    create_resnet18,
    infer_attention_layer,
    load_resnet18_state_dict,
)
from src.training.utils import configure_console_encoding, load_config  # noqa: E402

PROJECT_CONFIG = load_config()
DEFAULT_CLASSES = tuple(PROJECT_CONFIG["dataset"]["classes"])


# =============================================================================
# 1. CẤU HÌNH GIAO DIỆN & KHUYẾN NGHỊ (sửa tại đây, không cần đụng vào HTML/CSS/JS)
# =============================================================================
UI_CONFIG: dict[str, Any] = {
    "project": {
        "name": "EcoSort AI",
        "tagline": "Phân loại rác bằng trí tuệ nhân tạo",
        "heroEyebrow": "Đồ án MAT3508 · VNU-HUS",
        "heroTitle": "Mỗi ngày, hàng nghìn tấn rác bị chôn lấp chỉ vì phân loại sai.",
        "heroDescription": (
            "Phần lớn rác sinh hoạt có thể tái chế, "
            "nhưng người dùng thường không chắc một món đồ nên bỏ vào thùng nào. "
            "EcoSort AI nhận diện loại rác từ một bức ảnh và gợi ý cách xử lý đúng chỉ trong vài giây."
        ),
        "footer": "© 2026 EcoSort AI · Đồ án cuối kỳ MAT3508 – Trường ĐH Khoa học Tự nhiên, ĐHQGHN",
    },
    "api": {
        # "auto" = có máy chủ thì gọi thật, không thì giả lập; "mock" = luôn giả lập; "real" = luôn gọi thật
        "mode": "auto",
        "predictUrl": "/api/predict",
        "healthUrl": "/api/health",
        "statusUrl": "/api/status",
        "timeoutMs": 180000,
        "mockDelayMs": [1500, 2500],
    },
    "upload": {
        "acceptedTypes": ["image/jpeg", "image/png", "image/webp", "image/bmp", "image/x-ms-bmp"],
        "acceptedLabel": "JPG, PNG, WEBP hoặc BMP",
        "maxSizeMB": 10,
    },
    "lowConfidenceThreshold": 60,  # [NGƯỠNG] – dưới mức này (%) sẽ hiện cảnh báo
    "defaultModelId": "resnet18_cbam",
    "models": [
        {
            "id": "resnet18_scratch",
            "name": "ResNet-18 (Scratch)",
            "short": "RN",
            "description": "ResNet-18 khởi tạo ngẫu nhiên và huấn luyện trên bộ dữ liệu rác.",
            "badge": "Baseline",
        },
        {
            "id": "resnet18_fine_tune",
            "name": "ResNet-18 (Fine-tune)",
            "short": "FT",
            "description": "Tinh chỉnh toàn bộ ResNet-18 pretrained từ ImageNet.",
            "badge": "Transfer learning",
        },
        {
            "id": "resnet18_smm",
            "name": "ResNet-18 + SMM",
            "short": "SMM",
            "description": "ResNet-18 fine-tune tích hợp Self-Monitoring Module.",
            "badge": "Attention",
        },
        {
            "id": "resnet18_eca",
            "name": "ResNet-18 + ECA",
            "short": "ECA",
            "description": "ResNet-18 fine-tune tích hợp Efficient Channel Attention.",
            "badge": "Attention",
        },
        {
            "id": "resnet18_cbam",
            "name": "ResNet-18 + CBAM",
            "short": "CBAM",
            "description": "ResNet-18 fine-tune tích hợp Channel and Spatial Attention.",
            "badge": "Attention",
        },
    ],
    "classes": [
        {
            "key": "plastic",
            "name": "Nhựa",
            "aliases": ["nhựa"],
            "recyclable": True,
            "bin": {"name": "Thùng rác tái chế – Nhựa & kim loại", "color": "#F5B400"},
            "steps": [
                "Đổ hết chất lỏng, tráng sơ chai/hộp bằng nước.",
                "Tháo nắp và nhãn nếu dễ tách, bóp dẹp để tiết kiệm chỗ.",
                "Bỏ vào thùng tái chế hoặc gom bán cho điểm thu mua phế liệu.",
            ],
            "notes": "Túi nilon mỏng, hộp xốp dính dầu mỡ thường không tái chế được – hãy bỏ vào rác còn lại.",
        },
        {
            "key": "paper",
            "name": "Giấy",
            "aliases": ["giấy"],
            "recyclable": True,
            "bin": {"name": "Thùng rác tái chế – Giấy", "color": "#2F6BFF"},
            "steps": [
                "Giữ giấy khô, sạch; gỡ ghim bấm, kẹp, băng dính.",
                "Xếp phẳng hoặc gấp gọn, buộc thành xấp.",
                "Bỏ vào thùng giấy tái chế hoặc gom bán phế liệu.",
            ],
            "notes": "Giấy ăn đã dùng, giấy dính thức ăn hay giấy tráng nhựa/bạc không tái chế được.",
        },
        {
            "key": "cardboard",
            "name": "Bìa các-tông",
            "aliases": ["bìa", "carton"],
            "recyclable": True,
            "bin": {"name": "Thùng rác tái chế – Giấy", "color": "#2F6BFF"},
            "steps": [
                "Bóc băng keo, tem nhãn và vật liệu chèn (xốp, nilon).",
                "Gấp dẹp thùng để giảm thể tích.",
                "Giữ khô ráo rồi bỏ vào thùng giấy tái chế.",
            ],
            "notes": "Hộp thấm dầu mỡ nhiều nên cắt bỏ phần bẩn trước khi tái chế.",
        },
        {
            "key": "metal",
            "name": "Kim loại",
            "aliases": ["kim loại"],
            "recyclable": True,
            "bin": {"name": "Thùng rác tái chế – Nhựa & kim loại", "color": "#F5B400"},
            "steps": [
                "Đổ hết đồ uống/thức ăn còn sót, tráng sạch lon hộp.",
                "Ép dẹp lon nhôm nếu có thể.",
                "Bỏ vào thùng tái chế hoặc gom bán phế liệu.",
            ],
            "notes": "Bình gas mini, bình xịt còn áp suất là rác nguy hại – không ép, không đốt.",
        },
        {
            "key": "glass",
            "name": "Thủy tinh",
            "aliases": ["thủy tinh"],
            "recyclable": True,
            "bin": {"name": "Thùng rác tái chế – Thủy tinh", "color": "#14A37F"},
            "steps": [
                "Tráng sạch chai lọ, tháo nắp kim loại/nhựa.",
                "Để nguyên chai; nếu đã vỡ, gói kỹ bằng giấy báo dày.",
                "Ghi chú “thủy tinh vỡ” bên ngoài trước khi bỏ vào thùng.",
            ],
            "notes": "Gương, kính cường lực, bóng đèn không cùng loại với chai lọ thủy tinh.",
        },
        {
            "key": "trash",
            "name": "Rác thải khác",
            "aliases": ["rác khác", "other"],
            "recyclable": False,
            "bin": {"name": "Thùng rác thải sinh hoạt còn lại", "color": "#5B6478"},
            "steps": [
                "Gom vào túi kín, buộc chặt miệng túi.",
                "Bỏ vào thùng rác sinh hoạt thông thường.",
                "Tách riêng pin, bóng đèn, thuốc hết hạn để đưa tới điểm thu gom rác nguy hại.",
            ],
            "notes": "Hạn chế dùng đồ nhựa một lần để giảm lượng rác không tái chế được.",
        },
    ],
}


# =============================================================================
# 2. CẤU HÌNH MÁY CHỦ & KIẾN TRÚC MÔ HÌNH PYTORCH
# =============================================================================
MODEL_DIR = PROJECT_ROOT / "models"

CERT_DIR = PROJECT_DIR / "certs"
HTTPS_PORT = 8443  # cổng HTTPS cho điện thoại cùng mạng (tự đổi cổng khác nếu bị chiếm)
MAX_UPLOAD_MB = 10
MAX_IMAGE_PIXELS = 40_000_000
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp", "image/bmp", "image/x-ms-bmp"}
DEFAULT_IMAGE_SIZE = int(PROJECT_CONFIG["dataset"]["image_size"])
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    model_id: {
        "arch": "resnet18",
        "files": [f"{model_id}_best_model.pt", f"{model_id}_best_model.pth"],
    }
    for model_id in SUPPORTED_MODELS
}

PREFERRED_STAGE2_RUNS = {
    "resnet18_cbam": "resnet18_finetune_cbam_layer4_stage2_06122026_140203",
}

_model_cache: dict[tuple[str, int], tuple[nn.Module, tuple[str, ...], Compose, dict[str, Any]]] = {}
_model_lock = threading.Lock()
_infer_lock = threading.Lock()

# --- Nhật ký thông báo: in ra console và để giao diện web lấy qua /api/status ---
_notice_lock = threading.Lock()
_notices: list[dict[str, Any]] = []
_notice_seq = 0


def notify(message: str, level: str = "info") -> None:
    """In thông báo ra màn hình (console) và lưu lại để giao diện web hiển thị."""
    global _notice_seq
    stream = sys.stderr if level == "error" else sys.stdout
    encoding = stream.encoding or "utf-8"
    console_message = message.encode(encoding, errors="backslashreplace").decode(encoding)
    print(f"[EcoSort AI] {console_message}", file=stream, flush=True)
    with _notice_lock:
        _notice_seq += 1
        _notices.append({"id": _notice_seq, "level": level, "message": message})
        del _notices[:-100]


def notices_since(since: int) -> tuple[list[dict[str, Any]], int]:
    """Trả về (các thông báo có id > since, id mới nhất)."""
    with _notice_lock:
        return [n for n in _notices if n["id"] > since], _notice_seq


def _model_title(model_id: str) -> str:
    for item in UI_CONFIG["models"]:
        if item["id"] == model_id:
            return str(item["name"])
    return model_id


def _search_local_checkpoint(model_id: str) -> Path | None:
    """Ưu tiên checkpoint stage 2, rồi mới dùng checkpoint mới nhất còn lại."""
    entry = MODEL_REGISTRY.get(model_id)
    if entry is None or not MODEL_DIR.is_dir():
        return None

    preferred_run = PREFERRED_STAGE2_RUNS.get(model_id)
    if preferred_run:
        for pattern in entry["files"]:
            preferred_path = MODEL_DIR / preferred_run / pattern
            if preferred_path.is_file():
                return preferred_path

    for pattern in entry["files"]:
        matches = [path for path in MODEL_DIR.rglob(pattern) if path.is_file()]
        if matches:
            return max(matches, key=lambda path: path.stat().st_mtime_ns)
    return None


def find_checkpoint(model_id: str) -> Path | None:
    """Tìm checkpoint cục bộ của mô hình trong thư mục models/."""
    return _search_local_checkpoint(model_id)


def build_transform(image_size: int) -> Compose:
    """Tiền xử lý giống lúc đánh giá: resize -> tensor -> chuẩn hóa ImageNet."""
    return Compose(
        [Resize((image_size, image_size)), ToTensor(), Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    )


def load_model(model_id: str) -> tuple[nn.Module, tuple[str, ...], Compose, dict[str, Any]]:
    """Nạp (hoặc lấy từ bộ nhớ đệm gắn với mtime) mô hình theo id."""
    if model_id not in MODEL_REGISTRY:
        raise ValueError(f"Mô hình '{model_id}' không có trong MODEL_REGISTRY.")
    path = find_checkpoint(model_id)
    if path is None:
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint cho mô hình '{model_id}' trong {MODEL_DIR}. "
            f"Hãy huấn luyện mô hình hoặc đặt checkpoint đúng tên vào thư mục models/."
        )

    mtime_ns = path.stat().st_mtime_ns
    cache_key = (model_id, mtime_ns)
    with _model_lock:
        if cache_key in _model_cache:
            return _model_cache[cache_key]

        title = _model_title(model_id)
        notify(f"Đang nạp checkpoint '{title}' từ {path.name}…")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Checkpoint phải là state_dict hoặc dictionary.")
        metadata = checkpoint.get("metadata", {}) or {}
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))

        classes = tuple(metadata.get("classes") or metadata.get("class_names") or DEFAULT_CLASSES)
        image_size = int(metadata.get("image_size") or DEFAULT_IMAGE_SIZE)
        attention_layer = infer_attention_layer(model_id, state_dict)

        model = create_resnet18(
            model_id,
            num_classes=len(classes),
            pretrained=False,
            attention_layer=attention_layer,
        )
        load_resnet18_state_dict(model, state_dict)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()

        info = {"checkpoint": path.name, "image_size": image_size, **metadata}
        _model_cache[cache_key] = (model, classes, build_transform(image_size), info)
        notify(f"Đã nạp xong mô hình '{title}' ({path.name}) trên {device.type.upper()}.")
        return _model_cache[cache_key]


def open_image(raw: bytes) -> Image.Image:
    """Mở ảnh từ bytes, kiểm tra giới hạn kích thước, sửa xoay theo EXIF và chuyển sang RGB."""
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Ảnh lớn hơn {MAX_UPLOAD_MB} MB.")
    try:
        image = Image.open(io.BytesIO(raw))
        if image.width * image.height > MAX_IMAGE_PIXELS:
            raise ValueError("Độ phân giải ảnh quá lớn.")
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("Không đọc được ảnh. Hãy dùng ảnh JPG, PNG, WEBP hoặc BMP.") from error


def _select_gradcam_target(model: nn.Module, arch: str) -> tuple[nn.Module, str] | None:
    """Chọn tầng tích chập cuối để tính Grad-CAM theo kiến trúc mô hình."""
    if arch == "resnet18" and hasattr(model, "layer4"):
        return model.layer4[-1], "layer4[-1]"
    return None


def _apply_jet_colormap(cam_01: np.ndarray) -> np.ndarray:
    """Ánh xạ ma trận [H, W] trong [0, 1] sang ảnh RGB [H, W, 3] theo bảng màu Jet."""
    v = np.clip(cam_01, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def _encode_png_data_uri(rgb_float: np.ndarray) -> str:
    """Mã hóa ảnh RGB float [0, 1] thành chuỗi PNG base64 data URI."""
    buf = io.BytesIO()
    uint8_img = np.rint(np.clip(rgb_float, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(uint8_img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_gradcam_payload(
    image: Image.Image,
    cam: torch.Tensor,
    target_layer_name: str,
    predicted_label: str,
) -> dict[str, Any]:
    """Tạo ảnh Grad-CAM overlay & heatmap cùng tỷ lệ với ảnh gốc (tối đa 720px)."""
    max_side = 720
    w, h = image.size
    scale = min(1.0, max_side / max(w, h))
    disp_w, disp_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    disp_img = image.resize((disp_w, disp_h), Image.Resampling.BILINEAR)

    cam_resized = func.interpolate(
        cam.detach().cpu().unsqueeze(0).unsqueeze(0),
        size=(disp_h, disp_w),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()
    cam_min = float(cam_resized.min())
    cam_max = float(cam_resized.max())
    if cam_max > cam_min:
        cam_resized = (cam_resized - cam_min) / (cam_max - cam_min)

    orig_rgb = np.asarray(disp_img, dtype=np.float32) / 255.0
    heatmap_rgb = _apply_jet_colormap(cam_resized)
    overlay_rgb = np.clip(0.55 * orig_rgb + 0.45 * heatmap_rgb, 0.0, 1.0)

    return {
        "overlay": _encode_png_data_uri(overlay_rgb),
        "heatmap": _encode_png_data_uri(heatmap_rgb),
        "target_layer": target_layer_name,
        "predicted_label": predicted_label,
    }


def predict_with_gradcam(model_id: str, image: Image.Image) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Dự đoán một ảnh kèm bản đồ Grad-CAM cho lớp có xác suất cao nhất."""
    model, classes, transform, _ = load_model(model_id)
    device = next(model.parameters()).device
    batch = transform(image).unsqueeze(0).to(device)
    arch = MODEL_REGISTRY[model_id]["arch"]
    target = _select_gradcam_target(model, arch)

    gradcam_payload: dict[str, Any] | None = None
    probs: list[float] | None = None

    with _infer_lock:
        if target is not None:
            target_layer, target_layer_name = target
            cam_engine = GradCAM(model, target_layer)
            try:
                cam = torch.from_numpy(cam_engine.generate(batch))
                with torch.inference_mode():
                    probabilities = torch.softmax(model(batch), dim=1)[0].cpu()
                probs = probabilities.tolist()
                if probs:
                    pred_label = classes[int(probabilities.argmax())]
                    gradcam_payload = _build_gradcam_payload(image, cam, target_layer_name, pred_label)
            except Exception as error:  # noqa: BLE001
                notify(f"Không thể tạo Grad-CAM: {error}", "error")
                gradcam_payload = None
            finally:
                cam_engine.close()

        if probs is None:
            with torch.inference_mode():
                probs = torch.softmax(model(batch), dim=1)[0].cpu().tolist()

    results = [{"label": c, "confidence": round(p * 100, 1)} for c, p in zip(classes, probs)]
    results.sort(key=lambda r: r["confidence"], reverse=True)
    return results, gradcam_payload


def predict(model_id: str, image: Image.Image) -> list[dict[str, Any]]:
    """Dự đoán một ảnh. Trả về danh sách {label, confidence (%)} sắp xếp giảm dần."""
    results, _ = predict_with_gradcam(model_id, image)
    return results


# =============================================================================
# 3. MÁY CHỦ HTTP & GIAO DIỆN NHÚNG SẴN
# =============================================================================
def parse_multipart(content_type: str, body: bytes) -> dict[str, tuple[bytes, str | None]]:
    """Tách multipart/form-data thành {tên_trường: (dữ_liệu, content_type)}."""
    message = BytesParser(policy=policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body
    )
    if not message.is_multipart():
        raise ValueError("Yêu cầu phải là multipart/form-data.")
    fields: dict[str, tuple[bytes, str | None]] = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name:
            fields[str(name)] = (part.get_payload(decode=True) or b"", part.get_content_type())
    return fields


def build_html() -> bytes:
    """Tạo trang HTML hoàn chỉnh (nhúng sẵn UI_CONFIG, CSS và JS)."""
    cfg_json = json.dumps(UI_CONFIG, ensure_ascii=False).replace("</", "<\\/")
    return HTML_TEMPLATE.replace("__APP_CONFIG_JSON__", cfg_json).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "EcoSortAI/1.0"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        self._json({"error": message}, status)

    def log_message(self, fmt: str, *args: Any) -> None:
        if args and "/api/" in str(args[0]) and "/api/status" not in str(args[0]):
            super().log_message(fmt, *args)

    def do_GET(self) -> None:  # noqa: N802
        route = self.path.split("?", 1)[0]
        if route == "/api/health":
            models = []
            for model_id in MODEL_REGISTRY:
                ckpt = find_checkpoint(model_id)
                models.append({"id": model_id, "available": ckpt is not None, "checkpoint": ckpt.name if ckpt else None})
            self._json({"status": "ok", "models": models, "classes": list(DEFAULT_CLASSES)})
            return
        if route == "/api/status":
            try:
                since = int(parse_qs(urlsplit(self.path).query).get("since", ["0"])[0])
            except ValueError:
                since = 0
            notices, latest = notices_since(since)
            self._json({"notices": notices, "latest": latest})
            return
        if route in ("", "/", "/index.html"):
            self._send(HTTPStatus.OK, build_html(), "text/html; charset=utf-8")
            return
        self._error("Không tìm thấy trang.", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/predict":
            self._error("Không tìm thấy API.", HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise ValueError("Thiếu dữ liệu ảnh.")
            if length > MAX_UPLOAD_MB * 1024 * 1024 + 64 * 1024:
                self._error(f"Ảnh lớn hơn {MAX_UPLOAD_MB} MB.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                return
            fields = parse_multipart(self.headers.get("Content-Type", ""), self.rfile.read(length))
            if "image" not in fields:
                raise ValueError("Thiếu trường 'image'.")
            raw, mime = fields["image"]
            if mime not in ALLOWED_MIME:
                raise ValueError("Chỉ nhận ảnh JPG, PNG, WEBP hoặc BMP.")
            model_id = fields.get("model", (b"", None))[0].decode("utf-8").strip()

            image = open_image(raw)
            started = time.perf_counter()
            predictions, gradcam = predict_with_gradcam(model_id, image)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            self._json({"model": model_id, "elapsed_ms": elapsed_ms, "predictions": predictions, "gradcam": gradcam})
        except FileNotFoundError as error:
            self._error(str(error), HTTPStatus.SERVICE_UNAVAILABLE)
        except (ValueError, KeyError, RuntimeError) as error:
            self._error(str(error))
        except Exception as error:  # noqa: BLE001
            self._error(f"Lỗi máy chủ: {error}", HTTPStatus.INTERNAL_SERVER_ERROR)


def is_running_in_streamlit() -> bool:
    """Kiểm tra xem app.py có đang được chạy qua `streamlit run` hay không."""
    try:
        import streamlit as st

        return bool(st.runtime.exists())
    except Exception:  # noqa: BLE001
        return False


def get_lan_ip() -> str:
    """Địa chỉ IP của laptop trong mạng LAN (không gửi gói tin nào ra ngoài)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("10.255.255.255", 1))
        return str(sock.getsockname()[0])
    except OSError:
        return "127.0.0.1"
    finally:
        sock.close()


def ensure_self_signed_cert(ip: str) -> tuple[Path, Path] | None:
    """Tạo (hoặc dùng lại) chứng chỉ HTTPS tự ký cho localhost + IP LAN. Trả về (crt, key) hoặc None."""
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    crt = CERT_DIR / f"ecosort-{ip}.crt"
    key = CERT_DIR / f"ecosort-{ip}.key"
    if crt.is_file() and key.is_file():
        return crt, key

    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "EcoSort AI")])
        san = x509.SubjectAlternativeName(
            [
                x509.DNSName("localhost"),
                x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                x509.IPAddress(ipaddress.ip_address(ip)),
            ]
        )
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(private_key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=825))
            .add_extension(san, critical=False)
            .sign(private_key, hashes.SHA256())
        )
        key.write_bytes(
            private_key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )
        crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
        return crt, key
    except ImportError:
        pass
    except Exception as error:  # noqa: BLE001
        print(f"[EcoSort AI] Tạo chứng chỉ bằng cryptography lỗi: {error}", file=sys.stderr)

    # Dự phòng: dùng openssl nếu máy có sẵn.
    try:
        subprocess.run(
            [
                "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "825",
                "-keyout", str(key), "-out", str(crt), "-subj", "/CN=EcoSort AI",
                "-addext", f"subjectAltName=DNS:localhost,IP:127.0.0.1,IP:{ip}",
            ],
            check=True,
            capture_output=True,
        )
        return crt, key
    except Exception:  # noqa: BLE001
        print(
            "[EcoSort AI] Không tạo được chứng chỉ HTTPS. Hãy cài: python -m pip install -U cryptography",
            file=sys.stderr,
        )
        return None


def make_server(host: str, port: int, https_ip: str | None = None) -> ThreadingHTTPServer:
    """Tạo máy chủ HTTP; nếu có https_ip thì bọc TLS bằng chứng chỉ tự ký."""
    server = ThreadingHTTPServer((host, port), Handler)
    if https_ip is not None:
        files = ensure_self_signed_cert(https_ip)
        if files is None:
            server.server_close()
            raise RuntimeError("Không tạo được chứng chỉ HTTPS (cần thư viện 'cryptography' hoặc 'openssl').")
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(str(files[0]), str(files[1]))
        server.socket = context.wrap_socket(server.socket, server_side=True)
    return server


def print_phone_hint(url: str) -> None:
    """In địa chỉ cho điện thoại (kèm mã QR nếu máy có thư viện qrcode)."""
    print(f"📱 Điện thoại cùng Wi-Fi: mở {url}")
    print("   (lần đầu trình duyệt cảnh báo chứng chỉ tự ký → chọn Nâng cao → Tiếp tục để dùng camera)")
    try:
        import qrcode

        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.print_ascii(invert=True)
    except Exception:  # noqa: BLE001
        pass


def render_streamlit_host() -> None:
    """Chạy bằng `streamlit run`: bật máy chủ nền cho laptop (iframe) và cổng HTTPS cho điện thoại."""
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(
        page_title="EcoSort AI – Phân loại rác bằng AI",
        page_icon="♻️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    @st.cache_resource(show_spinner=False)
    def _start_servers() -> dict[str, Any]:
        ip = get_lan_ip()
        # 1) HTTP chỉ trong máy: nhúng iframe trên laptop (localhost được trình duyệt coi là an toàn → có camera).
        local = make_server("127.0.0.1", 0)
        threading.Thread(target=local.serve_forever, daemon=True).start()
        info: dict[str, Any] = {"local_port": local.server_address[1], "ip": ip, "phone_url": None, "https": False}

        # 2) HTTPS cho cả mạng LAN: điện thoại mở trực tiếp địa chỉ này để dùng camera.
        try:
            try:
                secure = make_server("0.0.0.0", HTTPS_PORT, ip)
            except OSError:
                secure = make_server("0.0.0.0", 0, ip)
            threading.Thread(target=secure.serve_forever, daemon=True).start()
            info["phone_url"] = f"https://{ip}:{secure.server_address[1]}"
            info["https"] = True
        except Exception as error:  # noqa: BLE001
            print(f"[EcoSort AI] Không bật được HTTPS cho điện thoại: {error}", file=sys.stderr)
            # Dự phòng: HTTP thường (điện thoại vẫn tải ảnh / mở camera hệ thống để chụp được).
            plain = make_server("0.0.0.0", 0)
            threading.Thread(target=plain.serve_forever, daemon=True).start()
            info["phone_url"] = f"http://{ip}:{plain.server_address[1]}"
        print_phone_hint(info["phone_url"])
        return info

    info = _start_servers()

    # Xác định trình duyệt đang truy cập từ chính laptop hay từ thiết bị khác (điện thoại).
    try:
        request_host = str(st.context.headers.get("Host", ""))
    except Exception:  # noqa: BLE001
        request_host = ""
    hostname = request_host.rsplit(":", 1)[0].strip("[]").lower() if request_host else ""
    is_local_client = hostname in ("", "localhost", "127.0.0.1", "::1")

    phone_url = str(info["phone_url"])
    if not is_local_client:
        # Từ điện thoại: iframe trong trang http không có camera → chuyển sang địa chỉ HTTPS riêng.
        port = phone_url.rsplit(":", 1)[1]
        scheme = "https" if info["https"] else "http"
        target = html.escape(f"{scheme}://{hostname}:{port}")
        st.markdown(
            f"""
            <div style="max-width:520px;margin:12vh auto 0;padding:28px 24px;border-radius:20px;
                        background:#0B1F4B;color:#fff;text-align:center;font-family:system-ui,sans-serif;">
              <div style="font-size:42px;">♻️</div>
              <h2 style="margin:8px 0 6px;color:#fff;">EcoSort AI</h2>
              <p style="color:rgba(235,241,255,.85);margin:0 0 20px;">
                Để dùng <b>camera</b> trên điện thoại, hãy mở giao diện qua địa chỉ HTTPS bên dưới.
              </p>
              <a href="{target}" style="display:inline-block;padding:14px 26px;border-radius:999px;
                 background:#E0246F;color:#fff;font-weight:700;text-decoration:none;">Mở EcoSort AI</a>
              <p style="font-size:13px;color:rgba(235,241,255,.7);margin:18px 0 0;">
                Lần đầu trình duyệt sẽ cảnh báo chứng chỉ tự ký: chọn <b>Nâng cao → Tiếp tục truy cập</b>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    url = f"http://127.0.0.1:{info['local_port']}"
    st.markdown(
        f"""
        <style>
          header[data-testid="stHeader"],
          div[data-testid="stToolbar"],
          div[data-testid="stDecoration"],
          section[data-testid="stSidebar"],
          #MainMenu, footer {{ display: none !important; }}
          .block-container {{ padding: 0 !important; margin: 0 !important; max-width: 100% !important; }}
          iframe[title="st.iframe"], iframe {{
            position: fixed; inset: 0; width: 100vw !important; height: 100vh !important;
            border: 0 !important; z-index: 9999;
          }}
          .ecosort-open-tab {{
            position: fixed; right: 14px; bottom: 14px; z-index: 10000;
            padding: 8px 14px; border-radius: 999px;
            background: rgba(11, 31, 75, .86); color: #fff;
            border: 1px solid rgba(255, 77, 141, .6);
            font: 600 12.5px/1.2 "Be Vietnam Pro", system-ui, sans-serif;
            text-decoration: none; box-shadow: 0 8px 24px rgba(11, 31, 75, .35);
            backdrop-filter: blur(8px);
          }}
          .ecosort-open-tab:hover {{ background: #E0246F; border-color: #E0246F; }}
        </style>
        <a class="ecosort-open-tab" href="{html.escape(phone_url)}" target="_blank" rel="noopener">📱 Điện thoại (cùng Wi-Fi): {html.escape(phone_url)} ↗</a>
        """,
        unsafe_allow_html=True,
    )
    components.iframe(url, height=900, scrolling=True)


def run_server(host: str = "127.0.0.1", port: int = 8000, open_browser: bool = False, use_https: bool = False) -> None:
    """Khởi động máy chủ web (tùy chọn HTTPS tự ký để điện thoại dùng được camera)."""
    lan_ip = get_lan_ip()
    try:
        server = make_server(host, port, lan_ip if use_https else None)
    except RuntimeError as error:
        print(f"[EcoSort AI] {error}", file=sys.stderr)
        sys.exit(1)
    scheme = "https" if use_https else "http"
    shown_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    url = f"{scheme}://{shown_host}:{port}"
    print(f"♻️  EcoSort AI đang chạy tại {url}  (Ctrl+C để dừng)")
    if host in ("0.0.0.0", ""):
        if use_https:
            print_phone_hint(f"https://{lan_ip}:{port}")
        else:
            print(f"📱 Điện thoại cùng Wi-Fi: http://{lan_ip}:{port}  (thêm --https để dùng camera trực tiếp)")
    for model_id in MODEL_REGISTRY:
        ckpt = find_checkpoint(model_id)
        print(f"   • {model_id:<17} {'✔ ' + ckpt.name if ckpt else '✘ chưa có checkpoint trong models/'}")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng máy chủ.")
    finally:
        server.server_close()


def main() -> None:
    configure_console_encoding()
    if is_running_in_streamlit():
        render_streamlit_host()
        return

    parser = argparse.ArgumentParser(description="EcoSort AI – giao diện phân loại rác")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ lắng nghe (0.0.0.0 để điện thoại cùng mạng truy cập)")
    parser.add_argument("--port", type=int, default=8000, help="Cổng (mặc định 8000)")
    parser.add_argument("--open", action="store_true", help="Tự mở trình duyệt")
    parser.add_argument("--https", action="store_true", help="Bật HTTPS tự ký để camera chạy trên điện thoại")
    args = parser.parse_args()
    run_server(args.host, args.port, args.open, args.https)


# =============================================================================
# 4. MẪU HTML/CSS/JS NHÚNG SẴN
# =============================================================================
HTML_TEMPLATE = r"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>EcoSort AI – Phân loại rác bằng AI</title>
  <meta name="description" content="Tải ảnh hoặc chụp ảnh rác, mô hình AI dự đoán loại rác và gợi ý cách xử lý." />
  <meta name="theme-color" content="#0B1F4B" />
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='9' fill='%230B1F4B'/%3E%3Cpath d='M16 7c5 3 7 7 6 11-1 5-5 7-9 6 0-6 2-11 3-17z' fill='%23FF4D8D'/%3E%3C/svg%3E" />
  <!-- Font hỗ trợ tiếng Việt có dấu -->
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <style>
/* =============================================================================
 * EcoSort AI – Giao diện
 * Màu: xanh dương đậm (khung/nền) · trắng (bề mặt nội dung) · hồng (điểm nhấn/hành động)
 * Animation chỉ dùng transform / translate / scale / opacity để mượt.
 * ========================================================================== */

/* ---------- 1. Biến thiết kế ---------- */
:root {
  --navy-900: #0B1F4B;
  --navy-800: #14306E;
  --navy-600: #2447A8;
  --navy-100: #E3EAFB;
  --white: #FFFFFF;
  --bg: #F5F8FF;
  --pink: #FF4D8D;
  --pink-strong: #E0246F;
  --pink-soft: #FFE4EF;

  --ink: #0B1F4B;
  --ink-2: #44506B;
  --ink-3: #6B7690;
  --line: #E1E7F5;
  --warn: #B45309;
  --warn-bg: #FFF6E5;
  --danger: #C2183F;

  --r-sm: 12px;
  --r-md: 16px;
  --r-lg: 20px;
  --r-xl: 24px;

  --shadow-sm: 0 1px 2px rgba(11, 31, 75, .06), 0 2px 8px rgba(11, 31, 75, .05);
  --shadow-md: 0 4px 12px rgba(11, 31, 75, .06), 0 16px 40px -12px rgba(11, 31, 75, .16);
  --shadow-lg: 0 10px 30px rgba(11, 31, 75, .10), 0 40px 80px -24px rgba(11, 31, 75, .30);
  --glow-pink: 0 0 0 1px rgba(255, 77, 141, .55), 0 12px 36px -8px rgba(255, 77, 141, .45);

  --ease-out: cubic-bezier(.22, 1, .36, 1);
  --ease-io: cubic-bezier(.65, 0, .35, 1);

  --sb: 312px;     /* độ rộng thanh bên */
  --rail: 76px;    /* độ rộng thanh hẹp khi thu gọn */
  --font: "Be Vietnam Pro", "Plus Jakarta Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}

/* ---------- 2. Nền tảng ---------- */
*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; -webkit-text-size-adjust: 100%; }
body {
  margin: 0;
  font-family: var(--font);
  font-size: 16px;
  line-height: 1.6;
  color: var(--ink);
  background: var(--bg);
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}
h1, h2, h3, p { margin: 0; }
ul, ol { margin: 0; padding: 0; }
img { max-width: 100%; display: block; }
button { font: inherit; color: inherit; cursor: pointer; }
button:disabled { cursor: not-allowed; }
a { color: inherit; }
[hidden] { display: none !important; }

.container { width: min(1200px, 100% - 48px); margin-inline: auto; }
.sr-only {
  position: absolute !important; width: 1px; height: 1px; padding: 0; margin: -1px;
  overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; border: 0;
}
.skip-link {
  position: fixed; left: 16px; top: 12px; z-index: 2000;
  padding: 10px 16px; border-radius: var(--r-sm);
  background: var(--white); color: var(--navy-900); font-weight: 600;
  transform: translateY(-160%); transition: transform .2s var(--ease-out);
}
.skip-link:focus { transform: translateY(0); }

/* Focus ring rõ ràng cho điều hướng bàn phím */
:focus-visible { outline: 3px solid var(--pink); outline-offset: 3px; border-radius: 10px; }
.icon {
  width: 20px; height: 20px; flex: none;
  fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round;
}

/* ---------- 3. Nút ---------- */
.btn {
  --h: 46px;
  display: inline-flex; align-items: center; justify-content: center; gap: 10px;
  height: var(--h); padding: 0 20px;
  border: 1px solid transparent; border-radius: 999px;
  font-weight: 600; font-size: 15px; text-decoration: none; white-space: nowrap;
  transition: transform .2s var(--ease-out), box-shadow .2s var(--ease-out), background-color .2s, border-color .2s, opacity .2s;
}
.btn:active:not(:disabled) { transform: scale(.97); }
.btn--sm { --h: 38px; padding: 0 16px; font-size: 14px; }
.btn--lg { --h: 54px; padding: 0 28px; font-size: 16px; }
.btn--primary {
  background: var(--pink-strong); color: var(--white);
  box-shadow: 0 8px 24px -8px rgba(224, 36, 111, .7), inset 0 1px 0 rgba(255, 255, 255, .2);
}
.btn--primary:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 14px 30px -8px rgba(224, 36, 111, .8), inset 0 1px 0 rgba(255, 255, 255, .2); }
.btn--primary:disabled { background: #C9CFDD; box-shadow: none; color: #fff; }
.btn--ghost-light { color: var(--white); border-color: rgba(255, 255, 255, .28); background: rgba(255, 255, 255, .06); backdrop-filter: blur(6px); }
.btn--ghost-light:hover { background: rgba(255, 255, 255, .14); border-color: rgba(255, 255, 255, .5); }
.btn--outline { background: var(--white); color: var(--navy-900); border-color: var(--line); box-shadow: var(--shadow-sm); }
.btn--outline:hover:not(:disabled) { border-color: var(--pink); color: var(--pink-strong); }
.btn--quiet { --h: 40px; padding: 0 14px 0 10px; background: var(--white); border-color: var(--line); color: var(--navy-900); }
.btn--quiet:hover:not(:disabled) { border-color: var(--navy-600); }
.link-btn { background: none; border: 0; padding: 0; color: var(--pink-strong); font-weight: 600; text-decoration: underline; text-underline-offset: 3px; }

.icon-btn {
  display: inline-grid; place-items: center; width: 44px; height: 44px;
  border-radius: 50%; border: 1px solid var(--line); background: var(--white); color: var(--navy-900);
  transition: transform .2s var(--ease-out), background-color .2s;
}
.icon-btn:hover:not(:disabled) { transform: translateY(-1px); }
.icon-btn--sm { width: 32px; height: 32px; border: 0; background: transparent; }
.icon-btn--glass { width: 52px; height: 52px; background: rgba(11, 31, 75, .55); border-color: rgba(255, 255, 255, .25); color: #fff; backdrop-filter: blur(8px); }
.icon-btn--glass:hover:not(:disabled) { background: rgba(11, 31, 75, .75); }

.chip {
  display: inline-flex; align-items: center; height: 26px; padding: 0 10px;
  border-radius: 999px; background: var(--bg); border: 1px solid var(--line);
  font-size: 12.5px; font-weight: 500; color: var(--ink-2);
}

/* ---------- 4. Hệ thống màn hình (view) ---------- */
.view { min-height: 100vh; }

/* ---------- 5. MÀN HÌNH MỞ ĐẦU ---------- */
.hero {
  position: relative; isolation: isolate; overflow: hidden;
  color: var(--white);
  background:
    radial-gradient(1200px 600px at 85% -10%, rgba(36, 71, 168, .9), transparent 60%),
    linear-gradient(160deg, var(--navy-900) 0%, var(--navy-800) 55%, #10265C 100%);
  padding-bottom: 150px;
}
.hero__decor { position: absolute; inset: 0; z-index: -1; pointer-events: none; }
.blob { position: absolute; border-radius: 50%; filter: blur(70px); opacity: .55; will-change: transform; }
.blob--1 { width: 460px; height: 460px; right: -80px; top: 80px; background: var(--pink); opacity: .35; animation: float 14s ease-in-out infinite; }
.blob--2 { width: 380px; height: 380px; left: -120px; bottom: 40px; background: var(--navy-600); animation: float 18s ease-in-out infinite reverse; }
.blob--3 { width: 220px; height: 220px; left: 42%; top: 18%; background: var(--pink-strong); opacity: .22; animation: float 16s ease-in-out infinite; }
.hero__grid {
  position: absolute; inset: 0;
  background-image: linear-gradient(rgba(255, 255, 255, .05) 1px, transparent 1px), linear-gradient(90deg, rgba(255, 255, 255, .05) 1px, transparent 1px);
  background-size: 56px 56px;
  -webkit-mask-image: radial-gradient(ellipse at 70% 30%, #000 0%, transparent 70%);
          mask-image: radial-gradient(ellipse at 70% 30%, #000 0%, transparent 70%);
}
@keyframes float {
  0%, 100% { transform: translate3d(0, 0, 0) scale(1); }
  50% { transform: translate3d(30px, -40px, 0) scale(1.08); }
}

.nav { display: flex; align-items: center; gap: 24px; height: 84px; }
.nav nav { margin-left: auto; }
.nav__links { display: flex; gap: 8px; list-style: none; }
.nav__links a { display: block; padding: 8px 14px; border-radius: 999px; text-decoration: none; font-size: 15px; font-weight: 500; color: rgba(255, 255, 255, .78); transition: color .2s, background-color .2s; }
.nav__links a:hover { color: #fff; background: rgba(255, 255, 255, .08); }

.brand { display: inline-flex; align-items: center; gap: 10px; text-decoration: none; font-weight: 800; font-size: 19px; letter-spacing: -.01em; }
.brand__mark {
  display: grid; place-items: center; width: 40px; height: 40px; border-radius: 12px;
  background: linear-gradient(145deg, #fff, #E9EEFF); color: var(--pink-strong);
  box-shadow: 0 6px 20px -6px rgba(255, 77, 141, .7);
}
.brand--sm { font-size: 17px; }
.brand--sm .brand__mark { width: 36px; height: 36px; border-radius: 11px; }

.hero__body {
  display: grid; grid-template-columns: 1.15fr .85fr; gap: 56px; align-items: center;
  padding-top: 48px;
}
.eyebrow {
  display: inline-flex; align-items: center; gap: 10px;
  padding: 6px 14px 6px 10px; border-radius: 999px;
  background: rgba(255, 255, 255, .08); border: 1px solid rgba(255, 255, 255, .16);
  font-size: 13.5px; font-weight: 500; color: rgba(255, 255, 255, .88);
}
.eyebrow__dot { width: 8px; height: 8px; border-radius: 50%; background: var(--pink); box-shadow: 0 0 0 4px rgba(255, 77, 141, .25); }
.hero__title {
  margin-top: 22px;
  font-size: clamp(34px, 4.6vw, 58px); line-height: 1.12; font-weight: 800; letter-spacing: -.025em;
  text-wrap: balance;
}
.hero__lead { margin-top: 20px; max-width: 58ch; font-size: clamp(16px, 1.3vw, 18px); color: rgba(235, 241, 255, .82); }
.hero__cta { display: flex; flex-wrap: wrap; gap: 14px; margin-top: 34px; }

/* Minh họa hero */
.hero__visual { perspective: 1200px; }
.mock { position: relative; height: 440px; transform-style: preserve-3d; transform: rotateY(-12deg) rotateX(6deg); }
.mock__card { position: absolute; border-radius: var(--r-xl); box-shadow: var(--shadow-lg); }
.mock__card--photo {
  inset: 10px 40px 40px 30px; padding: 14px;
  background: linear-gradient(160deg, rgba(255, 255, 255, .16), rgba(255, 255, 255, .05));
  border: 1px solid rgba(255, 255, 255, .2); backdrop-filter: blur(10px);
  animation: bob 7s ease-in-out infinite;
}
.mock__photo {
  position: relative; height: 100%; border-radius: 16px; overflow: hidden;
  display: grid; place-items: center;
  background: radial-gradient(circle at 50% 40%, #EAF0FF, #C9D6F5 70%);
}
.mock__bottle { height: 78%; filter: drop-shadow(0 18px 20px rgba(11, 31, 75, .35)); }
.mock__scan {
  position: absolute; left: 8%; right: 8%; top: 10%; height: 3px; border-radius: 3px;
  background: linear-gradient(90deg, transparent, var(--pink), transparent);
  box-shadow: 0 0 18px 4px rgba(255, 77, 141, .55);
  animation: scan 3.2s var(--ease-io) infinite;
}
@keyframes scan { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(290px); } }
.mock__corner { position: absolute; width: 26px; height: 26px; border: 3px solid var(--pink); }
.mock__corner--tl { left: 12px; top: 12px; border-right: 0; border-bottom: 0; border-radius: 10px 0 0 0; }
.mock__corner--tr { right: 12px; top: 12px; border-left: 0; border-bottom: 0; border-radius: 0 10px 0 0; }
.mock__corner--bl { left: 12px; bottom: 12px; border-right: 0; border-top: 0; border-radius: 0 0 0 10px; }
.mock__corner--br { right: 12px; bottom: 12px; border-left: 0; border-top: 0; border-radius: 0 0 10px 0; }
.mock__card--result {
  right: -10px; bottom: 6px; width: 230px; padding: 18px 20px;
  background: var(--white); color: var(--ink);
  transform: translateZ(60px); animation: bob 6s ease-in-out infinite reverse;
}
.mock__label { font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: .08em; color: var(--ink-3); }
.mock__title { display: block; font-size: 26px; font-weight: 800; letter-spacing: -.02em; }
.mock__bar { height: 8px; margin: 10px 0 8px; border-radius: 99px; background: var(--pink-soft); overflow: hidden; }
.mock__bar span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, var(--pink-strong), var(--pink)); transform-origin: left; transform: scaleX(var(--w)); }
.mock__pct { font-size: 13px; color: var(--ink-2); font-weight: 500; }
.mock__card--tip {
  left: -6px; top: 40px; display: flex; align-items: center; gap: 10px;
  padding: 12px 16px; border-radius: 16px;
  background: var(--navy-900); border: 1px solid rgba(255, 255, 255, .14);
  font-size: 13.5px; color: rgba(255, 255, 255, .9);
  transform: translateZ(80px); animation: bob 8s ease-in-out infinite;
}
.mock__card--tip b { color: var(--pink); }
.mock__bin { width: 26px; height: 26px; border-radius: 8px; background: #F5B400; box-shadow: inset 0 -6px 0 rgba(0, 0, 0, .12); }
@keyframes bob { 0%, 100% { translate: 0 0; } 50% { translate: 0 -12px; } }

.hero__wave { position: absolute; left: 0; right: 0; bottom: -1px; width: 100%; height: 140px; }

/* Phần chọn chức năng */
.features { position: relative; padding: 24px 0 72px; outline: none; }
.section-head { max-width: 640px; margin-bottom: 32px; }
.section-head__title { margin-top: 8px; font-size: clamp(28px, 3vw, 38px); font-weight: 800; letter-spacing: -.02em; color: var(--navy-900); }
.section-head__desc { margin-top: 8px; color: var(--ink-2); }

.option-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 380px), 1fr)); gap: 24px; }
.option-card {
  position: relative; display: grid; grid-template-columns: auto 1fr auto; align-items: start; gap: 20px;
  padding: 28px; text-align: left;
  background: var(--white); border: 1px solid var(--line); border-radius: var(--r-xl);
  box-shadow: var(--shadow-md);
  transition: transform .35s var(--ease-out), box-shadow .35s var(--ease-out), border-color .35s;
}
.option-card::after { /* viền phát sáng hồng */
  content: ""; position: absolute; inset: -1px; border-radius: inherit; pointer-events: none;
  box-shadow: var(--glow-pink); opacity: 0; transition: opacity .35s var(--ease-out);
}
.option-card:hover, .option-card:focus-visible { transform: translateY(-6px); border-color: var(--pink); box-shadow: var(--shadow-lg); }
.option-card:hover::after, .option-card:focus-visible::after { opacity: 1; }
.option-card__icon {
  display: grid; place-items: center; width: 60px; height: 60px; border-radius: 18px;
  background: linear-gradient(145deg, var(--navy-800), var(--navy-900)); color: var(--pink);
  box-shadow: 0 10px 24px -10px rgba(11, 31, 75, .7);
}
.option-card__icon .icon { width: 28px; height: 28px; }
.option-card__body { display: grid; gap: 6px; }
.option-card__title { font-size: 20px; font-weight: 700; letter-spacing: -.01em; color: var(--navy-900); }
.option-card__desc { color: var(--ink-2); font-size: 15px; }
.option-card__meta { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
.option-card__arrow {
  display: grid; place-items: center; width: 44px; height: 44px; border-radius: 50%;
  background: var(--pink-soft); color: var(--pink-strong);
  transition: transform .35s var(--ease-out), background-color .35s, color .35s;
}
.option-card:hover .option-card__arrow, .option-card:focus-visible .option-card__arrow { background: var(--pink-strong); color: #fff; transform: translateX(4px); }

.how { margin-top: 64px; }
.how__title { font-size: 22px; font-weight: 700; color: var(--navy-900); margin-bottom: 20px; }
.how__steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 20px; list-style: none; }
.how__steps li { display: grid; gap: 4px; padding: 22px 24px; background: var(--white); border-radius: var(--r-lg); border: 1px solid var(--line); }
.how__steps strong { color: var(--navy-900); }
.how__steps span:not(.how__num) { color: var(--ink-2); font-size: 15px; }
.how__num { font-size: 13px; font-weight: 800; color: var(--pink-strong); letter-spacing: .08em; }

.footer { padding: 28px 0 36px; border-top: 1px solid var(--line); font-size: 14px; color: var(--ink-3); }

/* ---------- 6. HIỆU ỨNG CHUYỂN CẢNH ---------- */
.transition { position: fixed; inset: 0; z-index: 1000; pointer-events: none; overflow: hidden; }
.transition.is-active { pointer-events: auto; }
.transition__circle {
  position: absolute; left: 0; top: 0; border-radius: 50%;
  background: radial-gradient(circle, var(--pink) 0%, var(--pink-strong) 18%, var(--navy-600) 42%, var(--navy-800) 60%, var(--navy-900) 72%);
  transform: translate(-50%, -50%) scale(0); opacity: 1;
  will-change: transform, opacity;
}
.transition__circle.is-reverse { background: radial-gradient(circle, var(--navy-600) 0%, var(--navy-800) 30%, var(--navy-900) 55%, var(--pink-strong) 85%, var(--pink) 100%); }
.transition__circle.is-expanding { transform: translate(-50%, -50%) scale(1); transition: transform 560ms var(--ease-io); }
.transition__circle.is-fading { transform: translate(-50%, -50%) scale(1); opacity: 0; transition: opacity 360ms ease-out; }

.view-home.is-leaving { opacity: 0; transform: translateY(-28px); transition: opacity 460ms var(--ease-io), transform 520ms var(--ease-io); }
.view-home.is-returning { animation: homeIn 520ms var(--ease-out) both; }
@keyframes homeIn { from { opacity: 0; transform: translateY(-24px); } to { opacity: 1; transform: none; } }

.view-predict.is-leaving { opacity: 0; transform: translateY(24px); transition: opacity 420ms var(--ease-io), transform 480ms var(--ease-io); }
.view-predict.is-entering .sidebar { animation: slideFromLeft 520ms var(--ease-out) both; }
.view-predict.is-entering .stagger { animation: fadeUp 520ms var(--ease-out) both; animation-delay: calc(140ms + var(--i, 0) * 90ms); }
@keyframes slideFromLeft { from { translate: -100% 0; } to { translate: 0 0; } }
@keyframes fadeUp { from { opacity: 0; translate: 0 26px; } to { opacity: 1; translate: 0 0; } }

/* Hiệu ứng rút gọn (prefers-reduced-motion) */
.view.is-fade-out { opacity: 0; transition: opacity 180ms linear; }
.view.is-fade-in { animation: fadeOnly 220ms linear both; }
@keyframes fadeOnly { from { opacity: 0; } to { opacity: 1; } }

/* ---------- 7. MÀN HÌNH DỰ ĐOÁN ---------- */
.shell { position: relative; min-height: 100vh; }

/* Thanh bên */
.sidebar {
  position: fixed; left: 0; top: 0; bottom: 0; z-index: 50;
  width: var(--sb);
  color: var(--white);
  background:
    radial-gradient(400px 300px at 0% 100%, rgba(255, 77, 141, .22), transparent 70%),
    linear-gradient(180deg, var(--navy-900), var(--navy-800));
  box-shadow: 8px 0 40px -20px rgba(11, 31, 75, .6);
  transition: transform .42s var(--ease-io);
}
.sidebar__inner {
  display: flex; flex-direction: column; height: 100%;
  padding: 22px 20px 20px; overflow-y: auto;
  transition: opacity .25s ease;
}
.sidebar__head { display: flex; align-items: center; min-height: 44px; padding-right: 52px; }
.sidebar__head .brand__name { white-space: nowrap; }
.sidebar__section { margin-top: 32px; }
.sidebar__title { font-size: 18px; font-weight: 700; letter-spacing: -.01em; }
.sidebar__hint { margin-top: 4px; font-size: 13.5px; color: rgba(235, 241, 255, .65); }
.sidebar__foot { margin-top: auto; padding-top: 24px; }

.sidebar__toggle {
  position: absolute; top: 22px; right: 16px;
  display: grid; place-items: center; width: 44px; height: 44px; border-radius: 14px;
  background: rgba(255, 255, 255, .08); border: 1px solid rgba(255, 255, 255, .16); color: #fff;
  transition: background-color .2s, transform .2s var(--ease-out);
}
.sidebar__toggle:hover { background: rgba(255, 255, 255, .16); }
.sidebar__toggle .icon { transition: transform .42s var(--ease-io); }

.model-list { display: grid; gap: 12px; margin-top: 18px; }
.model-card {
  position: relative; display: block; padding: 16px 16px 16px 18px;
  border-radius: var(--r-md); cursor: pointer;
  background: rgba(255, 255, 255, .05); border: 1.5px solid rgba(255, 255, 255, .12);
  transition: border-color .25s, background-color .25s, transform .25s var(--ease-out), box-shadow .25s;
}
.model-card:hover { background: rgba(255, 255, 255, .09); transform: translateY(-2px); }
.model-card input { position: absolute; opacity: 0; pointer-events: none; }
.model-card:has(input:focus-visible) { outline: 3px solid var(--pink); outline-offset: 3px; }
.model-card.is-selected { background: rgba(255, 255, 255, .1); border-color: var(--pink); box-shadow: 0 0 0 4px rgba(255, 77, 141, .16), 0 12px 30px -12px rgba(255, 77, 141, .6); }
.model-card__top { display: flex; align-items: center; gap: 10px; padding-right: 30px; }
.model-card__name { font-weight: 700; font-size: 15.5px; }
.model-card__badge { padding: 2px 8px; border-radius: 99px; font-size: 11.5px; font-weight: 600; background: rgba(255, 77, 141, .18); color: #FFC2D8; white-space: nowrap; }
.model-card__desc { margin-top: 6px; font-size: 13.5px; line-height: 1.5; color: rgba(235, 241, 255, .72); }
.model-card__check {
  position: absolute; top: 14px; right: 14px;
  display: grid; place-items: center; width: 22px; height: 22px; border-radius: 50%;
  border: 1.5px solid rgba(255, 255, 255, .35); color: transparent;
  transition: background-color .25s, border-color .25s, transform .25s var(--ease-out);
}
.model-card__check .icon { width: 14px; height: 14px; stroke-width: 3; }
.model-card.is-selected .model-card__check { background: var(--pink); border-color: var(--pink); color: #fff; transform: scale(1.05); }
.model-card.is-unavailable { opacity: .55; }
.model-card__warn { display: block; margin-top: 8px; font-size: 12px; color: #FFC2D8; }

.mode-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 8px 12px; border-radius: 12px;
  background: rgba(255, 255, 255, .06); border: 1px solid rgba(255, 255, 255, .12);
  font-size: 12.5px; color: rgba(235, 241, 255, .85);
}
.mode-pill__dot { width: 8px; height: 8px; border-radius: 50%; background: #9AA6C2; }
.mode-pill[data-mode="real"] .mode-pill__dot { background: #34D399; box-shadow: 0 0 0 4px rgba(52, 211, 153, .2); }
.mode-pill[data-mode="mock"] .mode-pill__dot { background: var(--pink); box-shadow: 0 0 0 4px rgba(255, 77, 141, .2); }

/* Thanh hẹp (rail) khi thu gọn */
.rail {
  position: absolute; top: 0; right: 0; bottom: 0; width: var(--rail);
  padding: 88px 0 20px; opacity: 0; pointer-events: none; transition: opacity .25s ease;
}
.rail__models { display: grid; justify-items: center; gap: 12px; }
.rail-btn {
  display: grid; place-items: center; width: 44px; height: 44px; border-radius: 14px;
  background: rgba(255, 255, 255, .06); border: 1.5px solid rgba(255, 255, 255, .14);
  color: #fff; font-size: 13px; font-weight: 700;
  transition: border-color .2s, background-color .2s, transform .2s var(--ease-out);
}
.rail-btn:hover { transform: translateY(-1px); background: rgba(255, 255, 255, .12); }
.rail-btn.is-selected { border-color: var(--pink); background: rgba(255, 77, 141, .2); box-shadow: 0 0 16px -2px rgba(255, 77, 141, .6); }

/* Trạng thái thu gọn (desktop) */
.shell[data-sidebar="collapsed"] .sidebar { transform: translateX(calc(var(--rail) - var(--sb))); }
.shell[data-sidebar="collapsed"] .sidebar__inner { opacity: 0; pointer-events: none; }
.shell[data-sidebar="collapsed"] .rail { opacity: 1; pointer-events: auto; transition-delay: .15s; }
.shell[data-sidebar="collapsed"] .sidebar__toggle { right: 16px; }
.shell[data-sidebar="collapsed"] .sidebar__toggle .icon { transform: rotate(180deg); }

.scrim {
  position: fixed; inset: 0; z-index: 45; background: rgba(11, 31, 75, .5); backdrop-filter: blur(3px);
  opacity: 0; transition: opacity .3s ease;
}
.scrim.is-visible { opacity: 1; }

/* Vùng làm việc */
.workspace {
  margin-left: var(--sb);
  padding: 26px clamp(20px, 3.5vw, 48px) 64px;
  outline: none;
  transition: margin-left .42s var(--ease-io);
}
.shell[data-sidebar="collapsed"] .workspace { margin-left: var(--rail); }
.workspace > * { max-width: 1080px; margin-inline: auto; }

.topbar { display: flex; align-items: center; gap: 18px; margin-bottom: 22px; }
.topbar__title { flex: 1; min-width: 0; }
.topbar__crumb { font-size: 12.5px; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--pink-strong); }
.topbar h1 { font-size: clamp(22px, 2.4vw, 30px); font-weight: 800; letter-spacing: -.02em; color: var(--navy-900); line-height: 1.2; }
.topbar__models { display: none; }

/* Thanh chọn nguồn ảnh */
.source-bar { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 18px; }
.source-btn {
  display: flex; align-items: center; gap: 14px; padding: 14px 18px; text-align: left;
  background: var(--white); border: 1.5px solid var(--line); border-radius: var(--r-lg);
  box-shadow: var(--shadow-sm);
  transition: border-color .25s, box-shadow .25s, transform .25s var(--ease-out);
}
.source-btn > .icon { width: 42px; height: 42px; padding: 10px; border-radius: 12px; background: var(--navy-100); color: var(--navy-600); transition: background-color .25s, color .25s; }
.source-btn strong { display: block; font-size: 15px; color: var(--navy-900); }
.source-btn small { display: block; font-size: 13px; color: var(--ink-3); }
.source-btn:hover:not(:disabled) { border-color: #B9C7EA; transform: translateY(-2px); box-shadow: var(--shadow-md); }
.source-btn[aria-pressed="true"] { border-color: var(--pink); box-shadow: 0 0 0 4px rgba(255, 77, 141, .12), var(--shadow-sm); }
.source-btn[aria-pressed="true"] > .icon { background: var(--pink-strong); color: #fff; }
.source-btn:disabled { opacity: .55; }

/* Thông báo */
.alert {
  display: flex; align-items: flex-start; gap: 12px; padding: 14px 16px; margin-bottom: 18px;
  border-radius: var(--r-md); font-size: 14.5px;
  animation: fadeUp .35s var(--ease-out) both;
}
.alert p { flex: 1; }
.alert--error { background: #FFF0F4; color: #8A1236; border: 1px solid #FFC9D9; }
.alert--warn { background: var(--warn-bg); color: #7A3E02; border: 1px solid #FBD9A0; }
.alert--info { background: #EEF4FF; color: var(--navy-800); border: 1px solid #C9D8FA; }
#notice-text { white-space: pre-line; }
.alert > .icon { margin-top: 1px; }

/* Khung hiển thị ảnh */
.stage {
  position: relative; overflow: hidden;
  height: clamp(320px, 56vh, 560px);
  border-radius: var(--r-xl); background: var(--white);
  border: 1px solid var(--line); box-shadow: var(--shadow-md);
}
.stage > .stage__empty, .stage > .stage__preview, .stage > .stage__camera { position: absolute; inset: 0; opacity: 0; visibility: hidden; transition: opacity .35s ease, visibility 0s linear .35s; }
.stage[data-state="empty"] .stage__empty,
.stage[data-state="preview"] .stage__preview,
.stage[data-state="camera"] .stage__camera { opacity: 1; visibility: visible; transition: opacity .35s ease; }

.stage__empty {
  display: flex; flex-direction: column; align-items: center; justify-content: center; text-align: center;
  padding: 32px; margin: 14px; inset: 0;
  border: 2px dashed #CBD6EF; border-radius: 18px;
  background: radial-gradient(circle at 50% 35%, #FBFCFF, var(--bg));
}
.empty-art svg { width: 168px; height: auto; }
.stage__title { margin-top: 14px; font-size: 20px; font-weight: 700; color: var(--navy-900); }
.stage__text { margin-top: 6px; color: var(--ink-2); max-width: 44ch; }
.stage__sub { margin-top: 10px; font-size: 13px; color: var(--ink-3); }

.stage__preview {
  margin: 0; display: flex; align-items: center; justify-content: center; overflow: hidden;
  background:
    linear-gradient(45deg, #EEF2FB 25%, transparent 25%) 0 0 / 22px 22px,
    linear-gradient(-45deg, #EEF2FB 25%, transparent 25%) 0 0 / 22px 22px,
    linear-gradient(45deg, transparent 75%, #EEF2FB 75%) 0 0 / 22px 22px,
    linear-gradient(-45deg, transparent 75%, #EEF2FB 75%) 0 0 / 22px 22px,
    #F8FAFF;
}
.stage__preview img { max-width: 100%; max-height: 100%; width: 100%; height: 100%; min-width: 0; min-height: 0; object-fit: contain; padding: 16px; }
.stage__tools { position: absolute; top: 14px; right: 14px; display: flex; gap: 8px; }
.tool-btn {
  display: inline-flex; align-items: center; gap: 6px; height: 38px; padding: 0 14px;
  border-radius: 999px; border: 1px solid rgba(11, 31, 75, .1);
  background: rgba(255, 255, 255, .9); backdrop-filter: blur(8px);
  font-size: 13.5px; font-weight: 600; color: var(--navy-900); box-shadow: var(--shadow-sm);
  transition: transform .2s var(--ease-out), color .2s, border-color .2s;
}
.tool-btn .icon { width: 16px; height: 16px; }
.tool-btn:hover:not(:disabled) { transform: translateY(-1px); border-color: var(--navy-600); }
.tool-btn--danger:hover:not(:disabled) { color: var(--danger); border-color: var(--danger); }

/* Camera */
.stage__camera { background: #050B1C; }
.stage__camera video { width: 100%; height: 100%; object-fit: contain; }
.stage__camera.is-mirrored video { transform: scaleX(-1); }
.camera__frame {
  position: absolute; inset: 12% 18%; border-radius: 22px; pointer-events: none;
  border: 2px solid rgba(255, 255, 255, .35); box-shadow: 0 0 0 9999px rgba(5, 11, 28, .25);
}
.camera__live {
  position: absolute; top: 16px; left: 16px; display: inline-flex; align-items: center; gap: 8px;
  padding: 6px 12px; border-radius: 99px; background: rgba(11, 31, 75, .6); color: #fff;
  font-size: 12.5px; font-weight: 600; backdrop-filter: blur(6px);
}
.camera__live span { width: 8px; height: 8px; border-radius: 50%; background: var(--pink); animation: pulse 1.4s ease-in-out infinite; }
@keyframes pulse { 50% { opacity: .3; transform: scale(.8); } }
.camera__controls {
  position: absolute; left: 50%; bottom: 40px; transform: translateX(-50%);
  display: flex; align-items: center; gap: 28px;
}
.camera__labels {
  position: absolute; left: 50%; bottom: 12px; transform: translateX(-50%);
  display: grid; grid-template-columns: 52px 76px 52px; gap: 28px; text-align: center;
  font-size: 11.5px; color: rgba(255, 255, 255, .75); white-space: nowrap;
}
.camera__labels span { display: flex; justify-content: center; }
.shutter {
  display: grid; place-items: center; width: 76px; height: 76px; border-radius: 50%;
  background: transparent; border: 4px solid #fff; padding: 0;
  transition: transform .15s var(--ease-out);
}
.shutter span { width: 58px; height: 58px; border-radius: 50%; background: var(--pink-strong); box-shadow: 0 0 24px rgba(255, 77, 141, .7); transition: transform .15s var(--ease-out); }
.shutter:hover span { transform: scale(.94); }
.shutter:active span { transform: scale(.85); }
.shutter:disabled { opacity: .5; }

/* Lớp phủ đang dự đoán */
.stage__loading {
  position: absolute; inset: 0; z-index: 5;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 16px;
  background: rgba(245, 248, 255, .72); backdrop-filter: blur(6px);
  font-weight: 600; color: var(--navy-900);
  opacity: 0; visibility: hidden; transition: opacity .3s ease, visibility 0s linear .3s;
}
.stage[data-busy="true"] .stage__loading { opacity: 1; visibility: visible; transition: opacity .3s ease; }
.spinner {
  width: 64px; height: 64px; border-radius: 50%;
  border: 6px solid var(--navy-900); border-top-color: var(--pink);
  box-shadow: 0 0 24px -4px rgba(255, 77, 141, .5);
  animation: spin .9s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* Lớp phủ kéo-thả */
.stage__drop {
  position: absolute; inset: 10px; z-index: 6; border-radius: 18px;
  display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 10px;
  border: 2px dashed var(--pink); background: rgba(255, 228, 239, .9); color: var(--pink-strong); font-weight: 700;
  opacity: 0; pointer-events: none; transition: opacity .2s ease;
}
.stage__drop .icon { width: 36px; height: 36px; }
.stage.is-dragover .stage__drop { opacity: 1; }

/* Nút dự đoán */
.predict-bar { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; margin-top: 20px; animation: fadeUp .4s var(--ease-out) both; }
.predict-bar__hint { font-size: 14px; color: var(--ink-3); }
.predict-bar__hint.is-warn { color: var(--pink-strong); font-weight: 500; }

/* Thẻ lỗi */
.error-card {
  display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 18px;
  margin-top: 20px; padding: 20px 22px; border-radius: var(--r-lg);
  background: var(--white); border: 1px solid #FFC9D9; box-shadow: var(--shadow-md);
  animation: fadeUp .4s var(--ease-out) both;
}
.error-card__icon { display: grid; place-items: center; width: 48px; height: 48px; border-radius: 14px; background: #FFF0F4; color: var(--danger); }
.error-card h2 { font-size: 17px; color: var(--navy-900); }
.error-card p { font-size: 14.5px; color: var(--ink-2); }

/* ---------- 8. KẾT QUẢ ---------- */
.results { margin-top: 24px; outline: none; }
.results.is-shown { animation: resultsUp .6s var(--ease-out) both; }
@keyframes resultsUp { from { opacity: 0; translate: 0 40px; } to { opacity: 1; translate: 0 0; } }
.results__top { display: grid; grid-template-columns: 1.35fr 1fr; gap: 20px; }
.results__bottom { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 20px; }
.results .alert { margin: 20px 0 0; }

.r-card { position: relative; padding: 24px; border-radius: var(--r-xl); background: var(--white); border: 1px solid var(--line); box-shadow: var(--shadow-md); }
.results.is-shown .r-card { animation: fadeUp .55s var(--ease-out) both; }
.results.is-shown .r-conf { animation-delay: .08s; }
.results.is-shown .r-reco { animation-delay: .16s; }
.results.is-shown .r-probs { animation-delay: .24s; }
.r-label { font-size: 12.5px; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; color: var(--ink-3); }
.r-label--light { color: rgba(235, 241, 255, .7); }
.r-sub { margin-top: 20px; font-size: 15px; font-weight: 700; color: var(--navy-900); }

.r-main {
  overflow: hidden; isolation: isolate; color: #fff; border: 0;
  background: linear-gradient(145deg, var(--navy-600), var(--navy-900) 70%);
  display: flex; flex-direction: column; justify-content: space-between; min-height: 210px;
}
.r-main__glow { position: absolute; z-index: -1; right: -60px; top: -60px; width: 240px; height: 240px; border-radius: 50%; background: var(--pink); filter: blur(60px); opacity: .45; }
.r-main__name { margin: 14px 0 18px; font-size: clamp(36px, 5vw, 56px); font-weight: 800; line-height: 1.05; letter-spacing: -.03em; }
.r-main__meta { display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; font-size: 14.5px; color: rgba(235, 241, 255, .85); }
.r-main__meta strong { color: #fff; }
.tag { display: inline-flex; align-items: center; height: 28px; padding: 0 12px; border-radius: 99px; font-size: 13px; font-weight: 600; background: rgba(52, 211, 153, .18); color: #A7F3D0; }
.tag.is-no { background: rgba(255, 255, 255, .12); color: rgba(255, 255, 255, .85); }

.r-conf { display: flex; flex-direction: column; align-items: center; text-align: center; }
.r-conf .r-label { align-self: flex-start; }
.ring { position: relative; width: 148px; height: 148px; margin: 10px 0 8px; }
.ring svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.ring circle { fill: none; stroke-width: 12; }
.ring__track { stroke: var(--navy-100); }
.ring__bar {
  stroke: var(--pink-strong); stroke-linecap: round;
  stroke-dasharray: 326.73; stroke-dashoffset: 326.73;
  transition: stroke-dashoffset 1.1s var(--ease-out);
}
.ring.is-low .ring__bar { stroke: #F59E0B; }
.ring__value { position: absolute; inset: 0; display: grid; place-items: center; font-size: 30px; font-weight: 800; letter-spacing: -.02em; color: var(--navy-900); font-variant-numeric: tabular-nums; }
.r-conf__desc { font-size: 14px; color: var(--ink-2); }

.bin { display: flex; align-items: center; gap: 14px; margin-top: 16px; padding: 14px; border-radius: var(--r-md); background: var(--bg); border: 1px solid var(--line); }
.bin__icon { display: grid; place-items: center; width: 52px; height: 52px; border-radius: 14px; color: #fff; background: var(--bin, var(--navy-600)); box-shadow: inset 0 -6px 0 rgba(0, 0, 0, .14); }
.bin__icon .icon { width: 26px; height: 26px; }
.bin__kicker { font-size: 12.5px; color: var(--ink-3); font-weight: 600; }
.bin__name { font-weight: 700; color: var(--navy-900); line-height: 1.35; }
.steps { list-style: none; counter-reset: s; display: grid; gap: 10px; margin-top: 10px; }
.steps li { counter-increment: s; display: grid; grid-template-columns: 28px 1fr; gap: 12px; font-size: 15px; color: var(--ink-2); }
.steps li::before { content: counter(s); display: grid; place-items: center; width: 28px; height: 28px; border-radius: 50%; background: var(--pink-soft); color: var(--pink-strong); font-size: 13px; font-weight: 800; }
.note { display: flex; gap: 10px; margin-top: 18px; padding: 12px 14px; border-radius: var(--r-sm); background: var(--pink-soft); color: #7A1640; font-size: 14px; }
.note .icon { margin-top: 1px; color: var(--pink-strong); }

.probs { list-style: none; display: grid; gap: 14px; margin-top: 16px; }
.prob__row { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; font-size: 15px; }
.prob__name { font-weight: 600; color: var(--navy-900); }
.prob__val { font-weight: 700; font-variant-numeric: tabular-nums; color: var(--ink-2); }
.prob__track { height: 10px; margin-top: 6px; border-radius: 99px; background: var(--navy-100); overflow: hidden; }
.prob__bar {
  display: block; height: 100%; border-radius: inherit;
  background: linear-gradient(90deg, var(--navy-800), var(--navy-600));
  transform-origin: left; transform: scaleX(0);
  transition: transform 1s var(--ease-out);
}
.prob.is-top .prob__name, .prob.is-top .prob__val { color: var(--pink-strong); }
.prob.is-top .prob__bar { background: linear-gradient(90deg, var(--pink-strong), var(--pink)); box-shadow: 0 0 12px rgba(255, 77, 141, .5); }
.prob.is-top .prob__track { background: var(--pink-soft); }

/* Grad-CAM */
.r-gradcam { margin-top: 20px; }
.results.is-shown .r-gradcam { animation-delay: .3s; }
.gradcam__head { display: flex; align-items: center; justify-content: space-between; gap: 14px; flex-wrap: wrap; }
.gradcam__tabs { display: inline-flex; padding: 4px; border-radius: 99px; background: var(--bg); border: 1px solid var(--line); gap: 4px; }
.gradcam__tab {
  padding: 6px 14px; border-radius: 99px; border: 0; background: transparent;
  font-size: 13px; font-weight: 600; color: var(--ink-2); cursor: pointer;
  transition: background .2s ease, color .2s ease, box-shadow .2s ease;
}
.gradcam__tab[aria-pressed="true"] {
  background: var(--navy-900); color: #fff; box-shadow: 0 4px 12px rgba(11, 31, 75, .2);
}
.gradcam__grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 16px; }
.gradcam__panel {
  margin: 0; display: flex; flex-direction: column; gap: 8px;
  padding: 12px; border-radius: var(--r-md); background: var(--bg); border: 1px solid var(--line);
}
.gradcam__frame {
  position: relative; width: 100%; aspect-ratio: 4 / 3; border-radius: var(--r-sm);
  overflow: hidden; background: #0B1F4B; display: flex; align-items: center; justify-content: center;
}
.gradcam__frame img { max-width: 100%; max-height: 100%; width: 100%; height: 100%; min-width: 0; min-height: 0; object-fit: contain; display: block; }
.gradcam__cap { font-size: 13px; font-weight: 600; color: var(--navy-900); text-align: center; }
.gradcam__foot {
  display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--line);
}
.gradcam__desc { font-size: 13.5px; color: var(--ink-2); line-height: 1.5; max-width: 68ch; }
.gradcam__legend { display: inline-flex; align-items: center; gap: 8px; font-size: 12px; font-weight: 600; color: var(--ink-3); }
.gradcam__bar {
  width: 96px; height: 8px; border-radius: 99px;
  background: linear-gradient(90deg, #000080, #0080ff, #00ff80, #ffff00, #ff4000, #800000);
}
@media (max-width: 720px) {
  .gradcam__grid { grid-template-columns: 1fr; }
}

.results__actions { display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-top: 24px; }
.results__time { font-size: 13.5px; color: var(--ink-3); }

/* Khóa tương tác khi đang dự đoán */
.shell.is-busy .model-card, .shell.is-busy .rail-btn { pointer-events: none; opacity: .6; }

/* ---------- 9. RESPONSIVE ---------- */
@media (max-width: 1100px) {
  .hero__body { grid-template-columns: 1fr; }
  .hero__visual { display: none; }
  .results__bottom { grid-template-columns: 1fr; }
}

/* Tablet & điện thoại: thanh bên thành ngăn kéo (drawer) */
@media (max-width: 900px) {
  .sidebar { width: min(86vw, 330px); transform: translateX(-100%); visibility: hidden; transition: transform .38s var(--ease-io), visibility 0s linear .38s; }
  .shell[data-drawer="open"] .sidebar { transform: translateX(0); visibility: visible; transition: transform .38s var(--ease-io); }
  .shell[data-sidebar] .sidebar__inner { opacity: 1; pointer-events: auto; }
  .rail { display: none; }
  .sidebar__toggle .icon { transform: none !important; }
  .workspace, .shell[data-sidebar="collapsed"] .workspace { margin-left: 0; }
  .topbar__models { display: inline-flex; }
  .topbar__models span { max-width: 140px; overflow: hidden; text-overflow: ellipsis; }
  .how__steps { grid-template-columns: 1fr; }
}

@media (max-width: 640px) {
  .container { width: calc(100% - 32px); }
  .nav nav { display: none; }
  .nav .btn { margin-left: auto; }
  .hero { padding-bottom: 120px; }
  .hero__body { padding-top: 24px; }
  .option-card { grid-template-columns: auto 1fr; padding: 22px; }
  .option-card__arrow { grid-column: 2; justify-self: end; }
  .topbar { flex-wrap: wrap; gap: 12px; }
  .topbar__title { order: 3; flex-basis: 100%; }
  .topbar__models { margin-left: auto; }
  .source-bar { grid-template-columns: 1fr; }
  .stage { height: clamp(300px, 62vh, 480px); }
  .stage__tools { left: 12px; right: 12px; justify-content: flex-end; }
  .camera__controls { gap: 18px; }
  .camera__labels { grid-template-columns: 52px 76px 52px; gap: 18px; }
  .results__top { grid-template-columns: 1fr; }
  .error-card { grid-template-columns: auto 1fr; }
  .error-card .btn { grid-column: 1 / -1; }
  .predict-bar .btn { width: 100%; }
}

/* ---------- 10. Giảm chuyển động ---------- */
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; transition-duration: .01ms !important; scroll-behavior: auto !important; }
  .view.is-fade-out { transition-duration: 180ms !important; }
  .view.is-fade-in { animation-duration: 220ms !important; }
  .blob, .mock__scan, .mock__card { animation: none !important; }
  .spinner { animation: spin 1.6s linear infinite !important; animation-duration: 1.6s !important; animation-iteration-count: infinite !important; }
}

  </style>
</head>
<body>
  <a class="skip-link" href="#main-content">Bỏ qua tới nội dung chính</a>

  <!-- ===================================================================
       MÀN HÌNH 1 – MỞ ĐẦU
       =================================================================== -->
  <div class="view view-home is-active" id="view-home">
    <section class="hero">
      <div class="hero__decor" aria-hidden="true">
        <span class="blob blob--1"></span>
        <span class="blob blob--2"></span>
        <span class="blob blob--3"></span>
        <span class="hero__grid"></span>
      </div>

      <header class="nav container">
        <a class="brand" href="#" aria-label="Trang chủ">
          <span class="brand__mark" aria-hidden="true">
            <svg viewBox="0 0 32 32" width="32" height="32"><path d="M16 5c6 3.5 8.5 8.5 7.2 13.4C22 23.6 17.4 26 12.6 25c0-7 1.6-13 3.4-20z" fill="currentColor"/><path d="M12.6 25C10 21 9.4 16.8 11 13" stroke="#0B1F4B" stroke-width="1.6" fill="none" stroke-linecap="round"/></svg>
          </span>
          <span class="brand__name" data-bind="project.name">EcoSort AI</span>
        </a>
        <nav aria-label="Điều hướng chính">
          <ul class="nav__links">
            <li><a href="#features">Chức năng</a></li>
            <li><a href="#how">Cách hoạt động</a></li>
          </ul>
        </nav>
        <a class="btn btn--ghost-light btn--sm" href="#features">Bắt đầu</a>
      </header>

      <div class="hero__body container" id="main-content">
        <div class="hero__copy">
          <p class="eyebrow"><span class="eyebrow__dot" aria-hidden="true"></span><span data-bind="project.heroEyebrow">Đồ án MAT3508</span></p>
          <!-- [TIÊU ĐỀ NÊU VẤN ĐỀ] – sửa trong js/config.js -->
          <h1 class="hero__title" data-bind="project.heroTitle">Tiêu đề nêu vấn đề</h1>
          <!-- [NỘI DUNG NÊU VẤN ĐỀ] – sửa trong js/config.js -->
          <p class="hero__lead" data-bind="project.heroDescription">Đoạn mô tả vấn đề.</p>
          <div class="hero__cta">
            <a class="btn btn--primary btn--lg" href="#features">
              Khám phá chức năng
              <svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5v14M5 12l7 7 7-7"/></svg>
            </a>
            <a class="btn btn--ghost-light btn--lg" href="#how">Cách hoạt động</a>
          </div>
        </div>

        <!-- Minh họa có chiều sâu (thuần CSS/SVG) -->
        <div class="hero__visual" aria-hidden="true">
          <div class="mock">
            <div class="mock__card mock__card--photo">
              <div class="mock__photo">
                <svg viewBox="0 0 120 160" class="mock__bottle"><defs><linearGradient id="bt" x1="0" x2="1"><stop offset="0" stop-color="#9CC3FF"/><stop offset=".5" stop-color="#E9F2FF"/><stop offset="1" stop-color="#7AA8F5"/></linearGradient></defs><rect x="48" y="6" width="24" height="16" rx="4" fill="#FF4D8D"/><path d="M46 22h28v14c12 8 16 18 16 30v78a10 10 0 0 1-10 10H40a10 10 0 0 1-10-10V66c0-12 4-22 16-30z" fill="url(#bt)"/><rect x="30" y="84" width="60" height="30" fill="#2447A8" opacity=".85"/><path d="M40 70c0-8 4-14 10-18" stroke="#fff" stroke-width="4" stroke-linecap="round" fill="none" opacity=".7"/></svg>
                <span class="mock__scan"></span>
                <span class="mock__corner mock__corner--tl"></span><span class="mock__corner mock__corner--tr"></span>
                <span class="mock__corner mock__corner--bl"></span><span class="mock__corner mock__corner--br"></span>
              </div>
            </div>
            <div class="mock__card mock__card--result">
              <span class="mock__label">Kết quả</span>
              <strong class="mock__title">Nhựa</strong>
              <div class="mock__bar"><span style="--w:.92"></span></div>
              <span class="mock__pct">Xác suất dự đoán 92,4%</span>
            </div>
            <div class="mock__card mock__card--tip">
              <span class="mock__bin"></span>
              <span>Bỏ vào thùng <b>tái chế</b></span>
            </div>
          </div>
        </div>
      </div>

      <svg class="hero__wave" viewBox="0 0 1440 140" preserveAspectRatio="none" aria-hidden="true">
        <path d="M0 64c180 48 360 72 540 56s360-72 540-80 270 24 360 40v60H0z" fill="#F5F8FF" opacity=".35"/>
        <path d="M0 96c200 32 400 40 600 24s400-64 600-64c90 0 170 12 240 28v60H0z" fill="#F5F8FF"/>
      </svg>
    </section>

    <main class="features" id="features" tabindex="-1">
      <div class="container">
        <div class="section-head">
          <h2 class="section-head__title">Chọn chức năng</h2>
          <p class="section-head__desc">Chọn một công cụ để bắt đầu. Các chức năng mới sẽ xuất hiện tại đây.</p>
        </div>

        <!-- Lưới thẻ lựa chọn: thêm <button class="option-card"> mới để mở rộng -->
        <div class="option-grid">
          <button class="option-card" type="button" data-action="open-predict">
            <span class="option-card__icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" class="icon"><path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M12 7.5c2.6 1.7 3.6 3.8 3 6-.6 2.2-2.6 3.2-4.6 2.8 0-3.2.6-6 1.6-8.8z"/><path d="M10.4 16.3c-1-1.6-1.2-3.3-.6-4.8"/></svg>
            </span>
            <span class="option-card__body">
              <span class="option-card__title">Dự đoán loại rác</span>
              <span class="option-card__desc">Tải ảnh hoặc chụp bằng camera, AI cho biết đó là rác gì và nên xử lý thế nào.</span>
              <span class="option-card__meta">
                <span class="chip">Tải ảnh</span><span class="chip">Camera</span><span class="chip">Khuyến nghị</span>
              </span>
            </span>
            <span class="option-card__arrow" aria-hidden="true">
              <svg viewBox="0 0 24 24" class="icon"><path d="M5 12h14M13 6l6 6-6 6"/></svg>
            </span>
          </button>
        </div>

        <section class="how" id="how" aria-labelledby="how-title">
          <h2 class="how__title" id="how-title">Cách hoạt động</h2>
          <ol class="how__steps">
            <li><span class="how__num">01</span><strong>Đưa ảnh vào</strong><span>Tải ảnh từ máy hoặc chụp trực tiếp bằng camera.</span></li>
            <li><span class="how__num">02</span><strong>Chọn mô hình</strong><span>Chọn mô hình phân loại phù hợp ở thanh bên.</span></li>
            <li><span class="how__num">03</span><strong>Nhận kết quả</strong><span>Xem loại rác, xác suất dự đoán và hướng dẫn xử lý.</span></li>
          </ol>
        </section>
      </div>
    </main>

    <footer class="footer"><div class="container" data-bind="project.footer"></div></footer>
  </div>

  <!-- ===================================================================
       MÀN HÌNH 2 – DỰ ĐOÁN LOẠI RÁC
       =================================================================== -->
  <div class="view view-predict" id="view-predict" hidden>
    <div class="shell" id="shell" data-sidebar="open">

      <!-- Thanh bên: chọn mô hình -->
      <aside class="sidebar" id="sidebar" aria-label="Chọn mô hình">
        <div class="sidebar__inner">
          <div class="sidebar__head">
            <a class="brand brand--sm" href="#" data-action="back" aria-label="Về trang mở đầu">
              <span class="brand__mark" aria-hidden="true">
                <svg viewBox="0 0 32 32" width="26" height="26"><path d="M16 5c6 3.5 8.5 8.5 7.2 13.4C22 23.6 17.4 26 12.6 25c0-7 1.6-13 3.4-20z" fill="currentColor"/></svg>
              </span>
              <span class="brand__name" data-bind="project.name">EcoSort AI</span>
            </a>
          </div>

          <div class="sidebar__section">
            <h2 class="sidebar__title" id="model-title">Chọn mô hình</h2>
            <p class="sidebar__hint">Chỉ chọn một mô hình cho mỗi lần dự đoán.</p>
            <div class="model-list" id="model-list" role="radiogroup" aria-labelledby="model-title"></div>
          </div>

          <div class="sidebar__foot">
            <div class="mode-pill" id="mode-pill" data-mode="checking">
              <span class="mode-pill__dot" aria-hidden="true"></span>
              <span id="mode-text">Đang kiểm tra máy chủ…</span>
            </div>
          </div>
        </div>

        <!-- Thanh hẹp khi thu gọn -->
        <div class="rail" id="rail">
          <div class="rail__models" id="rail-models" role="group" aria-label="Chọn nhanh mô hình"></div>
        </div>

        <button class="sidebar__toggle" id="sidebar-toggle" type="button" aria-controls="sidebar" aria-expanded="true" aria-label="Thu gọn thanh chọn mô hình">
          <svg viewBox="0 0 24 24" class="icon"><path d="M15 6l-6 6 6 6"/></svg>
        </button>
      </aside>
      <div class="scrim" id="scrim" hidden></div>

      <!-- Vùng làm việc -->
      <main class="workspace" id="workspace" tabindex="-1">
        <header class="topbar stagger" style="--i:0">
          <button class="btn btn--quiet" type="button" data-action="back">
            <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M19 12H5M11 6l-6 6 6 6"/></svg>
            Quay lại
          </button>
          <div class="topbar__title">
            <p class="topbar__crumb">Chức năng</p>
            <h1 id="predict-title">Dự đoán loại rác</h1>
          </div>
          <button class="btn btn--outline btn--sm topbar__models" id="drawer-open" type="button" aria-controls="sidebar" aria-expanded="false">
            <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M4 6h16M4 12h10M4 18h16"/></svg>
            <span id="drawer-model-name">Mô hình</span>
          </button>
        </header>

        <div class="source-bar stagger" style="--i:1" role="group" aria-label="Chọn nguồn ảnh">
          <button class="source-btn" id="btn-upload" type="button">
            <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2M12 15V4M7 9l5-5 5 5"/></svg>
            <span><strong>Tải ảnh lên từ thư mục</strong><small>Chọn file hoặc kéo-thả</small></span>
          </button>
          <button class="source-btn" id="btn-camera" type="button">
            <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13.5" r="3.5"/></svg>
            <span><strong>Chụp bằng camera</strong><small>Xem trực tiếp và chụp</small></span>
          </button>
        </div>

        <div class="alert alert--error" id="input-alert" role="alert" hidden>
          <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 8v5M12 16.5v.01"/></svg>
          <p id="input-alert-text"></p>
          <button class="icon-btn icon-btn--sm" type="button" id="input-alert-close" aria-label="Đóng thông báo">
            <svg viewBox="0 0 24 24" class="icon"><path d="M6 6l12 12M18 6L6 18"/></svg>
          </button>
        </div>

        <!-- Thông báo trạng thái nạp checkpoint -->
        <div class="alert alert--info" id="notice" role="status" hidden>
          <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8v.01"/></svg>
          <p id="notice-text"></p>
          <button class="icon-btn icon-btn--sm" type="button" id="notice-close" aria-label="Đóng thông báo">
            <svg viewBox="0 0 24 24" class="icon"><path d="M6 6l12 12M18 6L6 18"/></svg>
          </button>
        </div>

        <!-- Khung hiển thị ảnh -->
        <section class="stage stagger" style="--i:2" id="stage" data-state="empty" aria-label="Khung hiển thị ảnh">
          <!-- Trạng thái trống / kéo-thả -->
          <div class="stage__empty" id="dropzone">
            <div class="empty-art" aria-hidden="true">
              <svg viewBox="0 0 160 120">
                <rect x="20" y="20" width="120" height="84" rx="16" fill="#FFFFFF" stroke="#D6E0F5" stroke-width="2"/>
                <circle cx="56" cy="50" r="10" fill="#FFE4EF"/>
                <path d="M28 96l34-30 22 18 18-14 30 26" fill="none" stroke="#2447A8" stroke-width="3" stroke-linejoin="round"/>
                <circle cx="128" cy="24" r="16" fill="#E0246F"/>
                <path d="M128 17v14M121 24h14" stroke="#fff" stroke-width="3" stroke-linecap="round"/>
              </svg>
            </div>
            <h2 class="stage__title">Chưa có ảnh nào</h2>
            <p class="stage__text">Kéo-thả ảnh vào đây, <button type="button" class="link-btn" id="empty-browse">chọn từ thư mục</button> hoặc chụp bằng camera.</p>
            <p class="stage__sub" id="upload-rules">JPG, PNG hoặc WEBP · tối đa 10 MB</p>
          </div>

          <!-- Ảnh đã chọn -->
          <figure class="stage__preview" id="preview">
            <img id="preview-img" alt="Ảnh rác đã chọn" />
            <figcaption class="sr-only" id="preview-caption">Ảnh đã chọn</figcaption>
            <div class="stage__tools">
              <button class="tool-btn" type="button" id="btn-change">
                <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M4 4v6h6M20 20v-6h-6"/><path d="M20 10a8 8 0 0 0-14.3-4.3L4 10M4 14a8 8 0 0 0 14.3 4.3L20 14"/></svg>
                Chọn ảnh khác
              </button>
              <button class="tool-btn tool-btn--danger" type="button" id="btn-clear" aria-label="Xóa ảnh">
                <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3"/></svg>
                Xóa
              </button>
            </div>
          </figure>

          <!-- Camera trực tiếp -->
          <div class="stage__camera" id="camera">
            <video id="camera-video" playsinline muted autoplay aria-label="Hình ảnh camera trực tiếp"></video>
            <span class="camera__frame" aria-hidden="true"></span>
            <span class="camera__live"><span aria-hidden="true"></span>Trực tiếp</span>
            <div class="camera__controls">
              <button class="icon-btn icon-btn--glass" type="button" id="cam-switch" aria-label="Đổi camera trước/sau">
                <svg viewBox="0 0 24 24" class="icon"><path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><path d="M9 13a3 3 0 0 1 5.2-2M15 13a3 3 0 0 1-5.2 2"/><path d="M14 9.5v1.7h-1.7M10 16.5v-1.7h1.7"/></svg>
              </button>
              <button class="shutter" type="button" id="cam-capture" aria-label="Chụp ảnh"><span></span></button>
              <button class="icon-btn icon-btn--glass" type="button" id="cam-close" aria-label="Đóng camera">
                <svg viewBox="0 0 24 24" class="icon"><path d="M6 6l12 12M18 6L6 18"/></svg>
              </button>
            </div>
            <p class="camera__labels" aria-hidden="true"><span>Đổi camera</span><span>Chụp</span><span>Đóng camera</span></p>
          </div>

          <!-- Lớp phủ khi đang dự đoán -->
          <div class="stage__loading" id="loading" role="status" aria-live="polite">
            <span class="spinner" aria-hidden="true"></span>
            <p id="loading-text">Đang dự đoán…</p>
          </div>

          <!-- Lớp phủ khi kéo file vào -->
          <div class="stage__drop" aria-hidden="true">
            <svg viewBox="0 0 24 24" class="icon"><path d="M12 4v12M7 11l5 5 5-5M4 20h16"/></svg>
            <span>Thả ảnh để tải lên</span>
          </div>
        </section>

        <!-- Nút dự đoán -->
        <div class="predict-bar" id="predict-bar" hidden>
          <button class="btn btn--primary btn--lg" id="btn-predict" type="button" aria-describedby="predict-hint">
            <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M12 3l1.9 4.8L19 9l-4 3.4L16.2 18 12 15.2 7.8 18 9 12.4 5 9l5.1-1.2z"/></svg>
            Bắt đầu dự đoán
          </button>
          <p class="predict-bar__hint" id="predict-hint"></p>
        </div>

        <!-- Trạng thái lỗi API / mạng -->
        <section class="error-card" id="error-card" role="alert" hidden>
          <span class="error-card__icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" class="icon"><path d="M12 9v4M12 17v.01"/><path d="M10.3 3.9L2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>
          </span>
          <div>
            <h2>Không thể dự đoán</h2>
            <p id="error-text">Đã xảy ra lỗi.</p>
          </div>
          <button class="btn btn--primary" type="button" id="btn-retry">
            <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M4 4v6h6"/><path d="M20 12a8 8 0 0 1-14.3 4.9M4 10a8 8 0 0 1 14.3-3.9"/></svg>
            Thử lại
          </button>
        </section>

        <!-- Bảng kết quả (hiện ngay dưới ảnh) -->
        <section class="results" id="results" aria-labelledby="results-title" hidden tabindex="-1">
          <h2 class="sr-only" id="results-title">Kết quả dự đoán</h2>

          <div class="results__top">
            <article class="r-card r-main">
              <span class="r-main__glow" aria-hidden="true"></span>
              <p class="r-label r-label--light">Kết quả dự đoán</p>
              <p class="r-main__name" id="r-name">—</p>
              <p class="r-main__meta">
                <span class="tag" id="r-recyclable">Tái chế được</span>
                <span>Mô hình: <strong id="r-model">—</strong></span>
              </p>
            </article>

            <article class="r-card r-conf">
              <p class="r-label">Xác suất dự đoán</p>
              <div class="ring" aria-hidden="true">
                <svg viewBox="0 0 120 120">
                  <circle class="ring__track" cx="60" cy="60" r="52"/>
                  <circle class="ring__bar" id="ring-bar" cx="60" cy="60" r="52"/>
                </svg>
                <span class="ring__value" id="r-conf">0%</span>
              </div>
              <p class="r-conf__desc" id="r-conf-desc"></p>
            </article>
          </div>

          <div class="alert alert--warn" id="low-conf" hidden>
            <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M12 9v4M12 17v.01"/><path d="M10.3 3.9L2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/></svg>
            <p id="low-conf-text"></p>
          </div>

          <div class="results__bottom">
            <article class="r-card r-reco">
              <p class="r-label">Khuyến nghị xử lý rác</p>
              <div class="bin">
                <span class="bin__icon" id="bin-icon" aria-hidden="true">
                  <svg viewBox="0 0 24 24" class="icon"><path d="M4 7h16M6 7l1 13a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-13M9 7V4h6v3"/></svg>
                </span>
                <div>
                  <p class="bin__kicker">Bỏ vào</p>
                  <p class="bin__name" id="bin-name">—</p>
                </div>
              </div>
              <h3 class="r-sub">Các bước xử lý</h3>
              <ol class="steps" id="reco-steps"></ol>
              <div class="note">
                <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 11v5M12 8v.01"/></svg>
                <p id="reco-notes"></p>
              </div>
            </article>

            <article class="r-card r-probs">
              <p class="r-label">Xác suất theo từng loại rác</p>
              <ul class="probs" id="probs"></ul>
            </article>
          </div>

          <article class="r-card r-gradcam" id="gradcam-card" hidden>
            <div class="gradcam__head">
              <p class="r-label">Giải thích trực quan · Grad-CAM</p>
              <div class="gradcam__tabs" role="group" aria-label="Chế độ hiển thị Grad-CAM">
                <button class="gradcam__tab" type="button" id="gc-tab-overlay" data-gc-mode="overlay" aria-pressed="true">Lớp phủ (Overlay)</button>
                <button class="gradcam__tab" type="button" id="gc-tab-heatmap" data-gc-mode="heatmap" aria-pressed="false">Bản đồ nhiệt (Heatmap)</button>
              </div>
            </div>
            <div class="gradcam__grid">
              <figure class="gradcam__panel">
                <div class="gradcam__frame"><img id="gradcam-orig" alt="Ảnh gốc đầu vào" /></div>
                <figcaption class="gradcam__cap">Ảnh gốc</figcaption>
              </figure>
              <figure class="gradcam__panel">
                <div class="gradcam__frame"><img id="gradcam-img" alt="Bản đồ Grad-CAM vùng ảnh mô hình tập trung" /></div>
                <figcaption class="gradcam__cap" id="gradcam-cap">Grad-CAM (Lớp phủ)</figcaption>
              </figure>
            </div>
            <div class="gradcam__foot">
              <p class="gradcam__desc" id="gradcam-desc">Vùng màu nóng (đỏ/vàng) cho biết khu vực trên ảnh mà mô hình tập trung nhiều nhất khi đưa ra dự đoán.</p>
              <div class="gradcam__legend" aria-hidden="true">
                <span>Thấp</span><span class="gradcam__bar"></span><span>Cao</span>
              </div>
            </div>
          </article>

          <div class="results__actions">
            <button class="btn btn--outline" type="button" id="btn-again">
              <svg viewBox="0 0 24 24" class="icon" aria-hidden="true"><path d="M4 4v6h6"/><path d="M20 12a8 8 0 0 1-14.3 4.9M4 10a8 8 0 0 1 14.3-3.9"/></svg>
              Dự đoán ảnh khác
            </button>
            <p class="results__time" id="r-time"></p>
          </div>
        </section>
      </main>
    </div>
  </div>

  <!-- Lớp hiệu ứng chuyển cảnh (vòng tròn mở rộng) -->
  <div class="transition" id="transition" aria-hidden="true"><span class="transition__circle" id="transition-circle"></span></div>

  <!-- Thông báo cho trình đọc màn hình -->
  <p class="sr-only" id="live" aria-live="polite"></p>

  <input type="file" id="file-input" accept="image/jpeg,image/png,image/webp" hidden />
  <input type="file" id="file-capture" accept="image/*" capture="environment" hidden />
  <canvas id="capture-canvas" hidden></canvas>

  <script>window.APP_CONFIG = __APP_CONFIG_JSON__;</script>
  <script>
/* =============================================================================
 * KẾT NỐI MÔ HÌNH – mọi lệnh gọi mô hình đều đi qua predictWaste()
 * -----------------------------------------------------------------------------
 * predictWaste(imageFile, modelId) -> Promise<{
 *   modelId, elapsedMs, isMock,
 *   predictions: [{ key, name, confidence }]   // đủ TẤT CẢ loại rác, % làm tròn 1 số, giảm dần
 * }>
 * ========================================================================== */
(function () {
  "use strict";

  const CFG = window.APP_CONFIG;
  let resolvedMode = null; // "real" | "mock" – xác định một lần

  /** Kiểm tra máy chủ app.py có đang chạy không (dùng cho mode "auto"). */
  async function detectMode() {
    if (resolvedMode) return resolvedMode;
    if (CFG.api.mode === "mock" || CFG.api.mode === "real") {
      resolvedMode = CFG.api.mode;
      return resolvedMode;
    }
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 2500);
      const res = await fetch(CFG.api.healthUrl, { signal: ctrl.signal, cache: "no-store" });
      clearTimeout(timer);
      resolvedMode = res.ok ? "real" : "mock";
    } catch (_) {
      resolvedMode = "mock"; // mở file trực tiếp hoặc máy chủ chưa chạy
    }
    return resolvedMode;
  }

  /** Tìm cấu hình loại rác ứng với nhãn mô hình trả về. */
  function findClass(label) {
    const l = String(label || "").trim().toLowerCase();
    return CFG.classes.find(
      (c) => c.key.toLowerCase() === l || c.name.toLowerCase() === l ||
             (c.aliases || []).some((a) => a.toLowerCase() === l)
    );
  }

  /**
   * Chuẩn hóa kết quả: đổi về %, làm tròn 1 chữ số thập phân,
   * bổ sung các loại rác thiếu (0%), sắp xếp giảm dần.
   */
  function normalize(rawPredictions) {
    const list = Array.isArray(rawPredictions) ? rawPredictions : [];
    // Nếu mọi giá trị ≤ 1 thì coi là xác suất 0–1, ngược lại coi như đã là %.
    const isFraction = list.length > 0 && list.every((p) => Number(p.confidence) <= 1);
    const map = new Map();
    list.forEach((p) => {
      const cls = findClass(p.label);
      const key = cls ? cls.key : String(p.label);
      let v = Number(p.confidence) || 0;
      if (isFraction) v *= 100;
      map.set(key, (map.get(key) || 0) + v);
    });
    const out = CFG.classes.map((c) => ({
      key: c.key,
      name: c.name,
      confidence: Math.round(Math.min(100, Math.max(0, map.get(c.key) || 0)) * 10) / 10,
    }));
    // Giữ lại nhãn lạ (không có trong cấu hình) để không mất thông tin.
    map.forEach((v, k) => {
      if (!out.some((o) => o.key === k)) out.push({ key: k, name: k, confidence: Math.round(v * 10) / 10 });
    });
    return out.sort((a, b) => b.confidence - a.confidence);
  }

  /* ---------------------------------------------------------------------------
   * DỮ LIỆU GIẢ LẬP – chờ 1,5–2,5 giây, trả về xác suất ngẫu nhiên có tổng 100%.
   * ------------------------------------------------------------------------- */
  function mockPredict(modelId) {
    const [min, max] = CFG.api.mockDelayMs;
    const delay = min + Math.random() * (max - min);
    return new Promise((resolve) => {
      setTimeout(() => {
        // Lũy thừa để thường có một loại trội hẳn (giống mô hình thật).
        const weights = CFG.classes.map(() => Math.pow(Math.random(), 4));
        const total = weights.reduce((s, w) => s + w, 0) || 1;
        resolve({
          model: modelId,
          elapsed_ms: Math.round(delay),
          predictions: CFG.classes.map((c, i) => ({ label: c.key, confidence: weights[i] / total })),
        });
      }, delay);
    });
  }

  /* ---------------------------------------------------------------------------
   * LỆNH GỌI THẬT – POST [URL API] gửi ảnh + mô hình.
   * Máy chủ trả về: { predictions: [ { label, confidence } ] }
   * >>> Nếu bạn dùng API khác, chỉ cần sửa hàm này (hoặc predictUrl trong config.js). <<<
   * ------------------------------------------------------------------------- */
  async function realPredict(imageFile, modelId) {
    const form = new FormData();
    form.append("image", imageFile, imageFile.name || "image.jpg");
    form.append("model", modelId);

    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), CFG.api.timeoutMs);
    let res;
    try {
      res = await fetch(CFG.api.predictUrl, { method: "POST", body: form, signal: ctrl.signal });
    } catch (err) {
      throw new Error(
        err.name === "AbortError"
          ? "Máy chủ phản hồi quá lâu. Vui lòng thử lại."
          : "Không kết nối được tới máy chủ. Kiểm tra mạng hoặc xem app.py còn chạy không."
      );
    } finally {
      clearTimeout(timer);
    }
    let data = null;
    try { data = await res.json(); } catch (_) { /* phản hồi không phải JSON */ }
    if (!res.ok) throw new Error((data && data.error) || `Máy chủ báo lỗi (${res.status}).`);
    if (!data || !Array.isArray(data.predictions)) throw new Error("Phản hồi từ máy chủ không hợp lệ.");
    return data;
  }

  /** HÀM DUY NHẤT để gọi mô hình. */
  async function predictWaste(imageFile, modelId) {
    if (!imageFile) throw new Error("Chưa có ảnh để dự đoán.");
    if (!modelId) throw new Error("Chưa chọn mô hình.");
    const mode = await detectMode();
    const started = performance.now();
    const data = mode === "real" ? await realPredict(imageFile, modelId) : await mockPredict(modelId);
    return {
      modelId,
      isMock: mode !== "real",
      elapsedMs: Math.round(data.elapsed_ms != null ? data.elapsed_ms : performance.now() - started),
      predictions: normalize(data.predictions),
      gradcam: data.gradcam || null,
    };
  }

  window.WasteAPI = { predictWaste, detectMode, findClass };
})();

  </script>
  <script>
/* =============================================================================
 * EcoSort AI – Điều khiển giao diện (Màn hình mở đầu, Chuyển cảnh, Camera, Kết quả)
 * ========================================================================== */
(function () {
  "use strict";

  const CFG = window.APP_CONFIG;
  const API = window.WasteAPI;
  const $ = (id) => document.getElementById(id);
  const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fmtPct = (n) => `${Number(n).toFixed(1).replace(".", ",")}%`;

  const state = {
    modelId: CFG.models.some((m) => m.id === CFG.defaultModelId) ? CFG.defaultModelId : null,
    imageFile: null,
    imageUrl: null,
    stream: null,
    facingMode: "environment",
    busy: false,
    transitioning: false,
    mode: "checking",
    serverModels: null,
  };

  /* ---------------------------------------------------------------------------
   * 1. Đổ dữ liệu cấu hình vào giao diện
   * ------------------------------------------------------------------------- */
  function bindConfig() {
    document.title = `${CFG.project.name} – ${CFG.project.tagline}`;
    document.querySelectorAll("[data-bind]").forEach((el) => {
      const value = el.dataset.bind.split(".").reduce((o, k) => (o ? o[k] : undefined), CFG);
      if (value != null) el.textContent = value;
    });

    $("upload-rules").textContent = `${CFG.upload.acceptedLabel} · tối đa ${CFG.upload.maxSizeMB} MB`;
    $("file-input").accept = CFG.upload.acceptedTypes.join(",");
  }

  function escapeHtml(str) {
    return String(str).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function announce(msg) {
    const live = $("live");
    live.textContent = "";
    requestAnimationFrame(() => { live.textContent = msg; });
  }

  /* ---------------------------------------------------------------------------
   * 2. Chuyển cảnh giữa Màn hình 1 và Màn hình 2
   * ------------------------------------------------------------------------- */
  function getOrigin(trigger) {
    if (trigger && typeof trigger.getBoundingClientRect === "function") {
      const r = trigger.getBoundingClientRect();
      if (r.width || r.height) return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
    }
    return { x: window.innerWidth / 2, y: window.innerHeight / 2 };
  }

  function switchView(fromEl, toEl, trigger, { reverse = false, focusEl } = {}) {
    if (state.transitioning) return;
    state.transitioning = true;

    if (reducedMotion()) {
      fromEl.classList.add("is-fade-out");
      setTimeout(() => {
        fromEl.hidden = true;
        fromEl.classList.remove("is-fade-out", "is-active");
        toEl.hidden = false;
        toEl.classList.add("is-active", "is-fade-in");
        if (focusEl) focusEl.focus({ preventScroll: true });
        setTimeout(() => {
          toEl.classList.remove("is-fade-in");
          state.transitioning = false;
        }, 230);
      }, 190);
      return;
    }

    const overlay = $("transition");
    const circle = $("transition-circle");
    const { x, y } = getOrigin(trigger);
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const radius = Math.hypot(Math.max(x, vw - x), Math.max(y, vh - y));

    circle.className = reverse ? "transition__circle is-reverse" : "transition__circle";
    circle.style.width = `${radius * 2}px`;
    circle.style.height = `${radius * 2}px`;
    circle.style.left = `${x}px`;
    circle.style.top = `${y}px`;
    overlay.classList.add("is-active");
    void circle.offsetWidth; // ép reflow để animation chạy từ scale(0)

    circle.classList.add("is-expanding");
    fromEl.classList.add("is-leaving");

    setTimeout(() => {
      fromEl.hidden = true;
      fromEl.classList.remove("is-leaving", "is-active");

      toEl.hidden = false;
      toEl.classList.add("is-active", reverse ? "is-returning" : "is-entering");
      window.scrollTo({ top: 0, behavior: "instant" });
      if (focusEl) focusEl.focus({ preventScroll: true });

      circle.classList.add("is-fading");
      setTimeout(() => {
        overlay.classList.remove("is-active");
        circle.className = "transition__circle";
        toEl.classList.remove("is-entering", "is-returning");
        state.transitioning = false;
      }, 380);
    }, 520);
  }

  function openPredict(trigger) {
    switchView($("view-home"), $("view-predict"), trigger, { reverse: false, focusEl: $("workspace") });
    checkBackendStatus();
  }

  function goHome(trigger) {
    if (state.busy) return;
    stopCamera();
    closeDrawer();
    switchView($("view-predict"), $("view-home"), trigger, { reverse: true, focusEl: $("features") });
  }

  /* ---------------------------------------------------------------------------
   * 3. Thanh bên chọn mô hình (Desktop collapse + Mobile drawer)
   * ------------------------------------------------------------------------- */
  const isMobileLayout = () => window.matchMedia("(max-width: 900px)").matches;

  function openDrawer() {
    $("shell").dataset.drawer = "open";
    const scrim = $("scrim");
    scrim.hidden = false;
    requestAnimationFrame(() => scrim.classList.add("is-visible"));
    $("drawer-open").setAttribute("aria-expanded", "true");
    $("sidebar-toggle").setAttribute("aria-label", "Đóng thanh chọn mô hình");
  }

  function closeDrawer() {
    const shell = $("shell");
    if (shell.dataset.drawer !== "open") return;
    delete shell.dataset.drawer;
    const scrim = $("scrim");
    scrim.classList.remove("is-visible");
    setTimeout(() => { if (shell.dataset.drawer !== "open") scrim.hidden = true; }, 320);
    $("drawer-open").setAttribute("aria-expanded", "false");
    $("sidebar-toggle").setAttribute("aria-label", "Thu gọn thanh chọn mô hình");
  }

  function toggleSidebar() {
    if (isMobileLayout()) {
      if ($("shell").dataset.drawer === "open") closeDrawer();
      else openDrawer();
      return;
    }
    const shell = $("shell");
    const collapsed = shell.dataset.sidebar === "collapsed";
    shell.dataset.sidebar = collapsed ? "open" : "collapsed";
    $("sidebar-toggle").setAttribute("aria-expanded", String(collapsed));
    $("sidebar-toggle").setAttribute("aria-label", collapsed ? "Thu gọn thanh chọn mô hình" : "Mở rộng thanh chọn mô hình");
  }

  function renderModels() {
    const list = $("model-list");
    const rail = $("rail-models");
    list.innerHTML = "";
    rail.innerHTML = "";

    CFG.models.forEach((m) => {
      const selected = m.id === state.modelId;
      const unavailable = state.mode === "real" && state.serverModels && state.serverModels[m.id] === false;

      const label = document.createElement("label");
      label.className = `model-card${selected ? " is-selected" : ""}${unavailable ? " is-unavailable" : ""}`;
      label.innerHTML = `
        <input type="radio" name="model" value="${escapeHtml(m.id)}" ${selected ? "checked" : ""} />
        <span class="model-card__check" aria-hidden="true">
          <svg viewBox="0 0 24 24" class="icon"><path d="M5 13l4 4L19 7"/></svg>
        </span>
        <span class="model-card__top">
          <span class="model-card__name">${escapeHtml(m.name)}</span>
          ${m.badge ? `<span class="model-card__badge">${escapeHtml(m.badge)}</span>` : ""}
        </span>
        <span class="model-card__desc">${escapeHtml(m.description)}</span>
        ${unavailable ? `<span class="model-card__warn">Chưa có checkpoint trong models/</span>` : ""}
      `;
      label.querySelector("input").addEventListener("change", () => selectModel(m.id));
      list.appendChild(label);

      const rbtn = document.createElement("button");
      rbtn.type = "button";
      rbtn.className = `rail-btn${selected ? " is-selected" : ""}`;
      rbtn.textContent = m.short || m.name.slice(0, 2).toUpperCase();
      rbtn.title = m.name;
      rbtn.setAttribute("aria-label", `Chọn mô hình ${m.name}`);
      rbtn.setAttribute("aria-pressed", String(selected));
      rbtn.addEventListener("click", () => selectModel(m.id));
      rail.appendChild(rbtn);
    });

    const active = CFG.models.find((m) => m.id === state.modelId);
    $("drawer-model-name").textContent = active ? active.name : "Chọn mô hình";
    updatePredictBar();
  }

  function selectModel(id) {
    if (state.busy) return;
    state.modelId = id;
    renderModels();
    const active = CFG.models.find((m) => m.id === id);
    if (active) announce(`Đã chọn mô hình ${active.name}`);
    if (isMobileLayout()) closeDrawer();
  }

  async function checkBackendStatus() {
    const pill = $("mode-pill");
    const text = $("mode-text");
    const mode = await API.detectMode();
    state.mode = mode;

    if (mode === "real") {
      try {
        const res = await fetch(CFG.api.healthUrl, { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          const map = {};
          (data.models || []).forEach((m) => { map[m.id] = Boolean(m.available); });
          state.serverModels = map;
        }
      } catch (_) { /* bỏ qua */ }
      pill.dataset.mode = "real";
      text.textContent = "Đã kết nối mô hình AI";
    } else {
      pill.dataset.mode = "mock";
      text.textContent = "Chế độ giả lập (chưa nối server)";
    }
    renderModels();
  }

  /* ---------------------------------------------------------------------------
   * 4. Chọn ảnh (tải file / kéo-thả) & Camera
   * ------------------------------------------------------------------------- */
  function showInputAlert(msg) {
    $("input-alert-text").textContent = msg;
    $("input-alert").hidden = false;
  }

  function hideInputAlert() {
    $("input-alert").hidden = true;
  }

  function setPreview(file, labelText) {
    if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
    state.imageFile = file;
    state.imageUrl = URL.createObjectURL(file);

    const img = $("preview-img");
    img.src = state.imageUrl;
    img.alt = labelText || "Ảnh rác đã chọn";
    $("preview-caption").textContent = labelText || file.name || "Ảnh đã chọn";

    $("stage").dataset.state = "preview";
    $("btn-upload").setAttribute("aria-pressed", "true");
    $("btn-camera").setAttribute("aria-pressed", "false");
    $("results").hidden = true;
    $("results").classList.remove("is-shown");
    $("error-card").hidden = true;
    hideInputAlert();
    updatePredictBar();
    announce("Đã sẵn sàng ảnh để dự đoán");
  }

  function clearImage() {
    if (state.busy) return;
    stopCamera();
    if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
    state.imageFile = null;
    state.imageUrl = null;
    $("preview-img").removeAttribute("src");
    $("gradcam-orig").removeAttribute("src");
    $("gradcam-img").removeAttribute("src");
    $("file-input").value = "";
    $("stage").dataset.state = "empty";
    $("btn-upload").setAttribute("aria-pressed", "false");
    $("btn-camera").setAttribute("aria-pressed", "false");
    $("results").hidden = true;
    $("results").classList.remove("is-shown");
    $("error-card").hidden = true;
    hideInputAlert();
    updatePredictBar();
  }

  function handleFile(file) {
    if (!file || state.busy) return;
    const typeOk = CFG.upload.acceptedTypes.includes(file.type) ||
      /\.(jpe?g|png|webp|bmp)$/i.test(file.name || "");
    if (!typeOk) {
      showInputAlert(`Định dạng tệp chưa được hỗ trợ. Vui lòng chọn ảnh ${CFG.upload.acceptedLabel}.`);
      return;
    }
    const maxBytes = CFG.upload.maxSizeMB * 1024 * 1024;
    if (file.size > maxBytes) {
      showInputAlert(`Ảnh vượt quá giới hạn ${CFG.upload.maxSizeMB} MB. Vui lòng chọn ảnh nhẹ hơn.`);
      return;
    }
    stopCamera();
    setPreview(file, `Ảnh tải lên: ${file.name}`);
  }

  /* ---- Camera ---- */
  function stopCamera() {
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
      state.stream = null;
    }
    $("camera-video").srcObject = null;
    $("btn-camera").setAttribute("aria-pressed", "false");
  }

  async function startCamera() {
    if (state.busy) return;
    hideInputAlert();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      // Trang chưa chạy HTTPS/localhost: dùng ứng dụng camera của hệ thống (điện thoại) để chụp.
      showInputAlert("Trang chưa chạy HTTPS nên không xem trực tiếp được. Đang mở camera của thiết bị để chụp ảnh…");
      $("file-capture").click();
      return;
    }

    stopCamera();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: state.facingMode }, width: { ideal: 1280 }, height: { ideal: 960 } },
        audio: false,
      });
      state.stream = stream;
      const video = $("camera-video");
      video.srcObject = stream;
      await video.play();

      $("camera").classList.toggle("is-mirrored", state.facingMode === "user");
      $("stage").dataset.state = "camera";
      $("btn-camera").setAttribute("aria-pressed", "true");
      $("btn-upload").setAttribute("aria-pressed", "false");
      $("predict-bar").hidden = true;
      $("results").hidden = true;
      $("error-card").hidden = true;
      announce("Đã bật camera trực tiếp");
    } catch (err) {
      let msg = "Không thể mở camera. Vui lòng kiểm tra lại thiết bị.";
      if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
        msg = "Bạn đã từ chối quyền truy cập camera. Hãy cấp quyền camera trong cài đặt trình duyệt rồi thử lại.";
      } else if (err && (err.name === "NotFoundError" || err.name === "DevicesNotFoundError")) {
        msg = "Không tìm thấy camera trên thiết bị này.";
      } else if (err && (err.name === "NotReadableError" || err.name === "TrackStartError")) {
        msg = "Camera đang được ứng dụng khác sử dụng. Hãy đóng ứng dụng đó rồi thử lại.";
      }
      showInputAlert(msg);
      $("stage").dataset.state = state.imageFile ? "preview" : "empty";
      updatePredictBar();
    }
  }

  function switchCamera() {
    state.facingMode = state.facingMode === "environment" ? "user" : "environment";
    startCamera();
  }

  function capturePhoto() {
    const video = $("camera-video");
    if (!state.stream || !video.videoWidth) return;
    const canvas = $("capture-canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    if (state.facingMode === "user") {
      ctx.translate(canvas.width, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    stopCamera();

    canvas.toBlob((blob) => {
      if (!blob) {
        showInputAlert("Không chụp được ảnh từ camera. Vui lòng thử lại.");
        return;
      }
      const file = new File([blob], `camera-${Date.now()}.jpg`, { type: "image/jpeg" });
      setPreview(file, "Ảnh chụp từ camera");
    }, "image/jpeg", 0.92);
  }

  function closeCamera() {
    stopCamera();
    $("stage").dataset.state = state.imageFile ? "preview" : "empty";
    updatePredictBar();
  }

  /* ---------------------------------------------------------------------------
   * 5. Dự đoán & Hiển thị kết quả
   * ------------------------------------------------------------------------- */
  function updatePredictBar() {
    const bar = $("predict-bar");
    const btn = $("btn-predict");
    const hint = $("predict-hint");

    const hasImage = Boolean(state.imageFile) && $("stage").dataset.state === "preview";
    bar.hidden = !hasImage;
    if (!hasImage) return;

    if (!state.modelId) {
      btn.disabled = true;
      hint.textContent = "Hãy chọn một mô hình ở thanh bên trái để tiếp tục.";
      hint.classList.add("is-warn");
    } else {
      btn.disabled = state.busy;
      const model = CFG.models.find((m) => m.id === state.modelId);
      hint.textContent = model ? `Sẽ dự đoán bằng ${model.name}` : "";
      hint.classList.remove("is-warn");
    }
  }

  function setBusy(busy) {
    state.busy = busy;
    $("stage").dataset.busy = String(busy);
    $("shell").classList.toggle("is-busy", busy);
    ["btn-upload", "btn-camera", "btn-change", "btn-clear", "btn-predict"].forEach((id) => {
      const el = $(id);
      if (el) el.disabled = busy;
    });
    if (!busy) updatePredictBar();
  }

  /** Lấy thông báo nạp/tải checkpoint từ máy chủ (chỉ ở chế độ "real"). */
  async function fetchNotices(since) {
    try {
      const res = await fetch(`${CFG.api.statusUrl}?since=${since}`, { cache: "no-store" });
      if (!res.ok) return null;
      return await res.json();
    } catch (_) {
      return null;
    }
  }

  async function runPredict() {
    if (!state.imageFile || !state.modelId || state.busy) return;
    $("error-card").hidden = true;
    $("results").hidden = true;
    $("results").classList.remove("is-shown");
    $("notice").hidden = true;
    setBusy(true);
    announce("Đang dự đoán loại rác…");

    // Theo dõi thông báo (tải/nạp checkpoint) trong lúc chờ dự đoán.
    const collected = [];
    const loadingText = $("loading-text");
    let lastId = 0;
    let timer = null;
    const pull = async () => {
      const data = await fetchNotices(lastId);
      if (!data) return;
      lastId = data.latest;
      (data.notices || []).forEach((n) => {
        collected.push(n.message);
        loadingText.textContent = n.message;
      });
    };
    if (state.mode === "real" && CFG.api.statusUrl) {
      const base = await fetchNotices(Number.MAX_SAFE_INTEGER); // chỉ để lấy id mới nhất
      lastId = base ? base.latest : 0;
      timer = setInterval(pull, 700);
    }

    try {
      const res = await API.predictWaste(state.imageFile, state.modelId);
      if (state.serverModels && state.serverModels[state.modelId] === false) {
        state.serverModels[state.modelId] = true;
        renderModels();
      }
      renderResults(res);
    } catch (err) {
      $("error-text").textContent = (err && err.message) || "Không thể dự đoán. Vui lòng thử lại.";
      $("error-card").hidden = false;
      announce("Dự đoán gặp lỗi");
    } finally {
      if (timer) clearInterval(timer);
      await pull();
      loadingText.textContent = "Đang dự đoán…";
      if (collected.length) {
        $("notice-text").textContent = collected.join("\n");
        $("notice").hidden = false;
        announce(collected[collected.length - 1]);
      }
      setBusy(false);
    }
  }

  function renderResults(res) {
    const top = res.predictions[0];
    const cls = API.findClass(top.key) || {
      name: top.name,
      recyclable: true,
      bin: { name: "Thùng rác phân loại phù hợp", color: "#2447A8" },
      steps: ["Kiểm tra hướng dẫn phân loại rác tại địa phương."],
      notes: "Chưa có khuyến nghị riêng cho nhãn này trong cấu hình.",
    };
    const model = CFG.models.find((m) => m.id === res.modelId);

    // 1. Kết quả chính
    $("r-name").textContent = cls.name;
    $("r-model").textContent = model ? model.name : res.modelId;
    const recEl = $("r-recyclable");
    recEl.textContent = cls.recyclable ? "Tái chế được" : "Không tái chế";
    recEl.classList.toggle("is-no", !cls.recyclable);

    // 2. Xác suất dự đoán (vòng tròn + cảnh báo ngưỡng thấp)
    const conf = top.confidence;
    const isLow = conf < CFG.lowConfidenceThreshold;
    const ringEl = $("ring-bar").closest(".ring");
    ringEl.classList.toggle("is-low", isLow);
    const circ = 2 * Math.PI * 52; // 326.73
    $("ring-bar").style.strokeDashoffset = String(circ);
    $("r-conf").textContent = fmtPct(conf);
    $("r-conf-desc").textContent =
      conf >= 85 ? "Xác suất dự đoán cao, kết quả rõ ràng."
        : isLow ? "Xác suất dự đoán thấp, nên kiểm tra lại."
        : "Xác suất dự đoán ở mức khá.";

    const lowEl = $("low-conf");
    lowEl.hidden = !isLow;
    if (isLow) {
      $("low-conf-text").textContent =
        `Xác suất dự đoán chỉ đạt ${fmtPct(conf)} (dưới ngưỡng ${CFG.lowConfidenceThreshold}%). ` +
        "Bạn nên chụp lại ảnh ở nơi đủ sáng, đặt món rác ở giữa khung hình và ít nền rối hơn.";
    }

    // 3. Khuyến nghị xử lý rác
    $("bin-icon").style.setProperty("--bin", cls.bin.color);
    $("bin-name").textContent = cls.bin.name;
    $("reco-steps").innerHTML = cls.steps.map((s) => `<li><span>${escapeHtml(s)}</span></li>`).join("");
    $("reco-notes").textContent = cls.notes;

    // 4. Xác suất theo từng loại rác
    const probsEl = $("probs");
    probsEl.innerHTML = res.predictions
      .map((p, idx) => `
        <li class="prob${idx === 0 ? " is-top" : ""}">
          <div class="prob__row">
            <span class="prob__name">${escapeHtml(p.name)}</span>
            <span class="prob__val">${fmtPct(p.confidence)}</span>
          </div>
          <div class="prob__track"><span class="prob__bar" data-w="${(p.confidence / 100).toFixed(4)}"></span></div>
        </li>`)
      .join("");

    $("r-time").textContent = `${res.elapsedMs} ms · ${res.isMock ? "Dữ liệu giả lập" : "Mô hình PyTorch"}`;

    // 5. Grad-CAM
    const gcCard = $("gradcam-card");
    if (res.gradcam && res.gradcam.overlay) {
      state.gradcam = res.gradcam;
      state.gradcamMode = "overlay";
      $("gradcam-orig").src = state.imageUrl || $("preview-img").getAttribute("src") || "";
      updateGradcamView();
      $("gradcam-desc").textContent =
        `Vùng màu nóng (đỏ/vàng) cho biết khu vực mô hình tập trung để dự đoán "${cls.name}" (tầng ${res.gradcam.target_layer}).`;
      gcCard.hidden = false;
    } else {
      state.gradcam = null;
      gcCard.hidden = true;
    }

    const resultsEl = $("results");
    resultsEl.hidden = false;
    resultsEl.classList.add("is-shown");

    // Kích hoạt animation vòng tròn & thanh xác suất ở frame kế tiếp
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        $("ring-bar").style.strokeDashoffset = String(circ * (1 - conf / 100));
        probsEl.querySelectorAll(".prob__bar").forEach((bar) => {
          bar.style.transform = `scaleX(${bar.dataset.w})`;
        });
      });
    });

    resultsEl.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "nearest" });
    announce(`Kết quả: ${cls.name}, xác suất dự đoán ${fmtPct(conf)}`);
  }

  function updateGradcamView() {
    if (!state.gradcam) return;
    const mode = state.gradcamMode === "heatmap" ? "heatmap" : "overlay";
    const src = state.gradcam[mode] || state.gradcam.overlay;
    $("gradcam-img").src = src || "";
    $("gradcam-cap").textContent = mode === "heatmap" ? "Grad-CAM (Bản đồ nhiệt)" : "Grad-CAM (Lớp phủ)";
    $("gc-tab-overlay").setAttribute("aria-pressed", String(mode === "overlay"));
    $("gc-tab-heatmap").setAttribute("aria-pressed", String(mode === "heatmap"));
  }

  /* ---------------------------------------------------------------------------
   * 6. Gắn sự kiện
   * ------------------------------------------------------------------------- */
  function bindEvents() {
    document.querySelectorAll('[data-action="open-predict"]').forEach((el) => {
      el.addEventListener("click", () => openPredict(el));
    });
    document.querySelectorAll('[data-action="back"]').forEach((el) => {
      el.addEventListener("click", (e) => { e.preventDefault(); goHome(el); });
    });

    $("sidebar-toggle").addEventListener("click", toggleSidebar);
    $("drawer-open").addEventListener("click", openDrawer);
    $("scrim").addEventListener("click", closeDrawer);

    const openPicker = () => { if (!state.busy) $("file-input").click(); };
    $("btn-upload").addEventListener("click", openPicker);
    $("empty-browse").addEventListener("click", openPicker);
    $("btn-change").addEventListener("click", openPicker);
    $("file-input").addEventListener("change", (e) => handleFile(e.target.files[0]));

    $("file-capture").addEventListener("change", (e) => { handleFile(e.target.files[0]); e.target.value = ""; });

    $("btn-clear").addEventListener("click", clearImage);
    $("btn-again").addEventListener("click", () => {
      clearImage();
      $("stage").scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
    });

    // Kéo-thả ảnh vào khung hiển thị
    const stage = $("stage");
    let dragDepth = 0;
    ["dragenter", "dragover"].forEach((evt) => {
      stage.addEventListener(evt, (e) => {
        e.preventDefault();
        if (state.busy) return;
        if (evt === "dragenter") dragDepth += 1;
        stage.classList.add("is-dragover");
      });
    });
    stage.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) stage.classList.remove("is-dragover");
    });
    stage.addEventListener("drop", (e) => {
      e.preventDefault();
      dragDepth = 0;
      stage.classList.remove("is-dragover");
      if (e.dataTransfer && e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
    });

    $("btn-camera").addEventListener("click", startCamera);
    $("cam-switch").addEventListener("click", switchCamera);
    $("cam-capture").addEventListener("click", capturePhoto);
    $("cam-close").addEventListener("click", closeCamera);

    $("btn-predict").addEventListener("click", runPredict);
    $("btn-retry").addEventListener("click", runPredict);
    $("input-alert-close").addEventListener("click", hideInputAlert);
    $("notice-close").addEventListener("click", () => { $("notice").hidden = true; });
    document.querySelectorAll("[data-gc-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.gradcamMode = btn.dataset.gcMode;
        updateGradcamView();
      });
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeDrawer();
        if ($("stage").dataset.state === "camera") closeCamera();
      }
    });
  }

  bindConfig();
  renderModels();
  bindEvents();
})();

  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()