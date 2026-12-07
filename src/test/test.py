"""Kiểm tra nhanh cấu hình config.yml, DataLoader và khởi tạo ResNet18."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import build_dataloaders
from src.models.resnet18 import create_resnet18, parameter_count
from src.training.utils import configure_console_encoding, get_device, load_config


def run_smoke_test() -> None:
    configure_console_encoding()
    cfg = load_config()
    print("1. Đọc config.yml thành công!")
    print(f"   - Thư mục ảnh: {cfg['paths']['raw_data_dir']}")
    print(f"   - Mô hình: {cfg['model']['name']}")

    loaders = build_dataloaders(cfg)
    images, labels = next(iter(loaders["train"]))
    print(f"2. DataLoader hoạt động tốt! Batch shape: {images.shape}, Labels shape: {labels.shape}")

    device = get_device()
    model = create_resnet18(
        cfg["model"]["name"],
        num_classes=len(cfg["dataset"]["classes"]),
        pretrained=False,
    ).to(device)
    logits = model(images.to(device))
    print(f"3. Forward ResNet18 thành công! Output shape: {logits.shape} | Tổng tham số: {parameter_count(model):,}")


if __name__ == "__main__":
    run_smoke_test()