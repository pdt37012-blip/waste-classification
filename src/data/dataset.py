"""Tìm ảnh, chia dữ liệu phân tầng theo cấu hình và khởi tạo DataLoader."""

import json
from pathlib import Path
import torch
from PIL import Image
from sklearn.model_selection import train_test_split as split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from src.training.utils import seed_everything

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def discover_images(data_dir, classes) -> list[tuple[Path, int]]:
    samples = []
    for label, class_name in enumerate(classes):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Không tìm thấy thư mục lớp: {class_dir}")
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((path, label))
    if not samples:
        raise ValueError(f"Không tìm thấy ảnh hợp lệ trong {data_dir}")
    return samples

# lưu đường dẫn tương đối của ảnh sau khi chia
def save_split(file_path, samples, raw_data_dir) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        for path, label in samples:
            rel_path = path.resolve().relative_to(raw_data_dir.resolve()).as_posix()
            f.write(f"{rel_path},{label}\n")

# chuyển thành đường dẫn hoàn chỉnh và trả về danh sách sau khi chia
def load_split(file_path, raw_data_dir) -> list[tuple[Path, int]]:
    samples = []
    if not file_path.exists():
        return samples
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel_path_str, label_str = line.split(",")
            full_path = raw_data_dir / Path(rel_path_str)
            if not full_path.exists():
                raise FileNotFoundError(f"Ảnh trong split không tồn tại: {full_path}")
            samples.append((full_path, int(label_str)))
    return samples

# chia dataset theo cài đặt config
def create_split(samples,cfg) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], list[tuple[Path, int]]]:
    raw_data_dir: Path = cfg["paths"]["raw_data_dir"]
    splits_dir: Path = cfg["paths"]["splits_dir"]
    splits_dir.mkdir(parents=True, exist_ok=True)
    ds_cfg = cfg["dataset"]
    seed = int(ds_cfg["seed"])
    val_ratio = float(ds_cfg["validation_ratio"])
    test_ratio = float(ds_cfg["test_ratio"])
    classes = list(ds_cfg["classes"])
    train_file = splits_dir / "train.txt"
    val_file = splits_dir / "val.txt"
    test_file = splits_dir / "test.txt"
    meta_file = splits_dir / "split_meta.json"
    # lưu meta data để kiểm tra xem đã chia chưa
    current_meta = {
        "seed": seed,
        "stage": int(ds_cfg["stage"]),
        "raw_data_dir": str(raw_data_dir.resolve()),
        "validation_ratio": val_ratio,
        "test_ratio": test_ratio,
        "classes": classes,
        "total_samples": len(samples),
    }
    # kiểm tra meta data hiện tại với file meta data đã lưu trước đó nếu giống thì load
    if (
        meta_file.exists()
        and train_file.exists()
        and val_file.exists()
        and test_file.exists()
    ):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                if json.load(f) == current_meta:
                    return (
                        load_split(train_file, raw_data_dir),
                        load_split(val_file, raw_data_dir),
                        load_split(test_file, raw_data_dir),
                    )
        except (json.JSONDecodeError, OSError, FileNotFoundError):
            pass
    samples = sorted(samples,key=lambda item: item[0].resolve().relative_to(raw_data_dir.resolve()).as_posix())
    paths = []
    labels = []
    for sample in samples:
        paths.append(sample[0])
        labels.append(sample[1])
    # dùng train_test_split để chia ngẫu nhiên theo labels
    if test_ratio == 0:
        tr_p, val_p, tr_l, val_l = split(
            paths, labels, test_size=val_ratio, random_state=seed, stratify=labels
        )
        te_p, te_l = [], []
    else:
        tr_p, tmp_p, tr_l, tmp_l = split(
            paths, labels, test_size=val_ratio + test_ratio, random_state=seed, stratify=labels
        )
        rel_test = test_ratio / (val_ratio + test_ratio)
        val_p, te_p, val_l, te_l = split(
            tmp_p, tmp_l, test_size=rel_test, random_state=seed, stratify=tmp_l
        )
    train = list(zip(tr_p, tr_l))
    val = list(zip(val_p, val_l))
    test = list(zip(te_p, te_l))
    save_split(train_file, train, raw_data_dir)
    save_split(val_file, val, raw_data_dir)
    save_split(test_file, test, raw_data_dir)
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(current_meta, f, indent=2, ensure_ascii=False)

    return train, val, test

# transforms cài đặt lại theo bài báo
def build_transforms(image_size) -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, val_tf


class ImagePathDataset(Dataset): # tiền xử lý ảnh
    def __init__(self, samples, transform=None) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index) -> tuple[torch.Tensor, int]:
        image_path, label = self.samples[index]
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_dataloaders(cfg) -> dict[str, DataLoader]:
    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]
    seed_everything(int(ds_cfg["seed"]))
    samples = discover_images(cfg["paths"]["raw_data_dir"], ds_cfg["classes"])
    train_s, val_s, test_s = create_split(samples, cfg)
    train_tf, val_tf = build_transforms(int(ds_cfg["image_size"]))
    batch_size = int(tr_cfg["batch_size"])
    num_workers = int(tr_cfg["num_workers"])
    pin_memory = torch.cuda.is_available()

    loaders = { 
        "train": DataLoader(
            ImagePathDataset(train_s, train_tf),
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "validation": DataLoader(
            ImagePathDataset(val_s, val_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }
    if test_s:
        loaders["test"] = DataLoader(
            ImagePathDataset(test_s, val_tf),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
    return loaders


