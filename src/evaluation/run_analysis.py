"""Tạo confusion matrix và Grad-CAM cho checkpoint tốt nhất."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import build_dataloaders
from src.evaluation.metrics import compute_metrics
from src.explainability.gradcam import GradCAM
from src.models.resnet18 import (
    SUPPORTED_MODELS,
    create_resnet18,
    infer_attention_layer,
    load_resnet18_state_dict,
)
from src.training.utils import configure_console_encoding, get_device, load_config

def find_best_checkpoint(model_dir, model_name=None, stage=None):
    checkpoint_paths = sorted(model_dir.glob("*/*_best_model.pt"))
    if not checkpoint_paths:
        raise FileNotFoundError(f"Không tìm thấy checkpoint tốt nhất trong {model_dir}")

    candidates = []
    for checkpoint_path in checkpoint_paths:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        metadata = checkpoint.get("metadata", {})
        if metadata.get("model") not in SUPPORTED_MODELS:
            continue
        if model_name is not None and metadata.get("model") != model_name:
            continue
        if stage is not None and checkpoint_stage(checkpoint_path, metadata) != stage:
            continue
        if "validation_accuracy" not in metadata:
            raise ValueError(
                f"Checkpoint thiếu validation_accuracy: {checkpoint_path}"
            )
        candidates.append(
            (float(metadata["validation_accuracy"]), checkpoint_path)
        )

    if not candidates:
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint tốt nhất của mô hình được hỗ trợ trong {model_dir}"
        )
    return max(candidates, key=lambda candidate: candidate[0])


def checkpoint_stage(checkpoint_path, metadata, results_dir=None):
    stage = metadata.get("stage")
    if stage is not None:
        return int(stage)

    if results_dir is None:
        results_dir = PROJECT_ROOT / "results"
    config_path = results_dir / checkpoint_path.parent.name / "config.json"
    if not config_path.is_file():
        return None

    with config_path.open("r", encoding="utf-8") as config_file:
        stage = json.load(config_file).get("dataset", {}).get("stage")
    return int(stage) if stage in (1, 2) else None


def evaluate_model(model, dataloader, device):
    model.eval()
    records = []
    sample_index = 0

    with torch.no_grad():
        for images, labels in dataloader:
            logits = model(images.to(device))
            probabilities = torch.softmax(logits, dim=1)
            confidences, predictions = probabilities.max(dim=1)

            for label, prediction, confidence in zip(
                labels.tolist(), predictions.cpu().tolist(), confidences.cpu().tolist()
            ):
                image_path, _ = dataloader.dataset.samples[sample_index]
                records.append(
                    {
                        "path": image_path,
                        "target": label,
                        "prediction": prediction,
                        "confidence": confidence,
                    }
                )
                sample_index += 1

    if not records:
        raise ValueError("Tập validation không có ảnh để đánh giá.")

    return records


def plot_confusion_matrix(matrix, class_names, output_path):
    figure, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Nhãn dự đoán",
        ylabel="Nhãn thực tế",
        title="Confusion Matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = max(max(row) for row in matrix) / 2
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
            )

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def select_gradcam_examples(records, matrix, class_names):
    correct = sorted(
        (record for record in records if record["target"] == record["prediction"]),
        key=lambda record: record["confidence"],
        reverse=True,
    )[:2]
    incorrect = sorted(
        (record for record in records if record["target"] != record["prediction"]),
        key=lambda record: record["confidence"],
        reverse=True,
    )[:2]

    class_errors = [
        sum(row) - row[class_index]
        for class_index, row in enumerate(matrix)
    ]
    most_confused_index = max(range(len(class_names)), key=class_errors.__getitem__)
    selected_paths = {record["path"] for record in correct + incorrect}
    most_confused = sorted(
        (
            record
            for record in records
            if record["target"] == most_confused_index
            and record["path"] not in selected_paths
        ),
        key=lambda record: (
            record["prediction"] != most_confused_index,
            record["confidence"],
        ),
        reverse=True,
    )[:2]

    return [
        ("most_confident_correct", correct),
        ("most_confident_incorrect", incorrect),
        (f"most_confused_{class_names[most_confused_index]}", most_confused),
    ]


def save_gradcam_examples(model, transform, device, groups, output_dir, raw_data_dir):
    gradcam = GradCAM(model, model.layer4[-1])
    try:
        for group_name, records in groups:
            if not records:
                print(f"Không có ảnh cho nhóm Grad-CAM: {group_name}")
                continue

            for index, record in enumerate(records, start=1):
                with Image.open(record["path"]) as image_file:
                    image = image_file.convert("RGB")
                input_tensor = transform(image).unsqueeze(0).to(device)
                cam = gradcam.generate(input_tensor, class_idx=record["prediction"])
                display_image = image.resize((cam.shape[1], cam.shape[0]))

                figure, axis = plt.subplots(figsize=(6, 6))
                axis.imshow(display_image)
                axis.imshow(cam, cmap="jet", alpha=0.4)
                axis.set_title(
                    f"Thực tế: {record['target_name']} | "
                    f"Dự đoán: {record['prediction_name']} "
                    f"({record['confidence']:.2%})\n"
                    f"Ảnh gốc: {record['path'].relative_to(raw_data_dir)}"
                )
                axis.axis("off")
                figure.tight_layout()
                output_path = output_dir / (
                    f"{group_name}_{index}_{record['path'].stem}.png"
                )
                figure.savefig(
                    output_path,
                    dpi=200,
                    bbox_inches="tight",
                )
                plt.close(figure)
                print(f"Grad-CAM: {output_path} | Ảnh gốc: {record['path']}")
    finally:
        gradcam.close()


def main():
    configure_console_encoding()
    cfg = load_config()
    classes = list(cfg["dataset"]["classes"])
    device = get_device()
    validation_accuracy, checkpoint_path = find_best_checkpoint(
        cfg["paths"]["model_dir"],
        model_name=cfg["model"]["name"],
        stage=int(cfg["dataset"]["stage"]),
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_name = checkpoint.get("metadata", {}).get("model")
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Mô hình trong checkpoint không được hỗ trợ: {model_name}")
    model = create_resnet18(
        model_name,
        num_classes=len(classes),
        pretrained=False,
        attention_layer=infer_attention_layer(
            model_name, checkpoint["model_state_dict"]
        ),
    ).to(device)
    load_resnet18_state_dict(model, checkpoint["model_state_dict"])

    dataloaders = build_dataloaders(cfg)
    validation_loader = dataloaders["validation"]
    records = evaluate_model(model, validation_loader, device)
    targets = [record["target"] for record in records]
    predictions = [record["prediction"] for record in records]
    metrics = compute_metrics(targets, predictions, classes)
    matrix = metrics["confusion_matrix"]

    for record in records:
        record["target_name"] = classes[record["target"]]
        record["prediction_name"] = classes[record["prediction"]]

    output_dir = cfg["paths"]["results_dir"] / f"{checkpoint_path.parent.name}_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        matrix, classes, output_dir / "confusion_matrix.png"
    )
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2, ensure_ascii=False)

    transform = validation_loader.dataset.transform
    groups = select_gradcam_examples(records, matrix, classes)
    save_gradcam_examples(
        model, transform, device, groups, output_dir, cfg["paths"]["raw_data_dir"]
    )

    print(f"Checkpoint tốt nhất: {checkpoint_path}")
    print(f"Validation accuracy của checkpoint: {validation_accuracy:.2%}")
    print(f"Confusion matrix và Grad-CAM đã lưu tại: {output_dir}")
    print(metrics["report"])


if __name__ == "__main__":
    main()
