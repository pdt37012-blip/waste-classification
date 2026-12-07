"""Evaluate a ResNet18 checkpoint against every image in a labeled folder dataset."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import ImagePathDataset, build_transforms, discover_images
from src.evaluation.metrics import compute_metrics
from src.models.resnet18 import (
    SUPPORTED_MODELS,
    create_resnet18,
    infer_attention_layer,
    load_resnet18_state_dict,
)
from src.training.utils import configure_console_encoding, get_device, load_config


def parse_args() -> argparse.Namespace:
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__)
    model_name = config["model"]["name"]
    checkpoints = sorted(
        config["paths"]["model_dir"].glob(f"*/{model_name}_best_model.pt"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=config["paths"]["raw_data_dir"],
        help="Labeled dataset root containing one subfolder per class.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=checkpoints[0] if checkpoints else None,
        help="Path to the trained checkpoint (defaults to the latest checkpoint for the configured model).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for metrics.json and predictions.csv.",
    )
    return parser.parse_args()


def load_model(
    checkpoint_path: Path,
    classes: list[str],
    device: torch.device,
    default_model_name: str,
):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

    metadata = checkpoint.get("metadata", {})
    model_name = metadata.get("model", default_model_name)
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model in checkpoint: {model_name}")
    checkpoint_classes = metadata.get("classes")
    if checkpoint_classes is not None and list(checkpoint_classes) != classes:
        raise ValueError(
            f"Checkpoint classes {checkpoint_classes} do not match config classes "
            f"{classes}."
        )

    model = create_resnet18(
        model_name,
        num_classes=len(classes),
        pretrained=False,
        attention_layer=infer_attention_layer(
            model_name, checkpoint["model_state_dict"]
        ),
    ).to(device)
    load_resnet18_state_dict(model, checkpoint["model_state_dict"])
    model.eval()
    return model


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    classes: list[str],
    device: torch.device,
    data_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    targets: list[int] = []
    predictions: list[int] = []
    rows: list[dict[str, Any]] = []

    with torch.inference_mode():
        for images, labels in dataloader:
            probabilities = torch.softmax(model(images.to(device)), dim=1)
            confidences, predicted_labels = probabilities.max(dim=1)
            batch_predictions = predicted_labels.cpu().tolist()
            batch_confidences = confidences.cpu().tolist()
            batch_targets = labels.tolist()

            targets.extend(batch_targets)
            predictions.extend(batch_predictions)
            start = len(rows)
            for offset, (target, prediction, confidence) in enumerate(
                zip(batch_targets, batch_predictions, batch_confidences)
            ):
                image_path, _ = dataloader.dataset.samples[start + offset]
                rows.append(
                    {
                        "path": image_path.relative_to(data_dir).as_posix(),
                        "target": classes[target],
                        "prediction": classes[prediction],
                        "confidence": confidence,
                    }
                )

    if not targets:
        raise ValueError(f"No valid images found in {data_dir}.")
    return compute_metrics(targets, predictions, classes), rows


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    config = load_config()
    classes = list(config["dataset"]["classes"])
    data_dir = args.data_dir.resolve()
    if args.checkpoint is None:
        raise FileNotFoundError(
            "No checkpoint was found for the configured model. Train it first or "
            "pass --checkpoint explicitly."
        )
    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "No checkpoint was found for the configured model. Train it first or "
            "pass --checkpoint explicitly."
        )
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    samples = discover_images(data_dir, classes)
    _, validation_transform = build_transforms(int(config["dataset"]["image_size"]))
    dataloader = DataLoader(
        ImagePathDataset(samples, validation_transform),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )
    device = get_device()
    model = load_model(checkpoint_path, classes, device, config["model"]["name"])
    metrics, predictions = evaluate(model, dataloader, classes, device, data_dir)

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            config["paths"]["results_dir"]
            / f"{checkpoint_path.parent.name}_dataset_eval"
        )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics.update(
        {
            "checkpoint": str(checkpoint_path),
            "dataset": str(data_dir),
            "sample_count": len(predictions),
            "device": str(device),
        }
    )
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2, ensure_ascii=False)
    with (output_dir / "predictions.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as predictions_file:
        writer = csv.DictWriter(
            predictions_file,
            fieldnames=("path", "target", "prediction", "confidence"),
        )
        writer.writeheader()
        writer.writerows(predictions)

    print(f"Checkpoint: {checkpoint_path}")
    print(f"Dataset: {data_dir} ({len(predictions)} images)")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(metrics["report"])
    print(f"Metrics and predictions saved to: {output_dir}")


if __name__ == "__main__":
    main()