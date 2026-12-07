"""Kịch bản huấn luyện ResNet18 đọc cấu hình từ src/config.yml."""

from datetime import datetime
import argparse
from pathlib import Path
import sys
import time

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import build_dataloaders
from src.models.resnet18 import create_resnet18, parameter_count
from src.training.trainer import EarlyStop, Trainer
from src.training.utils import (
    get_device,
    configure_console_encoding,
    load_config,
    measure_training_time,
    save_csv,
    save_json,
    seed_everything,
)


def main() -> None:
    configure_console_encoding()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        type=int,
        choices=(1, 2),
        help="Giai đoạn dữ liệu (mặc định lấy từ src/config.yml).",
    )
    args = parser.parse_args()
    cfg = load_config(stage=args.stage)
    ds_cfg = cfg["dataset"]
    tr_cfg = cfg["training"]
    model_name = cfg["model"]["name"]
    classes = ds_cfg["classes"]

    seed_everything(int(ds_cfg["seed"]))
    device = get_device()
    print(f"Device: {device}")

    model = create_resnet18(model_name, num_classes=len(classes))
    total_params = parameter_count(model)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Mô hình: {model_name} | Tổng tham số: {total_params:,} | "
        f"Tham số huấn luyện: {trainable_params:,}"
    )

    if torch.cuda.device_count() > 1:
        print(f"Đang sử dụng {torch.cuda.device_count()} GPU!")
        model = torch.nn.DataParallel(model)
    model = model.to(device)

    dataloaders = build_dataloaders(cfg)
    trainer = Trainer(model, device, cfg)

    timestamp = datetime.now().strftime("%d%m%Y_%H%M%S")
    run_name = f"{model_name}_{timestamp}"
    results_dir = cfg["paths"]["results_dir"] / run_name
    checkpoint_dir = cfg["paths"]["model_dir"] / run_name
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    history_path = results_dir / f"{model_name}_history.csv"
    config_json_path = results_dir / f"{model_name}_config.json"
    summary_path = results_dir / f"{model_name}_summary.json"

    save_json(
        {
            "model": model_name,
            "run_name": run_name,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "dataset": ds_cfg,
            "training": tr_cfg,
            "device": str(device),
        },
        config_json_path,
    )

    history = []
    best_accuracy = -1.0
    best_accuracy_epoch = 0
    best_loss = float("inf")
    best_loss_epoch = 0
    last_completed_epoch = 0
    early_stopping = EarlyStop(
        patience=int(tr_cfg["early_stopping_patience"]),
        min_delta=float(tr_cfg["early_stopping_min_delta"]),
    )

    epochs = int(tr_cfg["epochs"])
    training_start = time.perf_counter()

    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        epoch_number = epoch + 1
        last_completed_epoch = epoch_number
        current_lr = trainer.get_current_lr()

        print(f"\nEpoch {epoch_number}/{epochs} (LR: {current_lr:.6f})")

        train_result = trainer.train_epoch(dataloaders["train"])
        train_acc = sum(
            target == prediction
            for target, prediction in zip(
                train_result.targets, train_result.predictions
            )
        ) / len(train_result.targets)

        val_result = trainer.evaluate(dataloaders["validation"])
        val_acc = sum(
            target == prediction
            for target, prediction in zip(
                val_result.targets, val_result.predictions
            )
        ) / len(val_result.targets)

        print(f"Train Loss: {train_result.loss:.4f} | Train Acc: {train_acc:.2%}")
        print(f"Val Loss:   {val_result.loss:.4f} | Val Acc:   {val_acc:.2%}")

        trainer.step_scheduler(val_acc)

        epoch_end = time.perf_counter()
        epoch_time = measure_training_time(epoch_start, epoch_end)
        total_time = measure_training_time(training_start, epoch_end)

        history.append(
            {
                "epoch": epoch_number,
                "learning_rate": current_lr,
                "train_loss": train_result.loss,
                "train_accuracy": train_acc,
                "validation_loss": val_result.loss,
                "validation_accuracy": val_acc,
                "epoch_time_seconds": epoch_time,
                "total_time_seconds": total_time,
            }
        )
        save_csv(history, history_path)

        metadata = {
            "model": model_name,
            "run_name": run_name,
            "epochs_completed": epoch_number,
            "stage": int(ds_cfg["stage"]),
            "raw_data_dir": str(cfg["paths"]["raw_data_dir"]),
            "classes": list(classes),
            "image_size": int(ds_cfg["image_size"]),
            "validation_loss": val_result.loss,
            "validation_accuracy": val_acc,
        }

        trainer.save_checkpoint(
            checkpoint_dir / f"{model_name}_last_model.pt", metadata
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            best_accuracy_epoch = epoch_number
            trainer.save_checkpoint(
                checkpoint_dir / f"{model_name}_best_model.pt", metadata
            )
            print(f"--> [BEST ACC] {best_accuracy:.2%} (Epoch {best_accuracy_epoch})")

        if val_result.loss < best_loss:
            best_loss = val_result.loss
            best_loss_epoch = epoch_number
            trainer.save_checkpoint(
                checkpoint_dir / f"{model_name}_best_loss_model.pt", metadata
            )

        if early_stopping.step(val_acc):
            print(
                f"\n[DỪNG SỚM] Dừng tại epoch {epoch_number}: "
                f"Val Acc không tăng trong {early_stopping.patience} epoch liên tiếp."
            )
            break

    total_training_time = measure_training_time(training_start, time.perf_counter())
    save_json(
        {
            "model": model_name,
            "run_name": run_name,
            "epochs_completed": last_completed_epoch,
            "best_validation_accuracy": best_accuracy,
            "best_accuracy_epoch": best_accuracy_epoch,
            "best_validation_loss": best_loss,
            "best_loss_epoch": best_loss_epoch,
            "total_training_time_minutes": total_training_time / 60.0,
            "best_checkpoint": str(checkpoint_dir / f"{model_name}_best_model.pt"),
        },
        summary_path,
    )
    print(
        f"\nHoàn thành {last_completed_epoch} epochs! "
        f"Best Val Acc: {best_accuracy:.2%} tại Epoch {best_accuracy_epoch}"
    )


if __name__ == "__main__":
    main()
