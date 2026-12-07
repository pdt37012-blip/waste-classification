"""Logic vòng lặp huấn luyện, đánh giá và lưu checkpoint cho ResNet18."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader


@dataclass
class EpochResult:
    loss: float
    targets: list[int]
    predictions: list[int]


PRETRAINED_FINE_TUNE_MODELS = (
    "resnet18_fine_tune",
    "resnet18_smm",
    "resnet18_eca",
    "resnet18_cbam",
)


class EarlyStop:
    """Track validation accuracy and stop after consecutive non-improving epochs."""

    def __init__(self, patience: int = 40, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.counter = 0

    def step(self, val_acc: float) -> bool:
        if val_acc > self.best_score + self.min_delta:
            self.best_score = val_acc
            self.counter = 0
            return False

        self.counter += 1
        print(
            f"--> [EarlyStop] Đã {self.counter}/{self.patience} epoch liên tiếp "
            "Val Acc không tăng."
        )
        return self.counter >= self.patience


class Trainer:
    def __init__(self, model: nn.Module, device: torch.device, cfg: dict[str, Any]) -> None:
        self.model = model.to(device)
        self.device = device
        self.cfg = cfg
        self.criterion = nn.CrossEntropyLoss()

        tr_cfg = cfg["training"]
        self.model_name = cfg["model"]["name"]
        self.is_pretrained_ft = self.model_name in PRETRAINED_FINE_TUNE_MODELS
        self.warmup_epochs = int(tr_cfg.get("warmup_epochs", 5)) if self.is_pretrained_ft else 0
        self.current_epoch = 0

        # Áp dụng differential learning rate và warm-up cho các mô hình pretrained.
        if self.is_pretrained_ft:
            backbone_params = []
            new_module_params = []
            self.backbone_modules: list[nn.Module] = []

            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                clean_name = name.removeprefix("module.")
                if (
                    clean_name.startswith("fc.")
                    or ".smm." in clean_name
                    or ".attention." in clean_name
                ):
                    new_module_params.append(param)
                else:
                    backbone_params.append(param)

            for name, module in self.model.named_modules():
                clean_name = name.removeprefix("module.")
                if not clean_name:
                    continue
                if not (
                    clean_name.startswith("fc")
                    or ".smm" in clean_name
                    or ".attention" in clean_name
                ):
                    self.backbone_modules.append(module)

            self.backbone_params = backbone_params
            param_groups = [
                {
                    "params": backbone_params,
                    "lr": float(tr_cfg["fine_tune_learning_rate"]),
                },
                {
                    "params": new_module_params,
                    "lr": float(tr_cfg["learning_rate"]),
                },
            ]
        else:
            self.backbone_params = []
            self.backbone_modules = []
            trainable_params = [
                param for param in self.model.parameters() if param.requires_grad
            ]
            param_groups = [
                {
                    "params": trainable_params,
                    "lr": float(tr_cfg["learning_rate"]),
                }
            ]

        self.optimizer = SGD(
            param_groups,
            momentum=float(tr_cfg["momentum"]),
            weight_decay=float(tr_cfg["weight_decay"]),
        )
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=float(tr_cfg["lr_decay_factor"]),
            patience=int(tr_cfg["lr_patience"]),
            min_lr=1e-6,
        )

    def _apply_warmup_state(self) -> None:
        """Tạm đóng băng backbone trong warm-up để giữ trọng số pretrained ban đầu."""
        if not self.is_pretrained_ft or self.warmup_epochs <= 0:
            return

        is_warmup = self.current_epoch <= self.warmup_epochs
        for param in self.backbone_params:
            param.requires_grad = not is_warmup

        if is_warmup:
            for module in self.backbone_modules:
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

    def get_current_lr(self) -> float:
        return self.optimizer.param_groups[-1]["lr"]

    def step_scheduler(self, val_acc: float) -> None:
        old_lr = self.get_current_lr()
        self.scheduler.step(val_acc)
        new_lr = self.get_current_lr()
        if new_lr < old_lr:
            print(
                f"--> [Scheduler] Val Acc không tăng sau "
                f"{self.scheduler.patience} epoch! Giảm LR: "
                f"{old_lr:.6f} -> {new_lr:.6f}"
            )

    def train_epoch(self, dataloader: DataLoader) -> EpochResult:
        self.current_epoch += 1
        self.model.train()
        self._apply_warmup_state()

        total_loss = 0.0
        all_targets: list[int] = []
        all_predictions: list[int] = []

        for images, labels in dataloader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            all_targets.extend(labels.cpu().tolist())
            all_predictions.extend(preds.cpu().tolist())

        avg_loss = total_loss / max(len(all_targets), 1)
        return EpochResult(avg_loss, all_targets, all_predictions)

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> EpochResult:
        self.model.eval()
        total_loss = 0.0
        all_targets: list[int] = []
        all_predictions: list[int] = []

        for images, labels in dataloader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            logits = self.model(images)
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            all_targets.extend(labels.cpu().tolist())
            all_predictions.extend(preds.cpu().tolist())

        avg_loss = total_loss / max(len(all_targets), 1)
        return EpochResult(avg_loss, all_targets, all_predictions)

    def save_checkpoint(self, path: Path, metadata: dict[str, Any] | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        payload = {
            "model_state_dict": raw_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, path)