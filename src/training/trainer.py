"""Logic vòng lặp huấn luyện, đánh giá và lưu checkpoint cho ResNet18."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import torch
from torch import nn
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader

@dataclass
class EpochResult:
    loss: float
    targets: list[int]
    predictions: list[int]

class Trainer:
    def __init__(self, model, device, cfg) -> None:
        self.model = model.to(device)
        self.device = device
        self.cfg = cfg
        self.criterion = nn.CrossEntropyLoss()

        tr_cfg = cfg["training"]
        model_name = cfg["model"]["name"]

        # Nếu là resnet18_fine_tune: áp dụng Differential Learning Rate
        if model_name == "resnet18_fine_tune":
            backbone_params = []
            head_params = []

            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    if name.startswith("fc."):
                        head_params.append(param) #lưu tham số lớp cuối
                    else:
                        backbone_params.append(param) #lưu tham số các lớp trong

            param_groups = [ # các lớp bên trong để lr thấp hơn
                {
                    "params": backbone_params,
                    "lr": float(tr_cfg["fine_tune_learning_rate"]),
                },
                {
                    "params": head_params,
                    "lr": float(tr_cfg["learning_rate"]),
                },
            ]

        else:
            trainable_params = []

            for param in self.model.parameters():
                if param.requires_grad:
                    trainable_params.append(param)

            param_groups = [
                {
                    "params": trainable_params,
                    "lr": float(tr_cfg["learning_rate"]),
                }
            ]

        self.optimizer = SGD(param_groups, momentum=float(tr_cfg["momentum"]),weight_decay=float(tr_cfg["weight_decay"]))
        self.scheduler = StepLR(self.optimizer,step_size=int(tr_cfg["lr_decay_step"]),
            gamma=float(tr_cfg["lr_decay_factor"])) # giảm lr sau mỗi 90 epoch

    def get_current_lr(self) -> float:
        return self.optimizer.param_groups[-1]["lr"]

    def step_scheduler(self) -> None:
        self.scheduler.step()

    def train_epoch(self, dataloader) -> EpochResult:
        self.model.train()
        total_loss = 0.0
        all_targets: list[int] = []
        all_predictions: list[int] = []
        for images, labels in dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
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
    def evaluate(self, dataloader) -> EpochResult:
        self.model.eval()
        total_loss = 0.0
        all_targets: list[int] = []
        all_predictions: list[int] = []

        for images, labels in dataloader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            all_targets.extend(labels.cpu().tolist())
            all_predictions.extend(preds.cpu().tolist())

        avg_loss = total_loss / max(len(all_targets), 1)
        return EpochResult(avg_loss, all_targets, all_predictions)

    def save_checkpoint(self, path, metadata) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_state_dict": self.model.state_dict(),
            "metadata": metadata or {},
        }
        torch.save(payload, path)