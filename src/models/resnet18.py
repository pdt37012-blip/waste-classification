"""Khởi tạo mô hình ResNet18 cho bài toán phân loại rác 6 lớp."""

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

class SelfMonitoringModule(nn.Module):
    # Mô-đun Tự giám sát (SMM) theo bài báo Zhang et al. (2021).
    # Kết hợp tương quan không gian toàn cục (Spatial Correlation)
    # và chú ý theo kênh (Channel-wise Block - CWB).

    def __init__(self, in_channels, reduction) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.inter_channels = max(1, in_channels // reduction)

        # 3 nhánh tích chập 1x1 tạo feature maps A, B, C
        self.gamma = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1, bias=False)
        self.phi = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1, bias=False)
        self.eta = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1, bias=False)

        # CWB (Channel-wise Block): Global Average Pooling -> Linear (W) -> Sigmoid
        self.cwb_fc = nn.Sequential(
            nn.Linear(self.inter_channels, in_channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        wh = h * w

        # 1. Tính tương quan không gian (Eq. 1 trong bài báo)
        # A1: (B, C/r, WH)
        a1 = self.gamma(x).view(b, self.inter_channels, wh)
        # B1: (B, WH, C/r)
        b1 = self.phi(x).view(b, self.inter_channels, wh).permute(0, 2, 1)

        # Nhân ma trận tạo bản đồ tương quan D kích thước (B, WH, WH)
        correlation = torch.bmm(b1, a1)
        d_map = F.softmax(correlation, dim=-1)

        # 2. Tái phân phối thông tin ngữ cảnh (Eq. 2 trong bài báo)
        # C1: (B, C/r, WH)
        c1 = self.eta(x).view(b, self.inter_channels, wh)
        # O: (B, C/r, WH) -> reshape về (B, C/r, H, W)
        o_map = torch.bmm(c1, d_map.permute(0, 2, 1)).view(b, self.inter_channels, h, w)

        # 3. Chú ý theo kênh CWB: Global Average Pooling -> Trọng số kênh omega
        s = o_map.mean(dim=(2, 3))               # (B, C/r)
        omega = self.cwb_fc(s).view(b, c, 1, 1)  # (B, C, 1, 1)

        # Nhân trọng số kênh với feature map X ban đầu (giữ nguyên số kênh C)
        out = x * omega
        return out


class CTRBasicBlock(nn.Module):
    # Khối Residual ở tầng Conv4_x (layer3) được tích hợp mô-đun SMM

    def __init__(self, in_planes, planes, stride, reduction) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

        # Gắn khối SMM ngay trong Residual Block
        self.smm = SelfMonitoringModule(in_channels=planes, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.smm(out)

        out += identity
        out = F.relu(out, inplace=True)
        return out

def build_resnet18(num_classes, pretrained, fine_tune) -> nn.Module:
    if pretrained:
        weights = ResNet18_Weights.DEFAULT
    else:
        weights = None
    model = resnet18(weights=weights)

    if pretrained and not fine_tune:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

def build_resnet18_smm(num_classes, pretrained, reduction) -> nn.Module:
    if pretrained:
        weights = ResNet18_Weights.DEFAULT
    else: 
        weights = None

    model = resnet18(weights=weights)

    # Thay thế layer3 (Conv4_x) bằng các khối có gắn SMM
    model.layer3 = nn.Sequential(
        CTRBasicBlock(in_planes=128, planes=256, stride=2, reduction=reduction),
        CTRBasicBlock(in_planes=256, planes=256, stride=1, reduction=reduction),
    )

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model

def create_resnet18(model_name, num_classes=6) -> nn.Module:
    # Khởi tạo trực tiếp từ tên trong config.yml
    if model_name == "resnet18_scratch":
        return build_resnet18(num_classes=num_classes, pretrained=False, fine_tune=True)
    if model_name == "resnet18_frozen":
        return build_resnet18(num_classes=num_classes, pretrained=True, fine_tune=False)
    if model_name == "resnet18_fine_tune":
        return build_resnet18(num_classes=num_classes, pretrained=True, fine_tune=True)
    if model_name == "resnet18_smm":
        return build_resnet18_smm(num_classes=num_classes,pretrained=False, reduction=16)
    raise ValueError(
        f"Tên mô hình '{model_name}' không hợp lệ! "
        "Chỉ chọn: 'resnet18_scratch', 'resnet18_frozen', 'resnet18_smm' hoặc 'resrnet18_fine_tune'."
    )


def parameter_count(model) -> int:
    return sum(p.numel() for p in model.parameters())

if __name__ == "__main__":
    # Chạy kiểm tra nhanh
    x = torch.randn(2, 3, 256, 256)
    for name in ("resnet18_scratch", "resnet18_smm"):
        m = create_resnet18(name, num_classes=6)
        out = m(x)
        print(f"Mô hình: {name:18s} | Output shape: {list(out.shape)} | Tổng tham số: {parameter_count(m):,}")