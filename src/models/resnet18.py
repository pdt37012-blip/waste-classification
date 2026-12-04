"""Khởi tạo mô hình ResNet18 cùng các cơ chế Attention (SMM, SMM-Layer4, SE-Block, ECA-Net, CBAM) cho bài toán phân loại rác 6 lớp."""

import math
import time
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class SelfMonitoringModule(nn.Module):
    """Mô-đun Tự giám sát (SMM) theo bài báo Zhang et al. (2021).

    Kết hợp tương quan không gian toàn cục (Spatial Correlation)
    và chú ý theo kênh (Channel-wise Block - CWB).
    """

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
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
        a1 = self.gamma(x).view(b, self.inter_channels, wh)
        b1 = self.phi(x).view(b, self.inter_channels, wh).permute(0, 2, 1)

        correlation = torch.bmm(b1, a1)
        d_map = F.softmax(correlation, dim=-1)

        # 2. Tái phân phối thông tin ngữ cảnh (Eq. 2 trong bài báo)
        c1 = self.eta(x).view(b, self.inter_channels, wh)
        o_map = torch.bmm(c1, d_map.permute(0, 2, 1)).view(b, self.inter_channels, h, w)

        # 3. Chú ý theo kênh CWB: Global Average Pooling -> Trọng số kênh omega
        s = o_map.mean(dim=(2, 3))               # (B, C/r)
        omega = self.cwb_fc(s).view(b, c, 1, 1)  # (B, C, 1, 1)

        return x * omega


class SEModule(nn.Module):
    """Squeeze-and-Excitation Block (SE-Net, Hu et al., CVPR 2018).

    Squeeze bằng Global Average Pooling và Excitation bằng 2 lớp Conv 1x1
    (nén kênh theo tỷ lệ reduction rồi khôi phục lại).
    """

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(1, in_channels // reduction)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.excitation(self.squeeze(x))
        return x * scale


class ECAModule(nn.Module):
    """Efficient Channel Attention (ECA-Net, Wang et al., CVPR 2020).

    Không nén chiều kênh (tránh mất thông tin và giảm nguy cơ overfit),
    chỉ dùng một lớp Conv1d với kích thước kernel thích ứng k = psi(C).
    """

    def __init__(self, in_channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((math.log2(in_channels) + b) / gamma))
        kernel_size = t if t % 2 == 1 else t + 1
        kernel_size = max(3, kernel_size)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, C, 1, 1) -> (B, 1, C)
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        # (B, 1, C) -> (B, C, 1, 1)
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y.expand_as(x)


class CBAMChannelAttention(nn.Module):
    """Nhánh Channel Attention của CBAM (AvgPool + MaxPool dùng chung MLP)."""

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(1, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class CBAMSpatialAttention(nn.Module):
    """Nhánh Spatial Attention của CBAM (ghép Avg + Max theo kênh rồi Conv 7x7)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(concat))


class CBAMModule(nn.Module):
    """Convolutional Block Attention Module (CBAM, Woo et al., ECCV 2018).

    Áp dụng tuần tự Channel Attention rồi Spatial Attention.
    """

    def __init__(
        self, in_channels: int, reduction: int = 16, spatial_kernel_size: int = 7
    ) -> None:
        super().__init__()
        self.channel_attention = CBAMChannelAttention(in_channels, reduction=reduction)
        self.spatial_attention = CBAMSpatialAttention(kernel_size=spatial_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x * self.channel_attention(x)
        out = out * self.spatial_attention(out)
        return out


class CTRBasicBlock(nn.Module):
    """Khối Residual ở tầng Conv4_x (layer3) được tích hợp mô-đun SMM."""

    def __init__(self, in_planes: int, planes: int, stride: int, reduction: int) -> None:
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

        # Gắn khối SMM ngay trong Residual Block (giữ nguyên tên thuộc tính để tương thích checkpoint cũ)
        self.smm = SelfMonitoringModule(in_channels=planes, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.smm(out)

        out += identity
        out = F.relu(out, inplace=True)
        return out


class AttentionBasicBlock(nn.Module):
    """Khối Residual ở tầng Conv4_x (layer3) tích hợp Attention hiện đại (ECA hoặc CBAM)."""

    def __init__(
        self, in_planes: int, planes: int, stride: int, attention: nn.Module
    ) -> None:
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
        self.attention = attention

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = self.attention(out)

        out += identity
        out = F.relu(out, inplace=True)
        return out


def build_resnet18(num_classes: int, pretrained: bool, fine_tune: bool) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    if pretrained and not fine_tune:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_resnet18_smm(
    num_classes: int, pretrained: bool = False, reduction: int = 16
) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    # Thay thế layer3 (Conv4_x) bằng các khối có gắn SMM
    model.layer3 = nn.Sequential(
        CTRBasicBlock(in_planes=128, planes=256, stride=2, reduction=reduction),
        CTRBasicBlock(in_planes=256, planes=256, stride=1, reduction=reduction),
    )

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_resnet18_smm_layer4(
    num_classes: int, pretrained: bool = False, reduction: int = 16
) -> nn.Module:
    """ResNet18 di chuyển SMM từ layer3 (16x16) sang layer4 (8x8, 512 kênh ngữ nghĩa bậc cao)."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    # Giữ nguyên layer3, gắn SMM vào layer4 (Conv5_x): ma trận tương quan giảm từ 256x256 xuống 64x64 (16x)
    model.layer4 = nn.Sequential(
        CTRBasicBlock(in_planes=256, planes=512, stride=2, reduction=reduction),
        CTRBasicBlock(in_planes=512, planes=512, stride=1, reduction=reduction),
    )

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_resnet18_se(
    num_classes: int, pretrained: bool = False, reduction: int = 16
) -> nn.Module:
    """ResNet18 gắn SE-Block tại cùng vị trí layer3 (Conv4_x) để đối sánh với SMM, ECA và CBAM."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    model.layer3 = nn.Sequential(
        AttentionBasicBlock(
            in_planes=128, planes=256, stride=2, attention=SEModule(256, reduction=reduction)
        ),
        AttentionBasicBlock(
            in_planes=256, planes=256, stride=1, attention=SEModule(256, reduction=reduction)
        ),
    )

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_resnet18_eca(
    num_classes: int, pretrained: bool = False, gamma: int = 2, b: int = 1
) -> nn.Module:
    """ResNet18 gắn ECA-Net tại cùng vị trí layer3 (Conv4_x) để đối sánh công bằng với SMM."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    model.layer3 = nn.Sequential(
        AttentionBasicBlock(
            in_planes=128, planes=256, stride=2, attention=ECAModule(256, gamma=gamma, b=b)
        ),
        AttentionBasicBlock(
            in_planes=256, planes=256, stride=1, attention=ECAModule(256, gamma=gamma, b=b)
        ),
    )

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_resnet18_cbam(
    num_classes: int,
    pretrained: bool = False,
    reduction: int = 16,
    spatial_kernel_size: int = 7,
) -> nn.Module:
    """ResNet18 gắn CBAM (Channel + Spatial Attention) tại layer3 (Conv4_x) để đối sánh với SMM."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    model.layer3 = nn.Sequential(
        AttentionBasicBlock(
            in_planes=128,
            planes=256,
            stride=2,
            attention=CBAMModule(
                256, reduction=reduction, spatial_kernel_size=spatial_kernel_size
            ),
        ),
        AttentionBasicBlock(
            in_planes=256,
            planes=256,
            stride=1,
            attention=CBAMModule(
                256, reduction=reduction, spatial_kernel_size=spatial_kernel_size
            ),
        ),
    )

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


SUPPORTED_MODELS = (
    "resnet18_scratch",
    "resnet18_frozen",
    "resnet18_fine_tune",
    "resnet18_smm",
    "resnet18_smm_layer4",
    "resnet18_se",
    "resnet18_eca",
    "resnet18_cbam",
)


def create_resnet18(model_name: str, num_classes: int = 6) -> nn.Module:
    """Khởi tạo trực tiếp mô hình từ tên trong config.yml."""
    if model_name == "resnet18_scratch":
        return build_resnet18(num_classes=num_classes, pretrained=False, fine_tune=True)
    if model_name == "resnet18_frozen":
        return build_resnet18(num_classes=num_classes, pretrained=True, fine_tune=False)
    if model_name == "resnet18_fine_tune":
        return build_resnet18(num_classes=num_classes, pretrained=True, fine_tune=True)
    if model_name == "resnet18_smm":
        return build_resnet18_smm(num_classes=num_classes, pretrained=False, reduction=16)
    if model_name == "resnet18_smm_layer4":
        return build_resnet18_smm_layer4(num_classes=num_classes, pretrained=False, reduction=16)
    if model_name == "resnet18_se":
        return build_resnet18_se(num_classes=num_classes, pretrained=False, reduction=16)
    if model_name == "resnet18_eca":
        return build_resnet18_eca(num_classes=num_classes, pretrained=False)
    if model_name == "resnet18_cbam":
        return build_resnet18_cbam(num_classes=num_classes, pretrained=False, reduction=16)

    supported = ", ".join(f"'{name}'" for name in SUPPORTED_MODELS)
    raise ValueError(f"Tên mô hình '{model_name}' không hợp lệ! Chỉ chọn: {supported}.")


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    # Chạy kiểm tra nhanh hình dạng output, số tham số và tốc độ suy luận giữa các biến thể
    x = torch.randn(1, 3, 256, 256)
    baseline_params = parameter_count(create_resnet18("resnet18_scratch", num_classes=6))
    for name in (
        "resnet18_scratch",
        "resnet18_smm",
        "resnet18_smm_layer4",
        "resnet18_se",
        "resnet18_eca",
        "resnet18_cbam",
    ):
        m = create_resnet18(name, num_classes=6).eval()
        with torch.no_grad():
            _ = m(x)  # warm-up
            t0 = time.perf_counter()
            for _ in range(10):
                out = m(x)
            avg_ms = (time.perf_counter() - t0) * 100.0
        total = parameter_count(m)
        extra = total - baseline_params
        print(
            f"Mô hình: {name:20s} | Output: {list(out.shape)} | "
            f"Tham số: {total:,} (+{extra:,}) | CPU: {avg_ms:.1f} ms/ảnh"
        )
