"""Khởi tạo ResNet18 và các mô-đun attention có thể đặt tại layer3 hoặc layer4."""

import math
import time
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.resnet import BasicBlock


class SelfMonitoringModule(nn.Module):
    """Mô-đun Tự giám sát (SMM) theo bài báo Zhang et al. (2021).

    Khởi tạo lớp tuyến tính cuối bằng 0 để scale = 2 * sigmoid(0) = 1.0 tại Epoch 0,
    bảo toàn nguyên vẹn phân phối đặc trưng Pretrained ImageNet.
    """

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.inter_channels = max(1, in_channels // reduction)

        self.gamma = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1, bias=False)
        self.phi = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1, bias=False)
        self.eta = nn.Conv2d(in_channels, self.inter_channels, kernel_size=1, bias=False)

        cwb_linear = nn.Linear(self.inter_channels, in_channels, bias=False)
        nn.init.zeros_(cwb_linear.weight)

        self.cwb_fc = nn.Sequential(
            cwb_linear,
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        wh = h * w

        # 1. Tương quan không gian toàn cục
        a1 = self.gamma(x).view(b, self.inter_channels, wh)
        b1 = self.phi(x).view(b, self.inter_channels, wh).permute(0, 2, 1)
        d_map = F.softmax(torch.bmm(b1, a1), dim=-1)

        # 2. Tái phân phối thông tin ngữ cảnh
        c1 = self.eta(x).view(b, self.inter_channels, wh)
        o_map = torch.bmm(c1, d_map.permute(0, 2, 1)).view(b, self.inter_channels, h, w)

        # 3. Chú ý theo kênh CWB (2 * sigmoid khởi đầu đúng bằng 1.0)
        s = o_map.mean(dim=(2, 3))
        omega = 2.0 * self.cwb_fc(s).view(b, c, 1, 1)
        return x * omega


class ECAModule(nn.Module):
    """Efficient Channel Attention (ECA-Net, Wang et al., CVPR 2020) khởi tạo Identity (1.0)."""

    def __init__(self, in_channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        t = int(abs((math.log2(in_channels) + b) / gamma))
        kernel_size = t if t % 2 == 1 else t + 1
        kernel_size = max(3, kernel_size)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )
        nn.init.zeros_(self.conv.weight)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        scale = 2.0 * self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * scale.expand_as(x)


class CBAMChannelAttention(nn.Module):
    """Nhánh Channel Attention của CBAM khởi tạo Identity (1.0)."""

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden_channels = max(1, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        fc1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        fc2 = nn.Conv2d(hidden_channels, in_channels, kernel_size=1, bias=False)
        nn.init.zeros_(fc2.weight)

        self.mlp = nn.Sequential(fc1, nn.ReLU(inplace=True), fc2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class CBAMSpatialAttention(nn.Module):
    """Nhánh Spatial Attention của CBAM khởi tạo Identity (1.0)."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        nn.init.zeros_(self.conv.weight)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return 2.0 * self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAMModule(nn.Module):
    """Convolutional Block Attention Module (CBAM, Woo et al., ECCV 2018)."""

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


class AttentionBasicBlock(BasicBlock):
    """Kế thừa trực tiếp BasicBlock gốc của torchvision, giữ nguyên tham chiếu trọng số Pretrained."""

    def __init__(
        self, orig_block: BasicBlock, attention: nn.Module, attr_name: str = "attention"
    ) -> None:
        super().__init__(
            inplanes=orig_block.conv1.in_channels,
            planes=orig_block.conv2.out_channels,
            stride=orig_block.stride,
            downsample=orig_block.downsample,
        )
        # Dùng trực tiếp các lớp đã nạp trọng số Pretrained của torchvision
        self.conv1 = orig_block.conv1
        self.bn1 = orig_block.bn1
        self.relu = orig_block.relu
        self.conv2 = orig_block.conv2
        self.bn2 = orig_block.bn2
        self.downsample = orig_block.downsample
        self.attr_name = attr_name
        setattr(self, attr_name, attention)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = getattr(self, self.attr_name)(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


def _inject_attention(
    model: nn.Module, layer: int, attention_factory, attr_name: str
) -> nn.Module:
    if layer not in (3, 4):
        raise ValueError(f"Attention layer must be 3 or 4, got {layer}.")

    layer_name = f"layer{layer}"
    blocks = [
        AttentionBasicBlock(
            orig_block=block,
            attention=attention_factory(block.conv2.out_channels),
            attr_name=attr_name,
        )
        for block in getattr(model, layer_name)
    ]
    setattr(model, layer_name, nn.Sequential(*blocks))
    return model


def build_resnet18(num_classes: int, pretrained: bool) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_resnet18_smm(
    num_classes: int,
    pretrained: bool = True,
    reduction: int = 16,
    attention_layer: int = 3,
) -> nn.Module:
    model = build_resnet18(num_classes=num_classes, pretrained=pretrained)
    return _inject_attention(
        model,
        layer=attention_layer,
        attention_factory=lambda c: SelfMonitoringModule(in_channels=c, reduction=reduction),
        attr_name="smm",
    )


def build_resnet18_eca(
    num_classes: int,
    pretrained: bool = True,
    gamma: int = 2,
    b: int = 1,
    attention_layer: int = 3,
) -> nn.Module:
    model = build_resnet18(num_classes=num_classes, pretrained=pretrained)
    return _inject_attention(
        model,
        layer=attention_layer,
        attention_factory=lambda c: ECAModule(in_channels=c, gamma=gamma, b=b),
        attr_name="attention",
    )


def build_resnet18_cbam(
    num_classes: int,
    pretrained: bool = True,
    reduction: int = 16,
    spatial_kernel_size: int = 7,
    attention_layer: int = 4,
) -> nn.Module:
    model = build_resnet18(num_classes=num_classes, pretrained=pretrained)
    return _inject_attention(
        model,
        layer=attention_layer,
        attention_factory=lambda c: CBAMModule(
            in_channels=c, reduction=reduction, spatial_kernel_size=spatial_kernel_size
        ),
        attr_name="attention",
    )


SUPPORTED_MODELS = (
    "resnet18_scratch",
    "resnet18_fine_tune",
    "resnet18_smm",
    "resnet18_eca",
    "resnet18_cbam",
)


def create_resnet18(
    model_name: str,
    num_classes: int = 6,
    pretrained: bool = True,
    attention_layer: int | None = None,
) -> nn.Module:
    if model_name == "resnet18_scratch":
        return build_resnet18(num_classes=num_classes, pretrained=False)
    if model_name == "resnet18_fine_tune":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    if model_name == "resnet18_smm":
        layer = 3 if attention_layer is None else attention_layer
        return build_resnet18_smm(
            num_classes=num_classes,
            pretrained=pretrained,
            reduction=16,
            attention_layer=layer,
        )
    if model_name == "resnet18_eca":
        layer = 3 if attention_layer is None else attention_layer
        return build_resnet18_eca(
            num_classes=num_classes,
            pretrained=pretrained,
            attention_layer=layer,
        )
    if model_name == "resnet18_cbam":
        layer = 4 if attention_layer is None else attention_layer
        return build_resnet18_cbam(
            num_classes=num_classes,
            pretrained=pretrained,
            reduction=16,
            attention_layer=layer,
        )

    supported = ", ".join(f"'{name}'" for name in SUPPORTED_MODELS)
    raise ValueError(f"Tên mô hình '{model_name}' không hợp lệ! Chỉ chọn: {supported}.")


def infer_attention_layer(
    model_name: str, state_dict: dict[str, torch.Tensor]
) -> int | None:
    attention_attr = {
        "resnet18_smm": "smm",
        "resnet18_eca": "attention",
        "resnet18_cbam": "attention",
    }.get(model_name)
    if attention_attr is None:
        return None

    layers = {
        layer
        for key in state_dict
        for layer in (3, 4)
        if key.removeprefix("module.").startswith(f"layer{layer}.")
        and f".{attention_attr}." in key.removeprefix("module.")
    }
    if len(layers) > 1:
        raise ValueError(
            f"Checkpoint '{model_name}' contains attention weights in multiple layers: "
            f"{sorted(layers)}."
        )
    return next(iter(layers), None)


def load_resnet18_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Load checkpoints saved by both the legacy shortcut and torchvision downsample blocks."""
    model_keys = model.state_dict()
    compatible_state = {}
    for key, value in state_dict.items():
        normalized_key = key.removeprefix("module.")
        if normalized_key not in model_keys and ".shortcut." in normalized_key:
            candidate = normalized_key.replace(".shortcut.", ".downsample.")
            if candidate in model_keys:
                normalized_key = candidate
        compatible_state[normalized_key] = value
    model.load_state_dict(compatible_state)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    x = torch.randn(1, 3, 256, 256)
    baseline_params = parameter_count(create_resnet18("resnet18_fine_tune", num_classes=6))
    for name in ("resnet18_fine_tune", "resnet18_smm", "resnet18_eca", "resnet18_cbam"):
        m = create_resnet18(name, num_classes=6).eval()
        with torch.no_grad():
            _ = m(x)
            t0 = time.perf_counter()
            for _ in range(10):
                out = m(x)
            avg_ms = (time.perf_counter() - t0) * 100.0
        total = parameter_count(m)
        extra = total - baseline_params
        print(
            f"Mô hình: {name:18s} | Output: {list(out.shape)} | "
            f"Tham số: {total:,} (+{extra:,}) | CPU: {avg_ms:.1f} ms/ảnh"
        )