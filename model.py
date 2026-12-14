"""CNN trunk with a classification head (safe/unsafe) and a regression head
(soil strength).

Weather and soil features, when used, go through a small MLP whose output is joined to the
pooled image features before the shared layer. With use_image=False the image trunk is left
out entirely, which gives a tabular-only baseline.
"""

import torch
import torch.nn as nn

TABULAR_HIDDEN = 32
IMAGE_FEATURES = 64


def _conv_block(in_channels: int, mid_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(mid_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def _tabular_mlp(n_tabular: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(n_tabular, TABULAR_HIDDEN),
        nn.ReLU(inplace=True),
        nn.Dropout(0.2),
        nn.Linear(TABULAR_HIDDEN, TABULAR_HIDDEN),
        nn.ReLU(inplace=True),
    )


class TerrainModel(nn.Module):
    """Optional image trunk plus optional tabular MLP, feeding two small task heads."""

    def __init__(self, trunk, trunk_features: int, n_tabular: int = 0):
        super().__init__()
        if trunk is None and n_tabular == 0:
            raise ValueError("The model needs image input, tabular input, or both.")
        self.trunk = trunk
        self.tab_mlp = _tabular_mlp(n_tabular) if n_tabular else None
        joined = (trunk_features if trunk is not None else 0) + (TABULAR_HIDDEN if n_tabular else 0)
        self.shared_fc = nn.Sequential(nn.Linear(joined, 64), nn.ReLU(inplace=True), nn.Dropout(0.2))
        self.class_head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))
        self.reg_head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(inplace=True), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor, tabular: torch.Tensor = None):
        parts = []
        if self.trunk is not None:
            parts.append(self.trunk(x).flatten(1))
        if self.tab_mlp is not None:
            parts.append(self.tab_mlp(tabular))
        shared = self.shared_fc(torch.cat(parts, dim=1))
        class_logit = self.class_head(shared).squeeze(-1)
        capacity_norm = self.reg_head(shared).squeeze(-1)
        return class_logit, capacity_norm


def _simple_trunk(in_channels: int) -> nn.Sequential:
    """Compact CNN trunk (~90k params with the heads)."""
    return nn.Sequential(
        _conv_block(in_channels, 16, 16),
        _conv_block(16, 32, 32),
        _conv_block(32, IMAGE_FEATURES, IMAGE_FEATURES),
        nn.AdaptiveAvgPool2d(1),
    )


def _resnet18_trunk(in_channels: int) -> nn.Module:
    """Heavier backbone: torchvision ResNet18 adapted to in_channels bands, 512-d output."""
    from torchvision.models import resnet18

    backbone = resnet18(weights=None)
    backbone.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    backbone.fc = nn.Identity()
    return backbone


def build_model(
    arch: str = "simple_cnn", in_channels: int = 4, image_size: int = 64, n_tabular: int = 0, use_image: bool = True
) -> nn.Module:
    if not use_image:
        return TerrainModel(None, 0, n_tabular)
    if arch == "simple_cnn":
        return TerrainModel(_simple_trunk(in_channels), IMAGE_FEATURES, n_tabular)
    if arch == "resnet18":
        return TerrainModel(_resnet18_trunk(in_channels), 512, n_tabular)
    raise ValueError(f"Unknown arch: {arch}")
