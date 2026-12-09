"""Encoder backbones: image ``(B, 3, H, W)`` in [0, 1] → feature vector ``(B, D)``.

Every backbone normalises its input with ImageNet statistics inside ``forward``, so training,
embedding and the atlas API all feed it plain [0, 1] images and can never disagree about
preprocessing.

``init``:
- ``none``      — random weights (the ablations, so they measure augmentations alone);
- ``imagenet``  — supervised ImageNet weights (full-scale runs: far fewer epochs needed);
- ``pretrained``— the model's own pre-training (DINOv2 continued pre-training).
"""

from __future__ import annotations

import torch
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class Backbone(nn.Module):
    def __init__(self, net: nn.Module, dim: int, name: str):
        super().__init__()
        self.net = net
        self.dim = dim
        self.name = name
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net((x - self.mean) / self.std)


def _resnet(name: str, init: str) -> Backbone:
    import torchvision

    weights = {"resnet18": "IMAGENET1K_V1", "resnet50": "IMAGENET1K_V2"}[name]
    net = getattr(torchvision.models, name)(weights=weights if init == "imagenet" else None)
    dim = net.fc.in_features
    net.fc = nn.Identity()
    return Backbone(net, dim, name)


def _vit(name: str, init: str, img_size: int) -> Backbone:
    import timm  # pip install 'galaxy-atlas[train]'

    timm_name = {
        "vit_small_patch16": "vit_small_patch16_224",
        "vit_small_patch8": "vit_small_patch8_224",
    }[name]
    # dynamic_img_size lets one model take DINO's global and local crops (e.g. 96 and 48 px);
    # timm resamples the pretrained position embeddings to ``img_size``.
    net = timm.create_model(
        timm_name,
        pretrained=init == "imagenet",
        img_size=img_size,
        dynamic_img_size=True,
        num_classes=0,
    )
    return Backbone(net, net.num_features, name)


def _dinov2(name: str, init: str) -> Backbone:
    net = torch.hub.load("facebookresearch/dinov2", name, pretrained=init != "none")
    return Backbone(net, net.embed_dim, name)


def build_backbone(name: str, init: str = "none", img_size: int = 96) -> Backbone:
    if init not in ("none", "imagenet", "pretrained"):
        raise ValueError(f"init must be none/imagenet/pretrained, got {init!r}")
    if name in ("resnet18", "resnet50"):
        return _resnet(name, init)
    if name.startswith("vit_small"):
        return _vit(name, init, img_size)
    if name.startswith("dinov2_"):
        return _dinov2(name, init)
    raise KeyError(f"unknown backbone {name!r}")


def mlp(
    in_dim: int, hidden: int, out_dim: int, layers: int = 2, last_bn: bool = False
) -> nn.Sequential:
    """Projection / prediction head: (Linear → BN → ReLU) × (layers − 1) → Linear."""
    mods: list[nn.Module] = []
    d = in_dim
    for _ in range(layers - 1):
        mods += [nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True)]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    if last_bn:
        mods.append(nn.BatchNorm1d(out_dim, affine=False))
    return nn.Sequential(*mods)
