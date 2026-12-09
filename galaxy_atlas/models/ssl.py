"""Self-supervised methods: SimCLR, BYOL and DINO.

Each method is one ``nn.Module`` whose ``forward`` takes a batch of images in [0, 1] and returns
``(loss, metrics)``. Augmented views are made *inside* ``forward`` (on the GPU, in fp32, no
gradients), so the trainer's DistributedDataParallel wrapper sees a single forward call, and
the augmentation randomness is covered by the checkpointed CUDA RNG state.

- **SimCLR** (Chen et al. 2020): two views per galaxy; each must pick out its partner among
  every other view in the batch, gathered from *all* GPUs (more negatives, better features).
- **BYOL** (Grill et al. 2020): an online network predicts a slowly-moving (EMA) target
  network's projection of the other view; no negatives needed.
- **DINO** (Caron et al. 2021): a student matches a centred, sharpened EMA teacher across 2
  global and several small local crops ("multi-crop"); local→global matching teaches the
  network to recognise a whole galaxy from a part of it.

``encoder`` is always the backbone kept afterwards for embeddings.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.distributed as torch_dist
import torch.nn.functional as F
from torch import nn

from ..augment.astro import AstroAugConfig, AstroAugment, build_augment
from ..train import dist
from .backbones import Backbone, mlp


def _views(augment: nn.Module, x: torch.Tensor, n: int) -> list[torch.Tensor]:
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        return [augment(x.float()) for _ in range(n)]


def gather_with_grad(z: torch.Tensor) -> torch.Tensor:
    """Concatenate ``z`` from every GPU; gradients flow back to each rank's own part."""
    if not dist.is_dist():
        return z
    from torch.distributed.nn.functional import all_gather

    return torch.cat(all_gather(z), dim=0)


def cosine_momentum(base: float, progress: float) -> float:
    """EMA momentum rising from ``base`` to 1 along a cosine (BYOL/DINO schedule)."""
    return 1 - (1 - base) * (math.cos(math.pi * min(1.0, progress)) + 1) / 2


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, m: float) -> None:
    for t, o in zip(target.parameters(), online.parameters(), strict=True):
        t.mul_(m).add_(o.detach(), alpha=1 - m)
    for t, o in zip(target.buffers(), online.buffers(), strict=True):
        t.copy_(o)


class SSLMethod(nn.Module):
    encoder: Backbone

    def momentum_update(self, progress: float) -> None:
        """Called after every optimiser step with training progress in [0, 1]."""


# --------------------------------------------------------------------------------------------
# SimCLR
# --------------------------------------------------------------------------------------------


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> tuple[torch.Tensor, float]:
    """Normalised-temperature cross-entropy over the global (all-GPU) batch.

    Layout of the gathered batch: rank r contributes ``[z1_r; z2_r]`` (2B rows). For local row
    i of z1, the positive is z2's row i on the same rank; every other gathered row is a negative.
    """
    b = z1.shape[0]
    local = torch.cat([z1, z2], dim=0)  # (2B, d)
    every = gather_with_grad(local)  # (world·2B, d)
    logits = (local @ every.T).float() / temperature
    offset = dist.rank() * 2 * b
    idx = torch.arange(2 * b, device=z1.device)
    logits[idx, offset + idx] = float("-inf")  # never match a view with itself
    positive = offset + torch.cat([idx[b:], idx[:b]])  # z1_i ↔ z2_i
    loss = F.cross_entropy(logits, positive)
    acc = (logits.argmax(1) == positive).float().mean().item()
    return loss, acc


class SimCLR(SSLMethod):
    def __init__(
        self,
        backbone: Backbone,
        augment: nn.Module,
        proj_dim: int = 128,
        hidden: int = 2048,
        temperature: float = 0.2,
    ):
        super().__init__()
        self.encoder = backbone
        self.projector = mlp(backbone.dim, hidden, proj_dim)
        self.augment = augment
        self.temperature = temperature

    def forward(self, x: torch.Tensor):
        v1, v2 = _views(self.augment, x, 2)
        z = F.normalize(self.projector(self.encoder(torch.cat([v1, v2]))), dim=1)
        z1, z2 = z.chunk(2)
        loss, acc = nt_xent(z1, z2, self.temperature)
        return loss, {"contrastive_acc": acc}


# --------------------------------------------------------------------------------------------
# BYOL
# --------------------------------------------------------------------------------------------


class BYOL(SSLMethod):
    def __init__(
        self,
        backbone: Backbone,
        augment: nn.Module,
        proj_dim: int = 256,
        hidden: int = 4096,
        ema_start: float = 0.996,
    ):
        super().__init__()
        self.encoder = backbone
        self.projector = mlp(backbone.dim, hidden, proj_dim)
        self.predictor = mlp(proj_dim, hidden, proj_dim)
        self.target_encoder = copy.deepcopy(backbone).requires_grad_(False)
        self.target_projector = copy.deepcopy(self.projector).requires_grad_(False)
        self.augment = augment
        self.ema_start = ema_start

    def forward(self, x: torch.Tensor):
        v1, v2 = _views(self.augment, x, 2)
        both = torch.cat([v1, v2])
        p1, p2 = self.predictor(self.projector(self.encoder(both))).chunk(2)
        with torch.no_grad():
            t1, t2 = self.target_projector(self.target_encoder(both)).chunk(2)

        def regress(p, t):
            return 2 - 2 * F.cosine_similarity(p.float(), t.float(), dim=-1)

        loss = (regress(p1, t2) + regress(p2, t1)).mean()
        return loss, {}

    def momentum_update(self, progress: float) -> None:
        m = cosine_momentum(self.ema_start, progress)
        ema_update(self.target_encoder, self.encoder, m)
        ema_update(self.target_projector, self.projector, m)


# --------------------------------------------------------------------------------------------
# DINO
# --------------------------------------------------------------------------------------------


class DINOHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 2048, bottleneck: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        last = nn.Linear(bottleneck, out_dim, bias=False)
        self.last = nn.utils.parametrizations.weight_norm(last)
        self.last.parametrizations.weight.original0.data.fill_(1.0)
        self.last.parametrizations.weight.original0.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.last(F.normalize(self.mlp(x), dim=-1))


class DINO(SSLMethod):
    def __init__(
        self,
        backbone: Backbone,
        global_aug: nn.Module,
        local_aug: nn.Module,
        out_dim: int = 16384,
        local_crops: int = 6,
        ema_start: float = 0.996,
        student_temp: float = 0.1,
        teacher_temp: float = 0.07,
        warmup_teacher_temp: float = 0.04,
        warmup_frac: float = 0.3,
        center_momentum: float = 0.9,
    ):
        super().__init__()
        self.encoder = backbone
        self.head = DINOHead(backbone.dim, out_dim)
        self.teacher_encoder = copy.deepcopy(backbone).requires_grad_(False)
        self.teacher_head = copy.deepcopy(self.head).requires_grad_(False)
        self.global_aug, self.local_aug = global_aug, local_aug
        self.local_crops = local_crops
        self.ema_start = ema_start
        self.student_temp = student_temp
        self.teacher_temp, self.warmup_teacher_temp = teacher_temp, warmup_teacher_temp
        self.warmup_frac = warmup_frac
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))
        self.register_buffer("progress", torch.zeros(()))  # saved, so resume is exact

    def _teacher_temp(self) -> float:
        p = float(self.progress)
        if p >= self.warmup_frac:
            return self.teacher_temp
        return (
            self.warmup_teacher_temp
            + (self.teacher_temp - self.warmup_teacher_temp) * p / self.warmup_frac
        )

    def forward(self, x: torch.Tensor):
        globals_ = _views(self.global_aug, x, 2)
        locals_ = _views(self.local_aug, x, self.local_crops) if self.local_crops else []
        b = x.shape[0]

        with torch.no_grad():
            t_out = self.teacher_head(self.teacher_encoder(torch.cat(globals_))).float()
            t = F.softmax((t_out - self.center) / self._teacher_temp(), dim=-1).chunk(2)
        s_out = [self.head(self.encoder(torch.cat(globals_)))]
        if locals_:
            s_out.append(self.head(self.encoder(torch.cat(locals_))))
        s = (torch.cat(s_out).float() / self.student_temp).split(b)

        loss, terms = 0.0, 0
        for ti, tp in enumerate(t):
            for si, sp in enumerate(s):
                if si == ti:
                    continue  # a view is never matched with itself
                loss = loss + torch.sum(-tp * F.log_softmax(sp, dim=-1), dim=-1).mean()
                terms += 1
        self._update_center(t_out)
        return loss / terms, {"teacher_temp": self._teacher_temp()}

    @torch.no_grad()
    def _update_center(self, teacher_out: torch.Tensor) -> None:
        batch_center = teacher_out.sum(0, keepdim=True)
        count = torch.tensor(float(len(teacher_out)), device=teacher_out.device)
        if dist.is_dist():
            torch_dist.all_reduce(batch_center)
            torch_dist.all_reduce(count)
        self.center.mul_(self.center_momentum).add_(
            batch_center / count, alpha=1 - self.center_momentum
        )

    def momentum_update(self, progress: float) -> None:
        self.progress.fill_(progress)
        m = cosine_momentum(self.ema_start, progress)
        ema_update(self.teacher_encoder, self.encoder, m)
        ema_update(self.teacher_head, self.head, m)


# --------------------------------------------------------------------------------------------
# Build from a config
# --------------------------------------------------------------------------------------------


def build_method(cfg: dict) -> SSLMethod:
    """``cfg`` is a full run config (``method``, ``model``, ``augment``)."""
    from .backbones import build_backbone

    method, m, aug_cfg = cfg["method"], dict(cfg.get("model", {})), dict(cfg.get("augment", {}))
    out_size = aug_cfg.get("out_size", 96)
    backbone = build_backbone(m["backbone"], m.get("init", "none"), img_size=out_size)

    if method == "simclr":
        return SimCLR(
            backbone,
            build_augment(aug_cfg),
            m.get("proj_dim", 128),
            m.get("hidden", 2048),
            m.get("temperature", 0.2),
        )
    if method == "byol":
        return BYOL(
            backbone,
            build_augment(aug_cfg),
            m.get("proj_dim", 256),
            m.get("hidden", 4096),
            m.get("ema_start", 0.996),
        )
    if method == "dino":
        aug_cfg.pop("kind", None)
        global_aug = AstroAugment(AstroAugConfig.from_dict(aug_cfg))
        # Local crops: small zoomed-in regions (≈5-40% of the image area), anywhere in it.
        local_cfg = {
            **aug_cfg,
            "out_size": m.get("local_size", out_size // 2),
            "scale": (1.6, 3.2),
            "max_shift": 0.5,
        }
        local_aug = AstroAugment(AstroAugConfig.from_dict(local_cfg))
        return DINO(
            backbone,
            global_aug,
            local_aug,
            m.get("out_dim", 16384),
            m.get("local_crops", 6),
            m.get("ema_start", 0.996),
        )
    if method == "mae":
        raise NotImplementedError("MAE (S4, stretch tier) is not written yet")
    raise KeyError(f"unknown method {method!r}")
