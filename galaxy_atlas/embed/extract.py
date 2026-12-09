"""Frozen-encoder embeddings for every galaxy, written resumably to disk.

Layout: ``<data root>/embeddings/<encoder>/<dataset>_<size>/`` with

- ``embeddings.npy`` — ``(N, D)`` float16 in dataset row order (half the disk of float32, and
  plenty of precision for cosine similarity);
- ``meta.json`` — encoder, dataset, dimension, and how many rows are done.

Extraction runs in blocks and records progress after each, so a dropped Colab session resumes
from the last finished block.

Encoders available now (custom SSL checkpoints are added in Phase 4):

- ``dinov2_vits14`` / ``dinov2_vitb14`` — the general-purpose baseline (CLS token, 224 px,
  ImageNet normalisation), loaded from torch.hub; needs Internet on Kaggle.
- ``zoobot_convnext_nano`` — supervised on Galaxy Zoo votes, the astronomy reference. It has
  *seen GZ labels*, so its probe numbers are an upper-bound reference, not a fair competitor.
- ``random_resnet50`` — untrained network: the floor every real encoder must clear, and a
  sanity check that an SSL run learned anything.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from ..paths import data_root

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Encoder:
    name: str
    module: torch.nn.Module
    input_size: int
    mean: tuple[float, float, float] | None = IMAGENET_MEAN
    std: tuple[float, float, float] | None = IMAGENET_STD

    def preprocess(self, images_uint8: torch.Tensor) -> torch.Tensor:
        x = images_uint8.float() / 255.0
        if x.shape[-1] != self.input_size:
            x = F.interpolate(
                x, size=(self.input_size,) * 2, mode="bicubic", antialias=True, align_corners=False
            ).clamp(0, 1)
        if self.mean is not None:
            mean = torch.tensor(self.mean, device=x.device).view(1, 3, 1, 1)
            std = torch.tensor(self.std, device=x.device).view(1, 3, 1, 1)
            x = (x - mean) / std
        return x

    @torch.no_grad()
    def __call__(self, images_uint8: torch.Tensor) -> torch.Tensor:
        return self.module(self.preprocess(images_uint8))


def _dinov2(variant: str) -> Encoder:
    module = torch.hub.load("facebookresearch/dinov2", variant)
    return Encoder(variant, module, input_size=224)


def _zoobot() -> Encoder:
    import timm  # pip install 'galaxy-atlas[train]'

    # Zoobot encoders take 0-1 pixel values without ImageNet normalisation. Verify the expected
    # input size against the model card on the first run and update here if it differs.
    module = timm.create_model(
        "hf_hub:mwalmsley/zoobot-encoder-convnext_nano", pretrained=True, num_classes=0
    )
    return Encoder("zoobot_convnext_nano", module, input_size=224, mean=None, std=None)


def _random_resnet50() -> Encoder:
    import torchvision

    torch.manual_seed(0)
    module = torchvision.models.resnet50(weights=None)
    module.fc = torch.nn.Identity()
    return Encoder("random_resnet50", module, input_size=128)


ENCODERS: dict[str, Callable[[], Encoder]] = {
    "dinov2_vits14": lambda: _dinov2("dinov2_vits14"),
    "dinov2_vitb14": lambda: _dinov2("dinov2_vitb14"),
    "zoobot_convnext_nano": _zoobot,
    "random_resnet50": _random_resnet50,
}


def trained_encoder(name: str) -> Encoder:
    """An encoder trained by ``galaxy-atlas train``: ``runs/<name>/encoder.pt`` locally, else
    downloaded from the Hugging Face Hub."""
    from .. import hub
    from ..models.backbones import build_backbone

    path = data_root() / "runs" / name / "encoder.pt"
    if not path.exists():
        repo = hub.default_repo()
        found = hub.pull_file(repo, f"{name}/encoder.pt") if repo else None
        if found is None:
            raise KeyError(
                f"unknown encoder {name!r}: not built in ({sorted(ENCODERS)}), no {path}, "
                f"and not on the Hub repo {repo!r}"
            )
        path = found
    ck = torch.load(path, map_location="cpu", weights_only=False)
    backbone = build_backbone(ck["backbone"], "none", img_size=ck["img_size"])
    backbone.load_state_dict(ck["state_dict"])
    # The backbone normalises internally, so the extractor passes plain [0, 1] images.
    return Encoder(name, backbone, input_size=ck["img_size"], mean=None, std=None)


def build_encoder(name: str) -> Encoder:
    if name in ENCODERS:
        return ENCODERS[name]()
    return trained_encoder(name)


def embedding_dir(encoder: str, dataset: str, size: int) -> Path:
    return data_root() / "embeddings" / encoder / f"{dataset}_{size}"


@torch.no_grad()
def extract(
    encoder: Encoder,
    dataset: Dataset,
    out_dir: str | Path,
    batch_size: int = 256,
    num_workers: int = 2,
    block: int = 8192,
    device: str | None = None,
    amp: bool = True,
) -> np.ndarray:
    """Embed every item of ``dataset`` (which yields ``(image, target, row_index)``)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path, emb_path = out_dir / "meta.json", out_dir / "embeddings.npy"
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    encoder.module.eval().to(dev)
    # Both Kaggle T4s: inference needs no DDP, DataParallel splits each batch across GPUs.
    net = encoder.module
    if dev.type == "cuda" and torch.cuda.device_count() > 1:
        net = torch.nn.DataParallel(encoder.module)
    n = len(dataset)

    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    done = (
        meta.get("rows_done", 0)
        if meta.get("encoder") == encoder.name and meta.get("n") == n
        else 0
    )
    if done == 0:
        probe = encoder(dataset[0][0][None].to(dev))
        dim = probe.shape[1]
        emb = np.lib.format.open_memmap(emb_path, mode="w+", dtype=np.float16, shape=(n, dim))
        meta = {"encoder": encoder.name, "n": n, "dim": dim, "rows_done": 0}
    else:
        emb = np.load(emb_path, mmap_mode="r+")
    if done >= n:
        return np.load(emb_path, mmap_mode="r")

    use_amp = amp and dev.type == "cuda"
    with tqdm(total=n, initial=done, desc=f"embed {encoder.name}", mininterval=30) as bar:
        for start in range(done, n, block):
            stop = min(n, start + block)
            loader = DataLoader(
                Subset(dataset, range(start, stop)),
                batch_size=batch_size,
                num_workers=num_workers,
                pin_memory=dev.type == "cuda",
            )
            pos = start
            for images, _, _ in loader:
                with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
                    z = net(encoder.preprocess(images.to(dev, non_blocking=True)))
                emb[pos : pos + len(z)] = z.float().cpu().numpy().astype(np.float16)
                pos += len(z)
                bar.update(len(z))
            emb.flush()
            meta["rows_done"] = stop
            meta_path.write_text(json.dumps(meta))
    return np.load(emb_path, mmap_mode="r")


def load_embeddings(encoder: str, dataset: str, size: int) -> np.ndarray:
    d = embedding_dir(encoder, dataset, size)
    meta = json.loads((d / "meta.json").read_text())
    if meta["rows_done"] < meta["n"]:
        raise RuntimeError(f"embeddings in {d} are incomplete ({meta['rows_done']}/{meta['n']})")
    return np.load(d / "embeddings.npy").astype(np.float32)
