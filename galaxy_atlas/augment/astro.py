"""Astronomy-aware augmentations for self-supervised learning on galaxy images.

The idea: two views of a galaxy should differ in ways that do *not* change what kind of
galaxy it is. For galaxies that means:

- **orientation** — a galaxy has no "up", so any rotation and flip is fair game;
- **observing conditions** — atmospheric seeing (PSF blur) and sky / photon noise;
- **distance** — a more distant twin looks dimmer (surface-brightness dimming ∝ (1+z)^-4),
  smaller, and so relatively noisier.

What it must *not* do is colour jitter or grayscale, the default in SimCLR for natural photos:
a galaxy's colour encodes its stellar population (red ellipticals vs. blue star-forming
spirals), so changing it would teach the encoder to ignore real physics.

Images arrive as display-stretched RGB in [0, 1] (Legacy Survey JPEG cutouts). Blur, noise
and dimming are physical in *linear flux*, so the pipeline undoes an approximate asinh
stretch, applies them, and stretches back. The stretch parameter is an approximation of the
survey's display mapping, not an exact inverse; it only has to make faint outskirts and bright
cores respond roughly as real flux would.

All functions are batched (``B, C, H, W``) and run on whichever device the batch is on, with a
different random draw per image.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

# --------------------------------------------------------------------------------------------
# Stretch
# --------------------------------------------------------------------------------------------


def asinh_stretch(flux: torch.Tensor, beta: float) -> torch.Tensor:
    """Linear flux (≈[0, 1]) to display values in [0, 1]; ``beta`` sets where it turns log-like."""
    return torch.asinh(flux / beta) / math.asinh(1.0 / beta)


def inverse_asinh_stretch(display: torch.Tensor, beta: float) -> torch.Tensor:
    return beta * torch.sinh(display * math.asinh(1.0 / beta))


# --------------------------------------------------------------------------------------------
# Geometry: rotation, flip, scale, translation, resize — one grid_sample per batch
# --------------------------------------------------------------------------------------------


def random_affine(
    x: torch.Tensor,
    out_size: int,
    rotate: bool = True,
    flip: bool = True,
    scale: tuple[float, float] = (1.0, 1.0),
    max_shift: float = 0.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Per-image random rotation/flip/zoom/shift, resampled straight to ``out_size``.

    ``scale > 1`` zooms in (the galaxy looks larger); ``max_shift`` is a fraction of the image
    half-width. Reflection padding avoids black corners that a network could learn to exploit.
    """
    zoom = torch.empty(x.shape[0], device=x.device).uniform_(*scale, generator=generator)
    return _affine_with_scale(x.float(), out_size, zoom, rotate, flip, max_shift, generator)


# --------------------------------------------------------------------------------------------
# Photometric effects in linear flux
# --------------------------------------------------------------------------------------------


def moffat_kernels(fwhm: torch.Tensor, size: int, beta: float = 3.5) -> torch.Tensor:
    """One normalised Moffat PSF kernel per entry of ``fwhm`` (pixels) → ``(B, size, size)``.

    Moffat profiles have broader wings than Gaussians and match ground-based seeing better.
    A FWHM of 0 gives a delta function (no blur).
    """
    r = torch.arange(size, device=fwhm.device, dtype=torch.float32) - (size - 1) / 2
    rr = (r[None, :] ** 2 + r[:, None] ** 2)[None]  # (1, size, size)
    alpha = fwhm.float().clamp_min(1e-3) / (2 * math.sqrt(2 ** (1 / beta) - 1))
    k = (1 + rr / alpha[:, None, None] ** 2) ** (-beta)
    k = k / k.sum(dim=(1, 2), keepdim=True)
    delta = torch.zeros_like(k)
    delta[:, size // 2, size // 2] = 1.0
    return torch.where((fwhm < 0.05)[:, None, None], delta, k)


def psf_blur(flux: torch.Tensor, fwhm: torch.Tensor, kernel_size: int = 9) -> torch.Tensor:
    """Blur every image with its own PSF using one grouped convolution."""
    b, c, h, w = flux.shape
    k = moffat_kernels(fwhm, kernel_size).to(flux.dtype)  # (B, k, k)
    weight = k.repeat_interleave(c, dim=0)[:, None]  # (B*C, 1, k, k), same PSF in every band
    pad = kernel_size // 2
    out = F.conv2d(
        F.pad(flux.reshape(1, b * c, h, w), (pad,) * 4, mode="reflect"), weight, groups=b * c
    )
    return out.reshape(b, c, h, w)


def add_noise(
    flux: torch.Tensor,
    sky_sigma: torch.Tensor,
    gain: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Gaussian sky noise plus Poisson-like source noise (variance ∝ flux / gain), per image."""
    shape = (-1, 1, 1, 1)
    eps1 = torch.randn(flux.shape, device=flux.device, dtype=flux.dtype, generator=generator)
    eps2 = torch.randn(flux.shape, device=flux.device, dtype=flux.dtype, generator=generator)
    poisson_sd = torch.sqrt(flux.clamp_min(0) / gain.view(shape))
    return flux + sky_sigma.view(shape) * eps1 + poisson_sd * eps2


# --------------------------------------------------------------------------------------------
# The augmentation pipeline
# --------------------------------------------------------------------------------------------


@dataclass
class AstroAugConfig:
    out_size: int = 96
    rotate: bool = True
    flip: bool = True
    scale: tuple[float, float] = (0.9, 1.1)  # zoom jitter (>1 = larger)
    max_shift: float = 0.05  # fraction of half-width; galaxies are centred, keep it small
    psf: bool = True
    psf_fwhm: tuple[float, float] = (0.0, 2.5)  # pixels, at the output resolution
    noise: bool = True
    sky_sigma: tuple[float, float] = (0.0, 0.03)  # in linear flux units
    gain: tuple[float, float] = (200.0, 2000.0)  # larger = less source noise
    dim: bool = True
    dim_factor: tuple[float, float] = (0.35, 1.0)  # multiplies flux: a farther twin
    dim_shrink: float = 0.8  # when dimmed fully, also shrink to this size
    stretch_beta: float = 0.1

    @classmethod
    def from_dict(cls, d: dict | None) -> AstroAugConfig:
        d = dict(d or {})
        for k in ("scale", "psf_fwhm", "sky_sigma", "gain", "dim_factor"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


class AstroAugment(torch.nn.Module):
    """Callable on a batch ``(B, C, H, W)`` in [0, 1]; returns ``(B, C, out, out)`` in [0, 1].

    Order: geometry → linearise → dim → PSF → noise → re-stretch → clamp. Dimming happens
    before noise, so a dimmed galaxy ends up with a lower signal-to-noise, as a farther one
    would. Call it twice on the same batch to get the two views SimCLR/BYOL need.
    """

    def __init__(self, cfg: AstroAugConfig | dict | None = None):
        super().__init__()
        self.cfg = cfg if isinstance(cfg, AstroAugConfig) else AstroAugConfig.from_dict(cfg)

    def _uniform(self, b, lo_hi, device, generator):
        lo, hi = lo_hi
        return torch.empty(b, device=device).uniform_(lo, hi, generator=generator)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        c = self.cfg
        b, dev = x.shape[0], x.device
        x = x.float()

        dim = self._uniform(b, c.dim_factor, dev, generator) if c.dim else torch.ones(b, device=dev)

        # Geometry. A dimmed (farther) galaxy also shrinks, by up to ``dim_shrink`` at the
        # faintest end of the range, combined with the ordinary zoom jitter.
        lo_dim = c.dim_factor[0]
        frac = (
            ((1 - dim) / max(1e-6, 1 - lo_dim)).clamp(0, 1) if c.dim else torch.zeros(b, device=dev)
        )
        shrink = 1 - frac * (1 - c.dim_shrink)
        zoom = self._uniform(b, c.scale, dev, generator) * shrink
        x = _affine_with_scale(x, c.out_size, zoom, c.rotate, c.flip, c.max_shift, generator)

        if not (c.psf or c.noise or c.dim):
            return x.clamp(0, 1)

        flux = inverse_asinh_stretch(x, c.stretch_beta)
        if c.dim:
            flux = flux * dim.view(-1, 1, 1, 1)
        if c.psf:
            flux = psf_blur(flux, self._uniform(b, c.psf_fwhm, dev, generator))
        if c.noise:
            flux = add_noise(
                flux,
                self._uniform(b, c.sky_sigma, dev, generator),
                self._uniform(b, c.gain, dev, generator),
                generator,
            )
        return asinh_stretch(flux, c.stretch_beta).clamp(0, 1)


def _affine_with_scale(x, out_size, zoom, rotate, flip, max_shift, generator):
    """Random rotation/flip/shift with a per-image ``zoom`` tensor; ``max_shift`` may be a
    float or a ``(B, 1)`` tensor of per-image limits."""
    b, dev = x.shape[0], x.device
    kw = {"generator": generator, "device": dev}
    angle = torch.rand(b, **kw) * 2 * math.pi if rotate else torch.zeros(b, device=dev)
    sx = torch.ones(b, device=dev)
    if flip:
        sx = torch.where(torch.rand(b, **kw) < 0.5, -sx, sx)
    shift = (torch.rand(b, 2, **kw) * 2 - 1) * max_shift
    cos, sin = torch.cos(angle) / zoom, torch.sin(angle) / zoom
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 1] = cos * sx, -sin
    theta[:, 1, 0], theta[:, 1, 1] = sin * sx, cos
    theta[:, :, 2] = shift
    grid = F.affine_grid(theta, (b, x.shape[1], out_size, out_size), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


# --------------------------------------------------------------------------------------------
# The generic (natural-image) baseline, for ablation A1
# --------------------------------------------------------------------------------------------


class GenericAugment(torch.nn.Module):
    """SimCLR's standard recipe: random resized crop, flip, colour jitter, grayscale.

    This is the control in the ablation: it shows what happens when augmentations built for
    everyday photos are applied to galaxies.
    """

    def __init__(
        self,
        out_size: int = 96,
        crop_area: tuple[float, float] = (0.2, 1.0),
        jitter: float = 0.4,
        p_gray: float = 0.2,
    ):
        super().__init__()
        self.out_size, self.crop_area, self.jitter, self.p_gray = (
            out_size,
            crop_area,
            jitter,
            p_gray,
        )

    @torch.no_grad()
    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        b, dev = x.shape[0], x.device
        kw = {"generator": generator, "device": dev}
        area = torch.empty(b, device=dev).uniform_(*self.crop_area, generator=generator)
        zoom = 1 / area.sqrt()
        max_shift = (1 - 1 / zoom).unsqueeze(1)  # keep each crop inside the image
        x = _affine_with_scale(x.float(), self.out_size, zoom, False, True, max_shift, generator)

        j = self.jitter
        bright = 1 + (torch.rand(b, 1, 1, 1, **kw) * 2 - 1) * j
        contrast = 1 + (torch.rand(b, 1, 1, 1, **kw) * 2 - 1) * j
        sat = 1 + (torch.rand(b, 1, 1, 1, **kw) * 2 - 1) * j
        x = x * bright
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - mean) * contrast + mean
        gray = x.mean(dim=1, keepdim=True)
        x = (x - gray) * sat + gray
        to_gray = torch.rand(b, 1, 1, 1, **kw) < self.p_gray
        x = torch.where(to_gray, x.mean(dim=1, keepdim=True).expand_as(x), x)
        return x.clamp(0, 1)


def build_augment(cfg: dict) -> torch.nn.Module:
    """``{"kind": "astro" | "generic", ...}`` → an augmentation module."""
    cfg = dict(cfg)
    kind = cfg.pop("kind", "astro")
    if kind == "astro":
        return AstroAugment(AstroAugConfig.from_dict(cfg))
    if kind == "generic":
        return GenericAugment(**cfg)
    raise ValueError(f"unknown augmentation kind {kind!r}")
