import math

import pytest
import torch

from galaxy_atlas.augment.astro import (
    AstroAugConfig,
    AstroAugment,
    GenericAugment,
    asinh_stretch,
    build_augment,
    inverse_asinh_stretch,
    moffat_kernels,
    psf_blur,
)


def galaxy_batch(b=8, size=64):
    """Synthetic galaxies: an elongated, red-cored Gaussian blob plus faint sky."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    blob = torch.exp(-((x / 0.4) ** 2 + (y / 0.15) ** 2))
    img = torch.stack([blob * 0.9, blob * 0.7, blob * 0.5]) + 0.02
    return img.expand(b, -1, -1, -1).clone()


def test_stretch_round_trip():
    flux = torch.linspace(0, 1, 101)
    assert torch.allclose(inverse_asinh_stretch(asinh_stretch(flux, 0.1), 0.1), flux, atol=1e-5)
    assert asinh_stretch(torch.tensor(1.0), 0.1).item() == pytest.approx(1.0)


def test_moffat_kernels_normalised_and_delta_at_zero():
    k = moffat_kernels(torch.tensor([0.0, 1.5, 3.0]), 9)
    assert torch.allclose(k.sum(dim=(1, 2)), torch.ones(3))
    assert k[0, 4, 4] == 1.0
    assert k[2, 4, 4] < k[1, 4, 4]  # wider PSF → lower peak


def test_psf_blur_preserves_flux_and_is_per_image():
    x = torch.zeros(2, 3, 32, 32)
    x[:, :, 16, 16] = 1.0
    out = psf_blur(x, torch.tensor([0.0, 3.0]))
    assert torch.allclose(out.sum(dim=(2, 3)), x.sum(dim=(2, 3)), atol=1e-5)
    assert out[0, 0, 16, 16] == pytest.approx(1.0)
    assert out[1, 0, 16, 16] < 0.5


@pytest.mark.parametrize("kind", ["astro", "generic"])
def test_output_shape_and_range(kind):
    aug = build_augment({"kind": kind, "out_size": 48})
    out = aug(galaxy_batch(), generator=torch.Generator().manual_seed(0))
    assert out.shape == (8, 3, 48, 48)
    assert out.min() >= 0 and out.max() <= 1
    assert torch.isfinite(out).all()


def test_views_differ_per_image_and_call():
    aug = AstroAugment({"out_size": 64})
    x = galaxy_batch()
    g = torch.Generator().manual_seed(1)
    v1, v2 = aug(x, generator=g), aug(x, generator=g)
    assert not torch.allclose(v1, v2)
    assert not torch.allclose(v1[0], v1[1])  # identical inputs, different random draws


def test_seeded_generator_is_deterministic():
    aug = AstroAugment({"out_size": 64})
    x = galaxy_batch()
    a = aug(x, generator=torch.Generator().manual_seed(7))
    b = aug(x, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a, b)


def test_geometry_only_rotation_preserves_colour():
    """Rotations and flips must never alter the galaxy's colour (mean per band)."""
    cfg = AstroAugConfig(out_size=64, psf=False, noise=False, dim=False, scale=(1, 1), max_shift=0)
    x = galaxy_batch()
    out = AstroAugment(cfg)(x, generator=torch.Generator().manual_seed(3))
    # Compare inside the central disc, which every rotation keeps in view.
    y, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
    disc = (xx**2 + y**2) < 0.8
    m_in = x[..., disc].mean(-1)
    m_out = out[..., disc].mean(-1)
    assert torch.allclose(m_in, m_out, atol=0.01)


def test_ninety_degree_rotation_matches_rot90():
    """With the angle pinned to 90°, the affine path should equal torch.rot90."""
    from galaxy_atlas.augment import astro

    x = galaxy_batch(b=1)
    zoom = torch.ones(1)
    orig_rand = torch.rand

    def fake_rand(*shape, **kw):
        return torch.full(shape, 0.25, device=kw.get("device"))  # 0.25 * 2π = 90°

    torch.rand = fake_rand
    try:
        out = astro._affine_with_scale(x, 64, zoom, True, False, 0.0, None)
    finally:
        torch.rand = orig_rand
    ref = torch.rot90(x, k=1, dims=(2, 3))
    ref_alt = torch.rot90(x, k=-1, dims=(2, 3))
    err = min((out - ref).abs().max().item(), (out - ref_alt).abs().max().item())
    assert err < 1e-4


def test_dimming_lowers_brightness_and_snr():
    x = galaxy_batch(b=64)
    bright_cfg = AstroAugConfig(
        out_size=64,
        rotate=False,
        flip=False,
        psf=False,
        dim=False,
        scale=(1, 1),
        max_shift=0,
        sky_sigma=(0.01, 0.01),
        gain=(1000, 1000),
    )
    dim_cfg = AstroAugConfig(
        **{**bright_cfg.to_dict(), "dim": True, "dim_factor": (0.3, 0.3), "dim_shrink": 1.0}
    )
    g = torch.Generator().manual_seed(0)
    bright = AstroAugment(bright_cfg)(x, generator=g)
    dimmed = AstroAugment(dim_cfg)(x, generator=g)
    assert dimmed.mean() < bright.mean()


def test_no_colour_jitter_in_astro_but_present_in_generic():
    """The astronomy pipeline keeps band ratios; the generic one changes them."""
    x = galaxy_batch(b=32) - 0.02  # no sky offset: every pixel has red/blue = 0.9/0.5
    cfg = AstroAugConfig(out_size=64, psf=False, noise=False, dim=False)
    g = torch.Generator().manual_seed(0)
    astro = AstroAugment(cfg)(x, generator=g)
    generic = GenericAugment(out_size=64, crop_area=(1, 1))(x, generator=g)

    def pixel_ratios(t):
        bright = t[:, 2] > 0.05
        return t[:, 0][bright] / t[:, 2][bright]

    assert torch.allclose(pixel_ratios(astro), torch.tensor(1.8), atol=1e-3)
    assert pixel_ratios(generic).std() > 0.05


def test_runs_on_cuda_if_available():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    out = AstroAugment({"out_size": 64})(galaxy_batch().cuda())
    assert out.is_cuda and math.isfinite(out.sum().item())
