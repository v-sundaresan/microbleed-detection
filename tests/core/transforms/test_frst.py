import numpy as np
import pytest
import torch
from scipy.ndimage import binary_erosion, gaussian_filter

from microbleednet.core.transforms import frst
from tests.support_core import voxels

SPACING = (1.0, 1.0, 1.0)


def disc_stack(
    shape: tuple[int, int, int] = (31, 31, 5), radius: float = 8, slices=slice(None)
) -> np.ndarray:
    """A bright disc (or cylinder) centred in the middle of a zero background."""
    x, y = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    center = (shape[0] // 2, shape[1] // 2)
    disc = ((x - center[0]) ** 2 + (y - center[1]) ** 2 <= radius**2).astype(np.float32)
    volume = np.zeros(shape, dtype=np.float32)
    volume[:, :, slices] = disc[:, :, None]
    return volume


def test_normalize_by_maximum_scales_by_the_largest_value_of_the_volume() -> None:
    tensor = torch.tensor([[[1.0, 4.0]], [[2.0, 0.0]]])

    result = frst.normalize_by_maximum(tensor)

    torch.testing.assert_close(result, tensor / 4)


def test_normalize_by_maximum_keeps_an_all_zero_map() -> None:
    tensor = torch.zeros((2, 3, 3))

    torch.testing.assert_close(frst.normalize_by_maximum(tensor), tensor)


def test_apply_processes_non_degenerate_volume() -> None:
    volume = voxels((9, 9, 3), (slice(2, 7), slice(2, 7)), dtype=np.float32)
    volume[4, 4, :] = 2.0

    result = frst.apply(volume, np.ones(volume.shape), SPACING)

    assert result.shape == (9, 9, 3)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert np.max(result) > 0


def test_apply_gives_a_zero_response_without_gradients() -> None:
    volume = np.ones((9, 9, 3), dtype=np.float32)

    result = frst.apply(volume, np.ones(volume.shape), SPACING)

    assert not result.any()


def test_apply_blurs_the_volume_in_plane_before_voting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    volume = np.random.default_rng(0).random((24, 24, 3)).astype(np.float32)
    brain = np.ones(volume.shape)
    blurred = gaussian_filter(
        volume, (frst.FRST_PRE_BLUR_SIGMA, frst.FRST_PRE_BLUR_SIGMA, 0), mode="nearest"
    )

    actual = frst.apply(volume, brain, SPACING)

    monkeypatch.setattr(frst, "FRST_PRE_BLUR_SIGMA", 0)
    np.testing.assert_allclose(actual, frst.apply(blurred, brain, SPACING), atol=1e-6)
    assert not np.allclose(actual, frst.apply(volume, brain, SPACING))


def test_apply_ignores_gradients_at_the_brain_boundary() -> None:
    # A dim "brain" disc with a lesion-like blob; the blob sets the scale, so the
    # rim of edge votes inside the brain is small but measurable.
    volume = disc_stack(shape=(41, 41, 5), radius=14) * 0.3
    volume[19:22, 19:22, :] += 0.4
    brain = volume > 0
    rim = brain & ~binary_erosion(
        brain, structure=np.ones((3, 3, 1), dtype=bool), iterations=4
    )

    # The disc is far from the image border, so only the brain mask changes
    # which gradients vote.
    inside_the_brain = frst.apply(volume, brain, SPACING)
    everywhere = frst.apply(volume, np.ones(volume.shape), SPACING)

    assert everywhere[rim].max() > 0.02
    assert inside_the_brain[rim].max() < everywhere[rim].max() / 10


def test_apply_blurs_the_response_across_slices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    volume = disc_stack(slices=slice(2, 3))
    brain = np.ones(volume.shape)

    blurred = frst.apply(volume, brain, SPACING)
    monkeypatch.setattr(frst, "FRST_THROUGH_SLICE_BLUR_MM", 1e-6)
    sharp = frst.apply(volume, brain, SPACING)

    assert not sharp[:, :, 1].any()
    assert blurred[:, :, 1].max() > 0


def test_apply_converts_the_blur_across_slices_with_the_slice_spacing() -> None:
    volume = disc_stack(slices=slice(2, 3))
    brain = np.ones(volume.shape)

    thin = frst.apply(volume, brain, (1.0, 1.0, 1.0))
    thick = frst.apply(volume, brain, (1.0, 1.0, 4.0))

    assert 0 < thick[:, :, 1].max() < thin[:, :, 1].max()
