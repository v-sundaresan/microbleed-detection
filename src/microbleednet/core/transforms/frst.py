import math

import numpy as np
import torch
import torchvision.transforms.functional as F
from scipy.ndimage import binary_erosion, gaussian_filter, gaussian_filter1d

from ...constants import (
    FRST_ALPHA,
    FRST_EDGE_MARGIN,
    FRST_FACTOR_STD,
    FRST_PRE_BLUR_SIGMA,
    FRST_RADII,
    FRST_THROUGH_SLICE_BLUR_MM,
)
from ..datamodels import VoxelSpacing


def apply(
    volume: np.ndarray,
    brain_mask: np.ndarray,
    voxel_sizes: VoxelSpacing,
) -> np.ndarray:
    """
    Apply slice-wise 2D FRST to one volume.

    Each axial slice is blurred in-plane and then votes on its own. Voxels within
    ``FRST_EDGE_MARGIN`` voxels of the brain boundary do not vote, because the
    step between the brain and the zero background would otherwise add a rim of
    votes inside the brain. The voting maps are scaled once per volume, and the
    finished map is blurred across slices with a sigma given in millimetres,
    which the slice spacing in ``voxel_sizes`` converts to slices.

    ``volume`` and ``brain_mask`` have shape ``(H, W, D)``, and so does the output.
    """
    blurred = gaussian_filter(
        np.asarray(volume, dtype=np.float32),
        (FRST_PRE_BLUR_SIGMA, FRST_PRE_BLUR_SIGMA, 0),
        mode="nearest",
    )
    interior = binary_erosion(
        np.asarray(brain_mask) > 0,
        structure=np.ones((3, 3, 1), dtype=bool),
        iterations=FRST_EDGE_MARGIN,
    )

    volume_tensor = torch.from_numpy(blurred).float()
    height, width, _ = volume_tensor.shape
    slices = volume_tensor.permute(2, 0, 1)
    slice_count = slices.shape[0]

    grad_y, grad_x = torch.gradient(slices, dim=(1, 2))
    g_norm = torch.sqrt(grad_x**2 + grad_y**2)

    significant = (g_norm > 0) & torch.from_numpy(interior).permute(2, 0, 1)
    grad_x_significant = grad_x[significant]
    grad_y_significant = grad_y[significant]
    g_norm_significant = g_norm[significant]

    coords = torch.nonzero(significant)
    nn = coords[:, 0]
    yy = coords[:, 1]
    xx = coords[:, 2]

    offset = int(math.ceil(max(FRST_RADII)))
    out_height = height + 2 * offset
    out_width = width + 2 * offset

    output = torch.zeros(
        (slice_count, out_height, out_width), dtype=volume_tensor.dtype
    )

    for radius in FRST_RADII:
        orientation = torch.zeros(
            (slice_count, out_height, out_width), dtype=volume_tensor.dtype
        )
        magnitude = torch.zeros(
            (slice_count, out_height, out_width), dtype=volume_tensor.dtype
        )
        gp_y = torch.round((grad_y_significant / g_norm_significant) * radius).long()
        gp_x = torch.round((grad_x_significant / g_norm_significant) * radius).long()

        pos_y = yy + gp_y + offset
        pos_x = xx + gp_x + offset

        idx_bright = nn * (out_height * out_width) + pos_y * out_width + pos_x
        orientation.view(-1).scatter_add_(
            0, idx_bright, torch.ones_like(idx_bright, dtype=volume_tensor.dtype)
        )
        magnitude.view(-1).scatter_add_(0, idx_bright, g_norm_significant)

        orientation = torch.abs(orientation)
        orientation = normalize_by_maximum(orientation)

        magnitude = torch.abs(magnitude)
        magnitude = normalize_by_maximum(magnitude)

        response = (orientation**FRST_ALPHA) * magnitude

        sigma = radius * FRST_FACTOR_STD
        rad_int = int(4.0 * sigma + 0.5)
        kernel_size = 2 * rad_int + 1

        response = response.unsqueeze(1)
        response = F.gaussian_blur(
            response, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma]
        )
        output += response.squeeze(1)

    output = output / len(FRST_RADII)

    output = output[:, offset:-offset, offset:-offset]

    result = output.permute(1, 2, 0).numpy()
    return gaussian_filter1d(
        result,
        FRST_THROUGH_SLICE_BLUR_MM / voxel_sizes[2],
        axis=2,
        mode="nearest",
    )


def normalize_by_maximum(tensor: torch.Tensor) -> torch.Tensor:
    """Scale a voting map by its maximum over the whole volume."""
    maximum = tensor.amax()

    # Divide only when the maximum is > 0 to avoid division by zero
    return torch.where(maximum > 0, tensor / maximum, tensor)
