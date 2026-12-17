"""Medical 3D augmentation adapted from 0914_model/augment.py."""

import random

import torch
import torch.nn.functional as F


def _rand_uniform(low, high):
    return float(torch.empty(1).uniform_(low, high).item())


def _per_volume_minmax_gamma(x, gamma):
    lo, hi = x.min(), x.max()
    if float(hi - lo) < 1e-6:
        return x
    y = ((x - lo) / (hi - lo)).clamp(0, 1).pow(gamma)
    return y * (hi - lo) + lo


def _bias_field(x):
    _, depth, height, width = x.shape
    coarse = torch.randn(1, 1, 4, 4, 4, dtype=x.dtype, device=x.device) * 0.08
    field = F.interpolate(coarse, size=(depth, height, width), mode="trilinear", align_corners=False)[0, 0]
    return x * torch.exp(field).unsqueeze(0)


def _blur3d(x):
    min_dim = min(x.shape[-3:])
    kernels = [size for size in (3, 5) if size <= min_dim]
    if not kernels:
        return x
    kernel = random.choice(kernels)
    return F.avg_pool3d(x.unsqueeze(0), kernel, stride=1, padding=kernel // 2).squeeze(0)


def _random_resolution_down(x):
    _, depth, height, width = x.shape
    factor = _rand_uniform(0.65, 0.9)
    small = (max(4, round(depth * factor)), max(16, round(height * factor)), max(16, round(width * factor)))
    y = F.interpolate(x.unsqueeze(0), size=small, mode="trilinear", align_corners=False)
    y = F.interpolate(y, size=(depth, height, width), mode="trilinear", align_corners=False)
    return y.squeeze(0)


def _mild_affine(x, foreground):
    theta = torch.eye(3, 4, dtype=x.dtype, device=x.device)
    angle = _rand_uniform(-7.0, 7.0) * 3.141592653589793 / 180.0
    scale = _rand_uniform(0.94, 1.06)
    cos_a = torch.cos(torch.tensor(angle, dtype=x.dtype, device=x.device)) * scale
    sin_a = torch.sin(torch.tensor(angle, dtype=x.dtype, device=x.device)) * scale
    theta[1, 1], theta[1, 2] = cos_a, -sin_a
    theta[2, 1], theta[2, 2] = sin_a, cos_a
    theta[0, 3] = _rand_uniform(-0.05, 0.05)
    theta[1, 3] = _rand_uniform(-0.06, 0.06)
    theta[2, 3] = _rand_uniform(-0.06, 0.06)
    grid = F.affine_grid(theta.unsqueeze(0), size=(1, *x.shape), align_corners=False)
    image = F.grid_sample(x.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(0)
    mask = F.grid_sample(foreground.float().unsqueeze(0), grid, mode="nearest",
                         padding_mode="zeros", align_corners=False).squeeze(0) > 0.5
    return image, mask


class Medical3DAugment:
    """Match the reference medical augmentation, preserving zero background."""

    def __init__(self, probability=0.5):
        self.probability = probability

    def __call__(self, image, foreground=None):
        foreground = image.ne(0) if foreground is None else foreground.bool()

        def restore(value):
            return value.masked_fill(~foreground, 0.0)

        p = self.probability
        if random.random() < p:
            image = restore(image * _rand_uniform(0.85, 1.18) + _rand_uniform(-0.12, 0.12))
        if random.random() < p:
            image = restore(_per_volume_minmax_gamma(image, _rand_uniform(0.75, 1.45)))
        if random.random() < p:
            image = restore(_bias_field(image))
        if random.random() < p:
            sigma = _rand_uniform(0.01, 0.06)
            if random.random() < 0.5:
                image = image + torch.randn_like(image) * sigma
            else:
                image = torch.sqrt((image + torch.randn_like(image) * sigma).pow(2)
                                   + (torch.randn_like(image) * sigma).pow(2))
            image = restore(image)
        if random.random() < p * 0.6:
            image = restore(_blur3d(image))
        if random.random() < p * 0.5:
            image = restore(_random_resolution_down(image))
        if random.random() < p:
            image = restore(image * _rand_uniform(0.85, 1.15) + _rand_uniform(-0.1, 0.1))
        if random.random() < p:
            image, foreground = _mild_affine(image, foreground)
            image = image.masked_fill(~foreground, 0.0)
        return image
