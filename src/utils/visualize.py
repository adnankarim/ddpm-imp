import os
from typing import Optional

import torch
from torchvision.utils import save_image, make_grid


def to_image_space(x: torch.Tensor) -> torch.Tensor:
	"""
	Map from [-1, 1] to [0, 1] for saving.
	"""
	return (x.clamp(-1.0, 1.0) + 1.0) * 0.5


def save_image_grid(
	tensor: torch.Tensor,
	path: str,
	nrow: int = 8,
	normalize: bool = False,
):
	"""
	Save a grid image from a batch tensor (B, C, H, W).
	"""
	os.makedirs(os.path.dirname(path), exist_ok=True)
	img = to_image_space(tensor)
	grid = make_grid(img, nrow=nrow, normalize=normalize)
	save_image(grid, path)


