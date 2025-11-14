from typing import Tuple
import torch
import torch.nn.functional as F


def _rbf_kernel(x: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
	"""
	Compute RBF kernel matrix between rows of x and y.
	x: (N, D), y: (M, D)
	"""
	x_norm = (x ** 2).sum(dim=1).unsqueeze(1)  # (N, 1)
	y_norm = (y ** 2).sum(dim=1).unsqueeze(0)  # (1, M)
	dist = x_norm + y_norm - 2.0 * x @ y.t()
	k = torch.exp(-dist / (2.0 * sigma * sigma))
	return k


def mmd_rbf(x: torch.Tensor, y: torch.Tensor, sigma: float = 1.0, unbiased: bool = True) -> torch.Tensor:
	"""
	Maximum Mean Discrepancy (RBF kernel) between two sets.
	x: (N, D) real
	y: (M, D) generated
	"""
	k_xx = _rbf_kernel(x, x, sigma)
	k_yy = _rbf_kernel(y, y, sigma)
	k_xy = _rbf_kernel(x, y, sigma)
	N = x.size(0)
	M = y.size(0)
	if unbiased:
		# subtract diagonals
		sum_xx = (k_xx.sum() - k_xx.diag().sum()) / (N * (N - 1))
		sum_yy = (k_yy.sum() - k_yy.diag().sum()) / (M * (M - 1))
	else:
		sum_xx = k_xx.mean()
		sum_yy = k_yy.mean()
	sum_xy = k_xy.mean()
	return sum_xx + sum_yy - 2.0 * sum_xy


def per_image_stats(images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
	"""
	Return mean and std per image (B,) from images (B, C, H, W) assumed in [-1, 1].
	Computed in image space [0, 1] for interpretability.
	"""
	img = (images.clamp(-1.0, 1.0) + 1.0) * 0.5
	B = img.size(0)
	flat = img.view(B, -1)
	return flat.mean(dim=1), flat.std(dim=1)


