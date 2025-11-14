import math
import random
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class GaussianBlobsDataset(Dataset):
	"""
	Synthetic dataset of 2D Gaussian (or mixture-of-Gaussians) blobs rendered as images.
	
	Images are generated procedurally per-sample for determinism and low storage usage.
	Output range: [-1, 1] float tensors of shape (channels, image_size, image_size).
	"""
	def __init__(
		self,
		num_samples: int = 50000,
		image_size: int = 32,
		channels: int = 1,
		mixture_components: int = 1,
		seed: Optional[int] = 42,
	):
		assert channels in (1, 3), "Only 1 or 3 channels are supported."
		assert image_size >= 16 and image_size % 2 == 0, "Use an even image_size >= 16."
		assert mixture_components in (1, 2, 3), "mixture_components must be 1, 2, or 3."
		self.num_samples = num_samples
		self.image_size = image_size
		self.channels = channels
		self.mixture_components = mixture_components
		self._rng = np.random.default_rng(seed if seed is not None else random.randint(0, 1_000_000))
		
		# Precompute pixel coordinate grid normalized to [0, 1]
		coords = np.linspace(0.0, 1.0, image_size, dtype=np.float32)
		self.yy, self.xx = np.meshgrid(coords, coords, indexing="ij")
		self.grid = np.stack([self.yy, self.xx], axis=-1)  # (H, W, 2)
	
	def __len__(self) -> int:
		return self.num_samples
	
	def _sample_gaussian_params(self) -> Tuple[np.ndarray, float]:
		# Center uniformly inside a safe margin
		margin = 0.2
		center_y = self._rng.uniform(margin, 1.0 - margin)
		center_x = self._rng.uniform(margin, 1.0 - margin)
		# Std dev relative to image size (in normalized coordinates)
		std = self._rng.uniform(0.04, 0.18)
		# Amplitude
		amp = self._rng.uniform(0.6, 1.0)
		return np.array([center_y, center_x], dtype=np.float32), std, amp
	
	def _render_gaussian(self, center: np.ndarray, std: float, amp: float) -> np.ndarray:
		# Compute squared distance in normalized coordinates
		diff = self.grid - center[None, None, :]
		dist2 = np.sum(diff * diff, axis=-1)
		gauss = amp * np.exp(-0.5 * dist2 / (std * std))
		return gauss  # (H, W) in [0, amp]
	
	def _render_mixture(self) -> np.ndarray:
		n = self.mixture_components
		image = np.zeros((self.image_size, self.image_size), dtype=np.float32)
		for _ in range(n):
			center, std, amp = self._sample_gaussian_params()
			image += self._render_gaussian(center, std, amp)
		# Normalize to [0, 1]
		image -= image.min()
		if image.max() > 0:
			image /= image.max()
		return image
	
	def __getitem__(self, index: int) -> torch.Tensor:
		if self.mixture_components == 1:
			center, std, amp = self._sample_gaussian_params()
			image = self._render_gaussian(center, std, amp)
			image -= image.min()
			if image.max() > 0:
				image /= image.max()
		else:
			image = self._render_mixture()
		
		if self.channels == 3:
			image = np.stack([image, image, image], axis=0)  # (3, H, W)
		else:
			image = image[None, ...]  # (1, H, W)
		
		# Map [0, 1] -> [-1, 1] for diffusion training
		tensor = torch.from_numpy(image).float() * 2.0 - 1.0
		return tensor


