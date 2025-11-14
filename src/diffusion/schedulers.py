from typing import Tuple
import torch


def linear_beta_schedule(num_timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2) -> torch.Tensor:
	"""
	Linear schedule from small to larger noise over time.
	Returns betas shape: (num_timesteps,)
	"""
	return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)


def precompute_schedules(betas: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
	"""
	Compute alphas and cumulative products used throughout DDPM.
	Returns (alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod)
	"""
	alphas = 1.0 - betas
	alphas_cumprod = torch.cumprod(alphas, dim=0)
	sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
	sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
	return alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod


