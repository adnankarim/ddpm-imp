from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .schedulers import linear_beta_schedule, precompute_schedules


@dataclass
class DDPMConfig:
	num_timesteps: int = 1000
	beta_start: float = 1e-4
	beta_end: float = 2e-2
	predict_epsilon: bool = True  # standard epsilon prediction


class DDPM:
	def __init__(self, model: nn.Module, image_size: int, device: torch.device, config: Optional[DDPMConfig] = None):
		self.config = config or DDPMConfig()
		self.model = model
		self.image_size = image_size
		self.device = device
		self.betas = linear_beta_schedule(self.config.num_timesteps, self.config.beta_start, self.config.beta_end).to(device)
		self.alphas, self.alphas_cumprod, self.sqrt_alphas_cumprod, self.sqrt_one_minus_alphas_cumprod = precompute_schedules(self.betas)
	
	def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
		"""
		Sample from q(x_t | x_0) = N(sqrt_alpha_bar * x_0, (1 - alpha_bar) I)
		"""
		if noise is None:
			noise = torch.randn_like(x_start)
		sqrt_alpha_bar_t = self.sqrt_alphas_cumprod[t][:, None, None, None]
		sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
		return sqrt_alpha_bar_t * x_start + sqrt_one_minus_alpha_bar_t * noise
	
	def p_losses(self, x_start: torch.Tensor, t: torch.Tensor, noise: Optional[torch.Tensor] = None) -> torch.Tensor:
		"""
		Training loss: predict epsilon from x_t and t, MSE with true noise.
		"""
		if noise is None:
			noise = torch.randn_like(x_start)
		x_noisy = self.q_sample(x_start, t, noise)
		noise_pred = self.model(x_noisy, t)
		return F.mse_loss(noise_pred, noise)
	
	@torch.no_grad()
	def p_sample(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
		"""
		Sample x_{t-1} given x_t using model's noise prediction.
		"""
		betas_t = self.betas[t][:, None, None, None]
		sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alphas_cumprod[t][:, None, None, None]
		sqrt_recip_alphas_t = (1.0 / torch.sqrt(self.alphas[t]))[:, None, None, None]
		
		# predict noise
		eps_theta = self.model(x, t)
		# compute mean (from DDPM derivation)
		model_mean = sqrt_recip_alphas_t * (x - betas_t * eps_theta / sqrt_one_minus_alpha_bar_t)
		
		# Add noise unless t == 0
		variance = self.betas[t][:, None, None, None]
		if (t == 0).all():
			return model_mean
		else:
			return model_mean + torch.sqrt(variance) * torch.randn_like(x)
	
	@torch.no_grad()
	def sample(self, batch_size: int, channels: int = 1, return_all_steps: bool = False) -> torch.Tensor:
		"""
		Run the reverse diffusion process from pure noise.
		If return_all_steps: returns (T+1, B, C, H, W) showing the entire trajectory.
		"""
		x = torch.randn(batch_size, channels, self.image_size, self.image_size, device=self.device)
		if return_all_steps:
			steps = [x.clone()]
		for i in reversed(range(self.config.num_timesteps)):
			t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
			x = self.p_sample(x, t)
			if return_all_steps:
				steps.append(x.clone())
		if return_all_steps:
			return torch.stack(steps, dim=0)
		return x
	
	@torch.no_grad()
	def sample_with_initial_noise(self, batch_size: int, channels: int = 1) -> tuple:
		"""
		Convenience for inference: returns initial_noise, final_images.
		"""
		initial = torch.randn(batch_size, channels, self.image_size, self.image_size, device=self.device)
		x = initial.clone()
		for i in reversed(range(self.config.num_timesteps)):
			t = torch.full((batch_size,), i, device=self.device, dtype=torch.long)
			x = self.p_sample(x, t)
		return initial, x


