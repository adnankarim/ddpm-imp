from typing import Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_time_embedding(timesteps: torch.Tensor, embedding_dim: int) -> torch.Tensor:
	"""
	Create sinusoidal timestep embeddings like in transformer positional encodings.
	timesteps: (batch,) integer timesteps
	return: (batch, embedding_dim)
	"""
	device = timesteps.device
	half_dim = embedding_dim // 2
	freqs = torch.exp(
		-math.log(10000) * torch.arange(start=0, end=half_dim, dtype=torch.float32, device=device) / (half_dim - 1)
	)
	args = timesteps.float()[:, None] * freqs[None, :]
	emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
	if embedding_dim % 2 == 1:
		emb = F.pad(emb, (0, 1), mode="constant")
	return emb


class ResidualBlock(nn.Module):
	def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.0):
		super().__init__()
		self.norm1 = nn.GroupNorm(num_groups=8, num_channels=in_channels)
		self.act1 = nn.SiLU()
		self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
		
		self.time_mlp = nn.Sequential(
			nn.SiLU(),
			nn.Linear(time_emb_dim, out_channels),
		)
		
		self.norm2 = nn.GroupNorm(num_groups=8, num_channels=out_channels)
		self.act2 = nn.SiLU()
		self.dropout = nn.Dropout(dropout)
		self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
		
		self.skip = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
	
	def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
		h = self.conv1(self.act1(self.norm1(x)))
		time_out = self.time_mlp(t_emb)[:, :, None, None]
		h = h + time_out
		h = self.conv2(self.dropout(self.act2(self.norm2(h))))
		return h + self.skip(x)


class DownBlock(nn.Module):
	def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.0):
		super().__init__()
		self.res1 = ResidualBlock(in_channels, out_channels, time_emb_dim, dropout)
		self.res2 = ResidualBlock(out_channels, out_channels, time_emb_dim, dropout)
		self.down = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
	
	def forward(self, x: torch.Tensor, t_emb: torch.Tensor):
		x = self.res1(x, t_emb)
		skip1 = x
		x = self.res2(x, t_emb)
		skip2 = x
		down = self.down(x)
		return down, (skip1, skip2)


class UpBlock(nn.Module):
	def __init__(self, in_channels: int, out_channels: int, time_emb_dim: int, dropout: float = 0.0):
		super().__init__()
		self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
		self.res1 = ResidualBlock(out_channels * 2, out_channels, time_emb_dim, dropout)
		self.res2 = ResidualBlock(out_channels * 2, out_channels, time_emb_dim, dropout)
	
	def forward(self, x: torch.Tensor, skip: tuple, t_emb: torch.Tensor):
		x = self.up(x)
		x = torch.cat([x, skip[1]], dim=1)
		x = self.res1(x, t_emb)
		x = torch.cat([x, skip[0]], dim=1)
		x = self.res2(x, t_emb)
		return x


class UNet(nn.Module):
	def __init__(
		self,
		image_channels: int = 1,
		base_channels: int = 64,
		channel_mults=(1, 2, 4, 8),
		time_emb_dim: int = 256,
		dropout: float = 0.0,
	):
		super().__init__()
		self.time_mlp = nn.Sequential(
			nn.Linear(time_emb_dim, time_emb_dim * 4),
			nn.SiLU(),
			nn.Linear(time_emb_dim * 4, time_emb_dim),
		)
		self.time_emb_dim = time_emb_dim
		
		# Initial projection
		self.init_conv = nn.Conv2d(image_channels, base_channels, kernel_size=3, padding=1)
		
		# Down path
		down_layers = []
		channels = [base_channels]
		in_ch = base_channels
		for mult in channel_mults:
			out_ch = base_channels * mult
			down_layers.append(DownBlock(in_ch, out_ch, time_emb_dim, dropout))
			channels.append(out_ch)
			in_ch = out_ch
		self.downs = nn.ModuleList(down_layers)
		
		# Bottleneck
		self.mid1 = ResidualBlock(in_ch, in_ch, time_emb_dim, dropout)
		self.mid2 = ResidualBlock(in_ch, in_ch, time_emb_dim, dropout)
		
		# Up path
		up_layers = []
		for mult in reversed(channel_mults):
			out_ch = base_channels * mult
			up_layers.append(UpBlock(in_ch, out_ch, time_emb_dim, dropout))
			in_ch = out_ch
		self.ups = nn.ModuleList(up_layers)
		
		self.final_norm = nn.GroupNorm(num_groups=8, num_channels=in_ch)
		self.final_act = nn.SiLU()
		self.final_conv = nn.Conv2d(in_ch, image_channels, kernel_size=3, padding=1)
	
	def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
		# time embedding
		t_emb = sinusoidal_time_embedding(timesteps, self.time_emb_dim)
		t_emb = self.time_mlp(t_emb)
		
		# down
		x = self.init_conv(x)
		skips = []
		for down in self.downs:
			x, skip = down(x, t_emb)
			skips.append(skip)
		
		# middle
		x = self.mid1(x, t_emb)
		x = self.mid2(x, t_emb)
		
		# up
		for up in self.ups:
			x = up(x, skips.pop(), t_emb)
		
		x = self.final_conv(self.final_act(self.final_norm(x)))
		return x


