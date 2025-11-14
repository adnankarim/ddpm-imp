import argparse
import csv
import os

import pandas as pd
import torch

from models.unet import UNet
from diffusion.ddpm import DDPM, DDPMConfig
from utils.checkpoint import load_checkpoint
from utils.metrics import per_image_stats
from utils.visualize import save_image_grid, to_image_space


def parse_args():
	parser = argparse.ArgumentParser(description="Inference with a trained DDPM. Saves input noise and outputs.")
	parser.add_argument("--checkpoint", type=str, required=True)
	parser.add_argument("--image_size", type=int, default=32)
	parser.add_argument("--channels", type=int, default=1, choices=[1, 3])
	parser.add_argument("--timesteps", type=int, default=1000)
	parser.add_argument("--beta_start", type=float, default=1e-4)
	parser.add_argument("--beta_end", type=float, default=2e-2)
	parser.add_argument("--num_samples", type=int, default=64)
	parser.add_argument("--out_dir", type=str, default="outputs/infer")
	parser.add_argument("--run_name", type=str, default="infer_run")
	parser.add_argument("--seed", type=int, default=1234)
	return parser.parse_args()


@torch.no_grad()
def main():
	args = parse_args()
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	run_dir = os.path.join(args.out_dir, args.run_name)
	os.makedirs(run_dir, exist_ok=True)
	
	# Model and DDPM
	model = UNet(image_channels=args.channels, base_channels=64, channel_mults=(1, 2, 4), time_emb_dim=256).to(device)
	_ = load_checkpoint(model, optimizer=None, path=args.checkpoint)
	model.eval()
	ddpm = DDPM(
		model=model,
		image_size=args.image_size,
		device=device,
		config=DDPMConfig(num_timesteps=args.timesteps, beta_start=args.beta_start, beta_end=args.beta_end),
	)
	
	# Generate with fixed seeds -> reproducible pairs (input noise, output image)
	generated = []
	initial_noises = []
	# Use an explicit generator to control seeds per-sample
	for i in range(args.num_samples):
		g = torch.Generator(device=device).manual_seed(args.seed + i)
		initial = torch.randn(1, args.channels, args.image_size, args.image_size, generator=g, device=device)
		x = initial.clone()
		for t in reversed(range(args.timesteps)):
			tt = torch.full((1,), t, device=device, dtype=torch.long)
			x = ddpm.p_sample(x, tt)
		initial_noises.append(initial.cpu())
		generated.append(x.cpu())
	
	initial_noises = torch.cat(initial_noises, dim=0)
	generated = torch.cat(generated, dim=0)
	
	# Save grids (noise and output)
	save_image_grid(initial_noises[:64], os.path.join(run_dir, "initial_noise_grid.png"), nrow=8)
	save_image_grid(generated[:64], os.path.join(run_dir, "generated_grid.png"), nrow=8)
	
	# Save side-by-side concatenated grid for visual comparison (row-wise)
	side_by_side = torch.cat([to_image_space(initial_noises[:64]), to_image_space(generated[:64])], dim=3)
	save_image_grid(side_by_side, os.path.join(run_dir, "noise_vs_output_grid.png"), nrow=8)
	
	# Tabular CSV with per-sample statistics for both input noise and outputs
	in_mean, in_std = per_image_stats(initial_noises)
	out_mean, out_std = per_image_stats(generated)
	df = pd.DataFrame({
		"sample_id": list(range(args.num_samples)),
		"noise_seed": [args.seed + i for i in range(args.num_samples)],
		"input_mean": in_mean.numpy(),
		"input_std": in_std.numpy(),
		"output_mean": out_mean.numpy(),
		"output_std": out_std.numpy(),
	})
	df.to_csv(os.path.join(run_dir, "inference_stats.csv"), index=False)
	
	print(f"Inference complete. Outputs saved to: {run_dir}")


if __name__ == "__main__":
	main()


