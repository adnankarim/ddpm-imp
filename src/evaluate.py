import argparse
import json
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.gaussian_blobs import GaussianBlobsDataset
from models.unet import UNet
from diffusion.ddpm import DDPM, DDPMConfig
from utils.checkpoint import load_checkpoint
from utils.metrics import mmd_rbf, per_image_stats
from utils.visualize import save_image_grid


def parse_args():
	parser = argparse.ArgumentParser(description="Evaluate a trained DDPM on Gaussian dataset.")
	parser.add_argument("--checkpoint", type=str, required=True)
	parser.add_argument("--image_size", type=int, default=32)
	parser.add_argument("--channels", type=int, default=1, choices=[1, 3])
	parser.add_argument("--mixture_components", type=int, default=1, choices=[1, 2, 3])
	parser.add_argument("--num_real", type=int, default=2048)
	parser.add_argument("--num_gen", type=int, default=2048)
	parser.add_argument("--batch_size", type=int, default=256)
	parser.add_argument("--timesteps", type=int, default=1000)
	parser.add_argument("--beta_start", type=float, default=1e-4)
	parser.add_argument("--beta_end", type=float, default=2e-2)
	parser.add_argument("--out_dir", type=str, default="outputs/eval")
	parser.add_argument("--run_name", type=str, default="eval_run")
	return parser.parse_args()


@torch.no_grad()
def main():
	args = parse_args()
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	run_dir = os.path.join(args.out_dir, args.run_name)
	os.makedirs(run_dir, exist_ok=True)
	
	# Real dataset (for reference distribution)
	real_ds = GaussianBlobsDataset(
		num_samples=args.num_real,
		image_size=args.image_size,
		channels=args.channels,
		mixture_components=args.mixture_components,
		seed=123,
	)
	real_loader = DataLoader(real_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
	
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
	
	# Collect real embeddings (flattened image space)
	reals = []
	for batch in tqdm(real_loader, desc="Collecting real samples"):
		reals.append(batch.to(device))
	reals = torch.cat(reals, dim=0)[: args.num_real]
	reals_flat = ((reals.clamp(-1, 1) + 1.0) * 0.5).view(reals.size(0), -1)
	
	# Generate fake samples
	gen_list = []
	remaining = args.num_gen
	while remaining > 0:
		curr = min(remaining, args.batch_size)
		fakes = ddpm.sample(batch_size=curr, channels=args.channels)
		gen_list.append(fakes.cpu())
		remaining -= curr
	fakes = torch.cat(gen_list, dim=0)[: args.num_gen].to(device)
	fakes_flat = ((fakes.clamp(-1, 1) + 1.0) * 0.5).view(fakes.size(0), -1)
	
	# Metrics: RBF MMD on raw pixel vectors (simple, no heavy deps)
	mmd = mmd_rbf(reals_flat, fakes_flat, sigma=0.5, unbiased=True).item()
	
	# Per-image stats for a quick sanity check
	real_mean, real_std = per_image_stats(reals)
	fake_mean, fake_std = per_image_stats(fakes)
	stats_df = pd.DataFrame({
		"set": ["real", "fake"],
		"mean_mean": [real_mean.mean().item(), fake_mean.mean().item()],
		"mean_std": [real_std.mean().item(), fake_std.mean().item()],
	})
	stats_path = os.path.join(run_dir, "pixel_stats.csv")
	stats_df.to_csv(stats_path, index=False)
	
	# Save a grid of fakes
	grid_path = os.path.join(run_dir, "generated_grid.png")
	save_image_grid(fakes[:64].cpu(), grid_path, nrow=8)
	
	# Save metrics JSON
	metrics = {"mmd_rbf_sigma_0.5": mmd, "num_real": int(reals.size(0)), "num_gen": int(fakes.size(0))}
	with open(os.path.join(run_dir, "metrics.json"), "w") as f:
		json.dump(metrics, f, indent=2)
	
	print(f"Saved metrics and outputs to: {run_dir}")


if __name__ == "__main__":
	main()


