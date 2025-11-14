import argparse
import csv
import os
from datetime import datetime

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.gaussian_blobs import GaussianBlobsDataset
from models.unet import UNet
from diffusion.ddpm import DDPM, DDPMConfig
from utils.checkpoint import save_checkpoint
from utils.visualize import save_image_grid
from utils.seed import set_seed


def parse_args():
	parser = argparse.ArgumentParser(description="Train DDPM on synthetic Gaussian blob images.")
	parser.add_argument("--image_size", type=int, default=32)
	parser.add_argument("--channels", type=int, default=1, choices=[1, 3])
	parser.add_argument("--mixture_components", type=int, default=1, choices=[1, 2, 3])
	parser.add_argument("--num_samples", type=int, default=50000)
	parser.add_argument("--batch_size", type=int, default=128)
	parser.add_argument("--epochs", type=int, default=40)
	parser.add_argument("--lr", type=float, default=2e-4)
	parser.add_argument("--timesteps", type=int, default=1000)
	parser.add_argument("--beta_start", type=float, default=1e-4)
	parser.add_argument("--beta_end", type=float, default=2e-2)
	parser.add_argument("--sample_every", type=int, default=500, help="Save sample grid every N training steps")
	parser.add_argument("--samples_per_grid", type=int, default=64)
	parser.add_argument("--out_dir", type=str, default="outputs")
	parser.add_argument("--run_name", type=str, default=None)
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--num_workers", type=int, default=2)
	return parser.parse_args()


def main():
	args = parse_args()
	set_seed(args.seed)
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	
	run_name = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
	run_dir = os.path.join(args.out_dir, run_name)
	ckpt_dir = os.path.join(run_dir, "checkpoints")
	samples_dir = os.path.join(run_dir, "samples")
	logs_dir = os.path.join(run_dir, "logs")
	os.makedirs(ckpt_dir, exist_ok=True)
	os.makedirs(samples_dir, exist_ok=True)
	os.makedirs(logs_dir, exist_ok=True)
	
	# Data
	dataset = GaussianBlobsDataset(
		num_samples=args.num_samples,
		image_size=args.image_size,
		channels=args.channels,
		mixture_components=args.mixture_components,
		seed=args.seed,
	)
	loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True)
	
	# Model and DDPM
	model = UNet(image_channels=args.channels, base_channels=64, channel_mults=(1, 2, 4), time_emb_dim=256).to(device)
	optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
	ddpm = DDPM(
		model=model,
		image_size=args.image_size,
		device=device,
		config=DDPMConfig(num_timesteps=args.timesteps, beta_start=args.beta_start, beta_end=args.beta_end),
	)
	
	# Logging
	log_csv_path = os.path.join(logs_dir, "train_log.csv")
	with open(log_csv_path, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["step", "epoch", "loss"])
	
	global_step = 0
	best_loss = float("inf")
	
	for epoch in range(1, args.epochs + 1):
		model.train()
		pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", ncols=100)
		for batch in pbar:
			batch = batch.to(device)
			optimizer.zero_grad(set_to_none=True)
			
			# sample random timesteps per-sample
			t = torch.randint(low=0, high=args.timesteps, size=(batch.size(0),), device=device).long()
			loss = ddpm.p_losses(batch, t)
			loss.backward()
			optimizer.step()
			
			global_step += 1
			pbar.set_postfix({"loss": f"{loss.item():.4f}"})
			
			# log
			with open(log_csv_path, "a", newline="") as f:
				writer = csv.writer(f)
				writer.writerow([global_step, epoch, f"{loss.item():.6f}"])
			
			# save samples
			if global_step % args.sample_every == 0:
				model.eval()
				with torch.no_grad():
					samples = ddpm.sample(batch_size=min(args.samples_per_grid, 64), channels=args.channels)
				grid_path = os.path.join(samples_dir, f"step_{global_step:07d}.png")
				save_image_grid(samples.cpu(), grid_path, nrow=int(min(args.samples_per_grid, 64) ** 0.5))
				model.train()
		
		# Save checkpoint each epoch
		ckpt_path = os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt")
		save_checkpoint(model, optimizer, step=global_step, path=ckpt_path, extra={"epoch": epoch})
		
		# Track best (by last batch loss of epoch, simple heuristic)
		if loss.item() < best_loss:
			best_loss = loss.item()
			best_path = os.path.join(ckpt_dir, "best.pt")
			save_checkpoint(model, optimizer, step=global_step, path=best_path, extra={"epoch": epoch, "best_loss": best_loss})
	
	print(f"Training complete. Outputs saved under: {run_dir}")


if __name__ == "__main__":
	main()


