import argparse
import os
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class MixtureParams:
	num_components: int
	means: np.ndarray  # (K, 2)
	covs: np.ndarray   # (K, 2, 2)
	weights: np.ndarray  # (K,)


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
	theta = rng.uniform(0.0, 2.0 * np.pi)
	c, s = np.cos(theta), np.sin(theta)
	return np.array([[c, -s], [s, c]], dtype=np.float64)


def sample_mixture_params(
	rng: np.random.Generator,
	num_components: int,
	mean_range: Tuple[float, float] = (-3.0, 3.0),
	sigma_range: Tuple[float, float] = (0.15, 0.6),
) -> MixtureParams:
	means = rng.uniform(mean_range[0], mean_range[1], size=(num_components, 2))
	covs = []
	for _ in range(num_components):
		# Draw eigenvalues (variances) and a random rotation
		s1 = rng.uniform(sigma_range[0], sigma_range[1])
		s2 = rng.uniform(sigma_range[0], sigma_range[1])
		R = random_rotation_matrix(rng)
		L = np.diag([s1 * s1, s2 * s2])
		C = R @ L @ R.T
		covs.append(C)
	covs = np.stack(covs, axis=0)
	weights = rng.dirichlet(alpha=np.ones(num_components))
	return MixtureParams(num_components, means, covs, weights)


def sample_points_from_mixture(rng: np.random.Generator, params: MixtureParams, num_points: int) -> tuple:
	labels = rng.choice(params.num_components, size=num_points, p=params.weights)
	points = np.zeros((num_points, 2), dtype=np.float64)
	for k in range(params.num_components):
		idx = np.where(labels == k)[0]
		if idx.size == 0:
			continue
		points[idx] = rng.multivariate_normal(mean=params.means[k], cov=params.covs[k], size=idx.size)
	return points, labels


def plot_scatter(points: np.ndarray, labels: np.ndarray, out_path: str, title: str, dpi: int = 200):
	os.makedirs(os.path.dirname(out_path), exist_ok=True)
	K = labels.max() + 1
	plt.figure(figsize=(6, 6), dpi=dpi)
	cmap = plt.get_cmap("tab10")
	for k in range(K):
		idx = labels == k
		plt.scatter(points[idx, 0], points[idx, 1], s=8, alpha=0.7, color=cmap(k % 10), label=f"comp {k}")
	plt.legend(loc="best", fontsize=8)
	plt.title(title)
	plt.xlabel("x")
	plt.ylabel("y")
	plt.axis("equal")
	plt.grid(True, alpha=0.2)
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()


def parse_args():
	parser = argparse.ArgumentParser(description="Sample and plot a 2D Gaussian Mixture dataset.")
	parser.add_argument("--num_points", type=int, default=5000, help="Total points to sample")
	parser.add_argument("--components", type=int, default=3, choices=[1, 2, 3, 4, 5], help="Number of mixture components")
	parser.add_argument("--seed", type=int, default=42)
	parser.add_argument("--out_dir", type=str, default="outputs/gauss2d")
	parser.add_argument("--run_name", type=str, default="demo")
	parser.add_argument("--dpi", type=int, default=200)
	parser.add_argument("--save_csv", action="store_true", help="Save CSV of points and labels")
	return parser.parse_args()


def main():
	args = parse_args()
	rng = np.random.default_rng(args.seed)
	params = sample_mixture_params(rng, num_components=args.components)
	points, labels = sample_points_from_mixture(rng, params, num_points=args.num_points)
	
	run_dir = os.path.join(args.out_dir, args.run_name)
	os.makedirs(run_dir, exist_ok=True)
	
	plot_path = os.path.join(run_dir, "scatter.png")
	title = f"2D Gaussian Mixture (K={args.components}, N={args.num_points})"
	plot_scatter(points, labels, plot_path, title=title, dpi=args.dpi)
	
	if args.save_csv:
		df = pd.DataFrame({"x": points[:, 0], "y": points[:, 1], "label": labels})
		df.to_csv(os.path.join(run_dir, "points.csv"), index=False)
	
	print(f"Saved scatter plot to: {plot_path}")
	if args.save_csv:
		print(f"Saved points CSV to: {os.path.join(run_dir, 'points.csv')}")


if __name__ == "__main__":
	main()


