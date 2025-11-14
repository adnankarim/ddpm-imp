import os
from typing import Any, Dict

import torch


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, step: int, path: str, extra: Dict[str, Any] = None):
	os.makedirs(os.path.dirname(path), exist_ok=True)
	payload = {
		"model": model.state_dict(),
		"optimizer": optimizer.state_dict(),
		"step": step,
	}
	if extra:
		payload["extra"] = extra
	torch.save(payload, path)


def load_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, path: str):
	ckpt = torch.load(path, map_location="cpu")
	model.load_state_dict(ckpt["model"])
	if optimizer is not None and "optimizer" in ckpt:
		optimizer.load_state_dict(ckpt["optimizer"])
	return ckpt


