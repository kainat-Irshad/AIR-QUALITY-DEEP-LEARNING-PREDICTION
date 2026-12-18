"""Run once: python export_weights.py  (needs torch). Writes checkpoints/selected_weights.npz"""
import numpy as np
import torch

ck = torch.load("checkpoints/selected.pt", map_location="cpu")
sd, cfg = ck["state_dict"], ck["config"]
out = {"num_layers": cfg["num_layers"], "hidden_size": cfg["hidden_size"],
       "head_w": sd["head.1.weight"].numpy(), "head_b": sd["head.1.bias"].numpy()}
for i in range(cfg["num_layers"]):
    for a, b in [("w_ih", "weight_ih"), ("w_hh", "weight_hh"), ("b_ih", "bias_ih"), ("b_hh", "bias_hh")]:
        out[f"{a}_{i}"] = sd[f"lstm.{b}_l{i}"].numpy()
np.savez("checkpoints/selected_weights.npz", **out)
print("saved")
