"""Warm-start a task with a longer observation from a checkpoint: new input columns get zero weights, so the expanded
network behaves exactly like the source until training uses them.
Usage: python expand_ckpt.py <src.pt> <dst.pt> --actor_in 48 --critic_in 75 [--std 0.33]"""
import argparse

import torch

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("dst")
ap.add_argument("--actor_in", type=int, required=True)
ap.add_argument("--critic_in", type=int, required=True)
ap.add_argument("--std", type=float, default=None)
a = ap.parse_args()

ck = torch.load(a.src, map_location="cpu", weights_only=False)
sd = ck["model_state_dict"]


def pad(t: torch.Tensor, width: int, fill: float) -> torch.Tensor:
    extra = width - t.shape[-1]
    assert extra >= 0, f"cannot shrink {t.shape} to {width}"
    return torch.cat([t, torch.full(t.shape[:-1] + (extra,), fill, dtype=t.dtype)], dim=-1)


sd["actor.0.weight"] = pad(sd["actor.0.weight"], a.actor_in, 0.0)
sd["critic.0.weight"] = pad(sd["critic.0.weight"], a.critic_in, 0.0)
for key in list(sd):
    if key.startswith("critic_obs_normalizer.") and sd[key].ndim == 2:
        sd[key] = pad(sd[key], a.critic_in, 0.0 if key.endswith("_mean") else 1.0)
if a.std is not None and "std" in sd:
    sd["std"] = torch.full_like(sd["std"], a.std)
ck["iter"] = 0
ck.pop("optimizer_state_dict", None)
ck["optimizer_state_dict"] = None
torch.save(ck, a.dst)
print(f"saved {a.dst}: actor in {sd['actor.0.weight'].shape[1]}, critic in {sd['critic.0.weight'].shape[1]}")
