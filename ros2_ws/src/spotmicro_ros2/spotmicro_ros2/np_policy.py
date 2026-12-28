"""Pure-NumPy MLP Policy Runner & Fall-Recovery Expert (zero PyTorch runtime dependency)."""
from __future__ import annotations

import json
import math
import os
import numpy as np

ACT_SCALE_12 = np.array((0.52, 1.57, 1.57) * 4, dtype=np.float32)
RECOVER_SCALE_12 = np.array((1.00, 2.25, 1.57) * 4, dtype=np.float32)
P_S1_A = np.array((0.00, 1.30, -0.39, -0.27, 1.31, 0.63, 0.44, 1.08, -0.14, 0.94, 1.83, -0.30), dtype=np.float32)
P_S1_B = np.array((-0.12, -1.89, -0.20, 0.46, 0.25, -0.36, 0.19, -2.02, -0.39, -0.92, 2.19, 1.52), dtype=np.float32)
P_S2 = np.array((-0.46, 2.21, -1.20, -0.23, 0.03, 1.01) * 2, dtype=np.float32)
MIR_IDX = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
MIR_SGN = np.array((-1.0, 1.0, 1.0) * 4, dtype=np.float32)
EXPERT_UP_MAX = 0.76
WHIP_TRIG = 0.33
CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)


def _mirror(x: np.ndarray) -> np.ndarray:
    return x[MIR_IDX] * MIR_SGN


def expert_action_from_obs(obs46: np.ndarray) -> tuple[np.ndarray, bool]:
    """Pure-NumPy exact match to recover_expert.expert_action_from_obs."""
    grav = obs46[0:3]
    q = obs46[9:21]
    last = obs46[33:45]
    up = float(-grav[2])
    if up >= EXPERT_UP_MAX:
        return np.zeros(12, dtype=np.float32), False
    use_left_up = float(grav[1]) >= -0.25
    q_trig = float(q[1] if use_left_up else q[4])
    la_trig = float(last[1] if use_left_up else last[4])
    whip = (q_trig > WHIP_TRIG) or (la_trig < -0.25)
    if up < -0.15:
        if whip:
            goal = P_S1_B if use_left_up else _mirror(P_S1_B)
        else:
            goal = P_S1_A if use_left_up else _mirror(P_S1_A)
    else:
        goal = P_S2 if float(grav[1]) >= -0.02 else _mirror(P_S2)
    blend = float(np.clip((0.80 - up) / 0.35, 0.0, 1.0))
    scale = ACT_SCALE_12 + blend * (RECOVER_SCALE_12 - ACT_SCALE_12)
    return np.clip(goal / scale, -1.0, 1.0).astype(np.float32), True


def build_obs46(qpos: np.ndarray, qvel: np.ndarray, cmd: np.ndarray, last_act: np.ndarray, jflag: float = 0.0) -> np.ndarray:
    """Build standard 46-dim walk observation from MuJoCo qpos / qvel."""
    w, x, y, z = float(qpos[3]), float(qpos[4]), float(qpos[5]), float(qpos[6])
    # World-down [0, 0, -1] rotated into body frame (R^T @ [0, 0, -1] = -3rd row of R)
    gx = -2.0 * (x * z - w * y)
    gy = -2.0 * (y * z + w * x)
    gz = -(1.0 - 2.0 * (x * x + y * y))
    obs = np.empty(46, dtype=np.float32)
    obs[0], obs[1], obs[2] = gx, gy, gz
    obs[3:6] = qvel[3:6].astype(np.float32) * 0.25
    obs[6:9] = cmd.astype(np.float32) * CMD_SCALE
    obs[9:21] = qpos[7:19].astype(np.float32)
    obs[21:33] = qvel[6:18].astype(np.float32) * 0.05
    obs[33:45] = last_act.astype(np.float32)
    obs[45] = float(jflag)
    return obs


class NumpyActor:
    """Fast pure-NumPy ELU MLP runner (~0.08 ms/call). Loads .npz (or .pt if PyTorch is available)."""

    def __init__(self, path: str):
        self.layers: list[tuple[np.ndarray, np.ndarray]] = []
        self.meta: dict = {}
        if path.endswith(".npz"):
            z = np.load(path, allow_pickle=False)
            n_layers = sum(1 for k in z.files if k.startswith("w"))
            self.layers = [(z[f"w{i}"].astype(np.float32), z[f"b{i}"].astype(np.float32)) for i in range(n_layers)]
            if "deploy_json" in z.files:
                self.meta = json.loads(str(z["deploy_json"].item()))
        elif path.endswith(".pt"):
            import torch
            ck = torch.load(path, map_location="cpu", weights_only=False)
            sd = ck.get("model_state_dict", ck.get("model", ck))
            idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight"))
            self.layers = [
                (sd[f"actor.{li}.weight"].cpu().numpy().astype(np.float32), sd[f"actor.{li}.bias"].cpu().numpy().astype(np.float32))
                for li in idx
            ]
            dj = os.path.join(os.path.dirname(path), "deploy.json")
            if os.path.isfile(dj):
                with open(dj, encoding="utf-8") as f:
                    self.meta = json.load(f)
        else:
            raise ValueError(f"Unsupported policy file: {path}")

    @property
    def in_dim(self) -> int:
        return int(self.layers[0][0].shape[1]) if self.layers else 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        h = x.astype(np.float32, copy=False)
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = np.where(h > 0.0, h, np.expm1(np.minimum(h, 0.0)))
        return np.clip(h, -1.0, 1.0).astype(np.float32)


def export_pt_to_npz(pt_path: str, npz_path: str) -> None:
    """Export a PyTorch actor checkpoint + sibling deploy.json to a compact PyTorch-free .npz file."""
    import torch
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck.get("model", ck))
    idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight"))
    arrays = {}
    for i, li in enumerate(idx):
        arrays[f"w{i}"] = sd[f"actor.{li}.weight"].cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = sd[f"actor.{li}.bias"].cpu().numpy().astype(np.float32)
    dj = os.path.join(os.path.dirname(os.path.abspath(pt_path)), "deploy.json")
    if os.path.isfile(dj):
        with open(dj, encoding="utf-8") as f:
            arrays["deploy_json"] = np.array(f.read())
    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez(npz_path, **arrays)
    print(f"Exported {pt_path} -> {npz_path} ({len(idx)} layers, in={arrays['w0'].shape[1]})")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    export_pt_to_npz(args.pt, args.out)
