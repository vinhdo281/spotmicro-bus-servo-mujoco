"""The layers that sim_panel adds after the 4-leg walking policy (vmc.RearLift, vmc.TurnShoulder, wide stance), batched in
torch, so the policy can be trained with them in the loop (train.py --layers). Order and formulas are those of
sim_panel.QuadWalk.target. Running this file compares them step by step with the numpy versions."""
from __future__ import annotations

import math

import torch

try:
    from . import vmc as V
except ImportError:
    import vmc as V

HIP, KNEE, SH = [1, 4, 7, 10], [2, 5, 8, 11], [0, 3, 6, 9]


def fk(qh, qk):
    (l1x, l1z), (l2x, l2z) = V.L1, V.L2
    cx = l1x + l2x * torch.cos(qk) + l2z * torch.sin(qk)
    cz = l1z - l2x * torch.sin(qk) + l2z * torch.cos(qk)
    return cx * torch.cos(qh) + cz * torch.sin(qh), -cx * torch.sin(qh) + cz * torch.cos(qh)


def ik(x, z):
    (l1x, l1z), (l2x, l2z) = V.L1, V.L2
    c = ((x * x + z * z - V.A * V.A - V.B * V.B) / (2.0 * V.A * V.B)).clamp(-1.0, 1.0)
    qk = -torch.acos(c) - V.D0
    bx = l1x + l2x * torch.cos(qk) + l2z * torch.sin(qk)
    bz = l1z - l2x * torch.sin(qk) + l2z * torch.cos(qk)
    qh = torch.atan2(bz, bx) - torch.atan2(z, x)
    return torch.atan2(torch.sin(qh), torch.cos(qh)), qk


class WalkLayers:
    def __init__(self, n: int, device):
        z = lambda *s: torch.zeros((n, *s), device=device)
        self.wide = z()
        self.g, self.x, self.mean, self.s = z(), z(2), z(2), z(2)
        self.seen = torch.zeros(n, dtype=torch.bool, device=device)
        self.gain, self.wf, self.sh_mean = torch.full((n,), V.TURN_G0, device=device), z(), z(4)
        self.sign = z(12)
        self.sign[:, SH] = torch.tensor(V.WIDE_SIGN, device=device)

    def _clear(self, off):
        """Rear lift and turning start again wherever off is set."""
        self.g[off], self.s[off], self.seen[off] = 0.0, 0.0, False
        self._clear_turn(off)

    def _clear_turn(self, off):
        self.gain[off], self.wf[off], self.sh_mean[off] = V.TURN_G0, 0.0, 0.0

    def reset(self, ids):
        self._clear(ids)
        self.wide[ids] = 0.0

    def offset(self) -> torch.Tensor:
        """Wide-stance shoulder offset contained in the targets now; subtract it from the joint angles in the observation."""
        return self.wide.unsqueeze(1) * self.sign

    def step(self, raw, cmd_vx, cmd_wz, gyro_z, up, driving, dt: float):
        """raw = policy targets after the shoulder lock and roll levelling; driving = the policy drives (no keyframe, no jump)."""
        out = raw.clone()
        goal = torch.where(driving & (up > 0.85), V.WIDE, 0.0)
        self.wide = torch.minimum(torch.maximum(goal, self.wide - V.WIDE_RATE * dt), self.wide + V.WIDE_RATE * dt)
        on = driving & (up >= 0.85)
        self._clear(~on)
        # ---- rear lift ----
        want = (cmd_vx > V.LIFT_VX).float()
        g = torch.minimum(torch.maximum(want, self.g - V.LIFT_RATE * dt), self.g + V.LIFT_RATE * dt)
        self.g = torch.where(on, g, self.g)
        qh, qk = out[:, HIP[2:]], out[:, KNEE[2:]]
        x, z = fk(qh, qk)
        new = ~self.seen
        self.x[new], self.mean[new] = x[new], x[new]
        self.seen = self.seen | on
        v = (x - self.x) / dt
        self.x = x
        self.mean = self.mean + V.LIFT_MEAN * (x - self.mean)
        self.s = torch.where(on.unsqueeze(1), self.s + V.LIFT_EMA * ((v / V.LIFT_V).clamp(0.0, 1.0) - self.s), self.s)
        gg = self.g.unsqueeze(1)
        h1, k1 = ik(x + gg * (V.LIFT_SX - 1.0) * (x - self.mean), z + gg * V.LIFT_A * self.s)
        lift = on.unsqueeze(1) & (gg > 0.0)
        out[:, HIP[2:]], out[:, KNEE[2:]] = torch.where(lift, h1, qh), torch.where(lift, k1, qk)
        # ---- turning with the shoulders ----
        turn = on & (cmd_wz.abs() >= V.TURN_WZ)
        self._clear_turn(~turn)
        self.wf = torch.where(turn, self.wf + dt / (V.TURN_TAU + dt) * (gyro_z - self.wf), self.wf)
        err = 1.0 - self.wf * torch.sign(cmd_wz) / cmd_wz.abs().clamp(min=0.2)
        gain = (self.gain + V.TURN_KI * err.clamp(-1.0, 1.0) * dt).clamp(V.TURN_GMIN, V.TURN_GMAX)
        self.gain = torch.where(turn, gain, self.gain)
        sh = out[:, SH]
        mean = self.sh_mean + V.LIFT_MEAN * (sh - self.sh_mean)
        self.sh_mean = torch.where(turn.unsqueeze(1), mean, self.sh_mean)
        out[:, SH] = torch.where(turn.unsqueeze(1), mean + self.gain.unsqueeze(1) * (sh - mean), sh)
        return out + self.offset()


if __name__ == "__main__":      # self-check against vmc.py on random gaits, several environments at once
    import numpy as np

    n, dt, rng = 6, 0.02, np.random.default_rng(0)
    T = WalkLayers(n, "cpu")
    for a in ("wide", "g", "x", "mean", "s", "gain", "wf", "sh_mean", "sign"):
        setattr(T, a, getattr(T, a).double())
    lift, turn, wide = [V.RearLift() for _ in range(n)], [V.TurnShoulder() for _ in range(n)], np.zeros(n)
    worst, ph = 0.0, rng.uniform(0, 6, (n, 12))
    amp = rng.uniform(0.05, 0.35, (n, 12))
    for t in range(1500):
        k = t // 100
        r = np.random.default_rng(k)
        vx, wz = r.choice([0.0, 0.3, -0.2, 0.45], n), r.choice([0.0, 0.6, -0.8, 0.03], n)
        drive, up = r.uniform(size=n) > 0.2, np.where(r.uniform(size=n) > 0.15, 1.0, 0.6)
        gz = 0.6 * wz + 0.3 * np.sin(0.3 * t + ph[:, 0])
        raw = amp * np.sin(2 * math.pi * 2.6 * t * dt + ph)
        ref = np.zeros((n, 12))
        for i in range(n):
            wide[i] = V.wide_step(wide[i], bool(drive[i] and up[i] > 0.85), dt)
            q = raw[i]
            if drive[i] and up[i] >= 0.85:
                q = lift[i].step(q, vx[i] > V.LIFT_VX, dt)
                q = turn[i].step(q, wz[i], gz[i], True, dt)
            else:
                lift[i].reset()
                turn[i].reset()
            ref[i] = q + wide[i] * np.array([v for w in V.WIDE_SIGN for v in (w, 0.0, 0.0)])
        tt = lambda a: torch.tensor(a, dtype=torch.float64)
        out = T.step(tt(raw), tt(vx), tt(wz), tt(gz), tt(up), torch.tensor(drive), dt).numpy()
        worst = max(worst, float(np.abs(out - ref).max()))
    print(f"largest difference to vmc.py over 1500 steps x {n}: {worst:.2e} rad")
    assert worst < 1e-6
