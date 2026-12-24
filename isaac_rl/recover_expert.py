"""Keyframe fall-recovery expert + left/right mirror maps for the 46-dim walk observation.

The expert is a pure function of the actor observation (gravity, joint angles, last action), so it can label
any on-policy state (DAgger-style behaviour cloning) and also run on the STM32 / MuJoCo as a fallback.
Keyframes are the same PhysX-verified roll-over poses used by the guide reward in spotmicro_env.py.

Observation layout (walk, 46): grav[0:3] gyro*0.25[3:6] cmd_scaled[6:9] q[9:21] qd*0.05[21:33] act[33:45] jump[45]
"""

from __future__ import annotations

import torch

ACT_SCALE_12 = (0.52, 1.57, 1.57) * 4
RECOVER_SCALE_12 = (1.00, 2.25, 1.57) * 4

# 180-deg roll-over keyframes, CEM-tuned in Isaac (DelayedDCMotor, obs noise; 2026-12-17):
# upside-down recovery 54% -> 99% within 6 s (joints within +-0.5 rad of stance), side +-90 unchanged,
# MuJoCo DC-motor 63/64. Previous hand-made set (kept for reference):
#   A = (0.18, 1.34, -0.64, -0.79, 1.25, 0.64, 0.11, 0.97, -0.11, 1.00, 1.85, -0.26)
#   B = (-0.22, -1.75, 0.15, 0.71, 0.26, -0.24, 0.07, -2.25, -0.17, -0.94, 2.25, 1.46), trigger 0.95
P_S1_A = (0.00, 1.30, -0.39, -0.27, 1.31, 0.63, 0.44, 1.08, -0.14, 0.94, 1.83, -0.30)
P_S1_B = (-0.12, -1.89, -0.20, 0.46, 0.25, -0.36, 0.19, -2.02, -0.39, -0.92, 2.19, 1.52)
P_S2 = (-0.46, 2.21, -1.20, -0.23, 0.03, 1.01) * 2

MIR_IDX = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
MIR_SGN = (-1.0, 1.0, 1.0) * 4  # shoulder (x-axis) flips sign, hip/knee (y-axis) keep sign

# Expert is active below this "up" value (= -grav_z); above it the learned policy catches the stance.
EXPERT_UP_MAX = 0.76
# Whip starts once the trigger hip passes this angle (or the last action is already the whip)
WHIP_TRIG = 0.33


def _t(vals, ref: torch.Tensor) -> torch.Tensor:
    return torch.tensor(vals, dtype=ref.dtype, device=ref.device)


def mirror_joints(x: torch.Tensor) -> torch.Tensor:
    """Mirror a [..., 12] joint-space tensor (q, qd, action) across the sagittal plane."""
    return x[..., list(MIR_IDX)] * _t(MIR_SGN, x)


def mirror_obs46(obs: torch.Tensor) -> torch.Tensor:
    o = obs.clone()
    o[..., 1] = -obs[..., 1]  # grav y
    o[..., 3] = -obs[..., 3]  # gyro x (roll rate)
    o[..., 5] = -obs[..., 5]  # gyro z (yaw rate)
    o[..., 7] = -obs[..., 7]  # cmd vy
    o[..., 8] = -obs[..., 8]  # cmd wz
    o[..., 9:21] = mirror_joints(obs[..., 9:21])
    o[..., 21:33] = mirror_joints(obs[..., 21:33])
    o[..., 33:45] = mirror_joints(obs[..., 33:45])
    return o


def expert_joint_targets(grav: torch.Tensor, q: torch.Tensor, last_act: torch.Tensor) -> torch.Tensor:
    """Keyframe joint-angle goals [N,12] (rad). Rows with up >= EXPERT_UP_MAX get the q=0 stance."""
    up = -grav[:, 2]
    pa, pb, ps2 = _t(P_S1_A, q).unsqueeze(0), _t(P_S1_B, q).unsqueeze(0), _t(P_S2, q).unsqueeze(0)
    pam, pbm, ps2m = mirror_joints(pa), mirror_joints(pb), mirror_joints(ps2)
    use_left_up = grav[:, 1] >= -0.25
    q_trig = torch.where(use_left_up, q[:, 1], q[:, 4])
    la_trig = torch.where(use_left_up, last_act[:, 1], last_act[:, 4])
    whip = ((q_trig > WHIP_TRIG) | (la_trig < -0.25)).unsqueeze(1)
    s1 = torch.where(whip, torch.where(use_left_up.unsqueeze(1), pb, pbm), torch.where(use_left_up.unsqueeze(1), pa, pam))
    s2 = torch.where((grav[:, 1] >= -0.02).unsqueeze(1), ps2, ps2m)
    goal = torch.where((up < -0.15).unsqueeze(1), s1, s2)
    return torch.where((up < EXPERT_UP_MAX).unsqueeze(1), goal, torch.zeros_like(goal))


def action_scale(up: torch.Tensor) -> torch.Tensor:
    """Same up-dependent action scale as SpotMicroWalkEnv._pre_physics_step / robot.cpp."""
    lo = _t(ACT_SCALE_12, up).unsqueeze(0)
    hi = _t(RECOVER_SCALE_12, up).unsqueeze(0)
    blend = ((0.80 - up) / 0.35).clamp(0.0, 1.0).unsqueeze(1)
    return lo + blend * (hi - lo)


def expert_action_from_obs(obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (normalized expert action [N,12] in [-1,1], fallen mask [N]) for 46/45-dim actor obs."""
    grav = obs[:, 0:3]
    q = obs[:, 9:21]
    last = obs[:, 33:45]
    up = -grav[:, 2]
    goal = expert_joint_targets(grav, q, last)
    act = (goal / action_scale(up)).clamp(-1.0, 1.0)
    return act, up < EXPERT_UP_MAX
