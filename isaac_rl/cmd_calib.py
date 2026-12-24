"""User -> policy command calibration (open-loop lookup), shared by live_viewer.py and mirrored in
firmware/robot/src/core/config.h (CAL_*) + robot.cpp (Robot::policyCmd).

The walk policy does not track every command 1:1: its slowest trot stride is fixed, so slow backward / strafe
commands overshoot (Isaac back -0.12 -> -0.16, strafe 0.15 -> 0.19) and the speed gain differs per platform.
Each axis/sign has knots (user speed, policy command); between knots the map is linear, from 0 to the first knot it
is linear through the origin (a first knot at 0.03 turns that into a floor = slowest stride, so a too-slow
request still walks instead of standing), past the last knot it continues with slope 1 and is clipped to the training range.
The shoulder lock and heading hold still use the USER command; only the policy observation sees the calibrated one.

Knots come from single-axis sweeps of runs/walk/model.pt (walk_v5 4698), hybrid recovery + heading hold on:
  isaac  : Isaac Lab before 2026-12-18. OBSOLETE: measured while max_angular_velocity was clamped to 30 deg/s,
           so it does not describe real physics; kept only to compare. Do not use on hardware.
  mujoco : MuJoCo DC-motor servo model (what live_viewer.py simulates)          -> firmware default
Re-measure on the real robot (drive each knot speed for ~5 s, time the distance) and edit the firmware copy.
"""
from __future__ import annotations

import numpy as np

CMD_LO = np.array([-0.40, -0.20, -0.80], dtype=np.float32)   # = firmware LOCO_LO/LOCO_HI
CMD_HI = np.array([0.50, 0.20, 0.80], dtype=np.float32)
DEADBAND = 0.02   # |user| below this on an axis -> 0 on that axis

# (user, policy) knots, magnitudes, ascending. None = no calibration on that axis/sign.
PROFILES: dict[str, dict] = {
    # Isaac raw: back -0.12->-0.158, -0.25->-0.289 | strafe 0.15->0.191, -0.15->-0.171 | turn 0.25->0.51, 0.6->0.66
    # (turn saturates ~0.72 rad/s, slowest trot turn ~0.31 rad/s). Turn knots are sign-averaged (mirror-trained).
    "isaac": {
        "vx+": [(0.10, 0.112), (0.15, 0.152), (0.20, 0.192), (0.25, 0.234), (0.30, 0.280), (0.35, 0.334), (0.42, 0.436)],
        "vx-": [(0.03, 0.080), (0.10, 0.093), (0.15, 0.115), (0.20, 0.152), (0.25, 0.209), (0.30, 0.271), (0.35, 0.380)],
        "vy+": [(0.05, 0.050), (0.08, 0.065), (0.10, 0.077), (0.12, 0.090), (0.15, 0.111), (0.20, 0.166)],
        "vy-": [(0.05, 0.050), (0.08, 0.051), (0.10, 0.065), (0.12, 0.078), (0.15, 0.109), (0.20, 0.200)],
        "wz+": [(0.03, 0.15), (0.31, 0.15), (0.51, 0.25), (0.585, 0.40), (0.66, 0.60), (0.72, 0.80)],
        "wz-": [(0.03, 0.15), (0.31, 0.15), (0.51, 0.25), (0.585, 0.40), (0.66, 0.60), (0.72, 0.80)],
        "vx_ff_strafe": 0.0, "vx_ff_turn": 0.0,
    },
    # MuJoCo raw: fwd 0.15->0.071 | back -0.08->-0.148 (slowest), -0.12->-0.169 | strafe 0.12->0.161 and every pure
    # strafe/turn creeps back ~-0.06..-0.10 m/s. Turn is 3-4x Isaac and unstable above 0.6 -> left uncalibrated.
    "mujoco": {
        "vx+": [(0.05, 0.130), (0.10, 0.173), (0.15, 0.213), (0.20, 0.251), (0.25, 0.287), (0.30, 0.326), (0.35, 0.366), (0.42, 0.419)],
        "vx-": [(0.03, 0.085), (0.15, 0.085), (0.20, 0.156), (0.25, 0.201), (0.30, 0.249), (0.38, 0.333)],
        "vy+": [(0.05, 0.046), (0.08, 0.065), (0.10, 0.077), (0.12, 0.087), (0.15, 0.111), (0.20, 0.137)],
        "vy-": [(0.05, 0.030), (0.08, 0.044), (0.10, 0.058), (0.12, 0.073), (0.15, 0.084), (0.20, 0.146)],
        "wz+": None, "wz-": None,
        "vx_ff_strafe": 0.06, "vx_ff_turn": 0.07,
    },
    # runs/walk_nosole_v1/model.pt (walk fine-tuned 2026-12-18 on the corrected physics, robot without soles),
    # MuJoCo sweep. Only for that policy. Turning cannot go slower than ~0.4 rad/s.
    "nosole_v1": {
        "vx+": [(0.03, 0.09), (0.062, 0.10), (0.121, 0.15), (0.173, 0.20), (0.227, 0.25), (0.270, 0.30), (0.320, 0.35), (0.356, 0.42)],
        "vx-": [(0.03, 0.095), (0.063, 0.10), (0.185, 0.15), (0.218, 0.20), (0.288, 0.25), (0.322, 0.30), (0.358, 0.35)],
        "vy+": [(0.048, 0.05), (0.101, 0.08), (0.143, 0.10), (0.166, 0.12), (0.205, 0.15), (0.256, 0.20)],
        "vy-": [(0.042, 0.05), (0.102, 0.08), (0.133, 0.10), (0.147, 0.12), (0.177, 0.15), (0.237, 0.20)],
        "wz+": [(0.03, 0.26), (0.37, 0.26), (0.46, 0.28), (0.57, 0.30), (0.79, 0.40), (1.12, 0.60)],
        "wz-": [(0.03, 0.24), (0.61, 0.24), (0.73, 0.28), (0.79, 0.30), (1.01, 0.40), (1.38, 0.60)],
        "vx_ff_strafe": 0.08, "vx_ff_turn": 0.05,
    },
    # runs/walk_nosole_v2/model.pt (500 more iterations after v1), same sweep. Only for that policy.
    "nosole_v2": {
        "vx+": [(0.03, 0.075), (0.085, 0.10), (0.145, 0.15), (0.202, 0.20), (0.247, 0.25), (0.294, 0.30), (0.323, 0.35), (0.371, 0.42)],
        "vx-": [(0.03, 0.097), (0.044, 0.10), (0.150, 0.11), (0.185, 0.13), (0.278, 0.20), (0.324, 0.25), (0.356, 0.30), (0.390, 0.35)],
        "vy+": [(0.031, 0.05), (0.088, 0.08), (0.129, 0.10), (0.151, 0.12), (0.194, 0.15), (0.230, 0.20)],
        "vy-": [(0.037, 0.05), (0.073, 0.08), (0.089, 0.10), (0.106, 0.12), (0.136, 0.15), (0.205, 0.20)],
        "wz+": [(0.03, 0.18), (0.32, 0.18), (0.388, 0.20), (0.616, 0.30), (0.831, 0.40), (1.001, 0.60), (1.219, 0.80)],
        "wz-": [(0.03, 0.28), (0.527, 0.28), (0.561, 0.30), (0.632, 0.40), (0.833, 0.60), (0.993, 0.80)],
        "vx_ff_strafe": 0.03, "vx_ff_turn": 0.06,
    },
}


def _axis(u: float, knots) -> float:
    a = abs(u)
    if a < DEADBAND:
        return 0.0
    if not knots:
        return u
    us = [0.0] + [k[0] for k in knots]
    ps = [0.0] + [k[1] for k in knots]
    p = float(np.interp(a, us, ps)) if a <= us[-1] else ps[-1] + (a - us[-1])
    return p if u > 0 else -p


def calibrate(cmd, profile: str = "mujoco") -> np.ndarray:
    """cmd = user (vx, vy, wz) -> command fed to the policy observation."""
    if profile in (None, "off"):
        return np.asarray(cmd, dtype=np.float32).copy()
    pr = PROFILES[profile]
    u = np.asarray(cmd, dtype=np.float32)
    out = np.zeros(3, dtype=np.float32)
    for i, ax in enumerate(("vx", "vy", "wz")):
        out[i] = _axis(float(u[i]), pr[ax + ("+" if u[i] > 0 else "-")])
    # Pure strafe / turn-in-place drift backwards on some platforms: forward feed-forward, faded in with |vy|, |wz|
    if out[0] == 0.0:
        ff = max(pr["vx_ff_strafe"] * min(1.0, abs(out[1]) / 0.06), pr["vx_ff_turn"] * min(1.0, abs(out[2]) / 0.20))
        out[0] = ff
    return np.clip(out, CMD_LO, CMD_HI)
