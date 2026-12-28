"""SpotMicro MuJoCo simulator with a web control panel: modes, pushes, noise and a joint / servo monitor.

    python isaac_rl/sim_panel.py                 # MuJoCo window + panel at http://127.0.0.1:8771 (opens in the browser)
    python isaac_rl/sim_panel.py --biped isaac_rl/runs/facet12_smooth_s5/model_7400.pt --port 8771
    python isaac_rl/sim_panel.py --terrain_map   # terrain test map (terrain_map.py): bumps, slopes, stairs, blocks, side slope,
                                                 # and a gentle 3 deg lane for 2 legs; the page puts the robot at any tile

Robot: rear feet with the rubber facet (SPOT_FACET_MM / TILT / PAD, default 12 / 12 / 5 mm) and torsional friction on it.
Modes follow the firmware (robot.cpp):
  stand4  4-leg stand: smooth ramp to q0 and hold (ST_RAMP / ST_HOLD)
  quad    4-leg walk policy with keyframe self-recovery (ST_RUN, runs/walk_nosole_v2/model.pt)
  biped   prepare -> stand up on the hind legs -> walk (ST_HIND: stand-up table + gait clock + policy residual)
  sit     back to 4 legs: stop stepping, table backwards with the policy on, land on the front feet (Robot::sitHind)
The biped step is eval_biped_sole.Sim, i.e. the same servo model, lag, filter and observation as the training env.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import queue
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

for _k, _v in (("SPOT_FACET_MM", "12"), ("SPOT_FACET_TILT", "12"), ("SPOT_FACET_PAD", "5")):
    os.environ.setdefault(_k, _v)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import mujoco  # noqa: E402
import mujoco.viewer  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import butter, sosfilt, sosfilt_zi  # noqa: E402

import balance_opt as bo  # noqa: E402
import biped_ref  # noqa: E402
import vmc as vmc_mod  # noqa: E402

TORSION = [0.013]       # torsional friction [m] of the rear facets (condim 4); 0 = MuJoCo default, the foot spins freely
_FLOOR_QUAT0: dict = {}  # id(model) -> untilted floor quaternions (Panel.apply_slope)
_build_model = bo.build_model


def _build_with_torsion(*a, **k):
    m = _build_model(*a, **k)
    if TORSION[0] > 0:
        for n in ("sole_rl", "sole_rr"):
            g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
            if g >= 0:
                m.geom_condim[g] = 4
                m.geom_friction[g, 1] = TORSION[0]
    return m


bo.build_model = _build_with_torsion
import eval_biped_sole as ev  # noqa: E402

STEP = bo.STEP
NAMES = [f"{leg} {j}" for leg in ("FL", "FR", "RL", "RR") for j in ("vai", "hông", "gối")]
SHOULDERS, FRONT, REAR = [0, 3, 6, 9], [1, 2, 4, 5], [7, 8, 10, 11]
WIDE_12 = np.array([v for w in vmc_mod.WIDE_SIGN for v in (w, 0.0, 0.0)])
TAU_MAX = float(bo.TAU)
GEOM = {"L1": vmc_mod.L1, "L2": vmc_mod.L2, "HX": vmc_mod.HIP_X, "HZ": vmc_mod.HIP_Z, "FY": vmc_mod.FOOT_Y}      # drawing on the page
LIMITS = {"stand4": [0, 0, 0, 0, 0, 0], "calib": [0, 0, 0, 0, 0, 0], "biped": [-0.08, 0.15, 0.0, 0.0, -0.5, 0.5], "quad": [-0.35, 0.45, -0.2, 0.2, -0.8, 0.8]}
CALIB_FILE = os.path.join(HERE, "servo_calib.json")
# Optimal assembly pose (rad) for mounting servo horns WITHOUT a protractor (all joints aligned to 90 deg squares):
# shoulder 0 deg (vertical 90 deg), hip -44.34 deg (thigh straight down 90 deg), knee -2.48 deg (shank 90 deg to thigh)
CALIB_MOUNT_90 = [0.0, math.radians(-44.34), math.radians(-2.48)] * 4
KEY_CMD = {"biped": (0.12, 0.06, 0.4, 0.0), "quad": (0.35, 0.25, 0.6, 0.16)}      # forward, backward, turn, strafe while keys are held
DEMO = {"biped": [(3, 0, 0, 0), (5, 0.10, 0, 0), (3, 0, 0, 0), (4, 0, 0, 0.3), (3, 0, 0, 0), (4, 0, 0, -0.3), (3, 0, 0, 0), (4, -0.06, 0, 0)],
        "quad": [(2.5, 0, 0, 0), (4.5, 0.30, 0, 0), (2.5, 0, 0, 0), (4.0, 0, 0.16, 0), (2.0, 0, 0, 0), (4.0, 0, -0.16, 0),
                 (2.5, 0, 0, 0), (4.0, 0, 0, 0.6), (2.5, 0, 0, 0), (4.0, -0.20, 0, 0)]}
# Dedicated left / right sideways walking scenario (4-leg mode: stand -> strafe left -> stand -> strafe right)
STRAFE_DEMO = [(2.0, 0.0, 0.0, 0.0), (4.5, 0.0, 0.16, 0.0), (2.0, 0.0, 0.0, 0.0), (4.5, 0.0, -0.16, 0.0)]
# s11/7700 (2026-12-22): stand-up 0/48 randomised falls, full eval 141/137 of 144 (s4: 143/126), 0.4 N 6/6, stand-up
# shaking 0.23 deg, after walking 0.13 deg, folded front legs quiet, 0.086/0.116 m/s for 0.10/0.15 (s4 0.103/0.146).
# Fallback: runs/facet12_smooth_s9/model_6999.pt (slower, 0.4 N 5/6). s4/6000 was robust but flapped the front knees.
DEFAULT_BIPED = os.path.join(HERE, "runs", "facet12_smooth_s11", "model_7700.pt")
# Stage-5 Champion: Exact deployable TPU boot (facet_12_12_p5) + Asymmetric 68-dim Critic + 1cm 3D rough terrain + DC-motor DR + PID HeadingHold (2026-12-28)
DEFAULT_QUAD = os.path.join(HERE, "runs", "walk_natural_v7", "model_champion.pt")
# firmware robot.cpp: fall test while on 2 legs (checkSafety, ST_HIND: no height sensor) and the catch after such a fall
FW_TILT_MAX, FW_ROLL_MAX = 0.50, 0.45                                   # cfg::HIND_TILT_MAX, HIND_ROLL_MAX
CATCH_TIME, CATCH_UP_LO, CATCH_UP_HI, CATCH_GY = 1.0, 0.30, 0.85, 0.45  # robot.cpp CATCH_*


def _rel(path: str) -> str:
    """Checkpoint name relative to isaac_rl/, or the absolute path when it is on another drive."""
    try:
        return os.path.relpath(os.path.abspath(path), HERE)
    except ValueError:
        return os.path.abspath(path)


def _ckpt_entries(items) -> list[dict]:
    """(run, file, note) -> dropdown entries, skipping checkpoints that are not on disk."""
    out = []
    for run, name, note in items:
        p = os.path.join(HERE, "runs", run, name)
        if os.path.isfile(p):
            out.append({"path": p, "label": f"{run} / {name} ({note})"})
    return out


def biped_choices() -> list[dict]:
    """Biped checkpoints offered in the panel, best first (picked by full eval + force/shaking tests, not the last
    checkpoint of each run: later checkpoints of s11 shake more after walking)."""
    return _ckpt_entries([
        ("facet12_smooth_s11", "model_7700.pt", "tốt nhất, chống rung"),
        ("biped_terrain_v3", "model_9500.pt", "nền không phẳng: dốc 5°, gồ ghề nhẹ; đứng kém vững hơn s11"),
        ("facet12_smooth_s9", "model_6999.pt", "dự phòng, đi chậm hơn"),
        ("facet12_smooth_s10", "model_7500.pt", "đi nhanh hơn, chịu lực kém hơn"),
        ("facet12_walk_s4", "model_6000.pt", "cũ, rung chân trước"),
    ])


def quad_choices() -> list[dict]:
    """4-leg walk policies offered in the panel, best first. walk_smooth_v2 checkpoints after 6700 tap a front foot
    while standing, so they are left out. Terrain runs (all with vmc.WalkLevel):
    walk_terrain_v4/9700 climbs 1.5 cm steps 8/8 (v3/8500: 0) at 0.2 m/s and 2 cm steps at 0.4 m/s; v4/9800..9999 keep
    stepping after a stop on a side slope, so they are left out."""
    items = [("walk_natural_v7", "model_champion.pt", "Champion Stage-5: đế TPU thực tế + địa hình 1cm + bậc 2cm + PID khóa vai"),
             ("walk_natural_v6", "model_best.pt", "Stage-4B: đi ngang yaw < 2° + địa hình 1cm"),
             ("walk_natural_v5", "model_best.pt", "Stage-4A: Asymmetric Critic 68 chiều + trễ UART 0–40ms"),
             ("walk_natural_v4", "model.pt", "Stage-3: địa hình 2cm + đẩy 13.5N"),
             ("walk_natural_v2", "model_best.pt", "Stage-1 (Before): đi đa hướng nền phẳng"),
             ("walk_natural_v1", "model_best.pt", "trước: tư thế đứng tự nhiên, bước êm, nhấc chân cao"),
             ("walk_terrain_v4", "model_9700.pt", "cũ (trong firmware): địa hình, leo bậc, VMC giữ roll khi đi")]
    items += [("walk_smooth_v2", "model_6700.pt", "nền phẳng, êm nhất; bản firmware trước"),
              ("walk_terrain_v3", "model_8500.pt", "địa hình v3, bước thấp hơn, êm hơn")]
    items += [("walk_terrain_v2", "model_8200.pt", "địa hình v2, chưa có lớp giữ roll"),
              ("walk_terrain_v1", "model_7400.pt", "địa hình v1"),
              ("walk_smooth_v1", "model_6495.pt", "chống rung"),
              ("walk_nosole_v2", "model.pt", "firmware cũ")]
    return _ckpt_entries(items)


class QuadWalk:
    """4-leg walk policy, stepped like live_viewer.py --task walk: calibrated command, heading hold, keyframe
    self-recovery when fallen, shoulders locked while walking straight."""

    def __init__(self, ckpt: str):
        import torch

        import live_viewer as lv
        self.lv, self.torch = lv, torch
        self.actor = lv.load_cpu_actor(ckpt)
        self.name = _rel(ckpt)
        self.act_scale = np.array(lv.ACT_SCALE_12, np.float32)
        self.rec_scale = np.array(lv.RECOVER_SCALE_12, np.float32)
        self.lo = np.array(lv.JOINT_LO_3 * 4)
        self.hi = np.array(lv.JOINT_HI_3 * 4)
        self.vmax = lv.SERVO_VMAX
        # anti-jitter action low-pass the policy was trained with (deploy.json next to the checkpoint; 1 = none)
        self.act_filter, self.walk_level, self.calib, self.native_gait, self.trot_residual, self.omni_strafe = 1.0, False, "nosole_v2", False, False, False
        self.res_scale = np.array(vmc_mod.TROT_RES_SCALE, np.float32)
        dj = os.path.join(os.path.dirname(ckpt), "deploy.json")
        if os.path.exists(dj):
            import json
            with open(dj) as f:
                dep = json.load(f)
            self.act_filter = float(dep.get("act_filter", 1.0))
            self.walk_level = bool(dep.get("walk_level", False))    # trained with the roll-levelling layer (vmc.WalkLevel)
            self.calib = str(dep.get("calib", "nosole_v2"))
            self.native_gait = bool(dep.get("native_gait", False))  # trained natively with high lift & direct yaw (skip RearLift/TurnShoulder hacks)
            self.trot_residual = bool(dep.get("trot_residual", False))
            self.omni_strafe = bool(dep.get("omni_strafe", False))  # natively trained on vy sideways walking + yaw hold
        self.wide_on = False                    # keep shoulders locked vertical (0 rad / 90 deg) unless turning yaw
        self.kick_on = True                     # stall kick (vmc.py); same switches as the firmware
        self.lift_on = self.turn_on = self.feel_on = False  # rear foot lift, shoulder turning, servo-feedback footing (vmc.py)
        self.reset()

    def reset(self):
        self.last = np.zeros(12, np.float32)
        self.cmd = np.zeros(3, np.float32)
        self.cmd_eff = np.zeros(3, np.float32)
        self.hh_on, self.hh_ref, self.hh_int, self.expert_on = False, 0.0, 0.0, False
        self.pid_hh = True                      # Anti-windup PID HeadingHold + locked-shoulder differential steering
        self.vmc_on, self.still_t = False, 0.0
        self.vmc_ctl = vmc_mod.StandVmc()
        self.wl = vmc_mod.WalkLevel()
        self.wvmc = vmc_mod.WalkVmc()
        self.strafe = vmc_mod.StrafeGait()
        self.wide, self.watch, self.kick = 0.0, vmc_mod.FeetWatch(), vmc_mod.StallKick()
        self.lift, self.turn = vmc_mod.RearLift(), vmc_mod.TurnShoulder()
        self.phase, self.gait_amp = 0.0, 0.0

    def target(self, d, user: np.ndarray, noise: float, rng, expert: bool = True,
               tgt_now: np.ndarray | None = None, use_vmc: bool = False, tgt_act: np.ndarray | None = None) -> np.ndarray:
        """Joint targets for this 20 ms step. With use_vmc, standing still is handed to the VMC posture controller
        (vmc.py) after ENTER_STILL_S quiet seconds, and handed back to the policy on any command or a hard hit."""
        lv, torch = self.lv, self.torch
        wide = self.wide * WIDE_12                 # wide stance contained in tgt_now; the policy and VMC work without it
        if tgt_now is not None:
            tgt_now = tgt_now - wide
            self.watch.push(tgt_now)
        ok = d.qpos[3] ** 2 - d.qpos[4] ** 2 - d.qpos[5] ** 2 + d.qpos[6] ** 2 > 0.85 and expert and not self.expert_on
        f = self.kick.step(float(user[0]), float(user[1]), self.watch, ok and self.kick_on, STEP)
        user = np.array([user[0] * f, user[1] * f, user[2]], float)
        self.cmd = (self.cmd + 0.3 * (user.astype(np.float32) - self.cmd)).astype(np.float32)
        self.cmd[np.abs(self.cmd) < 0.005] = 0.0
        cmd = self.cmd.copy()
        cmd_eff = lv.calibrate_cmd(cmd, self.calib)
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        w, x, y, z = d.qpos[3:7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        hh = abs(cmd[2]) <= 0.05 and mat[8] > 0.85
        if hh and not self.hh_on:
            self.hh_ref = yaw
            self.hh_int = 0.0
        self.hh_on = hh
        diff_wz = 0.0
        if hh:
            err = math.atan2(math.sin(self.hh_ref - yaw), math.cos(self.hh_ref - yaw))
            strafing_hh = abs(float(cmd[1])) >= 0.015
            moving_hh = abs(float(cmd[0])) >= 0.015 or strafing_hh
            if self.pid_hh and moving_hh:
                kp_hh = 3.4 if strafing_hh else 2.6
                ki_hh = 1.6 if strafing_hh else 1.8
                kd_hh = 0.14
                mx_hh = 0.60 if strafing_hh else 0.55
                self.hh_int = float(np.clip(self.hh_int + ki_hh * err * STEP, -0.32, 0.32))
                u_hh = float(np.clip(kp_hh * err + self.hh_int - kd_hh * float(d.qvel[5]), -mx_hh, mx_hh))
                cmd_eff[2] = float(cmd[2]) + u_hh
                diff_wz = u_hh
            else:
                self.hh_int *= 0.90
                kp_hh = 3.2 if strafing_hh else lv.HEADING_HOLD_KP
                mx_hh = 0.55 if strafing_hh else lv.HEADING_HOLD_MAX
                cmd_eff[2] = cmd[2] + float(np.clip(kp_hh * err, -mx_hh, mx_hh))
        else:
            self.hh_int = 0.0
        obs = lv.build_obs(d, cmd_eff, self.last, 0.0)
        obs[9:21] -= wide.astype(obs.dtype)
        self.wide = vmc_mod.wide_step(self.wide, ok and self.wide_on, STEP)
        wide = self.wide * WIDE_12
        if noise > 0:
            u = lambda a, n: rng.uniform(-a, a, n) * noise
            obs[0:3] += u(0.02, 3)
            obs[3:6] += u(0.03, 3)
            obs[9:21] += u(0.01, 12)
            obs[21:33] += u(0.02, 12)
        # ---- VMC hand-over (firmware Robot::tick does the same with its IMU estimate) ----
        g, w_gyro = obs[0:3].astype(np.float64), obs[3:6].astype(np.float64) / 0.25
        tilt, rate = math.hypot(g[0], g[1]), math.hypot(w_gyro[0], w_gyro[1])
        idle = not np.any(np.abs(user) > 0.005) and not np.any(self.cmd != 0.0)
        standing = use_vmc and idle
        if self.vmc_on and not (standing and tilt < vmc_mod.EXIT_TILT and rate < vmc_mod.EXIT_RATE):
            self.vmc_on, self.still_t = False, 0.0
            if tgt_now is not None:             # policy resumes from the command VMC was sending
                base = tgt_now
                if self.walk_level:             # ... whose left / right height difference moves into the walking layer
                    self.wl.reset(vmc_mod.walk_level_of(tgt_now), g[1])
                    base = vmc_mod.walk_level_targets(tgt_now, -self.wl.D)
                elif self.trot_residual:
                    z4 = [vmc_mod.HIP_Z[i] + vmc_mod.fk(float(tgt_now[3 * i + 1]), float(tgt_now[3 * i + 2]))[1] for i in range(4)]
                    dp0 = float(np.clip(0.25 * (z4[0] + z4[1] - z4[2] - z4[3]), -vmc_mod.WV_ZMAX, vmc_mod.WV_ZMAX))
                    dr0 = float(np.clip(0.25 * (z4[0] - z4[1] + z4[2] - z4[3]), -vmc_mod.WV_ZMAX, vmc_mod.WV_ZMAX))
                    self.wvmc.reset(dp0, dr0, g[0], g[1])
                self.last = np.zeros(12, np.float32) if self.trot_residual else np.clip(base / self.act_scale, -1.0, 1.0).astype(np.float32)
                obs[33:45] = self.last
        if (not self.vmc_on and self.still_t >= vmc_mod.ENTER_STILL_S and tgt_now is not None
                and vmc_mod.vmc_may_start(tgt_now, self.wl.D if self.walk_level else (self.wvmc.Dr if self.trot_residual else 0.0),
                                          self.watch, self.still_t - vmc_mod.ENTER_STILL_S)):
            self.vmc_on = True
            self.vmc_ctl.start(tgt_now, g)      # the feet stay where the servos are commanded now
        if self.vmc_on:
            if self.feel_on and tgt_act is not None:            # servo feedback: all four feet on the ground
                self.vmc_ctl.feel(tgt_act - wide, obs[9:21], STEP)
            raw = self.vmc_ctl.step(g, w_gyro, STEP, home=True)
            self.lift.reset()
            self.turn.reset()
            self.strafe.reset()
            self.gait_amp = 0.0
            self.last = np.zeros(12, np.float32) if self.trot_residual else np.clip(raw / self.act_scale, -1.0, 1.0).astype(np.float32)
            self.expert_on = False
            self.cmd_eff = cmd_eff
            return raw + wide
        # When idle with VMC turned off, once feet are roughly level draw all joints smoothly toward q = 0
        if not use_vmc and idle and not self.expert_on and obs[2] < -0.9 and tgt_now is not None:
            if vmc_mod.feet_down(tgt_now, 0.0, 0.02):
                raw = tgt_now * (1.0 - STEP / (0.35 + STEP))
                self.lift.reset()
                self.turn.reset()
                self.gait_amp = 0.0
                self.last = np.zeros(12, np.float32) if self.trot_residual else np.clip(raw / self.act_scale, -1.0, 1.0).astype(np.float32)
                self.cmd_eff = cmd_eff
                return raw
        ob46 = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
        if self.trot_residual:
            mv_b = abs(float(cmd[0])) >= 0.015 or abs(float(cmd[1])) >= 0.015 or abs(float(cmd[2])) >= vmc_mod.TURN_WZ
            self.gait_amp = min(1.0, self.gait_amp + STEP / 0.35) if mv_b else max(0.0, self.gait_amp - STEP / 0.35)
            if self.gait_amp > 0.01:
                self.phase = (self.phase + STEP / vmc_mod.TROT_T) % 1.0
            ph2 = 2.0 * math.pi * self.phase
            clk = torch.tensor([[math.sin(ph2) * self.gait_amp, math.cos(ph2) * self.gait_amp]], dtype=torch.float32)
            ob = torch.cat([ob46, clk], dim=1)
        else:
            ob = ob46
        with torch.no_grad():
            act = self.actor(ob).squeeze(0).numpy().clip(-1.0, 1.0)
            e_act, e_on = lv.expert_action_from_obs(ob46)
        self.expert_on = bool(e_on[0]) and expert
        if self.expert_on:
            act = e_act[0].numpy()          # keyframe recovery drives the servos directly
        elif self.act_filter < 1.0:         # same low-pass as training; the obs carries the filtered action
            act = self.last + self.act_filter * (act - self.last)
        self.last = act.astype(np.float32)
        blend = float(np.clip((0.80 + obs[2]) / 0.35, 0.0, 1.0))
        strafing = abs(float(cmd[1])) >= 0.015
        yawing = abs(float(cmd[2])) >= vmc_mod.TURN_WZ
        if self.trot_residual and not self.omni_strafe and not self.expert_on and strafing and obs[2] < -0.75:
            # Fallback for v1 (trained without vy): use analytical VMC StrafeGait
            yaw_err = math.atan2(math.sin(self.hh_ref - yaw), math.cos(self.hh_ref - yaw)) if hh else 0.0
            raw = self.strafe.step(float(cmd[0]), float(cmd[1]), float(cmd[2]), yaw_err, g, w_gyro, STEP)
            self.last = np.zeros(12, np.float32)
            self.gait_amp = 0.0
            self.cmd_eff = cmd_eff
            self.still_t = 0.0
            return raw + wide
        self.strafe.reset()
        if self.trot_residual and not self.expert_on:
            # Feed closed-loop PID heading-hold cmd_eff[2] into trot_ref: shoulder yaw when strafing, locked-shoulder differential stride when walking straight!
            wz_ref = float(cmd[2]) if yawing else (float(cmd_eff[2]) if strafing else 0.0)
            q_ref = vmc_mod.trot_ref(
                self.phase,
                float(cmd[0]),
                wz_ref,
                self.gait_amp,
                vy=float(cmd[1]) if self.omni_strafe else 0.0,
                diff_wz=diff_wz if (self.pid_hh and not yawing and not strafing) else 0.0,
            )
            raw = q_ref + act * self.res_scale
        else:
            raw = act * (self.act_scale + blend * (self.rec_scale - self.act_scale))
        lat_sh = yawing or strafing
        if obs[2] < -0.75 and not self.expert_on and not lat_sh:
            raw[SHOULDERS] = 0.0
        if self.walk_level:                     # body level in roll while walking, same law as in training
            raw = vmc_mod.walk_level_targets(raw, self.wl.step(g, obs[2] < -0.85 and expert and not self.expert_on, STEP))
        elif self.trot_residual and use_vmc:    # 2-axis pitch+roll VMC levelling while walking on slopes/uneven ground
            dp, dr, dx_v = self.wvmc.step(g, w_gyro, obs[2] < -0.82 and expert and not self.expert_on, STEP)
            raw = vmc_mod.walk_vmc_targets(raw, dp, dr, dx_v)
        if self.expert_on or not expert or obs[2] > -0.85:
            self.lift.reset()
            self.turn.reset()
        else:
            if not self.native_gait:
                raw = self.lift.step(raw, self.lift_on and cmd[0] > vmc_mod.LIFT_VX, STEP)
                raw = self.turn.step(raw, float(cmd[2]), float(w_gyro[2]), self.turn_on, STEP)
            if lat_sh:
                # Preserve standing body height while shoulders abduct during yaw or sideways walking (1 - cos(sh))
                _, zn = vmc_mod.fk(0.0, 0.0)
                fade = min(1.0, max(abs(float(cmd[2])) / 0.25, abs(float(cmd[1])) / 0.10))
                for i in range(4):
                    c_sh = max(math.cos(float(raw[3 * i])), 0.80)
                    dz_comp = fade * min(0.014, abs(zn) * (1.0 - c_sh))
                    if dz_comp > 1e-4:
                        x_f, z_f = vmc_mod.fk(float(raw[3 * i + 1]), float(raw[3 * i + 2]))
                        h0, k0 = vmc_mod.ik(x_f, z_f)
                        h1, k1 = vmc_mod.ik(x_f, z_f - dz_comp)
                        raw[3 * i + 1] += math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))
                        raw[3 * i + 2] += (k1 - k0)
        self.cmd_eff = cmd_eff
        quiet = (idle and not self.expert_on and obs[2] < -0.9 and tilt < vmc_mod.ENTER_TILT
                 and rate < vmc_mod.ENTER_RATE)
        self.still_t = self.still_t + STEP if quiet else 0.0
        return raw + wide


class Panel:
    def __init__(self, args):
        self.lock = threading.Lock()
        self.events: queue.Queue = queue.Queue()
        self.rng = np.random.default_rng(int(time.time()) % 100000)
        npz = ev.export_npz(ev.find_ckpt(args.biped))
        self.sim = ev.Sim(npz, seed=int(self.rng.integers(1 << 30)), level=0.0)
        self.biped_name = _rel(args.biped)
        self.deploy = self._deploy_into_sim(args.biped)
        s = self.sim
        s.noise_scale = s.push_scale = 0.0
        self.m, self.d = s.m, s.d
        self.base = bo._W["base"]
        self.floor = sorted(bo._W["ground"])
        self.tmap = getattr(args, "tmap", None)     # terrain_map.TerrainMap when started with --terrain_map
        self.spot = ("start", 0.0, 0.0)             # where a reset puts the robot down (id, x, y); other places: terrain map only
        self.mass = float(self.m.body_mass.sum())
        self.feet = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("col_fl_foot", "col_fr_foot", "sole_rl", "sole_rr")]
        self.quad, self.quad_err = None, ""
        if args.quad:
            try:
                self.quad = QuadWalk(args.quad)
            except Exception as e:          # the panel still works without the 4-leg policy
                self.quad_err = f"{type(e).__name__}: {e}"
                print("4-leg walk policy not available:", self.quad_err, flush=True)
        self.k = {"noise": 0.0, "kick": 0.0, "lag_ms": 24.0, "friction": 1.0, "rand": 0.0, "fnoise": 0.0,
                  "autopush": False, "push_N": 2.0, "push_ms": 100.0, "speed": 1.0,
                  "on_fall": "recover",     # recover = like the robot: 4-leg policy + keyframes get up; reset; none
                  "fall_rule": "firmware",  # 2-leg fall test: firmware (tilt / roll only, as the robot) or sim (+ height)
                  "vmc": True,              # 4-leg standing still -> VMC posture control (vmc.py), like the firmware
                  "rear_lift": True,        # rear feet higher and longer steps while walking forward (vmc.RearLift; not in the firmware)
                  "turn_sh": True,          # turning with the full shoulder swing (vmc.TurnShoulder; not in the firmware)
                  "feel": True,             # standing: servo feedback puts all four feet down (StandVmc.feel; not in the firmware)
                  "slope_p": 0.0, "slope_r": 0.0}   # floor slope [deg]: + = uphill ahead (+x) / left side (+y) higher
        # the model is cached and shared by every Panel in a process: remember the floor's own pose only once
        self.floor_quat0 = _FLOOR_QUAT0.setdefault(id(self.m), self.m.geom_quat[self.floor].copy())
        self.falls, self.rec_from, self.rec_last = 0, None, None
        self.s4, self.s4_on = vmc_mod.StandVmc(), False         # posture control of the 4-leg stand mode
        self.lie_k, self.lie_dir = 0.0, 0                       # lying down: 0 standing .. 1 on the belly; direction
        self.load = np.full(4, 0.25)                            # load share of each foot as the servos feel it
        self.catch_t = None             # >= 0: just fell from 2 legs, front legs catch before the keyframes (firmware)
        self.mode, self.prog, self.paused = "stand4", "manual", False
        self.calib_q = np.zeros(12, dtype=np.float64)           # target joint angles [rad] while in calib preview mode
        self.calib_cfg = self._load_calib_cfg()                 # id/sign/zero/rangeDeg synced with firmware calib.h
        self.slider = np.zeros(3)
        self.keys_page: set[str] = set()
        self.keys_mj: set[str] = set()
        self.after = None               # mode to enter once the 4-leg stand ramp is done / the sit-down finished
        self.ramp_from, self.ramp_t = s.tgt.copy(), 10.0
        self.fall_t, self.fallen = 0.0, False
        self.push_F, self.push_left, self.next_auto_push = np.zeros(3), 0, 3.0
        self.fn = np.zeros(2)
        self.demo_i, self.demo_t = 0, 0.0
        self.t, self.msg, self.msg_t = 0.0, "", 0.0
        self.cmd_now = np.zeros(3)
        fs = 1.0 / self.m.opt.timestep
        self.sos_lo = butter(2, 1.5, "highpass", fs=fs, output="sos")     # standing still: anything above 1.5 Hz is shaking
        self.sos_hi = butter(4, 9.0, "highpass", fs=fs, output="sos")     # moving: above the gait (2.6 Hz) and its harmonics
        self._reset_filters()
        self.hist: collections.deque = collections.deque(maxlen=600)
        self.seq, self.snap = 0, {}
        self.set_lag(self.k["lag_ms"])
        self.apply_friction()
        self.apply_slope()

    # ---------- helpers ----------
    def _deploy_into_sim(self, ckpt: str) -> dict:
        dep = ev.use_deploy(ev.find_ckpt(ckpt))
        self.sim.act_filter = float(dep.get("act_filter", 1.0))
        self.sim.front_res = float(dep.get("front_res", float(biped_ref.RES_SCALE_12[1])))
        # slope-compensated stand-up reference: on for every checkpoint, as in the firmware (s11 was not trained with it
        # but stands up on 3 deg slopes only with it; flat ground reads as 0). deploy.json "slope_ff": false turns it off.
        self.sim.slope_ff = bool(dep.get("slope_ff", True))
        return dep

    def _reset_filters(self):
        q = self.d.qpos[7:19].copy()
        self.sim.q_sub[:] = q               # the monitor must not see a jump from the pose before a reset / teleport
        self.sim.tau_sub[:] = 0.0
        z_lo, z_hi = sosfilt_zi(self.sos_lo), sosfilt_zi(self.sos_hi)
        self.zi_lo = z_lo[:, :, None] * q[None, None, :]
        self.zi_hi = z_hi[:, :, None] * q[None, None, :]
        self.zi_t = np.zeros((self.sos_hi.shape[0], 2, 12))
        self.ms_lo, self.ms_hi, self.ms_t = np.zeros(12), np.zeros(12), np.zeros(12)
        self.pk_hold = np.zeros(12)

    def base_z(self) -> float:
        """Base height above the ground right under it (the terrain map, or the flat floor)."""
        x, y, z = self.d.qpos[0:3]
        return float(z) - (self.tmap.height_at(x, y) if self.tmap is not None else 0.0)

    def note(self, text: str):
        self.msg, self.msg_t = text, self.t
        try:
            print("[panel]", text, flush=True)
        except Exception:           # a console that cannot print Vietnamese must not stop the simulation
            pass

    def _load_calib_cfg(self) -> dict:
        default = {
            "rangeDeg": 270,
            "id": list(range(1, 13)),
            "sign": [1] * 12,
            "zero": [1500] * 12,
        }
        if os.path.isfile(CALIB_FILE):
            try:
                with open(CALIB_FILE, encoding="utf-8") as f:
                    d = json.load(f)
                for k in ("rangeDeg", "id", "sign", "zero"):
                    if k in d:
                        default[k] = d[k]
            except Exception:
                pass
        return default

    def _save_calib_cfg(self) -> None:
        with open(CALIB_FILE, "w", encoding="utf-8") as f:
            json.dump(self.calib_cfg, f, indent=2)

    def _counts_per_rad(self) -> float:
        return 2000.0 / math.radians(max(90.0, min(360.0, float(self.calib_cfg.get("rangeDeg", 270)))))

    def family(self) -> str:
        return {"biped": "biped", "sit": "biped", "quad": "quad", "calib": "calib"}.get(self.mode, "stand4")

    def mat(self) -> np.ndarray:
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, self.d.qpos[3:7])
        return m

    def heading(self):
        m = self.mat()
        lat = np.array([m[1], m[4]])
        lat = lat / max(np.linalg.norm(lat), 1e-6)
        return np.array([lat[1], -lat[0]]), lat

    def set_lag(self, ms: float):
        s = self.sim
        n = int(np.clip(round(ms / (1000.0 * self.m.opt.timestep)), 1, 30))
        while len(s.lag) < n:
            s.lag.insert(0, s.lag[0].copy())
        while len(s.lag) > n:
            s.lag.pop(0)
        s.lag_n = n
        self.k["lag_ms"] = n * 1000.0 * self.m.opt.timestep

    def apply_friction(self):
        self.m.geom_friction[self.floor, 0] = bo._W["friction"][self.floor, 0] * self.k["friction"]

    def apply_slope(self):
        """Tilt the floor about the world origin: slope_p > 0 rises toward +x, slope_r > 0 rises toward +y."""
        if self.tmap is not None:
            self.k["slope_p"] = self.k["slope_r"] = 0.0     # the plane lies under the map and must not come up through it
        p, r = math.radians(self.k["slope_p"]), math.radians(self.k["slope_r"])
        qy = np.array([math.cos(-p / 2), 0.0, math.sin(-p / 2), 0.0])
        qx = np.array([math.cos(r / 2), math.sin(r / 2), 0.0, 0.0])
        q = np.zeros(4)
        mujoco.mju_mulQuat(q, qy, qx)
        for g, q0 in zip(self.floor, self.floor_quat0):
            if self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
                continue                        # the terrain map is not tilted
            out = np.zeros(4)
            mujoco.mju_mulQuat(out, q, q0)
            self.m.geom_quat[g] = out
            if hasattr(self.m, "geom_sameframe"):
                self.m.geom_sameframe[g] = 0    # MuJoCo >= 3.2 copies the body frame for such geoms, ignoring geom_quat
        # Collision culling uses the compile-time box of the untilted floor (z <= 0): on the uphill side the feet sank ~1 cm
        # before they touched and the robot could not climb. Give the floor (and the world body's tree) an unbounded box.
        big = np.array([0.0, 0.0, 0.0, 1e10, 1e10, 1e10])
        for g in self.floor:
            if self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                self.m.geom_aabb[g] = big
        n0, num = int(self.m.body_bvhadr[0]), int(self.m.body_bvhnum[0])
        if num > 0:
            self.m.bvh_aabb[n0:n0 + num] = big
        mujoco.mj_forward(self.m, self.d)

    def four_legs_ok(self) -> bool:
        m = self.mat()
        return m[8] > 0.9 and self.base_z() > 0.14

    # ---------- modes ----------
    def enter_stand4(self, after: str | None = None):
        self.mode, self.after, self.catch_t, self.s4_on = "stand4", after, None, False
        self.sim.slope_est = biped_ref.SlopeEstimator()
        self.ramp_from, self.ramp_t = self.sim.tgt.copy(), 0.0

    def start_biped(self):
        s = self.sim
        s.t, s.t_rate, s.gait = 0.0, 1.0, 0.0
        s.cmd = np.zeros(3, np.float32)
        s.hold = biped_ref.HeadingHold()
        s.stab = biped_ref.BipedStabilizer()
        s.slope_est.seal()              # ground slope measured during the 4-leg hold
        s.last = np.zeros(12, np.float32)
        s.act_f = np.zeros(12, np.float32)
        s.next_push = self.rng.uniform(9.0, 13.0)
        self.mode, self.fall_t, self.fallen = "biped", 0.0, False
        self.note("Bắt đầu chuỗi 2 chân: chuẩn bị -> đứng dậy -> đi")

    def on_two_legs(self) -> bool:
        return self.mode in ("biped", "sit") and self.sim.t > biped_ref.T_SIT

    def request_mode(self, mode: str):
        if mode == "calib":
            self.mode, self.after, self.prog = "calib", None, "manual"
            self.slider = np.zeros(3)
            self.calib_q = np.clip(self.d.qpos[7:19].copy(), bo.LO, bo.HI)
            self.note("Chế độ Calib Servo: chỉnh từng khớp hoặc xem góc lắp chuẩn 90°")
            return
        if self.mode == "calib" and mode in ("stand4", "quad", "biped", "lie"):
            self.enter_stand4(after=None if mode == "stand4" else mode)
            return
        if self.mode == "lie" and mode in ("stand4", "quad", "biped"):
            self.lie_dir, self.after = -1, mode         # get up first
            self.note("Từ tư thế nằm: đẩy thân lên rồi " + {"stand4": "đứng 4 chân", "quad": "đi 4 chân", "biped": "đứng 2 chân"}[mode])
            return
        if mode == "lie":
            self.slider, self.prog = np.zeros(3), "manual"      # it must not walk off when it gets up again
            if self.mode == "lie":
                self.lie_dir = 1
            elif self.on_two_legs():
                if self.mode == "sit":
                    self.after = mode
                else:
                    self.enter_sit(after=mode)
            elif self.four_legs_ok():
                self.enter_stand4(after="lie")
                self.note("Nằm xuống: đứng vững 4 chân → co chân, hạ bụng xuống đất")
            else:
                self.note("Robot chưa đứng vững 4 chân, chưa nằm xuống được")
            return
        if mode in ("stand4", "quad") and self.on_two_legs():
            # like the firmware: leaving 2 legs = sitHind (biped_ref.SIT_*); a fall goes to the self-recovery
            if self.mode == "sit":
                self.after = mode
            else:
                self.enter_sit(after=mode)
            return
        if mode == "stand4":
            self.enter_stand4()
        elif mode == "biped":
            if self.mode in ("biped", "sit") and not self.fallen:
                self.note("Đang ở chế độ 2 chân")
            elif self.four_legs_ok():
                self.enter_stand4(after="biped")        # settle in q0 first, then the stand-up starts from there
            else:
                self.note("Robot không đứng 4 chân: bấm 'Đặt lại' trước")
        elif mode == "quad":
            if self.quad is None:
                self.note("Chưa có policy đi 4 chân: " + (self.quad_err or "không tìm thấy file"))
            else:
                self.quad.reset()
                self.mode = "quad"
        elif mode == "sit":
            self.enter_sit(after="stand4")
        elif mode in ("flip90", "flip180"):
            if self.quad is None:
                self.note("Thử tự đứng dậy cần policy đi 4 chân")
                return
            self.teleport_fallen("side" if mode == "flip90" else "upside")

    def enter_sit(self, after: str):
        if self.mode != "biped" or self.fallen:
            self.note("Chỉ ngồi xuống được khi đang ở chế độ 2 chân")
            return
        self.mode, self.after = "sit", after
        self.sit_still, self.sit_wait, self.land_t = 0.0, 0.0, None
        self.note("Ngồi xuống: dừng bước → hạ người, policy vẫn bật → duỗi chân trước đỡ → về 4 chân (ngã thì tự đứng dậy)")

    def teleport_fallen(self, kind: str):
        s, m, d = self.sim, self.m, self.d
        mujoco.mj_resetData(m, d)
        _, x, y = self.spot
        z = self.tmap.plane_at(x, y)[0] if self.tmap is not None else 0.0
        if kind == "side":
            d.qpos[0:3] = [x, y, z + 0.14]
            d.qpos[3:7] = [0.7071068, 0.7071068, 0.0, 0.0]
        else:
            d.qpos[0:3] = [x, y, z + 0.22]
            d.qpos[3:7] = [0.0, 1.0, 0.0, 0.0]
        d.qpos[7:19] = 0.0
        mujoco.mj_forward(m, d)
        s.tgt = np.zeros(12)
        s.lag = [s.tgt.copy() for _ in range(s.lag_n)]
        self.quad.reset()
        self.mode, self.fallen, self.fall_t, self.catch_t = "quad", False, 0.0, None
        self._reset_filters()
        self.note("Lật " + ("nghiêng 90°" if kind == "side" else "ngửa 180°") + ": policy 4 chân tự đứng dậy")

    def place(self):
        """Terrain map: move the robot that was just reset to the chosen spot, feet flat on the ground there."""
        if self.tmap is None:
            return
        _, x, y = self.spot
        z, a, b = self.tmap.plane_at(x, y)
        n = np.array([-a, -b, 1.0]) / math.sqrt(1.0 + a * a + b * b)
        fwd = np.array([1.0, 0.0, a]) / math.sqrt(1.0 + a * a)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.stack([fwd, np.cross(n, fwd), n], axis=1).ravel())
        d = self.d
        d.qpos[0:3] = np.array([x, y, z]) + n * d.qpos[2]
        d.qpos[3:7] = q
        mujoco.mj_forward(self.m, d)

    def go_to_spot(self, name: str):
        import terrain_map as tmm
        for sid, _, text, x, y in tmm.spots():
            if sid == name and self.tmap is not None:
                self.spot, self.slider = (sid, x, y), np.zeros(3)
                self.do_reset()
                self.note("Đặt robot ở: " + text)

    def do_reset(self, then: str | None = None):
        s = self.sim
        s.level = float(self.k["rand"])
        s.reset()
        self.place()
        s.noise_scale, s.push_scale = self.k["noise"], self.k["kick"]
        lag = self.k["lag_ms"]
        self.set_lag(lag)
        self.apply_friction()
        if self.quad is not None:
            self.quad.reset()
        self.push_left, self.fallen, self.fall_t = 0, False, 0.0
        self.rec_from, self.catch_t = None, None
        self.d.xfrc_applied[:] = 0.0
        self._reset_filters()
        self.enter_stand4(after=then)
        self.ramp_t = 10.0 if then is None else 0.0
        self.note("Đặt lại tư thế 4 chân" + (f" (ngẫu nhiên hoá x{s.level:g})" if s.level > 0 else ""))

    def load_biped(self, path: str):
        try:
            npz = ev.export_npz(ev.find_ckpt(path))
            self.sim.actor = ev.Actor(npz)
            self.deploy = self._deploy_into_sim(path)
            self.biped_name = _rel(path)
            self.note("Policy 2 chân: " + self.biped_name)
            if self.mode in ("biped", "sit"):
                self.do_reset(then="biped")
        except Exception as e:
            self.note(f"Không nạp được {path}: {e}")

    def load_quad(self, path: str):
        try:
            q = QuadWalk(path)
        except Exception as e:
            self.note(f"Không nạp được {path}: {e}")
            return
        self.quad, self.quad_err = q, ""
        self.note("Policy 4 chân: " + q.name + (f" (lọc lệnh β={q.act_filter:g})" if q.act_filter < 1.0 else ""))
        if self.mode == "quad":
            self.do_reset(then="quad")      # compare policies from the same start

    # ---------- commands ----------
    def user_cmd(self) -> np.ndarray:
        fam = self.family()
        lim = LIMITS[fam]
        if self.prog == "strafe" and fam == "quad":
            sched = STRAFE_DEMO
            self.demo_t += STEP
            if self.demo_t >= sched[self.demo_i][0]:
                self.demo_t, self.demo_i = 0.0, (self.demo_i + 1) % len(sched)
            c = np.array(sched[self.demo_i][1:], dtype=np.float64)
        elif self.prog == "demo" and fam in DEMO:
            sched = DEMO[fam]
            ready = fam == "quad" or (self.mode == "biped" and self.sim.t > biped_ref.T_UP + 0.3)
            if ready:
                self.demo_t += STEP
                if self.demo_t >= sched[self.demo_i][0]:
                    self.demo_t, self.demo_i = 0.0, (self.demo_i + 1) % len(sched)
            c = np.array(sched[self.demo_i][1:], dtype=np.float64)
        else:
            c = self.slider.copy()
        keys = self.keys_page | self.keys_mj
        kc = KEY_CMD.get(fam)
        if kc and keys:
            c[:] = 0.0
            c[0] += kc[0] * ("up" in keys) - kc[1] * ("down" in keys)
            c[1] += kc[3] * ("s_left" in keys) - kc[3] * ("s_right" in keys)
            c[2] += kc[2] * ("left" in keys) - kc[2] * ("right" in keys)
        return np.array([np.clip(c[0], lim[0], lim[1]), np.clip(c[1], lim[2], lim[3]), np.clip(c[2], lim[4], lim[5])])

    def push(self, direction, N: float, ms: float):
        fwd, lat = self.heading()
        if isinstance(direction, (int, float)):
            a = float(direction)
            vec = fwd * math.cos(a) + lat * math.sin(a)
        else:
            vec = {"fwd": fwd, "back": -fwd, "left": lat, "right": -lat}[direction]
        self.push_F = np.array([vec[0], vec[1], 0.0]) * float(N)
        self.push_left = max(1, int(round(float(ms) / 1000.0 / STEP)))

    # ---------- events from the web page ----------
    def handle(self, e: dict):
        op = e.get("op")
        if op == "mode":
            self.request_mode(str(e.get("mode")))
        elif op == "reset":
            self.do_reset()
        elif op == "spot":
            self.go_to_spot(str(e.get("name")))
        elif op == "slider":
            self.slider = np.array([float(e.get("vx", 0)), float(e.get("vy", 0)), float(e.get("wz", 0))])
        elif op == "key":
            (self.keys_page.add if e.get("down") else self.keys_page.discard)(str(e.get("key")))
        elif op == "program":
            self.prog, self.demo_i, self.demo_t = str(e.get("name", "manual")), 0, 0.0
            if self.prog == "strafe":
                if self.mode != "quad":
                    self.request_mode("quad")
                self.note("Kịch bản đi ngang: dừng → sang trái → dừng → sang phải (lặp lại)")
        elif op == "push":
            self.push(e.get("dir", "fwd"), e.get("N", self.k["push_N"]), e.get("ms", self.k["push_ms"]))
        elif op == "pause":
            self.paused = not self.paused
        elif op == "policy":
            self.load_biped(str(e.get("path")))
        elif op == "quad_policy":
            self.load_quad(str(e.get("path")))
        elif op == "calib":
            act = str(e.get("act", ""))
            if act == "enter":
                self.request_mode("calib")
            elif act == "exit":
                self.enter_stand4()
            elif act == "pose":
                which = str(e.get("which", "zero"))
                if self.mode != "calib":
                    self.request_mode("calib")
                if which == "zero":
                    self.calib_q[:] = 0.0
                    self.note("Calib: đưa cả 12 khớp về góc 0 chuẩn (đứng tự nhiên)")
                elif which == "mount90":
                    self.calib_q[:] = np.array(CALIB_MOUNT_90, dtype=np.float64)
                    self.note("Calib: góc lắp 90° (vai 0°, hông -44.34° thẳng đứng, gối -2.48° vuông góc chữ L)")
                elif which == "mid1500":
                    cpr = self._counts_per_rad()
                    for j in range(12):
                        sgn = 1 if int(self.calib_cfg["sign"][j]) >= 0 else -1
                        z = int(self.calib_cfg["zero"][j])
                        self.calib_q[j] = float(np.clip(sgn * (1500 - z) / cpr, bo.LO[j], bo.HI[j]))
                    self.note("Calib: đưa tất cả về xung 1500 (tâm cơ khí 270°)")
            elif act == "set_q":
                j = int(e.get("j", -1))
                deg = float(e.get("deg", 0.0))
                if 0 <= j < 12:
                    if self.mode != "calib":
                        self.request_mode("calib")
                    self.calib_q[j] = float(np.clip(math.radians(deg), bo.LO[j], bo.HI[j]))
            elif act == "jog":
                j = int(e.get("j", -1))
                ddeg = float(e.get("ddeg", 0.0))
                if 0 <= j < 12:
                    if self.mode != "calib":
                        self.request_mode("calib")
                    self.calib_q[j] = float(np.clip(self.calib_q[j] + math.radians(ddeg), bo.LO[j], bo.HI[j]))
            elif act == "cfg":
                j = int(e.get("j", -1))
                if 0 <= j < 12:
                    if "id" in e:
                        self.calib_cfg["id"][j] = int(np.clip(int(e["id"]), 0, 254))
                    if "sign" in e:
                        self.calib_cfg["sign"][j] = -1 if int(e["sign"]) < 0 else 1
                    if "zero" in e:
                        self.calib_cfg["zero"][j] = int(np.clip(int(e["zero"]), 500, 2500))
                if "rangeDeg" in e:
                    self.calib_cfg["rangeDeg"] = int(np.clip(int(e["rangeDeg"]), 90, 360))
            elif act == "set_zero_here":
                j = int(e.get("j", -1))
                cpr = self._counts_per_rad()
                js = range(12) if j < 0 else ([j] if 0 <= j < 12 else [])
                for k in js:
                    sgn = 1 if int(self.calib_cfg["sign"][k]) >= 0 else -1
                    cur_cnt = int(round(int(self.calib_cfg["zero"][k]) + sgn * float(self.d.qpos[7 + k]) * cpr))
                    self.calib_cfg["zero"][k] = int(np.clip(cur_cnt, 500, 2500))
                    self.calib_q[k] = 0.0
                self.note("Calib: đã ghi nhận góc hiện tại làm mốc 0" + (f" (khớp {j})" if j >= 0 else " (cả 12 khớp)"))
            elif act == "save":
                self._save_calib_cfg()
                self.note(f"Đã lưu calib vào {os.path.basename(CALIB_FILE)}")
            elif act == "reset_cfg":
                self.calib_cfg = {"rangeDeg": 270, "id": list(range(1, 13)), "sign": [1] * 12, "zero": [1500] * 12}
                self.note("Đã đặt lại bảng calib mặc định (tâm 1500)")
        elif op == "set":
            key, val = str(e.get("key")), e.get("value")
            if key not in self.k:
                return
            if isinstance(self.k[key], str):
                if (key, str(val)) in {("on_fall", "recover"), ("on_fall", "reset"), ("on_fall", "none"),
                                       ("fall_rule", "firmware"), ("fall_rule", "sim")}:
                    self.k[key] = str(val)
                return
            self.k[key] = bool(val) if isinstance(self.k[key], bool) else float(val)
            if key == "noise":
                self.sim.noise_scale = self.k["noise"]
            elif key == "kick":
                self.sim.push_scale = self.k["kick"]
            elif key == "lag_ms":
                self.set_lag(self.k["lag_ms"])
            elif key == "friction":
                self.apply_friction()
            elif key in ("slope_p", "slope_r"):
                self.apply_slope()
            elif key == "autopush" and self.k["autopush"]:
                self.next_auto_push = self.t + 1.0

    # ---------- one 20 ms step ----------
    def servo_steps(self, tgt: np.ndarray):
        s, m, d = self.sim, self.m, self.d
        s.tgt = tgt
        for k in range(bo.DEC):
            s.lag.append(s.tgt)
            target = s.lag.pop(0)
            v = np.clip(d.qvel[6:18], -bo.NOLOAD, bo.NOLOAD)
            eff = s.kp * (target - d.qpos[7:19]) - s.kd * v
            d.ctrl[:] = np.clip(eff, np.maximum(s.tau * (-1 - v / bo.NOLOAD), -s.tau), np.minimum(s.tau * (1 - v / bo.NOLOAD), s.tau))
            mujoco.mj_step(m, d)
            s.q_sub[k] = d.qpos[7:19]
            s.tau_sub[k] = d.ctrl

    def tick(self):
        s, d = self.sim, self.d
        cmd = self.user_cmd()
        self.cmd_now = cmd
        # external forces: the push button, random pushes, continuous force noise
        if self.k["autopush"] and self.t >= self.next_auto_push:
            self.push(self.rng.uniform(0, 2 * math.pi), self.k["push_N"], self.k["push_ms"])
            self.next_auto_push = self.t + self.rng.uniform(3.0, 6.0)
        tau_c = 0.3
        self.fn += -self.fn / tau_c * STEP + self.k["fnoise"] * math.sqrt(2 * STEP / tau_c) * self.rng.normal(size=2)
        F = np.array([self.fn[0], self.fn[1], 0.0])
        if self.push_left > 0:
            F = F + self.push_F
        d.xfrc_applied[self.base, :3] = F
        self.F_now = F

        if self.mode == "stand4":
            self.ramp_t += STEP
            k = min(self.ramp_t / biped_ref.SIT_RAMP_S, 1.0)
            k = k * k * (3 - 2 * k)
            q0 = biped_ref.ref_state(0.0)[0].astype(np.float64)
            raw = self.ramp_from + (q0 - self.ramp_from) * k
            # ramp done and nothing to follow: keep the body level and all four feet on the ground, as in the walking mode
            level = self.k["vmc"] and self.after is None and self.ramp_t > biped_ref.SIT_RAMP_S + 0.3
            if level:
                nz = self.k["noise"]
                g = -self.mat()[6:9] + self.rng.uniform(-0.02, 0.02, 3) * nz
                w = d.qvel[3:6] + self.rng.uniform(-0.03, 0.03, 3) * nz
                if not self.s4_on:
                    self.s4_on = True
                    self.s4.start(s.tgt, g)
                if math.hypot(g[0], g[1]) < vmc_mod.STAND4_MAX_TILT:
                    if self.k["feel"]:
                        self.s4.feel(s.lag[0], d.qpos[7:19] + self.rng.uniform(-0.01, 0.01, 12) * nz, STEP)
                    raw = self.s4.step(g, w, STEP, home=True)
                else:
                    raw = s.tgt.copy()
            else:
                self.s4_on = False
            tgt = np.clip(np.clip(raw, s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI)
            self.servo_steps(tgt)
            if s.slope_ff and self.ramp_t > 1.0:        # standing still on 4 legs: measure the ground slope
                nz = self.k["noise"]
                s.slope_est.quiet(-self.mat()[6:9] + self.rng.uniform(-0.02, 0.02, 3) * nz,
                                  d.qpos[7:19] + s.q_bias + self.rng.uniform(-0.01, 0.01, 12) * nz, STEP)
            # pushed over while holding the 4-leg pose, or left sitting on its rear after a sit-down
            tipped = self.mat()[8] < (biped_ref.SIT_UP_MIN if self.ramp_t > biped_ref.SIT_RAMP_S + 0.2 else 0.5)
            self.fall_t = self.fall_t + STEP if tipped else 0.0
            if tipped and self.k["on_fall"] == "recover" and self.quad is not None:
                self.start_recover("4 chân")
            elif tipped and self.k["on_fall"] == "reset" and self.fall_t > 1.5:
                self.do_reset()
            elif self.after and self.ramp_t >= (1.9 if s.slope_ff and self.after == "biped" else 1.2):
                after, self.after = self.after, None
                if after == "biped":
                    if self.four_legs_ok():
                        self.start_biped()
                    else:
                        self.note("Robot không đứng vững 4 chân, chưa đứng dậy được")
                elif after == "quad" and self.quad is not None:
                    self.quad.reset()
                    self.mode = "quad"
                elif after == "lie":
                    self.mode, self.lie_k, self.lie_dir = "lie", 0.0, 1
        elif self.mode == "calib":
            # Hold robot gently on an invisible test stand in MuJoCo so user can inspect any joint angle freely!
            d.qpos[0:3] = [0.0, 0.0, 0.28]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qvel[0:6] = 0.0
            raw = np.clip(self.calib_q, bo.LO, bo.HI)
            tgt = np.clip(np.clip(raw, s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI)
            self.servo_steps(tgt)
            d.qpos[0:3] = [0.0, 0.0, 0.28]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qvel[0:6] = 0.0
            mujoco.mj_forward(self.m, d)
        elif self.mode == "lie":
            self.lie_k = float(np.clip(self.lie_k + self.lie_dir * STEP / vmc_mod.LIE_T, 0.0, 1.0))
            raw = vmc_mod.lie_targets(self.lie_k)
            self.servo_steps(np.clip(np.clip(raw, s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI))
            if self.mat()[8] < 0.5 and self.k["on_fall"] == "recover" and self.quad is not None:
                self.start_recover("đang nằm")
            elif self.lie_dir < 0 and self.lie_k <= 0.0:
                after = self.after or "stand4"
                self.enter_stand4(after=after if after != "stand4" else None)
        elif self.mode == "quad":
            catching = self._catching()
            self.quad.lift_on, self.quad.turn_on, self.quad.feel_on = (bool(self.k[n]) for n in ("rear_lift", "turn_sh", "feel"))
            raw = self.quad.target(d, cmd, self.k["noise"], self.rng, expert=not catching, tgt_now=s.tgt.copy(),
                                   use_vmc=bool(self.k["vmc"]) and not catching, tgt_act=s.lag[0].copy())
            if catching:            # firmware tick(): front legs to the standing pose, rear legs hold, obs 'last' matches
                q = self.quad
                raw = raw.copy()
                raw[0:6], raw[6:12] = 0.0, s.tgt[6:12]
                blend = float(np.clip((0.80 - self.mat()[8]) / 0.35, 0.0, 1.0))
                q.last = np.clip(raw / (q.act_scale + blend * (q.rec_scale - q.act_scale)), -1.0, 1.0).astype(np.float32)
            tgt = np.clip(np.clip(raw, s.tgt - self.quad.vmax * STEP, s.tgt + self.quad.vmax * STEP), self.quad.lo, self.quad.hi)
            self.servo_steps(tgt)
            self._watch_quad_fall()
        elif self.mode == "biped":
            ok = self._fw_ok(s.step(float(cmd[0]), float(cmd[2])))
            self._fall_logic(ok)
        elif self.mode == "sit":
            m = self.mat()
            th = math.atan2(m[6], m[8])
            if s.t_rate > 0:                # stop stepping first (already on the way up: turn round at once)
                moving = abs(s.cmd[0]) > biped_ref.MOVE_VX or abs(s.cmd[2]) > biped_ref.MOVE_WZ
                calm = (abs(th - biped_ref.ref_state(s.t)[1]) < biped_ref.SIT_CALM[0]
                        and abs(float(d.qvel[4])) < biped_ref.SIT_CALM[1])
                self.sit_still = self.sit_still + STEP if calm and not moving else 0.0
                self.sit_wait = 0.0 if moving else self.sit_wait + STEP
                if self.sit_still >= biped_ref.SIT_SETTLE or self.sit_wait >= biped_ref.SIT_WAIT or s.t < biped_ref.T_UP:
                    s.t = min(s.t, biped_ref.T_UP)
                    s.t_rate = biped_ref.sit_rate(th, float(biped_ref.ref_state(s.t)[1]))
            elif self.land_t is None:
                # Pace downward table with actual body pitch so reference never runs ahead and tips the robot back
                s.t_rate = biped_ref.sit_rate(th, float(biped_ref.ref_state(s.t)[1]))
            if s.t_rate < 0 and (s.t <= biped_ref.SIT_T or th < 0.56) and self.land_t is None:
                # front feet on or near the ground (asked to sit at the very start): straight to the 4-leg ramp
                self.land_t = 0.0 if s.t > biped_ref.SIT_LAND_FROM else biped_ref.SIT_LAND_S
                self.land_from = s.tgt.copy()
            if self.land_t is None:
                self._fall_logic(self._fw_ok(s.step(0.0, 0.0, allow_catch=False)))
            elif self.land_t < biped_ref.SIT_LAND_S - 1e-6 or self.fallen:
                self.land_t += STEP
                u_l = min(self.land_t / max(biped_ref.SIT_LAND_S, 1e-3), 1.0)
                u_l = u_l * u_l * (3.0 - 2.0 * u_l)
                raw_l = getattr(self, "land_from", s.tgt) + (biped_ref.sit_land_pose() - getattr(self, "land_from", s.tgt)) * u_l
                self.servo_steps(np.clip(np.clip(raw_l, s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI))
                self._fall_logic(self.mat()[8] > 0.5)
            else:
                s.t_rate, self.land_t = 1.0, None
                after = self.after or "stand4"
                self.enter_stand4(after=after if after != "stand4" else None)      # ramps to the 4-leg pose in SIT_RAMP_S
                self.note("Đã đặt chân trước xuống, về tư thế 4 chân")
        if self.push_left > 0:
            self.push_left -= 1
        q = d.qpos[7:19]                        # load share of each foot from the servo angle errors (page display)
        f = np.array([max(vmc_mod.leg_load(s.tgt[3 * i + 1], s.tgt[3 * i + 2], q[3 * i + 1], q[3 * i + 2]), 0.0) for i in range(4)])
        if f.sum() > 1e-3:
            self.load += STEP / (0.1 + STEP) * (f / f.sum() - self.load)
        self.t += STEP

    def _fw_ok(self, ok_sim: bool) -> bool:
        """2-leg fall test. 'firmware' = robot.cpp checkSafety in ST_HIND: pitch off the stand-up table by more than
        HIND_TILT_MAX or lateral gravity above HIND_ROLL_MAX. The robot cannot see its height, so the sim's own height /
        body-contact tests are not used (a sunk robot keeps running, as it would for real). 'sim' = eval_biped_sole."""
        if self.k["fall_rule"] != "firmware":
            return ok_sim
        m = self.sim.mat
        theta = math.atan2(m[6], m[8])
        return not (abs(theta - biped_ref.ref_state(self.sim.t)[1]) > FW_TILT_MAX or abs(m[7]) > FW_ROLL_MAX)

    def _catching(self) -> bool:
        """robot.cpp catch after a 2-leg fall: the keyframes are made for a 4-leg robot lying on its side / back; on a robot
        still on its hind legs and tipping forward the S2 pose kicks the rear legs and flips it onto its back. So first the
        front legs reach the standing pose to catch the body, until landed (up > 0.85), on the back / side, or 1 s."""
        if self.catch_t is None:
            return False
        m = self.mat()
        if self.catch_t < CATCH_TIME and CATCH_UP_LO < m[8] < CATCH_UP_HI and abs(m[7]) < CATCH_GY:
            self.catch_t += STEP
            return True
        self.catch_t = None
        return False

    def _fall_logic(self, ok: bool):
        if ok:
            self.fall_t, self.fallen = 0.0, False
            return
        if not self.fallen:
            self.falls += 1
            self.note(f"NGÃ ở t = {self.sim.t:.1f} s của chuỗi 2 chân")
        self.fallen = True
        self.fall_t += STEP
        if self.k["on_fall"] == "recover" and self.quad is not None:
            self.start_recover("2 chân", counted=True)
        elif self.k["on_fall"] == "reset" and self.fall_t > 1.5:
            self.do_reset(then="biped" if self.mode == "biped" else None)

    def start_recover(self, src: str, counted: bool = False):
        """Fallen: hand over to the 4-leg policy with its keyframe self-recovery, as the robot should do (no reset).
        Servo targets continue from where they are, rate limited, so the get-up starts from the real fallen pose."""
        if not counted:
            self.falls += 1
        self.quad.reset()
        self.mode, self.after, self.fallen, self.fall_t = "quad", None, False, 0.0
        self.slider = np.zeros(3)
        if self.prog in ("demo", "strafe"):
            self.prog = "manual"
        self.rec_from, self.stable_t = self.t, 0.0
        self.catch_t = 0.0 if src == "2 chân" else None          # firmware onFall(): catch only after a 2-leg fall
        self.note(f"NGÃ ({src}) → tự đứng dậy bằng policy 4 chân + keyframe, như robot thật")

    def _watch_quad_fall(self):
        """Count falls / time the get-up while the 4-leg policy drives (it recovers by itself). Up again = standing
        upright on 4 legs for 0.5 s without the keyframes (a robot tipping over can pass through 'level' on its way)."""
        up, z = self.mat()[8], self.base_z()
        ok = up > 0.9 and z > 0.15 and not self.quad.expert_on
        self.stable_t = getattr(self, "stable_t", 0.0) + STEP if ok else 0.0
        if self.rec_from is None and (up < 0.6 or self.quad.expert_on):
            self.falls += 1
            self.rec_from = self.t
            self.note("NGÃ (4 chân) → tự đứng dậy")
        elif self.rec_from is not None and self.stable_t >= 0.5:
            self.rec_last, self.rec_from = max(0.0, self.t - 0.5 - self.rec_from), None
            self.note(f"Đã tự đứng dậy sau {self.rec_last:.1f} s")

    # ---------- monitor ----------
    def state_text(self) -> str:
        s = self.sim
        if self.fallen:
            return "NGÃ"
        if self.mode == "calib":
            return "Calib Servo (kê robot trên giá ảo, tự do chỉnh từng khớp)"
        if self.mode == "stand4":
            return "Chuyển về tư thế 4 chân" if self.ramp_t < 1.0 else ("Đứng 4 chân" + (" (chờ đứng dậy)" if self.after == "biped" else ""))
        if self.mode == "lie":
            return "Đang nằm nghỉ" if self.lie_k >= 1.0 else ("Đang nằm xuống" if self.lie_dir > 0 else "Đang đứng dậy từ tư thế nằm")
        if self.mode == "quad":
            if self.catch_t is not None:
                return "Ngã từ 2 chân: duỗi chân trước đỡ thân (firmware)"
            if self.quad.expert_on:
                return "Tự đứng dậy sau ngã (keyframe)"
            if self.quad.vmc_on:
                dz = self.quad.vmc_ctl.dz * 1000.0
                return "Đứng 4 chân (VMC giữ thân phẳng, chân FL FR RL RR %+.0f %+.0f %+.0f %+.0f mm)" % tuple(dz)
            if self.quad.walk_level:
                lvl = f" (VMC giữ roll: trái/phải {1000 * self.quad.wl.D:+.0f}/{-1000 * self.quad.wl.D:+.0f} mm)"
            elif self.quad.trot_residual and self.k["vmc"]:
                lvl = f" (VMC 2 trục: P {1000 * self.quad.wvmc.Dp:+.0f} / R {1000 * self.quad.wvmc.Dr:+.0f} mm)"
            else:
                lvl = ""
            if abs(float(self.quad.cmd[1])) > 0.02 and abs(float(self.quad.cmd[0])) <= 0.02 and abs(float(self.quad.cmd[2])) <= 0.05:
                act_txt = "Đi ngang sang trái" if self.quad.cmd[1] > 0 else "Đi ngang sang phải"
            else:
                act_txt = "Đi 4 chân" if np.abs(self.quad.cmd).max() > 0.02 else "Đứng 4 chân (policy)"
            return act_txt + lvl
        if self.mode == "sit":
            return ("Ngồi xuống: duỗi chân trước đỡ" if self.land_t is not None else
                    "Ngồi xuống: dừng bước" if s.t_rate > 0 else f"Ngồi xuống: hạ người ({s.t:.1f} s)")
        if s.t < biped_ref.T_SIT:
            return f"Chuẩn bị: ngồi lùi ({s.t:.1f}/{biped_ref.T_UP:.1f} s)"
        if s.t < biped_ref.T_LIFT:
            return f"Nhấc và gập chân trước ({s.t:.1f}/{biped_ref.T_UP:.1f} s)"
        if s.t < biped_ref.T_UP:
            return f"Đứng dậy ({s.t:.1f}/{biped_ref.T_UP:.1f} s)"
        return "Đi 2 chân" if s.gait != 0.0 else "Đứng 2 chân"

    def progress(self):
        """0..1 through a change of posture (progress bar on the page), None when there is none."""
        s = self.sim
        if self.mode == "lie" and (self.lie_dir < 0 or self.lie_k < 1.0):
            return round(self.lie_k if self.lie_dir > 0 else 1.0 - self.lie_k, 2)
        if self.mode == "stand4" and self.ramp_t < 1.2:
            return round(self.ramp_t / 1.2, 2)
        if self.mode == "biped" and s.t < biped_ref.T_UP:
            return round(s.t / biped_ref.T_UP, 2)
        if self.mode == "sit":
            return round(1.0 - s.t / biped_ref.T_UP, 2) if s.t_rate < 0 else 0.0
        return None

    def warp_now(self) -> float:
        if self.mode == "stand4" and self.s4_on:
            return self.s4.warp
        return self.quad.vmc_ctl.warp if self.mode == "quad" and self.quad.vmc_on else 0.0

    def moving_now(self) -> bool:
        """Intended motion (gait, stand-up, ramps, recovery) plus 1.5 s to settle: the shaking monitor then only counts
        oscillation above 9 Hz; standing still it counts everything above 1.5 Hz."""
        s = self.sim
        if self.mode == "biped":
            mv = s.gait != 0.0 or s.t < biped_ref.T_UP + 0.5
        elif self.mode == "quad":
            mv = bool(np.abs(self.quad.cmd).max() > 0.02 or self.quad.expert_on)
        elif self.mode == "sit":
            mv = True
        elif self.mode == "calib":
            mv = False
        elif self.mode == "lie":
            mv = 0.0 < self.lie_k < 1.0
        else:
            mv = self.ramp_t < 1.3
        if mv or self.fallen or self.push_left > 0:
            self.moved_t = self.t
        return self.t - getattr(self, "moved_t", -10.0) < 1.5

    def update_monitor(self):
        s, d = self.sim, self.d
        q_sub, tau_sub = s.q_sub.copy(), s.tau_sub.copy()
        y_lo, self.zi_lo = sosfilt(self.sos_lo, q_sub, axis=0, zi=self.zi_lo)
        y_hi, self.zi_hi = sosfilt(self.sos_hi, q_sub, axis=0, zi=self.zi_hi)
        y_t, self.zi_t = sosfilt(self.sos_hi, tau_sub, axis=0, zi=self.zi_t)
        a = 0.04                                         # ~0.5 s window
        self.ms_lo += a * ((y_lo ** 2).mean(0) - self.ms_lo)
        self.ms_hi += a * ((y_hi ** 2).mean(0) - self.ms_hi)
        self.ms_t += a * ((y_t ** 2).mean(0) - self.ms_t)
        moving = self.moving_now()
        if moving:                      # an intended motion must not count as shaking once the robot stands / lies still
            self.ms_lo[:] = self.ms_hi
        jit = np.degrees(np.sqrt(self.ms_hi if moving else self.ms_lo))
        tjit = np.sqrt(self.ms_t)
        pk = np.abs(tau_sub).max(0)
        self.pk_hold = np.maximum(pk, self.pk_hold * 0.98)
        m = self.mat()
        pitch = math.degrees(math.atan2(m[6], m[8]))
        roll = math.degrees(math.asin(max(-1.0, min(1.0, m[7]))))
        fwd, lat = self.heading()
        yaw = math.degrees(math.atan2(fwd[1], fwd[0]))
        v = d.qvel[0:2]
        contacts = [False] * 4
        for i in range(d.ncon):
            c = d.contact[i]
            for g, o in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if o in self.floor and g in self.feet:
                    contacts[self.feet.index(g)] = True
        tgt = s.tgt
        q = d.qpos[7:19]
        tau = tau_sub.mean(0)
        body = {"pitch": pitch, "roll": roll, "yaw": yaw, "z": self.base_z(), "vfwd": float(v @ fwd), "vlat": float(v @ lat),
                "wz": float(d.qvel[5])}
        cmd_eff = self.quad.cmd_eff.tolist() if self.mode == "quad" else [float(s.cmd[0]), 0.0, float(s.cmd[2])] if self.family() == "biped" else [0, 0, 0]
        cpr = self._counts_per_rad()
        calib_counts = [int(round(int(self.calib_cfg["zero"][i]) + (1 if int(self.calib_cfg["sign"][i]) >= 0 else -1) * float(q[i]) * cpr)) for i in range(12)]
        snap = {
            "t": round(self.t, 2), "mode": self.mode, "family": self.family(), "state": self.state_text(), "paused": self.paused,
            "prog": self.prog, "fallen": self.fallen, "cmd": self.cmd_now.tolist(), "cmd_eff": cmd_eff, "body": body,
            "contacts": contacts, "load": self.load.round(3).tolist(), "warp_mm": round(1000 * self.warp_now(), 1), "moving": moving, "limits": LIMITS[self.family()],
            "slider": self.slider.tolist(), "after": self.after, "progress": self.progress(),
            "calib": {"cfg": self.calib_cfg, "q_deg": np.degrees(self.calib_q).round(2).tolist(), "counts": calib_counts,
                      "lo_deg": np.degrees(bo.LO).round(1).tolist(), "hi_deg": np.degrees(bo.HI).round(1).tolist(),
                      "mount90_deg": [round(math.degrees(v), 2) for v in CALIB_MOUNT_90]},
            "joints": {"tgt": np.degrees(tgt).round(2).tolist(), "q": np.degrees(q).round(2).tolist(),
                       "qd": np.degrees(d.qvel[6:18]).round(1).tolist(), "tau": tau.round(3).tolist(),
                       "tau_pk": self.pk_hold.round(3).tolist(), "jit": jit.round(3).tolist(), "tjit": tjit.round(3).tolist()},
            "push": {"active": self.push_left > 0, "F": float(np.linalg.norm(self.F_now[:2]))},
            "falls": {"n": self.falls, "last": self.rec_last,
                      "now": None if self.rec_from is None else round(self.t - self.rec_from, 1)},
            "knobs": self.k, "msg": self.msg if self.t - self.msg_t < 8.0 else "",
            "map": self.map_info(),
            "info": {"biped": self.biped_name, "deploy": self.deploy, "quad": self.quad.name if self.quad else None,
                     "quad_err": self.quad_err, "quad_path": os.path.abspath(os.path.join(HERE, self.quad.name)) if self.quad else "",
                     "quad_filter": self.quad.act_filter if self.quad else 1.0,
                     "mass": round(self.mass, 3), "tau_max": TAU_MAX, "torsion": TORSION[0],
                     "lag_n": s.lag_n, "level": s.level, "names": NAMES, "geom": GEOM, "act_filter": s.act_filter, "front_res": s.front_res},
        }
        self.seq += 1
        sample = [self.seq, round(self.t, 2), round(pitch, 2), round(roll, 2), round(float(d.qpos[2]), 4), round(body["vfwd"], 3),
                  round(body["wz"], 3), round(float(self.cmd_now[0]), 3), round(float(self.cmd_now[2]), 3)]
        sample += tau.round(3).tolist() + np.degrees(q).round(2).tolist() + np.degrees(tgt).round(2).tolist()
        with self.lock:
            self.snap = snap
            self.hist.append(sample)

    # ---------- MuJoCo window ----------
    def mj_keys(self):
        if sys.platform != "win32":
            return
        import ctypes
        u = ctypes.windll.user32
        # Is our own window in front? Compare process ids: asking for the title of a window of this process waits for its
        # thread, i.e. for a whole drawn frame, and slowed the simulation down to 0.1x on the terrain map.
        pid = ctypes.c_ulong(0)
        u.GetWindowThreadProcessId(ctypes.c_void_p(u.GetForegroundWindow()), ctypes.byref(pid))
        self.keys_mj.clear()
        if pid.value != os.getpid():
            return
        for name, vk in (("left", 0x25), ("up", 0x26), ("right", 0x27), ("down", 0x28),
                         ("s_left", 0x41), ("s_left", 0x51), ("s_right", 0x44), ("s_right", 0x45)):
            if u.GetAsyncKeyState(vk) & 0x8000:
                self.keys_mj.add(name)

    def map_info(self):
        """Terrain map legend for the page: where each lane is (None without --terrain_map)."""
        if self.tmap is None:
            return None
        import terrain_map as tmm
        x, y = float(self.d.qpos[0]), float(self.d.qpos[1])
        lanes = [{"y": lane * tmm.PITCH, "text": tmm.LEGEND_VI[name]} for name, lane in tmm.LANES]
        here = min(lanes, key=lambda L: abs(L["y"] - y))
        on = abs(here["y"] - y) < tmm.TILE / 2 and tmm.X0 <= x <= tmm.X0 + 3 * tmm.TILE + 2 * tmm.AISLE
        return {"spots": [list(s[:3]) for s in tmm.spots()], "spot": self.spot[0], "lanes": lanes, "x": round(x, 2), "y": round(y, 2), "ground_cm": round(100 * self.tmap.height_at(x, y), 1),
                "here": here["text"] if on else "lối đi phẳng"}

    def draw_push(self, viewer):
        scn = viewer.user_scn
        if scn is None:
            return
        with viewer.lock():
            scn.ngeom = 0
            if self.tmap is not None:           # lane / tile names above the terrain map
                for x, y, z, text in self.tmap.labels:
                    if scn.ngeom >= scn.maxgeom - 1:
                        break
                    g = scn.geoms[scn.ngeom]
                    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LABEL, np.zeros(3), np.array([x, y, z]), np.eye(3).ravel(),
                                        np.array([1.0, 1.0, 1.0, 1.0], np.float32))
                    g.label = text
                    scn.ngeom += 1
            F = self.F_now if hasattr(self, "F_now") else np.zeros(3)
            n = float(np.linalg.norm(F[:2]))
            if n < 0.5:
                return
            p0 = self.d.xipos[self.base].copy()
            p1 = p0 - F / n * min(0.06 + n * 0.006, 0.5)         # the arrow points at the body from where the push comes
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                                np.array([1.0, 0.25, 0.15, 0.9], np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.012, p1, p0)
            g.label = f"{n:.0f} N"
            scn.ngeom += 1

    def run(self):
        with mujoco.viewer.launch_passive(self.m, self.d) as v:
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.4, 125.0, -15.0
            self.F_now = np.zeros(3)
            while v.is_running():
                t0 = time.perf_counter()
                while not self.events.empty():
                    try:
                        self.handle(self.events.get_nowait())
                    except Exception as e:
                        self.note(f"Lỗi lệnh: {e}")
                self.mj_keys()
                if not self.paused:
                    self.tick()
                    self.update_monitor()
                elif self.seq == 0:
                    self.update_monitor()
                else:
                    with self.lock:
                        self.snap["paused"] = True
                if not v.is_running():          # window closed during this step: drawing into it crashed the process
                    break
                self.draw_push(v)
                v.cam.lookat[:] = [self.d.qpos[0], self.d.qpos[1], self.d.qpos[2]]
                v.sync()
                time.sleep(max(0.0, STEP / max(self.k["speed"], 0.05) - (time.perf_counter() - t0)))


def make_handler(panel: Panel):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code: int, body, ctype: str):
            b = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                with open(PAGE_FILE, "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
            elif u.path == "/api/state":
                since = int(parse_qs(u.query).get("since", ["-1"])[0])
                with panel.lock:
                    snap = panel.snap
                    hist = [h for h in panel.hist if h[0] > since] if since >= 0 else list(panel.hist)
                self._send(200, json.dumps({"snap": snap, "hist": hist}), "application/json")
            elif u.path == "/api/ckpts":
                self._send(200, json.dumps({"biped": biped_choices(), "quad": quad_choices()}), "application/json")
            else:
                self._send(404, "not found", "text/plain")

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                self._send(400, '{"ok":false}', "application/json")
                return
            panel.events.put(body)
            self._send(200, '{"ok":true}', "application/json")

    return H


PAGE_FILE = os.path.join(HERE, "sim_panel.html")        # read on every page load: edit the page, then press F5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--biped", default=DEFAULT_BIPED, help="biped_walk checkpoint (.pt) or run directory")
    ap.add_argument("--quad", default=DEFAULT_QUAD, help="4-leg walk policy (model.pt); '' to disable")
    ap.add_argument("--port", type=int, default=8771)
    ap.add_argument("--no_torsion", action="store_true", help="rear facets without torsional friction (MuJoCo default)")
    ap.add_argument("--no_browser", action="store_true")
    ap.add_argument("--terrain_map", action="store_true", help="terrain test map (terrain_map.py) instead of the flat floor")
    ap.add_argument("--map_seed", type=int, default=7, help="random bumps / blocks of the terrain map")
    args = ap.parse_args()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if args.no_torsion:
        TORSION[0] = 0.0
    args.tmap = None
    if args.terrain_map:                        # height field added to the model before it is compiled
        import terrain_map
        args.tmap = terrain_map.TerrainMap(args.map_seed)
        bo.TERRAIN_HOOK = args.tmap.add_to_spec
    panel = Panel(args)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(panel))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"[panel] {url}  (biped {panel.biped_name}, quad {panel.quad.name if panel.quad else 'off'})", flush=True)
    if not args.no_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        panel.run()
    finally:
        srv.shutdown()
    sys.stdout.flush()
    os._exit(0)                                 # the OpenGL clean-up at interpreter exit sometimes ends in a segfault


if __name__ == "__main__":
    main()
