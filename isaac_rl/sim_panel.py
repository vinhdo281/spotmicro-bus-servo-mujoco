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
LIMITS = {"stand4": [0, 0, 0, 0, 0, 0], "biped": [-0.08, 0.15, 0.0, 0.0, -0.5, 0.5], "quad": [-0.35, 0.45, -0.2, 0.2, -0.8, 0.8]}
KEY_CMD = {"biped": (0.12, 0.06, 0.4), "quad": (0.35, 0.25, 0.6)}      # forward, backward, turn while an arrow is held
DEMO = {"biped": [(3, 0, 0, 0), (5, 0.10, 0, 0), (3, 0, 0, 0), (4, 0, 0, 0.3), (3, 0, 0, 0), (4, 0, 0, -0.3), (3, 0, 0, 0), (4, -0.06, 0, 0)],
        "quad": [(3, 0, 0, 0), (5, 0.30, 0, 0), (3, 0, 0, 0), (4, 0, 0, 0.6), (3, 0, 0, 0), (4, -0.20, 0, 0), (4, 0, -0.15, 0)]}
# s11/7700 (2026-12-22): stand-up 0/48 randomised falls, full eval 141/137 of 144 (s4: 143/126), 0.4 N 6/6, stand-up
# shaking 0.23 deg, after walking 0.13 deg, folded front legs quiet, 0.086/0.116 m/s for 0.10/0.15 (s4 0.103/0.146).
# Fallback: runs/facet12_smooth_s9/model_6999.pt (slower, 0.4 N 5/6). s4/6000 was robust but flapped the front knees.
DEFAULT_BIPED = os.path.join(HERE, "runs", "facet12_smooth_s11", "model_7700.pt")
# = firmware walk policy since 2026-12-24 (before: runs/walk_smooth_v2/model_6700.pt)
DEFAULT_QUAD = os.path.join(HERE, "runs", "walk_terrain_v4", "model_9700.pt")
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
    items = [("walk_terrain_v4", "model_9700.pt", "đang có trong firmware (chưa nạp): địa hình, leo bậc, VMC giữ roll khi đi")]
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
        self.act_filter, self.walk_level = 1.0, False
        dj = os.path.join(os.path.dirname(ckpt), "deploy.json")
        if os.path.exists(dj):
            import json
            with open(dj) as f:
                dep = json.load(f)
            self.act_filter = float(dep.get("act_filter", 1.0))
            self.walk_level = bool(dep.get("walk_level", False))    # trained with the roll-levelling layer (vmc.WalkLevel)
        self.wide_on = self.kick_on = True      # wide stance, stall kick (vmc.py); same switches as the firmware
        self.lift_on = self.lock_on = False     # rear foot lift (vmc.RearLift), shoulders locked while turning too
        self.reset()

    def reset(self):
        self.last = np.zeros(12, np.float32)
        self.cmd = np.zeros(3, np.float32)
        self.cmd_eff = np.zeros(3, np.float32)
        self.hh_on, self.hh_ref, self.expert_on = False, 0.0, False
        self.vmc_on, self.still_t = False, 0.0
        self.vmc_ctl = vmc_mod.StandVmc()
        self.wl = vmc_mod.WalkLevel()
        self.wide, self.watch, self.kick = 0.0, vmc_mod.FeetWatch(), vmc_mod.StallKick()
        self.lift = vmc_mod.RearLift()

    def target(self, d, user: np.ndarray, noise: float, rng, expert: bool = True,
               tgt_now: np.ndarray | None = None, use_vmc: bool = False) -> np.ndarray:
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
        cmd_eff = lv.calibrate_cmd(cmd, "nosole_v2")
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        w, x, y, z = d.qpos[3:7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        hh = abs(cmd[2]) <= 0.05 and mat[8] > 0.85
        if hh and not self.hh_on:
            self.hh_ref = yaw
        self.hh_on = hh
        if hh:
            err = math.atan2(math.sin(self.hh_ref - yaw), math.cos(self.hh_ref - yaw))
            cmd_eff[2] = cmd[2] + float(np.clip(lv.HEADING_HOLD_KP * err, -lv.HEADING_HOLD_MAX, lv.HEADING_HOLD_MAX))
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
        standing = use_vmc and not np.any(np.abs(user) > 0.005) and not np.any(self.cmd != 0.0)
        if self.vmc_on and not (standing and tilt < vmc_mod.EXIT_TILT and rate < vmc_mod.EXIT_RATE):
            self.vmc_on, self.still_t = False, 0.0
            if tgt_now is not None:             # policy resumes from the command VMC was sending
                base = tgt_now
                if self.walk_level:             # ... whose left / right height difference moves into the walking layer
                    self.wl.reset(vmc_mod.walk_level_of(tgt_now), g[1])
                    base = vmc_mod.walk_level_targets(tgt_now, -self.wl.D)
                self.last = np.clip(base / self.act_scale, -1.0, 1.0).astype(np.float32)
                obs[33:45] = self.last
        if (not self.vmc_on and self.still_t >= vmc_mod.ENTER_STILL_S and tgt_now is not None
                and vmc_mod.vmc_may_start(tgt_now, self.wl.D if self.walk_level else 0.0, self.watch,
                                          self.still_t - vmc_mod.ENTER_STILL_S)):
            self.vmc_on = True
            self.vmc_ctl.start(tgt_now, g)      # the feet stay where the servos are commanded now
        if self.vmc_on:
            raw = self.vmc_ctl.step(g, w_gyro, STEP)
            self.lift.reset()
            self.last = np.clip(raw / self.act_scale, -1.0, 1.0).astype(np.float32)
            self.expert_on = False
            self.cmd_eff = cmd_eff
            return raw + wide
        ob = torch.from_numpy(obs.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            act = self.actor(ob).squeeze(0).numpy().clip(-1.0, 1.0)
            e_act, e_on = lv.expert_action_from_obs(ob)
        self.expert_on = bool(e_on[0]) and expert
        if self.expert_on:
            act = e_act[0].numpy()          # keyframe recovery drives the servos directly
        elif self.act_filter < 1.0:         # same low-pass as training; the obs carries the filtered action
            act = self.last + self.act_filter * (act - self.last)
        self.last = act.astype(np.float32)
        blend = float(np.clip((0.80 + obs[2]) / 0.35, 0.0, 1.0))
        raw = act * (self.act_scale + blend * (self.rec_scale - self.act_scale))
        if obs[2] < -0.75 and (self.lock_on or (abs(cmd[1]) < 0.02 and abs(cmd[2]) < 0.02)):
            raw[SHOULDERS] = 0.0
        if self.walk_level:                     # body level in roll while walking, same law as in training
            raw = vmc_mod.walk_level_targets(raw, self.wl.step(g, obs[2] < -0.85 and expert and not self.expert_on, STEP))
        if self.expert_on or not expert or obs[2] > -0.85:
            self.lift.reset()
        else:
            raw = self.lift.step(raw, self.lift_on and cmd[0] > vmc_mod.LIFT_VX, STEP)
        self.cmd_eff = cmd_eff
        quiet = (standing and not self.expert_on and obs[2] < -0.9 and tilt < vmc_mod.ENTER_TILT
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
                  "lock_sh": True,          # shoulders locked while turning too, no sideways walking (not in the firmware)
                  "slope_p": 0.0, "slope_r": 0.0}   # floor slope [deg]: + = uphill ahead (+x) / left side (+y) higher
        # the model is cached and shared by every Panel in a process: remember the floor's own pose only once
        self.floor_quat0 = _FLOOR_QUAT0.setdefault(id(self.m), self.m.geom_quat[self.floor].copy())
        self.falls, self.rec_from, self.rec_last = 0, None, None
        self.catch_t = None             # >= 0: just fell from 2 legs, front legs catch before the keyframes (firmware)
        self.mode, self.prog, self.paused = "stand4", "manual", False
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

    def family(self) -> str:
        return {"biped": "biped", "sit": "biped", "quad": "quad"}.get(self.mode, "stand4")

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
        self.mode, self.after, self.catch_t = "stand4", after, None
        self.sim.slope_est = biped_ref.SlopeEstimator()
        self.ramp_from, self.ramp_t = self.sim.tgt.copy(), 0.0

    def start_biped(self):
        s = self.sim
        s.t, s.t_rate, s.gait = 0.0, 1.0, 0.0
        s.cmd = np.zeros(3, np.float32)
        s.hold = biped_ref.HeadingHold()
        s.slope_est.seal()              # ground slope measured during the 4-leg hold
        s.last = np.zeros(12, np.float32)
        s.act_f = np.zeros(12, np.float32)
        s.next_push = self.rng.uniform(9.0, 13.0)
        self.mode, self.fall_t, self.fallen = "biped", 0.0, False
        self.note("Bắt đầu chuỗi 2 chân: chuẩn bị -> đứng dậy -> đi")

    def on_two_legs(self) -> bool:
        return self.mode in ("biped", "sit") and self.sim.t > biped_ref.T_SIT

    def request_mode(self, mode: str):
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
    def limits(self) -> list:
        lim = list(LIMITS[self.family()])
        if self.k["lock_sh"]:
            lim[2] = lim[3] = 0.0               # sideways steps need the shoulders
        return lim

    def user_cmd(self) -> np.ndarray:
        fam = self.family()
        lim = self.limits()
        if self.prog == "demo" and fam in DEMO:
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
        elif op == "push":
            self.push(e.get("dir", "fwd"), e.get("N", self.k["push_N"]), e.get("ms", self.k["push_ms"]))
        elif op == "pause":
            self.paused = not self.paused
        elif op == "policy":
            self.load_biped(str(e.get("path")))
        elif op == "quad_policy":
            self.load_quad(str(e.get("path")))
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
        elif self.mode == "quad":
            catching = self._catching()
            self.quad.lift_on, self.quad.lock_on = bool(self.k["rear_lift"]), bool(self.k["lock_sh"])
            raw = self.quad.target(d, cmd, self.k["noise"], self.rng, expert=not catching, tgt_now=s.tgt.copy(),
                                   use_vmc=bool(self.k["vmc"]) and not catching)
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
            if s.t_rate > 0:                # stop stepping first (already on the way up: turn round at once)
                moving = abs(s.cmd[0]) > biped_ref.MOVE_VX or abs(s.cmd[2]) > biped_ref.MOVE_WZ
                m = self.mat()
                calm = (abs(math.atan2(m[6], m[8]) - biped_ref.ref_state(s.t)[1]) < biped_ref.SIT_CALM[0]
                        and abs(float(d.qvel[4])) < biped_ref.SIT_CALM[1])
                self.sit_still = self.sit_still + STEP if calm and not moving else 0.0
                self.sit_wait = 0.0 if moving else self.sit_wait + STEP
                if self.sit_still >= biped_ref.SIT_SETTLE or self.sit_wait >= biped_ref.SIT_WAIT or s.t < biped_ref.T_UP:
                    s.t, s.t_rate = min(s.t, biped_ref.T_UP), -1.0
            if s.t_rate < 0 and s.t <= biped_ref.SIT_T and self.land_t is None:
                # front feet on or near the ground (asked to sit at the very start): straight to the 4-leg ramp
                self.land_t = 0.0 if s.t > biped_ref.SIT_LAND_FROM else biped_ref.SIT_LAND_S
            if self.land_t is None:
                self._fall_logic(self._fw_ok(s.step(0.0, 0.0)))
            elif self.land_t < biped_ref.SIT_LAND_S - 1e-6 or self.fallen:
                self.land_t += STEP
                self.servo_steps(np.clip(np.clip(biped_ref.sit_land_pose(), s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI))
                self._fall_logic(self.mat()[8] > 0.5)
            else:
                s.t_rate, self.land_t = 1.0, None
                after = self.after or "stand4"
                self.enter_stand4(after=after if after != "stand4" else None)      # ramps to the 4-leg pose in SIT_RAMP_S
                self.note("Đã đặt chân trước xuống, về tư thế 4 chân")
        if self.push_left > 0:
            self.push_left -= 1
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
        if self.prog == "demo":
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
        if self.mode == "stand4":
            return "Chuyển về tư thế 4 chân" if self.ramp_t < 1.0 else ("Đứng 4 chân" + (" (chờ đứng dậy)" if self.after == "biped" else ""))
        if self.mode == "quad":
            if self.catch_t is not None:
                return "Ngã từ 2 chân: duỗi chân trước đỡ thân (firmware)"
            if self.quad.expert_on:
                return "Tự đứng dậy sau ngã (keyframe)"
            if self.quad.vmc_on:
                dz = self.quad.vmc_ctl.dz * 1000.0
                return "Đứng 4 chân (VMC giữ thân phẳng, chân FL FR RL RR %+.0f %+.0f %+.0f %+.0f mm)" % tuple(dz)
            lvl = f" (VMC giữ roll: trái/phải {1000 * self.quad.wl.D:+.0f}/{-1000 * self.quad.wl.D:+.0f} mm)" if self.quad.walk_level else ""
            return ("Đi 4 chân" if np.abs(self.quad.cmd).max() > 0.02 else "Đứng 4 chân (policy)") + lvl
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
        snap = {
            "t": round(self.t, 2), "mode": self.mode, "family": self.family(), "state": self.state_text(), "paused": self.paused,
            "prog": self.prog, "fallen": self.fallen, "cmd": self.cmd_now.tolist(), "cmd_eff": cmd_eff, "body": body,
            "contacts": contacts, "moving": moving, "limits": self.limits(),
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
                     "lag_n": s.lag_n, "level": s.level, "names": NAMES, "act_filter": s.act_filter, "front_res": s.front_res},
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
        for name, vk in (("left", 0x25), ("up", 0x26), ("right", 0x27), ("down", 0x28)):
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
                self._send(200, PAGE, "text/html; charset=utf-8")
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


PAGE = r"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SpotMicro - bảng điều khiển mô phỏng</title>
<style>
:root{--bg:#0f141b;--panel:#161d27;--line:#273142;--text:#dce3ec;--mute:#8b97a8;--acc:#4fa3ff;--ok:#3ecf8e;--warn:#f2c14e;--bad:#ff6b6b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.4 "Segoe UI",system-ui,sans-serif}
header{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:10px 16px;border-bottom:1px solid var(--line);background:#121922;position:sticky;top:0;z-index:5}
header h1{font-size:16px;margin:0 8px 0 0;font-weight:600}
.badge{padding:3px 9px;border-radius:999px;background:#202a38;font-size:13px;white-space:nowrap}
.badge.ok{background:#173c2c;color:var(--ok)}.badge.warn{background:#3d3216;color:var(--warn)}.badge.bad{background:#451c1f;color:var(--bad)}
main{display:grid;grid-template-columns:minmax(300px,380px) 1fr;gap:14px;padding:14px 16px}
@media (max-width:900px){main{grid-template-columns:1fr}}
section{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-bottom:14px}
h2{font-size:14px;margin:0 0 10px;color:#b9c6d8;font-weight:600;letter-spacing:.2px}
.btns{display:flex;flex-wrap:wrap;gap:6px}
button{background:#223047;color:var(--text);border:1px solid #31425d;border-radius:7px;padding:6px 10px;font:inherit;cursor:pointer}
button:hover{border-color:var(--acc)}button.on{background:#1f4f86;border-color:var(--acc)}button.red{background:#4a1f25;border-color:#7a2d36}
.row{display:grid;grid-template-columns:118px 1fr 62px;gap:8px;align-items:center;margin:6px 0}
.row label{color:var(--mute);font-size:13px}.row output{text-align:right;font-variant-numeric:tabular-nums}
input[type=range]{width:100%}select{width:100%;background:#1b2431;color:var(--text);border:1px solid #31425d;border-radius:6px;padding:5px}
.hint{color:var(--mute);font-size:12px;margin-top:6px}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
@media (max-width:600px){.grid4{grid-template-columns:repeat(2,1fr)}}
.stat{background:#1b2431;border-radius:8px;padding:7px 9px}.stat .k{color:var(--mute);font-size:12px}.stat .v{font-size:17px;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:4px 6px;text-align:right;border-bottom:1px solid #222c3a;font-size:13px}th{color:var(--mute);font-weight:500}
td:first-child,th:first-child{text-align:left}tr.sel{background:#1d2a3d}tr{cursor:pointer}
.bar{position:relative;height:9px;background:#222c3a;border-radius:5px;min-width:70px}.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:5px}
.dot{display:inline-block;width:11px;height:11px;border-radius:50%;background:#2a3445;margin-right:4px;vertical-align:-1px}.dot.on{background:var(--ok)}
canvas{width:100%;height:190px;display:block;background:#121922;border-radius:8px}
.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;color:var(--mute);margin:6px 0 2px}.legend span::before{content:"";display:inline-block;width:12px;height:3px;margin-right:5px;vertical-align:3px;background:var(--c)}
.wrap{overflow-x:auto}
details summary{cursor:pointer;color:#b9c6d8}ul{margin:6px 0 0 18px;padding:0}li{margin:3px 0;color:#c3ccd8}
#msg{color:var(--warn)}
</style></head><body>
<header><h1>SpotMicro · mô phỏng MuJoCo</h1>
<span class="badge" id="b_mode">-</span><span class="badge" id="b_state">-</span><span class="badge" id="b_jit">-</span>
<span class="badge" id="b_t">t = 0</span><span id="msg"></span>
<span style="flex:1"></span>
<button id="pause">⏸ Tạm dừng</button>
<select id="speed" style="width:auto"><option value="1">Tốc độ x1</option><option value="0.5">x0.5</option><option value="0.25">x0.25 (chậm)</option></select>
</header>
<main>
<div>
<section><h2>Chế độ</h2>
<div class="btns">
<button data-mode="stand4">Đứng 4 chân</button>
<button data-mode="quad">Đi 4 chân</button>
<button data-mode="biped">2 chân: chuẩn bị → đứng dậy → đi</button>
<button data-mode="sit">Ngồi xuống (như firmware)</button>
</div>
<div class="hint">Từ 2 chân về 4 chân, giống firmware: dừng bước, đứng êm 1 s, hạ người với policy vẫn bật, duỗi chân trước đỡ rồi về 4 chân (3–5 s). Nếu ngã hoặc ngồi bệt thì tự đứng dậy bằng policy 4 chân.</div>
<div class="btns" style="margin-top:8px">
<button id="reset" class="red">Đặt lại 4 chân</button>
<button data-mode="flip90">Lật nghiêng 90°</button>
<button data-mode="flip180">Lật ngửa 180°</button>
</div>
<div class="row" style="grid-template-columns:118px 1fr"><label>Policy 2 chân</label><select id="ckpt"></select></div>
<div class="row" style="grid-template-columns:118px 1fr"><label>Policy 4 chân</label><select id="qckpt"></select></div>
<div class="hint" id="pinfo"></div>
</section>

<section><h2>Lệnh di chuyển</h2>
<div class="btns"><button id="p_manual" class="on">Thủ công</button><button id="p_demo">Demo tự động</button></div>
<div class="row"><label>Tiến/lùi vx</label><input type="range" id="vx" min="-0.08" max="0.15" step="0.01" value="0"><output id="o_vx">0</output></div>
<div class="row"><label>Xoay wz</label><input type="range" id="wz" min="-0.5" max="0.5" step="0.05" value="0"><output id="o_wz">0</output></div>
<div class="row" id="vyrow"><label>Đi ngang vy</label><input type="range" id="vy" min="-0.2" max="0.2" step="0.01" value="0"><output id="o_vy">0</output></div>
<div class="btns"><button id="c_f">▲ Tiến</button><button id="c_b">▼ Lùi</button><button id="c_l">◀ Xoay trái</button><button id="c_r">▶ Xoay phải</button><button id="c_s">■ Dừng</button></div>
<div class="row" style="grid-template-columns:auto 1fr;margin-top:8px"><input type="checkbox" id="rear_lift" checked><label for="rear_lift">Nhấc cao chân sau khi đi 4 chân tới trước (bước dài hơn, qua được bậc 2 cm)</label></div>
<div class="row" style="grid-template-columns:auto 1fr"><input type="checkbox" id="lock_sh" checked><label for="lock_sh">Khóa servo vai khi đi và xoay (tắt ô này mới đi ngang được)</label></div>
<div class="hint">Hai ô trên chưa có trong firmware. Lúc tự đứng dậy sau khi ngã, vai vẫn được dùng.</div>
<div class="hint">Giữ phím mũi tên khi đang chọn trang này hoặc cửa sổ MuJoCo. Phím cách = dừng, P = tạm dừng. 2 chân chỉ nhận lệnh sau khi đứng xong.</div>
</section>

<section><h2>Lực đẩy</h2>
<div class="row"><label>Lực</label><input type="range" id="push_N" min="0.5" max="20" step="0.5" value="2"><output id="o_push_N">2 N</output></div>
<div class="row"><label>Thời gian</label><input type="range" id="push_ms" min="20" max="400" step="20" value="100"><output id="o_push_ms">100 ms</output></div>
<div class="hint" id="impulse"></div>
<div class="btns" style="margin-top:6px"><button data-push="fwd">Đẩy từ sau ▲</button><button data-push="back">Đẩy từ trước ▼</button><button data-push="left">Đẩy sang trái ◀</button><button data-push="right">Đẩy sang phải ▶</button></div>
<div class="row" style="grid-template-columns:auto 1fr"><input type="checkbox" id="autopush"><label for="autopush">Đẩy ngẫu nhiên mỗi 3–6 s (hướng bất kỳ, lực và thời gian như trên)</label></div>
<div class="row"><label>Nhiễu lực liên tục</label><input type="range" id="fnoise" min="0" max="2" step="0.1" value="0"><output id="o_fnoise">0 N</output></div>
<div class="hint">Lực ngang ngẫu nhiên đổi chậm (như gió giật, tương quan 0,3 s). 0,4 N ≈ mức cú đá lúc train; 1 N đã rất mạnh với robot 2 kg.</div>
</section>

<section id="mapsec" style="display:none"><h2>Bản đồ địa hình</h2>
<div class="hint">Robot xuất phát ở gốc toạ độ, mặt hướng +x (tiến). 5 làn cho 4 chân, mỗi làn một loại địa hình; đi thẳng dọc làn thì gặp 3 ô khó dần (dễ → vừa → khó = cấp 9 lúc train). Làn thứ 6 dốc thoải 3° để thử đứng dậy, đi và ngồi xuống bằng 2 chân. y dương = bên trái robot lúc xuất phát; tên ô hiện trong cửa sổ 3D.</div>
<div class="row" style="grid-template-columns:118px 1fr;margin-top:8px"><label>Đặt robot ở</label><select id="spot"></select></div>
<div class="btns"><button id="spot_go">Đặt lại đúng chỗ này</button></div>
<div class="hint">Nút "Đặt lại 4 chân" và nút lật cũng đưa robot về chỗ đang chọn.</div>
<div id="maplanes" style="margin-top:6px"></div>
<div class="hint" id="maphere" style="margin-top:6px"></div>
</section>

<section><h2>Đứng trên dốc (VMC)</h2>
<div class="row" style="grid-template-columns:auto 1fr"><input type="checkbox" id="vmc" checked><label for="vmc">VMC khi đứng yên 4 chân: giữ thân phẳng (roll, pitch) bằng cách nâng/hạ từng chân như lò xo + giảm chấn ảo</label></div>
<div class="row"><label>Dốc dọc</label><input type="range" id="slope_p" min="-12" max="12" step="1" value="0"><output id="o_slope_p">0°</output></div>
<div class="row"><label>Dốc ngang</label><input type="range" id="slope_r" min="-12" max="12" step="1" value="0"><output id="o_slope_r">0°</output></div>
<div class="hint">VMC nhận quyền sau 0,8 s đứng yên (lệnh 0), chân giữ nguyên chỗ, chỉ đổi độ dài; nghiêng quá ~15° hoặc bị đánh mạnh thì trả lại policy để bước. Dốc: nghiêng sàn quanh gốc toạ độ, dốc dọc dương = lên dốc phía +x, dốc ngang dương = bên trái cao. Tắt ô VMC để so với policy đứng một mình.</div>
</section>

<section><h2>Nhiễu và thông số</h2>
<div class="row"><label>Nhiễu cảm biến</label><input type="range" id="noise" min="0" max="3" step="0.1" value="0"><output id="o_noise">x0</output></div>
<div class="row"><label>Đá vận tốc (train)</label><input type="range" id="kick" min="0" max="3" step="0.1" value="0"><output id="o_kick">x0</output></div>
<div class="row"><label>Trễ bus servo</label><input type="range" id="lag_ms" min="2" max="60" step="2" value="24"><output id="o_lag_ms">24 ms</output></div>
<div class="row"><label>Ma sát sàn</label><input type="range" id="friction" min="0.3" max="1.5" step="0.05" value="1"><output id="o_friction">x1</output></div>
<div class="row"><label>Ngẫu nhiên hoá</label><input type="range" id="rand" min="0" max="2" step="0.1" value="0"><output id="o_rand">x0</output></div>
<div class="btns"><button id="apply_rand">Áp dụng ngẫu nhiên hoá và đặt lại</button></div>
<div class="row" style="grid-template-columns:118px 1fr"><label>Khi robot ngã</label><select id="on_fall"><option value="recover">Tự đứng dậy (như robot thật)</option><option value="reset">Đặt lại tư thế 4 chân</option><option value="none">Nằm yên</option></select></div>
<div class="row" style="grid-template-columns:118px 1fr"><label>Phát hiện ngã 2 chân</label><select id="fall_rule"><option value="firmware">Như firmware (chỉ góc chúi / nghiêng)</option><option value="sim">Như bài đánh giá (thêm chiều cao, thân chạm đất)</option></select></div>
<div class="hint">Tự đứng dậy: ngã ở bất kỳ chế độ nào thì policy 4 chân và keyframe đưa robot dậy từ đúng tư thế đang nằm, rồi đứng 4 chân. Ngã từ 2 chân mà đang chúi về trước thì chân trước duỗi ra đỡ trước (như firmware), tránh bị keyframe hất lật ngửa. Firmware coi là ngã khi góc chúi lệch bảng quá 0,5 rad hoặc nghiêng ngang quá 0,45; robot không đo được chiều cao. Bấm "Đứng 2 chân" để thử lại.</div>
</section>
</div>

<div>
<section><h2>Thân robot</h2>
<div class="grid4">
<div class="stat"><div class="k">Nghiêng trước/sau (pitch)</div><div class="v" id="s_pitch">-</div></div>
<div class="stat"><div class="k">Nghiêng ngang (roll)</div><div class="v" id="s_roll">-</div></div>
<div class="stat"><div class="k">Hướng (yaw)</div><div class="v" id="s_yaw">-</div></div>
<div class="stat"><div class="k">Chiều cao thân</div><div class="v" id="s_z">-</div></div>
<div class="stat"><div class="k">Vận tốc tiến (lệnh)</div><div class="v" id="s_v">-</div></div>
<div class="stat"><div class="k">Tốc độ xoay (lệnh)</div><div class="v" id="s_w">-</div></div>
<div class="stat"><div class="k">Chân chạm đất</div><div class="v" id="s_c">-</div></div>
<div class="stat"><div class="k">Lực đẩy đang đặt</div><div class="v" id="s_push">-</div></div>
<div class="stat"><div class="k">Số lần ngã</div><div class="v" id="s_falls">0</div></div>
<div class="stat"><div class="k">Tự đứng dậy</div><div class="v" id="s_rec">-</div></div>
</div></section>

<section><h2>Servo (bấm một dòng để xem đồ thị góc)</h2>
<div class="wrap"><table id="tab"><thead><tr><th>Khớp</th><th>Lệnh °</th><th>Thực °</th><th>Lệch °</th><th>Tốc độ °/s</th><th>Lực N·m</th><th>Tải</th><th>Đỉnh N·m</th><th>Rung °</th><th>Rung lực</th></tr></thead><tbody></tbody></table></div>
</section>

<section><h2>Lực servo theo thời gian (N·m)</h2>
<div class="btns"><button data-grp="rear" class="on">Chân sau</button><button data-grp="front">Chân trước</button><button data-grp="sh">Vai</button></div>
<div class="legend" id="lg_tau"></div><canvas id="c_tau"></canvas></section>

<section><h2 id="h_ang">Góc khớp (lệnh nét đứt, thực nét liền)</h2>
<canvas id="c_ang"></canvas></section>

<section><h2>Thân: pitch / roll (°) và vận tốc tiến</h2>
<div class="legend"><span style="--c:#4fa3ff">pitch</span><span style="--c:#f2c14e">roll</span><span style="--c:#3ecf8e">vận tốc tiến x100</span><span style="--c:#8b97a8">lệnh vx x100</span></div>
<canvas id="c_body"></canvas></section>

<section><details><summary>Giải thích các đại lượng</summary><ul>
<li><b>Lệnh / Thực:</b> góc servo được ra lệnh (sau bộ lọc, giới hạn tốc độ) và góc đo được. <b>Lệch</b> lớn kéo dài là servo không theo kịp (thiếu lực hoặc bị cản).</li>
<li><b>Lực N·m:</b> mô-men servo trung bình trong 20 ms. Giới hạn 1,96 N·m (20 kg·cm). <b>Tải</b> là phần trăm giới hạn: vàng trên 60 %, đỏ trên 80 % (servo nóng, dễ trượt bánh răng nếu kéo dài). <b>Đỉnh</b> là lớn nhất trong khoảng 1 s gần đây (đo ở 500 Hz).</li>
<li><b>Rung °:</b> biên độ RMS phần dao động nhanh của khớp. Khi đứng yên tính mọi dao động trên 1,5 Hz; khi đi/đứng dậy chỉ tính trên 9 Hz để bỏ qua nhịp bước 2,6 Hz. Xanh dưới 0,2°, vàng 0,2–0,5°, đỏ trên 0,5°.</li>
<li><b>Rung lực:</b> dao động trên 9 Hz của mô-men (N·m RMS): servo kêu và nóng dù khớp gần như đứng yên. Xanh dưới 0,1, đỏ trên 0,25.</li>
<li><b>Lực đẩy:</b> lực ngang đặt vào tâm thân trong thời gian chọn. Xung lượng = lực × thời gian; Δv ≈ xung lượng / khối lượng robot.</li>
<li><b>Nhiễu cảm biến x1</b> = mức nhiễu lúc train (trọng lực ±0,02, gyro ±0,03 rad/s, góc khớp ±0,01 rad, tốc độ khớp ±0,02). <b>Đá vận tốc x1</b> = cú đá ngẫu nhiên như lúc train (±0,06 m/s và ±0,2 rad/s mỗi 5–9 s, chỉ chế độ 2 chân).</li>
<li><b>Trễ bus:</b> thời gian từ lệnh tới servo (train ngẫu nhiên 10–40 ms). <b>Ngẫu nhiên hoá x1</b> = khối lượng ±10 %, trọng tâm ±8 mm, ma sát ±30 %, kp ±12 %, kd ±15 %, lực tối đa ±6 % (áp dụng khi đặt lại).</li>
</ul></details></section>
</div>
</main>
<script>
const $=id=>document.getElementById(id);
const COLORS=["#4fa3ff","#f2c14e","#3ecf8e","#ff6b6b","#c08cff","#5fd3e0"];
const GROUPS={rear:[7,8,10,11],front:[1,2,4,5],sh:[0,3,6,9]};
let seq=-1,H=[],S=null,sel=8,grp="rear",built=false,dragging=null;
async function post(o){try{await fetch("/api/do",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(o)})}catch(e){}}
document.querySelectorAll("[data-mode]").forEach(b=>b.onclick=()=>post({op:"mode",mode:b.dataset.mode}));
$("reset").onclick=()=>post({op:"reset"});
$("pause").onclick=()=>post({op:"pause"});
function goSpot(){preset(0,0);post({op:"spot",name:$("spot").value})}
$("spot").onchange=e=>{goSpot();e.target.blur()};$("spot_go").onclick=goSpot;
$("speed").onchange=e=>post({op:"set",key:"speed",value:+e.target.value});
$("p_manual").onclick=()=>post({op:"program",name:"manual"});
$("p_demo").onclick=()=>post({op:"program",name:"demo"});
document.querySelectorAll("[data-push]").forEach(b=>b.onclick=()=>post({op:"push",dir:b.dataset.push,N:+$("push_N").value,ms:+$("push_ms").value}));
document.querySelectorAll("[data-grp]").forEach(b=>b.onclick=()=>{grp=b.dataset.grp;document.querySelectorAll("[data-grp]").forEach(x=>x.classList.toggle("on",x===b))});
function sendSlider(){post({op:"slider",vx:+$("vx").value,vy:+$("vy").value,wz:+$("wz").value});fmtCmd()}
function fmtCmd(){$("o_vx").textContent=(+$("vx").value).toFixed(2);$("o_wz").textContent=(+$("wz").value).toFixed(2);$("o_vy").textContent=(+$("vy").value).toFixed(2)}
["vx","wz","vy"].forEach(id=>{$(id).oninput=sendSlider;$(id).onpointerdown=()=>dragging=id;$(id).onpointerup=()=>dragging=null});
function preset(vx,wz){const L=S?S.limits:[-0.08,0.15,0,0,-0.5,0.5];$("vx").value=vx>0?Math.min(vx,L[1]):Math.max(vx,L[0]);$("wz").value=wz;$("vy").value=0;sendSlider()}
$("c_f").onclick=()=>preset(S&&S.family==="quad"?0.3:0.10,0);$("c_b").onclick=()=>preset(S&&S.family==="quad"?-0.2:-0.06,0);
$("c_l").onclick=()=>preset(0,S&&S.family==="quad"?0.6:0.3);$("c_r").onclick=()=>preset(0,S&&S.family==="quad"?-0.6:-0.3);$("c_s").onclick=()=>preset(0,0);
const KNOB={push_N:v=>v+" N",push_ms:v=>v+" ms",fnoise:v=>v+" N",noise:v=>"x"+v,kick:v=>"x"+v,lag_ms:v=>v+" ms",friction:v=>"x"+v,rand:v=>"x"+v,slope_p:v=>v+"°",slope_r:v=>v+"°"};
for(const k of ["vmc","rear_lift","lock_sh"])$(k).onchange=e=>{boxT=Date.now();post({op:"set",key:k,value:e.target.checked})};
for(const k in KNOB){$(k).oninput=e=>{$("o_"+k).textContent=KNOB[k](e.target.value);if(k!=="rand")post({op:"set",key:k,value:+e.target.value});impulse()}}
$("apply_rand").onclick=()=>{post({op:"set",key:"rand",value:+$("rand").value});setTimeout(()=>post({op:"reset"}),80)};
$("autopush").onchange=e=>post({op:"set",key:"autopush",value:e.target.checked});
$("on_fall").onchange=e=>post({op:"set",key:"on_fall",value:e.target.value});
$("fall_rule").onchange=e=>post({op:"set",key:"fall_rule",value:e.target.value});
$("ckpt").onchange=e=>post({op:"policy",path:e.target.value});
$("qckpt").onchange=e=>post({op:"quad_policy",path:e.target.value});
function impulse(){const m=S?S.info.mass:2;const J=$("push_N").value*$("push_ms").value/1000;const dv=J/m;$("impulse").textContent=`Xung lượng ${J.toFixed(2)} N·s → Δv ≈ ${dv.toFixed(3)} m/s, gấp ${(dv/0.06).toFixed(1)} lần cú đá mạnh nhất lúc train (0,06 m/s); robot ${m.toFixed(2)} kg`}
const KEYS={ArrowUp:"up",ArrowDown:"down",ArrowLeft:"left",ArrowRight:"right"};const held=new Set();
document.addEventListener("keydown",e=>{if(e.target.tagName==="SELECT")return;const k=KEYS[e.key];if(k){e.preventDefault();if(!held.has(k)){held.add(k);post({op:"key",key:k,down:true})}}
 else if(e.key===" "){e.preventDefault();preset(0,0)}else if(e.key==="p"||e.key==="P")post({op:"pause"})});
document.addEventListener("keyup",e=>{const k=KEYS[e.key];if(k){e.preventDefault();held.delete(k);post({op:"key",key:k,down:false})}});
window.addEventListener("blur",()=>{for(const k of held)post({op:"key",key:k,down:false});held.clear()});
function fillSel(id,list){const s=$(id);s.innerHTML="";for(const c of list){const o=document.createElement("option");o.value=c.path;o.textContent=c.label;s.appendChild(o)}}
fetch("/api/ckpts").then(r=>r.json()).then(L=>{fillSel("ckpt",L.biped||[]);fillSel("qckpt",L.quad||[])}).catch(()=>{});
const normp=p=>(p||"").replace(/\\/g,"/").toLowerCase();
function syncSel(id,path){const sl=$(id);if(!sl.options.length||document.activeElement===sl||!path)return;for(const o of sl.options){if(normp(o.value).endsWith(normp(path))){sl.value=o.value}}}

function buildTable(names){const tb=document.querySelector("#tab tbody");tb.innerHTML="";names.forEach((n,i)=>{const tr=document.createElement("tr");tr.id="r"+i;
 tr.innerHTML=`<td>${n}</td><td></td><td></td><td></td><td></td><td></td><td><div class="bar"><i></i></div></td><td></td><td></td><td></td>`;tr.onclick=()=>{sel=i};tb.appendChild(tr)});built=true}
const col=(v,a,b)=>v<a?"var(--ok)":v<b?"var(--warn)":"var(--bad)";
let mapBuilt=false,boxT=0;
function renderMap(m){if(!m)return;$("mapsec").style.display="";
 if(!mapBuilt){$("maplanes").innerHTML=m.lanes.slice().sort((a,b)=>b.y-a.y).map(L=>`<div>y = ${L.y>=0?"+":""}${L.y.toFixed(1)} m: ${L.text}</div>`).join("");
  const g={};for(const [id,grp,text] of m.spots){if(!g[grp]){g[grp]=document.createElement("optgroup");g[grp].label=grp;$("spot").appendChild(g[grp])}
   const o=document.createElement("option");o.value=id;o.textContent=text;g[grp].appendChild(o)}
  for(const k of ["slope_p","slope_r"])$(k).parentElement.style.display="none";mapBuilt=true}
 if(document.activeElement!==$("spot"))$("spot").value=m.spot;
 $("maphere").textContent=`Robot ở x = ${m.x.toFixed(1)} m, y = ${m.y>=0?"+":""}${m.y.toFixed(1)} m, mặt đất dưới thân ${m.ground_cm.toFixed(1)} cm — ${m.here}`}
function render(){if(!S)return;const s=S,J=s.joints,B=s.body;if(!built)buildTable(s.info.names);renderMap(s.map);
 const fam={stand4:"Đứng 4 chân",quad:"Đi 4 chân",biped:"2 chân",sit:"Ngồi xuống"}[s.mode]||s.mode;$("b_mode").textContent="Chế độ: "+fam;
 $("b_state").textContent=s.state;$("b_state").className="badge "+(s.fallen?"bad":"");$("b_t").textContent="t = "+s.t.toFixed(1)+" s"+(s.paused?" · TẠM DỪNG":"");
 let mj=0,mi=0;J.jit.forEach((v,i)=>{if(v>mj){mj=v;mi=i}});const jc=mj<0.2?"ok":mj<0.5?"warn":"bad";
 $("b_jit").className="badge "+jc;$("b_jit").textContent=(mj<0.2?"Không rung":mj<0.5?"Rung nhẹ":"RUNG")+` · lớn nhất ${mj.toFixed(2)}° (${s.info.names[mi]})`;
 $("msg").textContent=s.msg||"";$("pause").textContent=s.paused?"▶ Chạy tiếp":"⏸ Tạm dừng";
 document.querySelectorAll("[data-mode]").forEach(b=>b.classList.toggle("on",b.dataset.mode===s.mode));
 $("p_manual").classList.toggle("on",s.prog==="manual");$("p_demo").classList.toggle("on",s.prog==="demo");
 const L=s.limits;if(dragging!=="vx"){$("vx").min=L[0];$("vx").max=L[1]}if(dragging!=="wz"){$("wz").min=L[4];$("wz").max=L[5]}$("vyrow").style.display=L[3]>0?"":"none";
 $("s_pitch").textContent=B.pitch.toFixed(1)+"°";$("s_roll").textContent=B.roll.toFixed(1)+"°";$("s_yaw").textContent=B.yaw.toFixed(0)+"°";$("s_z").textContent=(B.z*1000).toFixed(0)+" mm";
 $("s_v").textContent=`${B.vfwd.toFixed(3)} (${s.cmd[0].toFixed(2)}) m/s`;$("s_w").textContent=`${B.wz.toFixed(2)} (${s.cmd[2].toFixed(2)}) rad/s`;
 $("s_c").innerHTML=["FL","FR","RL","RR"].map((n,i)=>`<span class="dot ${s.contacts[i]?"on":""}"></span>${n} `).join("");
 $("s_push").textContent=s.push.F>0.5?s.push.F.toFixed(1)+" N":"0";
 $("s_falls").textContent=s.falls.n;$("s_rec").textContent=s.falls.now!==null?"đang dậy… "+s.falls.now.toFixed(1)+" s":(s.falls.last!==null?"lần trước "+s.falls.last.toFixed(1)+" s":"-");
 if(document.activeElement!==$("on_fall"))$("on_fall").value=s.knobs.on_fall;
 if(Date.now()-boxT>600)for(const k of ["vmc","rear_lift","lock_sh"])$(k).checked=s.knobs[k];
 if(document.activeElement!==$("fall_rule"))$("fall_rule").value=s.knobs.fall_rule;
 const tm=s.info.tau_max;
 for(let i=0;i<12;i++){const tr=$("r"+i);if(!tr)continue;const c=tr.children;tr.classList.toggle("sel",i===sel);
  c[1].textContent=J.tgt[i].toFixed(1);c[2].textContent=J.q[i].toFixed(1);const e=J.q[i]-J.tgt[i];c[3].textContent=e.toFixed(1);c[3].style.color=Math.abs(e)>8?"var(--warn)":"";
  c[4].textContent=J.qd[i].toFixed(0);c[5].textContent=J.tau[i].toFixed(2);const u=Math.min(Math.abs(J.tau[i])/tm,1);const bar=c[6].firstChild.firstChild;
  bar.style.width=(u*100).toFixed(0)+"%";bar.style.background=col(u,0.6,0.8);c[6].title=(u*100).toFixed(0)+" %";
  c[7].textContent=J.tau_pk[i].toFixed(2);c[7].style.color=J.tau_pk[i]>=0.98*tm?"var(--bad)":"";
  c[8].textContent=J.jit[i].toFixed(2);c[8].style.color=col(J.jit[i],0.2,0.5);c[9].textContent=J.tjit[i].toFixed(3);c[9].style.color=col(J.tjit[i],0.1,0.25)}
 const dep=s.info.deploy||{};$("pinfo").innerHTML=`2 chân: <b>${s.info.biped}</b> · lọc lệnh ${s.info.act_filter<1?"β="+s.info.act_filter:"không"} · biên độ chân trước ${s.info.front_res} rad · biên độ bước ×${dep.swing_scale||1}<br>4 chân: <b>${s.info.quad||"không có ("+s.info.quad_err+")"}</b> · lọc lệnh ${s.info.quad_filter<1?"β="+s.info.quad_filter:"không"}<br>Ma sát xoắn chân sau ${s.info.torsion>0?"có":"không"} · trễ ${(s.info.lag_n*2)} ms`;
 syncSel("ckpt",s.info.biped);syncSel("qckpt",s.info.quad_path);
 impulse();charts()}

function chart(cv,series,ymin,ymax,hl,tlast){const dpr=window.devicePixelRatio||1,w=cv.clientWidth,h=cv.clientHeight;if(cv.width!==w*dpr){cv.width=w*dpr;cv.height=h*dpr}
 const g=cv.getContext("2d");g.setTransform(dpr,0,0,dpr,0,0);g.clearRect(0,0,w,h);const L=40,R=8,T=8,Bm=20,span=8,t0=tlast-span;
 const X=t=>L+(t-t0)/span*(w-L-R),Y=v=>T+(1-(v-ymin)/(ymax-ymin))*(h-T-Bm);
 g.strokeStyle="#273142";g.fillStyle="#8b97a8";g.font="11px Segoe UI";g.lineWidth=1;
 for(let i=0;i<=4;i++){const v=ymin+(ymax-ymin)*i/4,y=Y(v);g.beginPath();g.moveTo(L,y);g.lineTo(w-R,y);g.stroke();g.fillText(v.toFixed(Math.abs(ymax-ymin)<5?2:0),2,y+4)}
 for(let s=Math.ceil(t0);s<=tlast;s++){const x=X(s);g.fillText(s.toFixed(0)+"s",x-8,h-5)}
 for(const l of hl||[]){g.strokeStyle=l.c;g.setLineDash([4,4]);g.beginPath();g.moveTo(L,Y(l.y));g.lineTo(w-R,Y(l.y));g.stroke();g.setLineDash([])}
 for(const s of series){g.strokeStyle=s.c;g.lineWidth=s.w||1.6;g.setLineDash(s.dash?[5,4]:[]);g.beginPath();let first=true;
  for(const p of s.d){if(p[0]<t0)continue;const x=X(p[0]),y=Y(Math.max(ymin,Math.min(ymax,p[1])));if(first){g.moveTo(x,y);first=false}else g.lineTo(x,y)}g.stroke()}g.setLineDash([])}
function charts(){if(!H.length||!S)return;const tl=H[H.length-1][1],tm=S.info.tau_max,names=S.info.names;
 const idx=GROUPS[grp];$("lg_tau").innerHTML=idx.map((j,k)=>`<span style="--c:${COLORS[k]}">${names[j]}</span>`).join("")+`<span style="--c:#ff6b6b">giới hạn ±${tm.toFixed(2)}</span>`;
 chart($("c_tau"),idx.map((j,k)=>({c:COLORS[k],d:H.map(h=>[h[1],h[9+j]])})),-2.2,2.2,[{y:tm,c:"#ff6b6b"},{y:-tm,c:"#ff6b6b"},{y:0.8*tm,c:"#6b5a2a"},{y:-0.8*tm,c:"#6b5a2a"}],tl);
 const qa=H.map(h=>[h[1],h[21+sel]]),ta=H.map(h=>[h[1],h[33+sel]]);let lo=1e9,hi=-1e9;for(const p of qa.concat(ta)){if(p[0]<tl-8)continue;lo=Math.min(lo,p[1]);hi=Math.max(hi,p[1])}
 if(hi-lo<4){const c=(hi+lo)/2;lo=c-2;hi=c+2}const pad=(hi-lo)*0.1;$("h_ang").textContent=`Góc khớp ${names[sel]} (lệnh nét đứt, thực nét liền), °`;
 chart($("c_ang"),[{c:"#8b97a8",d:ta,dash:true},{c:"#4fa3ff",d:qa,w:2}],lo-pad,hi+pad,[],tl);
 let bl=-10,bh=10;for(const h of H){if(h[1]<tl-8)continue;bl=Math.min(bl,h[2],h[3],h[5]*100,h[7]*100);bh=Math.max(bh,h[2],h[3],h[5]*100,h[7]*100)}
 chart($("c_body"),[{c:"#4fa3ff",d:H.map(h=>[h[1],h[2]])},{c:"#f2c14e",d:H.map(h=>[h[1],h[3]])},{c:"#3ecf8e",d:H.map(h=>[h[1],h[5]*100])},{c:"#8b97a8",d:H.map(h=>[h[1],h[7]*100]),dash:true}],bl-5,bh+5,[],tl)}
async function poll(){try{const r=await (await fetch("/api/state?since="+seq)).json();if(r.snap&&r.snap.t!==undefined){S=r.snap}
 for(const h of r.hist){if(h[0]>seq){if(H.length&&h[1]<H[H.length-1][1]-0.5)H=[];H.push(h);seq=h[0]}}while(H.length>600)H.shift();render()}catch(e){$("b_state").textContent="mất kết nối với mô phỏng";$("b_state").className="badge bad"}
 setTimeout(poll,100)}
fmtCmd();poll();
</script></body></html>"""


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


if __name__ == "__main__":
    main()
