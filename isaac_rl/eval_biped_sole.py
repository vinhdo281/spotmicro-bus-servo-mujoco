"""Evaluate / watch a biped_walk policy on the robot with rear soles in MuJoCo (no Isaac, no torch in workers).

    python isaac_rl/eval_biped_sole.py isaac_rl/runs/walk2leg_sole_v1            # table over several commands
    python isaac_rl/eval_biped_sole.py isaac_rl/runs/walk2leg_sole_v1 --view     # viewer, arrow keys drive
    python isaac_rl/eval_biped_sole.py zero --view                              # scripted stand-up only

The simulation mirrors SpotMicroBipedWalkEnv: reference + residual, gait clock, command filter, DC-motor servos.
"""
from __future__ import annotations

import argparse
import glob
import math
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time

if "--facet" in sys.argv:       # rear feet with a flat facet cut into the tread: MM and DEG, read by biped_ref (SPOT_FACET_*)
    _i = sys.argv.index("--facet")
    os.environ["SPOT_FACET_MM"], os.environ["SPOT_FACET_TILT"] = sys.argv[_i + 1], sys.argv[_i + 2]
    del sys.argv[_i:_i + 3]
    pass

import numpy as np

import balance_opt as bo
import biped_ref

CMDS = {"stand": (0.0, 0.0), "forward 0.10": (0.10, 0.0), "forward 0.15": (0.15, 0.0), "backward 0.06": (-0.06, 0.0),
        "turn left 0.4": (0.0, 0.4), "turn right 0.4": (0.0, -0.4)}
SOLE = (biped_ref.SOLE_HALF, biped_ref.SOLE_HALF)


def find_ckpt(path: str) -> str:
    if os.path.isfile(path):
        return path
    nums = sorted((int(re.search(r"model_(\d+)\.pt$", p).group(1)), p) for p in glob.glob(os.path.join(path, "model_*.pt")))
    return nums[-1][1]


def use_deploy(ckpt: str) -> dict:
    """Anti-jitter settings the checkpoint was trained with (deploy.json next to it, written by train.py) -> env vars,
    which Sim reads; spawned worker processes inherit them."""
    import json

    p = os.path.join(os.path.dirname(os.path.abspath(ckpt)), "deploy.json")
    dep = json.load(open(p)) if os.path.isfile(p) else {}
    os.environ["SPOT_ACT_FILTER"] = str(dep.get("act_filter", 1.0))
    os.environ["SPOT_FRONT_RES"] = str(dep.get("front_res", float(biped_ref.RES_SCALE_12[1])))
    os.environ["SPOT_SWING_SCALE"] = str(dep.get("swing_scale", 1.0))
    os.environ["SPOT_SLOPE_FF"] = "1" if dep.get("slope_ff") else "0"
    biped_ref.SWING_SCALE = float(dep.get("swing_scale", 1.0))      # this process; workers read the env var
    if dep:
        print("deploy:", dep)
    return dep


def export_npz(ckpt: str, int8: bool = False) -> str:
    """Actor weights of an RSL-RL checkpoint -> .npz (torch is only imported here, in the parent process)."""
    import torch

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck["model"]
    idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight"))
    out = os.path.join(tempfile.gettempdir(), "biped_actor_eval.npz")
    use_deploy(ckpt)
    if int8:          # same per-row int8 rounding as firmware/robot/tools/export_policy.py
        for li in idx:
            w = sd[f"actor.{li}.weight"]
            s = (w.abs().amax(dim=1, keepdim=True) / 127).clamp(min=1e-12)
            sd[f"actor.{li}.weight"] = (w / s).round() * s
    np.savez(out, **{f"w{i}": sd[f"actor.{li}.weight"].numpy() for i, li in enumerate(idx)},
             **{f"b{i}": sd[f"actor.{li}.bias"].numpy() for i, li in enumerate(idx)})
    return out


class Actor:
    def __init__(self, path: str | None):
        self.layers = []
        if path:
            z = np.load(path)
            self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(len(z.files) // 2)]

    def __call__(self, x):
        if not self.layers:
            return np.zeros(12, np.float32)
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return np.clip(x, -1.0, 1.0).astype(np.float32)


class Sim:
    """One robot with soles; step(vx, wz) advances 20 ms exactly like the training environment."""

    def __init__(self, actor_path: str | None, seed: int = 0, level: float = 1.0, hold: bool = True, clock: bool = True):
        self.use_hold = hold
        self.clock = clock          # False: policy of the biped_stand task (46 inputs, no gait clock)
        if "d" not in bo._W:
            biped_ref.use_sole_reference()
            bo._init(SOLE)
        self.mujoco, self.m, self.d = bo._W["mujoco"], bo._W["m"], bo._W["d"]
        self.actor = Actor(actor_path)
        self.level = level
        self.act_filter = float(os.environ.get("SPOT_ACT_FILTER") or 1.0)
        self.slope_ff = os.environ.get("SPOT_SLOPE_FF") == "1"      # slope-compensated reference (deploy.json "slope_ff")
        self.slope_set = None               # test hook: a fixed ground pitch [rad] instead of the estimate
        self.front_res = float(os.environ.get("SPOT_FRONT_RES") or biped_ref.RES_SCALE_12[1])
        # knobs for interactive use (sim_panel.py); the defaults reproduce the evaluation
        self.noise_scale = level            # sensor noise (x the training amplitudes)
        self.push_scale = level             # random velocity kicks every 5..9 s
        self.blend = 1.0                    # share of the policy residual (firmware hindBlend: 0 while sitting down)
        self.t_rate = 1.0                   # +1 along the reference, -1 plays it backwards (sitting down)
        self.q_sub = np.zeros((bo.DEC, 12))     # joint angles / servo torques at every physics step of the last 20 ms
        self.tau_sub = np.zeros((bo.DEC, 12))
        self.rng = np.random.default_rng(seed)
        self.reset()

    def res_scale(self, t: float) -> np.ndarray:
        """Residual scale (training env _res_scale_t): front legs get front_res once they are folded up."""
        s = biped_ref.RES_SCALE_12.astype(np.float64).copy()
        w = min(max((t - biped_ref.T_LIFT) / 0.5, 0.0), 1.0)
        s[[1, 2, 4, 5]] = s[[1, 2, 4, 5]] * (1.0 - w) + self.front_res * w
        return s

    def reset(self):
        rng, m, d, level = self.rng, self.m, self.d, self.level
        u = lambda a, n=None: rng.uniform(-a, a, n) * level
        base = bo._W["base"]
        scale = 1.0 + u(0.10)
        m.body_mass[:] = bo._W["mass"] * scale
        m.body_inertia[:] = bo._W["inertia"] * scale
        m.body_ipos[:] = bo._W["ipos"]
        m.body_ipos[base] += np.array([u(0.008), u(0.005), u(0.006)])
        m.geom_friction[:, 0] = bo._W["friction"][:, 0] * (1.0 + u(0.3))
        self.kp, self.kd, self.tau = bo.KP * (1 + u(0.12)), bo.KD * (1 + u(0.15)), bo.TAU * (1 + u(0.06))
        self.lag_n = int(rng.integers(5, 21)) if level > 0 else 12
        self.q_bias = u(0.02, 12)
        self.mujoco.mj_resetData(m, d)
        q0 = biped_ref.ref_state(0.0)[0].astype(np.float64)
        d.qpos[2] = biped_ref.ref_state(0.0)[2] + 0.004
        d.qpos[7:19] = q0 + u(0.02, 12)
        self.mujoco.mj_forward(m, d)
        self.t = 0.0
        self.tgt = q0.copy()
        self.lag = [q0.copy() for _ in range(self.lag_n)]
        self.cmd = np.zeros(3, np.float32)
        self.gait = 0.0
        self.hold = biped_ref.HeadingHold()
        self.slope_est = biped_ref.SlopeEstimator()
        self.stab = biped_ref.BipedStabilizer()
        self.last = np.zeros(12, np.float32)
        self.act_f = np.zeros(12, np.float32)
        self.mat = np.zeros(9)
        self.next_push = rng.uniform(9.0, 13.0)

    def slope(self) -> float:
        """Ground pitch along the heading that the reference is corrected for [rad]."""
        if not self.slope_ff:
            return 0.0
        return self.slope_est.pitch(self.t) if self.slope_set is None else self.slope_set

    def roll_slope(self) -> float:
        """Ground roll along the heading that the reference is corrected for [rad]."""
        if not self.slope_ff or self.slope_set is not None:
            return 0.0
        return self.slope_est.roll(self.t)

    def step(self, vx: float, wz: float, allow_catch: bool = True) -> bool:
        m, d, rng, level = self.m, self.d, self.rng, self.level
        self.mujoco.mju_quat2Mat(self.mat, d.qpos[3:7])
        noise = lambda a, n: rng.uniform(-a, a, n) * self.noise_scale
        g_obs = -self.mat[6:9] + noise(0.02, 3)
        w_obs = d.qvel[3:6] + noise(0.03, 3) / 0.25
        mat_s = np.array([0, 0, 0, 0, 0, 0, -g_obs[0], -g_obs[1], -g_obs[2]], dtype=np.float64)
        catch_vx = 0.0
        if self.use_hold and self.t > biped_ref.T_UP + 0.3 and self.t_rate > 0:
            catch_vx = self.stab.catch_step_vx(self.t, mat_s, w_obs, vx, wz, bo.STEP, allow=allow_catch)
            rate = float(self.mat[6:9] @ d.qvel[3:6]) + rng.normal(0, 0.02) * self.noise_scale      # what the gyro gives
            vx_eff = catch_vx if abs(catch_vx) > biped_ref.MOVE_VX else biped_ref.scale_vx(vx)
            wz = self.hold(vx_eff, wz, rate, bo.STEP)
            vx = vx_eff
        goal = np.array([vx, 0.0, wz], np.float32) if self.t > biped_ref.T_UP + 0.3 and self.t_rate > 0 else np.zeros(3, np.float32)
        # Fast-path command response during Capture-Point reflex step (0.55 vs 0.10) so recovery step launches immediately!
        cmd_a = 0.55 if abs(catch_vx) > biped_ref.MOVE_VX else biped_ref.CMD_ALPHA
        self.cmd += cmd_a * (goal - self.cmd)
        moving = (abs(self.cmd[0]) > biped_ref.MOVE_VX or abs(self.cmd[2]) > biped_ref.MOVE_WZ) and self.t_rate > 0
        self.gait = (self.gait + 2 * math.pi * biped_ref.GAIT_HZ * bo.STEP) % (2 * math.pi) if moving and self.t > 0 else 0.0
        clock = [math.sin(self.gait), math.cos(self.gait)] if moving else [0.0, 0.0]
        obs = np.concatenate([
            g_obs, w_obs * 0.25, self.cmd * np.array([2.0, 2.0, 0.25]),
            d.qpos[7:19] + self.q_bias + noise(0.01, 12), d.qvel[6:18] * 0.05 + noise(0.02, 12), self.last,
            [biped_ref.phase(self.t)], clock if self.clock else []]).astype(np.float32)
        if self.slope_ff:
            yaw_rate = float(self.mat[6:9] @ d.qvel[3:6]) + rng.normal(0, 0.02) * self.noise_scale
            self.slope_est.update(self.t, obs[:3], obs[9:21], yaw_rate, bo.STEP)
        act = self.actor(obs)
        act[list(biped_ref.SHOULDERS)] = 0.0
        self.act = act
        self.act_f = (self.act_f + self.act_filter * (act - self.act_f)).astype(np.float32) if self.act_filter < 1.0 else act
        self.last = self.act_f
        stab_off = self.stab.step(self.t, mat_s, w_obs, moving, self.t_rate < 0, bo.STEP)
        raw = (biped_ref.ref_state(self.t)[0] + biped_ref.slope_offset(self.t, self.slope())
               + biped_ref.roll_slope_offset(self.t, self.roll_slope())
               + biped_ref.swing_offset(self.gait, moving, float(self.cmd[2]))
               + self.blend * self.act_f * self.res_scale(self.t)
               + stab_off)
        self.tgt = np.clip(np.clip(raw, self.tgt - bo.VMAX * bo.STEP, self.tgt + bo.VMAX * bo.STEP), bo.LO, bo.HI)
        if self.push_scale > 0 and self.t >= self.next_push:
            d.qvel[0:2] += rng.uniform(-0.06, 0.06, 2) * self.push_scale
            d.qvel[3:5] += rng.uniform(-0.2, 0.2, 2) * self.push_scale
            self.next_push += rng.uniform(5.0, 9.0)
        for k in range(bo.DEC):
            self.lag.append(self.tgt)
            target = self.lag.pop(0)
            v = np.clip(d.qvel[6:18], -bo.NOLOAD, bo.NOLOAD)
            eff = self.kp * (target - d.qpos[7:19]) - self.kd * v
            d.ctrl[:] = np.clip(eff, np.maximum(self.tau * (-1 - v / bo.NOLOAD), -self.tau),
                                np.minimum(self.tau * (1 - v / bo.NOLOAD), self.tau))
            self.mujoco.mj_step(m, d)
            self.q_sub[k] = d.qpos[7:19]
            self.tau_sub[k] = d.ctrl
        self.t = max(0.0, self.t + bo.STEP * self.t_rate)
        self.mujoco.mju_quat2Mat(self.mat, d.qpos[3:7])
        theta = math.atan2(self.mat[6], self.mat[8])
        fallen = (abs(theta - biped_ref.ref_state(self.t)[1]) > 0.6 or abs(self.mat[7]) > 0.5 or d.qpos[2] < 0.10
                  or (self.t > biped_ref.T_UP and d.qpos[2] < 0.24)
                  or (self.t > biped_ref.T_SIT and bo.body_touches_ground(d)))
        return not fallen


def _episode(job):
    actor_path, name, seed, secs, hold = job
    sim = Sim(actor_path, seed, hold=hold)
    vx, wz = CMDS[name]
    walk_from = biped_ref.T_UP + 2.0
    start, v_sum, w_sum, roll2, n, yaw_prev, yaw_total = None, 0.0, 0.0, 0.0, 0, None, 0.0
    for _ in range(int((walk_from + secs) / bo.STEP)):
        if not sim.step(vx, wz):
            return name, False, sim.t, 0.0, 0.0, 0.0, 0.0
        if sim.t >= walk_from:
            mat = sim.mat
            yaw = math.atan2(-mat[1], mat[4])          # heading from the body lateral axis (well defined upright)
            if yaw_prev is not None:
                yaw_total += math.atan2(math.sin(yaw - yaw_prev), math.cos(yaw - yaw_prev))
            yaw_prev = yaw
            fwd = np.array([math.cos(yaw), math.sin(yaw)])
            v_sum += float(sim.d.qvel[:2] @ fwd)
            roll2 += math.asin(max(-1.0, min(1.0, mat[7]))) ** 2
            n += 1
    return name, True, sim.t, v_sum / n, yaw_total / (n * bo.STEP), math.degrees(math.sqrt(roll2 / n)), math.degrees(yaw_total)


def view(actor_path: str | None):
    import ctypes

    import mujoco.viewer

    sim = Sim(actor_path, int(time.time()), level=0.0)
    key = lambda vk: bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)
    print("arrows: walk / turn    Backspace: restart    close the window to quit")
    with mujoco.viewer.launch_passive(sim.m, sim.d) as v:
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.3, 120.0, -15.0
        fall_t = 0.0
        while v.is_running():
            t0 = time.perf_counter()
            vx = 0.12 * key(0x26) - 0.06 * key(0x28)
            wz = 0.4 * key(0x25) - 0.4 * key(0x27)
            ok = sim.step(vx, wz)
            fall_t = 0.0 if ok else fall_t + bo.STEP
            if fall_t > 1.0 or key(0x08):
                sim.reset()
                fall_t = 0.0
            v.cam.lookat[:] = [sim.d.qpos[0], sim.d.qpos[1], 0.22]
            v.sync()
            time.sleep(max(0.0, bo.STEP - (time.perf_counter() - t0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", help="run directory, .pt file, or 'zero' (scripted reference only)")
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--no_hold", action="store_true", help="policy alone, without the heading-hold loop")
    ap.add_argument("--int8", action="store_true", help="evaluate with the int8 weights the STM32 would use")
    ap.add_argument("--trials", type=int, default=16)
    ap.add_argument("--secs", type=float, default=12.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    ckpt = None if args.ckpt == "zero" else find_ckpt(args.ckpt)
    path = export_npz(ckpt, args.int8) if ckpt else None
    print("checkpoint:", ckpt)
    if args.view:
        view(path)
        return
    with mp.Pool(args.workers) as pool:
        res = pool.map(_episode, [(path, n, 100 + i, args.secs, not args.no_hold) for n in CMDS for i in range(args.trials)])
    for name, (vx, wz) in CMDS.items():
        rows = [r for r in res if r[0] == name]
        up = [r for r in rows if r[1]]
        line = f"{name:15s} upright {len(up):2d}/{len(rows)}"
        if up:
            a = np.array([r[3:6] for r in up]).mean(0)
            line += f"  speed {a[0]:+.3f} m/s (cmd {vx:+.2f})  yaw rate {a[1]:+.3f} rad/s (cmd {wz:+.1f})  roll rms {a[2]:4.1f} deg"
        falls = [r[2] for r in rows if not r[1]]
        if falls:
            line += f"  fell at {np.mean(falls):.1f} s on average"
        print(line)


if __name__ == "__main__":
    main()
