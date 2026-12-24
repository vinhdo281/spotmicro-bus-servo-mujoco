"""Comprehensive Isaac Sim verification & interactive viewer for trained SpotMicro policies.

Checks:
  - Standstill stability & zero jitter (cmd=0)
  - Straight forward/backward shoulder-90deg lock verification (max |q_shoulder| & |target_shoulder|)
  - Turning & lateral strafe smoothness
  - Fall self-recovery success rate from upside-down & side orientations
  - Vertical jump peak height & 4-foot airborne verification
  - Biped pop-up from 4-leg stance -> 2-leg balance & walk
  - Zero link-to-link self-collision and zero floor fall-through (min_link_z > 0)
  - Sim2Real stress test with sensor noise, sparse bus readback, and 10-40ms lag
"""

from __future__ import annotations

import argparse
import math
import os
import sys

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
try:
    import h5py  # Preload before Kit modifies DLL search path
except ImportError:
    pass
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Evaluate or play SpotMicro policies in Isaac Sim.")
parser.add_argument("ckpt", help="Path to RSL-RL model_*.pt or runs/<task>/model.pt")
parser.add_argument("--task", default="walk", choices=["walk", "biped"])
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--gui", action="store_true", help="Launch Isaac Sim GUI viewport")
parser.add_argument("--mode", default="suite", choices=["suite", "stand", "fwd", "turn", "recover", "jump", "biped"])
parser.add_argument("--no_noise", action="store_true", help="Disable Sim2Real noise/lag during eval")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = not args_cli.gui
if args_cli.gui and "--/app/vulkan=" not in (getattr(args_cli, "kit_args", "") or ""):
    args_cli.kit_args = ((getattr(args_cli, "kit_args", "") or "") + " --/app/vulkan=false").strip()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import torch.nn as nn

import isaaclab.sim as sim_utils

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from isaac_rl.spotmicro_cfg import SHOULDER_INDICES
from isaac_rl.spotmicro_env import (
    FOOT_RADIUS,
    H_STAND,
    SpotMicroBipedEnv,
    SpotMicroBipedEnvCfg,
    SpotMicroWalkEnv,
    SpotMicroWalkEnvCfg,
)


def load_actor(ckpt_path: str, n_obs: int, device: str) -> nn.Module:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck["model"]
    layers = []
    idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight"))
    for i, li in enumerate(idx):
        w = sd[f"actor.{li}.weight"]
        b = sd[f"actor.{li}.bias"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        layers.append(lin)
        if i < len(idx) - 1:
            layers.append(nn.ELU())
    net = nn.Sequential(*layers).to(device).eval()
    return net


@torch.no_grad()
def run_segment(env, actor, steps: int, cmd=(0.0, 0.0, 0.0), recover_init=False, do_jump=False):
    env.cfg.recover_frac = 1.0 if recover_init else 0.0
    obs_dict, _ = env.reset()
    env._commands[:] = torch.tensor(cmd, device=env.device)
    env._cmd_timer[:] = 1e9
    up0 = (-env._robot.data.projected_gravity_b[:, 2]).clone()

    dev = env.device
    min_z = torch.tensor(1e9, device=dev)
    self_cols = torch.tensor(0.0, device=dev)
    max_sh_q = torch.tensor(0.0, device=dev)
    max_sh_tgt = torch.tensor(0.0, device=dev)
    max_qd_stand = torch.tensor(0.0, device=dev)
    peak_base_z = torch.tensor(0.0, device=dev)
    all4_air = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    vels = []
    settle_t = 25

    for t in range(steps):
        if do_jump and (t == 40 or t == 145):
            env.trigger_jump()
        act = actor(obs_dict["policy"]).clamp(-1.0, 1.0)
        obs_dict, _, _, _, _ = env.step(act)

        foot_c, _, sc = env._compute_contact_signals()
        up_step = (-env._robot.data.projected_gravity_b[:, 2]) > 0.85
        self_cols += torch.where(up_step, sc, torch.zeros_like(sc)).sum() if recover_init else sc.sum()
        # Measure peak_z and all4_air after initial drop settle (and before random 4s push unless do_jump)
        if t >= settle_t and (do_jump or t < 185):
            foot_z = env._foot_positions_w()[..., 2] - FOOT_RADIUS
            min_z = torch.minimum(min_z, torch.minimum(foot_z.min(), env._robot.data.body_pos_w[..., 2].min()))
            peak_base_z = torch.maximum(peak_base_z, env._robot.data.root_pos_w[:, 2].max())
            all4_air |= (~foot_c).all(dim=-1)

        q = env._robot.data.joint_pos[:, env._joint_ids]
        qd = env._robot.data.joint_vel[:, env._joint_ids]
        max_sh_q = torch.maximum(max_sh_q, q[:, list(SHOULDER_INDICES)].abs().max())
        max_sh_tgt = torch.maximum(max_sh_tgt, env._target_pos[:, list(SHOULDER_INDICES)].abs().max())

        if steps // 3 <= t < 185 or (recover_init or do_jump) and t >= steps // 2:
            max_qd_stand = torch.maximum(max_qd_stand, qd.abs().mean())
            vb = env._robot.data.root_lin_vel_b
            wb = env._robot.data.root_ang_vel_b
            vels.append(torch.stack([vb[:, 0].mean(), vb[:, 1].mean(), wb[:, 2].mean()]))

    up = (-env._robot.data.projected_gravity_b[:, 2]) > 0.80
    mean_v = torch.stack(vels).mean(dim=0).tolist() if vels else [0.0, 0.0, 0.0]
    res = {
        "upright_pct": round(100.0 * float(up.float().mean().item()), 1),
        "mean_z": round(float(env._robot.data.root_pos_w[:, 2].mean().item()), 4),
        "peak_z": round(float(peak_base_z.item()), 4),
        "min_link_z": round(float(min_z.item()), 5),
        "self_col_steps": round(float(self_cols.item()), 1),
        "max_shoulder_q": round(float(max_sh_q.item()), 4),
        "max_shoulder_tgt": round(float(max_sh_tgt.item()), 4),
        "mean_qd_steady": round(float(max_qd_stand.item()), 4),
        "all4_air_pct": round(100.0 * float(all4_air.float().mean().item()), 1),
        "mean_vel": [round(x, 3) for x in mean_v],
    }
    if recover_init:
        m_side = up0.abs() < 0.4
        m_180 = up0 < -0.6
        res["side_ok_pct"] = round(100.0 * float(up[m_side].float().mean().item()), 1) if m_side.any() else None
        res["upside_ok_pct"] = round(100.0 * float(up[m_180].float().mean().item()), 1) if m_180.any() else None
    return res


def main() -> None:
    if args_cli.task == "walk":
        cfg = SpotMicroWalkEnvCfg()
        n_obs = 46
        env_cls = SpotMicroWalkEnv
    else:
        cfg = SpotMicroBipedEnvCfg()
        n_obs = 45
        env_cls = SpotMicroBipedEnv

    cfg.scene.num_envs = args_cli.num_envs
    if args_cli.no_noise:
        cfg.enable_noise = False
        cfg.enable_delay = False
        cfg.enable_sparse_bus = False
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.env_index = 0
    cfg.viewer.eye = (0.75, -0.75, 0.45)
    cfg.viewer.lookat = (0.0, 0.0, 0.0)
    env = env_cls(cfg=cfg)
    env.eval_mode = True
    actor = load_actor(args_cli.ckpt, n_obs, env.device)

    try:
        _run_eval_body(env, actor)
    finally:
        env.close()
        del env
        sim_utils.SimulationContext.clear_instance()


def _run_eval_body(env, actor) -> None:
    if args_cli.gui:
        obs_dict, _ = env.reset()
        cmd_map = {
            "stand": (0.0, 0.0, 0.0),
            "fwd": (0.35, 0.0, 0.0),
            "turn": (0.20, 0.0, 0.60),
            "biped": (0.10, 0.0, 0.0),
        }
        if args_cli.mode == "recover" and args_cli.task == "walk":
            env.cfg.recover_frac = 1.0
            obs_dict, _ = env.reset()
        cmd = cmd_map.get(args_cli.mode, (0.30, 0.0, 0.0))
        env._commands[:] = torch.tensor(cmd, device=env.device)
        t = 0
        while simulation_app.is_running():
            if args_cli.mode == "jump" and t % 150 == 30:
                env.trigger_jump()
            with torch.no_grad():
                act = actor(obs_dict["policy"]).clamp(-1.0, 1.0)
            obs_dict, _, _, _, _ = env.step(act)
            t += 1
        return

    if args_cli.task == "walk":
        print("\n=== SPOTMICRO WALK/STAND/RECOVER/JUMP EVALUATION (Sim2Real noise+lag active={}) ===".format(
            not args_cli.no_noise
        ))
        for name, kw in [
            ("Standstill (0,0,0)", dict(steps=250, cmd=(0.0, 0.0, 0.0))),
            ("Forward (+0.35,0,0)", dict(steps=250, cmd=(0.35, 0.0, 0.0))),
            ("Backward (-0.25,0,0)", dict(steps=250, cmd=(-0.25, 0.0, 0.0))),
            ("Turn Left (0,0,+0.6)", dict(steps=250, cmd=(0.0, 0.0, 0.6))),
            ("Strafe Right (0,-0.15,0)", dict(steps=250, cmd=(0.0, -0.15, 0.0))),
            ("Self-Recover (fallen)", dict(steps=300, cmd=(0.0, 0.0, 0.0), recover_init=True)),
            ("Vertical Jump", dict(steps=250, cmd=(0.0, 0.0, 0.0), do_jump=True)),
        ]:
            st = run_segment(env, actor, **kw)
            print(f"  {name:24s}: {st}")
    else:
        print("\n=== SPOTMICRO BIPED (4-LEG POP-UP -> 2-LEG BALANCE/WALK) EVALUATION ===")
        for name, cmd in [("Biped Pop-Up + Stand", (0.0, 0.0, 0.0)), ("Biped Pop-Up + Walk", (0.12, 0.0, 0.0))]:
            obs_dict, _ = env.reset()
            env._commands[:] = torch.tensor(cmd, device=env.device)
            env._cmd_timer[:] = 1e9
            min_z = 1e9
            self_cols = 0.0
            vels = []
            for t in range(350):
                with torch.no_grad():
                    act = actor(obs_dict["policy"]).clamp(-1.0, 1.0)
                obs_dict, _, _, _, _ = env.step(act)
                foot_z = env._foot_positions_w()[..., 2] - FOOT_RADIUS
                min_z = min(min_z, float(foot_z.min().item()))
                _, _, sc = env._compute_contact_signals()
                self_cols += float(sc.sum().item())
                if t >= 175:
                    vb = env._robot.data.root_lin_vel_b
                    wb = env._robot.data.root_ang_vel_b
                    vels.append(torch.stack([-vb[:, 2].mean(), vb[:, 1].mean(), wb[:, 0].mean()]))
            nose_up = (-env._robot.data.projected_gravity_b[:, 0]) > 0.72
            front_air = (env._foot_positions_w()[:, :2, 2] - FOOT_RADIUS > 0.08).all(dim=-1)
            biped_ok = 100.0 * float((nose_up & front_air).float().mean().item())
            mv = [round(x, 3) for x in torch.stack(vels).mean(dim=0).tolist()]
            print(
                f"  {name:24s}: biped_ok={biped_ok:.1f}%, mean_z={env._robot.data.root_pos_w[:,2].mean():.3f}, "
                f"min_foot_z={min_z:.4f}, self_col={self_cols:.0f}, vel={mv}"
            )


if __name__ == "__main__":
    main()
    simulation_app.close()
