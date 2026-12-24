"""Train SpotMicro 20kg policies (walk/recover/jump & pop-up biped) in Isaac Lab with RSL-RL.

Outputs both RSL-RL checkpoints and STM32-compatible `model.pt` (`actor.0.weight` ...).
Usage:
  D:\isaac_env\Scripts\python.exe isaac_rl\train.py --task walk  --num_envs 2048 --max_iterations 2000
  D:\isaac_env\Scripts\python.exe isaac_rl\train.py --task biped --num_envs 2048 --max_iterations 2200
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
try:
    import h5py  # Preload before Kit modifies DLL search path
except ImportError:
    pass
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train SpotMicro in Isaac Sim / Isaac Lab.")
parser.add_argument("--task", default="walk", choices=["walk", "biped", "biped_stand", "biped_walk"])
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--max_iterations", type=int, default=2000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", default=None, help="Output directory (default: isaac_rl/runs/<task>)")
parser.add_argument("--resume_ckpt", default=None, help="Path to RSL-RL checkpoint to resume/fine-tune from")
parser.add_argument("--gui", action="store_true", help="Show live Isaac Sim GUI viewport while training")
parser.add_argument("--render_interval", type=int, default=40, help="Physics steps between GUI renders when --gui is set")
parser.add_argument("--recover_frac", type=float, default=None, help="Override recover_frac for walk task")
parser.add_argument("--ep_len", type=float, default=None, help="Override episode_length_s")
parser.add_argument("--no_jump", action="store_true", help="Disable jump triggers during walk training")
parser.add_argument("--wide_joints", action="store_true", help="Test widened shoulder/hip bounds (1.0, 2.25) for roll=pi recovery")
parser.add_argument("--rec_curric_steps", type=int, default=None, help="Override recover_curriculum_steps")
parser.add_argument("--reset_std", type=float, default=None, help="Override policy action noise std after loading ckpt")
parser.add_argument("--no_load_optim", action="store_true", help="Load only model weights when resuming from ckpt")
parser.add_argument("--bc_coef", type=float, default=0.0, help="Fallen-state DAgger BC toward keyframe recovery expert (0=off)")
parser.add_argument("--bc_epochs", type=int, default=4, help="BC passes over fallen states per PPO iteration")
parser.add_argument("--mirror_coef", type=float, default=0.0, help="Left/right symmetry mirror loss on upright states (0=off)")
parser.add_argument("--fall_penalty", type=float, default=None, help="Override per-step constant fall penalty (walk)")
parser.add_argument("--expert_recover", action="store_true", help="Hybrid: keyframe expert drives servos while fallen (walk)")
parser.add_argument("--heading_kp", type=float, default=None, help="Outer-loop heading hold gain during training (walk, 0=off)")
parser.add_argument("--overspeed", type=float, nargs=2, default=None, metavar=("QUAD", "LIN"), help="Overspeed penalty coefs (default 3.0 1.5)")
parser.add_argument("--entropy_coef", type=float, default=None, help="PPO entropy bonus (default 0.0026)")
parser.add_argument("--sole", action="store_true", help="Robot with rear soles (sim/usd_sole); biped tasks use the sole reference")
parser.add_argument("--facet", type=float, nargs=2, default=None, metavar=("MM", "DEG"),
                    help="Robot with a flat facet cut into both rear treads (make_facet_urdf.py, build_usd.py --facet, facet_ref.py first); implies --sole")
parser.add_argument("--facet_pad", type=float, default=0.0, help="Extra rubber [mm] over the rear tread before the facet cut (with --facet; MM is then from the padded bottom)")
parser.add_argument("--act_filter", type=float, default=None, help="biped_walk: low-pass on the policy action (0.5 = 5.5 Hz cut-off; 1 = off)")
parser.add_argument("--front_res", type=float, default=None, help="biped_walk: front-leg residual scale [rad] once the front legs are up (default 0.4)")
parser.add_argument("--smooth", type=float, default=None, help="biped_walk: weight of the anti-jitter penalties (0 = off)")
parser.add_argument("--smooth_sat", action="store_true", help="biped_walk: saturate the joint-speed smoothness terms early (keeps balance moves cheap)")
parser.add_argument("--force_noise", type=float, default=None, help="biped_walk: max std [N] of a sustained random horizontal push (OU, tau 0.3 s)")
parser.add_argument("--swing_scale", type=float, default=None, help="biped_walk: step amplitude factor on the reference swing and clearance target")
parser.add_argument("--smooth_up_w", type=float, default=None, help="biped_walk: smoothness weight during the stand-up (t < T_UP + 1 s); full weight afterwards")
parser.add_argument("--step_gain", type=float, default=None, help="walk: reward weight for the lowest foot's last swing peak (higher steps on all legs)")
parser.add_argument("--step_target", type=float, default=None, help="walk: swing peak [m] that earns the full --step_gain (default 0.03)")
parser.add_argument("--terrain", action="store_true", help="walk: rough-terrain curriculum (spot_terrain.py: slopes <= 10 deg, bumps +-1.5 cm, steps <= 2 cm)")
parser.add_argument("--slope_ff", action="store_true", help="biped_walk: slope-compensated stand-up reference (biped_ref.slope_offset)")
parser.add_argument("--terrain_init_level", type=int, default=2, help="walk --terrain: highest starting difficulty row (0..9)")
parser.add_argument("--roll_level", type=float, default=None, help="walk: extra penalty weight on roll (g_y^2) while upright")
parser.add_argument("--stumble", type=float, default=None, help="walk: penalty per lower leg hitting an edge sideways")
parser.add_argument("--walk_level", action="store_true", help="walk: VMC roll-levelling layer after the policy (vmc.WalkLevel; firmware / MuJoCo must apply it too)")
parser.add_argument("--layers", action="store_true", help="walk: train with sim_panel's layers in the loop (rear lift, shoulder turning, wide stance)")
parser.add_argument("--tgt_smooth", type=float, default=None, help="walk: penalty on the 2nd difference of the final servo targets")
parser.add_argument("--rear_lift", type=float, default=None, help="walk: reward weight for the peak-hold swing height (lowest foot + rear feet)")
parser.add_argument("--rear_target", type=float, default=None, help="walk: swing height [m] that earns the full --rear_lift (default 0.03)")
parser.add_argument("--climb_focus", action="store_true", help="walk --terrain: more climbing-steps and block tiles (spot_terrain.climb_terrains)")
parser.add_argument("--stance_frac", type=float, default=None, help="Biped tasks: share of episodes that start from the 4-leg stance at t=0 (prepare + stand-up + walk); default from the env cfg (biped_walk 0.15)")
parser.add_argument("--rand", type=float, default=1.0, help="Domain randomization strength: scales mass/COM/friction/actuator-gain/joint-friction ranges and pushes around their defaults (1.0 = unchanged)")
parser.add_argument("--init_std", type=float, default=None, help="Initial action noise std for a new policy")
parser.add_argument("--lr", type=float, default=None, help="Initial PPO learning rate (applied after loading a ckpt)")
parser.add_argument("--critic_warmup", type=int, default=0, help="Iterations of critic-only training (actor frozen) after resume")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
if args_cli.facet:                      # before anything imports biped_ref / spotmicro_cfg
    os.environ["SPOT_FACET_MM"], os.environ["SPOT_FACET_TILT"] = "%g" % args_cli.facet[0], "%g" % args_cli.facet[1]
    args_cli.sole = True
    os.environ["SPOT_FACET_PAD"] = "%g" % args_cli.facet_pad
args_cli.headless = not args_cli.gui
if args_cli.gui and "--/app/vulkan=" not in (getattr(args_cli, "kit_args", "") or ""):
    args_cli.kit_args = ((getattr(args_cli, "kit_args", "") or "") + " --/app/vulkan=false").strip()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlVecEnvWrapper

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from isaac_rl.spotmicro_env import (SpotMicroBipedEnv, SpotMicroBipedEnvCfg, SpotMicroBipedStandEnv, SpotMicroBipedStandEnvCfg,
                                    SpotMicroBipedWalkEnv, SpotMicroBipedWalkEnvCfg,
                                    SpotMicroWalkEnv, SpotMicroWalkEnvCfg)
from isaac_rl.recover_expert import EXPERT_UP_MAX, expert_action_from_obs, mirror_joints, mirror_obs46
from rsl_rl.algorithms import PPO

_MIRROR_STATE: dict = {}


def walk_mirror_augment(obs=None, actions=None, env=None):
    """rsl_rl symmetry hook: returns [original; mirrored]. Fallen states are left un-mirrored (identity) because the
    recovery expert deliberately breaks the tie at 180 deg; this makes their mirror loss exactly zero."""
    obs_out, act_out = None, None
    if obs is not None:
        pol = obs["policy"]
        keep = (-pol[:, 2]) < EXPERT_UP_MAX
        _MIRROR_STATE["keep"] = keep
        m = mirror_obs46(pol)
        m[keep] = pol[keep]
        obs_m = obs.clone()
        obs_m["policy"] = m  # critic obs unused by the mirror loss (actor only)
        obs_out = torch.cat([obs, obs_m], dim=0)
    if actions is not None:
        am = mirror_joints(actions)
        keep = _MIRROR_STATE.get("keep")
        if keep is not None and keep.shape[0] == actions.shape[0]:
            am[keep] = actions[keep]
        act_out = torch.cat([actions, am], dim=0)
    return obs_out, act_out


def biped_mirror_augment(obs=None, actions=None, env=None):
    """Left/right symmetry for the stand-up task (no fallen-state exception: nose-up gravity looks 'fallen')."""
    obs_out, act_out = None, None
    if obs is not None:
        obs_m = obs.clone()
        m = mirror_obs46(obs["policy"])
        if m.shape[-1] >= 48:          # walking: the mirrored gait is half a clock cycle later
            m[..., 46:48] = -m[..., 46:48]
        obs_m["policy"] = m
        obs_out = torch.cat([obs, obs_m], dim=0)
    if actions is not None:
        act_out = torch.cat([actions, mirror_joints(actions)], dim=0)
    return obs_out, act_out


class PPOWithRecoverBC(PPO):
    """PPO + DAgger behaviour cloning of the keyframe recovery expert on on-policy fallen states."""

    bc_coef: float = 0.0
    bc_epochs: int = 4
    bc_optimizer = None

    anchor_coef: float = 4.0
    critic_warmup: int = 0
    _upd_count: int = 0

    def _set_actor_trainable(self, flag: bool) -> None:
        for p in self.policy.actor.parameters():
            p.requires_grad_(flag)
        for name in ("std", "log_std"):
            if hasattr(self.policy, name):
                getattr(self.policy, name).requires_grad_(flag)

    def update(self) -> dict[str, float]:
        self._upd_count += 1
        if self._upd_count <= self.critic_warmup:
            # Critic-only warm-up after a reward change: actor frozen, fixed LR (KL=0 would otherwise inflate the
            # adaptive LR to 1e-2 and blow up the actor once unfrozen), no BC.
            if self._upd_count == 1:
                self._saved_lr, self._saved_sched = self.learning_rate, self.schedule
                self.schedule = "fixed"
                self.learning_rate = 1.0e-3         # for the critic; the actor resumes with the saved LR (--lr)
                for g in self.optimizer.param_groups:
                    g["lr"] = self.learning_rate
                self._set_actor_trainable(False)
                print(f"[Train] Critic warm-up for {self.critic_warmup} iterations (actor frozen)")
            loss_dict = super().update()
            if self._upd_count == self.critic_warmup:
                self._set_actor_trainable(True)
                self.schedule = self._saved_sched
                self.learning_rate = self._saved_lr
                for g in self.optimizer.param_groups:
                    g["lr"] = self.learning_rate
                print("[Train] Critic warm-up done, actor unfrozen")
            return loss_dict
        fallen_obs, upright_obs = None, None
        if self.bc_coef > 0.0:
            pol = self.storage.observations["policy"].flatten(0, 1)
            mask = (-pol[:, 2]) < EXPERT_UP_MAX
            if int(mask.sum()) > 64:
                fallen_obs = pol[mask].detach().clone()
                up_idx = (~mask).nonzero(as_tuple=False).squeeze(-1)
                up_idx = up_idx[torch.randperm(up_idx.numel(), device=up_idx.device)[:16384]]
                upright_obs = pol[up_idx].detach().clone()
        loss_dict = super().update()
        if fallen_obs is not None:
            if self.bc_optimizer is None:
                self.bc_optimizer = torch.optim.Adam(self.policy.actor.parameters(), lr=1e-4)
            tgt, _ = expert_action_from_obs(fallen_obs)
            with torch.no_grad():
                # Anchor: freeze the PPO-updated upright behaviour so BC only reshapes fallen behaviour
                ref_up = self.policy.actor(upright_obs)
            n, nu = fallen_obs.shape[0], upright_obs.shape[0]
            bs = min(n, 4096)
            n_mb = max(1, (n + bs - 1) // bs)
            bs_up = max(1, nu // n_mb)
            bc_last, anc_last = 0.0, 0.0
            for _ in range(self.bc_epochs):
                perm = torch.randperm(n, device=fallen_obs.device)
                perm_u = torch.randperm(nu, device=fallen_obs.device)
                for j, i in enumerate(range(0, n, bs)):
                    idx = perm[i : i + bs]
                    iu = perm_u[j * bs_up : (j + 1) * bs_up]
                    bc = torch.nn.functional.mse_loss(self.policy.actor(fallen_obs[idx]), tgt[idx])
                    anc = torch.nn.functional.mse_loss(self.policy.actor(upright_obs[iu]), ref_up[iu])
                    loss = self.bc_coef * bc + self.anchor_coef * anc
                    self.bc_optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(), 1.0)
                    self.bc_optimizer.step()
                    bc_last, anc_last = float(bc.item()), float(anc.item())
            loss_dict["recover_bc"] = bc_last
            loss_dict["bc_anchor"] = anc_last
            loss_dict["recover_bc_n"] = float(n)
        return loss_dict


@configclass
class SpotMicroPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 100
    experiment_name = "spotmicro"
    store_code_state = False
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.28,
        actor_obs_normalization=False,  # Keep raw obs for direct STM32H523 deployment
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=args_cli.entropy_coef if args_cli.entropy_coef is not None else 0.0026,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


def export_stm32_pt(runner: OnPolicyRunner, out_path: str) -> None:
    """Save STM32 export_policy.py compatible dict (`actor.0.weight`, `actor.2.weight`, ...)."""
    sd = runner.alg.policy.state_dict()
    mapped = {}
    for k, v in sd.items():
        if k.startswith("actor."):
            mapped[k] = v.detach().cpu()
    torch.save({"model": mapped, "hidden": [256, 256, 128]}, out_path)
    print(f"[Export] Saved STM32-compatible actor weights -> {out_path}")


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args_cli.task == "walk":
        env_cfg = SpotMicroWalkEnvCfg()
        env_cls = SpotMicroWalkEnv
    elif args_cli.task == "biped_stand":
        env_cfg = SpotMicroBipedStandEnvCfg()
        env_cls = SpotMicroBipedStandEnv
    elif args_cli.task == "biped_walk":
        env_cfg = SpotMicroBipedWalkEnvCfg()
        env_cls = SpotMicroBipedWalkEnv
    else:
        env_cfg = SpotMicroBipedEnvCfg()
        env_cls = SpotMicroBipedEnv

    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.sole:
        from isaac_rl.spotmicro_cfg import FACET_USD_PATH, SOLE_USD_PATH, make_spotmicro_cfg

        env_cfg.robot = make_spotmicro_cfg(FACET_USD_PATH if args_cli.facet else SOLE_USD_PATH)
        if args_cli.task in ("biped_stand", "biped_walk"):
            env_cfg.sole = True
    env_cfg.seed = args_cli.seed
    if args_cli.stance_frac is not None and hasattr(env_cfg, "stance_start_frac"):
        env_cfg.stance_start_frac = args_cli.stance_frac
        print(f"[Train] stance_start_frac -> {args_cli.stance_frac}")
    if args_cli.rand != 1.0:
        k = args_cli.rand

        def wide(rng, lo_floor=0.05):          # (lo, hi) around its centre, k times wider
            c, h = 0.5 * (rng[0] + rng[1]), 0.5 * (rng[1] - rng[0]) * k
            return (max(c - h, lo_floor), c + h)

        ev = env_cfg.events
        for name, key in (("physics_material", "static_friction_range"), ("physics_material", "dynamic_friction_range"),
                          ("randomize_mass", "mass_distribution_params"), ("randomize_actuator", "stiffness_distribution_params"),
                          ("randomize_actuator", "damping_distribution_params"), ("joint_params", "friction_distribution_params"),
                          ("joint_params", "armature_distribution_params")):
            term = getattr(ev, name, None)
            if term is not None and key in term.params:
                term.params = dict(term.params)
                term.params[key] = wide(term.params[key], 0.3 if "friction" in key and name == "physics_material" else 0.1)
        com = getattr(ev, "randomize_base_com", None)
        if com is not None:
            com.params = dict(com.params)
            com.params["com_range"] = {a: (v[0] * k, v[1] * k) for a, v in com.params["com_range"].items()}
        push = getattr(ev, "push_robot", None)
        if push is not None:
            push.params = dict(push.params)
            push.params["velocity_range"] = {a: (v[0] * k, v[1] * k) for a, v in push.params["velocity_range"].items()}
        print(f"[Train] domain randomization x{k}: mass {ev.randomize_mass.params['mass_distribution_params']}, "
              f"friction {ev.physics_material.params['static_friction_range']}, push {push.params['velocity_range'] if push else None}")
    if args_cli.recover_frac is not None:
        env_cfg.recover_frac = args_cli.recover_frac
    if args_cli.ep_len is not None:
        env_cfg.episode_length_s = args_cli.ep_len
    if args_cli.no_jump:
        env_cfg.enable_jump = False
    if args_cli.rec_curric_steps is not None:
        env_cfg.recover_curriculum_steps = args_cli.rec_curric_steps
    if args_cli.fall_penalty is not None:
        env_cfg.fall_penalty = args_cli.fall_penalty
    if args_cli.heading_kp is not None:
        env_cfg.heading_hold_kp = args_cli.heading_kp
    if args_cli.overspeed is not None:
        env_cfg.overspeed_quad, env_cfg.overspeed_lin = args_cli.overspeed
    if args_cli.expert_recover and args_cli.task == "walk":
        env_cfg.expert_recover = True
        print("[Train] Hybrid expert recovery active in env (policy trained for walk + stance catch)")
    if args_cli.gui:
        env_cfg.sim.render_interval = max(10, args_cli.render_interval)
        env_cfg.viewer.origin_type = "asset_root"
        env_cfg.viewer.asset_name = "robot"
        env_cfg.viewer.env_index = 0
        env_cfg.viewer.eye = (0.75, -0.75, 0.45)
        env_cfg.viewer.lookat = (0.0, 0.0, 0.0)

    deploy = {}
    if args_cli.task == "biped_walk":           # anti-jitter settings; eval / viewer / firmware export read deploy.json
        if args_cli.act_filter is not None:
            env_cfg.act_filter = args_cli.act_filter
        if args_cli.front_res is not None:
            env_cfg.front_res = args_cli.front_res
        if args_cli.smooth is not None:
            env_cfg.smooth_coef = args_cli.smooth
        env_cfg.smooth_sat = bool(args_cli.smooth_sat)
        if args_cli.force_noise is not None:
            env_cfg.force_noise = args_cli.force_noise
        if args_cli.swing_scale is not None:
            env_cfg.swing_scale = args_cli.swing_scale
        if args_cli.smooth_up_w is not None:
            env_cfg.smooth_up_w = args_cli.smooth_up_w
        env_cfg.slope_ff = args_cli.slope_ff
        deploy = {"act_filter": env_cfg.act_filter, "front_res": env_cfg.front_res, "smooth_coef": env_cfg.smooth_coef,
                  "smooth_sat": env_cfg.smooth_sat, "force_noise": env_cfg.force_noise, "swing_scale": env_cfg.swing_scale,
                  "smooth_up_w": env_cfg.smooth_up_w, "terrain": bool(args_cli.terrain), "slope_ff": env_cfg.slope_ff}
        print(f"[Train] anti-jitter: {deploy}")
    elif args_cli.task == "walk" and any(v is not None for v in (args_cli.act_filter, args_cli.smooth, args_cli.step_gain)):
        if args_cli.act_filter is not None:
            env_cfg.act_filter = args_cli.act_filter
        if args_cli.smooth is not None:
            env_cfg.smooth_coef = args_cli.smooth
        if args_cli.step_gain is not None:
            env_cfg.step_gain = args_cli.step_gain
        if args_cli.step_target is not None:
            env_cfg.step_target = args_cli.step_target
        if args_cli.roll_level is not None:
            env_cfg.roll_level = args_cli.roll_level
        if args_cli.stumble is not None:
            env_cfg.stumble_coef = args_cli.stumble
        env_cfg.walk_level = bool(args_cli.walk_level)
        env_cfg.layers = bool(args_cli.layers)
        if args_cli.tgt_smooth is not None:
            env_cfg.tgt_smooth = args_cli.tgt_smooth
        if args_cli.rear_lift is not None:
            env_cfg.rear_lift = args_cli.rear_lift
        if args_cli.rear_target is not None:
            env_cfg.rear_target = args_cli.rear_target
        deploy = {"act_filter": env_cfg.act_filter, "smooth_coef": env_cfg.smooth_coef, "step_gain": env_cfg.step_gain,
                  "step_target": env_cfg.step_target, "facet": list(args_cli.facet) if args_cli.facet else None,
                  "terrain": bool(args_cli.terrain), "roll_level": env_cfg.roll_level, "stumble_coef": env_cfg.stumble_coef,
                  "walk_level": env_cfg.walk_level, "layers": env_cfg.layers, "tgt_smooth": env_cfg.tgt_smooth, "rear_lift": env_cfg.rear_lift, "rear_target": env_cfg.rear_target}
        print(f"[Train] anti-jitter (walk): {deploy}")
    if args_cli.terrain and args_cli.task == "walk":
        from isaac_rl.spot_terrain import SPOT_TERRAINS_CFG, HeightMapTerrainImporter, climb_terrains

        if args_cli.climb_focus:
            SPOT_TERRAINS_CFG = climb_terrains()
        env_cfg.terrain = env_cfg.terrain.replace(
            terrain_type="generator", terrain_generator=SPOT_TERRAINS_CFG,
            max_init_terrain_level=args_cli.terrain_init_level, class_type=HeightMapTerrainImporter,
        )
        print(f"[Train] rough terrain: {list(SPOT_TERRAINS_CFG.sub_terrains)} | rows {SPOT_TERRAINS_CFG.num_rows} "
              f"x cols {SPOT_TERRAINS_CFG.num_cols} | start level <= {args_cli.terrain_init_level}")

    if args_cli.terrain and args_cli.task == "biped_walk":
        from isaac_rl.spot_terrain import BIPED_TERRAINS_CFG, HeightMapTerrainImporter

        env_cfg.terrain = env_cfg.terrain.replace(
            terrain_type="generator", terrain_generator=BIPED_TERRAINS_CFG,
            max_init_terrain_level=args_cli.terrain_init_level, class_type=HeightMapTerrainImporter,
        )
        print(f"[Train] biped rough terrain: {list(BIPED_TERRAINS_CFG.sub_terrains)} | start level <= {args_cli.terrain_init_level}")

    out_dir = args_cli.out or os.path.join(REPO_ROOT, "isaac_rl", "runs", args_cli.task)
    os.makedirs(out_dir, exist_ok=True)
    env_cfg.log_dir = out_dir
    if deploy:
        import json

        with open(os.path.join(out_dir, "deploy.json"), "w") as f:
            json.dump(deploy, f, indent=1)

    raw_env = env_cls(cfg=env_cfg)
    if args_cli.wide_joints:
        lo = torch.tensor([-1.00, -2.25, -1.25] * 4, device=raw_env.device)
        hi = torch.tensor([1.00, 2.25, 1.57] * 4, device=raw_env.device)
        raw_env._joint_lo[:] = lo
        raw_env._joint_hi[:] = hi
        raw_env._act_scale[:] = torch.tensor([1.00, 2.25, 1.57] * 4, device=raw_env.device)
        lims = torch.stack([lo, hi], dim=-1).unsqueeze(0).expand(raw_env.num_envs, -1, -1)
        raw_env._robot.write_joint_position_limit_to_sim(lims, joint_ids=raw_env._joint_ids)
    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=1.0)

    agent_cfg = SpotMicroPPORunnerCfg()
    agent_cfg.seed = args_cli.seed
    agent_cfg.max_iterations = args_cli.max_iterations
    agent_cfg.experiment_name = args_cli.task

    if args_cli.init_std is not None:
        agent_cfg.policy.init_noise_std = args_cli.init_std
    train_cfg = agent_cfg.to_dict()
    if args_cli.task == "walk" and args_cli.mirror_coef > 0.0:
        train_cfg["algorithm"]["symmetry_cfg"] = {
            "use_data_augmentation": False,
            "use_mirror_loss": True,
            "mirror_loss_coeff": args_cli.mirror_coef,
            "data_augmentation_func": walk_mirror_augment,
        }
    elif args_cli.task in ("biped_stand", "biped_walk") and args_cli.mirror_coef > 0.0:
        train_cfg["algorithm"]["symmetry_cfg"] = {
            "use_data_augmentation": False,
            "use_mirror_loss": True,
            "mirror_loss_coeff": args_cli.mirror_coef,
            "data_augmentation_func": biped_mirror_augment,
        }
    runner = OnPolicyRunner(vec_env, train_cfg, log_dir=out_dir, device="cuda:0")
    if (args_cli.task == "walk" and args_cli.bc_coef > 0.0) or args_cli.critic_warmup > 0:
        runner.alg.__class__ = PPOWithRecoverBC
        runner.alg.bc_coef = args_cli.bc_coef if args_cli.task == "walk" else 0.0
        runner.alg.bc_epochs = args_cli.bc_epochs
        runner.alg.critic_warmup = args_cli.critic_warmup
        if runner.alg.bc_coef > 0.0:
            print(f"[Train] Recovery-expert DAgger BC enabled (coef={args_cli.bc_coef}, epochs={args_cli.bc_epochs})")
    if args_cli.mirror_coef > 0.0:
        print(f"[Train] L/R mirror loss enabled on upright states (coef={args_cli.mirror_coef})")
    if not args_cli.resume_ckpt and args_cli.sole and args_cli.task in ("biped_stand", "biped_walk"):
        # the scripted reference already stands on soles: start the residual policy from (almost) doing nothing
        with torch.no_grad():
            actor = runner.alg.policy.actor
            last = [m for m in actor.modules() if isinstance(m, torch.nn.Linear)][-1]
            last.weight *= 0.01
            last.bias.zero_()
    if args_cli.resume_ckpt:
        print(f"[Train] Loading checkpoint {args_cli.resume_ckpt} (load_optimizer={not args_cli.no_load_optim})")
        runner.load(args_cli.resume_ckpt, load_optimizer=not args_cli.no_load_optim)
    if args_cli.reset_std is not None and hasattr(runner.alg.policy, "std"):
        runner.alg.policy.std.data.fill_(args_cli.reset_std)
        print(f"[Train] Reset policy action noise std -> {args_cli.reset_std}")

    # A resumed policy has small action noise on the rear legs (std 0.02-0.04): its adaptive LR settles around 1e-4. Starting
    # at the default 1e-3 made the first update destroy the policy (surrogate loss +0.09..+0.21, biped_terrain_v1 / v2).
    if args_cli.resume_ckpt and args_cli.lr is None:
        args_cli.lr = 3.0e-5
    if args_cli.lr is not None:
        runner.alg.learning_rate = args_cli.lr
        for g in runner.alg.optimizer.param_groups:
            g["lr"] = args_cli.lr
        print(f"[Train] Initial learning rate -> {args_cli.lr}")

    print(f"[Train] Task={args_cli.task} | envs={args_cli.num_envs} | iters={args_cli.max_iterations} | out={out_dir}")
    runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)

    export_stm32_pt(runner, os.path.join(out_dir, "model.pt"))
    vec_env.close()
    del runner, vec_env, raw_env
    sim_utils.SimulationContext.clear_instance()


if __name__ == "__main__":
    main()
    simulation_app.close()
