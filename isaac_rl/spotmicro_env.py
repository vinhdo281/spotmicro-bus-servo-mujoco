"""GPU-vectorized SpotMicro 20kg Isaac Lab environments with Sim2Real noise/lag & self-collision prevention.

Tasks:
  1) SpotMicroWalkEnv  (obs=46, act=12):
       - Standstill at neutral pose q0=0 with zero jitter
       - Forward/backward walking with shoulder joints (vai) hard-locked at 90 deg (0 rad)
       - Smooth left/right strafing & yaw turning with unlocked shoulders
       - Self-recovery from random fallen / upside-down / sideways orientations by swinging legs
       - Vertical jump on jump_flag=1 and clean cushioned landing
  2) SpotMicroBipedEnv (obs=45, act=12):
       - Starts on all 4 legs (curriculum anneals from 50% -> 0% upright assists)
       - Pops/jumps 2 front legs upward, catches balance on 2 rear legs, stands stably & walks
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import gymnasium as gym
import torch

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul

from .spotmicro_cfg import (
    ACT_SCALE_12,
    JOINT_HI_3,
    JOINT_LO_3,
    JOINT_NAMES,
    KNEE_INDICES,
    RECOVER_SCALE_12,
    SERVO_VMAX,
    SHOULDER_INDICES,
    SPOTMICRO_CFG,
)
from .recover_expert import expert_action_from_obs
from . import biped_ref
from . import vmc as vmc_ref
from .walk_layers import WalkLayers

FOOT_RADIUS = 0.0160
H_STAND = 0.1864

# Foot sphere centers in each *_lower_leg local frame (meters, matches spotmicro_esp32.urdf)
FOOT_LOCAL_OFFSETS = (
    (0.08351, 0.02495, -0.08900),   # fl
    (0.08351, -0.02485, -0.08900),  # fr
    (0.08351, 0.02495, -0.08900),   # rl
    (0.08351, -0.02485, -0.08900),  # rr
)


@configclass
class SpotMicroEventCfg:
    """Startup, reset, and interval Domain Randomization for Sim2Real transfer."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.35, 1.45),
            "dynamic_friction_range": (0.30, 1.35),
            "restitution_range": (0.0, 0.05),
            "num_buckets": 64,
        },
    )

    randomize_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

    randomize_base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.012, 0.012), "y": (-0.008, 0.008), "z": (-0.008, 0.008)},
        },
    )

    randomize_actuator = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.80, 1.20),
            "operation": "scale",
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-0.45, 0.45),
                "y": (-0.45, 0.45),
                "z": (-0.15, 0.15),
                "roll": (-1.5, 1.5),
                "pitch": (-1.5, 1.5),
                "yaw": (-0.8, 0.8),
            },
        },
    )


@configclass
class SpotMicroBipedEventCfg(SpotMicroEventCfg):
    """Gentler interval pushes for 2-legged balancing."""

    # The pop-up is very sensitive to joint dynamics (Isaac vs MuJoCo diverge there) -> randomize them
    joint_params = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "friction_distribution_params": (0.5, 2.0),
            "armature_distribution_params": (0.7, 3.0),
            "operation": "scale",
        },
    )

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 9.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {
                "x": (-0.22, 0.22),
                "y": (-0.22, 0.22),
                "z": (-0.10, 0.10),
                "roll": (-0.6, 0.6),
                "pitch": (-0.6, 0.6),
                "yaw": (-0.4, 0.4),
            },
        },
    )


@configclass
class SpotMicroWalkEnvCfg(DirectRLEnvCfg):
    episode_length_s = 16.0
    decimation = 10  # 500 Hz physics -> 50 Hz policy (DT = 0.02 s, matches STM32 firmware)
    action_space = 12
    observation_space = 46
    state_space = 71  # Asymmetric privileged critic obs

    sim: SimulationCfg = SimulationCfg(
        dt=0.002,
        render_interval=10,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2048, env_spacing=2.0, replicate_physics=True)
    events: SpotMicroEventCfg = SpotMicroEventCfg()
    robot: ArticulationCfg = SPOTMICRO_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.002,
        track_air_time=True,
        force_threshold=0.5,
    )

    # Task & Sim2Real flags
    enable_noise: bool = True
    enable_delay: bool = True
    enable_sparse_bus: bool = True
    recover_frac: float = 0.28
    recover_curriculum_steps: int = 400 * 24
    enable_jump: bool = True
    lock_straight_shoulder: bool = True
    cmd_scale: float = 1.0
    # Per-step constant penalty while fallen (up <= 0.85), walk task only; must exceed worst upright gait penalty
    fall_penalty: float = 9.0
    # Hybrid deployment: while fallen (up < 0.76) the keyframe expert (recover_expert.py) drives the servos instead
    # of the policy, exactly as robot.cpp / live_viewer do. The policy only learns walking + catching the stance.
    expert_recover: bool = False
    act_filter: float = 1.0      # anti-jitter low-pass on the action (walk task): a_f += act_filter * (a - a_f); 1 = off
    smooth_coef: float = 0.0     # walk task: weight of the extra anti-jitter penalties (raw action rate / 2nd difference)
    step_gain: float = 0.0       # walk task: reward for the lowest of the 4 feet's last swing peaks (higher steps, all legs)
    step_target: float = 0.03    # m, swing peak that earns the full step_gain
    # Swing height from an envelope follower (peak hold, tau 0.8 s) instead of the last-touchdown peak above: contact
    # flicker overwrote that peak (front feet: 1.8 cm real, 0.7 cm credited), so the shuffling rear feet got no usable
    # signal. Reward = rear_lift * (0.5 * lowest foot + 0.5 * mean of the rear feet), full at rear_target.
    rear_lift: float = 0.0
    rear_target: float = 0.03    # m
    # Outer-loop heading hold (walk): while the user's yaw-rate command is ~0, feed the policy
    # cmd_wz = clip(kp * wrap(yaw_ref - yaw), +-heading_hold_max). The policy has no yaw angle in its observation,
    # so it can only damp yaw RATE; this loop removes accumulated heading drift (fwd/back/strafe/transitions).
    # Shoulder lock & straight-walk rewards still use the USER command. 0 disables.
    heading_hold_kp: float = 0.0
    heading_hold_max: float = 0.30
    # Relative overspeed penalty  -(quad*over^2 + lin*over),  over = (v_proj - |cmd|)/max(|cmd|, 0.08)
    overspeed_quad: float = 3.0
    overspeed_lin: float = 1.5
    # Rough terrain (walk): train.py --terrain swaps in the generator terrain of spot_terrain.py, whose importer keeps a
    # height map. Heights in rewards / contacts / critic are then measured above the ground under the robot (identical
    # to before on the flat plane), and the terrain level follows a no-fall + distance curriculum.
    roll_level: float = 0.0      # extra -roll_level * g_y^2 while upright: keep the body level in roll on side slopes
    walk_level: bool = False     # VMC-style roll levelling layer after the policy (vmc.WalkLevel): left/right leg lengths
    layers: bool = False         # sim_panel's layers after the policy: rear lift, shoulder turning, wide stance (walk_layers.py)
    tgt_smooth: float = 0.0      # -tgt_smooth * |2nd difference of the final servo targets|^2 (after all layers), upright only
    stumble_coef: float = 0.0    # -stumble_coef per lower leg pushed mostly sideways (toe hitting a step edge)


@configclass
class SpotMicroBipedEnvCfg(SpotMicroWalkEnvCfg):
    episode_length_s = 16.0
    observation_space = 45
    state_space = 72
    events: SpotMicroBipedEventCfg = SpotMicroBipedEventCfg()
    recover_frac: float = 0.0
    enable_jump: bool = False
    lock_straight_shoulder: bool = False
    # Curriculum: start 50% upright / 50% 4-leg ground, anneal to 0% upright (100% 4-leg pop-up)
    upright_start_frac_init: float = 0.50
    upright_start_frac_final: float = 0.0
    curriculum_steps: int = 900 * 24


class SpotMicroBaseEnv(DirectRLEnv):
    """Shared hardware-accurate SpotMicro physics, actuator rate-limit, noise/lag, and self-collision helpers."""

    cfg: SpotMicroWalkEnvCfg

    def __init__(self, cfg: SpotMicroWalkEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        # Resolve firmware joint & link ordering explicitly (never rely on USD alphabetical order)
        self._joint_ids, _ = self._robot.find_joints(list(JOINT_NAMES), preserve_order=True)
        self._base_id, _ = self._robot.find_bodies(["base_link"], preserve_order=True)
        self._shoulder_ids, _ = self._robot.find_bodies(
            ["fl_shoulder", "fr_shoulder", "rl_shoulder", "rr_shoulder"], preserve_order=True
        )
        self._upper_ids, _ = self._robot.find_bodies(
            ["fl_upper_leg", "fr_upper_leg", "rl_upper_leg", "rr_upper_leg"], preserve_order=True
        )
        self._lower_ids, _ = self._robot.find_bodies(
            ["fl_lower_leg", "fr_lower_leg", "rl_lower_leg", "rr_lower_leg"], preserve_order=True
        )

        # Contact sensor body indices (may differ from articulation body order)
        self._cs_base_id, _ = self._contact_sensor.find_bodies(["base_link"], preserve_order=True)
        self._cs_shoulder_ids, _ = self._contact_sensor.find_bodies(
            ["fl_shoulder", "fr_shoulder", "rl_shoulder", "rr_shoulder"], preserve_order=True
        )
        self._cs_upper_ids, _ = self._contact_sensor.find_bodies(
            ["fl_upper_leg", "fr_upper_leg", "rl_upper_leg", "rr_upper_leg"], preserve_order=True
        )
        self._cs_lower_ids, _ = self._contact_sensor.find_bodies(
            ["fl_lower_leg", "fr_lower_leg", "rl_lower_leg", "rr_lower_leg"], preserve_order=True
        )
        self._cs_nonfoot_ids = self._cs_base_id + self._cs_shoulder_ids + self._cs_upper_ids

        self._act_scale = torch.tensor(ACT_SCALE_12, dtype=torch.float32, device=self.device)
        self._recover_scale = torch.tensor(RECOVER_SCALE_12, dtype=torch.float32, device=self.device)
        self._joint_lo = torch.tensor(JOINT_LO_3 * 4, dtype=torch.float32, device=self.device)
        self._joint_hi = torch.tensor(JOINT_HI_3 * 4, dtype=torch.float32, device=self.device)
        self._shoulder_idx = torch.tensor(SHOULDER_INDICES, dtype=torch.long, device=self.device)
        self._knee_idx = torch.tensor(KNEE_INDICES, dtype=torch.long, device=self.device)
        self._shoulder_mask = torch.tensor([j in SHOULDER_INDICES for j in range(12)], dtype=torch.bool, device=self.device)
        self._foot_offsets = torch.tensor(FOOT_LOCAL_OFFSETS, dtype=torch.float32, device=self.device).unsqueeze(0)
        self._vmax_step = SERVO_VMAX * self.step_dt

        # Buffers
        self._actions = torch.zeros((self.num_envs, 12), device=self.device)
        self._prev_actions = torch.zeros((self.num_envs, 12), device=self.device)
        self._prev2_actions = torch.zeros((self.num_envs, 12), device=self.device)
        self._act_f = torch.zeros((self.num_envs, 12), device=self.device)     # low-passed action (cfg.act_filter)
        self._target_pos = torch.zeros((self.num_envs, 12), device=self.device)
        self._commands = torch.zeros((self.num_envs, 3), device=self.device)
        self._cmd_timer = torch.zeros(self.num_envs, device=self.device)
        # Command target + per-env low-pass ramp (mimics live_viewer / joystick smoothing, alpha=1 -> instant step)
        self._cmd_target = torch.zeros((self.num_envs, 3), device=self.device)
        self._cmd_alpha = torch.ones(self.num_envs, device=self.device)

        # Sim2Real sensor noise / bias / lag / sparse serial bus buffers
        self._q_bias = torch.zeros((self.num_envs, 12), device=self.device)
        self._grav_bias = torch.zeros((self.num_envs, 3), device=self.device)
        self._obs_delay = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._sparse_bus = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._bus_rr = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._est_q = torch.zeros((self.num_envs, 12), device=self.device)
        self._est_qd = torch.zeros((self.num_envs, 12), device=self.device)
        self._prev_obs_core = torch.zeros((self.num_envs, 45), device=self.device)

        # Eval override flag (allows eval scripts to force commands without resampling)
        self.eval_mode = False

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self._contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.scene.sensors["contact_sensor"] = self._contact_sensor
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8))
        light_cfg.func("/World/Light", light_cfg)

    def _foot_positions_w(self) -> torch.Tensor:
        """World-frame coordinates of the 4 foot sphere centers (num_envs, 4, 3)."""
        lower_pos = self._robot.data.body_pos_w[:, self._lower_ids, :]
        lower_quat = self._robot.data.body_quat_w[:, self._lower_ids, :]
        offsets = self._foot_offsets.expand(self.num_envs, -1, -1)
        return lower_pos + quat_apply(lower_quat.reshape(-1, 4), offsets.reshape(-1, 3)).reshape(self.num_envs, 4, 3)

    @property
    def _rough(self) -> bool:
        """True when the terrain importer provides a height map (spot_terrain.HeightMapTerrainImporter)."""
        return getattr(self._terrain, "height_at", None) is not None

    def _ground_h(self, xy: torch.Tensor) -> torch.Tensor:
        """Ground height under world points xy (..., 2); 0 on the flat plane."""
        if self._rough:
            return self._terrain.height_at(xy)
        return torch.zeros(xy.shape[:-1], device=self.device)

    def _foot_clearance(self, foot_w: torch.Tensor | None = None) -> torch.Tensor:
        """Bottom of each foot sphere above the ground under it (num_envs, 4)."""
        foot_w = self._foot_positions_w() if foot_w is None else foot_w
        return foot_w[..., 2] - FOOT_RADIUS - self._ground_h(foot_w[..., :2])

    def _base_height(self) -> torch.Tensor:
        """Base height above the mean ground level under the 4 feet (world z on the flat plane)."""
        z = self._robot.data.root_pos_w[:, 2]
        if not self._rough:
            return z
        return z - self._ground_h(self._foot_positions_w()[..., :2]).mean(dim=-1)

    def _geometric_self_clearance_penalty(self) -> torch.Tensor:
        """Compute smooth proximity penalty when non-adjacent leg parts or feet approach torso or each other."""
        foot_w = self._foot_positions_w()  # (N, 4, 3) [fl, fr, rl, rr]
        knee_w = self._robot.data.body_pos_w[:, self._lower_ids, :]
        hip_w = self._robot.data.body_pos_w[:, self._upper_ids, :]

        # 1) Left <-> Right leg clearance (fl-fr, rl-rr) at knees & feet
        d_lr_foot = (foot_w[:, 0] - foot_w[:, 1]).norm(dim=-1)
        d_lr_foot_r = (foot_w[:, 2] - foot_w[:, 3]).norm(dim=-1)
        d_lr_knee = (knee_w[:, 0] - knee_w[:, 1]).norm(dim=-1)
        d_lr_knee_r = (knee_w[:, 2] - knee_w[:, 3]).norm(dim=-1)

        # 2) Front <-> Rear same-side clearance (fl-rl, fr-rr) at feet & knees
        d_fr_foot_l = (foot_w[:, 0] - foot_w[:, 2]).norm(dim=-1)
        d_fr_foot_r = (foot_w[:, 1] - foot_w[:, 3]).norm(dim=-1)
        d_fr_knee_l = (knee_w[:, 0] - knee_w[:, 2]).norm(dim=-1)
        d_fr_knee_r = (knee_w[:, 1] - knee_w[:, 3]).norm(dim=-1)

        # 3) Foot <-> Hip pinch (prevents extreme knee overfolding into upper leg)
        d_fh = (foot_w - hip_w).norm(dim=-1)  # (N, 4)

        # 4) Foot & Knee inside base_link bounding box (in base_link local frame)
        base_pos = self._robot.data.root_pos_w
        base_quat = self._robot.data.root_quat_w
        rel_foot = quat_apply_inverse(
            base_quat.unsqueeze(1).expand(-1, 4, -1).reshape(-1, 4),
            (foot_w - base_pos.unsqueeze(1)).reshape(-1, 3),
        ).reshape(self.num_envs, 4, 3)
        rel_knee = quat_apply_inverse(
            base_quat.unsqueeze(1).expand(-1, 4, -1).reshape(-1, 4),
            (knee_w - base_pos.unsqueeze(1)).reshape(-1, 3),
        ).reshape(self.num_envs, 4, 3)

        # Signed box clearance to chassis core ([-0.18,0.19] x [-0.062,0.062] x [-0.045,0.040])
        pen_torso = torch.zeros(self.num_envs, device=self.device)
        for pts in (rel_foot, rel_knee):
            dx = torch.clamp(pts[..., 0].abs() - 0.185, min=0.0)
            dy = torch.clamp(pts[..., 1].abs() - 0.062, min=0.0)
            dz = torch.clamp(pts[..., 2].abs() - 0.045, min=0.0)
            dist_out = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-8)
            # If dist_out < 0.015 (inside or <1.5cm from chassis hull)
            pen_torso += torch.clamp(0.015 - dist_out, min=0.0).sum(dim=-1)

        pen_pairs = (
            torch.clamp(0.050 - d_lr_foot, min=0.0)
            + torch.clamp(0.050 - d_lr_foot_r, min=0.0)
            + torch.clamp(0.050 - d_lr_knee, min=0.0)
            + torch.clamp(0.050 - d_lr_knee_r, min=0.0)
            + torch.clamp(0.055 - d_fr_foot_l, min=0.0)
            + torch.clamp(0.055 - d_fr_foot_r, min=0.0)
            + torch.clamp(0.055 - d_fr_knee_l, min=0.0)
            + torch.clamp(0.055 - d_fr_knee_r, min=0.0)
            + torch.clamp(0.055 - d_fh, min=0.0).sum(dim=-1)
        )
        return pen_torso + pen_pairs

    def _compute_contact_signals(self):
        """Return (foot_contact_bool(N,4), undesired_contact_count(N), self_col_force_sum(N))."""
        forces = self._contact_sensor.data.net_forces_w  # (N, B, 3)
        foot_bottom_z = self._foot_clearance()

        lower_f = forces[:, self._cs_lower_ids, :].norm(dim=-1)  # (N, 4)
        foot_contact = (foot_bottom_z < 0.014) & (lower_f > 0.4)

        # Lower leg hit something while foot is well off the floor -> self-collision or knee hit
        lower_bad = ((foot_bottom_z > 0.032) & (lower_f > 1.0)).float()

        # Non-foot bodies (base_link, shoulders, upper_legs) in contact
        nonfoot_f = forces[:, self._cs_nonfoot_ids, :].norm(dim=-1)  # (N, 9)
        nonfoot_pos = self._robot.data.body_pos_w[:, self._base_id + self._shoulder_ids + self._upper_ids, :]
        nonfoot_pos_z = nonfoot_pos[..., 2] - self._ground_h(nonfoot_pos[..., :2])
        # Any contact while body center is > 0.055m above floor is definitely self-collision (not floor)
        above_floor = nonfoot_pos_z > 0.055
        self_col_nonfoot = (nonfoot_f > 1.0) & above_floor
        any_nonfoot_hit = (nonfoot_f > 1.0).float()

        return foot_contact, any_nonfoot_hit, (lower_bad.sum(-1) + self_col_nonfoot.float().sum(-1))

    def _build_noisy_core_obs(self) -> torch.Tensor:
        """Build 45-dim actor observation matching firmware/robot/src/core/robot.cpp."""
        grav = self._robot.data.projected_gravity_b
        gyro = self._robot.data.root_ang_vel_b
        q_true = self._robot.data.joint_pos[:, self._joint_ids]
        qd_true = self._robot.data.joint_vel[:, self._joint_ids]

        # Update servo estimator (mimics robot.cpp 0.04s first-order lag + sparse 115200-baud readback)
        dt = self.step_dt
        tau = 0.04
        step_est = ((self._target_pos - self._est_q) * (dt / (tau + dt))).clamp(-self._vmax_step, self._vmax_step)
        self._est_q = self._est_q + step_est
        self._est_qd = step_est / dt

        if self.cfg.enable_sparse_bus:
            # Refresh 1..2 joints per 20ms step on sparse-bus envs; refresh all joints on fast-bus envs
            idx_a = self._bus_rr
            idx_b = (self._bus_rr + 1) % 12
            env_arange = torch.arange(self.num_envs, device=self.device)
            q_meas = q_true + self._q_bias
            if self.cfg.enable_noise:
                q_meas = q_meas + torch.randn_like(q_meas) * 0.005
            # Apply refresh to 2 round-robin joints for sparse envs
            sb = self._sparse_bus
            for idx_col in (idx_a, idx_b):
                upd_q = q_meas[env_arange, idx_col]
                upd_qd = (upd_q - self._est_q[env_arange, idx_col]) / dt
                self._est_q[env_arange[sb], idx_col[sb]] = upd_q[sb]
                self._est_qd[env_arange[sb], idx_col[sb]] = upd_qd[sb]
            self._bus_rr = (self._bus_rr + 2) % 12

            q_obs = torch.where(sb.unsqueeze(1), self._est_q, q_true + self._q_bias)
            qd_obs = torch.where(sb.unsqueeze(1), self._est_qd, qd_true)
        else:
            q_obs = q_true + self._q_bias
            qd_obs = qd_true

        if self.cfg.enable_noise:
            grav_n = grav + self._grav_bias + torch.randn_like(grav) * 0.025
            grav_n = grav_n / (grav_n.norm(dim=-1, keepdim=True) + 1e-6)
            gyro_n = gyro + torch.randn_like(gyro) * 0.06
            q_n = q_obs + torch.randn_like(q_obs) * 0.006
            qd_n = qd_obs + torch.randn_like(qd_obs) * 0.16
        else:
            grav_n, gyro_n, q_n, qd_n = grav, gyro, q_obs, qd_obs

        cmd_src = getattr(self, "_cmd_eff", None)
        cmd_src = self._commands if cmd_src is None else cmd_src
        cmd_scaled = cmd_src * torch.tensor([2.0, 2.0, 0.25], device=self.device)
        obs_now = torch.cat(
            [grav_n, gyro_n * 0.25, cmd_scaled, q_n, qd_n * 0.05, self._actions],
            dim=-1,
        )

        if self.cfg.enable_delay:
            obs_out = torch.where(self._obs_delay.unsqueeze(1), self._prev_obs_core, obs_now)
            # Keep current command & last_action fresh (controller knows its own command/last_action)
            obs_out[:, 6:9] = obs_now[:, 6:9]
            obs_out[:, 33:45] = obs_now[:, 33:45]
        else:
            obs_out = obs_now

        self._prev_obs_core = obs_now
        return obs_out

    def _build_critic_obs(self, extra: torch.Tensor | None = None) -> torch.Tensor:
        """Privileged noise-free state for Asymmetric Critic."""
        q_true = self._robot.data.joint_pos[:, self._joint_ids]
        qd_true = self._robot.data.joint_vel[:, self._joint_ids]
        foot_c, _, self_col = self._compute_contact_signals()
        foot_z = self._foot_clearance().clamp(-0.1, 0.5)
        parts = [
            self._robot.data.projected_gravity_b,
            self._robot.data.root_lin_vel_b,
            self._robot.data.root_ang_vel_b * 0.25,
            self._base_height().unsqueeze(1),
            self._commands * torch.tensor([2.0, 2.0, 0.25], device=self.device),
            q_true,
            qd_true * 0.05,
            self._actions,
            self._target_pos,
            foot_c.float(),
            foot_z,
            self_col.unsqueeze(1),
        ]
        if extra is not None:
            parts.append(extra)
        return torch.cat(parts, dim=-1)

    def _reset_sim2real_buffers(self, env_ids: torch.Tensor):
        k = len(env_ids)
        if self.cfg.enable_noise:
            self._q_bias[env_ids] = (torch.rand((k, 12), device=self.device) - 0.5) * 0.07
            gb = torch.zeros((k, 3), device=self.device)
            gb[:, :2] = (torch.rand((k, 2), device=self.device) - 0.5) * 0.04
            self._grav_bias[env_ids] = gb
        else:
            self._q_bias[env_ids] = 0.0
            self._grav_bias[env_ids] = 0.0

        if self.cfg.enable_delay:
            self._obs_delay[env_ids] = torch.rand(k, device=self.device) < 0.5
        else:
            self._obs_delay[env_ids] = False

        if self.cfg.enable_sparse_bus:
            self._sparse_bus[env_ids] = torch.rand(k, device=self.device) < 0.45
        else:
            self._sparse_bus[env_ids] = False

        self._actions[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        self._prev2_actions[env_ids] = 0.0
        self._act_f[env_ids] = 0.0
        q_init = self._robot.data.joint_pos[env_ids][:, self._joint_ids]
        self._target_pos[env_ids] = q_init
        self._est_q[env_ids] = q_init
        self._est_qd[env_ids] = 0.0
        self._prev_obs_core[env_ids] = 0.0


class SpotMicroWalkEnv(SpotMicroBaseEnv):
    """4-leg walk, standstill (zero jitter), locked-shoulder straight motion, self-recovery & jump."""

    cfg: SpotMicroWalkEnvCfg

    def __init__(self, cfg: SpotMicroWalkEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._jump_flag = torch.zeros(self.num_envs, device=self.device)
        self._jump_next_t = torch.zeros(self.num_envs, device=self.device)
        self._jump_since = torch.full((self.num_envs,), 10.0, device=self.device)
        self._prev_up = torch.ones(self.num_envs, device=self.device)
        self._foot_swing_peak = torch.zeros((self.num_envs, 4), device=self.device)
        self._last_peak = torch.zeros((self.num_envs, 4), device=self.device)   # peak height of each foot's last swing
        self._leg_lift_ema = torch.zeros((self.num_envs, 4), device=self.device)
        self._lift_env = torch.zeros((self.num_envs, 4), device=self.device)     # peak-hold foot clearance (cfg.rear_lift)
        self._hold_yaw_ref = torch.zeros(self.num_envs, device=self.device)
        self._was_hold_yaw = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._hh_ref = torch.zeros(self.num_envs, device=self.device)
        self._hh_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._cmd_eff = torch.zeros((self.num_envs, 3), device=self.device)
        self._cmd_lo = torch.tensor([-0.40, -0.20, -0.80], device=self.device) * cfg.cmd_scale
        self._cmd_hi = torch.tensor([0.50, 0.20, 0.80], device=self.device) * cfg.cmd_scale
        # terrain curriculum bookkeeping (per episode)
        self._ep_rec = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)   # started fallen
        self._climb_col = None
        self._ep_fall_t = torch.zeros(self.num_envs, device=self.device)                  # s with up < 0.6
        self._ep_cmd_dist = torch.zeros(self.num_envs, device=self.device)                # commanded translation [m]
        self._ep_dist = torch.zeros(self.num_envs, device=self.device)                    # achieved along the command
        # WalkLevel (cfg.walk_level): filtered g_y, integrator and applied leg-length offset D [m]
        self._wl_gyf = torch.zeros(self.num_envs, device=self.device)
        self._wl_int = torch.zeros(self.num_envs, device=self.device)
        self._wl_D = torch.zeros(self.num_envs, device=self.device)
        self._wl_sign = torch.tensor(vmc_ref.WL_SIGN, device=self.device)
        self._hip_idx = torch.tensor((1, 4, 7, 10), dtype=torch.long, device=self.device)
        self._layers = WalkLayers(self.num_envs, self.device) if cfg.layers else None
        self._tgt1 = torch.zeros((self.num_envs, 12), device=self.device)       # final servo targets one / two steps ago
        self._tgt2 = torch.zeros((self.num_envs, 12), device=self.device)

    def _walk_level(self, raw_target: torch.Tensor, grav: torch.Tensor, up_val: torch.Tensor,
                    exp_on: torch.Tensor | None) -> torch.Tensor:
        """vmc.WalkLevel + vmc.walk_level_targets in torch: integrate the body roll into one leg-length offset D
        (left legs +D, right legs -D, + = foot up) and move every hip / knee target by the 2-link IK."""
        V = vmc_ref
        dt = self.step_dt
        self._wl_gyf += dt / (V.WL_TAU + dt) * (grav[:, 1] - self._wl_gyf)
        active = (up_val > 0.85) & (self._jump_flag == 0.0) & (self._jump_since >= 1.2)
        if exp_on is not None:
            active &= ~exp_on
        e = -self._wl_gyf * 0.1
        integ = (self._wl_int + V.WL_KI * e * dt).clamp(-V.WL_ZMAX, V.WL_ZMAX)
        D = (integ + V.WL_KP * e).clamp(-V.WL_ZMAX, V.WL_ZMAX)
        k = 1.0 - dt / V.WL_LEAK
        self._wl_int = torch.where(active, integ, self._wl_int * k)
        self._wl_D = torch.where(active, D, self._wl_D * k)

        qh, qk = raw_target[:, self._hip_idx], raw_target[:, self._knee_idx]
        (l1x, l1z), (l2x, l2z) = V.L1, V.L2

        def ik(x, z):                                                   # vmc.ik, knee-back branch
            kk = ((x * x + z * z - V.A * V.A - V.B * V.B) / (2.0 * V.A * V.B)).clamp(-1.0, 1.0)
            q_k = -torch.acos(kk) - V.D0
            bx_ = l2x * torch.cos(q_k) + l2z * torch.sin(q_k)
            bz_ = -l2x * torch.sin(q_k) + l2z * torch.cos(q_k)
            q_h = torch.atan2(l1z + bz_, l1x + bx_) - torch.atan2(z, x)
            return torch.atan2(torch.sin(q_h), torch.cos(q_h)), q_k

        bx = l2x * torch.cos(qk) + l2z * torch.sin(qk)                  # fk: rot(L2, qk) + L1, then rot(., qh)
        bz = -l2x * torch.sin(qk) + l2z * torch.cos(qk)
        cx, cz = l1x + bx, l1z + bz
        x = cx * torch.cos(qh) + cz * torch.sin(qh)
        z = -cx * torch.sin(qh) + cz * torch.cos(qh)
        # apply the IK difference (exactly 0 when D = 0, independent of the IK branch / clamps)
        qh0, qk0 = ik(x, z)
        qh1, qk1 = ik(x, z + self._wl_D.unsqueeze(1) * self._wl_sign.unsqueeze(0))
        dh = torch.atan2(torch.sin(qh1 - qh0), torch.cos(qh1 - qh0))
        out = raw_target.clone()
        out[:, self._hip_idx] = qh + dh
        out[:, self._knee_idx] = qk + (qk1 - qk0)
        return out

    def _sample_commands(self, env_ids: torch.Tensor, instant: bool = False):
        k = len(env_ids)
        c = torch.zeros((k, 3), device=self.device)
        r = torch.rand(k, device=self.device)
        # 20% pure standstill, 30% straight fwd/back, 22% pure turn-in-place, 14% arc walk, 14% pure strafe
        straight = (r >= 0.20) & (r < 0.50)
        spin = (r >= 0.50) & (r < 0.72)
        arc = (r >= 0.72) & (r < 0.86)
        strafe = r >= 0.86

        n_st = int(straight.sum())
        if n_st > 0:
            vx = 0.08 + torch.rand(n_st, device=self.device) * 0.42
            sgn = torch.where(torch.rand(n_st, device=self.device) < 0.50, 1.0, -0.76)
            c[straight, 0] = (vx * sgn).clamp(float(self._cmd_lo[0]), float(self._cmd_hi[0]))

        n_sp = int(spin.sum())
        if n_sp > 0:
            wz = 0.20 + torch.rand(n_sp, device=self.device) * 0.60
            sgn = torch.where(torch.rand(n_sp, device=self.device) < 0.50, 1.0, -1.0)
            c[spin, 2] = (wz * sgn).clamp(float(self._cmd_lo[2]), float(self._cmd_hi[2]))

        n_ar = int(arc.sum())
        if n_ar > 0:
            c[arc, 0] = -0.30 + torch.rand(n_ar, device=self.device) * 0.70
            c[arc, 2] = -0.70 + torch.rand(n_ar, device=self.device) * 1.40

        n_sf = int(strafe.sum())
        if n_sf > 0:
            vy = 0.06 + torch.rand(n_sf, device=self.device) * 0.14
            sgn = torch.where(torch.rand(n_sf, device=self.device) < 0.50, 1.0, -1.0)
            c[strafe, 1] = (vy * sgn).clamp(float(self._cmd_lo[1]), float(self._cmd_hi[1]))

        # Forward <-> backward reversals: 45% of resamples that follow a straight command flip its direction, so the
        # policy practices fwd->back / back->fwd switches while holding heading (yaw ref persists while cmd_wz = 0).
        prev = self._cmd_target[env_ids]
        prev_straight = (prev[:, 0].abs() > 0.04) & (prev[:, 1].abs() < 0.02) & (prev[:, 2].abs() < 0.02)
        flip = prev_straight & (torch.rand(k, device=self.device) < 0.45)
        n_fl = int(flip.sum())
        if n_fl > 0:
            mag = 0.08 + torch.rand(n_fl, device=self.device) * 0.42
            new_vx = torch.where(prev[flip, 0] > 0, -0.76 * mag, mag)
            c[flip] = 0.0
            c[flip, 0] = new_vx.clamp(float(self._cmd_lo[0]), float(self._cmd_hi[0]))

        c = c * self.cfg.cmd_scale
        self._cmd_target[env_ids] = c
        # Half of the switches are instant steps, half ramp like the viewer arrow keys (alpha 0.12..0.40 per 20 ms)
        ramp = (torch.rand(k, device=self.device) < 0.5) & (not instant)
        self._cmd_alpha[env_ids] = torch.where(
            ramp, 0.12 + torch.rand(k, device=self.device) * 0.28, torch.ones(k, device=self.device)
        )
        if instant:
            self._commands[env_ids] = c
        else:
            inst_ids = env_ids[~ramp]
            self._commands[inst_ids] = c[~ramp]
        self._cmd_timer[env_ids] = torch.rand(k, device=self.device) * 3.0 + 2.0

    def trigger_jump(self, env_ids: torch.Tensor | None = None):
        """Force a 0.6s jump command (used in eval/play)."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        self._jump_flag[env_ids] = 1.0
        self._jump_since[env_ids] = 0.0

    def _pre_physics_step(self, actions: torch.Tensor):
        self.extras.pop("log", None)            # terrain-level log is only attached on steps with resets
        self._prev2_actions = self._prev_actions.clone()
        self._prev_actions = self._actions.clone()
        self._actions = actions.clamp(-1.0, 1.0)
        last_obs = getattr(self, "_last_actor_obs", None)
        exp_on = None
        if self.cfg.expert_recover and last_obs is not None:
            exp_act, exp_on = expert_action_from_obs(last_obs)
            self._actions = torch.where(exp_on.unsqueeze(1), exp_act, self._actions)
        act = self._actions
        if self.cfg.act_filter < 1.0:          # anti-jitter low-pass; the keyframe recovery drives the servos directly
            f = self._act_f + self.cfg.act_filter * (self._actions - self._act_f)
            if exp_on is not None:
                f = torch.where(exp_on.unsqueeze(1), self._actions, f)
            self._act_f = f
            act = f
        grav = self._robot.data.projected_gravity_b
        up_val = -grav[:, 2]
        # Smoothly transition 270-deg recovery workspace (up <= 0.45) -> upright locomotion scale (up >= 0.80)
        rec_blend = ((0.80 - up_val) / 0.35).clamp(0.0, 1.0).unsqueeze(1)
        scale = self._act_scale + rec_blend * (self._recover_scale - self._act_scale)
        raw_target = act * scale

        # Priority shoulder-90deg lock: when upright and commanding pure standstill or straight fwd/back
        if self.cfg.lock_straight_shoulder:
            upright = up_val > 0.75
            straight_or_stand = (self._commands[:, 1].abs() < 0.02) & (self._commands[:, 2].abs() < 0.02)
            lock_mask = upright & straight_or_stand
            raw_target[lock_mask.unsqueeze(1) & self._shoulder_mask.unsqueeze(0)] = 0.0
        if self.cfg.walk_level:                # roll levelling layer (firmware / MuJoCo apply the same after the policy)
            raw_target = self._walk_level(raw_target, grav, up_val, exp_on)
        if self._layers is not None:           # rear lift, shoulder turning, wide stance: same order as sim_panel
            driving = (self._jump_flag == 0.0) & (self._jump_since >= 1.2)
            if exp_on is not None:
                driving &= ~exp_on
            raw_target = self._layers.step(raw_target, self._commands[:, 0], self._commands[:, 2],
                                           self._robot.data.root_ang_vel_b[:, 2], up_val, driving, self.step_dt)
        self._tgt2, self._tgt1 = self._tgt1, self._target_pos.clone()

        # Servo speed limit (6.0 rad/s -> max 0.12 rad per 20ms step) + mechanical joint limits
        self._target_pos = torch.clamp(
            raw_target, min=self._target_pos - self._vmax_step, max=self._target_pos + self._vmax_step
        ).clamp(self._joint_lo, self._joint_hi)

    def _apply_action(self):
        self._robot.set_joint_position_target(self._target_pos, joint_ids=self._joint_ids)

    def _update_heading_hold(self) -> None:
        """Effective command = user command + outer-loop heading correction (see cfg.heading_hold_kp)."""
        self._cmd_eff = self._commands.clone()
        if self.cfg.heading_hold_kp <= 0.0:
            return
        rq = self._robot.data.root_quat_w
        yaw = torch.atan2(2.0 * (rq[:, 0] * rq[:, 3] + rq[:, 1] * rq[:, 2]), 1.0 - 2.0 * (rq[:, 2] ** 2 + rq[:, 3] ** 2))
        up = -self._robot.data.projected_gravity_b[:, 2]
        hold = (self._commands[:, 2].abs() <= 0.05) & (up > 0.85)
        enter = hold & (~self._hh_active)
        self._hh_ref[enter] = yaw[enter]
        self._hh_active = hold
        err = torch.atan2(torch.sin(self._hh_ref - yaw), torch.cos(self._hh_ref - yaw))
        corr = (self.cfg.heading_hold_kp * err).clamp(-self.cfg.heading_hold_max, self.cfg.heading_hold_max)
        self._cmd_eff[hold, 2] = self._commands[hold, 2] + corr[hold]

    def _get_observations(self) -> dict:
        if not self.eval_mode:
            self._cmd_timer -= self.step_dt
            rs = (self._cmd_timer <= 0.0).nonzero(as_tuple=False).squeeze(-1)
            if len(rs) > 0:
                self._sample_commands(rs)
            # Low-pass toward the target command (alpha=1 envs are already there)
            self._commands += self._cmd_alpha.unsqueeze(1) * (self._cmd_target - self._commands)
            self._commands[(self._commands - self._cmd_target).abs() < 0.004] = self._cmd_target[
                (self._commands - self._cmd_target).abs() < 0.004
            ]

            if self.cfg.enable_jump:
                self._jump_next_t -= self.step_dt
                self._jump_since += self.step_dt
                upright = (-self._robot.data.projected_gravity_b[:, 2]) > 0.85
                start = (self._jump_next_t <= 0.0) & (self._jump_flag == 0.0) & upright
                if start.any():
                    self._jump_flag[start] = 1.0
                    self._jump_since[start] = 0.0
                    self._jump_next_t[start] = torch.rand(int(start.sum()), device=self.device) * 3.0 + 3.5
                end = (self._jump_flag > 0.0) & (self._jump_since >= 0.6)
                self._jump_flag[end] = 0.0
                # Zero velocity command during jump + 0.6s landing recovery (matches robot.cpp)
                jump_quiet = (self._jump_flag > 0.0) | (self._jump_since < 1.2)
                self._commands[jump_quiet] = 0.0
        else:
            if self.cfg.enable_jump:
                self._jump_since += self.step_dt
                end = (self._jump_flag > 0.0) & (self._jump_since >= 0.6)
                self._jump_flag[end] = 0.0

        self._update_heading_hold()
        core_obs = self._build_noisy_core_obs()
        if self.cfg.act_filter < 1.0:          # the policy (and the recovery expert) see the filter state
            core_obs[:, 33:45] = self._act_f
        if self._layers is not None:           # the policy does not see the wide-stance offset
            core_obs[:, 9:21] -= self._layers.offset()
        actor_obs = torch.cat([core_obs, self._jump_flag.unsqueeze(1)], dim=-1)
        self._last_actor_obs = actor_obs
        critic_obs = self._build_critic_obs(extra=self._jump_flag.unsqueeze(1))
        return {"policy": actor_obs, "critic": critic_obs}

    def _get_rewards(self) -> torch.Tensor:
        grav = self._robot.data.projected_gravity_b
        vb = self._robot.data.root_lin_vel_b
        vw = self._robot.data.root_lin_vel_w
        wb = self._robot.data.root_ang_vel_b
        z = self._base_height()             # above the ground under the feet (= world z on the flat plane)
        q = self._robot.data.joint_pos[:, self._joint_ids]
        qd = self._robot.data.joint_vel[:, self._joint_ids]
        tau = self._robot.data.applied_torque[:, self._joint_ids]
        da = self._actions - self._prev_actions
        if self._layers is not None:        # posture rewards judge the policy, not the constant wide stance
            q = q - self._layers.offset()

        up = (-grav[:, 2]).clamp(-1.0, 1.0)
        is_upright = (up > 0.85).float()
        is_fallen = (up <= 0.85).float()

        foot_c, any_nonfoot_hit, self_col_cnt = self._compute_contact_signals()
        foot_bottom_z = self._foot_clearance()
        n_feet_ground = foot_c.float().sum(dim=-1)
        n_feet_air = (~foot_c).float().sum(dim=-1)
        geo_pen = self._geometric_self_clearance_penalty()

        # --- Modes ---
        jump_win = (self._jump_flag > 0.0).float()
        jump_land = ((self._jump_flag == 0.0) & (self._jump_since < 1.2)).float()
        jump_any = ((jump_win + jump_land) > 0.0).float()

        cmd_norm = self._commands.abs().sum(dim=-1)
        is_moving = ((cmd_norm > 0.04) & (jump_any == 0.0)).float()
        is_stand = ((cmd_norm <= 0.04) & (jump_any == 0.0)).float()
        is_straight = ((self._commands[:, 1].abs() < 0.02) & (self._commands[:, 2].abs() < 0.02)).float()

        # --- 1) Locomotion tracking & gait ---
        cmd_xy = self._commands[:, :2]
        cmd_xy_norm = cmd_xy.norm(dim=-1)
        cmd_xy_dir = cmd_xy / cmd_xy_norm.clamp(min=1e-4).unsqueeze(-1)
        v_proj = (vb[:, :2] * cmd_xy_dir).sum(dim=-1)
        cmd_w = self._cmd_eff[:, 2]  # user yaw-rate + heading-hold correction (== user cmd when kp=0)
        has_xy = (cmd_xy_norm > 0.03).float()
        has_yaw = (cmd_w.abs() > 0.05).float()

        lin_err = ((cmd_xy - vb[:, :2]) ** 2).sum(dim=-1)
        lin_rel_err = lin_err / (cmd_xy_norm ** 2).clamp(min=0.014)
        lin_track = has_xy * (
            3.4 * torch.exp(-lin_rel_err / 0.25)
            + 3.2 * torch.exp(-lin_rel_err / 0.05)
            + 3.0 * (v_proj / cmd_xy_norm.clamp(min=0.08)).clamp(-0.5, 1.0)
            - 2.6 * lin_rel_err.clamp(max=2.0)
        ) - (1.0 - has_xy) * 4.5 * (vb[:, :2] ** 2).sum(dim=-1)
        # Relative overspeed penalty: slow/back/strafe commands were overshot by 30-80% (gait rewards favour long
        # strides). over = 0.5 (50% too fast) -> -1.5; over = 0.83 (Back -0.12 run at -0.22) -> -3.3
        # v6: walk_v5 still ran Back-slow +32% / Strafe +25% -> stronger linear part (over 0.3 -> -1.7 instead of -0.7)
        over = ((v_proj - cmd_xy_norm) / cmd_xy_norm.clamp(min=0.08)).clamp(0.0, 2.0)
        lin_track = lin_track - has_xy * (self.cfg.overspeed_quad * over ** 2 + self.cfg.overspeed_lin * over)
        # Turn-in-place translational drift (linear so 0.1-0.15 m/s creep still costs): 0.14 m/s -> -0.5
        has_yaw_only = (1.0 - has_xy) * (cmd_w.abs() > 0.05).float()
        lin_track = lin_track - has_yaw_only * 3.5 * torch.sqrt((vb[:, :2] ** 2).sum(dim=-1) + 1e-6)

        yaw_err = (cmd_w - wb[:, 2]) ** 2
        yaw_rel_err = yaw_err / (cmd_w.abs() ** 2).clamp(min=0.10)
        w_proj = wb[:, 2] * torch.sign(cmd_w)
        yaw_track = has_yaw * (
            2.5 * torch.exp(-yaw_rel_err / 0.35)
            + 2.2 * torch.exp(-yaw_rel_err / 0.08)
            + 2.4 * (w_proj / cmd_w.abs().clamp(min=0.20)).clamp(-0.5, 1.0)
        )

        # World yaw heading tracking + Pitch/Roll stability priority when moving
        vel_ok_xy = (v_proj / cmd_xy_norm.clamp(min=0.06)).clamp(0.0, 1.0)
        vel_ok_w = (w_proj / cmd_w.abs().clamp(min=0.15)).clamp(0.0, 1.0)
        move_prog = torch.where(has_xy > 0.5, vel_ok_xy, vel_ok_w)
        g_xy_sq = (grav[:, :2] ** 2).sum(dim=-1)
        pr_stab_rew = (
            move_prog * 3.5 * torch.exp(-g_xy_sq / 0.0022)
            - 22.0 * g_xy_sq
            - 1.4 * (wb[:, :2] ** 2).sum(dim=-1)
        )

        rq = self._robot.data.root_quat_w
        yaw_w = torch.atan2(2.0 * (rq[:, 0] * rq[:, 3] + rq[:, 1] * rq[:, 2]), 1.0 - 2.0 * (rq[:, 2] ** 2 + rq[:, 3] ** 2))
        hold_yaw_active = (self._commands[:, 2].abs() <= 0.05) & (up > 0.85)
        enter_hold = hold_yaw_active & (~self._was_hold_yaw)
        if enter_hold.any():
            self._hold_yaw_ref[enter_hold] = yaw_w[enter_hold]
        self._was_hold_yaw = hold_yaw_active
        yaw_drift = torch.atan2(torch.sin(yaw_w - self._hold_yaw_ref), torch.cos(yaw_w - self._hold_yaw_ref))
        yaw_hold_rew = (1.0 - has_yaw) * (
            move_prog * 3.5 * torch.exp(-(wb[:, 2] ** 2) / 0.006)
            - 16.0 * (wb[:, 2] ** 2)
            - 10.0 * (yaw_drift ** 2)
            # Linear heading term: the quadratic alone made a 5 deg drift nearly free (-0.08). 5 deg -> -0.44
            - 5.0 * yaw_drift.abs()
        )

        # Natural 2.0-2.5 Hz dog-like diagonal trot (clear paw lift + upward knee flexion + L/R symmetry)
        first_c = self._contact_sensor.compute_first_contact(self.step_dt)[:, self._cs_lower_ids]
        last_air = self._contact_sensor.data.last_air_time[:, self._cs_lower_ids]
        peak_before = torch.where(~foot_c, torch.maximum(self._foot_swing_peak, foot_bottom_z.clamp(0.0, 0.07)), self._foot_swing_peak)
        air_rew = ((last_air.clamp(max=0.38) - 0.14).clamp(min=0.0) / 0.24 * first_c.float()).sum(dim=-1)
        swing_peak_rew = ((peak_before - 0.015).clamp(0.0, 0.035) / 0.035 * first_c.float()).sum(dim=-1)
        self._foot_swing_peak = torch.where(foot_c, torch.zeros_like(self._foot_swing_peak), peak_before)
        self._last_peak = torch.where(first_c, peak_before, self._last_peak)

        swing_clr = ((~foot_c).float() * (foot_bottom_z.clamp(0.0, 0.048) / 0.048)).sum(dim=-1)
        # Negative knee rotation flexes/tucks the lower leg upward in SpotMicro URDF (+Y axis)
        swing_knee = ((~foot_c).float() * ((-q[:, self._knee_idx] - 0.12).clamp(0.0, 0.55) / 0.55) * (foot_bottom_z.clamp(0.0, 0.045) / 0.045)).sum(dim=-1)
        self._leg_lift_ema = 0.96 * self._leg_lift_ema + 0.04 * (~foot_c).float() * foot_bottom_z.clamp(0.0, 0.05)

        is_stepping = (n_feet_ground <= 3.0).float()
        diag_sync = ((foot_c[:, 0] == foot_c[:, 3]).float() + (foot_c[:, 1] == foot_c[:, 2]).float()) * 0.5
        diag_alt = (foot_c[:, 0] != foot_c[:, 1]).float()
        pure_trot = (
            ((~foot_c[:, 0]) & (~foot_c[:, 3]) & foot_c[:, 1] & foot_c[:, 2])
            | (foot_c[:, 0] & foot_c[:, 3] & (~foot_c[:, 1]) & (~foot_c[:, 2]))
        ).float()

        stand_h_ok = (z > 0.145).float()
        lin_speed = vb[:, :2].norm(dim=-1)
        yaw_speed = wb[:, 2].abs()
        v_perp_sq = ((vb[:, :2] ** 2).sum(dim=-1) - v_proj ** 2).clamp(min=0.0)
        is_strafe = ((self._commands[:, 1].abs() > 0.04) & (self._commands[:, 0].abs() < 0.04) & (self._commands[:, 2].abs() < 0.05)).float()
        dda = self._actions - 2.0 * self._prev_actions + self._prev2_actions

        # Speed-adaptive freeze penalty & signed-progress gait gate (supports 0.08..0.50 m/s smoothly)
        tgt_min_v = (0.65 * cmd_xy_norm).clamp(min=0.05, max=0.22)
        tgt_min_w = (0.65 * cmd_w.abs()).clamp(min=0.12, max=0.30)
        freeze_pen = (
            3.5 * has_xy * ((tgt_min_v - v_proj).clamp(min=0.0) / tgt_min_v)
            + 2.5 * has_yaw * ((tgt_min_w - w_proj).clamp(min=0.0) / tgt_min_w)
        )
        xy_prog_gate = ((vel_ok_xy - 0.18) / 0.67).clamp(0.0, 1.0)
        w_prog_gate = ((vel_ok_w - 0.18) / 0.67).clamp(0.0, 1.0)
        gait_gate = stand_h_ok * torch.maximum(has_xy * xy_prog_gate, has_yaw * w_prog_gate)
        ema_n = (self._leg_lift_ema / 0.010).clamp(0.0, 1.5)
        min_ema_n = ema_n.min(dim=-1).values
        sym_pen = 1.6 * (
            (ema_n[:, 0] - ema_n[:, 1]) ** 2
            + (ema_n[:, 2] - ema_n[:, 3]) ** 2
            + 0.6 * (ema_n[:, 0] - ema_n[:, 2]) ** 2
        )
        gait_rew = gait_gate * (
            2.0 * air_rew
            + 2.4 * swing_peak_rew
            + 0.55 * swing_clr
            + 1.10 * swing_knee
            + 2.2 * pure_trot * (0.25 + 0.75 * min_ema_n.clamp(max=1.0))
            + 2.8 * min_ema_n.clamp(max=1.2)
            + is_stepping * (0.35 * diag_sync + 0.45 * diag_alt)
            - (has_xy + 0.4 * (1.0 - has_xy)) * sym_pen
        )
        # Progress-independent stepping bonus for translation commands: genuine 4-leg >=1cm lifts (+ diagonal trot)
        # make stepping in place strictly better than freezing, breaking the Back/Strafe "stand still" local optimum.
        # Tiny jitter cannot earn it (min_ema_n needs every foot to clear ~1 cm regularly); velocity tracking and
        # freeze_pen then pull the stepping gait into real motion.
        gait_rew = gait_rew + has_xy * stand_h_ok * (1.0 - gait_gate) * (
            1.6 * min_ema_n.clamp(max=1.0) + 0.6 * pure_trot * min_ema_n.clamp(max=1.0)
        )
        if self.cfg.step_gain > 0.0:    # every leg steps high: reward the LOWEST last-swing peak (rear feet used to shuffle)
            low_peak = (self._last_peak / self.cfg.step_target).clamp(max=1.0).min(dim=-1).values
            gait_rew = gait_rew + gait_gate * self.cfg.step_gain * low_peak
        self._lift_env = torch.maximum(self._lift_env * math.exp(-self.step_dt / 0.8), foot_bottom_z.clamp(0.0, 0.07))
        if self.cfg.rear_lift > 0.0:
            env_n = (self._lift_env / self.cfg.rear_target).clamp(max=1.0)
            gait_rew = gait_rew + gait_gate * self.cfg.rear_lift * (
                0.5 * env_n.min(dim=-1).values + 0.5 * env_n[:, 2:].mean(dim=-1))
        jerk_pen = (
            0.40 * (da ** 2).sum(dim=-1)
            + 0.50 * (dda ** 2).sum(dim=-1)
            + 1.5 * (da.abs() - 0.15).clamp(min=0.0).sum(dim=-1)
            + 0.025 * (qd ** 2).sum(dim=-1)
        )
        # Height gate removes only the POSITIVE part of tracking/stability terms. Gating the whole sum let PPO crouch
        # below z=0.145 to switch off velocity/yaw/roll penalties (model_3300: frozen 30 deg lean at z~0.11).
        track_sum = lin_track + yaw_track + yaw_hold_rew + pr_stab_rew
        walk_rew = (
            torch.minimum(track_sum, stand_h_ok * track_sum)
            + gait_rew
            - freeze_pen
            - 1.8 * has_xy * (n_feet_ground < 1.5).float()
            - 2.8 * has_xy * v_perp_sq
            - 4.0 * is_straight * (vb[:, 1] ** 2)
            - 7.0 * is_strafe * (vb[:, 0] ** 2)
            - 1.5 * (vw[:, 2] ** 2)
            - 8.0 * ((z - H_STAND) ** 2)
            - jerk_pen
        )

        # Shoulder penalty: heavy when straight, minimal damping when turning/strafing
        sh_q_sq = (q[:, self._shoulder_idx] ** 2).sum(dim=-1)
        sh_a_sq = (self._actions[:, self._shoulder_idx] ** 2).sum(dim=-1)
        sh_qd_sq = (qd[:, self._shoulder_idx] ** 2).sum(dim=-1)
        walk_rew -= is_straight * (2.0 * sh_a_sq + 4.0 * sh_q_sq) + (1.0 - is_straight) * (0.005 * sh_qd_sq)

        # --- 2) Standstill stability (zero jitter, standard pose q=0) ---
        a_l1 = self._actions.abs().mean(dim=-1)
        q_l1 = q.abs().mean(dim=-1)
        qd_l1 = qd.abs().mean(dim=-1)
        stand_still_ok = ((n_feet_ground >= 3.5) & (lin_speed < 0.05) & (yaw_speed < 0.08)).float()
        stand_rew = (
            3.0 * torch.exp(-a_l1 / 0.025)
            + 2.2 * torch.exp(-q_l1 / 0.035)
            + 2.2 * torch.exp(-qd_l1 / 0.05)
            + 2.0 * stand_still_ok
            - 1.0 * (self._actions ** 2).sum(dim=-1)
            - 0.4 * (da ** 2).sum(dim=-1)
            - 1.2 * (q ** 2).sum(dim=-1)
            - 0.06 * (qd ** 2).sum(dim=-1)
            - 8.0 * (vb[:, :2] ** 2).sum(dim=-1)
            - 2.0 * (vw[:, 2] ** 2)
            - 4.5 * (wb[:, 2] ** 2)
            # Heading ref persists through stand pauses (cmd_wz = 0), so fwd -> stop -> back keeps the same yaw
            - 3.0 * yaw_drift.abs()
            - 1.5 * (wb[:, :2] ** 2).sum(dim=-1)
            - 3.0 * (grav[:, :2] ** 2).sum(dim=-1)
            - 20.0 * ((z - H_STAND) ** 2)
            - 1.5 * sh_a_sq
        )

        # --- 3) Jump & landing ---
        preload = (jump_win > 0.0) & (self._jump_since < 0.18)
        flight = (jump_any > 0.0) & (self._jump_since >= 0.18)
        foot_z_min = foot_bottom_z.min(dim=-1).values
        true_flight = (n_feet_air == 4.0) & (z > H_STAND + 0.025)
        # Encourage 0.18s crouch preload, then explosive upward push raising BOTH base and all 4 feet
        crouch_rew = preload.float() * (2.5 * ((H_STAND - z).clamp(0.0, 0.07) / 0.07))
        jump_rew = (
            crouch_rew
            + jump_win * (12.0 * vw[:, 2].clamp(0.0, 2.5) + 30.0 * (z - H_STAND).clamp(0.0, 0.25))
            + flight.float() * (
                8.0 * true_flight.float()
                + 12.0 * (foot_z_min > 0.016).float()
                + 45.0 * foot_z_min.clamp(0.0, 0.16)
                + 20.0 * (z - H_STAND).clamp(0.0, 0.25)
            )
            + jump_land * (2.5 * torch.exp(-((z - H_STAND) / 0.04) ** 2) * (n_feet_ground >= 3).float()
                           - 0.3 * (vw[:, 2].clamp(max=0.0) ** 2))
            - jump_any * (3.0 * (grav[:, :2] ** 2).sum(dim=-1) + 1.5 * sh_a_sq + 0.02 * (da ** 2).sum(dim=-1))
        )

        # --- 4) Self-recovery from fall (swinging legs to roll upright) ---
        up_delta = up - self._prev_up
        self._prev_up = up.clone()
        roll_dir = torch.where(
            grav[:, 1].abs() > 0.15,
            (torch.sign(grav[:, 1]) * wb[:, 0]).clamp(-3.0, 3.0),
            wb[:, 0].abs().clamp(0.0, 3.0),
        )
        lower_f = self._contact_sensor.data.net_forces_w[:, self._cs_lower_ids, :].norm(dim=-1)
        reach_floor = (up < -0.30).float() * 0.35 * (lower_f > 0.5).float().sum(dim=-1)
        # PhysX-verified Markov roll-over keyframes (zero self-collision):
        #   p_s1_a -> p_s1_b: 180 deg dynamic leg whip; p_s2: verified +-90 deg side stand-up
        p_s1_a = torch.tensor(
            [0.18, 1.34, -0.64, -0.79, 1.25, 0.64, 0.11, 0.97, -0.11, 1.00, 1.85, -0.26], device=self.device
        ).unsqueeze(0)
        p_s1_b = torch.tensor(
            [-0.22, -1.75, 0.15, 0.71, 0.26, -0.24, 0.07, -2.25, -0.17, -0.94, 2.25, 1.46], device=self.device
        ).unsqueeze(0)
        p_s2 = torch.tensor(
            [-0.46, 2.21, -1.20, -0.23, 0.03, 1.01] * 2, device=self.device
        ).unsqueeze(0)
        mir_idx = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
        mir_sgn = torch.tensor([-1.0, 1.0, 1.0] * 4, device=self.device).unsqueeze(0)
        p_s1_am = p_s1_a[:, mir_idx] * mir_sgn
        p_s1_bm = p_s1_b[:, mir_idx] * mir_sgn
        p_s2_m = p_s2[:, mir_idx] * mir_sgn
        # At 180 deg (gy ~ 0), only mirror upside-down whip if clearly tilted onto right side (gy < -0.25)
        use_left_up = (grav[:, 1] >= -0.25)
        t_s1_a = torch.where(use_left_up.unsqueeze(1), p_s1_a, p_s1_am)
        t_s1_b = torch.where(use_left_up.unsqueeze(1), p_s1_b, p_s1_bm)
        q_trig = torch.where(use_left_up, q[:, 1], q[:, 4])
        la_trig = torch.where(use_left_up, self._actions[:, 1], self._actions[:, 4])
        whip_on = ((q_trig > 0.95) | (la_trig < -0.25)).unsqueeze(1)
        t_s1 = torch.where(whip_on, t_s1_b, t_s1_a)
        use_left = (grav[:, 1] >= -0.02).unsqueeze(1)
        t_s2 = torch.where(use_left, p_s2, p_s2_m)
        roll_tgt = torch.where((up < -0.15).unsqueeze(1), t_s1, t_s2)
        rec_mse = ((q - roll_tgt) ** 2).mean(dim=-1)
        # Guide upside->side->roll past tipping apex (up < 0.76), then free legs to catch upright stance
        guide_rew = (up < 0.76).float() * (4.0 * (torch.exp(-rec_mse / 0.8) - 1.0) - 0.8 * rec_mse)
        land_h_rew = (up > 0.65).float() * (
            1.5 * (torch.exp(-((z - H_STAND) / 0.05) ** 2) - 1.0)
            + 0.4 * (torch.exp(-(q ** 2).mean(dim=-1) / 0.5) - 1.0)
        )
        recover_rew = (
            5.5 * (up - 1.0)
            + 30.0 * up_delta.clamp(-0.2, 0.25)
            + (up < 0.62).float() * 1.2 * roll_dir
            + 0.25 * reach_floor
            + guide_rew
            + land_h_rew
            - 0.005 * (da ** 2).sum(dim=-1)
            - 0.001 * (qd ** 2).sum(dim=-1)
        )

        # --- Global safety & smoothness ---
        # Penalize ground contact on belly/shoulders/upper_leg ONLY when upright
        bad_ground = is_upright * (
            any_nonfoot_hit[:, 0] * 3.0 + any_nonfoot_hit[:, 1:].sum(dim=-1) * 1.5
        )
        # Note: during fall recovery, deep tuck (hip=-2.24) triggers geo_pen falsely, so rely on PhysX sc when fallen
        self_col_pen = torch.where(
            is_upright > 0.5,
            4.5 * self_col_cnt + 3.5 * geo_pen,
            2.8 * self_col_cnt,
        )
        effort_pen = 1.5e-3 * (tau ** 2).sum(dim=-1) + 1e-4 * (qd ** 2).sum(dim=-1)

        # Constant fall penalty: being fallen (up <= 0.85) must always be worse than even a poor upright gait,
        # otherwise PPO learns to lean to up~0.82 and park there to dodge walk tracking/freeze penalties
        # (observed collapse model_3200 -> model_3300: 30-37 deg frozen lean while mean reward rose).
        fall_pen = self.cfg.fall_penalty
        # Linear low-crouch penalty for walk/stand (not jump: preload crouch is intended). Normal gaits ride z=0.164..0.19.
        # z=0.145 -> -0.8, z=0.13 -> -2.0, z=0.11 -> -3.6
        low_pen = 80.0 * (0.155 - z).clamp(min=0.0)
        total = (
            is_upright * (is_moving * walk_rew + is_stand * stand_rew + jump_any * jump_rew + 1.2
                          - (is_moving + is_stand) * low_pen)
            + is_fallen * (recover_rew - fall_pen)
            - bad_ground
            - self_col_pen
            - effort_pen
        )
        if self.cfg.smooth_coef > 0.0:      # anti-jitter: smooth raw commands while the policy drives (upright)
            total = total - is_upright * self.cfg.smooth_coef * (0.5 * (da ** 2).sum(dim=-1) + 1.0 * (dda ** 2).sum(dim=-1))
        if self.cfg.tgt_smooth > 0.0:       # the servos' own command must be smooth, whatever the layers add
            total = total - is_upright * self.cfg.tgt_smooth * ((self._target_pos - 2.0 * self._tgt1 + self._tgt2) ** 2).sum(dim=-1)
        if self.cfg.roll_level > 0.0:       # body level in roll (side slopes / bumps), walking and standing
            total = total - is_upright * self.cfg.roll_level * grav[:, 1] ** 2
        if self.cfg.stumble_coef > 0.0:     # toe pushed sideways much harder than down = hitting a step edge
            f_low = self._contact_sensor.data.net_forces_w[:, self._cs_lower_ids, :]
            stumble = ((f_low[..., :2].norm(dim=-1) > 2.0 * f_low[..., 2].abs()) & (f_low.norm(dim=-1) > 1.5)).float()
            total = total - is_upright * self.cfg.stumble_coef * stumble.sum(dim=-1)
        if self._rough:                     # terrain curriculum bookkeeping
            self._ep_cmd_dist += has_xy * cmd_xy_norm * self.step_dt
            self._ep_dist += has_xy * v_proj.clamp(min=0.0) * self.step_dt
            self._ep_fall_t += self.step_dt * ((up < 0.6) & (self.episode_length_buf > 25)).float()
        return total * self.step_dt

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        root = self._robot.data.root_pos_w
        z = root[:, 2] - self._ground_h(root[:, :2])
        # Never terminate on tipping over (so policy learns recovery); only terminate on sim explosion / tunneling
        nan_mask = torch.isnan(self._robot.data.root_pos_w).any(dim=-1) | torch.isnan(
            self._robot.data.joint_pos
        ).any(dim=-1)
        fell_below_world = z < -0.02
        died = nan_mask | fell_below_world
        return died, time_out

    def _update_terrain_levels(self, env_ids: torch.Tensor):
        """Curriculum: an episode that started upright moves one level up when it never fell and covered at least half
        of its commanded translation, and one level down when it fell (> 0.3 s with up < 0.6) or lagged behind."""
        started_up = ~self._ep_rec[env_ids]
        fell = self._ep_fall_t[env_ids] > 0.3
        cmd_d = self._ep_cmd_dist[env_ids]
        walked = (cmd_d < 0.5) | (self._ep_dist[env_ids] > 0.5 * cmd_d)
        move_up = started_up & self.reset_time_outs[env_ids] & ~fell & walked
        move_down = started_up & (fell | ~walked)
        self._terrain.update_env_origins(env_ids, move_up, move_down)
        n_up = max(1, int(started_up.sum()))
        self.extras["log"] = {
            "terrain_level": self._terrain.terrain_levels.float().mean(),
            "terrain_fall_frac": (fell & started_up).float().sum() / n_up,
            "terrain_walk_ok": (walked & started_up).float().sum() / n_up,
            "lift_front_cm": 100.0 * self._lift_env[:, :2].mean(),
            "lift_rear_cm": 100.0 * self._lift_env[:, 2:].mean(),
        }
        if self._climb_col is None:         # columns whose robots start in the pit and have to climb steps
            g = self.cfg.terrain.terrain_generator
            p = torch.tensor([c.proportion for c in g.sub_terrains.values()])
            cum = torch.cumsum(p / p.sum(), 0)
            names = list(g.sub_terrains)
            col = [names[int((j / g.num_cols + 0.001 < cum).nonzero()[0])] for j in range(g.num_cols)]
            self._climb_col = torch.tensor([n == "stairs_down" for n in col], device=self.device)
        climb = self._climb_col[self._terrain.terrain_types]
        if climb.any():
            self.extras["log"]["terrain_level_climb"] = self._terrain.terrain_levels[climb].float().mean()

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if self._rough and self.common_step_counter > 0 and getattr(self._terrain, "terrain_levels", None) is not None:
            self._update_terrain_levels(env_ids)
        super()._reset_idx(env_ids)
        k = len(env_ids)

        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self._terrain.env_origins[env_ids]
        spread = 0.6 if self._rough else 0.25
        root_state[:, 0] += (torch.rand(k, device=self.device) - 0.5) * spread
        root_state[:, 1] += (torch.rand(k, device=self.device) - 0.5) * spread
        root_state[:, 2] = H_STAND + 0.008

        yaw = (torch.rand(k, device=self.device) * 2.0 - 1.0) * math.pi
        ground = torch.zeros(k, device=self.device)
        if self._rough:     # spawn above the highest ground under the footprint (feet ~ +-0.12 x +-0.09 m)
            pts = torch.tensor([[0.0, 0.0], [0.13, 0.09], [0.13, -0.09], [-0.13, 0.09], [-0.13, -0.09]], device=self.device)
            c, s = torch.cos(yaw).unsqueeze(1), torch.sin(yaw).unsqueeze(1)
            gx = root_state[:, 0:1] + c * pts[:, 0] - s * pts[:, 1]
            gy = root_state[:, 1:2] + s * pts[:, 0] + c * pts[:, 1]
            ground = self._ground_h(torch.stack([gx, gy], dim=-1)).max(dim=-1).values
            root_state[:, 2] = ground + H_STAND + 0.015
        roll = torch.zeros(k, device=self.device)
        pitch = torch.zeros(k, device=self.device)
        joint_pos = torch.zeros((k, 12), device=self.device)
        joint_pos += (torch.rand((k, 12), device=self.device) - 0.5) * 0.14

        self._ep_rec[env_ids] = False
        if self.cfg.recover_frac > 0.0:
            rec = torch.rand(k, device=self.device) < self.cfg.recover_frac
            self._ep_rec[env_ids] = rec
            n_rec = int(rec.sum().item())
            if n_rec > 0:
                prog = 1.0 if self.eval_mode else min(
                    1.0, float(self.common_step_counter) / max(1, self.cfg.recover_curriculum_steps)
                )
                mode = torch.rand(n_rec, device=self.device)
                # Expand fallen roll from side/tilted (85 deg) -> full upside-down (180 deg) over curriculum
                upside = mode < 0.30
                side = (mode >= 0.30) & (mode < 0.80)
                rand_r = torch.zeros(n_rec, device=self.device)
                rand_p = (torch.rand(n_rec, device=self.device) - 0.5) * 0.6
                max_up_roll = math.radians(85.0 + 95.0 * prog)
                u_sign = torch.where(torch.rand(int(upside.sum()), device=self.device) < 0.5, 1.0, -1.0)
                rand_r[upside] = u_sign * max_up_roll + (torch.rand(int(upside.sum()), device=self.device) - 0.5) * 0.30
                s_sign = torch.where(torch.rand(int(side.sum()), device=self.device) < 0.5, 1.0, -1.0)
                rand_r[side] = s_sign * (math.pi / 2.0) + (torch.rand(int(side.sum()), device=self.device) - 0.5) * 0.35
                other = ~(upside | side)
                rand_r[other] = (torch.rand(int(other.sum()), device=self.device) * 2.0 - 1.0) * math.radians(80.0 + 100.0 * prog)
                rand_p[other] = (torch.rand(int(other.sum()), device=self.device) - 0.5) * 1.4

                roll[rec] = rand_r
                pitch[rec] = rand_p
                root_state[rec, 2] = ground[rec] + 0.14 + torch.rand(n_rec, device=self.device) * 0.08
                joint_pos[rec] = self._joint_lo + torch.rand((n_rec, 12), device=self.device) * (self._joint_hi - self._joint_lo)

        joint_pos = joint_pos.clamp(self._joint_lo, self._joint_hi)
        root_state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        root_state[:, 7:13] = 0.0

        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:13], env_ids=env_ids)
        full_q = torch.zeros((k, self._robot.num_joints), device=self.device)
        full_q[:, self._joint_ids] = joint_pos
        self._robot.write_joint_state_to_sim(full_q, torch.zeros_like(full_q), env_ids=env_ids)
        self._robot.set_joint_position_target(joint_pos, joint_ids=self._joint_ids, env_ids=env_ids)

        self._reset_sim2real_buffers(env_ids)
        self._jump_flag[env_ids] = 0.0
        self._jump_since[env_ids] = 10.0
        self._jump_next_t[env_ids] = torch.rand(k, device=self.device) * 3.0 + 1.5
        self._prev_up[env_ids] = torch.cos(roll) * torch.cos(pitch)
        self._foot_swing_peak[env_ids] = 0.0
        self._last_peak[env_ids] = 0.0
        self._leg_lift_ema[env_ids] = 0.0
        self._lift_env[env_ids] = 0.0
        self._wl_gyf[env_ids] = 0.0
        self._wl_int[env_ids] = 0.0
        self._wl_D[env_ids] = 0.0
        if self._layers is not None:
            self._layers.reset(env_ids)
        self._tgt1[env_ids] = self._target_pos[env_ids]
        self._tgt2[env_ids] = self._target_pos[env_ids]
        self._hold_yaw_ref[env_ids] = yaw
        self._was_hold_yaw[env_ids] = False
        self._hh_active[env_ids] = False
        self._ep_fall_t[env_ids] = 0.0
        self._ep_cmd_dist[env_ids] = 0.0
        self._ep_dist[env_ids] = 0.0
        if not self.eval_mode:
            self._sample_commands(env_ids, instant=True)


class SpotMicroBipedEnv(SpotMicroBaseEnv):
    """Pop front legs up from 4-legged stance -> balance & walk on 2 hind legs."""

    cfg: SpotMicroBipedEnvCfg
    # Biped target gravity in body frame when pitched nose-up 90 deg around -Y
    G_TARGET = (-1.0, 0.0, 0.0)
    Z_BIPED_TARGET = 0.343

    def __init__(self, cfg: SpotMicroBipedEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._g_target = torch.tensor(self.G_TARGET, dtype=torch.float32, device=self.device).unsqueeze(0)
        self._cmd_lo = torch.tensor([-0.15, -0.08, -0.40], device=self.device) * cfg.cmd_scale
        self._cmd_hi = torch.tensor([0.20, 0.08, 0.40], device=self.device) * cfg.cmd_scale
        self._time_in_ep = torch.zeros(self.num_envs, device=self.device)
        self._reached_biped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_nose_up = torch.zeros(self.num_envs, device=self.device)

    def _current_upright_frac(self) -> float:
        if self.eval_mode:
            return 0.0
        p = min(1.0, float(self.common_step_counter) / max(1, self.cfg.curriculum_steps))
        return self.cfg.upright_start_frac_init * (1.0 - p) + self.cfg.upright_start_frac_final * p

    def _sample_commands(self, env_ids: torch.Tensor):
        k = len(env_ids)
        c = self._cmd_lo + torch.rand((k, 3), device=self.device) * (self._cmd_hi - self._cmd_lo)
        # 30% pure 2-leg standstill balance, 35% straight fwd/back on 2 legs, 35% turn/strafe
        r = torch.rand(k, device=self.device)
        c[r < 0.30] = 0.0
        straight = (r >= 0.30) & (r < 0.65)
        c[straight, 1] = 0.0
        c[straight, 2] = 0.0
        self._commands[env_ids] = c
        self._cmd_timer[env_ids] = torch.rand(k, device=self.device) * 3.0 + 2.0

    def _pre_physics_step(self, actions: torch.Tensor):
        self._prev2_actions = self._prev_actions.clone()
        self._prev_actions = self._actions.clone()
        self._actions = actions.clamp(-1.0, 1.0)
        raw_target = self._actions * self._act_scale
        self._target_pos = torch.clamp(
            raw_target, min=self._target_pos - self._vmax_step, max=self._target_pos + self._vmax_step
        ).clamp(self._joint_lo, self._joint_hi)

    def _apply_action(self):
        self._robot.set_joint_position_target(self._target_pos, joint_ids=self._joint_ids)

    def _get_observations(self) -> dict:
        self._time_in_ep += self.step_dt
        if not self.eval_mode:
            self._cmd_timer -= self.step_dt
            rs = (self._cmd_timer <= 0.0).nonzero(as_tuple=False).squeeze(-1)
            if len(rs) > 0:
                self._sample_commands(rs)
        core_obs = self._build_noisy_core_obs()
        critic_obs = self._build_critic_obs(
            extra=torch.stack([self._reached_biped.float(), self._time_in_ep / 10.0], dim=-1)
        )
        return {"policy": core_obs, "critic": critic_obs}

    def _get_rewards(self) -> torch.Tensor:
        grav = self._robot.data.projected_gravity_b
        vb = self._robot.data.root_lin_vel_b
        wb = self._robot.data.root_ang_vel_b
        z = self._robot.data.root_pos_w[:, 2]
        q = self._robot.data.joint_pos[:, self._joint_ids]
        qd = self._robot.data.joint_vel[:, self._joint_ids]
        tau = self._robot.data.applied_torque[:, self._joint_ids]
        da = self._actions - self._prev_actions

        foot_w = self._foot_positions_w()
        foot_z = foot_w[..., 2] - FOOT_RADIUS
        foot_c, any_nonfoot_hit, self_col_cnt = self._compute_contact_signals()
        geo_pen = self._geometric_self_clearance_penalty()

        # Nose-up metric: +1 when pitched 90 deg nose-up (grav = [-1, 0, 0]), 0 when flat on 4 legs
        nose_up = (-grav[:, 0]).clamp(-1.0, 1.0)
        g_err = ((grav - self._g_target) ** 2).sum(dim=-1)
        front_air = (~foot_c[:, :2]).all(dim=-1) & (foot_z[:, :2].min(dim=-1).values > 0.08)
        rear_ground = foot_c[:, 2:].float().sum(dim=-1)

        is_biped = (nose_up > 0.72) & front_air
        self._reached_biped |= is_biped

        # Smooth, cliff-free monotone pitch & pop-up shaping (0 deg -> 90 deg)
        nose_delta = nose_up - self._prev_nose_up
        self._prev_nose_up = nose_up.clone()
        orient_rew = (
            4.0 * torch.exp(-g_err / 0.35)
            + 4.5 * torch.exp(-g_err / 0.06)
            + 2.0 * nose_up.clamp(0.0, 1.0)
        )
        popup_rew = (
            orient_rew
            + 12.0 * nose_delta.clamp(-0.2, 0.25)
            + 1.5 * foot_z[:, :2].clamp(0.0, 0.20).mean(dim=-1)
            + 1.5 * (rear_ground / 2.0)
            - 2.5 * (grav[:, 1] ** 2)
        )

        # --- Phase 2: Balance & Walk on 2 hind legs ---
        # In 90deg nose-up body frame: -Z_body points forward (+X_world), +Y_body is left, +X_body is yaw up
        v_fwd = -vb[:, 2]
        v_lat = vb[:, 1]
        yaw_rate = wb[:, 0]
        lin_err = (self._commands[:, 0] - v_fwd) ** 2 + (self._commands[:, 1] - v_lat) ** 2
        yaw_err = (self._commands[:, 2] - yaw_rate) ** 2

        cmd_norm = self._commands.abs().sum(dim=-1)
        is_stand = (cmd_norm <= 0.03).float()
        is_moving = (cmd_norm > 0.03).float()

        last_air_r = self._contact_sensor.data.last_air_time[:, self._cs_lower_ids[2:]]
        first_c_r = self._contact_sensor.compute_first_contact(self.step_dt)[:, self._cs_lower_ids[2:]]
        rear_swing = (((last_air_r - 0.14).clamp(-0.15, 0.20)) * first_c_r.float()).sum(dim=-1)

        # Keep front legs neatly tucked above chest (collision-free pose: hip=-0.20, knee=0.90)
        front_tuck_err = (q[:, 1] + 0.20) ** 2 + (q[:, 4] + 0.20) ** 2 + (q[:, 2] - 0.90) ** 2 + (q[:, 5] - 0.90) ** 2
        # v2: biped_v1 stood crouched (z 0.26-0.29) and ignored every command - with exp(-lin_err/0.04) standing
        # still already earned 78% of the tracking reward at cmd 0.10. Tighter kernels + linear error terms, yaw
        # tracked also at standstill (v1 drifted -0.17 rad/s), height pulled up with a long-range term.
        lin_abs = torch.sqrt(lin_err + 1e-8)
        yaw_abs = torch.sqrt(yaw_err + 1e-8)
        biped_bonus = (
            3.0 * torch.exp(-((z - self.Z_BIPED_TARGET) / 0.08) ** 2)
            - 8.0 * (self.Z_BIPED_TARGET - 0.02 - z).clamp(min=0.0)
            - 2.5 * foot_c[:, :2].float().sum(dim=-1)
            - 0.25 * front_tuck_err
            + 1.5 * torch.exp(-yaw_err / 0.04) - 1.0 * yaw_abs
            + is_moving * (3.5 * torch.exp(-lin_err / 0.008) - 6.0 * lin_abs + 1.0 * rear_swing)
            + is_stand * (2.2 * torch.exp(-(v_fwd ** 2 + v_lat ** 2) / 0.01)
                          + 1.0 * torch.exp(-(qd ** 2).sum(dim=-1) / 0.30)
                          - 0.6 * (da ** 2).sum(dim=-1))
            - 0.10 * (wb[:, 1:] ** 2).sum(dim=-1)
        )

        # Penalize torso/shoulders/upper_legs hitting ground & self-collisions
        bad_ground = any_nonfoot_hit[:, 0] * 4.0 + any_nonfoot_hit[:, 1:].sum(dim=-1) * 1.5
        self_col_pen = 4.0 * self_col_cnt + 6.0 * geo_pen
        effort_pen = 2.0e-3 * (tau ** 2).sum(dim=-1) + 2e-4 * (qd ** 2).sum(dim=-1) + 0.03 * (da ** 2).sum(dim=-1)

        up_w = is_biped.float()
        total = popup_rew + up_w * biped_bonus - bad_ground - self_col_pen - effort_pen
        return total * self.step_dt

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        grav = self._robot.data.projected_gravity_b
        z = self._robot.data.root_pos_w[:, 2]
        g_err = ((grav - self._g_target) ** 2).sum(dim=-1)

        # Severe side-roll or pitching past vertical backward -> always terminate
        tipped_badly = (grav[:, 0] > 0.35) | (grav[:, 1].abs() > 0.80)
        # After reaching 2-leg upright (or past 2.8s pop-up grace), falling back down terminates
        post_grace = self._reached_biped | (self._time_in_ep > 2.8)
        collapsed = post_grace & ((g_err > 0.80) | (z < 0.21))
        nan_mask = torch.isnan(self._robot.data.root_pos_w).any(dim=-1) | (z < -0.02)
        died = tipped_badly | collapsed | nan_mask
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        super()._reset_idx(env_ids)
        k = len(env_ids)

        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self._terrain.env_origins[env_ids]
        root_state[:, 0] += (torch.rand(k, device=self.device) - 0.5) * 0.15
        root_state[:, 1] += (torch.rand(k, device=self.device) - 0.5) * 0.15

        yaw = (torch.rand(k, device=self.device) * 2.0 - 1.0) * math.pi
        roll = torch.zeros(k, device=self.device)
        pitch = torch.zeros(k, device=self.device)
        z = torch.full((k,), H_STAND + 0.005, device=self.device)
        joint_pos = (torch.rand((k, 12), device=self.device) - 0.5) * 0.08

        up_frac = self._current_upright_frac()
        if up_frac > 0.0:
            up_mask = torch.rand(k, device=self.device) < up_frac
            n_up = int(up_mask.sum().item())
            if n_up > 0:
                # Start some envs near 2-leg balance early in curriculum (anneals to 0%)
                pitch[up_mask] = -math.radians(88.0) + (torch.rand(n_up, device=self.device) - 0.5) * 0.14
                z[up_mask] = self.Z_BIPED_TARGET + 0.006
                q_bi = torch.zeros((n_up, 12), device=self.device)
                q_bi[:, [1, 4]] = -0.20
                q_bi[:, [2, 5]] = 0.90
                q_bi[:, [7, 10]] = 0.95
                q_bi[:, [8, 11]] = 1.05
                joint_pos[up_mask] = q_bi + (torch.rand((n_up, 12), device=self.device) - 0.5) * 0.08
        else:
            up_mask = torch.zeros(k, dtype=torch.bool, device=self.device)

        joint_pos = joint_pos.clamp(self._joint_lo, self._joint_hi)
        root_state[:, 2] = z
        root_state[:, 3:7] = quat_from_euler_xyz(roll, pitch, yaw)
        root_state[:, 7:13] = 0.0

        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:13], env_ids=env_ids)
        full_q = torch.zeros((k, self._robot.num_joints), device=self.device)
        full_q[:, self._joint_ids] = joint_pos
        self._robot.write_joint_state_to_sim(full_q, torch.zeros_like(full_q), env_ids=env_ids)
        self._robot.set_joint_position_target(joint_pos, joint_ids=self._joint_ids, env_ids=env_ids)

        self._reset_sim2real_buffers(env_ids)
        self._time_in_ep[env_ids] = 0.0
        self._reached_biped[env_ids] = up_mask
        self._prev_nose_up[env_ids] = -torch.sin(pitch)
        if not self.eval_mode:
            self._sample_commands(env_ids)


# ---------------------------------------------------------------------------
# Step-by-step stand-up on the hind legs (user request 2026-12-17): shoulders locked, scripted sit -> lift front ->
# rise reference (biped_ref.py); the policy only adds a residual to keep balance. Walking comes later.
# ---------------------------------------------------------------------------
@configclass
class SpotMicroBipedStandEventCfg(SpotMicroBipedEventCfg):
    """Gentler pushes while learning to balance symmetrically on two point feet."""

    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 7.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.10, 0.10), "y": (-0.10, 0.10), "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3)},
        },
    )


@configclass
class SpotMicroBipedStandEnvCfg(SpotMicroBipedEnvCfg):
    episode_length_s = 12.0
    observation_space = 46          # 45 core + stand-up phase (index 45)
    state_space = 72
    events: SpotMicroBipedStandEventCfg = SpotMicroBipedStandEventCfg()
    stance_start_frac: float = 0.35  # episodes that start at t=0; the rest start anywhere along the reference
    sole: bool = False               # robot with rear soles: sole reference (set env.robot to SOLE_USD_PATH too)
    # slope-compensated reference (biped_ref.slope_offset): the ground slope the robot measures while it still stands on
    # 4 feet, turned with its heading. Here: the true slope under the 4 feet at the start + a per-episode error.
    slope_ff: bool = False
    slope_noise: float = 0.006       # rad, std of that error (MuJoCo estimator: 0.3 deg on planes); 0.012 cost +10 % falls


class SpotMicroBipedStandEnv(SpotMicroBaseEnv):
    cfg: SpotMicroBipedStandEnvCfg

    def __init__(self, cfg: SpotMicroBipedStandEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        dev = self.device
        if cfg.sole:
            biped_ref.use_sole_reference()
        self._keys = torch.tensor(biped_ref.KEYS, dtype=torch.float32, device=dev)
        self._res_scale = torch.tensor(biped_ref.RES_SCALE_12, dtype=torch.float32, device=dev)
        self._t0 = torch.zeros(self.num_envs, device=dev)
        self._prev_foot_xy = torch.zeros((self.num_envs, 4, 2), device=dev)
        self._mass = self._robot.root_physx_view.get_masses().to(dev)
        self._lat = torch.tensor([0.0, 1.0, 0.0], device=dev).repeat(self.num_envs, 1)
        self._slope_g = torch.zeros((self.num_envs, 2), device=dev)     # estimated ground gradient, world x / y
        fh, fk, rh, rk = biped_ref.SLOPE_K
        self._slope_front = torch.tensor([0, fh, fk, 0, fh, fk, 0, 0, 0, 0, 0, 0], dtype=torch.float32, device=dev)
        self._slope_rear = torch.tensor([0, 0, 0, 0, 0, 0, 0, rh, rk, 0, rh, rk], dtype=torch.float32, device=dev)

    def _slope_offset(self, t: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """biped_ref.slope_offset for a batch: joint offsets of the reference on ground pitch a (+ = rises ahead)."""
        t0, t1, t2, t3 = biped_ref.SLOPE_T
        w = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0)
        wf = w * ((t3 - t) / (t3 - t2)).clamp(0.0, 1.0)
        a = a.clamp(-biped_ref.SLOPE_MAX, biped_ref.SLOPE_MAX)
        return (a * w).unsqueeze(1) * self._slope_rear + (a * wf).unsqueeze(1) * self._slope_front

    def _slope_now(self) -> torch.Tensor:
        """Estimated ground pitch along the present heading [rad]."""
        lat = quat_apply(self._robot.data.root_quat_w, self._lat)[:, :2]
        lat = lat / lat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return self._slope_g[:, 0] * lat[:, 1] - self._slope_g[:, 1] * lat[:, 0]

    def _time(self) -> torch.Tensor:
        return self._t0 + self.episode_length_buf.float() * self.step_dt

    def _base_h(self, foot_w: torch.Tensor | None = None) -> torch.Tensor:
        """Base height above the ground under the feet that carry the robot: all four until T_SIT, then the rear two
        (world z on the flat plane)."""
        z = self._robot.data.root_pos_w[:, 2]
        if not self._rough:
            return z
        g = self._ground_h((self._foot_positions_w() if foot_w is None else foot_w)[..., :2])
        return z - torch.where(self._time() < biped_ref.T_SIT, g.mean(dim=-1), g[:, 2:].mean(dim=-1))

    def _place_on_ground(self, root_state: torch.Tensor, t0: torch.Tensor, yaw: torch.Tensor, th_ref: torch.Tensor,
                         z_ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Uneven ground: 4-leg starts are laid parallel to the ground under the feet (like a robot put down there),
        starts that already stand are upright to gravity with the higher rear foot just above the ground."""
        c, s = torch.cos(yaw), torch.sin(yaw)

        def h(dx, dy):
            return self._ground_h(torch.stack([root_state[:, 0] + dx * c - dy * s, root_state[:, 1] + dx * s + dy * c], -1))

        fl, fr, rl, rr = h(0.10, 0.10), h(0.10, -0.10), h(-0.10, 0.10), h(-0.10, -0.10)
        nose_up = torch.atan2(0.5 * (fl + fr - rl - rr), torch.full_like(fl, 0.20))
        roll = torch.atan2(0.5 * (fl + rl - fr - rr), torch.full_like(fl, 0.20))
        warp = 0.25 * (fl - fr - rl + rr).abs()
        z4 = 0.25 * (fl + fr + rl + rr) + warp + z_ref
        z2 = torch.stack([h(dx, dy) for dx in (-0.04, 0.0, 0.04) for dy in (-0.10, 0.10)]).max(dim=0).values + z_ref
        four = t0 < 0.5
        root_state[:, 2] = torch.where(four, z4, z2) + 0.006
        root_state[:, 3:7] = quat_from_euler_xyz(
            torch.where(four, roll, torch.zeros_like(roll)), -(th_ref + torch.where(four, nose_up, torch.zeros_like(roll))), yaw)
        return nose_up, roll

    def _update_terrain_levels(self, env_ids: torch.Tensor):
        """One level up after an episode without falling, one level down after a fall."""
        died = self.reset_terminated[env_ids] & (self.episode_length_buf[env_ids] > 0)
        done = self.reset_time_outs[env_ids]
        self._terrain.update_env_origins(env_ids, done & ~died, died)
        n = max(1, int((done | died).sum()))
        self.extras["log"] = {"terrain_level": self._terrain.terrain_levels.float().mean(),
                              "terrain_fall_frac": died.float().sum() / n}
        g = self.cfg.terrain.terrain_generator          # mean level per terrain type
        p = torch.tensor([c.proportion for c in g.sub_terrains.values()])
        cum = torch.cumsum(p / p.sum(), 0)
        for i, name in enumerate(g.sub_terrains):
            cols = [j for j in range(g.num_cols) if int((j / g.num_cols + 0.001 < cum).nonzero()[0]) == i]
            m = torch.isin(self._terrain.terrain_types, torch.tensor(cols, device=self.device))
            if name != "flat" and bool(m.any()):
                self.extras["log"][f"level_{name}"] = self._terrain.terrain_levels[m].float().mean()

    def _sample_t0(self, k: int) -> torch.Tensor:
        """Start time along the reference for k reset envs (reference state initialisation)."""
        frac = 1.0 if self.eval_mode else self.cfg.stance_start_frac
        t0 = torch.rand(k, device=self.device) * (biped_ref.T_UP + 1.0)
        t0[torch.rand(k, device=self.device) < frac] = 0.0
        return t0

    def _ref(self, t: torch.Tensor):
        """Piecewise-linear interpolation of the keyframes -> (q_ref (N,12), pitch, height, com)."""
        k = self._keys
        tt = t.clamp(k[0, 0].item(), k[-1, 0].item())
        i = torch.searchsorted(k[:, 0].contiguous(), tt.contiguous(), right=True).clamp(1, len(k) - 1)
        a = ((tt - k[i - 1, 0]) / (k[i, 0] - k[i - 1, 0]).clamp(min=1e-4)).unsqueeze(1)
        v = k[i - 1, 1:] + a * (k[i, 1:] - k[i - 1, 1:])
        zero = torch.zeros_like(t)
        q = torch.stack([zero, v[:, 0], v[:, 1], zero, v[:, 0], v[:, 1], zero, v[:, 2], v[:, 3], zero, v[:, 2], v[:, 3]], dim=1)
        return q, v[:, 4], v[:, 5], v[:, 6]

    def _pre_physics_step(self, actions: torch.Tensor):
        self._prev2_actions = self._prev_actions.clone()
        self._prev_actions = self._actions.clone()
        self._actions = actions.clamp(-1.0, 1.0)
        self._actions[:, self._shoulder_idx] = 0.0      # shoulders locked
        q_ref = self._ref(self._time())[0]
        raw_target = q_ref + self._actions * self._res_scale
        self._target_pos = torch.clamp(
            raw_target, min=self._target_pos - self._vmax_step, max=self._target_pos + self._vmax_step
        ).clamp(self._joint_lo, self._joint_hi)

    def _apply_action(self):
        self._robot.set_joint_position_target(self._target_pos, joint_ids=self._joint_ids)

    def _get_observations(self) -> dict:
        t = self._time()
        phase = (t / biped_ref.T_UP).clamp(0.0, 1.0).unsqueeze(1)
        obs = torch.cat([self._build_noisy_core_obs(), phase], dim=-1)
        critic = self._build_critic_obs(extra=torch.cat([phase, (t / 10.0).unsqueeze(1)], dim=-1))
        return {"policy": obs, "critic": critic}

    def _com_ahead(self, foot_w: torch.Tensor) -> torch.Tensor:
        """Horizontal distance of the whole-body COM ahead of the rear feet (along the heading)."""
        com = (self._robot.data.body_com_pos_w * self._mass.unsqueeze(-1)).sum(dim=1) / self._mass.sum(dim=1, keepdim=True)
        lat = quat_apply(self._robot.data.root_quat_w, self._lat)
        fwd = torch.stack([lat[:, 1], -lat[:, 0]], dim=-1)
        fwd = fwd / fwd.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return ((com[:, :2] - foot_w[:, 2:, :2].mean(dim=1)) * fwd).sum(dim=-1)

    def _get_rewards(self) -> torch.Tensor:
        d = self._robot.data
        t = self._time()
        q_ref, th_ref, z_ref, com_ref = self._ref(t)
        grav = d.projected_gravity_b
        theta = torch.atan2(-grav[:, 0], -grav[:, 2])
        dth = theta - th_ref
        q = d.joint_pos[:, self._joint_ids]
        qd = d.joint_vel[:, self._joint_ids]
        tau = d.applied_torque[:, self._joint_ids]
        da = self._actions - self._prev_actions
        foot_w = self._foot_positions_w()
        foot_c, nonfoot_hit, self_col_cnt = self._compute_contact_signals()
        foot_v = (foot_w[..., :2] - self._prev_foot_xy) / self.step_dt
        foot_v = torch.where((self.episode_length_buf <= 1).view(-1, 1, 1), torch.zeros_like(foot_v), foot_v)
        self._prev_foot_xy = foot_w[..., :2].clone()
        com = self._com_ahead(foot_w)

        front_c = foot_c[:, :2].float().sum(dim=-1)
        front = torch.where(t < biped_ref.T_SIT, 0.25 * front_c, torch.where(t > biped_ref.T_LIFT, -1.5 * front_c, 0.0 * front_c))
        rew = (
            1.0
            + 4.0 * torch.exp(-dth ** 2 / 0.06) + 2.0 * torch.exp(-dth ** 2 / 0.01)
            + 3.0 * torch.exp(-((com - com_ref) / 0.025) ** 2)
            + 2.0 * torch.exp(-((self._base_h(foot_w) - z_ref) / 0.03) ** 2)
            + 1.5 * torch.exp(-((q - q_ref) ** 2).sum(dim=-1) / 0.8)
            + 0.5 * foot_c[:, 2:].float().sum(dim=-1)
            + front
            - 4.0 * grav[:, 1] ** 2
            - 2.0 * (d.root_lin_vel_b ** 2).sum(dim=-1).clamp(max=1.0)
            - 0.05 * (d.root_ang_vel_b ** 2).sum(dim=-1).clamp(max=20.0)
            - 5.0 * ((foot_v[:, 2:] ** 2).sum(dim=-1) * foot_c[:, 2:].float()).sum(dim=-1).clamp(max=0.3)
            - 3.0 * nonfoot_hit[:, 0].float() - 1.5 * nonfoot_hit[:, 1:].float().sum(dim=-1)
            - 4.0 * self_col_cnt
            - 0.05 * (self._actions ** 2).sum(dim=-1)
            - 0.05 * (da ** 2).sum(dim=-1)
            - 1.0e-3 * (tau ** 2).sum(dim=-1) - 2.0e-4 * (qd ** 2).sum(dim=-1)
        )
        return rew * self.step_dt

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        d = self._robot.data
        _, th_ref, _, _ = self._ref(self._time())
        grav = d.projected_gravity_b
        theta = torch.atan2(-grav[:, 0], -grav[:, 2])
        z = self._base_h()
        died = ((theta - th_ref).abs() > 0.6) | (grav[:, 1].abs() > 0.5) | (z < 0.10) | torch.isnan(d.root_pos_w).any(dim=-1)
        return died, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if self._rough and not self.eval_mode:
            self._update_terrain_levels(env_ids)
        super()._reset_idx(env_ids)
        k = len(env_ids)
        t0 = self._sample_t0(k)
        self._t0[env_ids] = t0
        q_ref, th_ref, z_ref, _ = self._ref(t0)

        root_state = self._robot.data.default_root_state[env_ids].clone()
        root_state[:, :3] += self._terrain.env_origins[env_ids]
        root_state[:, 0] += (torch.rand(k, device=self.device) - 0.5) * 0.15
        root_state[:, 1] += (torch.rand(k, device=self.device) - 0.5) * 0.15
        yaw = (torch.rand(k, device=self.device) * 2.0 - 1.0) * math.pi
        root_state[:, 2] = z_ref + 0.006
        root_state[:, 3:7] = quat_from_euler_xyz(torch.zeros(k, device=self.device), -th_ref, yaw)
        if self._rough:
            p, r = self._place_on_ground(root_state, t0, yaw, th_ref, z_ref)
            if self.cfg.slope_ff:
                p = p + self.cfg.slope_noise * torch.randn_like(p)
                r = r + self.cfg.slope_noise * torch.randn_like(r)
                c, s = torch.cos(yaw), torch.sin(yaw)
                self._slope_g[env_ids] = torch.stack([p * c - r * s, p * s + r * c], dim=-1)
                q_ref = q_ref + self._slope_offset(t0, p)
        root_state[:, 7:13] = 0.0
        joint_pos = q_ref + (torch.rand((k, 12), device=self.device) - 0.5) * 0.05
        joint_pos[:, self._shoulder_idx] = 0.0
        joint_pos = joint_pos.clamp(self._joint_lo, self._joint_hi)

        self._robot.write_root_pose_to_sim(root_state[:, :7], env_ids=env_ids)
        self._robot.write_root_velocity_to_sim(root_state[:, 7:13], env_ids=env_ids)
        full_q = torch.zeros((k, self._robot.num_joints), device=self.device)
        full_q[:, self._joint_ids] = joint_pos
        self._robot.write_joint_state_to_sim(full_q, torch.zeros_like(full_q), env_ids=env_ids)
        self._robot.set_joint_position_target(joint_pos, joint_ids=self._joint_ids, env_ids=env_ids)
        self._reset_sim2real_buffers(env_ids)
        self._commands[env_ids] = 0.0


# ---------------------------------------------------------------------------
# Walking on the hind legs, on top of the stand-up (shoulders stay locked). With no hip-roll joint the robot cannot
# shift its weight sideways, so it has to take quick small steps and rock from foot to foot. A gait clock (biped_ref
# GAIT_*) lifts one rear foot at a time; the policy adds the residual that keeps balance and steers.
# ---------------------------------------------------------------------------
@configclass
class SpotMicroBipedWalkEventCfg(SpotMicroBipedStandEventCfg):
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 9.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08), "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3)},
        },
    )


@configclass
class SpotMicroBipedWalkEnvCfg(SpotMicroBipedStandEnvCfg):
    episode_length_s = 15.0
    observation_space = 48          # 45 core + stand-up phase + sin/cos of the gait clock (zero when not walking)
    state_space = 75
    events: SpotMicroBipedWalkEventCfg = SpotMicroBipedWalkEventCfg()
    stance_start_frac: float = 0.15     # episodes that start from the 4-leg stance; the rest start already standing
    cmd_vx: tuple = (-0.08, 0.15)
    cmd_wz: tuple = (-0.5, 0.5)
    zero_cmd_frac: float = 0.2
    cmd_resample_s: float = 4.0
    # anti-jitter (all off by default = the old behaviour):
    act_filter: float = 1.0      # first-order low-pass on the policy action, a_f += act_filter * (a - a_f); 0.5 = 5.5 Hz cut-off.
    #                              The residual uses a_f and observation[33:45] carries a_f (the filter state), as the firmware must.
    front_res: float = 0.4       # front-leg residual scale [rad] once the front legs are up (ramped down over T_LIFT..T_LIFT+0.5 s)
    smooth_coef: float = 0.0     # weight of the extra smoothness penalties (action rate / 2nd difference, front-leg speed, standing still)
    smooth_sat: bool = False     # saturate the joint-speed smoothness terms early: tiny buzzing costs as before, a big
    #                              balance-saving move costs little (the unsaturated terms made s5 too lazy to resist pushes)
    force_noise: float = 0.0     # sustained random push: horizontal world-frame force on the body, Ornstein-Uhlenbeck with
    force_tau: float = 0.3       # time constant force_tau [s] and per-episode std ~ U(0, force_noise) [N] per axis (0 = off)
    swing_scale: float = 1.0     # step amplitude: scales the reference swing (SWING_HIP / SWING_KNEE) and the clearance target
    smooth_up_w: float = 1.0     # smoothness weight during the stand-up (t < T_UP + 1 s), full weight afterwards. s7/s8 (1.0)
    #                              stopped swinging the folded front hips forward as a counter-weight while rising and fell in
    #                              MuJoCo with a rearward COM; s4 (no smoothing) swung them to +22 deg and never fell


class SpotMicroBipedWalkEnv(SpotMicroBipedStandEnv):
    cfg: SpotMicroBipedWalkEnvCfg

    def __init__(self, cfg: SpotMicroBipedWalkEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        n, dev = self.num_envs, self.device
        self._gait = torch.zeros(n, device=dev)          # gait clock angle [rad]
        self._moving = torch.zeros(n, dtype=torch.bool, device=dev)
        self._wz_f = torch.zeros(n, device=dev)          # yaw rate averaged over about one gait cycle
        self._act_f = torch.zeros((n, 12), device=dev)   # low-passed action (== action when act_filter is 1)
        self._front_idx = [1, 2, 4, 5]
        self._rear_idx = [7, 8, 10, 11]
        self._f_ou = torch.zeros((n, 2), device=dev)     # sustained random push (world x, y) [N]
        self._f_sig = torch.zeros(n, device=dev)
        self._f_b = torch.zeros((n, 1, 3), device=dev)
        self._f_tq = torch.zeros((n, 1, 3), device=dev)
        self._f_body = torch.tensor(self._base_id, dtype=torch.int32, device=dev)

    def _apply_force_noise(self):
        """Advance the OU push and hand it to PhysX in the body frame (applied at the base COM every physics step)."""
        a = self.step_dt / self.cfg.force_tau
        self._f_ou += -a * self._f_ou + self._f_sig.unsqueeze(1) * math.sqrt(2.0 * a) * torch.randn_like(self._f_ou)
        fw = torch.zeros((self.num_envs, 3), device=self.device)
        fw[:, :2] = self._f_ou
        self._f_b[:, 0, :] = quat_apply_inverse(self._robot.data.root_quat_w, fw)
        self._robot.permanent_wrench_composer.set_forces_and_torques(
            forces=self._f_b, torques=self._f_tq, body_ids=self._f_body, env_ids=None, is_global=False)

    def _res_scale_t(self, t: torch.Tensor) -> torch.Tensor:
        """Residual scale per env: the front legs get front_res once they are folded up (after T_LIFT)."""
        s = self._res_scale.unsqueeze(0).repeat(len(t), 1)
        if abs(self.cfg.front_res - float(biped_ref.RES_SCALE_12[1])) > 1e-6:
            w = ((t - biped_ref.T_LIFT) / 0.5).clamp(0.0, 1.0).unsqueeze(1)
            s[:, self._front_idx] = s[:, self._front_idx] * (1.0 - w) + self.cfg.front_res * w
        return s

    def _sample_t0(self, k: int) -> torch.Tensor:
        t0 = torch.full((k,), biped_ref.T_UP + 0.2, device=self.device)
        t0[torch.rand(k, device=self.device) < self.cfg.stance_start_frac] = 0.0
        return t0

    def _new_commands(self, env_ids: torch.Tensor):
        k = len(env_ids)
        cmd = torch.zeros((k, 3), device=self.device)
        cmd[:, 0] = torch.empty(k, device=self.device).uniform_(*self.cfg.cmd_vx)
        cmd[:, 2] = torch.empty(k, device=self.device).uniform_(*self.cfg.cmd_wz)
        r = torch.rand(k, device=self.device)
        cmd[(r > 0.55) & (r <= 0.8), 2] = 0.0                                   # straight walking
        cmd[r <= self.cfg.zero_cmd_frac] = 0.0                                   # stand still
        self._cmd_target[env_ids] = cmd
        self._cmd_timer[env_ids] = self.cfg.cmd_resample_s * (0.6 + 0.8 * torch.rand(k, device=self.device))

    def _swing(self):
        """Lift amount 0..1 of the (left, right) rear leg."""
        s = torch.sin(self._gait) * self._moving.float()
        return s.clamp(min=0.0), (-s).clamp(min=0.0)

    def _pre_physics_step(self, actions: torch.Tensor):
        self.extras.pop("log", None)            # terrain-level log is only attached on steps with resets
        self._prev2_actions = self._prev_actions.clone()
        self._prev_actions = self._actions.clone()
        self._actions = actions.clamp(-1.0, 1.0)
        self._actions[:, self._shoulder_idx] = 0.0
        if self.cfg.act_filter < 1.0:
            self._act_f = self._act_f + self.cfg.act_filter * (self._actions - self._act_f)
        else:
            self._act_f = self._actions.clone()
        t_now = self._time()
        q_ref = self._ref(t_now)[0]
        if self.cfg.slope_ff:
            q_ref = q_ref + self._slope_offset(t_now, self._slope_now())
        sl, sr = self._swing()
        sh, sk = biped_ref.SWING_HIP * self.cfg.swing_scale, biped_ref.SWING_KNEE * self.cfg.swing_scale
        q_ref[:, 7] += sh * sl
        q_ref[:, 8] += sk * sl
        q_ref[:, 10] += sh * sr
        q_ref[:, 11] += sk * sr
        turn = biped_ref.SWING_TURN * self._commands[:, 2] * torch.sin(self._gait) * self._moving.float()
        q_ref[:, 7] += turn
        q_ref[:, 10] += turn
        raw_target = q_ref + self._act_f * self._res_scale_t(t_now)
        self._target_pos = torch.clamp(
            raw_target, min=self._target_pos - self._vmax_step, max=self._target_pos + self._vmax_step
        ).clamp(self._joint_lo, self._joint_hi)
        if self.cfg.force_noise > 0.0:
            self._apply_force_noise()

    def _clock_obs(self) -> torch.Tensor:
        return torch.stack([torch.sin(self._gait), torch.cos(self._gait)], dim=-1) * self._moving.float().unsqueeze(1)

    def _get_observations(self) -> dict:
        t = self._time()
        if not self.eval_mode:
            self._cmd_timer -= self.step_dt
            ids = (self._cmd_timer <= 0).nonzero(as_tuple=False).squeeze(-1)
            if len(ids) > 0:
                self._new_commands(ids)
        # commands are low-pass filtered like the joystick; walking starts once the robot is up
        target = torch.where((t > biped_ref.T_UP + 0.3).unsqueeze(1), self._cmd_target, torch.zeros_like(self._cmd_target))
        self._commands += biped_ref.CMD_ALPHA * (target - self._commands)
        self._moving = (self._commands[:, 0].abs() > biped_ref.MOVE_VX) | (self._commands[:, 2].abs() > biped_ref.MOVE_WZ)
        self._gait = torch.where(
            self._moving & (self.episode_length_buf > 0),
            torch.remainder(self._gait + 2.0 * math.pi * biped_ref.GAIT_HZ * self.step_dt, 2.0 * math.pi),
            torch.zeros_like(self._gait),
        )
        phase = (t / biped_ref.T_UP).clamp(0.0, 1.0).unsqueeze(1)
        clock = self._clock_obs()
        obs = torch.cat([self._build_noisy_core_obs(), phase, clock], dim=-1)
        if self.cfg.act_filter < 1.0:          # the policy sees the filter state, i.e. the residual actually applied
            obs[:, 33:45] = self._act_f
        extra = torch.cat([phase, (t / 10.0).clamp(max=2.0).unsqueeze(1), clock, self._moving.float().unsqueeze(1)], dim=-1)
        return {"policy": obs, "critic": self._build_critic_obs(extra=extra)}

    def _heading_frame(self):
        lat = quat_apply(self._robot.data.root_quat_w, self._lat)[:, :2]
        lat = lat / lat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return torch.stack([lat[:, 1], -lat[:, 0]], dim=-1), lat

    def _get_rewards(self) -> torch.Tensor:
        d = self._robot.data
        t = self._time()
        q_ref, th_ref, z_ref, com_ref = self._ref(t)
        if self.cfg.slope_ff:
            q_ref = q_ref + self._slope_offset(t, self._slope_now())
        up = t > biped_ref.T_UP          # walking part; before that the stand-up terms apply
        grav = d.projected_gravity_b
        theta = torch.atan2(-grav[:, 0], -grav[:, 2])
        dth = theta - th_ref
        q = d.joint_pos[:, self._joint_ids]
        qd = d.joint_vel[:, self._joint_ids]
        tau = d.applied_torque[:, self._joint_ids]
        da = self._actions - self._prev_actions
        foot_w = self._foot_positions_w()
        foot_c, nonfoot_hit, self_col_cnt = self._compute_contact_signals()
        foot_v = (foot_w[..., :2] - self._prev_foot_xy) / self.step_dt
        foot_v = torch.where((self.episode_length_buf <= 1).view(-1, 1, 1), torch.zeros_like(foot_v), foot_v)
        self._prev_foot_xy = foot_w[..., :2].clone()
        com = self._com_ahead(foot_w)

        fwd, lat = self._heading_frame()
        v = d.root_lin_vel_w[:, :2]
        v_fwd = (v * fwd).sum(dim=-1)
        v_lat = (v * lat).sum(dim=-1)
        e_v = v_fwd - self._commands[:, 0]
        # each step jerks the trunk about the vertical axis by as much as the whole yaw command: score the average
        self._wz_f += self.step_dt / (0.4 + self.step_dt) * (d.root_ang_vel_w[:, 2] - self._wz_f)
        e_w = self._wz_f - self._commands[:, 2]
        moving = self._moving

        # gait schedule of the two rear feet (swing when the clock says so), clearance of the swing foot
        s = torch.sin(self._gait)
        want = torch.stack([~(moving & (s > 0.35)), ~(moving & (s < -0.35))], dim=1)
        contact = foot_c[:, 2:]
        gait = torch.where(want == contact, 0.6, -0.3).sum(dim=-1)
        clr = biped_ref.SWING_CLEAR * self.cfg.swing_scale
        lift = self._foot_clearance(foot_w)[:, 2:].clamp(0.0, clr) / clr
        clear = (lift * (~want).float()).sum(dim=-1)

        front_c = foot_c[:, :2].float().sum(dim=-1)
        front = torch.where(t < biped_ref.T_SIT, 0.25 * front_c, torch.where(t > biped_ref.T_LIFT, -1.5 * front_c, 0.0 * front_c))

        track = (
            3.0 * torch.exp(-e_v ** 2 / 0.006) - 6.0 * e_v.abs().clamp(max=0.3)
            + 2.5 * torch.exp(-e_w ** 2 / 0.03) - 3.0 * e_w.abs().clamp(max=0.6)
            - 1.0 * (v_lat ** 2).clamp(max=0.5)
            + gait + 1.0 * clear
        )
        standing_up = (
            3.0 * torch.exp(-((com - com_ref) / 0.025) ** 2)
            + 1.5 * torch.exp(-((q - q_ref) ** 2).sum(dim=-1) / 0.8)
            + 0.5 * contact.float().sum(dim=-1)
        )
        # foot slip only counts for feet that are on the ground
        slip = ((foot_v[:, 2:] ** 2).sum(dim=-1) * contact.float()).sum(dim=-1).clamp(max=0.3)
        rew = (
            1.0
            + 2.0 * torch.exp(-dth ** 2 / 0.06) + 1.0 * torch.exp(-dth ** 2 / 0.01)
            + 2.0 * torch.exp(-((self._base_h(foot_w) - z_ref) / 0.03) ** 2)
            + torch.where(up, track, standing_up)
            + front
            - 2.0 * grav[:, 1] ** 2
            - 0.05 * (d.root_ang_vel_b[:, :2] ** 2).sum(dim=-1).clamp(max=20.0)
            - torch.where(up, torch.zeros_like(t), 2.0 * (d.root_lin_vel_b ** 2).sum(dim=-1).clamp(max=1.0))
            - 4.0 * slip
            - 3.0 * nonfoot_hit[:, 0].float() - 1.5 * nonfoot_hit[:, 1:].float().sum(dim=-1)
            - 4.0 * self_col_cnt
            - 0.05 * (self._actions ** 2).sum(dim=-1)
            - 0.05 * (da ** 2).sum(dim=-1)
            - 1.0e-3 * (tau ** 2).sum(dim=-1) - 2.0e-4 * (qd ** 2).sum(dim=-1)
        )
        if self.cfg.smooth_coef > 0.0:      # no shaking: smooth commands, quiet front legs, no buzzing when standing
            dda = self._actions - 2.0 * self._prev_actions + self._prev2_actions
            lifted = (t > biped_ref.T_LIFT).float()
            still = (up & ~moving).float()
            if self.cfg.smooth_sat:     # per joint: buzzing (|qd| ~0.4 rad/s) counts fully, big corrective moves saturate;
                # front legs: slow counter-balance moves (~1 rad/s) are cheap, flapping (5 Hz, several rad/s) stays costly
                front_v = (qd[:, self._front_idx] ** 2).clamp(max=8.0).sum(dim=-1)
                rear_v = (qd[:, self._rear_idx] ** 2).clamp(max=0.5).sum(dim=-1)
            else:
                front_v = (qd[:, self._front_idx] ** 2).sum(dim=-1).clamp(max=50.0)
                rear_v = (qd[:, self._rear_idx] ** 2).sum(dim=-1).clamp(max=20.0)
            w_phase = torch.where(t > biped_ref.T_UP + 1.0, torch.ones_like(t), torch.full_like(t, self.cfg.smooth_up_w))
            rew = rew - self.cfg.smooth_coef * w_phase * (
                0.5 * (da ** 2).sum(dim=-1) + 0.5 * (dda ** 2).sum(dim=-1)
                + 0.1 * lifted * front_v
                + 0.2 * still * rear_v
            )
        return rew * self.step_dt

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died, time_out = super()._get_dones()
        low = (self._time() > biped_ref.T_UP) & (self._base_h() < 0.24)
        return died | low, time_out

    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        else:
            env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        super()._reset_idx(env_ids)
        self._gait[env_ids] = 0.0
        self._act_f[env_ids] = 0.0
        self._f_ou[env_ids] = 0.0
        self._f_sig[env_ids] = torch.rand(len(env_ids), device=self.device) * self.cfg.force_noise
        self._wz_f[env_ids] = 0.0
        self._moving[env_ids] = False
        self._commands[env_ids] = 0.0
        self._cmd_target[env_ids] = 0.0
        if not self.eval_mode:
            self._new_commands(env_ids)
