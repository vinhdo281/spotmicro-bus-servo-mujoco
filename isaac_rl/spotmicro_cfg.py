"""SpotMicro 20kg Serial Bus Servo articulation config and delayed DC motor actuator for Isaac Lab."""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URDF_PATH = os.path.join(REPO_ROOT, "sim", "spotmicro_esp32.urdf")
USD_PATH = os.path.join(REPO_ROOT, "sim", "usd", "spotmicro_esp32.usd")
# same robot with a 7 x 3 cm flat sole under each rear foot (hind-leg standing and walking)
SOLE_URDF_PATH = os.path.join(REPO_ROOT, "sim", "spotmicro_esp32_sole.urdf")
SOLE_USD_PATH = os.path.join(REPO_ROOT, "sim", "usd_sole", "spotmicro_esp32_sole.usd")
# rear feet with a flat facet cut into the tread (make_facet_urdf.py); cut depth [mm] and angle [deg] come from the
# environment (train.py / build_usd.py --facet MM DEG set it)
FACET_TAG = "facet_%g_%g%s" % (float(os.environ.get("SPOT_FACET_MM") or 0.0), float(os.environ.get("SPOT_FACET_TILT") or 12.0),
                               "_p%g" % float(os.environ["SPOT_FACET_PAD"]) if float(os.environ.get("SPOT_FACET_PAD") or 0.0) > 0 else "")
FACET_URDF_PATH = os.path.join(REPO_ROOT, "sim", f"spotmicro_esp32_{FACET_TAG}.urdf")
FACET_USD_PATH = os.path.join(REPO_ROOT, "sim", f"usd_{FACET_TAG}", "spotmicro_esp32.usd")

# Exact firmware / STM32H523 joint ordering (must match calib.h / robot.cpp / spotmicro_esp32.urdf)
JOINT_NAMES: tuple[str, ...] = (
    "fl_shoulder_joint",
    "fl_hip_joint",
    "fl_knee_joint",
    "fr_shoulder_joint",
    "fr_hip_joint",
    "fr_knee_joint",
    "rl_shoulder_joint",
    "rl_hip_joint",
    "rl_knee_joint",
    "rr_shoulder_joint",
    "rr_hip_joint",
    "rr_knee_joint",
)

SHOULDER_INDICES: tuple[int, ...] = (0, 3, 6, 9)
HIP_INDICES: tuple[int, ...] = (1, 4, 7, 10)
KNEE_INDICES: tuple[int, ...] = (2, 5, 8, 11)

# Per-joint-type action scaling around q0 = 0 (upright locomotion/biped vs fallen 270-deg recovery)
ACT_SCALE_3: tuple[float, float, float] = (0.52, 1.57, 1.57)
ACT_SCALE_12: tuple[float, ...] = ACT_SCALE_3 * 4
RECOVER_SCALE_3: tuple[float, float, float] = (1.00, 2.25, 1.57)
RECOVER_SCALE_12: tuple[float, ...] = RECOVER_SCALE_3 * 4

JOINT_LO_3: tuple[float, float, float] = (-1.00, -2.25, -1.20)
JOINT_HI_3: tuple[float, float, float] = (1.00, 2.25, 1.57)

# 20 kg*cm Serial Bus Servo (ZP20S/ZP25S 20kg variant):
# Stall torque: 20 kg*cm = 1.962 N*m; no-load speed ~0.15s/60deg = 6.98 rad/s; rate-limit 6.0 rad/s
SERVO_STALL_TORQUE = 1.962
SERVO_NOLOAD_SPEED = 6.98
SERVO_VMAX = 6.0
SERVO_KP = 22.0
SERVO_KD = 0.8


class DelayedDCMotor(DCMotor):
    """DC motor torque-speed actuator with per-environment randomized command delay."""

    cfg: DelayedDCMotorCfg

    def __init__(self, cfg: DelayedDCMotorCfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.positions_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.velocities_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
        self.efforts_delay_buffer = DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)

    def reset(self, env_ids: Sequence[int]):
        super().reset(env_ids)
        if env_ids is None or env_ids == slice(None):
            num_envs = self._num_envs
        else:
            num_envs = len(env_ids)
        time_lags = torch.randint(
            low=self.cfg.min_delay,
            high=self.cfg.max_delay + 1,
            size=(num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        self.positions_delay_buffer.set_time_lag(time_lags, env_ids)
        self.velocities_delay_buffer.set_time_lag(time_lags, env_ids)
        self.efforts_delay_buffer.set_time_lag(time_lags, env_ids)
        self.positions_delay_buffer.reset(env_ids)
        self.velocities_delay_buffer.reset(env_ids)
        self.efforts_delay_buffer.reset(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        control_action.joint_positions = self.positions_delay_buffer.compute(control_action.joint_positions)
        control_action.joint_velocities = self.velocities_delay_buffer.compute(control_action.joint_velocities)
        control_action.joint_efforts = self.efforts_delay_buffer.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)


@configclass
class DelayedDCMotorCfg(DCMotorCfg):
    """Configuration for delayed DC motor actuator (serial bus servo with packet lag + torque-speed droop)."""

    class_type: type = DelayedDCMotor
    min_delay: int = 0
    max_delay: int = 0


def make_spotmicro_cfg(usd_path: str = USD_PATH) -> ArticulationCfg:
    """Build ArticulationCfg for SpotMicro 20kg PETG-15% robot."""
    return ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=usd_path,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                retain_accelerations=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=20.0,
                # Isaac Lab takes this in DEG/s. It was 30.0 (= 0.52 rad/s), which clamped every link's spin, broke
                # momentum conservation (phantom reaction torque from leg swings) and caused the Isaac<->MuJoCo gap.
                max_angular_velocity=5729.6,  # 100 rad/s, i.e. effectively unlimited
                max_depenetration_velocity=2.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=True,
                solver_position_iteration_count=12,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.190),
            joint_pos={".*": 0.0},
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.98,
        actuators={
            "bus_servos_20kg": DelayedDCMotorCfg(
                joint_names_expr=[".*_shoulder_joint", ".*_hip_joint", ".*_knee_joint"],
                effort_limit=SERVO_STALL_TORQUE,
                saturation_effort=SERVO_STALL_TORQUE,
                velocity_limit=SERVO_NOLOAD_SPEED,
                stiffness=SERVO_KP,
                damping=SERVO_KD,
                armature=0.004,
                friction=0.03,
                dynamic_friction=0.02,
                viscous_friction=0.15,
                # 5..20 physics steps at 500 Hz = 10 ms .. 40 ms randomized bus + servo lag
                min_delay=5,
                max_delay=20,
            ),
        },
    )


SPOTMICRO_CFG = make_spotmicro_cfg()
