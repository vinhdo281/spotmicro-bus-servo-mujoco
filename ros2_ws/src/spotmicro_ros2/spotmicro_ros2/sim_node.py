"""SpotMicro ROS 2 MuJoCo RL/VMC Simulation Node (50 Hz, zero PyTorch dependency).

Supports:
  - 4-leg omni-directional Residual PPO (walk_natural_v4) + 2-axis WalkVmc + HeadingHold + keyframe self-recovery
  - 4-leg VMC posture stabilization (StandVmc) & lie down
  - 2-leg hind stand-up / walk / turn / sit-down (facet12_smooth_s11 + BipedStabilizer + SlopeEstimator)
  - Servo calibration preview mode (mount90 / zero / per-joint deg)
  - Optional 3D rough terrain map (terrain_map:=true) & optional live MuJoCo viewer (mujoco_viewer:=true)

ROS 2 Topics:
  Subscribes:
    /cmd_vel             (geometry_msgs/Twist)
    /spotmicro/mode      (std_msgs/String)     : stand4 | quad | biped | sit | lie | calib | reset | estop
    /spotmicro/calib_cmd (std_msgs/String)     : JSON {"act":"pose","which":"mount90"} or {"act":"set_q","j":0,"deg":15}
    /spotmicro/push      (geometry_msgs/Vector3): (Fx [N], Fy [N], duration_ms)
  Publishes:
    /joint_states        (sensor_msgs/JointState) 50 Hz
    /imu/data            (sensor_msgs/Imu)        50 Hz
    /odom                (nav_msgs/Odometry)      50 Hz
    /tf                  (odom -> base_link)      50 Hz
    /spotmicro/path      (nav_msgs/Path)          5 Hz
    /spotmicro/status    (std_msgs/String)        10 Hz (JSON telemetry)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import mujoco
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, TransformStamped, Twist, Vector3
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from spotmicro_ros2 import JOINT_NAMES
from spotmicro_ros2.np_policy import NumpyActor, build_obs46, expert_action_from_obs

# Locate repo's isaac_rl directory so we reuse the exact verified vmc.py, biped_ref.py, balance_opt.py, eval_biped_sole.py!
def _find_isaac_rl() -> str:
    env_dir = os.environ.get("SPOTMICRO_ISAAC_RL", "")
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    here = os.path.abspath(__file__)
    cur = os.path.dirname(here)
    for _ in range(8):
        cand = os.path.join(cur, "isaac_rl")
        if os.path.isfile(os.path.join(cand, "vmc.py")):
            return cand
        cur = os.path.dirname(cur)
    # Fallback for installed workspace under E:\Dog Robot\ros2_ws\install\...
    for guess in (r"E:\Dog Robot\isaac_rl", os.path.expanduser("~/Dog Robot/isaac_rl")):
        if os.path.isdir(guess):
            return guess
    raise RuntimeError("Cannot find isaac_rl directory! Set SPOTMICRO_ISAAC_RL env var.")


ISAAC_RL = _find_isaac_rl()
if ISAAC_RL not in sys.path:
    sys.path.insert(0, ISAAC_RL)

# Use the exact new rounded rear flat-facet feet (12 mm, 12 deg, 5 mm pad) matching sim_panel.py & printed STL!
for _k, _v in (("SPOT_FACET_MM", "12"), ("SPOT_FACET_TILT", "12"), ("SPOT_FACET_PAD", "5")):
    os.environ.setdefault(_k, _v)

import balance_opt as bo  # noqa: E402
import biped_ref  # noqa: E402
import vmc as vmc_mod  # noqa: E402

STEP = bo.STEP  # 0.02 s (50 Hz)
SHOULDERS = [0, 3, 6, 9]
CALIB_MOUNT_90 = np.array([0.0, math.radians(-44.34), math.radians(-2.48)] * 4, dtype=np.float64)
HEADING_HOLD_KP = 1.5
HEADING_HOLD_MAX = 0.40


class QuadNpController:
    """Pure-NumPy mirror of sim_panel.QuadWalk (4-leg walk_natural_v3/v4 + StandVmc + WalkVmc + HeadingHold + recovery)."""

    def __init__(self, policy_path: str):
        self.actor = NumpyActor(policy_path)
        dep = self.actor.meta
        self.act_filter = float(dep.get("act_filter", 0.4))
        self.trot_residual = bool(dep.get("trot_residual", True))
        self.omni_strafe = bool(dep.get("omni_strafe", True))
        self.res_scale = np.array(vmc_mod.TROT_RES_SCALE, dtype=np.float32)
        self.act_scale = np.array((0.52, 1.57, 1.57) * 4, dtype=np.float32)
        self.rec_scale = np.array((1.00, 2.25, 1.57) * 4, dtype=np.float32)
        self.lo = np.array([-1.0, -2.25, -1.20] * 4, dtype=np.float64)
        self.hi = np.array([1.0, 2.25, 1.57] * 4, dtype=np.float64)
        self.vmax = 6.0
        self.reset()

    def reset(self):
        self.last = np.zeros(12, dtype=np.float32)
        self.cmd = np.zeros(3, dtype=np.float32)
        self.cmd_eff = np.zeros(3, dtype=np.float32)
        self.hh_on = False
        self.hh_ref = 0.0
        self.hh_int = 0.0
        self.expert_on = False
        self.vmc_on = False
        self.still_t = 0.0
        self.vmc_ctl = vmc_mod.StandVmc()
        self.wvmc = vmc_mod.WalkVmc()
        self.watch = vmc_mod.FeetWatch()
        self.phase = 0.0
        self.gait_amp = 0.0

    def step(self, d, user_cmd: np.ndarray, tgt_now: np.ndarray, use_vmc: bool = True) -> np.ndarray:
        self.watch.push(tgt_now)
        self.cmd = (self.cmd + 0.3 * (user_cmd.astype(np.float32) - self.cmd)).astype(np.float32)
        self.cmd[np.abs(self.cmd) < 0.005] = 0.0
        cmd = self.cmd.copy()
        cmd_eff = cmd.copy()

        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        w, x, y, z = d.qpos[3:7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        hh = abs(float(cmd[2])) <= 0.05 and mat[8] > 0.85
        if hh and not self.hh_on:
            self.hh_ref = yaw
            self.hh_int = 0.0
        self.hh_on = hh
        diff_wz = 0.0
        if hh:
            err = math.atan2(math.sin(self.hh_ref - yaw), math.cos(self.hh_ref - yaw))
            strafing_hh = abs(float(cmd[1])) >= 0.015
            moving_hh = abs(float(cmd[0])) >= 0.015 or strafing_hh
            if moving_hh:
                kp_hh = 3.4 if strafing_hh else 2.6
                ki_hh = 1.6 if strafing_hh else 1.8
                mx_hh = 0.60 if strafing_hh else 0.55
                self.hh_int = float(np.clip(self.hh_int + ki_hh * err * STEP, -0.32, 0.32))
                u_hh = float(np.clip(kp_hh * err + self.hh_int - 0.14 * float(d.qvel[5]), -mx_hh, mx_hh))
                cmd_eff[2] = float(cmd[2]) + u_hh
                diff_wz = u_hh
            else:
                self.hh_int *= 0.90
                kp_hh = 3.2 if strafing_hh else HEADING_HOLD_KP
                mx_hh = 0.55 if strafing_hh else HEADING_HOLD_MAX
                cmd_eff[2] = float(cmd[2]) + float(np.clip(kp_hh * err, -mx_hh, mx_hh))
        else:
            self.hh_int = 0.0

        obs46 = build_obs46(d.qpos, d.qvel, cmd_eff, self.last, 0.0)
        g = obs46[0:3].astype(np.float64)
        w_gyro = obs46[3:6].astype(np.float64) / 0.25
        tilt = math.hypot(g[0], g[1])
        rate = math.hypot(w_gyro[0], w_gyro[1])
        idle = not np.any(np.abs(user_cmd) > 0.005) and not np.any(self.cmd != 0.0)
        standing = use_vmc and idle

        if self.vmc_on and not (standing and tilt < vmc_mod.EXIT_TILT and rate < vmc_mod.EXIT_RATE):
            self.vmc_on, self.still_t = False, 0.0
            if self.trot_residual:
                z4 = [vmc_mod.HIP_Z[i] + vmc_mod.fk(float(tgt_now[3 * i + 1]), float(tgt_now[3 * i + 2]))[1] for i in range(4)]
                dp0 = float(np.clip(0.25 * (z4[0] + z4[1] - z4[2] - z4[3]), -vmc_mod.WV_ZMAX, vmc_mod.WV_ZMAX))
                dr0 = float(np.clip(0.25 * (z4[0] - z4[1] + z4[2] - z4[3]), -vmc_mod.WV_ZMAX, vmc_mod.WV_ZMAX))
                self.wvmc.reset(dp0, dr0, g[0], g[1])
            self.last = np.zeros(12, dtype=np.float32) if self.trot_residual else np.clip(tgt_now / self.act_scale, -1.0, 1.0).astype(np.float32)
            obs46[33:45] = self.last

        if (not self.vmc_on and self.still_t >= vmc_mod.ENTER_STILL_S
                and vmc_mod.vmc_may_start(tgt_now, self.wvmc.Dr if self.trot_residual else 0.0, self.watch, self.still_t - vmc_mod.ENTER_STILL_S)):
            self.vmc_on = True
            self.vmc_ctl.start(tgt_now, g)

        if self.vmc_on:
            raw = self.vmc_ctl.step(g, w_gyro, STEP, home=True)
            self.gait_amp = 0.0
            self.last = np.zeros(12, dtype=np.float32)
            self.expert_on = False
            self.cmd_eff = cmd_eff
            return raw

        if self.trot_residual:
            mv_b = abs(float(cmd[0])) >= 0.015 or abs(float(cmd[1])) >= 0.015 or abs(float(cmd[2])) >= vmc_mod.TURN_WZ
            self.gait_amp = min(1.0, self.gait_amp + STEP / 0.35) if mv_b else max(0.0, self.gait_amp - STEP / 0.35)
            if self.gait_amp > 0.01:
                self.phase = (self.phase + STEP / vmc_mod.TROT_T) % 1.0
            ph2 = 2.0 * math.pi * self.phase
            ob = np.concatenate([obs46, np.array([math.sin(ph2) * self.gait_amp, math.cos(ph2) * self.gait_amp], dtype=np.float32)])
        else:
            ob = obs46

        act = self.actor(ob)
        e_act, e_on = expert_action_from_obs(obs46)
        self.expert_on = e_on
        if self.expert_on:
            act = e_act
        elif self.act_filter < 1.0:
            act = self.last + self.act_filter * (act - self.last)
        self.last = act.astype(np.float32)

        strafing = abs(float(cmd[1])) >= 0.015
        yawing = abs(float(cmd[2])) >= vmc_mod.TURN_WZ
        if self.trot_residual and not self.expert_on:
            wz_ref = float(cmd[2]) if yawing else (float(cmd_eff[2]) if strafing else 0.0)
            q_ref = vmc_mod.trot_ref(
                self.phase,
                float(cmd[0]),
                wz_ref,
                self.gait_amp,
                vy=float(cmd[1]) if self.omni_strafe else 0.0,
                diff_wz=diff_wz if (not yawing and not strafing) else 0.0,
            )
            raw = q_ref + act * self.res_scale
        else:
            blend = float(np.clip((0.80 + obs46[2]) / 0.35, 0.0, 1.0))
            raw = act * (self.act_scale + blend * (self.rec_scale - self.act_scale))

        lat_sh = yawing or strafing
        if obs46[2] < -0.75 and not self.expert_on and not lat_sh:
            raw[SHOULDERS] = 0.0
        if self.trot_residual and use_vmc:
            dp, dr, dx_v = self.wvmc.step(g, w_gyro, obs46[2] < -0.82 and not self.expert_on, STEP)
            raw = vmc_mod.walk_vmc_targets(raw, dp, dr, dx_v)
        if lat_sh and not self.expert_on and obs46[2] <= -0.85:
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
        quiet = idle and not self.expert_on and obs46[2] < -0.9 and tilt < vmc_mod.ENTER_TILT and rate < vmc_mod.ENTER_RATE
        self.still_t = self.still_t + STEP if quiet else 0.0
        return raw


class SpotMicroSimNode(Node):
    def __init__(self):
        super().__init__("spotmicro_sim_node")
        share = get_package_share_directory("spotmicro_ros2")
        default_walk = os.path.join(share, "models", "walk_policy.npz")
        default_biped = os.path.join(share, "models", "biped_policy.npz")

        self.declare_parameter("walk_policy", default_walk)
        self.declare_parameter("biped_policy", default_biped)
        self.declare_parameter("start_mode", "quad")
        self.declare_parameter("terrain_map", False)
        self.declare_parameter("mujoco_viewer", False)
        self.declare_parameter("cmd_timeout_s", 0.8)
        self.declare_parameter("use_vmc", True)
        self.declare_parameter("publish_tf", True)

        walk_path = str(self.get_parameter("walk_policy").value)
        biped_path = str(self.get_parameter("biped_policy").value)
        use_tmap = bool(self.get_parameter("terrain_map").value)
        use_viewer = bool(self.get_parameter("mujoco_viewer").value)
        self.cmd_timeout = float(self.get_parameter("cmd_timeout_s").value)
        self.use_vmc = bool(self.get_parameter("use_vmc").value)
        self.publish_tf = bool(self.get_parameter("publish_tf").value)

        # Build MuJoCo model with rear flat-facet feet + torsional friction (same as sim_panel.py!)
        self.tmap = None
        if use_tmap:
            import terrain_map
            self.tmap = terrain_map.TerrainMap(seed=7)
            bo.TERRAIN_HOOK = self.tmap.add_to_spec
        else:
            bo.TERRAIN_HOOK = None

        orig_build = bo.build_model
        def _build_with_torsion(*a, **k):
            m = orig_build(*a, **k)
            for n in ("sole_rl", "sole_rr"):
                g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                if g >= 0:
                    m.geom_condim[g] = 4
                    m.geom_friction[g, 1] = 0.013
            return m
        bo.build_model = _build_with_torsion

        import eval_biped_sole as ev
        # Configure biped deploy settings from .npz meta (pure NumPy, zero PyTorch!)
        if os.path.isfile(biped_path):
            b_actor = NumpyActor(biped_path)
            b_dep = b_actor.meta
            os.environ["SPOT_ACT_FILTER"] = str(b_dep.get("act_filter", 0.5))
            os.environ["SPOT_FRONT_RES"] = str(b_dep.get("front_res", 0.4))
            os.environ["SPOT_SWING_SCALE"] = str(b_dep.get("swing_scale", 1.25))
            os.environ["SPOT_SLOPE_FF"] = "1"
            biped_ref.SWING_SCALE = float(b_dep.get("swing_scale", 1.25))
            self.sim = ev.Sim(biped_path, seed=0, level=0.0)
            self.sim.noise_scale = 0.25
            self.sim.push_scale = 0.0
        else:
            self.sim = ev.Sim(None, seed=0, level=0.0)
            self.sim.noise_scale = 0.0
            self.sim.push_scale = 0.0

        self.m, self.d = self.sim.m, self.sim.d
        self.base = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.feet = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("col_fl_foot", "col_fr_foot", "sole_rl", "sole_rr")]
        self.floor = [i for i in range(self.m.ngeom) if self.m.geom_bodyid[i] == 0]

        self.quad = QuadNpController(walk_path)
        self.s4 = vmc_mod.StandVmc()
        self.s4_on = False
        self.mode = str(self.get_parameter("start_mode").value)
        self.estop = False
        self.cmd_user = np.zeros(3, dtype=np.float64)
        self.last_cmd_t = 0.0
        self.push_F = np.zeros(3)
        self.push_left = 0
        self.calib_q = np.zeros(12, dtype=np.float64)
        self.lie_k = 0.0
        self.lie_dir = 1
        self.ramp_t = 0.0
        self.ramp_from = np.zeros(12)
        self.sit_still = 0.0
        self.sit_wait = 0.0
        self.land_t = None
        self.land_from = np.zeros(12)
        self.falls = 0
        self.step_count = 0

        self._do_reset(self.mode)

        # Optional live MuJoCo 3D window alongside ROS 2 / RViz2
        self.viewer = None
        if use_viewer:
            from mujoco import viewer as mj_viewer
            self.viewer = mj_viewer.launch_passive(self.m, self.d)

        # ROS 2 Publishers & Subscribers
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_imu = self.create_publisher(Imu, "/imu/data", 10)
        self.pub_odom = self.create_publisher(Odometry, "/odom", 10)
        self.pub_path = self.create_publisher(Path, "/spotmicro/path", 10)
        self.pub_status = self.create_publisher(String, "/spotmicro/status", 10)
        self.tf_br = TransformBroadcaster(self)

        self.path_msg = Path()
        self.path_msg.header.frame_id = "odom"

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(String, "/spotmicro/mode", self._on_mode, 10)
        self.create_subscription(String, "/spotmicro/calib_cmd", self._on_calib_cmd, 10)
        self.create_subscription(Vector3, "/spotmicro/push", self._on_push, 10)

        self.create_timer(STEP, self._on_tick)
        self.get_logger().info(
            f"SpotMicro ROS 2 SimNode ready! mode={self.mode}, walk={os.path.basename(walk_path)}, "
            f"terrain_map={use_tmap}, viewer={use_viewer}"
        )

    def _mat(self) -> np.ndarray:
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, self.d.qpos[3:7])
        return m

    def _do_reset(self, mode: str = "quad"):
        self.sim.reset()
        self.d.qpos[0:2] = [0.0, 0.0]
        if self.tmap is not None:
            self.d.qpos[2] = self.tmap.height_at(0.0, 0.0) + 0.186
        mujoco.mj_forward(self.m, self.d)
        self.quad.reset()
        self.s4_on = False
        self.estop = False
        self.cmd_user[:] = 0.0
        self.push_left = 0
        self.lie_k = 0.0
        self.land_t = None
        self.mode = mode if mode in ("stand4", "quad", "biped", "lie", "calib") else "quad"
        self.ramp_t = 0.0
        self.ramp_from = self.sim.tgt.copy()
        if self.mode == "biped":
            self.sim.t = 0.0
            self.sim.t_rate = 1.0
            self.sim.gait = 0.0
            self.sim.cmd[:] = 0.0
        if hasattr(self, "path_msg"):
            self.path_msg.poses.clear()

    def _servo_steps(self, tgt: np.ndarray):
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

    def _on_cmd_vel(self, msg: Twist):
        self.cmd_user[0] = float(np.clip(msg.linear.x, -0.35, 0.45))
        self.cmd_user[1] = float(np.clip(msg.linear.y, -0.20, 0.20))
        self.cmd_user[2] = float(np.clip(msg.angular.z, -0.80, 0.80))
        self.last_cmd_t = time.monotonic()
        if self.mode == "stand4" and np.any(np.abs(self.cmd_user) > 0.01):
            self.quad.reset()
            self.mode = "quad"

    def _on_mode(self, msg: String):
        m = msg.data.strip().lower()
        self.get_logger().info(f"Mode command: '{m}'")
        if m == "reset":
            self._do_reset("quad")
        elif m in ("estop", "stop"):
            self.estop = True
            self.cmd_user[:] = 0.0
        elif m in ("quad", "run"):
            self.estop = False
            self.quad.reset()
            self.mode = "quad"
        elif m in ("stand4", "stand"):
            self.estop = False
            self.s4_on = False
            self.ramp_t = 0.0
            self.ramp_from = self.sim.tgt.copy()
            self.mode = "stand4"
        elif m in ("biped", "stand2"):
            self.estop = False
            self.sim.t = 0.0
            self.sim.t_rate = 1.0
            self.sim.gait = 0.0
            self.sim.cmd[:] = 0.0
            self.mode = "biped"
        elif m in ("sit", "sit2"):
            if self.mode == "biped":
                self.mode = "sit"
                self.sit_still = 0.0
                self.sit_wait = 0.0
                self.land_t = None
            else:
                self.mode = "stand4"
        elif m == "lie":
            self.estop = False
            self.mode = "lie"
            self.lie_dir = 1
        elif m == "calib":
            self.estop = False
            self.calib_q = self.d.qpos[7:19].copy()
            self.mode = "calib"

    def _on_calib_cmd(self, msg: String):
        raw = msg.data.strip()
        if not raw:
            return
        try:
            e = json.loads(raw)
        except Exception:
            # Allow plain CLI shortcuts like 'mount90' or 'home0'
            k = raw.lower()
            if k == "mount90":
                e = {"act": "pose", "which": "mount90"}
            elif k in ("home0", "zero"):
                e = {"act": "pose", "which": "zero"}
            else:
                return
        self.estop = False
        self.mode = "calib"
        act = str(e.get("act", ""))
        if act == "pose":
            which = str(e.get("which", "zero"))
            self.calib_q = CALIB_MOUNT_90.copy() if which == "mount90" else np.zeros(12, dtype=np.float64)
        elif act == "set_q":
            j = int(e.get("j", -1))
            if 0 <= j < 12:
                self.calib_q[j] = float(np.clip(math.radians(float(e.get("deg", 0.0))), bo.LO[j], bo.HI[j]))
        elif act == "jog":
            j = int(e.get("j", -1))
            if 0 <= j < 12:
                self.calib_q[j] = float(np.clip(self.calib_q[j] + math.radians(float(e.get("ddeg", 0.0))), bo.LO[j], bo.HI[j]))

    def _on_push(self, msg: Vector3):
        self.push_F = np.array([float(msg.x), float(msg.y), 0.0])
        dur_ms = max(20.0, float(msg.z) if msg.z > 0 else 200.0)
        self.push_left = max(1, int(round(dur_ms / 20.0)))
        self.get_logger().info(f"Push injected: Fx={msg.x:.1f}N Fy={msg.y:.1f}N ({dur_ms:.0f} ms)")

    def _on_tick(self):
        s, d = self.sim, self.d
        if time.monotonic() - self.last_cmd_t > self.cmd_timeout:
            self.cmd_user[:] = 0.0

        F = self.push_F if self.push_left > 0 else np.zeros(3)
        d.xfrc_applied[self.base, :3] = F
        if self.push_left > 0:
            self.push_left -= 1

        if self.estop:
            d.ctrl[:] = 0.0
            for _ in range(bo.DEC):
                mujoco.mj_step(self.m, d)
        elif self.mode == "calib":
            d.qpos[0:3] = [0.0, 0.0, 0.28]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qvel[0:6] = 0.0
            raw = np.clip(self.calib_q, bo.LO, bo.HI)
            tgt = np.clip(np.clip(raw, s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI)
            self._servo_steps(tgt)
            d.qpos[0:3] = [0.0, 0.0, 0.28]
            d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            d.qvel[0:6] = 0.0
            mujoco.mj_forward(self.m, d)
        elif self.mode == "stand4":
            self.ramp_t += STEP
            k = min(self.ramp_t / biped_ref.SIT_RAMP_S, 1.0)
            k = k * k * (3.0 - 2.0 * k)
            raw = self.ramp_from + (biped_ref.ref_state(0.0)[0].astype(np.float64) - self.ramp_from) * k
            if self.use_vmc and self.ramp_t > biped_ref.SIT_RAMP_S + 0.3:
                g = -self._mat()[6:9]
                w = d.qvel[3:6]
                if not self.s4_on:
                    self.s4_on = True
                    self.s4.start(s.tgt, g)
                if math.hypot(g[0], g[1]) < vmc_mod.STAND4_MAX_TILT:
                    raw = self.s4.step(g, w, STEP, home=True)
            tgt = np.clip(np.clip(raw, s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI)
            self._servo_steps(tgt)
        elif self.mode == "lie":
            self.lie_k = float(np.clip(self.lie_k + self.lie_dir * STEP / vmc_mod.LIE_T, 0.0, 1.0))
            raw = vmc_mod.lie_targets(self.lie_k)
            self._servo_steps(np.clip(np.clip(raw, s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI))
        elif self.mode == "quad":
            raw = self.quad.step(d, self.cmd_user, s.tgt.copy(), use_vmc=self.use_vmc)
            tgt = np.clip(np.clip(raw, s.tgt - self.quad.vmax * STEP, s.tgt + self.quad.vmax * STEP), self.quad.lo, self.quad.hi)
            self._servo_steps(tgt)
        elif self.mode == "biped":
            ok = s.step(float(np.clip(self.cmd_user[0], -0.08, 0.15)), float(np.clip(self.cmd_user[2], -0.5, 0.5)))
            if not ok:
                self.falls += 1
                self.quad.reset()
                self.mode = "quad"
                self.get_logger().warn("2-leg fall detected -> handing over to 4-leg self-recovery!")
        elif self.mode == "sit":
            m = self._mat()
            th = math.atan2(m[6], m[8])
            if s.t_rate > 0:
                moving = abs(s.cmd[0]) > biped_ref.MOVE_VX or abs(s.cmd[2]) > biped_ref.MOVE_WZ
                calm = abs(th - biped_ref.ref_state(s.t)[1]) < biped_ref.SIT_CALM[0] and abs(float(d.qvel[4])) < biped_ref.SIT_CALM[1]
                self.sit_still = self.sit_still + STEP if calm and not moving else 0.0
                self.sit_wait = 0.0 if moving else self.sit_wait + STEP
                if self.sit_still >= biped_ref.SIT_SETTLE or self.sit_wait >= biped_ref.SIT_WAIT or s.t < biped_ref.T_UP:
                    s.t = min(s.t, biped_ref.T_UP)
                    s.t_rate = biped_ref.sit_rate(th, float(biped_ref.ref_state(s.t)[1]))
            elif self.land_t is None:
                s.t_rate = biped_ref.sit_rate(th, float(biped_ref.ref_state(s.t)[1]))
            if s.t_rate < 0 and (s.t <= biped_ref.SIT_T or th < 0.56) and self.land_t is None:
                self.land_t = 0.0 if s.t > biped_ref.SIT_LAND_FROM else biped_ref.SIT_LAND_S
                self.land_from = s.tgt.copy()
            if self.land_t is None:
                ok = s.step(0.0, 0.0, allow_catch=False)
                if not ok:
                    self.quad.reset(); self.mode = "quad"
            elif self.land_t < biped_ref.SIT_LAND_S - 1e-6:
                self.land_t += STEP
                u_l = min(self.land_t / max(biped_ref.SIT_LAND_S, 1e-3), 1.0)
                u_l = u_l * u_l * (3.0 - 2.0 * u_l)
                raw_l = self.land_from + (biped_ref.sit_land_pose() - self.land_from) * u_l
                self._servo_steps(np.clip(np.clip(raw_l, s.tgt - bo.VMAX * STEP, s.tgt + bo.VMAX * STEP), bo.LO, bo.HI))
            else:
                s.t_rate, self.land_t = 1.0, None
                self.ramp_t, self.ramp_from, self.s4_on = 0.0, s.tgt.copy(), False
                self.mode = "stand4"

        if self.viewer is not None and self.viewer.is_running():
            self.viewer.sync()

        self._publish_ros()
        self.step_count += 1

    def _publish_ros(self):
        d = self.d
        stamp = self.get_clock().now().to_msg()
        qw, qx, qy, qz = [float(v) for v in d.qpos[3:7]]

        # 1) /joint_states
        js = JointState()
        js.header.stamp = stamp
        js.name = list(JOINT_NAMES)
        js.position = [float(v) for v in d.qpos[7:19]]
        js.velocity = [float(v) for v in d.qvel[6:18]]
        js.effort = [float(v) for v in d.ctrl[0:12]]
        self.pub_js.publish(js)

        # 2) /imu/data
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "imu_link"
        imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = qx, qy, qz, qw
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = [float(v) for v in d.qvel[3:6]]
        m = self._mat()
        imu.linear_acceleration.x = float(-m[6] * 9.81)
        imu.linear_acceleration.y = float(-m[7] * 9.81)
        imu.linear_acceleration.z = float(-m[8] * 9.81)
        self.pub_imu.publish(imu)

        # 3) /odom & TF odom -> base_link
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = float(d.qpos[0])
        odom.pose.pose.position.y = float(d.qpos[1])
        odom.pose.pose.position.z = float(d.qpos[2])
        odom.pose.pose.orientation.x, odom.pose.pose.orientation.y, odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = qx, qy, qz, qw
        # Body-frame twist
        R = m.reshape(3, 3)
        vb = R.T @ d.qvel[0:3]
        odom.twist.twist.linear.x = float(vb[0])
        odom.twist.twist.linear.y = float(vb[1])
        odom.twist.twist.linear.z = float(vb[2])
        odom.twist.twist.angular.x, odom.twist.twist.angular.y, odom.twist.twist.angular.z = [float(v) for v in d.qvel[3:6]]
        self.pub_odom.publish(odom)

        if self.publish_tf:
            tf = TransformStamped()
            tf.header.stamp = stamp
            tf.header.frame_id = "odom"
            tf.child_frame_id = "base_link"
            tf.transform.translation.x = float(d.qpos[0])
            tf.transform.translation.y = float(d.qpos[1])
            tf.transform.translation.z = float(d.qpos[2])
            tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, tf.transform.rotation.w = qx, qy, qz, qw
            self.tf_br.sendTransform(tf)

        # 4) /spotmicro/path (5 Hz)
        if self.step_count % 10 == 0:
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = "odom"
            ps.pose = odom.pose.pose
            self.path_msg.header.stamp = stamp
            self.path_msg.poses.append(ps)
            if len(self.path_msg.poses) > 400:
                self.path_msg.poses.pop(0)
            self.pub_path.publish(self.path_msg)

        # 5) /spotmicro/status (10 Hz JSON)
        if self.step_count % 5 == 0:
            pitch = math.degrees(math.atan2(m[6], m[8]))
            roll = math.degrees(math.asin(max(-1.0, min(1.0, m[7]))))
            yaw = math.degrees(math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
            st = {
                "mode": "estop" if self.estop else self.mode,
                "x": round(float(d.qpos[0]), 3),
                "y": round(float(d.qpos[1]), 3),
                "z": round(float(d.qpos[2]), 3),
                "pitch": round(pitch, 2),
                "roll": round(roll, 2),
                "yaw": round(yaw, 2),
                "vfwd": round(float(vb[0]), 3),
                "vlat": round(float(vb[1]), 3),
                "wz": round(float(d.qvel[5]), 3),
                "cmd": [round(float(c), 3) for c in self.cmd_user],
                "falls": self.falls,
                "vmc_stand": self.quad.vmc_on,
                "recover": self.quad.expert_on,
            }
            s_msg = String()
            s_msg.data = json.dumps(st)
            self.pub_status.publish(s_msg)


def main(args=None):
    rclpy.init(args=args)
    node = SpotMicroSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.viewer is not None:
            node.viewer.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
