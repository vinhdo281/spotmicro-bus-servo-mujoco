"""Gain-scheduled linear balance controller around the scripted stand-up (biped_ref.py). NumPy only, so it can be
ported line by line to the STM32.

    com   = horizontal distance of the whole-body COM ahead of the rear feet, from the joint angles + IMU pitch
    f     = [20 * (com - com_ref), 3 * (theta - theta_ref), 0.5 * theta_dot, integral of f[0]]
    u     = K[segment] @ f + bias[segment]          -> (rear hip, rear knee, front hip, front knee) offsets [rad]
    q_tgt = q_ref(t) + u (left and right alike), shoulders stay 0

theta = atan2(-grav_x, -grav_z) is the nose-up body pitch and theta_dot = -gyro_y.
"""
from __future__ import annotations

import json

import numpy as np

import biped_ref

SEG_T = (2.0, 3.5, 6.8)          # sit | lift front | rise | standing
BLEND = 0.2                      # s, gains are blended across segment borders
N_SEG, N_OUT, N_FEAT = 4, 4, 5   # 4 features + bias
N_PARAM = N_SEG * N_OUT * N_FEAT
U_MAX = 0.6                      # rad
INT_MAX = 2.0


class Kinematics:
    """Sagittal-plane chain (shoulders locked). Constants come from the MJCF (see constants_from_model)."""

    def __init__(self, c: dict):
        self.base_m, self.base_c = c["base_m"], np.array(c["base_c"])
        self.legs = c["legs"]            # list of 4 dicts: fl, fr, rl, rr

    def com_ahead(self, q: np.ndarray, theta: float) -> float:
        total = self.base_m
        mx, mz = self.base_m * self.base_c[0], self.base_m * self.base_c[1]
        feet = []
        for i, leg in enumerate(self.legs):
            ah, ak = q[3 * i + 1], q[3 * i + 2]
            ch, sh = np.cos(ah), np.sin(ah)
            ct, st = np.cos(ah + ak), np.sin(ah + ak)
            hx, hz = leg["hip"]
            ux, uz = leg["upper_c"]
            kx, kz = leg["knee"]
            lx, lz = leg["lower_c"]
            fx, fz = leg["foot"]
            knee = (hx + kx * ch + kz * sh, hz - kx * sh + kz * ch)
            for m, x, z in ((leg["shoulder_m"], *leg["shoulder_c"]),
                            (leg["upper_m"], hx + ux * ch + uz * sh, hz - ux * sh + uz * ch),
                            (leg["lower_m"], knee[0] + lx * ct + lz * st, knee[1] - lx * st + lz * ct)):
                total += m
                mx += m * x
                mz += m * z
            if i >= 2:
                feet.append((knee[0] + fx * ct + fz * st, knee[1] - fx * st + fz * ct))
        dx = mx / total - 0.5 * (feet[0][0] + feet[1][0])
        dz = mz / total - 0.5 * (feet[0][1] + feet[1][1])
        return float(dx * np.cos(theta) - dz * np.sin(theta))


def constants_from_model(model) -> dict:
    import mujoco

    def bid(n):
        return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)

    xz = lambda v: [float(v[0]), float(v[2])]
    base = bid("base_link")
    legs = []
    for n in ("fl", "fr", "rl", "rr"):
        s, u, l = bid(f"{n}_shoulder"), bid(f"{n}_upper_leg"), bid(f"{n}_lower_leg")
        foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"col_{n}_foot")
        sh = model.body_pos[s]
        hip = sh + model.body_pos[u]
        legs.append(dict(
            shoulder_m=float(model.body_mass[s]), shoulder_c=xz(sh + model.body_ipos[s]),
            upper_m=float(model.body_mass[u]), upper_c=xz(model.body_ipos[u]),
            lower_m=float(model.body_mass[l]), lower_c=xz(model.body_ipos[l]),
            hip=xz(hip), knee=xz(model.body_pos[l]), foot=xz(model.geom_pos[foot]),
        ))
    return dict(base_m=float(model.body_mass[base]), base_c=xz(model.body_ipos[base]), legs=legs)


class BalanceController:
    def __init__(self, params: np.ndarray, kin: Kinematics):
        self.p = np.asarray(params, dtype=np.float64).reshape(N_SEG, N_OUT, N_FEAT)
        self.kin = kin
        self.reset()

    def reset(self):
        self.integral = 0.0

    def gains(self, t: float) -> np.ndarray:
        k = self.p[0]
        for i, edge in enumerate(SEG_T):
            a = min(max((t - edge) / BLEND + 0.5, 0.0), 1.0)
            if a > 0.0:
                k = k * (1.0 - a) + self.p[i + 1] * a
        return k

    def offsets(self, t: float, theta: float, theta_dot: float, q: np.ndarray, dt: float = 0.02) -> np.ndarray:
        """-> 12 joint offsets to add to biped_ref.ref_state(t)[0]."""
        _, th_ref, _, com_ref = biped_ref.ref_state(t)
        f0 = 20.0 * (self.kin.com_ahead(q, theta) - com_ref)
        self.integral = min(max(self.integral + f0 * dt, -INT_MAX), INT_MAX)
        f = np.array([f0, 3.0 * (theta - th_ref), 0.5 * theta_dot, self.integral, 1.0])
        u = np.clip(self.gains(t) @ f, -U_MAX, U_MAX)
        out = np.zeros(12, dtype=np.float32)
        out[[7, 10]], out[[8, 11]], out[[1, 4]], out[[2, 5]] = u[0], u[1], u[2], u[3]
        return out


def save(path: str, params: np.ndarray, constants: dict, info: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(dict(params=np.asarray(params).round(6).tolist(), constants=constants, info=info), fh)


def load(path: str) -> BalanceController:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    return BalanceController(np.array(d["params"]), Kinematics(d["constants"]))


# ---------------------------------------------------------------------------------------------------------------
# Walking on the hind legs: clock-driven small steps on top of the standing balance.
# ---------------------------------------------------------------------------------------------------------------
# name, initial value, search spread
GAIT_PARAMS = (
    ("freq", 2.6, 0.4),          # Hz, full left+right cycles
    ("lift_knee", -0.30, 0.10),  # rear knee offset at mid swing (negative lifts the foot)
    ("lift_hip", 0.08, 0.05),
    ("stride_v", 0.8, 0.5),      # hip swing amplitude per m/s of commanded speed
    ("stride_w", 0.10, 0.10),    # left/right stride difference per rad/s of commanded yaw rate
    ("roll_knee", 0.0, 0.5),     # differential knee per rad of roll
    ("droll_knee", 0.0, 0.08),
    ("roll_hip", 0.0, 0.3),
    ("droll_hip", 0.0, 0.05),
    ("com_bias", 0.0, 0.006),    # m, shift of the COM target while walking
    ("com_v", 0.0, 0.05),        # m per m/s of commanded speed
    ("com_vel_err", 0.0, 0.05),  # m per m/s of velocity error (leg odometry)
    ("hip_vel_err", 0.0, 0.5),   # stance hip offset per m/s of velocity error
    ("lift_stand", 1.0, 0.0),    # reserved
)
N_GAIT = len(GAIT_PARAMS)
CMD_ALPHA = 0.10
MOVE_VX, MOVE_WZ = 0.02, 0.05


class GaitController(BalanceController):
    """Standing balance + stepping. cmd = (vx, wz); theta/theta_dot/roll/roll_dot from the IMU, q from the servos."""

    def __init__(self, params: np.ndarray, kin: Kinematics, gait: np.ndarray):
        super().__init__(params, kin)
        self.g = dict(zip((n for n, _, _ in GAIT_PARAMS), np.asarray(gait, dtype=np.float64)))
        self.reset()

    def reset(self):
        super().reset()
        self.clock = 0.0
        self.cmd = np.zeros(2)
        self.moving = False
        self.v_est = 0.0
        self._foot_prev = None

    def _rear_feet(self, q: np.ndarray, theta: float):
        """(x, z) of the two rear feet relative to the base, in the heading frame."""
        out = []
        for i in (2, 3):
            leg = self.kin.legs[i]
            ah, ak = q[3 * i + 1], q[3 * i + 2]
            ch, sh = np.cos(ah), np.sin(ah)
            ct, st = np.cos(ah + ak), np.sin(ah + ak)
            (hx, hz), (kx, kz), (fx, fz) = leg["hip"], leg["knee"], leg["foot"]
            x = hx + kx * ch + kz * sh + fx * ct + fz * st
            z = hz - kx * sh + kz * ch - fx * st + fz * ct
            out.append((x * np.cos(theta) - z * np.sin(theta), x * np.sin(theta) + z * np.cos(theta)))
        return out

    def step(self, t: float, cmd, theta: float, theta_dot: float, roll: float, roll_dot: float, q: np.ndarray,
             dt: float = 0.02) -> np.ndarray:
        """-> 12 joint offsets to add to biped_ref.ref_state(t)[0]."""
        g = self.g
        walking = t > biped_ref.T_UP + 0.3
        self.cmd += CMD_ALPHA * ((np.asarray(cmd, dtype=np.float64) if walking else 0.0) - self.cmd)
        vx, wz = self.cmd
        self.moving = bool(abs(vx) > MOVE_VX or abs(wz) > MOVE_WZ)
        freq = min(max(g["freq"], 1.2), 4.0)
        self.clock = (self.clock + 2.0 * np.pi * freq * dt) % (2.0 * np.pi) if self.moving else 0.0
        phases = (self.clock, self.clock + np.pi)
        swing = [max(np.sin(p), 0.0) if self.moving else 0.0 for p in phases]

        # leg odometry: a planted rear foot does not move, so the base moves opposite to it
        feet = self._rear_feet(q, theta)
        if self._foot_prev is not None:
            stance = [i for i in range(2) if swing[i] <= 0.0]
            if stance:
                v = -np.mean([(feet[i][0] - self._foot_prev[i][0]) / dt for i in stance])
                self.v_est += 0.15 * (float(np.clip(v, -0.6, 0.6)) - self.v_est)
        self._foot_prev = feet
        v_err = self.v_est - vx if walking else 0.0

        out = super().offsets(t, theta, theta_dot, q, dt)
        if walking:
            shift = (g["com_bias"] if self.moving else 0.0) + g["com_v"] * vx + g["com_vel_err"] * v_err
            # moving the COM target is the same as offsetting the first feature of the balance law
            k = self.gains(t)
            du = k[:, 0] * (-20.0 * shift)
            out[[7, 10]] += du[0]
            out[[8, 11]] += du[1]
            out[[1, 4]] += du[2]
            out[[2, 5]] += du[3]
        for i, (hip, knee) in enumerate(((7, 8), (10, 11))):
            side = 1.0 if i == 0 else -1.0           # left, right
            if self.moving:
                stride = g["stride_v"] * vx - side * g["stride_w"] * wz
                out[hip] += stride * np.cos(phases[i]) + g["lift_hip"] * swing[i]
                out[knee] += g["lift_knee"] * swing[i]
            if walking:
                if swing[i] <= 0.0:
                    out[hip] += g["hip_vel_err"] * v_err
                out[knee] += side * (g["roll_knee"] * roll + g["droll_knee"] * roll_dot)
                out[hip] += side * (g["roll_hip"] * roll + g["droll_hip"] * roll_dot)
        return np.clip(out, -0.8, 0.8).astype(np.float32)
