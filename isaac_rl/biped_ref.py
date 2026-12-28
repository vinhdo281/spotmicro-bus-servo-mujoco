"""Scripted step-by-step stand-up on the hind legs (shoulders locked at 0), shared by training, viewer and firmware.

Stage 1: sit back with all four feet planted until the COM is over the rear feet.
Stage 2: lift and fold the front legs (body 15 deg nose up).
Stage 3: pitch up to 90 deg while straightening the rear legs, COM kept over the rear feet.
The policy adds a small residual around this reference to keep balance:
    target = ref(t) + action * RES_SCALE_12        (observation[45] = min(t / T_UP, 1))
Keyframes come from a quasi-static search (peak static servo torque 1.12 Nm of 1.96).
"""
import os

import numpy as np

# t [s], front hip, front knee, rear hip, rear knee [rad], body pitch nose-up [rad], base height [m], COM ahead of rear feet [m]
KEYS = np.array([
    (0.000, -0.010, 0.000, -0.010, 0.000, 0.000, 0.188, 0.081),
    (0.500, -0.010, 0.000, -0.010, 0.000, 0.000, 0.188, 0.081),
    (0.571, -0.010, 0.000, -0.010, 0.000, 0.000, 0.188, 0.081),
    (0.929, -0.110, 0.100, -0.050, -0.020, 0.041, 0.190, 0.067),
    (1.286, -0.370, 0.400, -0.210, 0.040, 0.131, 0.194, 0.038),
    (1.643, -0.730, 0.980, -0.390, 0.180, 0.221, 0.198, 0.010),
    (2.000, -0.990, 1.440, -0.490, 0.300, 0.262, 0.200, -0.000),
    (2.300, -0.990, 1.440, -0.490, 0.300, 0.262, 0.200, -0.000),
    (2.380, -0.974, 1.413, -0.490, 0.300, 0.262, 0.200, -0.001),
    (2.780, -0.536, 0.687, -0.410, 0.220, 0.262, 0.200, 0.000),
    (3.180, 0.074, -0.325, -0.330, 0.140, 0.262, 0.200, 0.001),
    (3.500, 0.300, -0.700, -0.310, 0.140, 0.262, 0.200, 0.000),
    (3.800, 0.300, -0.700, -0.310, 0.140, 0.262, 0.200, 0.000),
    (3.860, 0.300, -0.700, -0.310, 0.140, 0.263, 0.200, -0.001),
    (4.160, 0.300, -0.700, -0.270, 0.160, 0.314, 0.206, -0.001),
    (4.460, 0.300, -0.700, -0.150, 0.180, 0.424, 0.220, -0.001),
    (4.760, 0.300, -0.700, 0.050, 0.200, 0.578, 0.240, -0.001),
    (5.060, 0.300, -0.700, 0.310, 0.180, 0.761, 0.258, -0.001),
    (5.360, 0.300, -0.700, 0.590, 0.180, 0.956, 0.276, -0.000),
    (5.660, 0.300, -0.700, 0.830, 0.260, 1.147, 0.296, 0.000),
    (5.960, 0.300, -0.700, 1.010, 0.420, 1.320, 0.314, 0.001),
    (6.260, 0.300, -0.700, 1.210, 0.440, 1.459, 0.318, 0.000),
    (6.560, 0.300, -0.700, 1.290, 0.520, 1.547, 0.324, -0.000),
    (6.800, 0.300, -0.700, 1.310, 0.560, 1.571, 0.326, 0.000),
], dtype=np.float32)
T_UP = 6.80          # s, end of stage 3
T_SIT = 2.00         # s, end of stage 1 (front feet leave the ground after this)
T_LIFT = 3.50        # s, end of stage 2
RES_SCALE_12 = np.array([0.0, 0.4, 0.4, 0.0, 0.4, 0.4, 0.0, 0.6, 0.6, 0.0, 0.6, 0.6], dtype=np.float32)
SHOULDERS = (0, 3, 6, 9)


def ref_state(t: float):
    """-> (q_ref[12], pitch, height, com) at time t."""
    fh, fk, rh, rk, th, z, com = (float(np.interp(t, KEYS[:, 0], KEYS[:, i])) for i in range(1, 8))
    q = np.array([0, fh, fk, 0, fh, fk, 0, rh, rk, 0, rh, rk], dtype=np.float32)
    return q, th, z, com


# ---- standing up on a slope: the keyframes above are for flat ground ----
# `a` = pitch of the ground along the heading [rad], + = the ground rises ahead. The offsets keep the COM over the rear
# feet and the body pitch relative to gravity while the rear facets lie flush with the slope (MuJoCo kinematics,
# linear in a). Limit: in the low sit the rear knee target is already 1.50 of 1.57 rad, so facing downhill the knee
# part saturates beyond ~2 deg (a higher sit was tried instead: worse, it tips forward when the front feet lift).
SLOPE_K = (1.9, -3.1, 1.28, -2.28)      # rad per rad: front hip, front knee (while they carry weight), rear hip, rear knee
SLOPE_T = (0.5, 1.3, 2.0, 2.6)          # s: offsets ramp in over T0..T1; the front ones fade out over T2..T3
SLOPE_MAX = 0.14                        # rad (8 deg): the estimate is clipped here
SLOPE_ZERO = (0.030, 0.015)             # rad (pitch, roll): what the estimator reads on flat ground (shape of the facet feet)
SLOPE_DEAD = (0.012, 0.026)             # rad: estimates below 0.7 deg count as flat (an error of 0.5 deg there halves the push
#                                         the standing robot takes), full compensation from 1.5 deg
SLOPE_ZERO_QUIET = (0.016, 0.0)         # same, measured while holding the 4-leg pose before the stand-up (policy off)


def slope_weights(t: float):
    """-> ramp of the rear offsets, ramp of the front offsets at time t."""
    clip = lambda x: min(max(x, 0.0), 1.0)
    t0, t1, t2, t3 = SLOPE_T
    w = clip((t - t0) / (t1 - t0))
    return w, w * clip((t3 - t) / (t3 - t2))


def slope_offset(t: float, a: float) -> np.ndarray:
    """Joint offsets of the reference for ground pitch a [rad] at time t."""
    a = min(max(a, -SLOPE_MAX), SLOPE_MAX)
    w, wf = slope_weights(t)
    fh, fk, rh, rk = SLOPE_K
    return np.array([0, fh * wf, fk * wf, 0, fh * wf, fk * wf, 0, rh * w, rk * w, 0, rh * w, rk * w], dtype=np.float32) * np.float32(a)


# Roll-slope compensation for 2-leg stand-up & standing (shoulders stay locked at 0):
# differential RL / RR rear leg length (r > 0 = ground rises to the left -> shorten RL, lengthen RR).
# Probe verified: RL_rk +0.1, RR_rk -0.1 gives d_roll = +3.2 deg (~0.56 rad/rad); apply gentle feedforward (0.55x)
# and let closed-loop BipedStabilizer trim the remainder without over-tilting.
ROLL_SLOPE_RK = 0.60    # rad per side per rad ground roll
ROLL_SLOPE_RH = 0.20    # rad per side per rad ground roll (keeps flat facets flush with ground)


def roll_slope_offset(t: float, r: float) -> np.ndarray:
    """Differential rear-leg offsets for ground roll r [rad] (+ = left side higher); shoulders stay 0."""
    r = min(max(r, -SLOPE_MAX), SLOPE_MAX)
    w, _ = slope_weights(t)
    if w <= 0.0 or abs(r) < 1e-4:
        return np.zeros(12, dtype=np.float32)
    drk = ROLL_SLOPE_RK * w * r
    drh = ROLL_SLOPE_RH * w * r
    return np.array([0, 0, 0, 0, 0, 0, 0, drh, -drk, 0, -drh, drk], dtype=np.float32)


def ground_in_body(q):
    """(pitch, roll) of the plane through the 4 feet in the body frame; pitch + = rises ahead, roll + = rises to the left."""
    try:
        import vmc
    except ImportError:
        from . import vmc
    f = [vmc.fk(float(q[3 * i + 1]), float(q[3 * i + 2])) for i in range(4)]
    x = [vmc.HIP_X[i] + f[i][0] for i in range(4)]
    z = [vmc.HIP_Z[i] + f[i][1] for i in range(4)]
    dx, dy = 0.5 * (x[0] + x[1] - x[2] - x[3]), 0.5 * (vmc.FOOT_Y[0] + vmc.FOOT_Y[2] - vmc.FOOT_Y[1] - vmc.FOOT_Y[3])
    return (float(np.arctan2(0.5 * (z[0] + z[1] - z[2] - z[3]), dx)), float(np.arctan2(0.5 * (z[0] + z[2] - z[1] - z[3]), dy)))


class SlopeEstimator:
    """Ground slope from the IMU and the leg angles while 4 feet are on the ground, then turned with the integrated yaw
    rate. pitch(): slope along the present heading, + = rises ahead.
    Preferred: quiet() on every step of the 4-leg hold before the stand-up, seal() at its start (error 0.3-0.7 deg even
    on bumps). Without that it averages the first T0..T1 seconds of the stand-up itself (error 1-2 deg)."""

    T0, T1 = 0.20, 0.48
    QUIET_TAU, QUIET_MIN = 0.30, 0.60       # s: low-pass of the quiet measurement, time it needs

    def __init__(self):
        self.n, self.p, self.r, self.yaw = 0, 0.0, 0.0, 0.0
        self.tq, self.sealed, self.zero = 0.0, False, SLOPE_ZERO

    @staticmethod
    def measure(grav, q):
        """(pitch, roll) of the ground: body tilt from gravity + plane through the feet in the body frame."""
        gp, gr = ground_in_body(q)
        return float(np.arctan2(-grav[0], -grav[2])) + gp, float(np.arctan2(-grav[1], -grav[2])) + gr

    def quiet(self, grav, q, dt: float) -> None:
        p, r = self.measure(grav, q)
        k = 1.0 if self.tq == 0.0 else dt / (self.QUIET_TAU + dt)
        self.p, self.r, self.tq = self.p + k * (p - self.p), self.r + k * (r - self.r), self.tq + dt

    def seal(self) -> None:
        """Start of the stand-up: keep the quiet measurement if it is long enough, else measure in T0..T1."""
        self.sealed, self.yaw = self.tq >= self.QUIET_MIN, 0.0
        self.n, self.zero = (1, SLOPE_ZERO_QUIET) if self.sealed else (0, SLOPE_ZERO)
        if not self.sealed:
            self.p = self.r = 0.0

    def update(self, t: float, grav, q, yaw_rate: float, dt: float) -> None:
        if self.T0 <= t < self.T1 and not self.sealed:
            p, r = self.measure(grav, q)
            self.n += 1
            self.p += (p - self.p) / self.n
            self.r += (r - self.r) / self.n
        elif t >= self.T1:
            self.yaw += yaw_rate * dt

    def pitch(self, t: float) -> float:
        if self.n == 0 or t < self.T1:
            return 0.0
        a = (self.p - self.zero[0]) * float(np.cos(self.yaw)) + (self.r - self.zero[1]) * float(np.sin(self.yaw))
        a *= min(max((abs(a) - SLOPE_DEAD[0]) / (SLOPE_DEAD[1] - SLOPE_DEAD[0]), 0.0), 1.0)
        return min(max(a, -SLOPE_MAX), SLOPE_MAX)

    def roll(self, t: float) -> float:
        """Ground roll along the present heading [rad], + = ground rises to the left."""
        if self.n == 0 or t < self.T1:
            return 0.0
        r = -(self.p - self.zero[0]) * float(np.sin(self.yaw)) + (self.r - self.zero[1]) * float(np.cos(self.yaw))
        r *= min(max((abs(r) - SLOPE_DEAD[0]) / (SLOPE_DEAD[1] - SLOPE_DEAD[0]), 0.0), 1.0)
        return min(max(r, -SLOPE_MAX), SLOPE_MAX)


# ---- sitting back down (2026-12-24; Robot::hindTick in the firmware does the same) ----
# Stop stepping, play the table backwards with the policy still ON to SIT_T, where the body is low and ~34 deg nose up,
# then reach out with the front legs (SIT_LAND) and let the body come down on them, then ramp to the 4-leg pose.
# Playing the whole table backwards with the policy off (before) tipped over at t ~4.3 s every time and landed at 2.4 x
# the weight; this lands at ~1.1 x.
SIT_SETTLE = 1.0                        # s without stepping before the table runs backwards
SIT_CALM = (0.06, 0.25)                 # rad, rad/s: |pitch - table| and |pitch rate| during SIT_SETTLE
SIT_WAIT = 4.0                          # s: longest wait for that
SIT_T = 5.30                            # s on the table where the front legs reach out (catches cleanly at ~48 deg pitch)
SIT_LAND_FROM = 3.0                     # s: asked to sit earlier than this in the stand-up -> straight to the 4-leg ramp
SIT_LAND = (-0.3, 0.0, -0.3, 0.2)       # rad: front hip, front knee, rear hip, rear knee
SIT_LAND_S, SIT_RAMP_S = 0.55, 1.0      # s: smooth blend into SIT_LAND, then ramp to the 4-leg pose
SIT_UP_MIN = 0.85                       # cos(tilt) after the ramp; below = left sitting on its rear (~47 deg) -> self-recovery


def sit_land_pose() -> np.ndarray:
    fh, fk, rh, rk = SIT_LAND
    return np.array([0, fh, fk, 0, fh, fk, 0, rh, rk, 0, rh, rk], dtype=np.float64)


def sit_rate(theta: float, ref_theta: float) -> float:
    """Descent speed t_rate (< 0) during sit-down."""
    return -0.95


def sit_assist_offset(t: float, theta: float, ref_theta: float, wy: float) -> np.ndarray:
    """Joint offset active ONLY while sitting down (t_rate < 0): applies gentle nose-down rear hip/knee torque
    (-rh, -rk verified to pitch forward) plus slight forward front-leg reach so the torso smoothly tips forward
    onto the front feet instead of rebounding backward."""
    out = np.zeros(12, dtype=np.float32)
    u = min(max((6.70 - t) / max(6.70 - SIT_T, 0.3), 0.0), 1.0)
    e = max(theta - ref_theta, 0.0)         # > 0: torso lagging behind downward reference (still too upright)
    out[1] = out[4] = -0.25 * u
    out[2] = out[5] = +0.30 * u
    out[7] = out[10] = float(np.clip(-0.40 * e - 0.08 * u, -0.30, 0.0))
    out[8] = out[11] = float(np.clip(-0.22 * e, -0.22, 0.0))
    return out


# ---- Active closed-loop 2-leg pitch + roll stabilizer + Capture-Point Reflex Step ----
# Quiet inside a deadband at rest (preserves < 0.17 deg resting jitter at noise=1.0), reacts rapidly to hard pushes
# and side slopes without unlocking shoulders.
STAB_P_DEAD = 0.032     # rad (~1.8 deg): calm deadband on pitch error
STAB_W_DEAD = 0.22      # rad/s: calm deadband on pitch rate
STAB_P_KP = 0.32        # rear-knee CoM-shift proportional gain (+rk shifts CoM forward on backward push)
STAB_P_KD = 0.075       # rear-knee CoM-shift derivative damping
STAB_P_MAX = 0.24       # rad max rear knee CoM-shift assist
STAB_R_DEAD = 0.028     # rad (~1.6 deg): calm deadband on roll
STAB_R_KP = 0.40        # differential rear-leg roll proportional gain
STAB_R_KD = 0.08        # differential rear-leg roll damping (d_roll = m8*wx - m6*wz)
STAB_R_KI = 0.32        # slow roll integral (levels +-4..5 deg side slopes)
STAB_R_MAX = 0.20       # rad max differential rear roll assist
# Capture-point reflex step (automatic recovery step ONLY when shoved beyond static sole stability margin)
CP_ON_FWD = -0.095      # rad: trigger forward catch step on hard forward push (above noise & 1-2 N static regime)
CP_ON_BACK = 0.115      # rad: trigger backward catch step on hard backward push
CP_OFF = 0.035          # rad: release reflex step once upright and calm
CP_TAU = 0.20           # s: capture-point velocity horizon (epf + CP_TAU * wpf)


class BipedStabilizer:
    """Fast closed-loop pitch/roll CoM-shift stabilization + Capture-Point Reflex Step for 2-leg mode."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.ir = 0.0
        self.epf = 0.0
        self.wpf = 0.0
        self.wrf = 0.0
        self.catch_vx = 0.0
        self.catch_t = 0.0

    @staticmethod
    def _dead(x: float, d: float) -> float:
        return 0.0 if abs(x) <= d else x - float(np.sign(x)) * d

    def catch_step_vx(self, t: float, mat, gyro, user_vx: float, user_wz: float, dt: float, allow: bool = True) -> float:
        """Automatic capture-point reflex step when standing still (user_cmd == 0) and hit by a hard sagittal push.
        Returns extra vx [m/s] (0.0 when calm, sitting, or when user is commanding motion)."""
        if not allow or t < T_UP + 0.5 or abs(user_vx) > MOVE_VX or abs(user_wz) > MOVE_WZ:
            self.catch_vx = 0.0
            self.catch_t = 0.0
            return 0.0
        theta = float(np.arctan2(mat[6], mat[8]))
        e_p = theta - float(ref_state(t)[1])
        wp = -float(gyro[1])
        self.epf += dt / (0.025 + dt) * (e_p - self.epf)
        self.wpf += dt / (0.025 + dt) * (wp - self.wpf)
        cp = self.epf + CP_TAU * self.wpf
        if cp < CP_ON_FWD:
            self.catch_vx = float(np.clip(-1.8 * cp, 0.11, 0.17))
            self.catch_t = 0.30
        elif cp > CP_ON_BACK:
            self.catch_vx = float(np.clip(-1.0 * cp, -0.085, -0.045))
            self.catch_t = 0.30
        elif self.catch_t > 0.0:
            self.catch_t -= dt
            if abs(cp) < CP_OFF:
                self.catch_vx *= max(0.0, 1.0 - dt / 0.08)
                if abs(self.catch_vx) < MOVE_VX:
                    self.catch_vx = 0.0
                    self.catch_t = 0.0
        else:
            self.catch_vx = 0.0
        return self.catch_vx

    def step(self, t: float, mat, gyro, moving: bool, sitting: bool, dt: float) -> np.ndarray:
        """-> 12-joint corrective offset [rad] (shoulders strictly 0)."""
        out = np.zeros(12, dtype=np.float32)
        theta = float(np.arctan2(mat[6], mat[8]))
        ref_th = float(ref_state(t)[1])
        if sitting:
            self.ir *= max(0.0, 1.0 - dt / 0.25)
            return sit_assist_offset(t, theta, ref_th, float(gyro[1]))
        if t < T_UP + 0.15:
            # Let stand-up policy + slope_offset + roll_slope_offset run cleanly through Stages 1..3
            self.ir = 0.0
            return out

        ramp = min(max((t - (T_UP + 0.15)) / 0.35, 0.0), 1.0)
        e_p = theta - ref_th                    # + = pitched too far BACK (nose-up)
        wp_raw = -float(gyro[1])                # d(theta)/dt = -wy
        roll = float(np.arcsin(min(max(float(mat[7]), -1.0), 1.0)))
        wr_raw = float(mat[8]) * float(gyro[0]) - float(mat[6]) * float(gyro[2])

        aw = dt / (0.020 + dt)
        self.wpf += aw * (wp_raw - self.wpf)
        self.wrf += aw * (wr_raw - self.wrf)

        # ---- Pitch CoM-shift stabilization (+rk shifts CoM forward when pushed backward; -rk when pushed forward) ----
        walk_k = 0.30 if moving else 1.0
        ep_d = self._dead(e_p, STAB_P_DEAD)
        wp_d = self._dead(self.wpf, STAB_W_DEAD)
        u_rk = float(np.clip(ramp * walk_k * (STAB_P_KP * ep_d + STAB_P_KD * wp_d), -STAB_P_MAX, STAB_P_MAX))
        out[8] = out[11] = u_rk

        # ---- Roll stabilization (differential RL/RR rear leg length, shoulders strictly 0) ----
        er_d = self._dead(roll, STAB_R_DEAD)
        wr_d = self._dead(self.wrf, 0.22)
        if not moving:
            self.ir = min(max(self.ir + STAB_R_KI * er_d * dt, -0.14), 0.14)
            if abs(roll) < STAB_R_DEAD * 0.8:
                self.ir *= max(0.0, 1.0 - dt / 2.5)
        else:
            self.ir *= max(0.0, 1.0 - dt / 4.0)
        rk_w = 0.30 if moving else 1.0
        u_r = float(np.clip(ramp * (self.ir + rk_w * (STAB_R_KP * er_d + STAB_R_KD * wr_d)), -STAB_R_MAX, STAB_R_MAX))
        out[7] += 0.30 * u_r
        out[8] -= u_r
        out[10] -= 0.30 * u_r
        out[11] += u_r
        return out


def phase(t: float) -> float:
    return min(max(t / T_UP, 0.0), 1.0)


# ---- walking on the hind legs (task biped_walk), active once the stand-up is finished ----
GAIT_HZ = 2.6            # full left+right cycles per second (each foot swings ~0.14 s)
SWING_HIP = 0.10         # rad added to the swinging rear hip at mid swing
SWING_KNEE = -0.35       # rad added to the swinging rear knee (lifts the foot about 2 cm)
SWING_CLEAR = 0.015      # m of clearance that earns the full swing reward
CMD_ALPHA = 0.10         # per 20 ms low-pass of the joystick command
SWING_TURN = 0.0         # turning stride: both rear hips get SWING_TURN * wz_cmd * sin(gait) (set for the sole robot)
SWING_SCALE = float(os.environ.get("SPOT_SWING_SCALE") or 1.0)   # step amplitude on SWING_HIP / SWING_KNEE (deploy.json "swing_scale")
MOVE_VX, MOVE_WZ = 0.02, 0.05   # below these the gait clock stops and the robot just stands


# outer-loop heading hold & closed-loop yaw-rate tracking while walking on the hind legs
HOLD_KP, HOLD_MAX = 1.5, 0.25
YAW_FF = 0.58       # feedforward gain: raw SWING_TURN spins ~1.7x faster than commanded wz
YAW_KP = 0.28       # closed-loop yaw-rate proportional gain
YAW_KI = 0.80       # closed-loop yaw-rate integral gain
YAW_TAU = 0.18      # s: low-pass on gyro yaw rate (filters 2.6 Hz stepping rock)
VX_GAIN = 1.28      # calibrated forward/backward command gain (s11 under-tracks raw vx by ~30%)


def scale_vx(vx: float) -> float:
    """Calibrate commanded biped forward/backward velocity so actual speed tracks requested vx."""
    if abs(vx) <= MOVE_VX:
        return vx
    return float(np.clip(vx * VX_GAIN, -0.09, 0.18))


class HeadingHold:
    """Integrates yaw rate about gravity: holds straight heading when wz = 0, and tracks commanded yaw rate via PI
    when turning (eliminates the +65..85% open-loop yaw overshoot of SWING_TURN)."""

    def __init__(self):
        self.yaw = self.ref = 0.0
        self.wf = 0.0
        self.wi = 0.0

    def __call__(self, vx: float, wz: float, yaw_rate: float, dt: float) -> float:
        self.yaw += yaw_rate * dt
        self.wf += dt / (YAW_TAU + dt) * (yaw_rate - self.wf)
        if abs(wz) > MOVE_WZ:
            self.ref = self.yaw
            err = wz - self.wf
            self.wi = min(max(self.wi + YAW_KI * err * dt, -0.25), 0.25)
            out = YAW_FF * wz + YAW_KP * err + self.wi
            return float(np.clip(out, -0.55, 0.55))
        self.wi *= max(0.0, 1.0 - dt / 0.25)
        if abs(vx) <= MOVE_VX:
            self.ref = self.yaw
            return wz
        return min(max(HOLD_KP * (self.ref - self.yaw), -HOLD_MAX), HOLD_MAX)


def swing_offset(gait: float, moving: bool, wz: float = 0.0) -> np.ndarray:
    """Joint offsets of the stepping motion at gait clock angle `gait` (rad)."""
    q = np.zeros(12, dtype=np.float32)
    if moving:
        s = float(np.sin(gait))
        for hip, amount in ((7, max(s, 0.0)), (10, max(-s, 0.0))):
            q[hip] = SWING_HIP * SWING_SCALE * amount
            q[hip + 1] = SWING_KNEE * SWING_SCALE * amount
        q[7] += SWING_TURN * wz * s          # there is no hip yaw joint: turning comes from the two strides being
        q[10] += SWING_TURN * wz * s         # shifted against each other (measured: about +2 rad/s per -1 rad)
    return q


# ---- the same stand-up for a robot with short rear soles (flat box, SOLE_HALF each way, sole level when standing) ----
# Shank angle held so the soles stay flat on the floor, COM kept above them, and the servo sag under load added to the
# rear hip / knee targets (iterative learning on the MuJoCo model). Played forward it stands up, backward it sits down.
# Verified open loop (no IMU feedback) by stand_soles.py.
SOLE_HALF = 0.035        # m, sole length behind and ahead of the foot centre
SOLE_WIDTH = 0.030
SOLE_TILT = 1.31 + 0.56 - np.pi / 2   # rad, sole surface vs the shank frame x axis (level in the standing pose)
SOLE_SWING_HIP = 0.30    # walking: hip and knee move together so the swinging sole stays flat (~2 cm lift)
SOLE_SWING_KNEE = -0.30
SOLE_SWING_TURN = -0.75
KEYS_SOLE = np.array([
    (0.00, -0.010, 0.000, 0.012, 0.033, 0.000, 0.188, 0.081),
    (0.10, -0.010, 0.000, 0.007, 0.020, 0.000, 0.188, 0.081),
    (0.20, -0.010, 0.000, -0.001, 0.018, 0.000, 0.188, 0.081),
    (0.30, -0.010, 0.000, -0.004, 0.017, 0.000, 0.188, 0.081),
    (0.40, -0.010, 0.000, -0.005, 0.014, 0.000, 0.188, 0.081),
    (0.50, -0.010, 0.000, -0.014, 0.020, 0.000, 0.188, 0.081),
    (0.60, -0.018, 0.008, -0.077, 0.040, 0.003, 0.189, 0.078),
    (0.70, -0.046, 0.036, -0.177, 0.073, 0.015, 0.191, 0.070),
    (0.80, -0.074, 0.064, -0.232, 0.095, 0.026, 0.194, 0.061),
    (0.90, -0.102, 0.092, -0.303, 0.170, 0.038, 0.196, 0.053),
    (1.00, -0.162, 0.160, -0.377, 0.289, 0.059, 0.201, 0.044),
    (1.10, -0.235, 0.244, -0.445, 0.384, 0.084, 0.207, 0.035),
    (1.20, -0.307, 0.328, -0.518, 0.492, 0.109, 0.213, 0.026),
    (1.30, -0.384, 0.423, -0.582, 0.638, 0.135, 0.219, 0.018),
    (1.40, -0.485, 0.585, -0.647, 0.809, 0.160, 0.225, 0.014),
    (1.50, -0.586, 0.748, -0.716, 0.952, 0.185, 0.231, 0.009),
    (1.60, -0.687, 0.910, -0.799, 1.105, 0.210, 0.237, 0.004),
    (1.70, -0.772, 1.053, -0.902, 1.256, 0.228, 0.240, 0.002),
    (1.80, -0.844, 1.182, -0.984, 1.408, 0.239, 0.239, 0.001),
    (1.90, -0.917, 1.311, -1.087, 1.570, 0.251, 0.238, 0.001),
    (2.00, -0.990, 1.440, -1.120, 1.570, 0.262, 0.237, -0.000),
    (2.10, -0.990, 1.440, -1.077, 1.570, 0.262, 0.237, 0.000),
    (2.20, -0.990, 1.440, -1.109, 1.570, 0.262, 0.237, 0.000),
    (2.30, -0.990, 1.440, -1.088, 1.570, 0.262, 0.237, 0.000),
    (2.40, -0.952, 1.377, -1.072, 1.570, 0.262, 0.238, 0.000),
    (2.50, -0.843, 1.195, -1.054, 1.570, 0.262, 0.240, 0.000),
    (2.60, -0.733, 1.014, -1.038, 1.570, 0.262, 0.242, 0.000),
    (2.70, -0.624, 0.832, -1.018, 1.570, 0.262, 0.245, 0.000),
    (2.80, -0.505, 0.636, -0.995, 1.570, 0.262, 0.247, 0.000),
    (2.90, -0.353, 0.383, -0.971, 1.570, 0.262, 0.249, 0.000),
    (3.00, -0.201, 0.130, -0.949, 1.570, 0.262, 0.251, 0.000),
    (3.10, -0.048, -0.123, -0.926, 1.552, 0.262, 0.253, 0.000),
    (3.20, 0.088, -0.348, -0.915, 1.544, 0.262, 0.255, 0.000),
    (3.30, 0.159, -0.466, -0.909, 1.536, 0.262, 0.256, 0.000),
    (3.40, 0.229, -0.583, -0.895, 1.526, 0.262, 0.256, 0.000),
    (3.50, 0.300, -0.700, -0.895, 1.522, 0.262, 0.257, 0.000),
    (3.60, 0.300, -0.700, -0.901, 1.527, 0.262, 0.257, 0.000),
    (3.70, 0.300, -0.700, -0.898, 1.525, 0.262, 0.257, 0.000),
    (3.80, 0.300, -0.700, -0.891, 1.524, 0.262, 0.257, 0.000),
    (3.90, 0.300, -0.700, -0.871, 1.521, 0.270, 0.258, 0.000),
    (4.00, 0.300, -0.700, -0.853, 1.517, 0.287, 0.259, 0.000),
    (4.10, 0.300, -0.700, -0.826, 1.511, 0.304, 0.261, 0.000),
    (4.20, 0.300, -0.700, -0.777, 1.501, 0.329, 0.264, 0.000),
    (4.30, 0.300, -0.700, -0.731, 1.490, 0.365, 0.268, 0.000),
    (4.40, 0.300, -0.700, -0.678, 1.474, 0.402, 0.272, 0.000),
    (4.50, 0.300, -0.700, -0.604, 1.452, 0.445, 0.276, 0.000),
    (4.60, 0.300, -0.700, -0.532, 1.430, 0.496, 0.281, 0.000),
    (4.70, 0.300, -0.700, -0.454, 1.404, 0.547, 0.287, 0.000),
    (4.80, 0.300, -0.700, -0.359, 1.368, 0.602, 0.292, 0.000),
    (4.90, 0.300, -0.700, -0.264, 1.333, 0.663, 0.298, 0.000),
    (5.00, 0.300, -0.700, -0.167, 1.296, 0.724, 0.304, 0.000),
    (5.10, 0.300, -0.700, -0.057, 1.250, 0.787, 0.310, 0.000),
    (5.20, 0.300, -0.700, 0.052, 1.204, 0.852, 0.315, 0.000),
    (5.30, 0.300, -0.700, 0.161, 1.158, 0.917, 0.320, 0.000),
    (5.40, 0.300, -0.700, 0.275, 1.105, 0.981, 0.324, 0.000),
    (5.50, 0.300, -0.700, 0.389, 1.052, 1.045, 0.327, 0.000),
    (5.60, 0.300, -0.700, 0.501, 1.001, 1.109, 0.330, 0.000),
    (5.70, 0.300, -0.700, 0.609, 0.948, 1.170, 0.332, 0.000),
    (5.80, 0.300, -0.700, 0.719, 0.894, 1.228, 0.333, 0.000),
    (5.90, 0.300, -0.700, 0.823, 0.843, 1.285, 0.334, 0.000),
    (6.00, 0.300, -0.700, 0.914, 0.797, 1.339, 0.334, 0.000),
    (6.10, 0.300, -0.700, 1.006, 0.749, 1.385, 0.333, 0.000),
    (6.20, 0.300, -0.700, 1.089, 0.707, 1.431, 0.332, 0.000),
    (6.30, 0.300, -0.700, 1.148, 0.674, 1.471, 0.330, 0.000),
    (6.40, 0.300, -0.700, 1.209, 0.642, 1.500, 0.329, 0.000),
    (6.50, 0.300, -0.700, 1.260, 0.615, 1.529, 0.328, 0.000),
    (6.60, 0.300, -0.700, 1.282, 0.603, 1.551, 0.327, 0.000),
    (6.70, 0.300, -0.700, 1.305, 0.589, 1.561, 0.326, 0.000),
    (6.80, 0.300, -0.700, 1.316, 0.584, 1.571, 0.326, 0.000),
    (6.80, 0.300, -0.700, 1.297, 0.595, 1.571, 0.326, 0.000),
], dtype=np.float32)


# Rear foot with a flat facet cut into the tread instead of the add-on sole: depth of the cut in mm, from the
# environment so that spawned worker processes and Isaac Lab pick it up too (facet_geom.py, facet_ref.py).
FACET_MM = float(os.environ.get("SPOT_FACET_MM") or 0.0)
FACET_TILT_DEG = float(os.environ.get("SPOT_FACET_TILT") or 12.0)   # facet angle against the shank, deg (level when sitting up)
FACET_TILT = np.radians(FACET_TILT_DEG)
# extra rubber glued over the tread before the cut [mm] (SPOT_FACET_PAD): the foot becomes a sphere of radius 16 + PAD, FACET_MM is
# then measured from its bottom, so a longer flat appears at the same ground distance (PAD 5, MM 13 = flat level as MM 8 without pad)
FACET_PAD_MM = float(os.environ.get("SPOT_FACET_PAD") or 0.0)
FACET_SUFFIX = "_p%g" % FACET_PAD_MM if FACET_PAD_MM > 0 else ""
FACET_REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "facet_ref_%g_%g%s.npz" % (FACET_MM, FACET_TILT_DEG, FACET_SUFFIX))


def use_sole_reference() -> None:
    """Switch ref_state() and the walking swing to the robot with flat rear feet (call once per process).
    The feet are the facet feet when SPOT_FACET_MM is set, else the old add-on soles."""
    global KEYS, SWING_HIP, SWING_KNEE, SWING_TURN
    keys = np.load(FACET_REF)["keys"].astype(np.float32) if FACET_MM > 0 else KEYS_SOLE
    KEYS, SWING_HIP, SWING_KNEE, SWING_TURN = keys, SOLE_SWING_HIP, SOLE_SWING_KNEE, SOLE_SWING_TURN
