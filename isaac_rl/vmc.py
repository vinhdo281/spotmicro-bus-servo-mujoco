"""Standing posture controller for the 4-leg robot, virtual-model style (VMC): a virtual spring-damper keeps the body
level in roll and pitch by lengthening the legs on the side that dips and shortening the opposite ones.

Shoulders stay locked, so every leg is a planar hip/knee chain in its own sagittal plane (x forward, z up). The feet
stay where they were when the controller took over (no stepping); only their height under the body changes, so the
robot levels itself on a slope and leans into a push instead of tipping. Bigger disturbances are handed back to the
walking policy, which can step (see QuadWalk in sim_panel.py and Robot::vmcTick in the firmware).

This file is the reference: firmware/robot/src/core/vmc.h must stay identical in behaviour.

Control law (every 20 ms), per leg i with foot lever arm (X_i, Y_i) in the base frame, g = gravity unit vector in the
body frame (g_z ~ -1), w = gyro [rad/s]:
    e_i  = -(g_x X_i + g_y Y_i)                      leg-length change that would level the body  [m]
    de_i = -(dg_x X_i + dg_y Y_i),  dg = -w x g      its rate from the gyro
    I_i += KI * e_i * dt                             integral: holds the offset on a slope
    dz_i = I_i + KP * e_i + KD * de_i  - mean(...)   mean removed: body height unchanged
foot target (x0_i, z0_i + dz_i) relative to the hip -> 2-link IK -> hip / knee targets.
"""

from __future__ import annotations

import math

import numpy as np

# ---- leg geometry, sim/spotmicro_esp32.urdf ----
L1 = (-0.07759, -0.07940)      # hip axis -> knee axis (x, z), upper-leg frame at q = 0
L2 = (0.08351, -0.08900)       # knee axis -> foot sphere centre (x, z), lower-leg frame
# hip axis position in the base frame (shoulder + hip joint origins) and foot y (adds knee + foot offsets)
HIP_X = (0.10306, 0.10296, -0.10294, -0.10279)
HIP_Z = (-0.00363, -0.00383, -0.00363, -0.00363)
FOOT_Y = (0.09975, -0.10010, 0.09975, -0.09995)

A = math.hypot(*L1)
B = math.hypot(*L2)
PSI_A = math.atan2(L1[1], L1[0])
PSI_B = math.atan2(L2[1], L2[0])
D0 = PSI_A - PSI_B             # angle from L1 to L2 at knee = 0 (about -1.527 rad)

# ---- controller ----
KP = 0.25         # immediate share of the levelling move
KI = 3.0          # 1/s: integral time constant ~0.33 s
KD = 0.025        # s: damping from the gyro
GRAV_TAU = 0.08   # s: low-pass on gravity for the P term (sensor noise must not reach the servos)
GYRO_TAU = 0.05   # s: gyro low-pass for the damping term
Z_MAX = 0.035     # m: max leg-length change per leg (levels a 10 deg slope in pitch and roll at once)
KNEE_LO, KNEE_HI = -1.10, 1.50
HIP_LO, HIP_HI = -2.20, 2.20
# hand-over with the walking policy
ENTER_STILL_S = 0.8     # s of zero command and upright before VMC may take over
ENTER_TILT = 0.30       # |g_xy| (~17.5 deg) max to take over (the policy stands up to ~14 deg tilted on a 10 deg slope)
ENTER_RATE = 1.5        # rad/s max roll/pitch rate to take over (on a slope the flat-trained policy keeps stepping)
FEET_SPREAD = 0.012     # m: take over only at a moment all 4 commanded feet are down (heights within this band)
EXIT_TILT = 0.42        # |g_xy| (~25 deg): too far, give it back to the policy (it can step)
EXIT_RATE = 2.0         # rad/s roll/pitch rate: hit hard, give it back


# ---- all four feet on the ground (user request 2026-12-24) ----
# The IMU sees pitch and roll only. On a crest, a step corner or loose blocks the four footholds are not in one plane and
# one foot hangs in the air (the body stands on a diagonal and two helpers). The missing direction is the "warp": one
# diagonal up, the other down. The bus servos report their angle but no load; a loaded leg gives way, so commanded minus
# measured angle -> foot force up to the unknown servo stiffness, which cancels in the share of each leg.
WARP = (1.0, -1.0, -1.0, 1.0)   # FL FR RL RR
WARP_K = 0.012      # m/s per unit of diagonal imbalance (share FL + RR - FR - RL, -1..1)
WARP_FAST = 0.030   # m/s while a foot is in the air
WARP_AIR = 0.05     # a foot with less than this share of the load is in the air
WARP_DEAD = 0.12    # no correction below this imbalance (no hunting on servo dead band / friction)
WARP_MAX = 0.030    # m
LOAD_TAU = 0.10     # s: low-pass on the load shares


def _rot(v, th):
    """Rotation about the +Y joint axis in (x, z): x' = x cos + z sin, z' = -x sin + z cos."""
    c, s = math.cos(th), math.sin(th)
    return (v[0] * c + v[1] * s, -v[0] * s + v[1] * c)


def fk(qh: float, qk: float):
    """Foot sphere centre (x, z) relative to the hip axis for hip / knee angles."""
    b = _rot(L2, qk)
    c = (L1[0] + b[0], L1[1] + b[1])
    return _rot(c, qh)


def ik(x: float, z: float):
    """Hip / knee angles that put the foot at (x, z) relative to the hip (knee-back branch, as at q = 0)."""
    r2 = x * x + z * z
    k = (r2 - A * A - B * B) / (2.0 * A * B)
    k = min(max(k, -1.0), 1.0)
    qk = -math.acos(k) - D0
    b = _rot(L2, qk)
    c = (L1[0] + b[0], L1[1] + b[1])
    qh = math.atan2(c[1], c[0]) - math.atan2(z, x)
    qh = math.atan2(math.sin(qh), math.cos(qh))
    return qh, qk


def leg_load(tgt_h: float, tgt_k: float, q_h: float, q_k: float) -> float:
    """Upward ground force on the foot divided by the servo stiffness [rad/m], from the servo angle errors (static,
    leg weight ignored): J^T F = -(target - angle)."""
    x, z = fk(q_h, q_k)
    kx, kz = _rot(L1, q_h)
    rx, rz = x - kx, z - kz
    det = x * rz - z * rx
    if abs(det) < 1e-3:                     # leg straight or folded flat: no information
        return 0.0
    return (rz * (tgt_h - q_h) - z * (tgt_k - q_k)) / det


# ---- roll levelling WHILE WALKING (WalkLevel) ----
# A slow outer loop on top of the walking policy: one leg-length offset D shared by the four legs with opposite signs
# left / right (dz_i = D * FOOT_Y_i / 0.1, dz = foot z in the hip frame, + = foot up = shorter leg), integrated from the
# body roll so the body stays level across a side slope while the policy steps. It is part of the training env
# (spotmicro_env walk_level), so the policy learns with it; MuJoCo (sim_panel / terrain_eval) and the firmware apply the
# same law after the policy's joint targets.
WL_TAU = 0.15      # s: low-pass on g_y (the gait rocks the body at 2.6 Hz)
WL_KI = 2.0        # 1/s: integral gain on the roll error (time constant ~0.5 s)
WL_KP = 0.10       # immediate share
WL_ZMAX = 0.025    # m: max |D| (10 deg roll needs 0.2 m * tan 10 / 2 = 17.6 mm)
WL_LEAK = 0.20     # s: D decays to 0 while fallen / getting up / jumping
WL_SIGN = tuple(y / 0.1 for y in FOOT_Y)    # ~ +1 left legs, -1 right legs


def walk_level_targets(tgt12, D: float):
    """Joint targets with the WalkLevel leg-length offsets applied (shoulders untouched). The IK difference is added,
    so D = 0 changes nothing whatever the policy's targets are (the joint limits are applied afterwards)."""
    out = np.array(tgt12, dtype=float).copy()
    if D == 0.0:
        return out
    for i in range(4):
        qh, qk = float(out[3 * i + 1]), float(out[3 * i + 2])
        x, z = fk(qh, qk)
        h0, k0 = ik(x, z)
        h1, k1 = ik(x, z + D * WL_SIGN[i])
        out[3 * i + 1] = qh + math.atan2(math.sin(h1 - h0), math.cos(h1 - h0))
        out[3 * i + 2] = qk + (k1 - k0)
    return out


def walk_level_of(tgt12) -> float:
    """The offset D already contained in a standing target (left / right foot height difference): the walking layer
    starts from it when standing VMC hands over, so the legs do not jump."""
    z = [HIP_Z[i] + fk(float(tgt12[3 * i + 1]), float(tgt12[3 * i + 2]))[1] for i in range(4)]
    return min(max(0.25 * (z[0] - z[1] + z[2] - z[3]), -WL_ZMAX), WL_ZMAX)


class WalkLevel:
    def __init__(self):
        self.reset()

    def reset(self, D: float = 0.0, gy: float = 0.0):
        self.gyf, self.integ, self.D = float(gy), float(D), float(D)

    def step(self, g, active: bool, dt: float) -> float:
        """g = gravity in the body frame; active = upright, not getting up, not jumping. -> D [m]"""
        self.gyf += dt / (WL_TAU + dt) * (float(g[1]) - self.gyf)
        if active:
            e = -self.gyf * 0.1
            self.integ = min(max(self.integ + WL_KI * e * dt, -WL_ZMAX), WL_ZMAX)
            self.D = min(max(self.integ + WL_KP * e, -WL_ZMAX), WL_ZMAX)
        else:
            k = 1.0 - dt / WL_LEAK
            self.integ *= k
            self.D *= k
        return self.D


def feet_down(tgt12, D: float = 0.0, slack: float = 0.0) -> bool:
    """All 4 commanded feet at about the same height under the body (no leg in swing), within FEET_SPREAD + slack."""
    # D: the walking layer's left / right offset is part of the targets on a side slope, not a lifted foot
    z = [HIP_Z[i] + fk(float(tgt12[3 * i + 1]), float(tgt12[3 * i + 2]))[1] - D * WL_SIGN[i] for i in range(4)]
    return max(z) - min(z) < FEET_SPREAD + slack


# ---- additions around the walking policy (2026-12-24, no retraining; same code in firmware vmc.h / robot.cpp) ----
# 1. Wide stance: a constant shoulder offset, left legs +, right legs - (feet ~3 cm further out per side), added after
#    the policy and taken out of its observation, so the policy does not see it. Sideways push limit while walking
#    16-20 -> 28 N (100 ms). Ramped, only while upright and not getting up.
# 2. Stall kick: on a 10 deg slope the policy may shuffle on the spot when it starts at <= 0.2 m/s. If a commanded foot
#    has not moved up or down for 0.5 s although a walk has been commanded for 1 s, command 0.35 m/s for 0.8 s.
# 3. Standing VMC entry after a stop on a slope: the policy may stand with its feet at different heights (15-20 mm),
#    which looked like a lifted leg to feet_down(). Feet that have not moved for 0.5 s are down, whatever their height.
WIDE = 0.15                 # rad
WIDE_RATE = 0.6             # rad/s
WIDE_SIGN = (1.0, -1.0, 1.0, -1.0)      # FL FR RL RR
WATCH_N = 25                # steps of 20 ms the commanded foot heights are kept
STILL_RANGE = 0.004         # m: a commanded foot that stays within this band over WATCH_N steps does not step
RELAX_SLACK, RELAX_T = 0.012, 0.6       # m, s: feet_down() slack grown while waiting for the VMC entry
KICK_CMD = 0.05             # m/s: a walk is commanded above this speed
KICK_AFTER, KICK_TIME = 1.0, 0.8        # s
KICK_SPEED = 0.35           # m/s
# 4. Rear foot lift (user request 2026-12-24; sim_panel only so far, not in the firmware): the policy lifts the rear feet
#    only ~6 mm and they jam against a 2 cm step. While walking forward the rear foot targets are raised by LIFT_A times
#    the forward speed of the commanded foot (0 in stance, 1 above LIFT_V) and the stride is stretched by LIFT_SX about
#    its slow mean. The servos realise ~15 mm of it on flat ground; 2 cm stairs 0/10 -> 10/10.
LIFT_A = 0.025              # m
LIFT_SX = 1.4
LIFT_V = 0.5                # m/s
LIFT_EMA = 0.6              # share of the new value per 20 ms step
LIFT_MEAN = 0.035           # same for the mean foot position (~0.6 s)
LIFT_VX = 0.05              # m/s: only when walking forward faster than this
LIFT_RATE = 1.0 / 0.3       # 1/s: fade in / out


def wide_step(w: float, active: bool, dt: float) -> float:
    """Shoulder offset one step later: towards WIDE while active, else towards 0."""
    goal = WIDE if active else 0.0
    return min(max(goal, w - WIDE_RATE * dt), w + WIDE_RATE * dt)


class RearLift:
    """Raises the rear feet in their swing (LIFT_*). Always call step(); it fades in and out with 'active'."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.g, self.x, self.mean, self.s = 0.0, None, [0.0, 0.0], [0.0, 0.0]

    def step(self, tgt12, active: bool, dt: float) -> np.ndarray:
        out = np.array(tgt12, float)
        self.g = min(max(1.0 if active else 0.0, self.g - LIFT_RATE * dt), self.g + LIFT_RATE * dt)
        feet = [fk(float(out[3 * i + 1]), float(out[3 * i + 2])) for i in (2, 3)]
        if self.x is None:
            self.x = [f[0] for f in feet]
            self.mean = list(self.x)
        for k, (x, z) in enumerate(feet):
            v = (x - self.x[k]) / dt
            self.x[k] = x
            self.mean[k] += LIFT_MEAN * (x - self.mean[k])
            self.s[k] += LIFT_EMA * (min(max(v / LIFT_V, 0.0), 1.0) - self.s[k])
            if self.g > 0.0:
                i = 6 + 3 * k
                out[i + 1], out[i + 2] = ik(x + self.g * (LIFT_SX - 1.0) * (x - self.mean[k]), z + self.g * LIFT_A * self.s[k])
        return out


class FeetWatch:
    """Range of the commanded foot heights (under the body) over the last WATCH_N steps."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.z = [[0.0] * 4 for _ in range(WATCH_N)]
        self.i, self.n = 0, 0

    def push(self, tgt12):
        self.z[self.i] = [HIP_Z[k] + fk(float(tgt12[3 * k + 1]), float(tgt12[3 * k + 2]))[1] for k in range(4)]
        self.i = (self.i + 1) % WATCH_N
        self.n = min(self.n + 1, WATCH_N)

    def ranges(self):
        """(smallest, largest) range of the 4 feet [m]; None until WATCH_N steps are stored."""
        if self.n < WATCH_N:
            return None
        r = [max(row[k] for row in self.z) - min(row[k] for row in self.z) for k in range(4)]
        return min(r), max(r)


class StallKick:
    def __init__(self):
        self.count = 0
        self.reset()

    def reset(self):
        self.go_t, self.kick_t = 0.0, 0.0

    def step(self, vx: float, vy: float, watch: FeetWatch, ok: bool, dt: float) -> float:
        """Factor for the commanded (vx, vy). ok = upright and not getting up."""
        v = math.hypot(vx, vy)
        self.go_t = self.go_t + dt if v > KICK_CMD else 0.0
        if self.kick_t > 0.0:
            self.kick_t -= dt
        elif ok and self.go_t > KICK_AFTER:
            r = watch.ranges()
            if r is not None and r[0] < STILL_RANGE:
                self.kick_t, self.go_t, self.count = KICK_TIME, 0.0, self.count + 1
        return max(1.0, KICK_SPEED / v) if self.kick_t > 0.0 and v > KICK_CMD else 1.0


def vmc_may_start(tgt12, D: float, watch: FeetWatch, waited: float) -> bool:
    """Standing VMC may take over now: all feet down, or not moving any more. waited = s since ENTER_STILL_S was over."""
    if feet_down(tgt12, D, RELAX_SLACK * min(max(waited / RELAX_T, 0.0), 1.0)):
        return True
    r = watch.ranges()
    return r is not None and r[1] < STILL_RANGE


class StandVmc:
    def __init__(self):
        self.q_sh = np.zeros(4)
        self.x0 = np.zeros(4)
        self.z0 = np.zeros(4)
        self.lev_x = np.zeros(4)
        self.lev_y = np.array(FOOT_Y)
        self.integ = np.zeros(4)
        self.wf = np.zeros(3)
        self.gf = np.array([0.0, 0.0, -1.0])
        self.dz = np.zeros(4)
        self.share, self.warp = np.full(4, 0.25), 0.0

    def start(self, tgt12: np.ndarray, g: np.ndarray | None = None):
        """Take over from the current servo targets: keep the feet where they are commanded now."""
        for i in range(4):
            self.q_sh[i] = tgt12[3 * i]
            x, z = fk(float(tgt12[3 * i + 1]), float(tgt12[3 * i + 2]))
            self.x0[i], self.z0[i] = x, z
            self.lev_x[i] = HIP_X[i] + x
        self.integ[:] = 0.0
        self.wf[:] = 0.0
        self.gf = np.array([0.0, 0.0, -1.0]) if g is None else np.asarray(g, float).copy()
        self.dz[:] = 0.0
        self.share[:], self.warp = 0.25, 0.0

    def feel(self, tgt12, q12, dt: float):
        """Servo feedback: load share of each foot; moves the warp until all four carry load. tgt12 = what the servos
        were told ~one bus delay ago, q12 = angles read back."""
        f = np.array([max(leg_load(float(tgt12[3 * i + 1]), float(tgt12[3 * i + 2]), float(q12[3 * i + 1]), float(q12[3 * i + 2])), 0.0)
                      for i in range(4)])
        s = f.sum()
        if s < 1e-3:                        # nothing carries load: lifted off the ground, do not reach out
            return
        self.share += dt / (LOAD_TAU + dt) * (f / s - self.share)
        e = float(np.dot(WARP, self.share))
        if abs(e) > WARP_DEAD:              # heavier diagonal up (shorter legs), lighter one down
            k = WARP_FAST if self.share.min() < WARP_AIR else WARP_K
            self.warp = min(max(self.warp + k * (e - math.copysign(WARP_DEAD, e)) * dt, -WARP_MAX), WARP_MAX)

    def step(self, g: np.ndarray, w: np.ndarray, dt: float) -> np.ndarray:
        """One control step -> 12 joint targets."""
        self.wf += dt / (GYRO_TAU + dt) * (np.asarray(w, float) - self.wf)
        self.gf += dt / (GRAV_TAU + dt) * (np.asarray(g, float) - self.gf)
        gx, gy, gz = (float(v) for v in self.gf)
        wx, wy, wz = self.wf
        dgx = -(wy * gz - wz * gy)
        dgy = -(wz * gx - wx * gz)
        e = -(gx * self.lev_x + gy * self.lev_y)
        de = -(dgx * self.lev_x + dgy * self.lev_y)
        self.integ = np.clip(self.integ + KI * e * dt, -Z_MAX, Z_MAX)
        self.integ -= self.integ.mean()
        dz = self.integ + KP * e + KD * de
        dz = np.clip(dz - dz.mean() + self.warp * np.array(WARP), -Z_MAX, Z_MAX)
        self.dz = dz
        out = np.zeros(12)
        for i in range(4):
            qh, qk = ik(self.x0[i], self.z0[i] + dz[i])
            out[3 * i] = self.q_sh[i]
            out[3 * i + 1] = min(max(qh, HIP_LO), HIP_HI)
            out[3 * i + 2] = min(max(qk, KNEE_LO), KNEE_HI)
        return out


if __name__ == "__main__":      # self-check: IK inverts FK over the standing workspace
    worst = 0.0
    for qh in np.linspace(-0.6, 0.6, 13):
        for qk in np.linspace(-0.8, 1.2, 11):
            x, z = fk(qh, qk)
            h, k = ik(x, z)
            worst = max(worst, abs(h - qh), abs(k - qk))
    x, z = fk(0.0, 0.0)
    print(f"stand foot (x, z) = ({x:.4f}, {z:.4f}) m, leg {math.hypot(x, z):.4f} m; IK max error {worst:.2e} rad")
