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
KP = 0.35         # immediate share of the levelling move (calm regime)
KI = 3.2          # 1/s: integral time constant ~0.31 s
KD = 0.035        # s: damping from the gyro (calm regime)
KP_BOOST = 0.75   # extra proportional gain during high-tilt / high-rate impulses
KD_BOOST = 0.085  # extra derivative damping during impulses
GRAV_TAU = 0.07   # s: low-pass on gravity for calm regime (keeps resting noise off servos)
GYRO_TAU = 0.045  # s: gyro low-pass for calm regime
GRAV_FAST = 0.015 # s: fast gravity filter for impulse response
GYRO_FAST = 0.012 # s: fast gyro filter for impulse response
Z_MAX = 0.048     # m: max leg-length change per leg (levels compound 10+10 deg slopes & strong pushes)
CROUCH_MAX = 0.000    # m: kept 0 (unloading stance feet during impulses lowers restoring ground force)
DX_KP = -0.15         # m per unit g_x: sagittal counter-torque on nose-up pitch impulses
DX_KD = -0.035        # m*s: sagittal velocity damping on pitch impulses
DX_MAX = 0.032        # m: max sagittal foot compliance
KNEE_LO, KNEE_HI = -1.10, 1.50
HIP_LO, HIP_HI = -2.20, 2.20
# hand-over with the walking policy
ENTER_STILL_S = 0.35    # s of zero command and upright before VMC may take over (avoids crouching idle drift)
ENTER_TILT = 0.30       # |g_xy| (~17.5 deg) max to take over (the policy stands up to ~14 deg tilted on a 10 deg slope)
ENTER_RATE = 1.5        # rad/s max roll/pitch rate to take over (on a slope the flat-trained policy keeps stepping)
FEET_SPREAD = 0.012     # m: take over only at a moment all 4 commanded feet are down (heights within this band)
EXIT_TILT = 0.42        # |g_xy| (~25 deg): too far, give it back to the policy (it can step)
EXIT_RATE = 2.0         # rad/s roll/pitch rate: hit hard, give it back
STAND4_MAX_TILT = 0.72  # |g_xy| (~46 deg): in stand4 (no stepping policy), keep fighting pushes up to here


# ---- all four feet on the ground (user request 2026-12-24) ----
# The IMU sees pitch and roll only. On a crest, a step corner or loose blocks the four footholds are not in one plane and
# one foot hangs in the air (the body stands on a diagonal and two helpers). The missing direction is the "warp": one
# diagonal up, the other down. The bus servos report their angle but no load; a loaded leg gives way, so commanded minus
# measured angle -> foot force up to the unknown servo stiffness, which cancels in the share of each leg.
WARP = (1.0, -1.0, -1.0, 1.0)   # FL FR RL RR
WARP_K = 0.016      # m/s per unit of diagonal imbalance (share FL + RR - FR - RL, -1..1)
WARP_FAST = 0.045   # m/s while a foot is in the air
WARP_AIR = 0.06     # a foot with less than this share of the load is in the air
WARP_DEAD = 0.08    # no correction below this imbalance (no hunting on servo dead band / friction)
WARP_MAX = 0.038    # m
WARP_LEAK = 5.0     # s: gentle warp relaxation on balanced flat ground so it never latches permanently
LOAD_TAU = 0.08     # s: low-pass on the load shares
# Close to a straight leg (0.233 m) 1 mm of foot height is several degrees of knee, so sensor noise shook the knee of a
# leg reaching down over an edge (1 deg rms). No leg is stretched beyond this; the whole body comes down instead.
REACH_MAX = 0.212   # m, hip axis to foot centre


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


# ---- 2-axis Pitch + Roll VMC levelling WHILE WALKING (WalkVmc, used for natural trot on slopes/uneven terrain) ----
WV_TAU = 0.14       # s: low-pass on g_x, g_y (filters out 1.6 Hz trot body rock)
WV_KI = 2.4         # 1/s: integral gain for pitch & roll levelling
WV_KP = 0.18        # immediate share
WV_KD = 0.015       # s: gyro damping
WV_ZMAX = 0.032     # m: max leg-length offset per axis (handles >12 deg pitch & roll slopes)
WV_DEAD = 0.020     # |g_x| or |g_y| below ~1.1 deg: zero trim on flat ground
WV_DX_K = 0.05      # m per rad pitch offset: gentle uphill CoM shift without saturating rear leg REACH_MAX on 10 deg climbs
WV_SIGN_P = tuple(x / 0.103 for x in HIP_X)     # ~ +1 front, -1 rear
WV_SIGN_R = tuple(y / 0.100 for y in FOOT_Y)    # ~ +1 left, -1 right


def walk_vmc_targets(tgt12, Dp: float, Dr: float, Dx: float = 0.0):
    """Apply 2-axis (pitch + roll) leg-length offsets and optional sagittal CoM shift via IK delta (shoulders untouched)."""
    out = np.array(tgt12, dtype=float).copy()
    if abs(Dp) < 1e-6 and abs(Dr) < 1e-6 and abs(Dx) < 1e-6:
        return out
    for i in range(4):
        qh, qk = float(out[3 * i + 1]), float(out[3 * i + 2])
        x, z = fk(qh, qk)
        dz_i = min(max(Dp * WV_SIGN_P[i] + Dr * WV_SIGN_R[i], -0.045), 0.045)
        x1 = x + Dx
        z1 = z + dz_i
        # Keep foot within REACH_MAX so knee never straightens to singularity on steep slopes
        r = math.hypot(x1, z1)
        if r > REACH_MAX:
            sc = REACH_MAX / r
            x1, z1 = x1 * sc, z1 * sc
        h0, k0 = ik(x, z)
        h1, k1 = ik(x1, z1)
        out[3 * i + 1] = min(max(qh + math.atan2(math.sin(h1 - h0), math.cos(h1 - h0)), HIP_LO), HIP_HI)
        out[3 * i + 2] = min(max(qk + (k1 - k0), KNEE_LO), KNEE_HI)
    return out


class WalkVmc:
    """2-axis (pitch + roll) VMC posture trim while walking 4-legged; dormant on flat ground, levels body on slopes."""

    def __init__(self):
        self.reset()

    def reset(self, Dp: float = 0.0, Dr: float = 0.0, gx: float = 0.0, gy: float = 0.0):
        self.gxf, self.gyf = float(gx), float(gy)
        self.wxf, self.wyf = 0.0, 0.0
        self.ip, self.ir = float(Dp), float(Dr)
        self.Dp, self.Dr, self.Dx = float(Dp), float(Dr), 0.0

    def step(self, g, w, active: bool, dt: float):
        """-> (Dp, Dr, Dx) [m]"""
        a = dt / (WV_TAU + dt)
        self.gxf += a * (float(g[0]) - self.gxf)
        self.gyf += a * (float(g[1]) - self.gyf)
        aw = dt / (0.06 + dt)
        self.wxf += aw * (float(w[0]) - self.wxf)
        self.wyf += aw * (float(w[1]) - self.wyf)
        if active:
            gx_e = self.gxf - math.copysign(min(abs(self.gxf), WV_DEAD), self.gxf)
            gy_e = self.gyf - math.copysign(min(abs(self.gyf), WV_DEAD), self.gyf)
            ep = -gx_e * 0.103
            er = -gy_e * 0.100
            # gyro damping: dg_x ~ -wy*gz = +wy, dg_y ~ +wx*gz = -wx
            dep = -self.wyf * 0.103
            der = self.wxf * 0.100
            self.ip = min(max(self.ip + WV_KI * ep * dt, -WV_ZMAX), WV_ZMAX)
            self.ir = min(max(self.ir + WV_KI * er * dt, -WV_ZMAX), WV_ZMAX)
            # Gentle leak back to 0 when truly flat
            if abs(self.gxf) < WV_DEAD:
                self.ip *= max(0.0, 1.0 - dt / 1.5)
            if abs(self.gyf) < WV_DEAD:
                self.ir *= max(0.0, 1.0 - dt / 1.5)
            self.Dp = min(max(self.ip + WV_KP * ep + WV_KD * dep, -WV_ZMAX), WV_ZMAX)
            self.Dr = min(max(self.ir + WV_KP * er + WV_KD * der, -WV_ZMAX), WV_ZMAX)
            # Shift CoM slightly uphill: uphill gives g_x < 0 -> ip > 0 -> shift feet slightly BACK (Dx < 0) so torso leans uphill
            self.Dx = min(max(-WV_DX_K * (self.ip / 0.103), -0.022), 0.022)
        else:
            k = max(0.0, 1.0 - dt / WL_LEAK)
            self.ip *= k
            self.ir *= k
            self.Dp *= k
            self.Dr *= k
            self.Dx *= k
        return self.Dp, self.Dr, self.Dx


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
# 5. Turning with the shoulders (user request 2026-12-24; sim_panel only so far): straight walking and standing keep the
#    shoulders locked, a yaw command uses them fully. The policy's own shoulder swing is right in time but too small
#    (0.6 rad/s asked -> 0.36 left / 0.50 right), so it is enlarged about its slow mean by a gain that integrates the
#    yaw-rate error of the gyro.
TURN_WZ = 0.05              # rad/s: a turn is commanded above this
TURN_G0, TURN_GMIN, TURN_GMAX = 1.5, 0.6, 2.5
TURN_KI = 1.5               # 1/s
TURN_TAU = 0.30             # s: low-pass on the gyro (the gait rocks the body)
# 5b. Turning with locked shoulders (user request 2026-12-24, second version): see YawGait.
YAW_T = 0.50                # s: one cycle, two steps
YAW_SWING = 0.42            # share of the cycle a foot is in the air
YAW_LIFT = 0.030            # m
YAW_RAMP = 0.40             # s: moves the body over the feet at the start, and back at the end
YAW_TAU = 0.10              # s: smooths the commands
YAW_K0, YAW_KMIN, YAW_KMAX = 2.0, 0.8, 4.0      # foot speed / (yaw rate x half track width); 2 = square foot print, sliding
YAW_KI = 2.0                # 1/s
YAW_VX = 1.0                # foot speed / forward speed in curves
YAW_UMAX = 0.45             # m/s
YAW_HOME = 0.12             # share per 20 ms step
YAW_XC = -0.025             # m: feet this much further forward while stepping (the centre of mass is not in the middle)
YAW_LIFT_R = 0.030          # m: lift of the rear feet
YAW_NEAR = 0.004            # m: a foot this close to the standing pose does not step again when the turn ends
# 6. Lying down: feet drawn in under the raised knees until the belly carries the robot (servos at ~7 % of their limit).
LIE_X, LIE_Z = -0.060, -0.015           # m: foot centre relative to the hip when lying
LIE_T = 2.2                             # s for the way down, and up
# 7. Natural high-lift long-stride diagonal trot reference (used as base trajectory for walk_natural_v1/v2 residual RL).
TROT_T = 0.62               # s: calm ~1.61 Hz trot cadence
TROT_DUTY = 0.56            # share of cycle each foot is in stance (6% double-support overlap -> silky smooth)
TROT_LIFT = 0.045           # m: high 45 mm cycloidal foot clearance for forward/turn
TROT_LIFT_LAT = 0.034       # m: smooth 34 mm clearance for sideways strafing
TROT_X_OFF = -0.016         # m: slight rear shift under CoM (~5 deg, preserves upright q=0 Spot silhouette)
TROT_RES_SCALE = (0.20, 0.32, 0.36) * 4


def trot_ref(phase: float, vx: float, wz: float, amp: float = 1.0, vy: float = 0.0, diff_wz: float = 0.0) -> np.ndarray:
    """Analytical smooth high-lift diagonal trot reference around q = 0.
    Shoulders stay locked at 0 (90 deg) when standing or walking straight, and swing smoothly for yaw (wz) or sideways (vy).
    Optional diff_wz applies locked-shoulder differential stride steering (+ right legs, - left legs) during straight walk."""
    xn, zn = fk(0.0, 0.0)
    if amp <= 1e-4 or (abs(vx) < 0.015 and abs(vy) < 0.015 and abs(wz) < TURN_WZ):
        return np.zeros(12, dtype=np.float64)
    sw = 1.0 - TROT_DUTY
    if abs(vx) >= 0.015:
        sx = 0.5 * vx * TROT_DUTY * TROT_T * 1.45
        min_sx = 0.030 * min(1.0, abs(vx) / 0.12)
        sx = math.copysign(max(abs(sx), min_sx), vx)
    else:
        sx = 0.0
    sx = float(np.clip(sx, -0.068, 0.068)) * amp
    sh_yaw = float(np.clip(wz * 0.5 * TROT_DUTY * TROT_T * 1.25, -0.24, 0.24)) * amp if abs(wz) >= TURN_WZ else 0.0
    if abs(vy) >= 0.015:
        # Smooth lateral shoulder half-stride (sh > 0 shifts all 4 feet +y left by ~|zn|*sh)
        sy_m = 0.5 * vy * TROT_DUTY * TROT_T * 2.15
        min_sy = 0.012 * min(1.0, abs(vy) / 0.08)
        sy_m = math.copysign(max(abs(sy_m), min_sy), vy)
        sh_lat = float(np.clip(sy_m / max(abs(zn), 0.12), -0.22, 0.22)) * amp
    else:
        sh_lat = 0.0
    pure_lat = abs(vy) >= 0.015 and abs(vx) < 0.015 and abs(wz) < TURN_WZ
    lift = (TROT_LIFT_LAT if pure_lat else TROT_LIFT) * amp
    x_off = TROT_X_OFF * amp
    dsx = float(np.clip(0.026 * diff_wz, -0.020, 0.020)) * amp if (abs(vx) >= 0.015 and abs(vy) < 0.015 and abs(wz) < TURN_WZ) else 0.0
    out = np.zeros(12, dtype=np.float64)
    for i in range(4):
        p = (phase - (0.0 if i in (0, 3) else 0.5)) % 1.0
        sh_dir = float(np.clip((1.0 if i < 2 else -1.0) * sh_yaw + sh_lat, -0.26, 0.26))
        sx_i = float(np.clip(sx + (dsx if i in (1, 3) else -dsx), -0.072, 0.072))
        if p < sw:
            s = p / sw
            sm = s * s * (3.0 - 2.0 * s)
            dx = -sx_i + 2.0 * sx_i * sm
            up = lift * (math.sin(math.pi * s) ** 1.5)
            sh_i = -sh_dir + 2.0 * sh_dir * sm
        else:
            s = (p - sw) / TROT_DUTY
            dx = sx_i - 2.0 * sx_i * s
            up = 0.0
            sh_i = sh_dir - 2.0 * sh_dir * s
        z_comp = abs(zn) * (1.0 / max(math.cos(sh_i), 0.85) - 1.0)
        qh, qk = ik(xn + dx + x_off, zn + up - z_comp)
        out[3 * i] = sh_i
        out[3 * i + 1] = min(max(qh, HIP_LO), HIP_HI)
        out[3 * i + 2] = min(max(qk, KNEE_LO), KNEE_HI)
    return out


# 8. VMC-stabilized sideways / diagonal trot gait (StrafeGait, used whenever |vy| >= 0.015 in 4-leg mode).
STRAFE_T = 0.44             # s: crisp 2.27 Hz lateral trot cadence
STRAFE_DUTY = 0.58          # share of cycle in stance (keeps body flat with minimal pitch/roll rock)
STRAFE_LIFT = 0.032         # m: clean 32 mm cycloidal lateral foot clearance
STRAFE_KLAT = 3.8           # lateral foot-speed gain (compensates rubber-floor lateral slip)
STRAFE_XOFF = -0.014        # m: slight rearward foot trim under CoM
STRAFE_SX_COMP = 0.010      # m: small forward stroke countering natural rear-facet backward creep during pure strafe


class StrafeGait:
    """VMC-stabilized sideways / diagonal trot around the canonical q = 0 standing pose.
    Maintains standing body height via 1/cos(sh) compensation, keeps pitch & roll level via VMC PD+I, and holds
    heading straight via closed-loop yaw PI while stepping left or right."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.phase = 0.0
        self.amp = 0.0
        self.yaw_i = 0.0
        self.ip = 0.0
        self.ir = 0.0

    def step(self, vx: float, vy: float, wz: float, yaw_err: float, g, w, dt: float) -> np.ndarray:
        """-> 12 joint targets [rad]. yaw_err = heading_ref - yaw [rad] when wz == 0."""
        xn, zn = fk(0.0, 0.0)
        moving = abs(vy) >= 0.015 or abs(vx) >= 0.015 or abs(wz) >= TURN_WZ
        self.amp = min(1.0, self.amp + dt / 0.28) if moving else max(0.0, self.amp - dt / 0.28)
        if self.amp > 0.01:
            self.phase = (self.phase + dt / STRAFE_T) % 1.0
        if abs(wz) < TURN_WZ:
            self.yaw_i = min(max(self.yaw_i + 1.8 * yaw_err * dt, -0.35), 0.35)
            wz_u = float(np.clip(2.4 * yaw_err + self.yaw_i - 0.15 * float(w[2]), -0.60, 0.60))
        else:
            self.yaw_i *= max(0.0, 1.0 - dt / 0.25)
            wz_u = float(np.clip(wz, -0.80, 0.80))

        # Pitch & roll VMC levelling (handles flat ground AND slopes while strafing)
        self.ip = min(max(self.ip - 0.18 * float(g[0]) * dt, -0.024), 0.024)
        self.ir = min(max(self.ir - 0.18 * float(g[1]) * dt, -0.024), 0.024)
        dz_p = float(np.clip(self.ip - 0.09 * float(g[0]) - 0.020 * float(w[1]), -0.032, 0.032))
        dz_r = float(np.clip(self.ir - 0.09 * float(g[1]) + 0.020 * float(w[0]), -0.032, 0.032))

        sw = 1.0 - STRAFE_DUTY
        sh_lat = float(np.clip(0.5 * vy * STRAFE_DUTY * STRAFE_T * STRAFE_KLAT / max(abs(zn), 0.12), -0.26, 0.26)) * self.amp
        sh_yaw = float(np.clip(wz_u * 0.5 * STRAFE_DUTY * STRAFE_T * 1.8, -0.18, 0.18)) * self.amp
        sx_cmd = 0.5 * vx * STRAFE_DUTY * STRAFE_T * 1.45 if abs(vx) >= 0.015 else 0.0
        sx_trim = STRAFE_SX_COMP * min(1.0, abs(vy) / 0.16) if abs(vx) < 0.015 else 0.0
        sx = float(np.clip(sx_cmd + sx_trim, -0.055, 0.055)) * self.amp
        lift = STRAFE_LIFT * self.amp
        x_off = STRAFE_XOFF * self.amp

        out = np.zeros(12, dtype=np.float64)
        for i in range(4):
            ph_i = (self.phase - (0.0 if i in (0, 3) else 0.5)) % 1.0
            sh_d = float(np.clip((1.0 if i < 2 else -1.0) * sh_yaw + sh_lat, -0.30, 0.30))
            if ph_i < sw:
                s = ph_i / sw
                sm = s * s * (3.0 - 2.0 * s)
                dx = -sx + 2.0 * sx * sm
                up = lift * (math.sin(math.pi * s) ** 1.5)
                sh_i = -sh_d + 2.0 * sh_d * sm
            else:
                s = (ph_i - sw) / STRAFE_DUTY
                dx = sx - 2.0 * sx * s
                up = 0.0
                sh_i = sh_d - 2.0 * sh_d * s
            z_comp = abs(zn) * (1.0 / max(math.cos(sh_i), 0.85) - 1.0)
            dz_vmc = dz_p * (1.0 if i < 2 else -1.0) + dz_r * (1.0 if i in (0, 2) else -1.0)
            x1 = xn + dx + x_off
            z1 = zn + up - z_comp + dz_vmc
            r = math.hypot(x1, z1)
            if r > REACH_MAX:
                sc = REACH_MAX / r
                x1, z1 = x1 * sc, z1 * sc
            qh, qk = ik(x1, z1)
            out[3 * i] = sh_i
            out[3 * i + 1] = min(max(qh, HIP_LO), HIP_HI)
            out[3 * i + 2] = min(max(qk, KNEE_LO), KNEE_HI)
        return out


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


class TurnShoulder:
    """Shoulder swing of the policy enlarged while turning (TURN_*)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.gain, self.wf, self.mean = TURN_G0, 0.0, [0.0] * 4

    def step(self, tgt12, wz_cmd: float, wz: float, active: bool, dt: float) -> np.ndarray:
        if not active or abs(wz_cmd) < TURN_WZ:
            self.reset()
            return tgt12
        out = np.array(tgt12, float)
        self.wf += dt / (TURN_TAU + dt) * (wz - self.wf)
        err = 1.0 - self.wf * math.copysign(1.0, wz_cmd) / max(abs(wz_cmd), 0.2)
        self.gain = min(max(self.gain + TURN_KI * min(max(err, -1.0), 1.0) * dt, TURN_GMIN), TURN_GMAX)
        for i in range(4):
            sh = out[3 * i]
            self.mean[i] += LIFT_MEAN * (sh - self.mean[i])
            out[3 * i] = self.mean[i] + self.gain * (sh - self.mean[i])
        return out


class YawGait:
    """Turning with locked shoulders (YAW_*): a trot out of the standing pose, on top of StandVmc. Diagonal legs work in
    pairs. Turning left, FL and RR are lifted, tucked and set down closer to the middle of the body while FR and RL push
    outwards on the ground; then the pairs swap. A forward speed can be added (curves)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.on, self.ph, self.amp = False, 0.0, 0.0
        self.vx, self.wz, self.kw, self.wf = 0.0, 0.0, YAW_K0, 0.0
        self.x = np.zeros(4)            # foot offset now
        self.x_sw = np.zeros(4)         # offset at lift-off
        self.sw = [False] * 4

    def step(self, vx: float, wz: float, gyro_z: float, vmc: StandVmc, dt: float):
        """-> (dx, up) for StandVmc.step. Commands of 0 let it finish the step and end in the standing pose (on = False)."""
        go = abs(wz) >= TURN_WZ or abs(vx) > 0.02
        if not self.on:
            if not go:
                return None, None
            self.reset()
            self.on, self.ph = True, 0.0 if wz >= 0.0 else 0.5      # first the pair that moves inwards
        a = dt / (YAW_TAU + dt)
        self.vx += a * ((vx if go else 0.0) - self.vx)
        self.wz += a * ((wz if go else 0.0) - self.wz)
        self.wf += dt / (TURN_TAU + dt) * (gyro_z - self.wf)
        if abs(wz) >= TURN_WZ:                  # the feet slip a little: the gyro sets how much more they must move
            err = 1.0 - self.wf * math.copysign(1.0, wz) / max(abs(wz), 0.2)
            self.kw = min(max(self.kw + YAW_KI * min(max(err, -1.0), 1.0) * dt, YAW_KMIN), YAW_KMAX)
        home = not go and not any(self.sw) and np.abs(self.x).max() < YAW_NEAR     # all feet back: shift the body back
        self.amp = max(self.amp - dt / YAW_RAMP, 0.0) if home else min(self.amp + dt / YAW_RAMP, 1.0)
        self.ph = (self.ph + dt / YAW_T) % 1.0
        up = np.zeros(4)
        xn, zn = fk(0.0, 0.0)
        for i in range(4):
            p = (self.ph - (0.0 if i in (0, 3) else 0.5)) % 1.0
            u = -self.vx * YAW_VX + self.kw * self.wz * FOOT_Y[i]            # foot speed under the body while it stands
            u = min(max(u, -YAW_UMAX), YAW_UMAX) if go else 0.0
            if p < YAW_SWING and (self.sw[i] or (p < 0.1 if go else (p < 0.1 and abs(self.x[i]) >= YAW_NEAR))):
                if not self.sw[i]:
                    self.sw[i], self.x_sw[i] = True, self.x[i]
                s = p / YAW_SWING
                k = s * s * (3.0 - 2.0 * s)
                self.x[i] = self.x_sw[i] + (-0.5 * u * (1.0 - YAW_SWING) * YAW_T - self.x_sw[i]) * k
                up[i] = (YAW_LIFT if i < 2 else YAW_LIFT_R) * math.sin(math.pi * s) ** 2
                vmc.x0[i] += YAW_HOME * (xn - vmc.x0[i])            # every step ends closer to the standing pose
                vmc.z0[i] += YAW_HOME * (zn - vmc.z0[i])
                vmc.lev_x[i] = HIP_X[i] + vmc.x0[i]
            else:
                self.sw[i] = False
                self.x[i] += u * dt
        if home and self.amp <= 0.0:
            self.on = False
            vmc.x0 += self.x                    # nothing jumps: what is left stays in the standing pose
            self.x[:] = 0.0
        return self.x + YAW_XC * self.amp, up


def lie_targets(k: float) -> np.ndarray:
    """Joint targets between standing (k = 0) and lying on the belly (k = 1)."""
    k = min(max(k, 0.0), 1.0)
    k = k * k * (3.0 - 2.0 * k)
    x0, z0 = fk(0.0, 0.0)
    qh, qk = ik(x0 + (LIE_X - x0) * k, z0 + (LIE_Z - z0) * k)
    return np.array([0.0, qh, qk] * 4)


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
        self.wf_fast = np.zeros(3)
        self.gf_fast = np.array([0.0, 0.0, -1.0])
        self.dz = np.zeros(4)
        self.crouch = 0.0
        self.dx_com = 0.0
        self.share, self.warp = np.full(4, 0.25), 0.0

    def start(self, tgt12: np.ndarray, g: np.ndarray | None = None):
        """Take over from the current servo targets: keep the feet where they are commanded now."""
        for i in range(4):
            self.q_sh[i] = tgt12[3 * i]
            x, z = fk(float(tgt12[3 * i + 1]), float(tgt12[3 * i + 2]))
            self.x0[i], self.z0[i] = x, z
            self.lev_x[i] = HIP_X[i] + x
        z_mean = float(self.z0.mean())
        self.integ[:] = np.clip(self.z0 - z_mean, -Z_MAX * 0.9, Z_MAX * 0.9)
        self.integ -= self.integ.mean()
        self.z0[:] = z_mean
        self.wf[:] = 0.0
        self.wf_fast[:] = 0.0
        g0 = np.array([0.0, 0.0, -1.0]) if g is None else np.asarray(g, float).copy()
        self.gf = g0.copy()
        self.gf_fast = g0.copy()
        self.dz[:] = self.integ
        self.crouch = 0.0
        self.dx_com = 0.0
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
            ex = e - math.copysign(WARP_DEAD, e)
            self.warp = min(max(self.warp + k * ex * dt, -WARP_MAX), WARP_MAX)
        elif self.share.min() > 0.16 and abs(self.warp) > 1e-4:
            # Gently relax warp when all 4 feet carry balanced load (prevents stale latch after leaving obstacles)
            self.warp *= max(0.0, 1.0 - dt / WARP_LEAK)

    def home(self, dt: float, tau_sh: float = 0.16, tau_pos: float = 0.35):
        """Smoothly relax shoulders to 0 (90 deg vertical) and feet toward canonical q = 0 standing pose."""
        xn, zn = fk(0.0, 0.0)
        a_sh = dt / (tau_sh + dt)
        a_pos = dt / (tau_pos + dt)
        self.q_sh += a_sh * (0.0 - self.q_sh)
        self.x0 += a_pos * (xn - self.x0)
        self.z0 += a_pos * (zn - self.z0)
        self.lev_x[:] = np.asarray(HIP_X) + self.x0

    def step(self, g: np.ndarray, w: np.ndarray, dt: float, dx=None, up=None, home: bool = False) -> np.ndarray:
        """One control step -> 12 joint targets. dx, up [m]: foot offsets forward / upward of a stepping gait (YawGait)."""
        g_arr = np.asarray(g, float)
        w_arr = np.asarray(w, float)
        self.wf += dt / (GYRO_TAU + dt) * (w_arr - self.wf)
        self.gf += dt / (GRAV_TAU + dt) * (g_arr - self.gf)
        self.wf_fast += dt / (GYRO_FAST + dt) * (w_arr - self.wf_fast)
        self.gf_fast += dt / (GRAV_FAST + dt) * (g_arr - self.gf_fast)

        # Dual-regime urgency: 0 at rest (noise-free), ramps to 1 during impulses / large tilt
        tilt_f = math.hypot(float(self.gf_fast[0]), float(self.gf_fast[1]))
        rate_f = math.hypot(float(self.wf_fast[0]), float(self.wf_fast[1]))
        u_t = min(max((tilt_f - 0.055) / 0.13, 0.0), 1.0)
        u_w = min(max((rate_f - 0.32) / 0.95, 0.0), 1.0)
        urg = max(u_t, u_w)

        if home and dx is None and up is None and urg < 0.25:
            # Relax toward canonical pose only when calm so homing never fights active push recovery
            self.home(dt, tau_sh=0.14, tau_pos=0.35 + 1.2 * urg)

        # Blend smooth and fast IMU paths according to disturbance urgency
        g_use = self.gf + urg * (self.gf_fast - self.gf)
        w_use = self.wf + urg * (self.wf_fast - self.wf)
        gx, gy, gz = (float(v) for v in g_use)
        wx, wy, wz = (float(v) for v in w_use)
        dgx = -(wy * gz - wz * gy)
        dgy = -(wz * gx - wx * gz)
        e = -(gx * self.lev_x + gy * self.lev_y)
        de = -(dgx * self.lev_x + dgy * self.lev_y)

        # Anti-windup integral: integrate smoothly on slopes, freeze during sharp impulses to prevent rebound overshoot
        ki_eff = KI * max(0.15, 1.0 - 0.85 * urg)
        self.integ = np.clip(self.integ + ki_eff * e * dt, -Z_MAX * 0.9, Z_MAX * 0.9)
        self.integ -= self.integ.mean()

        kp_eff = KP + KP_BOOST * urg
        kd_eff = KD + KD_BOOST * urg
        dz = self.integ + kp_eff * e + kd_eff * de
        dz = np.clip(dz - dz.mean() + self.warp * np.array(WARP), -Z_MAX, Z_MAX)

        # Dynamic anti-tip crouch: lower CoM on strong disturbances (raises feet in hip frame -> widens stability cone)
        crouch_tgt = CROUCH_MAX * min(1.0, max(0.0, (urg - 0.10) / 0.70))
        tau_c = 0.035 if crouch_tgt > self.crouch else 0.35
        self.crouch += dt / (tau_c + dt) * (crouch_tgt - self.crouch)

        # Sagittal CoM compliance: counter nose-up (backward) pitch impulses without weakening forward brace
        dx_raw = urg * (DX_KP * gx + DX_KD * dgx)
        dx_tgt = float(np.clip(dx_raw if gx < 0.0 else 0.35 * dx_raw, -DX_MAX, DX_MAX))
        tau_x = 0.025 if abs(dx_tgt) > abs(self.dx_com) else 0.25
        self.dx_com += dt / (tau_x + dt) * (dx_tgt - self.dx_com)

        xf = (self.x0 + self.dx_com) if dx is None else (self.x0 + dx)
        low = [-math.sqrt(max(REACH_MAX ** 2 - float(x) ** 2, 1e-4)) for x in xf]
        dz_tot = dz + self.crouch
        dz_tot = dz_tot + max(0.0, max(low[i] - (self.z0[i] + dz_tot[i]) for i in range(4)))
        # Never fold feet above belly height
        dz_tot = np.minimum(dz_tot, np.array([-0.085 - self.z0[i] for i in range(4)]))
        self.dz = dz_tot
        out = np.zeros(12)
        for i in range(4):
            qh, qk = ik(xf[i], self.z0[i] + dz_tot[i] + (0.0 if up is None else up[i]))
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
