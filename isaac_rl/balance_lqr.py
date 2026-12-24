"""Time-varying LQR around the scripted stand-up, from a MuJoCo linearisation of the hind-leg balance.

Sagittal, left = right. Reduced state at control step k (rear feet planted, front legs in the air):
    x = [theta, theta_dot, q(4), qd(4), du_{k-1}(4), du_{k-2}(4)]      joints = rear hip, rear knee, front hip, front knee
    du = servo target - feed-forward target of the equilibrium
The 24 ms command lag makes the two previous targets part of the state. For every time on the reference an
equilibrium (pitch with the COM over the rear feet, servo targets that hold it against gravity) is solved, the dynamics
are linearised by finite differences and a discrete Riccati equation gives K:   target = ff - K (x - x_eq)

    python isaac_rl/balance_lqr.py            # build isaac_rl/runs/balance_lqr/lqr.npz and test it
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np

import balance_opt as bo
import biped_ref

ROOT = bo.ROOT
OUT = os.path.join(ROOT, "isaac_rl", "runs", "balance_lqr")
JOINTS = ((7, 10), (8, 11), (1, 4), (2, 5))     # rear hip, rear knee, front hip, front knee (left, right)
NX, NU = 18, 4
LAG = 12                                        # physics steps of command lag used for the design (24 ms)
H = 1e-3


class Plant:
    def __init__(self):
        bo._init()
        self.mj, self.m, self.d = bo._W["mujoco"], bo._W["m"], bo._W["d"]
        self.m.body_mass[:], self.m.body_inertia[:] = bo._W["mass"], bo._W["inertia"]
        self.m.body_ipos[:], self.m.geom_friction[:] = bo._W["ipos"], bo._W["friction"]
        self.feet = [self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_GEOM, f"col_{n}_foot") for n in ("rl", "rr")]
        self.depth = 0.0008                      # static foot penetration of the soft contact

    def q_full(self, t: float, q4: np.ndarray) -> np.ndarray:
        q = biped_ref.ref_state(t)[0].astype(np.float64)
        for (a, b), v in zip(JOINTS, q4):
            q[a] = q[b] = v
        return q

    def ref4(self, t: float) -> np.ndarray:
        q = biped_ref.ref_state(t)[0]
        return np.array([q[a] for a, _ in JOINTS], dtype=np.float64)

    def base_pos(self, theta: float, q: np.ndarray) -> np.ndarray:
        """Base position that puts the middle of the rear feet at x = 0, resting on the floor."""
        d = self.d
        d.qpos[:3] = 0.0
        d.qpos[3:7] = [math.cos(theta / 2), 0.0, -math.sin(theta / 2), 0.0]
        d.qpos[7:19] = q
        self.mj.mj_kinematics(self.m, d)
        f = d.geom_xpos[self.feet].mean(axis=0)
        return np.array([-f[0], 0.0, 0.016 - self.depth - f[2]])

    def set_state(self, theta, thetad, q, qd):
        d = self.d
        self.mj.mj_resetData(self.m, d)
        p0 = self.base_pos(theta, q)
        p1 = self.base_pos(theta + H * thetad, q + H * qd)
        d.qpos[:3] = p0
        d.qpos[3:7] = [math.cos(theta / 2), 0.0, -math.sin(theta / 2), 0.0]
        d.qpos[7:19] = q
        d.qvel[:3] = (p1 - p0) / H
        d.qvel[3:6] = [0.0, -thetad, 0.0]
        d.qvel[6:18] = qd

    def physics(self, target: np.ndarray):
        d = self.d
        v = np.clip(d.qvel[6:18], -bo.NOLOAD, bo.NOLOAD)
        eff = bo.KP * (target - d.qpos[7:19]) - bo.KD * v
        d.ctrl[:] = np.clip(eff, np.maximum(bo.TAU * (-1.0 - v / bo.NOLOAD), -bo.TAU),
                            np.minimum(bo.TAU * (1.0 - v / bo.NOLOAD), bo.TAU))
        self.mj.mj_step(self.m, d)

    def read(self, t: float):
        d = self.d
        mat = np.zeros(9)
        self.mj.mju_quat2Mat(mat, d.qpos[3:7])
        q = d.qpos[7:19]
        qd = d.qvel[6:18]
        return (math.atan2(mat[6], mat[8]), -d.qvel[4], np.array([(q[a] + q[b]) / 2 for a, b in JOINTS]),
                np.array([(qd[a] + qd[b]) / 2 for a, b in JOINTS]))

    def control_step(self, t: float, x: np.ndarray, u: np.ndarray, ff: np.ndarray) -> np.ndarray:
        """One 20 ms step of the reduced system. u = new du, ff = feed-forward joint targets (4)."""
        theta, thetad, q4, qd4 = x[0], x[1], x[2:6], x[6:10]
        u1, u2 = x[10:14], x[14:18]
        qd = np.zeros(12)
        for (a, b), v in zip(JOINTS, qd4):
            qd[a] = qd[b] = v
        self.set_state(theta, thetad, self.q_full(t, q4), qd)
        hist = [u2, u1, u]                                    # targets issued at k-2, k-1, k
        for i in range(bo.DEC):
            age = (i - LAG) // bo.DEC                         # -2, -1: which command is in force
            self.physics(self.q_full(t, ff + hist[age + 2]))
        theta2, thetad2, q2, qd2 = self.read(t)
        return np.concatenate([[theta2, thetad2], q2, qd2, u, u1])

    def com_pitch(self, t: float) -> float:
        """Pitch at which the whole-body COM is straight above the rear feet, joints on the reference."""
        q = biped_ref.ref_state(t)[0].astype(np.float64)
        lo, hi = -0.5, 2.2
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            self.d.qpos[:3] = self.base_pos(mid, q)
            self.d.qpos[3:7] = [math.cos(mid / 2), 0.0, -math.sin(mid / 2), 0.0]
            self.mj.mj_kinematics(self.m, self.d)
            self.mj.mj_comPos(self.m, self.d)
            if self.d.subtree_com[1][0] > 0.0:      # COM ahead of the feet -> pitch further up
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def equilibrium(self, t: float):
        """-> (theta_eq, q_eq(4), ff target(4)) : joints at the reference, COM over the feet, gravity held."""
        theta = self.com_pitch(t)
        q4 = self.ref4(t)

        def resid(z):
            th, off = z[0], z[1:5]
            x = np.concatenate([[th, 0.0], q4, np.zeros(4), np.zeros(8)])
            y = self.control_step(t, x, np.zeros(4), q4 + off)
            return np.concatenate([[y[1]], y[6:10]])

        z = np.concatenate([[theta], np.zeros(4)])
        for _ in range(12):
            r = resid(z)
            J = np.zeros((5, 5))
            for j in range(5):
                dz = np.zeros(5)
                dz[j] = 1e-4
                J[:, j] = (resid(z + dz) - resid(z - dz)) / 2e-4
            step = np.linalg.lstsq(J, -r, rcond=1e-6)[0]
            z = z + np.clip(step, -0.1, 0.1)
            if np.abs(r).max() < 1e-5:
                break
        return float(z[0]), q4, q4 + z[1:5], float(np.abs(resid(z)).max())

    def linearise(self, t: float, theta: float, q4: np.ndarray, ff: np.ndarray):
        x0 = np.concatenate([[theta, 0.0], q4, np.zeros(4), np.zeros(8)])
        eps = 2e-4
        A, B = np.zeros((NX, NX)), np.zeros((NX, NU))
        for j in range(NX):
            e = np.zeros(NX)
            e[j] = eps
            A[:, j] = (self.control_step(t, x0 + e, np.zeros(4), ff) - self.control_step(t, x0 - e, np.zeros(4), ff)) / (2 * eps)
        for j in range(NU):
            e = np.zeros(NU)
            e[j] = eps
            B[:, j] = (self.control_step(t, x0, e, ff) - self.control_step(t, x0, -e, ff)) / (2 * eps)
        return A, B


def dlqr(A, B, Q, R, iters=4000):
    P = Q.copy()
    K = np.zeros((B.shape[1], A.shape[0]))
    for i in range(iters):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        Pn = 0.5 * (Pn + Pn.T)
        if np.abs(Pn - P).max() < 1e-7 * (1.0 + np.abs(P).max()):
            return K, Pn, i
        P = Pn
    return K, P, iters


def weights(r: float = 1.0):
    Q = np.diag([20.0, 0.5] + [1.0] * 4 + [0.01] * 4 + [0.0] * 8)
    return Q, r * np.diag([4.0, 4.0, 2.0, 2.0])


def build(r: float = 1.0, step: float = 0.1, verbose: bool = True):
    plant = Plant()
    times = np.round(np.arange(biped_ref.T_SIT, biped_ref.T_UP + 1e-6, step), 3)
    Q, R = weights(r)
    out = dict(t=[], theta=[], q=[], ff=[], K=[])
    for t in times:
        theta, q4, ff, res = plant.equilibrium(float(t))
        A, B = plant.linearise(float(t), theta, q4, ff)
        K, _, it = dlqr(A, B, Q, R)
        rho = np.abs(np.linalg.eigvals(A - B @ K)).max()
        for k, v in zip(("t", "theta", "q", "ff", "K"), (t, theta, q4, ff, K)):
            out[k].append(v)
        if verbose and (abs(t * 2 - round(t * 2)) < 1e-6):
            print(f"  t={t:4.1f} theta_eq {math.degrees(theta):5.1f} deg | sag comp {np.round(ff - q4, 3)} | residual {res:.1e} "
                  f"| open-loop max |eig| {np.abs(np.linalg.eigvals(A)).max():.3f} closed {rho:.3f} | max|K| {np.abs(K).max():.1f}",
                  flush=True)
    return {k: np.array(v) for k, v in out.items()}


class LqrController:
    """Runtime law. step() returns the 12 servo targets."""

    def __init__(self, table: dict, gain: float = 1.0):
        self.tab, self.gain = table, gain
        self.reset()

    def reset(self):
        self.du1, self.du2 = np.zeros(4), np.zeros(4)

    def _at(self, key, t):
        ts, v = self.tab["t"], self.tab[key]
        t = min(max(t, ts[0]), ts[-1])
        i = min(int(np.searchsorted(ts, t, side="right")), len(ts) - 1)
        a = (t - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-6)
        return v[i - 1] * (1 - a) + v[i] * a

    def step(self, t: float, theta: float, theta_dot: float, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        tgt = biped_ref.ref_state(t)[0].astype(np.float64)
        ts = self.tab["t"]
        t0 = ts[0]
        if t < t0 - 0.4:                   # four feet on the ground: the scripted sit is statically stable
            self.reset()
            return tgt
        ramp = min(max((t - (t0 - 0.4)) / 0.4, 0.0), 1.0)
        th_eq, q_eq, ff = float(self._at("theta", t)), self._at("q", t), self._at("ff", t)
        moving = t0 < t < ts[-1]
        thd_ref = float(self._at("theta", t + 0.05) - self._at("theta", t - 0.05)) / 0.1 if moving else 0.0
        qd_ref = (self._at("q", t + 0.05) - self._at("q", t - 0.05)) / 0.1 if moving else np.zeros(4)
        ql = np.array([(q[a] + q[b]) / 2 for a, b in JOINTS])
        qdl = np.array([(qd[a] + qd[b]) / 2 for a, b in JOINTS])
        x = np.concatenate([[theta - th_eq, theta_dot - thd_ref], ql - q_eq, qdl - qd_ref, self.du1, self.du2])
        du = -self.gain * ramp * (self._at("K", t) @ x)
        du = np.clip(du, -0.6, 0.6)
        self.du2, self.du1 = self.du1, du
        four = ff + du
        base = self._at("q", t)
        for (a, b), v, r in zip(JOINTS, four, base):
            tgt[a] = tgt[b] = tgt[a] + ramp * (v - r) + 0.0
        return tgt.astype(np.float32)


def simulate(table, seed: int, secs: float, level: float, start: float = 0.0, trace: bool = False, gain: float = 1.0,
             push: float = 1.0):
    """Full nonlinear roll-out with noise / model error / pushes. -> (time survived, stats)."""
    mujoco, m, d = bo._W["mujoco"], bo._W["m"], bo._W["d"]
    rng = np.random.default_rng(seed)
    u = lambda a, n=None: rng.uniform(-a, a, n) * level
    base = bo._W["base"]
    scale = 1.0 + u(0.10)
    m.body_mass[:] = bo._W["mass"] * scale
    m.body_inertia[:] = bo._W["inertia"] * scale
    m.body_ipos[:] = bo._W["ipos"]
    m.body_ipos[base] += np.array([u(0.008), u(0.005), u(0.006)])
    m.geom_friction[:, 0] = bo._W["friction"][:, 0] * (1.0 + u(0.35))
    kp, kd, tau = bo.KP * (1.0 + u(0.12)), bo.KD * (1.0 + u(0.2)), bo.TAU * (1.0 + u(0.06))
    lag_steps = int(rng.integers(5, 21)) if level > 0 else 12
    q_bias, th_bias = u(0.02, 12), u(0.012)
    q0, th0, z0, _ = biped_ref.ref_state(start)
    mujoco.mj_resetData(m, d)
    d.qpos[2] = z0 + 0.004
    d.qpos[3:7] = [math.cos(th0 / 2), 0.0, -math.sin(th0 / 2), 0.0]
    d.qpos[7:19] = q0 + u(0.02, 12)
    mujoco.mj_forward(m, d)
    ctrl = LqrController(table, gain)
    tgt = q0.astype(np.float64).copy()
    lag = [tgt.copy() for _ in range(lag_steps)]
    mat = np.zeros(9)
    next_push = start + rng.uniform(2.5, 5.0)
    n = int(secs / bo.STEP)
    zs, ths, spd = [], [], []
    for k in range(n):
        t = start + k * bo.STEP
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        theta = math.atan2(mat[6], mat[8]) + th_bias + rng.normal(0, 0.006) * level
        thd = -d.qvel[4] + rng.normal(0, 0.05) * level
        q_meas = d.qpos[7:19] + q_bias + rng.normal(0, 0.004, 12) * level
        qd_meas = d.qvel[6:18] + rng.normal(0, 0.15, 12) * level
        raw = ctrl.step(t, theta, thd, q_meas, qd_meas)
        tgt = np.clip(np.clip(raw, tgt - bo.VMAX * bo.STEP, tgt + bo.VMAX * bo.STEP), bo.LO, bo.HI)
        if level > 0 and push and t >= next_push:
            d.qvel[0:2] += u(0.06 * push, 2)
            d.qvel[4] += u(0.2 * push)
            next_push += rng.uniform(2.5, 4.5)
        for _ in range(bo.DEC):
            lag.append(tgt)
            target = lag.pop(0)
            v = np.clip(d.qvel[6:18], -bo.NOLOAD, bo.NOLOAD)
            eff = kp * (target - d.qpos[7:19]) - kd * v
            d.ctrl[:] = np.clip(eff, np.maximum(tau * (-1.0 - v / bo.NOLOAD), -tau), np.minimum(tau * (1.0 - v / bo.NOLOAD), tau))
            mujoco.mj_step(m, d)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        th = math.atan2(mat[6], mat[8])
        _, th_ref, z_ref, _ = biped_ref.ref_state(t + bo.STEP)
        dead = abs(th - th_ref) > 0.6 or abs(mat[7]) > 0.5 or d.qpos[2] < 0.10 or not np.isfinite(d.qpos[2])
        dead = dead or (t > biped_ref.T_SIT and bo.body_touches_ground(d))
        if dead:
            return k * bo.STEP, (zs, ths, spd)
        zs.append(float(d.qpos[2]))
        ths.append(math.degrees(th))
        spd.append(math.hypot(d.qvel[0], d.qvel[1]))
        if trace and k % 50 == 49:
            print(f"  t={t + bo.STEP:5.2f} theta {ths[-1]:+6.1f} (ref {math.degrees(th_ref):5.1f}) z {zs[-1]:.3f} (ref {z_ref:.3f}) "
                  f"speed {spd[-1]:.3f} x {d.qpos[0]:+.3f}")
    return secs, (zs, ths, spd)


def save(table, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **table)


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r", type=float, default=1.0, help="control effort weight")
    ap.add_argument("--out", default=os.path.join(OUT, "lqr.npz"))
    args = ap.parse_args()
    table = build(args.r)
    save(table, args.out)
    print("standing only (start 7.0 s):")
    for level in (0.0, 0.5, 1.0):
        res = [simulate(table, i, 8.0, level, start=7.0)[0] for i in range(32)]
        print(f"  x{level}: 8 s survived {np.mean([r >= 8.0 for r in res]) * 100:.0f}% | mean {np.mean(res):.2f} s")
    print("full stand-up from 4 legs, nominal:")
    t, _ = simulate(table, 0, 20.0, 0.0, trace=True)
    print(f"  survived {t:.2f} s")
    for level in (0.5, 1.0):
        res = [simulate(table, i, 20.0, level)[0] for i in range(32)]
        print(f"  x{level}: 20 s survived {np.mean([r >= 20.0 for r in res]) * 100:.0f}% | mean {np.mean(res):.2f} s")


if __name__ == "__main__":
    main()
