"""Scripted stand-up / sit-down on the hind legs for a robot with rear soles (no feedback, no policy) in MuJoCo.

    python isaac_rl/stand_soles.py                       # evaluation table (stand-up, pushes, sit-down, sole sizes)
    python isaac_rl/stand_soles.py --view --sole 0.03 0.03

The joint targets are biped_ref.KEYS_SOLE played forward (stand up), held, and played backward (sit down).
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time

import numpy as np

import balance_opt as bo
import biped_ref

HOLD = 6.0           # s standing before sitting down again
RAMP_DOWN = 1.0      # time scale of the sit-down (1 = the stand-up played backwards)


def ref_time(t: float, down_at: float | None) -> float:
    if down_at is None or t < down_at:
        return min(t, biped_ref.T_UP)
    return max(biped_ref.T_UP - (t - down_at) / RAMP_DOWN, 0.0)


def simulate(seed: int, level: float, push: float = 0.0, sit_down: bool = False, secs: float | None = None, viewer=None):
    """push: fore-aft velocity kick [m/s] given to the trunk while standing. -> dict(ok, fall_time, torque stats)."""
    mujoco, m, d = bo._W["mujoco"], bo._W["m"], bo._W["d"]
    rng = np.random.default_rng(seed)
    u = lambda a, n=None: rng.uniform(-a, a, n) * level
    base = bo._W["base"]
    scale = 1.0 + u(0.12)
    m.body_mass[:] = bo._W["mass"] * scale
    m.body_inertia[:] = bo._W["inertia"] * scale
    m.body_ipos[:] = bo._W["ipos"]
    m.body_ipos[base] += np.array([u(0.010), u(0.006), u(0.008)])
    m.geom_friction[:, 0] = bo._W["friction"][:, 0] * (1.0 + u(0.4))
    kp, kd, tau = bo.KP * (1.0 + u(0.15)), bo.KD * (1.0 + u(0.2)), bo.TAU * (1.0 + u(0.08))
    lag_steps = int(rng.integers(5, 21)) if level > 0 else 12
    q_bias = u(0.03, 12)

    mujoco.mj_resetData(m, d)
    q0 = biped_ref.ref_state(0.0)[0].astype(np.float64)
    d.qpos[2] = biped_ref.ref_state(0.0)[2] + 0.004
    d.qpos[7:19] = q0 + u(0.02, 12)
    mujoco.mj_forward(m, d)
    tgt, lag = q0.copy(), [q0.copy() for _ in range(lag_steps)]
    mat = np.zeros(9)
    down_at = biped_ref.T_UP + HOLD if sit_down else None
    if secs is None:
        secs = biped_ref.T_UP * (1 + RAMP_DOWN) + HOLD + 2.0 if sit_down else biped_ref.T_UP + 12.0
    push_at = biped_ref.T_UP + 3.0 + rng.uniform(0.0, 1.0)
    pushed = False
    hold_tau, peak_tau, peak_speed = [], 0.0, 0.0
    for k in range(int(secs / bo.STEP)):
        t = k * bo.STEP
        tref = ref_time(t, down_at)
        raw = biped_ref.ref_state(tref)[0] + q_bias          # q_bias: servo zero error
        tgt = np.clip(np.clip(raw, tgt - bo.VMAX * bo.STEP, tgt + bo.VMAX * bo.STEP), bo.LO, bo.HI)
        if push and not pushed and t >= push_at:
            d.qvel[0] += push
            pushed = True
        for _ in range(bo.DEC):
            lag.append(tgt)
            target = lag.pop(0)
            v = np.clip(d.qvel[6:18], -bo.NOLOAD, bo.NOLOAD)
            eff = kp * (target - d.qpos[7:19]) - kd * v
            d.ctrl[:] = np.clip(eff, np.maximum(tau * (-1.0 - v / bo.NOLOAD), -tau), np.minimum(tau * (1.0 - v / bo.NOLOAD), tau))
            mujoco.mj_step(m, d)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        th = math.atan2(mat[6], mat[8])
        _, th_ref, _, _ = biped_ref.ref_state(tref)
        a = np.abs(d.ctrl)
        peak_tau = max(peak_tau, float(a.max()))
        peak_speed = max(peak_speed, float(np.abs(d.qvel[6:18]).max()))
        if biped_ref.T_UP + 1.0 < t < biped_ref.T_UP + 2.5:
            hold_tau.append(a.copy())
        if viewer is not None:
            viewer.sync()
            time.sleep(bo.STEP)
            if not viewer.is_running():
                break
        if (abs(th - th_ref) > 0.6 or abs(mat[7]) > 0.5 or d.qpos[2] < 0.10 or not np.isfinite(d.qpos[2])
                or (tref > biped_ref.T_SIT and bo.body_touches_ground(d))):
            return dict(ok=False, fall=t, hold=None, peak=peak_tau, speed=peak_speed)
    mujoco.mju_quat2Mat(mat, d.qpos[3:7])
    hold = np.mean(hold_tau, axis=0) if hold_tau else None
    return dict(ok=True, fall=secs, hold=hold, peak=peak_tau, speed=peak_speed,
                pitch=math.degrees(math.atan2(mat[6], mat[8])), z=float(d.qpos[2]))


def _job(job):
    seed, level, push, sit = job
    return simulate(seed, level, push, sit)


def rate(pool, level=1.0, push=0.0, sit=False, trials=64):
    res = pool.map(_job, [(20_000 + i, level, push, sit) for i in range(trials)])
    return 100.0 * np.mean([r["ok"] for r in res]), res


def _init(sole):
    biped_ref.use_sole_reference()
    bo._init(tuple(sole))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sole", type=float, nargs=2, default=(0.04, 0.04), metavar=("BACK", "FRONT"), help="rear sole [m]")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--view", action="store_true", help="show one stand-up / sit-down in the MuJoCo viewer")
    args = ap.parse_args()

    if args.view:
        import mujoco.viewer

        _init(args.sole)
        with mujoco.viewer.launch_passive(bo._W["m"], bo._W["d"]) as v:
            while v.is_running():
                simulate(int(time.time()), 0.0, sit_down=True, viewer=v)
        return

    pool = mp.Pool(args.workers, initializer=_init, initargs=(tuple(args.sole),))
    _init(args.sole)
    nom = simulate(0, 0.0)
    names = ["shoulder", "hip", "knee"]
    print(f"sole {args.sole[0]*100:.1f} back / {args.sole[1]*100:.1f} front [cm]  nominal: ok={nom['ok']} pitch={nom.get('pitch', 0):.1f} "
          f"z={nom.get('z', 0):.3f} | peak torque {nom['peak']:.2f} of {bo.TAU} Nm, peak joint speed {nom['speed']:.1f} rad/s")
    if nom["hold"] is not None:
        h = nom["hold"].reshape(4, 3)
        for leg, row in zip(("FL", "FR", "RL", "RR"), h):
            print(f"  holding torque {leg}: " + "  ".join(f"{n} {v:.2f}" for n, v in zip(names, row)) + " Nm")
    for level in (0.0, 0.5, 1.0, 1.5):
        up, _ = rate(pool, level)
        cycle, _ = rate(pool, level, sit=True)
        print(f"randomisation x{level}: stand-up + 12 s hold {up:3.0f}%   stand-up, hold, sit down {cycle:3.0f}%", flush=True)
    for push in (0.1, 0.2, 0.3, -0.1, -0.2, -0.3):
        r, _ = rate(pool, 0.5, push=push)
        print(f"push while standing {push:+.1f} m/s (randomisation x0.5): survived {r:3.0f}%", flush=True)


if __name__ == "__main__":
    main()
