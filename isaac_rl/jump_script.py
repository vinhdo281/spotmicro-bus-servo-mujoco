"""Scripted vertical jump (hybrid with the walk policy, like the scripted self-righting).

The walk policy cannot leave the ground on the corrected physics: its joint target may move at most
0.12 rad per 20 ms (6 rad/s), which gives less than 1 cm of clearance. This script steps the target
straight to each pose, so the servos run as fast as they physically can.

Timeline: crouch (0.3 s, rate limited) -> push (target step) -> tuck in the air (target step)
          -> landing pose -> back to stand (rate limited), then the walk policy takes over again.

  python isaac_rl/jump_script.py                 # evaluate the stored jump
  python isaac_rl/jump_script.py --optimize      # search again (CEM, CPU only, a few minutes)
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

T_CROUCH, T_LAND, T_BACK = 0.30, 0.30, 0.30
RATE = 6.0                                      # rad/s for the slow phases
# front hip/knee, rear hip/knee for crouch, push, tuck, land; then push time, tuck time, rear delay
NAMES = ["crouch"] * 4 + ["push"] * 4 + ["tuck"] * 4 + ["land"] * 4 + ["t_push", "t_tuck", "rear_delay"]
LOW = np.array([-0.2, -1.2, -0.2, -1.2] + [-0.7, -0.6, -0.7, -0.6] + [-0.3, -1.2, -0.3, -1.2] + [-0.5, -0.8, -0.5, -0.8]
               + [0.06, 0.04, -0.04])
HIGH = np.array([0.7, 0.4, 0.7, 0.4] + [0.3, 1.4, 0.3, 1.4] + [0.8, 0.4, 0.8, 0.4] + [0.5, 0.6, 0.5, 0.6]
                + [0.20, 0.18, 0.04])
INIT = np.array([0.4, -0.8, 0.4, -0.8, -0.5, 1.0, -0.5, 1.0, 0.4, -0.8, 0.4, -0.8, 0.0, 0.0, 0.0, 0.0,
                 0.14, 0.12, 0.0])

PARAMS = INIT.copy()                            # replaced below by the optimised values

# joint targets the walk policy (runs/walk/model.pt) holds while standing; the jump starts from there
WALK_STAND = np.array([0.0, 0.044, 0.155, 0.0, -0.141, 0.194, 0.0, 0.095, 0.399, 0.0, -0.034, 0.053], np.float32)


def duration(p=None) -> float:
    p = PARAMS if p is None else p
    return T_CROUCH + p[16] + p[17] + T_LAND + T_BACK


def jump_target(t: float, prev: np.ndarray, p=None) -> np.ndarray:
    """12 joint targets at time t (s) since the jump command; prev = previous target (for the rate limit).
    Call once per 20 ms control step."""
    p = PARAMS if p is None else p
    t_push, t_tuck, rear_delay = p[16], p[17], p[18]
    goal = np.zeros(12, np.float32)
    fast = np.zeros(12, bool)
    for leg in range(4):
        rear = leg >= 2
        tl = t - (rear_delay if rear else 0.0)
        j = 2 if rear else 0
        if tl < T_CROUCH:
            h, k, f = p[j], p[j + 1], False
        elif tl < T_CROUCH + t_push:
            h, k, f = p[4 + j], p[5 + j], True
        elif tl < T_CROUCH + t_push + t_tuck:
            h, k, f = p[8 + j], p[9 + j], True
        elif tl < T_CROUCH + t_push + t_tuck + T_LAND:
            h, k, f = p[12 + j], p[13 + j], True
        else:
            h, k, f = 0.0, 0.0, False
        goal[3 * leg + 1], goal[3 * leg + 2] = h, k
        fast[3 * leg:3 * leg + 3] = f
    slow = np.clip(goal, prev - RATE * 0.02, prev + RATE * 0.02)
    return np.where(fast, goal, slow).astype(np.float32)


# ---------------------------------------------------------------- evaluation
_M = {}


def _model():
    if "m" not in _M:
        import balance_opt as bo
        import biped_ref
        m = bo.build_model((0.035, 0.035) if biped_ref.FACET_MM > 0 else (0.0, 0.0))     # facet feet when SPOT_FACET_MM is set
        m.actuator_gainprm[:, :] = 0; m.actuator_gainprm[:, 0] = 1
        m.actuator_biasprm[:, :] = 0; m.actuator_ctrllimited[:] = 0
        _M["m"] = (m, m.body_mass.copy(), m.body_inertia.copy(), m.body_ipos.copy(), m.geom_friction.copy(), bo)
    return _M["m"]


def simulate(p, seed: int, level: float = 1.0):
    """One jump with model error. Returns a dict:
    up      upright at the end
    air     time with nothing at all touching the floor [s]
    rise    highest trunk position above the standing height while airborne [m]
    clear   largest height of the lowest foot while airborne [m]
    tilt    max tilt [deg]
    bad     time with anything other than a foot on the floor [s]
    """
    import mujoco
    m, mass, inr, ipos, fr, bo = _model()
    rng = np.random.default_rng(seed)
    sc = 1 + rng.uniform(-0.1, 0.1) * level
    m.body_mass[:] = mass * sc; m.body_inertia[:] = inr * sc; m.body_ipos[:] = ipos
    m.body_ipos[1] += np.array([0.008, 0.005, 0.006]) * rng.uniform(-1, 1, 3) * level
    m.geom_friction[:, 0] = fr[:, 0] * (1 + rng.uniform(-0.3, 0.3) * level)
    d = mujoco.MjData(m)
    d.qpos[2] = 0.204
    start = WALK_STAND * rng.uniform(0.0, 1.2)              # anywhere between q=0 and the walk stance
    d.qpos[7:19] = start + rng.uniform(-0.03, 0.03, 12) * level
    mujoco.mj_forward(m, d)
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"col_{n}_foot") for n in ("fl", "fr", "rl", "rr")]
    pads = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"sole_{n}") for n in ("rl", "rr")} - {-1}      # facet feet
    radius = m.geom_size[feet[0], 0]
    floor = next(i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE)
    lag_n = int(round(rng.uniform(5, 20))) if level > 0 else 12
    tgt = start.astype(np.float32)
    lag = [tgt.copy() for _ in range(lag_n)]
    mat = np.zeros(9)
    clear = air = tilt = rise = bad = 0.0
    z_stand = None
    for k in range(int((0.8 + duration(p) + 0.8) / 0.02)):
        t = k * 0.02 - 0.8
        if t >= 0:
            if z_stand is None:
                z_stand = float(d.qpos[2])
            tgt = np.clip(jump_target(t, tgt, p), bo.LO, bo.HI).astype(np.float32)
        for _ in range(10):
            lag.append(tgt.copy())
            v = np.clip(d.qvel[6:18], -6.98, 6.98)
            eff = 22.0 * (lag.pop(0) - d.qpos[7:19]) - 0.8 * v
            d.ctrl[:] = np.clip(eff, np.maximum(1.962 * (-1 - v / 6.98), -1.962), np.minimum(1.962 * (1 - v / 6.98), 1.962))
            mujoco.mj_step(m, d)
            if t < 0:
                continue
            touching = nonfoot = False
            for c in range(d.ncon):
                g1, g2 = d.contact[c].geom1, d.contact[c].geom2
                if floor == g1 or floor == g2:
                    touching = True
                    if (g2 if g1 == floor else g1) not in feet and (g2 if g1 == floor else g1) not in pads:
                        nonfoot = True
            if nonfoot:
                bad += 0.002
            if not touching:
                air += 0.002
                rise = max(rise, d.qpos[2] - z_stand)
                clear = max(clear, min(d.geom_xpos[f][2] for f in feet) - radius)
        if t >= 0:
            mujoco.mju_quat2Mat(mat, d.qpos[3:7])
            tilt = max(tilt, math.degrees(math.acos(max(-1.0, min(1.0, mat[8])))))
    mujoco.mju_quat2Mat(mat, d.qpos[3:7])
    return dict(up=bool(mat[8] > 0.9), air=air, rise=rise, clear=clear, tilt=tilt, bad=bad)


def score(p) -> float:
    total = 0.0
    for s in range(6):
        r = simulate(p, 1000 + s)
        if not r["up"]:
            total -= 8.0
            continue
        total += (min(r["rise"], 0.08) * 100 + min(r["clear"], 0.05) * 100 + 20.0 * min(r["air"], 0.2)
                  - 0.1 * max(0.0, r["tilt"] - 10) - 60.0 * min(r["bad"], 0.1))
    return total / 6


def optimize(gens: int, pop: int, workers: int, out: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    mean, std = INIT.copy(), (HIGH - LOW) * 0.2
    best, best_p = score(PARAMS), PARAMS.copy()          # never save anything worse than the stored jump
    with mp.Pool(workers) as pool:
        for g in range(gens):
            cand = np.clip(mean + std * rng.standard_normal((pop, len(mean))), LOW, HIGH)
            cand[0] = best_p
            sc = np.array(pool.map(score, list(cand)))
            elite = cand[np.argsort(sc)[-pop // 8:]]
            mean, std = elite.mean(0), elite.std(0) + (HIGH - LOW) * 0.01
            if sc.max() > best:
                best, best_p = float(sc.max()), cand[sc.argmax()].copy()
            if g % 5 == 4 or g == 0:
                print(f"gen {g + 1:3d}  best {best:.2f}", flush=True)
                np.save(out, best_p)
    np.save(out, best_p)
    return best_p


def report(p):
    for level in (0.0, 1.0, 1.5):
        res = [simulate(p, 5000 + s, level) for s in range(64)]
        ok = [r for r in res if r["up"]] or res
        f = lambda k: np.array([r[k] for r in ok])
        print(f"  randomisation x{level}: upright {sum(r['up'] for r in res)}/64  nothing touching {f('air').mean():.2f} s (min {f('air').min():.2f})  "
              f"trunk rise {f('rise').mean() * 100:.1f} cm  feet clearance {f('clear').mean() * 100:.1f} cm  tilt max {f('tilt').max():.0f} deg  "
              f"non-foot contact in {sum(r['bad'] > 0 for r in res)}/64")


_SAVED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "jump_params.npy")
if os.path.exists(_SAVED):
    PARAMS = np.load(_SAVED)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimize", action="store_true")
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--pop", type=int, default=96)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.optimize:
        PARAMS = optimize(a.gens, a.pop, a.workers, _SAVED, a.seed)
    for name, v in zip(NAMES, np.round(PARAMS, 3)):
        print(name, v, end="; ")
    print()
    report(PARAMS)
