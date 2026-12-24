"""Optimise the hind-leg gait (balance_ctrl.GaitController) with CEM, starting from the standing gains.

    python isaac_rl/balance_walk_opt.py --stand isaac_rl/runs/balance_lin/gains.json --out isaac_rl/runs/walk2_lin
    python isaac_rl/balance_walk_opt.py --eval isaac_rl/runs/walk2_lin/gait.json
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time

import numpy as np

import balance_ctrl as bc
import balance_opt as bo
import biped_ref

SEG3 = slice(3 * bc.N_OUT * bc.N_FEAT, bc.N_PARAM)      # standing-phase gains are tuned together with the gait
T0 = biped_ref.T_UP + 0.2
CMD_SET = ((0.10, 0.0), (0.06, 0.0), (0.15, 0.0), (-0.06, 0.0), (0.08, 0.35), (0.08, -0.35), (0.0, 0.4), (0.0, -0.4))


def schedule(seed: int):
    """(end time, vx, wz) segments of one roll-out: stand, walk A, walk B, stand."""
    a, b = CMD_SET[seed % len(CMD_SET)], CMD_SET[(seed // len(CMD_SET) + seed + 3) % len(CMD_SET)]
    return ((1.0, 0.0, 0.0), (6.0, *a), (10.0, *b), (12.0, 0.0, 0.0))


def rollout(vec: np.ndarray, stand: np.ndarray, seed: int, level: float, trace: bool = False, fixed=None):
    """vec = [gait params, standing-segment gains]. -> (fitness, (time, alive, |v err|, |wz err|, clearance))."""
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
    q_bias, th_bias, roll_bias = u(0.025, 12), u(0.012), u(0.01)

    p = stand.copy()
    p[SEG3] = vec[bc.N_GAIT:]
    ctrl = bc.GaitController(p, bo._W["kin"], vec[: bc.N_GAIT])
    q0 = biped_ref.ref_state(T0)[0]
    th0 = biped_ref.ref_state(T0)[1]
    mujoco.mj_resetData(m, d)
    d.qpos[2] = biped_ref.ref_state(T0)[2] + 0.004
    d.qpos[3:7] = [math.cos(th0 / 2), 0.0, -math.sin(th0 / 2), 0.0]
    d.qpos[7:19] = q0 + u(0.02, 12)
    mujoco.mj_forward(m, d)
    tgt = q0.astype(np.float64).copy()
    lag = [tgt.copy() for _ in range(lag_steps)]
    sched = fixed or schedule(seed)
    secs = sched[-1][0]
    n = int(round(secs / bo.STEP))
    foot = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"col_{x}_foot") for x in ("rl", "rr")]
    foot_prev = d.geom_xpos[foot][:, :2].copy()
    mat = np.zeros(9)
    next_push = rng.uniform(3.0, 5.0)
    quality, alive, seg = 0.0, 0, 0
    ev_sum, ew_sum, clear_sum, n_move = 0.0, 0.0, 0.0, 0
    v_f, w_f = 0.0, 0.0
    for k in range(n):
        t = k * bo.STEP
        while t >= sched[seg][0]:
            seg += 1
        cmd = sched[seg][1:]
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        theta = math.atan2(mat[6], mat[8]) + th_bias + rng.normal(0, 0.008) * level
        roll = math.asin(max(-1.0, min(1.0, mat[7]))) + roll_bias + rng.normal(0, 0.008) * level
        wx, wy, wz = d.qvel[3:6] + rng.normal(0, 0.06, 3) * level
        theta_dot = -wy
        roll_dot = math.cos(theta) * wx - math.sin(theta) * wz
        q_meas = d.qpos[7:19] + q_bias + rng.normal(0, 0.006, 12) * level
        off = ctrl.step(T0 + t, cmd, theta, theta_dot, roll, roll_dot, q_meas)
        raw = biped_ref.ref_state(T0 + t)[0] + off
        tgt = np.clip(np.clip(raw, tgt - bo.VMAX * bo.STEP, tgt + bo.VMAX * bo.STEP), bo.LO, bo.HI)
        if level > 0 and t >= next_push:
            d.qvel[0:2] += u(0.05, 2)
            d.qvel[3:5] += u(0.15, 2)
            next_push += rng.uniform(3.0, 5.0)
        for _ in range(bo.DEC):
            lag.append(tgt)
            target = lag.pop(0)
            v = np.clip(d.qvel[6:18], -bo.NOLOAD, bo.NOLOAD)
            eff = kp * (target - d.qpos[7:19]) - kd * v
            d.ctrl[:] = np.clip(eff, np.maximum(tau * (-1.0 - v / bo.NOLOAD), -tau), np.minimum(tau * (1.0 - v / bo.NOLOAD), tau))
            mujoco.mj_step(m, d)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        th = math.atan2(mat[6], mat[8])
        z = d.qpos[2]
        if abs(th - th0) > 0.5 or abs(mat[7]) > 0.4 or z < 0.24 or not np.isfinite(z):
            break
        if bo.body_touches_ground(d):
            break
        alive += 1
        lx, ly = mat[1], mat[4]
        nrm = math.hypot(lx, ly) + 1e-9
        fx, fy = ly / nrm, -lx / nrm
        vf = d.qvel[0] * fx + d.qvel[1] * fy
        vl = d.qvel[0] * lx / nrm + d.qvel[1] * ly / nrm
        wz_w = mat[6] * d.qvel[3] + mat[7] * d.qvel[4] + mat[8] * d.qvel[5]
        v_f += 0.06 * (vf - v_f)        # ~0.3 s average: speed over a stride, not within a step
        w_f += 0.06 * (wz_w - w_f)
        goal_v, goal_w = ctrl.cmd
        ev, ew = v_f - goal_v, w_f - goal_w
        xy = d.geom_xpos[foot][:, :2].copy()
        h = d.geom_xpos[foot][:, 2] - 0.016
        slip = sum(float(np.sum((xy[i] - foot_prev[i]) ** 2)) / bo.STEP ** 2 for i in range(2) if h[i] < 0.003)
        foot_prev = xy
        r = 0.6 + 1.2 * math.exp(-ev * ev / 0.0025) + 0.6 * math.exp(-ew * ew / 0.03) - 2.0 * min(abs(ev), 0.2)
        r += -0.3 * min(abs(ew), 1.0) - 1.0 * min(vl * vl, 0.2) - 1.5 * min(slip, 0.2) - 2.0 * (th - th0) ** 2 - 2.0 * mat[7] ** 2
        if ctrl.moving:
            lift = [min(max(h[i], 0.0), 0.012) / 0.012 for i in range(2)]
            want = [max(math.sin(ctrl.clock + i * math.pi), 0.0) for i in range(2)]
            clear = sum(lift[i] * want[i] - 0.7 * lift[i] * (want[i] <= 0.0) for i in range(2))
            r += 1.0 * clear
            n_move += 1
            clear_sum += max(h) * 1000
        else:
            r += 0.4 * float((h < 0.004).sum())
        quality += r * bo.STEP
        ev_sum += abs(ev)
        ew_sum += abs(ew)
        if trace and k % 50 == 49:
            print(f"  t={t + bo.STEP:5.2f} cmd ({goal_v:+.2f},{goal_w:+.2f}) v {v_f:+.3f} (est {ctrl.v_est:+.3f}) wz {w_f:+.2f} "
                  f"pitch {math.degrees(th):5.1f} roll {math.degrees(math.asin(mat[7])):+5.1f} z {z:.3f} foot mm {(h * 1000).round(0)}")
    fit = 2.0 * alive * bo.STEP + quality
    a = max(alive, 1)
    return fit, (alive * bo.STEP, alive == n, ev_sum / a, ew_sum / a, clear_sum / max(n_move, 1))


def _eval(job):
    vec, stand, seeds, level = job
    res = [rollout(vec, stand, s, level) for s in seeds]
    fits = [r[0] for r in res]
    st = np.mean([r[1] for r in res], axis=0)
    return float(0.75 * np.mean(fits) + 0.25 * np.min(fits)), [float(x) for x in st]


def report(pool, vec, stand, trials=64):
    for level in (0.0, 0.5, 1.0):
        res = pool.map(_eval, [(vec, stand, [20_000 + i], level) for i in range(trials)])
        st = np.mean([r[1] for r in res], axis=0)
        print(f"  randomisation x{level}: survived 12s {100 * st[1]:.0f}% | speed error {st[2]:.3f} m/s | yaw error {st[3]:.3f} rad/s "
              f"| swing clearance {st[4]:.1f} mm", flush=True)


def load_gait(path):
    with open(path, encoding="utf-8") as fh:
        g = json.load(fh)
    return np.array(g["vec"]), np.array(g["stand"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stand", default=os.path.join(bo.ROOT, "isaac_rl", "runs", "balance_lin", "gains.json"))
    ap.add_argument("--out", default=os.path.join(bo.ROOT, "isaac_rl", "runs", "walk2_lin"))
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--pop", type=int, default=168)
    ap.add_argument("--elite", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--init", default=None)
    ap.add_argument("--eval", default=None)
    args = ap.parse_args()
    pool = mp.Pool(args.workers, initializer=bo._init)
    bo._init()
    if args.eval:
        vec, stand = load_gait(args.eval)
        for name, seg in (("forward 0.10", (0.10, 0.0)), ("turn 0.4", (0.0, 0.4))):
            print(name)
            rollout(vec, stand, 0, 0.0, trace=True, fixed=((1.0, 0.0, 0.0), (8.0, *seg), (10.0, 0.0, 0.0)))
        report(pool, vec, stand)
        return
    stand = bc.load(args.stand).p.ravel().copy()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(2)
    mean = np.concatenate([[v for _, v, _ in bc.GAIT_PARAMS], stand[SEG3]])
    std = np.concatenate([[s for _, _, s in bc.GAIT_PARAMS], np.tile([0.05, 0.05, 0.05, 0.02, 0.02], bc.N_OUT)])
    if args.init:
        mean, stand = load_gait(args.init)
        std = std * 0.5
    floor = 0.12 * std
    t0 = time.time()
    for it in range(args.iters):
        level = min(1.0, 0.15 + it / (0.6 * args.iters))
        seeds = [int(s) for s in rng.integers(0, 2**31, args.seeds)]
        cand = mean + std * rng.standard_normal((args.pop, len(mean)))
        cand[0] = mean
        res = pool.map(_eval, [(c, stand, seeds, level) for c in cand])
        fit = np.array([r[0] for r in res])
        order = np.argsort(fit)[::-1][: args.elite]
        w = np.log(args.elite + 0.5) - np.log(np.arange(1, args.elite + 1))
        w /= w.sum()
        new_mean = w @ cand[order]
        std = np.maximum(np.sqrt(w @ (cand[order] - mean) ** 2), floor)
        mean = new_mean
        if it % 5 == 4 or it == args.iters - 1:
            a, b = res[order[0]][1], res[0][1]
            print(f"it {it + 1:3d} level {level:.2f} | best fit {fit[order[0]]:6.2f} t {a[0]:5.2f} ok {a[1]:.2f} verr {a[2]:.3f} werr {a[3]:.2f} "
                  f"clear {a[4]:4.1f} | mean t {b[0]:5.2f} ok {b[1]:.2f} | freq {mean[0]:.2f} lift {mean[1]:+.2f} stride {mean[3]:+.2f} "
                  f"| {time.time() - t0:5.0f}s", flush=True)
            with open(os.path.join(args.out, "gait.json"), "w", encoding="utf-8") as fh:
                json.dump(dict(vec=mean.round(6).tolist(), stand=stand.round(6).tolist(),
                               constants=bc.constants_from_model(bo._W["m"]), names=[n for n, _, _ in bc.GAIT_PARAMS]), fh)
    print("final evaluation of the mean parameters:")
    report(pool, mean, stand)


if __name__ == "__main__":
    main()
