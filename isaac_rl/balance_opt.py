"""Optimise the balance_ctrl gains with the cross-entropy method on randomised MuJoCo roll-outs (multi-process).

    python isaac_rl/balance_opt.py --iters 150 --out isaac_rl/runs/balance_lin
    python isaac_rl/balance_opt.py --eval isaac_rl/runs/balance_lin/gains.json
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import time

import numpy as np

import balance_ctrl as bc
import biped_ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML = os.path.join(ROOT, "sim", "spotmicro_esp32_mujoco.xml")
STEP, DEC = 0.02, 10
KP, KD, TAU, NOLOAD, VMAX = 22.0, 0.8, 1.962, 6.98, 6.0
LO = np.array([-1.0, -2.25, -1.2] * 4)
HI = np.array([1.0, 2.25, 1.57] * 4)

_W: dict = {}
TERRAIN_HOOK = None     # optional callable(spec) that adds terrain (e.g. a height field) before compiling; evals only


def _compile(spec):
    if TERRAIN_HOOK is not None:
        TERRAIN_HOOK(spec)
    return spec.compile()


def _body(spec, name: str):
    """Look up a body by name across MuJoCo <3.3 (find_body) and >=3.3/4.x (body)."""
    fn = getattr(spec, "find_body", None) or spec.body
    return fn(name)


def build_model(sole=(0.0, 0.0), sole_radius=0.016):
    """MJCF model, optionally with a short flat sole (box, heel back / toe front, metres) on each rear foot. The sole
    is level with the floor in the final standing pose."""
    import mujoco

    if sum(sole) <= 0:
        if TERRAIN_HOOK is not None:
            return _compile(mujoco.MjSpec.from_file(XML))
        return mujoco.MjModel.from_xml_path(XML)
    if biped_ref.FACET_MM > 0:           # flat facet cut into the rear tread (sole sizes are ignored)
        import facet_geom

        spec = mujoco.MjSpec.from_file(XML)
        verts, faces = facet_geom.hull(biped_ref.FACET_MM / 1000.0)
        mesh = spec.add_mesh()
        mesh.name = "facet"
        mesh.uservert = verts.astype(np.float32).flatten()
        mesh.userface = faces.astype(np.int32).flatten()

        # Real deployable black TPU treaded flat-sole boot visual mesh (replaces ugly smooth gray sphere!)
        deploy_stl = os.path.join(ROOT, "sim", "meshes", "rear_foot_deploy_12_12_p5.stl")
        has_deploy_vis = os.path.isfile(deploy_stl)
        if has_deploy_vis:
            vmesh = spec.add_mesh()
            vmesh.name = "rear_foot_deploy"
            vmesh.file = "rear_foot_deploy_12_12_p5.stl"
            for n in ("rl", "rr"):
                knee_stl = f"{n}_lower_leg_knee_dark.stl"
                if os.path.isfile(os.path.join(ROOT, "sim", "meshes", knee_stl)):
                    for ms in spec.meshes:
                        if ms.name == f"{n}_lower_leg_dark":
                            ms.file = knee_stl

        for n in ("rl", "rr"):
            body = _body(spec, f"{n}_lower_leg")
            ball = [g for g in body.geoms if g.name == f"col_{n}_foot"][0]
            ball.contype, ball.conaffinity = 0, 0                   # the sphere stays for the foot position only
            # the shank collision capsule (radius 12 mm) ends at the foot centre; with the bottom of the tread cut away its end
            # would touch the floor first, so pull its foot end back by 25 mm (the real shank sits above the tread)
            shank = [g for g in body.geoms if g.name == f"col_{n}_lower_leg"][0]
            ft = np.array(shank.fromto, dtype=float)
            u = (ft[3:] - ft[:3]) / np.linalg.norm(ft[3:] - ft[:3])
            shank.fromto = list(np.concatenate([ft[:3], ft[3:] - 0.025 * u]))
            # Exact convex collision hull in hidden collision group 3 (group 0 fallback if visual mesh absent)
            body.add_geom(
                name=f"sole_{n}",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="facet",
                mass=0.0,
                pos=list(ball.pos),
                friction=[1.0, 0.01, 0.001],
                group=3 if has_deploy_vis else 0,
                rgba=[0.16, 0.17, 0.19, 0.25] if has_deploy_vis else [0.5, 0.5, 0.5, 1.0],
            )
            if has_deploy_vis:
                body.add_geom(
                    name=f"vis_sole_{n}",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname="rear_foot_deploy",
                    pos=list(ball.pos),
                    contype=0,
                    conaffinity=0,
                    group=1,
                    material="matte_dark",
                )
        return _compile(spec)
    tilt = float(biped_ref.SOLE_TILT)                           # shank angle in the world when standing
    level = np.array([math.cos(tilt), 0.0, math.sin(tilt)])     # "forward and level" in the shank frame
    spec = mujoco.MjSpec.from_file(XML)
    for n in ("rl", "rr"):
        body = _body(spec, f"{n}_lower_leg")
        foot = np.array([g for g in body.geoms if g.name == f"col_{n}_foot"][0].pos)
        up = np.array([-math.sin(tilt), 0.0, math.cos(tilt)])
        center = foot + 0.5 * (sole[1] - sole[0]) * level - up * (sole_radius - 0.005)    # bottom flush with the foot
        body.add_geom(name=f"sole_{n}", type=mujoco.mjtGeom.mjGEOM_BOX, mass=0.0, pos=list(center),
                      size=[0.5 * (sole[0] + sole[1]), 0.5 * biped_ref.SOLE_WIDTH, 0.005],
                      quat=[math.cos(tilt / 2), 0.0, -math.sin(tilt / 2), 0.0], friction=[1.0, 0.01, 0.001])
    return _compile(spec)


def _init(sole=(0.0, 0.0)):
    import mujoco

    if sum(sole) > 0:
        biped_ref.use_sole_reference()
    m = build_model(sole)
    m.actuator_gainprm[:, :] = 0.0
    m.actuator_gainprm[:, 0] = 1.0
    m.actuator_biasprm[:, :] = 0.0
    m.actuator_ctrllimited[:] = 0
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    feet = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"col_{n}_foot") for n in ("fl", "fr", "rl", "rr")}
    feet |= {i for i in (mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"sole_{n}") for n in ("rl", "rr")) if i >= 0}
    ground = {i for i in range(m.ngeom) if m.geom_type[i] in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD)}
    _W.update(ground=ground, allowed=feet | ground, mujoco=mujoco, m=m, d=mujoco.MjData(m), base=base, mass=m.body_mass.copy(), inertia=m.body_inertia.copy(),
              ipos=m.body_ipos.copy(), friction=m.geom_friction.copy(), kin=bc.Kinematics(bc.constants_from_model(m)))


def body_touches_ground(d) -> bool:
    """Anything but a foot on the floor (kneeling on the shanks or sitting on the tail is not standing)."""
    g, allowed = _W["ground"], _W["allowed"]
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        if (a in g and b not in allowed) or (b in g and a not in allowed):
            return True
    return False


def rollout(params: np.ndarray, seed: int, secs: float, level: float, trace: bool = False, start: float = 0.0):
    """One randomised stand-up. level scales noise / model error / pushes (0 = nominal). -> (fitness, stats)."""
    mujoco, m, d = _W["mujoco"], _W["m"], _W["d"]
    rng = np.random.default_rng(seed)
    u = lambda a, n=None: rng.uniform(-a, a, n) * level
    base = _W["base"]
    scale = 1.0 + u(0.12)
    m.body_mass[:] = _W["mass"] * scale
    m.body_inertia[:] = _W["inertia"] * scale
    m.body_ipos[:] = _W["ipos"]
    m.body_ipos[base] += np.array([u(0.010), u(0.006), u(0.008)])
    m.geom_friction[:, 0] = _W["friction"][:, 0] * (1.0 + u(0.4))
    kp, kd, tau = KP * (1.0 + u(0.15)), KD * (1.0 + u(0.2)), TAU * (1.0 + u(0.08))
    lag_steps = int(rng.integers(5, 21)) if level > 0 else 12
    q_bias, th_bias = u(0.03, 12), u(0.015)

    mujoco.mj_resetData(m, d)
    # start anywhere along the reference (stage-wise optimisation); start = 0 is the 4-leg stance
    q0, th0, z0, _ = biped_ref.ref_state(start)
    d.qpos[2] = z0 + 0.004
    d.qpos[3:7] = [math.cos(th0 / 2), 0.0, -math.sin(th0 / 2), 0.0]
    d.qpos[7:19] = q0 + u(0.02, 12)
    mujoco.mj_forward(m, d)
    ctrl = bc.BalanceController(params, _W["kin"])
    tgt = q0.astype(np.float64).copy()
    lag = [tgt.copy() for _ in range(lag_steps)]
    est = tgt.copy()
    mat = np.zeros(9)
    n = int(secs / STEP)
    next_push = rng.uniform(2.5, 5.0)
    quality, effort, alive = 0.0, 0.0, 0
    prev_off = np.zeros(12)
    for k in range(n):
        t = start + k * STEP
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        theta = math.atan2(mat[6], mat[8]) + th_bias + rng.normal(0, 0.008) * level
        theta_dot = -d.qvel[4] + rng.normal(0, 0.06) * level
        q_meas = d.qpos[7:19] + q_bias + rng.normal(0, 0.006, 12) * level
        off = ctrl.offsets(t, theta, theta_dot, q_meas)
        raw = biped_ref.ref_state(t)[0] + off
        tgt = np.clip(np.clip(raw, tgt - VMAX * STEP, tgt + VMAX * STEP), LO, HI)
        if level > 0 and t >= next_push:
            d.qvel[0:2] += u(0.08, 2)
            d.qvel[4] += u(0.25)
            next_push += rng.uniform(2.5, 4.5)
        for _ in range(DEC):
            lag.append(tgt)
            target = lag.pop(0)
            v = np.clip(d.qvel[6:18], -NOLOAD, NOLOAD)
            eff = kp * (target - d.qpos[7:19]) - kd * v
            d.ctrl[:] = np.clip(eff, np.maximum(tau * (-1.0 - v / NOLOAD), -tau), np.minimum(tau * (1.0 - v / NOLOAD), tau))
            mujoco.mj_step(m, d)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        th = math.atan2(mat[6], mat[8])
        _, th_ref, z_ref, _ = biped_ref.ref_state(t + STEP)
        if abs(th - th_ref) > 0.6 or abs(mat[7]) > 0.5 or d.qpos[2] < 0.10 or not np.isfinite(d.qpos[2]):
            break
        if t > biped_ref.T_SIT and body_touches_ground(d):
            break
        alive += 1
        e, ez = th - th_ref, d.qpos[2] - z_ref
        speed2 = d.qvel[0] ** 2 + d.qvel[1] ** 2
        # hind legs must stay STRAIGHT (user requirement): height error and large offsets are expensive
        quality += (0.4 * math.exp(-e * e / 0.02) + 0.8 * math.exp(-(ez / 0.025) ** 2) + 0.2 * math.exp(-speed2 / 0.02)
                    - 4.0 * abs(ez) - 0.4 * float(np.abs(off).mean())) * STEP
        effort += float(np.abs(off - prev_off).mean()) * 1.0 + float(np.abs(off).mean()) * 0.05 * STEP
        prev_off = off
        if trace and k % 50 == 49:
            print(f"  t={t + STEP:5.2f} theta {math.degrees(th):+6.1f} (ref {math.degrees(th_ref):5.1f}) z {d.qpos[2]:.3f} "
                  f"(ref {z_ref:.3f}) speed {math.sqrt(speed2):.3f} |offset| {np.abs(off).max():.3f}")
    fit = alive * STEP + 2.0 * quality - 0.3 * effort
    return fit, (alive * STEP, alive == n)


def _eval(job):
    params, seeds, secs, level = job[:4]
    start = job[4] if len(job) > 4 else 0.0
    res = [rollout(params, s, secs, level, start=start) for s in seeds]
    fits = [r[0] for r in res]
    # mean plus a share of the worst case: favours gains that never fall
    return float(0.7 * np.mean(fits) + 0.3 * np.min(fits)), float(np.mean([r[1][0] for r in res])), float(np.mean([r[1][1] for r in res]))


def report(pool, params, secs=20.0, trials=64, start=0.0):
    for level in (0.0, 0.5, 1.0, 1.5):
        res = pool.map(_eval, [(params, [10_000 + i], secs, level, start) for i in range(trials)])
        print(f"  randomisation x{level}: stood {secs:.0f}s in {100 * np.mean([r[2] for r in res]):.0f}% of {trials}, "
              f"mean time {np.mean([r[1] for r in res]):.2f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--pop", type=int, default=192)
    ap.add_argument("--elite", type=int, default=24)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out", default=os.path.join(ROOT, "isaac_rl", "runs", "balance_lin"))
    ap.add_argument("--init", default=None, help="gains.json to start from")
    ap.add_argument("--eval", default=None, help="only evaluate this gains.json")
    ap.add_argument("--full", action="store_true", help="full randomisation and long roll-outs from the first iteration")
    ap.add_argument("--start", type=float, default=0.0, help="start time along the reference")
    ap.add_argument("--segs", default="0123", help="which gain segments are searched, e.g. 3 or 23")
    ap.add_argument("--secs", type=float, default=None, help="roll-out length")
    ap.add_argument("--spread", type=float, default=1.0, help="scale of the initial search spread")
    ap.add_argument("--sole", type=float, nargs=2, default=(0.0, 0.0), metavar=("BACK", "FRONT"), help="rear sole [m]")
    args = ap.parse_args()

    pool = mp.Pool(args.workers, initializer=_init, initargs=(tuple(args.sole),))
    _init(tuple(args.sole))
    if args.eval:
        ctrl = bc.load(args.eval)
        print("nominal trace:")
        rollout(ctrl.p.ravel(), 0, 20.0, 0.0, trace=True)
        report(pool, ctrl.p.ravel(), start=args.start)
        return
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(1)
    mean = np.zeros(bc.N_PARAM)
    std = np.tile(np.array([0.15, 0.15, 0.15, 0.08, 0.06]), bc.N_SEG * bc.N_OUT)
    std_floor = 0.15 * std
    if args.init:
        mean = bc.load(args.init).p.ravel().copy()
    mask = np.repeat([1.0 if str(i) in args.segs else 0.0 for i in range(bc.N_SEG)], bc.N_OUT * bc.N_FEAT)
    std *= args.spread
    std_floor = 0.2 * std
    best, t0 = -1e9, time.time()
    for it in range(args.iters):
        # curriculum: first find something that stands at all, then harden it
        level = 1.0 if args.full else min(1.0, 0.2 + it / (0.5 * args.iters))
        secs = 15.0 if args.full else 8.0 if it < 15 else 12.0 if it < args.iters // 2 else 15.0
        seeds = [int(s) for s in rng.integers(0, 2**31, args.seeds)]
        if args.secs:
            secs = args.secs
        cand = mean + mask * std * rng.standard_normal((args.pop, bc.N_PARAM))
        cand[0] = mean
        res = pool.map(_eval, [(c, seeds, secs, level, args.start) for c in cand])
        fit = np.array([r[0] for r in res])
        order = np.argsort(fit)[::-1][: args.elite]
        w = np.log(args.elite + 0.5) - np.log(np.arange(1, args.elite + 1))
        w /= w.sum()
        new_mean = w @ cand[order]
        std = np.maximum(np.sqrt(w @ (cand[order] - mean) ** 2), std_floor * (0.985 ** it + 0.3))
        mean = new_mean
        if it % 5 == 4 or it == args.iters - 1:
            top = res[order[0]]
            print(f"it {it + 1:3d} level {level:.2f} secs {secs:.0f} | best fit {fit[order[0]]:6.2f} time {top[1]:5.2f}s ok {top[2]:.2f} "
                  f"| mean-gain time {res[0][1]:5.2f}s ok {res[0][2]:.2f} | std {std.mean():.3f} | {time.time() - t0:5.0f}s", flush=True)
            bc.save(os.path.join(args.out, "gains.json"), mean, bc.constants_from_model(_W["m"]), dict(iter=it + 1, sole=list(args.sole)))
    bc.save(os.path.join(args.out, "gains.json"), mean, bc.constants_from_model(_W["m"]), dict(iter=args.iters, sole=list(args.sole)))
    print("final evaluation of the mean gains:")
    report(pool, mean, start=args.start)


if __name__ == "__main__":
    main()
