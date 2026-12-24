"""Stand-up reference for the rear feet with a flat facet cut into the tread (facet_geom.py).

    set SPOT_FACET_MM=8          (PowerShell: $env:SPOT_FACET_MM = "8")
    python isaac_rl/facet_ref.py

Writes isaac_rl/facet_ref_<mm>.npz, the table biped_ref.use_sole_reference() loads when SPOT_FACET_MM is set.
1. Flat-foot pose: the shank angle is held so the facet stays level, the COM is kept above the facet centre.
2. Servo-sag compensation: iterative learning on the nominal MuJoCo model, added to the rear hip / knee.
"""
from __future__ import annotations

import math
import sys

import numpy as np

import balance_ctrl as bc
import balance_opt as bo
import biped_ref
import facet_geom

assert biped_ref.FACET_MM > 0, "set SPOT_FACET_MM first"
REAR = [7, 8, 10, 11]
TG = np.round(np.arange(0.0, biped_ref.T_UP + 0.101, 0.1), 3)
H = biped_ref.FACET_MM / 1000.0
SMOOTH_END = float(__import__('os').environ['SPOT_FACET_SMOOTH']) if __import__('os').environ.get('SPOT_FACET_SMOOTH') else None   # final pitch [deg]
SMOOTH_T0 = 4.4
SMOOTH_P0 = math.radians(15.0)
MARGIN = float(__import__('os').environ.get('SPOT_FACET_MARGIN') or 0.008)   # m


def raw_rows():
    """Flat-foot pose for every time step: rear hip / knee and body pitch found numerically.
    Residuals (mm / deg): COM above the real support point of the rear foot, front feet planted while they carry
    weight, facet level (knee = tilt + pitch - hip, as far as the knee limit allows), pitch near the old schedule."""
    import mujoco
    from scipy.optimize import least_squares

    K = np.array(biped_ref.KEYS, dtype=float)
    m = bo.build_model((1.0, 1.0))
    kin = bc.Kinematics(bc.constants_from_model(m))
    verts, _ = facet_geom.hull(H)
    d = mujoco.MjData(m)
    names = ("fl", "fr", "rl", "rr")
    ball = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"col_{n}_foot") for n in names]
    body = [m.geom_bodyid[b] for b in ball]
    tilt = float(biped_ref.FACET_TILT)

    def qvec(fh, fk, rh, rk):
        return np.array([0, fh, fk, 0, fh, fk, 0, rh, rk, 0, rh, rk], dtype=float)

    def geom(q, th):
        """-> (front foot bottom z, rear lowest z, support point x - hub x), world frame, base origin at 0."""
        d.qpos[:3] = 0
        d.qpos[3:7] = [math.cos(th / 2), 0, -math.sin(th / 2), 0]
        d.qpos[7:19] = q
        mujoco.mj_kinematics(m, d)
        front = min(d.geom_xpos[ball[i]][2] for i in (0, 1)) - facet_geom.R
        i = 2
        hub = d.xpos[body[i]] + d.xmat[body[i]].reshape(3, 3) @ m.geom_pos[ball[i]]
        pts = d.xpos[body[i]] + (d.xmat[body[i]].reshape(3, 3) @ (m.geom_pos[ball[i]] + verts).T).T
        low = pts[:, 2].min()
        sup = pts[pts[:, 2] < low + 0.0004][:, 0].mean() - hub[0]
        return front, low, sup

    rows, x = [], None
    for t in TG:
        t = min(float(t), biped_ref.T_UP)
        fh, fk, rh, rk, thk, _, com0 = (float(np.interp(t, K[:, 0], K[:, j])) for j in range(1, 8))
        smooth = SMOOTH_END is not None and t >= SMOOTH_T0
        if smooth:      # pitch follows one smooth path ending at the pose the policy settles in; hip / knee are solved for it
            s_ = min(max((t - SMOOTH_T0) / (biped_ref.T_UP - SMOOTH_T0), 0.0), 1.0)
            thk = SMOOTH_P0 + (math.radians(SMOOTH_END) - SMOOTH_P0) * s_ * s_ * (3.0 - 2.0 * s_)
        ramp = min(max((t - 0.57) / (2.0 - 0.57), 0.0), 1.0)
        planted = t <= biped_ref.T_SIT
        gap0 = 0.006 * max((t - 1.3) / 0.7, 0.0) if planted else None      # front feet start to unload at the end
        if ramp == 0.0:                   # four feet down, before the weight shifts: old joint angles, pitch re-solved
            def f1(th):
                fr, lo, _ = geom(qvec(fh, fk, rh, rk), th)
                return fr - lo - (gap0 or 0.0)
            th = least_squares(lambda v: [f1(v[0]) * 1000], [thk], bounds=([-0.3], [0.6])).x[0]
            hh, kk = rh, rk
        else:
            target = com0 * (1.0 - ramp)
            margin = MARGIN * (1.0 if t <= biped_ref.T_SIT else max(0.0, 1.0 - (t - biped_ref.T_SIT) / 0.6))   # COM stays a little ahead until the front feet are up

            def res(v):
                hh_, kk_, th_ = v
                fr, lo, sup = geom(qvec(fh, fk, hh_, kk_), th_)
                r = [(kin.com_ahead(qvec(fh, fk, hh_, kk_), th_) - sup - (target if ramp < 1 else 0.0) - margin) * 1000 * (1.0 if planted else 4.0),
                     math.degrees(hh_ + kk_ - tilt - th_) * ((0.03 + 0.05 * ramp) if planted else 0.25),
                     math.degrees(th_ - thk) * (0.03 if planted else (50.0 if smooth else 5.0))]
                if planted:
                    r.append((fr - lo - gap0) * 1000 * 1.0)
                return r
            x0 = x if x is not None else [rh, rk, thk]
            sol = least_squares(res, x0, bounds=([-2.2, -1.2, -0.3], [2.2, 1.5, 1.62]), x_scale=[0.2, 0.2, 0.1])
            hh, kk, th = sol.x
        x = [hh, kk, th]
        fr, lo, sup = geom(qvec(fh, fk, hh, kk), th)
        com = kin.com_ahead(qvec(fh, fk, hh, kk), th)
        rows.append((t, fh, fk, hh, kk, th, -min(fr, lo), com - sup))
        if len(rows) % 4 == 1:
            print(f"  t {t:4.2f} pitch {math.degrees(th):5.1f} rear hip {hh:+.3f} knee {kk:+.3f} | flat tilt {math.degrees(hh + kk - tilt - th):+5.1f} deg | "
                  f"front gap {1000 * (fr - lo):+5.1f} mm | COM - support {1000 * (com - sup):+5.1f} mm", flush=True)
    return np.array(rows, dtype=np.float32)


def nominal(comp):
    import mujoco

    m, d = bo._W["m"], bo._W["d"]
    m.body_mass[:] = bo._W["mass"]; m.body_inertia[:] = bo._W["inertia"]; m.body_ipos[:] = bo._W["ipos"]; m.geom_friction[:] = bo._W["friction"]
    mujoco.mj_resetData(m, d)
    q0 = biped_ref.ref_state(0)[0].astype(float)
    d.qpos[2] = biped_ref.ref_state(0)[2] + 0.004; d.qpos[7:19] = q0; mujoco.mj_forward(m, d)
    tgt = q0.copy(); lag = [q0.copy()] * 12
    T, Q, TH, mat = [], [], [], np.zeros(9)
    for k in range(int((biped_ref.T_UP + 3.0) / bo.STEP)):
        t = k * bo.STEP
        c = np.array([np.interp(t, TG, comp[:, j]) for j in range(12)])
        raw = biped_ref.ref_state(t)[0] + c
        tgt = np.clip(np.clip(raw, tgt - 6 * bo.STEP, tgt + 6 * bo.STEP), bo.LO, bo.HI)
        for _ in range(bo.DEC):
            lag.append(tgt); target = lag.pop(0)
            v = np.clip(d.qvel[6:18], -bo.NOLOAD, bo.NOLOAD)
            d.ctrl[:] = np.clip(bo.KP * (target - d.qpos[7:19]) - bo.KD * v, np.maximum(bo.TAU * (-1 - v / bo.NOLOAD), -bo.TAU), np.minimum(bo.TAU * (1 - v / bo.NOLOAD), bo.TAU))
            mujoco.mj_step(m, d)
        mujoco.mju_quat2Mat(mat, d.qpos[3:7])
        T.append(t + bo.STEP); Q.append(d.qpos[7:19].copy()); TH.append(math.atan2(mat[6], mat[8]))
    T, Q, TH = np.array(T), np.array(Q), np.array(TH)
    return np.array([[np.interp(tg, T, Q[:, j]) for j in range(12)] for tg in TG]), np.interp(TG, T, TH), TH[-1]


def learn(iters=10, gain=0.6):
    comp = np.zeros((len(TG), 12))
    qref = np.array([biped_ref.ref_state(t)[0] for t in TG])
    thref = np.array([biped_ref.ref_state(t)[1] for t in TG])
    for it in range(iters):
        q, th, th_end = nominal(comp)
        err = qref - q
        pe = math.degrees(np.abs(th - thref)[8:].max())
        print(f"  iter {it}: max rear joint error {math.degrees(np.abs(err[:, REAR]).max()):4.1f} deg, "
              f"max pitch error {pe:4.1f} deg, final pitch {math.degrees(th_end):.1f}", flush=True)
        lead = np.vstack([err[1:], err[-1:]])
        comp[:, REAR] = np.clip(comp[:, REAR] + gain * (0.5 * err + 0.5 * lead)[:, REAR], -0.3, 0.3)
    return comp


if __name__ == "__main__":
    keys = raw_rows()
    np.savez(biped_ref.FACET_REF, keys=keys)
    print(f"facet {biped_ref.FACET_MM:g} mm: flat {facet_geom.flat_diameter(H) * 1000:.1f} mm, raw table {len(keys)} rows")
    for r in keys[::8]:
        print("  t %.2f front %+.2f %+.2f rear %+.3f %+.3f pitch %5.1f deg z %.3f com %+.3f" % (r[0], r[1], r[2], r[3], r[4], math.degrees(r[5]), r[6], r[7]))
    biped_ref.use_sole_reference()
    bo._init((1.0, 1.0))
    comp = learn()
    keys = keys.copy()
    keys[:, 3] += comp[:, 7].astype(np.float32)
    keys[:, 4] = np.minimum(keys[:, 4] + comp[:, 8].astype(np.float32), 1.57)
    np.savez(biped_ref.FACET_REF, keys=keys, comp=comp)
    print("written", biped_ref.FACET_REF)
