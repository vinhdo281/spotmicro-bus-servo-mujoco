"""Thu trạng thái 'vừa bật 2 chân trước lên xong' (lúc giao cho policy biped) với ma sát / tốc độ kịch bản / lệch khớp ngẫu nhiên -> rearup_states.npz"""
import numpy as np, mujoco, rearup_cem as R
m = mujoco.MjModel.from_xml_path(R.XML); d = mujoco.MjData(m); lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
P = np.load("rearup_motion.npy"); NK = R.NK; ks = [R.pose(P[4 * i:4 * i + 4]) for i in range(NK)]; edges0 = np.cumsum(np.clip(P[4 * NK:], .1, 1.5))
ff = [m.geom(f"col_{s}_foot").id for s in ("fl", "fr")]; base = m.geom_friction.copy(); rng = np.random.default_rng(1); DT, V = 0.02, 6.0
Qp, Qv = [], []
for tr in range(1500):
    m.geom_friction[:] = base * rng.uniform(0.5, 1.5); edges = edges0 * rng.uniform(0.9, 1.1); off = (rng.random(12) - .5) * 0.1
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); tgt = np.zeros(12); t = 0.0
    while t < 2.5:
        want = ks[int(np.searchsorted(edges, t, side="right"))] + off; tgt = np.clip(np.clip(want, lo, hi), tgt - V * DT, tgt + V * DT); d.ctrl[:] = tgt
        for _ in range(10): mujoco.mj_step(m, d)
        t += DT; g = d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0])
        if t > 0.5 and ((g - R.G_T) ** 2).sum() < 0.1 and d.qpos[2] > 0.3 and min(d.geom_xpos[i][2] for i in ff) > 0.08 and np.linalg.norm(d.qvel[3:6]) < 1.5:
            Qp.append(d.qpos.copy()); Qv.append(d.qvel.copy()); break
np.savez("rearup_states.npz", qpos=np.array(Qp), qvel=np.array(Qv)); print(len(Qp), "/ 1500 trạng thái; z TB", np.mean([q[2] for q in Qp]))
