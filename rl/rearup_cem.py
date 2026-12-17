"""CEM tìm chuyển động bật 2 chân trước lên, đứng bằng 2 chân sau (từ tư thế đứng 4 chân).
3 tư thế khóa đối xứng trái/phải (hip_f, knee_f, hip_r, knee_r) + 3 thời lượng -> rearup_motion.npy (15 tham số).
Điểm = lúc tốt nhất: thân dựng ~90 độ, chân trước rời đất, chỉ chân sau chạm đất, quay chậm, độ cao ≈ z0.
    python rearup_cem.py [iters] [vmax]"""
import sys, time, math, numpy as np, multiprocessing as mp, mujoco
XML = "E:/Dog Robot/sim/spotmicro_esp32_mujoco.xml"; DT = 0.02; T = 3.5
G_T = np.array([-1.0, 0.0, 0.0]); Z0 = 0.349
Q_BIP = np.array([0.8, 1.4, 1.06, 1.08]); NK = 5

def pose(p):
    q = np.zeros(12); q[[1, 4]] = p[0]; q[[2, 5]] = p[1]; q[[7, 10]] = p[2]; q[[8, 11]] = p[3]; return q

def rollout(m, d, P, vmax, sharp=1.0):
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    ks = [pose(P[4 * i:4 * i + 4]) for i in range(NK)]; du = np.clip(P[4 * NK:], 0.1, 1.5)
    edges = np.cumsum(du)
    ff = [m.geom(f"col_{s}_foot").id for s in ("fl", "fr")]; rf = [m.geom(f"col_{s}_foot").id for s in ("rl", "rr")]
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); tgt = np.zeros(12); best = 0.0; bst = None; traj = []
    for k in range(int(T / DT)):
        t = k * DT; want = ks[int(np.searchsorted(edges, t, side="right"))]
        tgt = np.clip(np.clip(want, lo, hi), tgt - vmax * DT, tgt + vmax * DT); d.ctrl[:] = tgt
        for _ in range(10): mujoco.mj_step(m, d)
        if t < 0.3: continue
        g = d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0]); gerr = ((g - G_T) ** 2).sum()
        fz = [d.geom_xpos[i][2] for i in ff]; rz = [d.geom_xpos[i][2] for i in rf]
        # sharp: 0 -> thưởng mềm (chỉ cần thân ngóc lên), 1 -> chặt (đứng thật sự trên 2 chân sau)
        w = 0.3 - 0.25 * sharp
        front = min(1.0, max(0.0, (min(fz) - 0.02) / 0.04)); rear_only = 1.0 if (max(rz) < 0.03 and d.ncon <= 4) else (1 - sharp) * 0.3
        sc = math.exp(-gerr / w) * math.exp(-(d.qvel[3:6] ** 2).sum() / (4.0 - 2.0 * sharp)) * math.exp(-((d.qpos[2] - Z0) / (0.12 - 0.06 * sharp)) ** 2) * (0.1 + 0.9 * front) * rear_only
        if sc > best: best = sc; bst = (d.qpos.copy(), d.qvel.copy())
    return best, bst

_m = _d = None
def _init():
    global _m, _d
    _m = mujoco.MjModel.from_xml_path(XML); _d = mujoco.MjData(_m)
def _score(args):
    P, vmax, sh = args; return rollout(_m, _d, P, vmax, sh)[0]

if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 30; vmax = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
    rng = np.random.default_rng(3)
    mu = np.concatenate([[0.6, 1.0, 0.6, 1.0], [-0.2, 0.3, 1.0, 0.6], [0.0, 0.5, 1.2, 0.9], [0.5, 1.0, 1.1, 1.0], Q_BIP, [0.6, 0.3, 0.3, 0.4]]); sd = np.concatenate([[0.5] * 4 * NK, [0.2] * (NK - 1)])
    N, ne = 192, 20; best = -1; bp = mu.copy(); t0 = time.time()
    with mp.Pool(11, initializer=_init) as pool:
        for it in range(iters):
            P = mu + sd * rng.standard_normal((N, 5 * NK - 1)); P[0] = bp
            sh = min(1.0, it / (iters * 0.5)); S = np.array(pool.map(_score, [(p, vmax, sh) for p in P]))
            if it < iters * 0.5 + 1: best = -1                       # đang siết dần tiêu chí: điểm toàn cục không so sánh được
            el = P[np.argsort(-S)[:ne]]; mu = el.mean(0); sd = el.std(0) * 0.9 + 0.02
            if S.max() > best: best = S.max(); bp = P[np.argmax(S)].copy()
            print(f"it {it:3d} best {S.max():.3f} (toàn cục {best:.3f}) mean {S.mean():.3f} | {time.time()-t0:.0f}s", flush=True)
            np.save("rearup_motion.npy", bp)
    print("keyframes:", np.round(bp[:4 * NK], 2).tolist(), "durations:", np.round(bp[4 * NK:], 2).tolist())
