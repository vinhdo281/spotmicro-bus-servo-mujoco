"""CEM tìm chuỗi tư thế khóa (3 keyframe) để đứng dậy từ trạng thái nằm sấp sau khi lật (handoff_states.npz).
    python standup_cem.py [iters]   ->  standup_motion.npy  (39 số: 3x12 tư thế + 3 thời lượng)"""
import sys, numpy as np, mujoco, time, multiprocessing as mp
M = mujoco.MjModel.from_xml_path("E:/Dog Robot/sim/spotmicro_esp32_mujoco.xml"); D = mujoco.MjData(M)
LO, HI = M.jnt_range[1:, 0], M.jnt_range[1:, 1]; DT = 0.02; VMAX = 6.0
H = np.load("E:/Dog Robot/rl/handoff_states.npz"); rng0 = np.random.default_rng(0); perm = rng0.permutation(len(H["qpos"]))
TRAIN, VAL = perm[:16], perm[16:76]

def targets(p, t):
    q = p[:36].reshape(3, 12); dur = np.clip(p[36:39], 0.25, 1.6); edges = np.cumsum(dur)
    k = int(np.searchsorted(edges, t)); return q[min(k, 2)], edges[-1]

def play(p, i, T=None, hold_after=1.5):
    D.qpos[:] = H["qpos"][i]; D.qvel[:] = H["qvel"][i]; mujoco.mj_forward(M, D)
    tgt = D.qpos[7:].copy(); _, total = targets(p, 0); T = T or total + hold_after; t = 0.0; zmax = 0
    while t < T:
        want, _ = targets(p, t); tgt = np.clip(np.clip(want, LO, HI), tgt - VMAX * DT, tgt + VMAX * DT); D.ctrl[:] = tgt
        for _ in range(10): mujoco.mj_step(M, D)
        t += DT
    up = -(D.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2]; w = np.linalg.norm(D.qvel[3:6])
    ok = up > 0.9 and D.qpos[2] > 0.17 and w < 0.7
    return ok, up, D.qpos[2], w

def score(p, idx=TRAIN):
    s = 0.0
    for i in idx:
        ok, up, z, w = play(p, i); s += 1.0 * ok + 0.4 * max(up, 0) + 0.4 * min(z / 0.185, 1.0) - 0.1 * min(w, 3)
    return s / len(idx)

if __name__ == "__main__":
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    mu = np.concatenate([np.tile(np.array([0, 0.5, 0.9] * 4), 1), np.tile(np.array([0, 0.2, 0.4] * 4), 1), np.zeros(12), [0.6, 0.6, 0.6]])
    sd = np.concatenate([np.full(36, 0.45), [0.25] * 3]); rng = np.random.default_rng(1); N, ne = 96, 14; t0 = time.time(); best = -9
    with mp.Pool(12) as pool:
        for it in range(iters):
            P = mu + sd * rng.standard_normal((N, 39)); P[:, 36:] = np.clip(P[:, 36:], 0.25, 1.6)
            S = np.array(pool.map(score, list(P))); el = P[np.argsort(-S)[:ne]]; mu = el.mean(0); sd = el.std(0) * 0.9 + 0.03
            if S.max() > best: best = S.max(); np.save("standup_motion.npy", P[np.argmax(S)])
            print(f"iter {it:2d} best {S.max():.2f} (tối đa ~1.8) | {time.time()-t0:.0f}s", flush=True)
        p = np.load("standup_motion.npy"); res = pool.starmap(play, [(p, i) for i in VAL])
    ok = np.mean([r[0] for r in res]); print(f"KIỂM CHỨNG trên {len(VAL)} trạng thái mới: đứng dậy thành công {100*ok:.0f}% | z TB {np.mean([r[2] for r in res]):.3f} | up TB {np.mean([r[1] for r in res]):.2f}")
