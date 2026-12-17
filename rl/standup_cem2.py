"""(bản vai bị giới hạn ±SHL + lọc mượt bậc 2 cho tư thế đích) CEM tìm chuỗi tư thế khóa (3 keyframe) để đứng dậy từ trạng thái nằm sấp sau khi lật (handoff_states.npz).
    python standup_cem.py [iters]   ->  standup_motion.npy  (39 số: 3x12 tư thế + 3 thời lượng)"""
import os, sys, numpy as np, mujoco, time, multiprocessing as mp
M = mujoco.MjModel.from_xml_path("E:/Dog Robot/sim/spotmicro_esp32_mujoco.xml"); D = mujoco.MjData(M)
LO, HI = M.jnt_range[1:, 0].copy(), M.jnt_range[1:, 1].copy(); DT = 0.02; VMAX = 6.0
SHL = float(os.environ.get('SHL', 0.0)); LO[[0, 3, 6, 9]] = -SHL; HI[[0, 3, 6, 9]] = SHL      # vai gần như khóa
WN = 12.0                                              # tần số lọc mượt (rad/s): vận tốc liên tục, không giật khi đổi keyframe
H = np.load("E:/Dog Robot/rl/handoff_states.npz"); rng0 = np.random.default_rng(0); perm = rng0.permutation(len(H["qpos"]))
TRAIN, VAL = perm[:16], perm[16:76]

def targets(p, t):
    q = p[:36].reshape(3, 12); dur = np.clip(p[36:39], 0.25, 1.6); edges = np.cumsum(dur)
    k = int(np.searchsorted(edges, t)); return q[min(k, 2)], edges[-1]

def play(p, i, T=None, hold_after=1.5):
    D.qpos[:] = H["qpos"][i]; D.qvel[:] = H["qvel"][i]; mujoco.mj_forward(M, D)
    tgt = D.qpos[7:].copy(); xs = tgt.copy(); vs = np.zeros(12); _, total = targets(p, 0); T = T or total + hold_after; t = 0.0; zmax = 0
    while t < T:
        want, _ = targets(p, t); want = np.clip(want, LO, HI)
        vs += (WN ** 2 * (want - xs) - 2 * WN * vs) * DT; xs = xs + vs * DT
        tgt = np.clip(xs, tgt - VMAX * DT, tgt + VMAX * DT); D.ctrl[:] = tgt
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
    with mp.Pool(int(os.environ.get('NP', 12))) as pool:
        for it in range(iters):
            P = mu + sd * rng.standard_normal((N, 39)); P[:, 36:] = np.clip(P[:, 36:], 0.25, 1.6)
            S = np.array(pool.map(score, list(P))); el = P[np.argsort(-S)[:ne]]; mu = el.mean(0); sd = el.std(0) * 0.9 + 0.03
            if S.max() > best: best = S.max(); np.save("standup_motion_sh.npy", P[np.argmax(S)])
            print(f"iter {it:2d} best {S.max():.2f} (tối đa ~1.8) | {time.time()-t0:.0f}s", flush=True)
        p = np.load("standup_motion_sh.npy"); res = pool.starmap(play, [(p, i) for i in VAL])
    ok = np.mean([r[0] for r in res]); print(f"KIỂM CHỨNG trên {len(VAL)} trạng thái mới: đứng dậy thành công {100*ok:.0f}% | z TB {np.mean([r[2] for r in res]):.3f} | up TB {np.mean([r[1] for r in res]):.2f}")
