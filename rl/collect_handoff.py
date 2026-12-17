"""Thu thập trạng thái 'vừa lật xong' (up>0.9) từ thư viện chuyển động tự đứng dậy -> handoff_states.npz
dùng làm điểm xuất phát khi train policy đứng/đi (spot_env: handoff_path)."""
import sys, math, numpy as np, mujoco, multiprocessing as mp
sys.path.insert(0, ".")
from recover import ROLLS, pick, target_of, VMAX, DT, SEG

def work(args):
    seed, n = args; rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path("../sim/spotmicro_esp32_mujoco.xml"); d = mujoco.MjData(m)
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]; out = []
    for _ in range(n):
        mujoco.mj_resetDataKeyframe(m, d, 0)
        q = rng.standard_normal(4); d.qpos[3:7] = q / np.linalg.norm(q); d.qpos[2] = 0.25; d.qvel[:] = 0; mujoco.mj_forward(m, d)
        tgt = np.zeros(12); seg = 0.0; cur = None; t = 0.0
        for _ in range(75):                                # thả rồi nằm yên 1.5 s (servo giữ tư thế đứng)
            d.ctrl[:] = tgt
            for _ in range(10): mujoco.mj_step(m, d)
        if -(d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2] > 0.9: continue   # đã đứng sẵn: bỏ
        while t < 10.0:
            R = d.xmat[1].reshape(3, 3); g = R.T @ np.array([0, 0, -1.0]); up = -g[2]
            if up > 0.9 and np.linalg.norm(d.qvel[3:6]) < 1.5 and d.ncon >= 3:    # đúng điều kiện chuyển quyền trong recover.py
                out.append(np.concatenate([d.qpos, d.qvel])); break
            if cur is None or seg > SEG: cur = pick(g); seg = 0.0
            tgt = np.clip(target_of(ROLLS[cur], seg, lo, hi), tgt - VMAX * DT, tgt + VMAX * DT); seg += DT
            d.ctrl[:] = tgt
            for _ in range(10): mujoco.mj_step(m, d)
            t += DT
    return out

if __name__ == "__main__":
    N = int(sys.argv[1]); P = min(int(sys.argv[2]), mp.cpu_count())
    with mp.Pool(P) as pool: res = pool.map(work, [(s, N // P) for s in range(P)])
    S = np.array([x for r in res for x in r]); print("trạng thái thu được:", S.shape)
    np.savez("handoff_states.npz", qpos=S[:, :19], qvel=S[:, 19:])
    print("z TB %.3f | |omega| TB %.2f rad/s | |v| TB %.2f m/s" % (S[:, 2].mean(), np.linalg.norm(S[:, 22:25], axis=1).mean(), np.linalg.norm(S[:, 19:22], axis=1).mean()))
