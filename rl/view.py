"""Mở viewer MuJoCo cho từng trường hợp (chạy trong thư mục rl/):
  python view.py walk   runs/walk_handoff_stand/model.pt [--cmd 0.3 0 0] [--sweep]   # đứng/đi/xoay (policy PPO)
  python view.py recover runs/walk_handoff_stand/model.pt [--noise]                  # thả ngẫu nhiên -> lật -> đứng dậy -> đứng, lặp lại
  python view.py gait   runs/walk_best_rand2.6/model.pt [--cmd 0.3 0 0] [--sweep]   # đi tự nhiên (trot, có đồng hồ pha)
  python view.py jump                                                 # nhảy kịch bản (CEM), lặp mỗi ~3 s
  python view.py rearup runs/biped_stand_best/model.pt [--jump] [--cmd 0.1 0 0]   # (nhảy) -> bật 2 chân trước lên -> đứng/đi 2 chân sau
  python view.py biped  runs/biped_stand_best/model.pt [--cmd 0.1 0 0]             # đứng/đi 2 chân sau
Đóng cửa sổ viewer để thoát."""
import sys, os, time, math, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
mode = sys.argv[1] if len(sys.argv) > 1 else ""; rest = sys.argv[2:]

if mode in ("walk", "gait"):
    sys.exit(subprocess.call([sys.executable, "play.py", *rest] + (["--task", "gait"] if mode == "gait" else [])))
if mode == "rearup":     # bật 2 chân trước lên (có thể nhảy trước) -> 2 chân sau
    sys.exit(subprocess.call([sys.executable, "rearup_test.py", *rest, "--view"]))
if mode == "biped":
    sys.exit(subprocess.call([sys.executable, "play.py", rest[0], "--task", "biped", *rest[1:]]))

import mujoco, mujoco.viewer
m = mujoco.MjModel.from_xml_path("../sim/spotmicro_esp32_mujoco.xml"); d = mujoco.MjData(m)
lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]; DT, V = 0.02, 6.0

def wait(v, t0):
    v.sync(); time.sleep(max(0, DT - (time.time() - t0)))

if mode == "jump":
    bp = np.load("jump_motion_v6.npy"); hf, kf, hr, kr, hf2, kf2, hr2, kr2, tc = bp
    def pose(a, b, c, e): q = np.zeros(12); q[[1, 4]] = a; q[[2, 5]] = b; q[[7, 10]] = c; q[[8, 11]] = e; return q
    cr, ex = pose(hf, kf, hr, kr), pose(hf2, kf2, hr2, kr2)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); tgt = np.zeros(12); t = 0.0
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            t0 = time.time(); ph = t % 3.5                      # 0-1 s đứng, rồi crouch -> duỗi, rồi đứng lại
            want = np.zeros(12) if ph < 1.0 else (cr if ph - 1.0 < tc else (ex if ph - 1.0 < tc + 0.6 else np.zeros(12)))
            tgt = np.clip(np.clip(want, lo, hi), tgt - V * DT, tgt + V * DT); d.ctrl[:] = tgt
            for _ in range(10): mujoco.mj_step(m, d)
            t += DT; wait(v, t0)

elif mode == "recover":
    os.environ.setdefault("RECOVER_LIB", "recover_motion_back.npy")
    import torch, recover as R
    from ppo import ActorCritic
    noise = "--noise" in rest; ck = torch.load(rest[0], map_location="cpu")
    ac = ActorCritic(45, 12, tuple(ck["hidden"])); ac.load_state_dict(ck["model"]); ac.eval(); rng = np.random.default_rng(int(time.time()) % 1000)
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            mujoco.mj_resetDataKeyframe(m, d, 0); q = rng.standard_normal(4); d.qpos[3:7] = q / np.linalg.norm(q); d.qpos[2] = 0.25; d.qvel[:] = 0; mujoco.mj_forward(m, d)
            tgt = np.zeros(12); last_a = np.zeros(12); state = "drop"; seg_t = 0.0; cur = None; tried = {}; t = 0.0; t_end = None
            print("--- ngã mới ---")
            while v.is_running() and (t_end is None or t < t_end):
                t0 = time.time(); Rm = d.xmat[1].reshape(3, 3); g = Rm.T @ np.array([0, 0, -1.0]); up = -g[2]
                if noise: g = g + rng.standard_normal(3) * 0.02
                if state == "drop":
                    tgt = np.clip(np.zeros(12), tgt - V * DT, tgt + V * DT); seg_t += DT
                    if seg_t >= 1.5: state = "recover"; seg_t = 0.0; print("nằm yên -> bắt đầu lật")
                elif state == "recover":
                    if up > 0.9 and np.linalg.norm(d.qvel[3:6]) < 1.5 and d.ncon >= 3: state = "standup"; seg_t = 0.0; print("đã úp bụng -> đứng dậy")
                    else:
                        if cur is None or seg_t > R.SEG:
                            if cur is not None: tried[cur] = tried.get(cur, 0) + 1
                            cur = R.pick(g, tried); seg_t = 0.0
                        tgt = np.clip(R.target_of(R.ROLLS[cur], seg_t, lo, hi), tgt - V * DT, tgt + V * DT); seg_t += DT
                elif state == "standup":
                    want, total = R.stand_target(seg_t); tgt = np.clip(np.clip(want, lo, hi), tgt - V * DT, tgt + V * DT); seg_t += DT
                    if seg_t > total + 1.0: state = "stand"; t_end = t + 5.0; print("policy đứng giữ thăng bằng")
                if state in ("standup", "stand") and up < 0.5: state = "recover"; cur = None; seg_t = 0.0; t_end = None; print("ngã lại -> lật tiếp")
                if state == "stand":
                    o = np.concatenate([g, d.qvel[3:6] * .25, np.zeros(3), d.qpos[7:], d.qvel[6:] * .05, last_a]).astype(np.float32)
                    with torch.no_grad(): act = np.clip(ac.dist(torch.from_numpy(o)[None]).mean[0].numpy(), -1, 1)
                    last_a = act; tgt = np.clip(np.clip(0.25 * act, tgt - V * DT, tgt + V * DT), lo, hi)
                d.ctrl[:] = tgt
                for _ in range(10): mujoco.mj_step(m, d)
                t += DT; wait(v, t0)
else:
    print(__doc__)
