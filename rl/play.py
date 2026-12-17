"""Sim-to-sim: chạy policy trong MuJoCo CPU gốc (khác mujoco_warp lúc train).
  python play.py runs/walk_basic_earlystop/model.pt --cmd 0.3 0 0              # đi (viewer)
  python play.py runs/walk_recover_ppo/model.pt --recover --headless 8     # lật ngẫu nhiên rồi tự đứng dậy
  python play.py runs/jump_ppo/model.pt --task jump --headless 10  # nhảy mỗi ~3 s
  python play.py runs/biped_stand_best/model.pt --task biped --cmd 0.1 0 0 # đứng/đi bằng 2 chân sau
Thêm --noise --latency 1 để thử độ bền. --sweep: tự đổi lệnh."""
import argparse, math, time, numpy as np, torch, mujoco, mujoco.viewer
from ppo import ActorCritic
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--cmd", type=float, nargs=3, default=[0.3, 0, 0])
ap.add_argument("--task", default="loco", choices=["loco", "jump", "biped", "gait"]); ap.add_argument("--recover", action="store_true")
ap.add_argument("--noise", action="store_true"); ap.add_argument("--latency", type=int, default=0)
ap.add_argument("--sweep", action="store_true"); ap.add_argument("--headless", type=float, default=0, help="chạy N giây không viewer, in thống kê")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); np.random.seed(a.seed)
ck = torch.load(a.model, map_location="cpu"); nobs = {"jump": 46, "gait": 47}.get(a.task, 45); PHASE = 0.0; FREQ0, FREQK = 1.6, 2.0
ac = ActorCritic(nobs, 12, tuple(ck["hidden"])); ac.load_state_dict(ck["model"]); ac.eval()
m = mujoco.MjModel.from_xml_path("../sim/spotmicro_esp32_mujoco.xml"); d = mujoco.MjData(m)
ACT, DEC, VMAX = ck.get('act_scale', 0.25), 10, 6.0; dt = DEC * m.opt.timestep
lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
q0 = np.zeros(12)
mujoco.mj_resetDataKeyframe(m, d, 0)
if a.task == "biped":
    q0[[1, 4]] = 0.8; q0[[2, 5]] = 1.4; q0[[7, 10]] = 1.06; q0[[8, 11]] = 1.08
    th = math.radians(90); d.qpos[3:7] = [math.cos(-th / 2), 0, math.sin(-th / 2), 0]; d.qpos[7:] = q0; d.qpos[2] = 0.352
elif a.recover:
    qq = np.random.randn(4); d.qpos[3:7] = qq / np.linalg.norm(qq); d.qpos[2] = 0.25
d.ctrl[:] = q0; mujoco.mj_forward(m, d)
last_a = np.zeros(12); target = q0.copy(); buf = [np.zeros(12)] * (a.latency + 1); cmd = np.array(a.cmd); jflag = 0.0
if a.task == "jump" or a.recover: cmd = np.zeros(3) if a.cmd == [0.3, 0, 0] else cmd

def obs(t):
    R = d.xmat[1].reshape(3, 3); g = R.T @ np.array([0, 0, -1.0]); gyro = d.qvel[3:6].copy()
    q, qd = d.qpos[7:].copy(), d.qvel[6:].copy()
    if a.noise: g += np.random.randn(3) * .02; gyro += np.random.randn(3) * .05; q += np.random.randn(12) * .005; qd += np.random.randn(12) * .15
    o = np.concatenate([g, gyro * .25, cmd * [2, 2, .25], q - q0, qd * .05, last_a])
    if a.task == "jump": o = np.append(o, jflag)
    if a.task == "gait": o = np.append(o, [math.sin(2 * math.pi * PHASE), math.cos(2 * math.pi * PHASE)])
    return o.astype(np.float32)

def policy_step(t):
    global last_a, target, cmd, jflag, PHASE
    if a.sweep: cmd = np.array([[.3, 0, 0], [-.3, 0, 0], [0, .15, 0], [0, -.15, 0], [0, 0, .6], [0, 0, 0]][int(t // 4) % 6])
    if a.task == "jump": jflag = 1.0 if (t % 3.5) > 2.0 and (t % 3.5) < 2.6 else 0.0
    with torch.no_grad(): act = np.clip(ac.dist(torch.from_numpy(obs(t))[None]).mean[0].numpy(), -1, 1)
    PHASE = (PHASE + (FREQ0 + FREQK * math.hypot(cmd[0], cmd[1], 0.5 * cmd[2])) * dt) % 1
    last_a = act; buf.append(act); act = buf.pop(0)            # latency (bước policy)
    target = np.clip(np.clip(q0 + ACT * act, target - VMAX * dt, target + VMAX * dt), lo, hi)
    d.ctrl[:] = target
    for _ in range(DEC): mujoco.mj_step(m, d)

def upright(): return -(d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2]    # loco: 1 = đứng thẳng

if a.headless:
    t = 0; ok = True; vs = []; ws = []; zmax = 0; up_hist = []
    while t < a.headless:
        policy_step(t); t += dt; zmax = max(zmax, d.qpos[2]); up_hist.append(upright())
        R = d.xmat[1].reshape(3, 3); vs.append(R.T @ d.qvel[:3]); ws.append(d.qvel[5 if a.task != "biped" else 3])
        if a.task == "loco" and not a.recover and (upright() < 0.5 or d.qpos[2] < 0.07): print(f"NGÃ ở t={t:.2f}s"); ok = False; break
        if a.task == "biped" and (d.qpos[2] < 0.25 or abs(d.xmat[1].reshape(3, 3)[2, 0]) < 0.7): print(f"ĐỔ ở t={t:.2f}s"); ok = False; break
    vs = np.array(vs)[len(vs) // 4:]
    if a.task == "biped": print("v_fwd=%.3f v_lat=%.3f" % (-vs[:, 2].mean(), vs[:, 1].mean()), "| yaw=%.3f" % np.mean(ws[len(ws) // 4:]), "| z=%.3f" % d.qpos[2], "| ok" if ok else "| FAILED")
    elif a.recover:
        idx = int(3 / dt); print("thẳng đứng sau 3s: %.2f | sau %.0fs: %.2f | z=%.3f" % (up_hist[min(idx, len(up_hist) - 1)], t, up_hist[-1], d.qpos[2]))
    elif a.task == "jump": print("z đỉnh = %.3f m (đứng 0.185) | z cuối = %.3f | thẳng đứng cuối: %.2f" % (zmax, d.qpos[2], up_hist[-1]))
    else: print("v_body(x,y) = %.3f %.3f | yaw_rate = %.3f" % (vs[:, 0].mean(), vs[:, 1].mean(), np.mean(ws[len(ws) // 4:])), "|", "x,y =", d.qpos[:2], "| survived" if ok else "| FAILED")
else:
    with mujoco.viewer.launch_passive(m, d) as v:
        t = 0
        while v.is_running():
            t0 = time.time(); policy_step(t); t += dt; v.sync(); time.sleep(max(0, dt - (time.time() - t0)))
