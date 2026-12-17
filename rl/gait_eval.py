"""So sánh độ mượt / kiểu bước của các model đi.   python gait_eval.py runs/walk_handoff_stand/model.pt [loco|gait]
Mỗi lệnh chạy 10 s trên GPU (có nhiễu IMU + ma sát ngẫu nhiên, không đẩy)."""
import sys, torch, numpy as np
from spot_env import SpotEnv, GaitEnv
from ppo import ActorCritic
path, kind = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "loco")
Env = GaitEnv if kind == "gait" else SpotEnv
ck = torch.load(path); import os; env = Env(256, "cuda:0", push=False, act_scale=ck.get("act_scale", 0.25), rand=float(os.environ.get("RAND", "1.0"))); ac = ActorCritic(env.NUM_OBS, 12, tuple(ck["hidden"])).cuda(); ac.load_state_dict(ck["model"]); ac.eval()
CMDS = {"tien 0.3": (.3, 0, 0), "lui -0.3": (-.3, 0, 0), "trai 0.15": (0, .15, 0), "phai -0.15": (0, -.15, 0), "xoay+ 0.6": (0, 0, .6), "xoay- -0.6": (0, 0, -.6), "dung": (0, 0, 0)}
print(f"{'lenh':11s} {'vx':>6s} {'vy':>6s} {'yaw':>6s} | {'|da|':>5s} {'acc':>6s} | {'tay chan':>8s} {'trot':>5s} {'nhac(cm)':>8s} {'tanso':>5s} | {'LR amp':>6s} {'LR tai':>6s} {'roll':>5s} {'pitch':>5s}")
for name, c in CMDS.items():
    env.reset(torch.ones(env.n, dtype=torch.bool, device="cuda:0")); env.cmd[:] = torch.tensor(c, device="cuda:0"); env.t_cmd[:] = 1e9
    obs = env.obs(); rec = dict(v=[], da=[], acc=[], con=[], fz=[], ok=[], dev=[], g=[]); last_qd = None; a_prev = torch.zeros(env.n, 12, device="cuda:0")
    for t in range(500):
        with torch.no_grad(): a = ac.dist(obs).mean.clamp(-1, 1)
        obs, r, d, _ = env.step(a); env.cmd[:] = torch.tensor(c, device="cuda:0"); env.t_cmd[:] = 1e9
        if t >= 100:
            from spot_env import quat_rot_inv
            vbody = quat_rot_inv(env.qpos[:, 3:7], env.qvel[:, 0:3]); rec["v"].append(torch.stack([vbody[:, 0], vbody[:, 1], env.qvel[:, 5]], 1).mean(0).cpu().numpy())
            rec["da"].append((a - a_prev).abs().mean().item()); rec["con"].append((env.gx[:, env.foot_ids, 2] < 0.024).float().cpu().numpy())
            rec["fz"].append((env.gx[:, env.foot_ids, 2] - 0.016).cpu().numpy())
            qd = env.qvel[:, 6:]; rec['dev'].append((env.qpos[:, 7:] - env.q0).view(-1, 4, 3).cpu().numpy()); rec['g'].append(env.grav()[:, 1].cpu().numpy()); rec.setdefault('gx', []).append(env.grav()[:, 0].cpu().numpy())
            if last_qd is not None: rec["acc"].append(((qd - last_qd) / env.dt).pow(2).mean().sqrt().item())
            last_qd = qd.clone()
        a_prev = a
    v = np.mean(rec["v"], 0); con = np.array(rec["con"]); fz = np.array(rec["fz"])         # (T,N,4)
    c4 = con.mean(axis=(0, 1)); sync = np.mean([np.mean(con[..., 0] == con[..., 3]), np.mean(con[..., 1] == con[..., 2])])      # fl~rr, fr~rl cùng pha
    air = 1 - con.mean(); peak = np.percentile(fz.reshape(-1, 4).max(1), 50) * 100
    trans = np.abs(np.diff(con, axis=0)).sum(axis=(0, 2)).mean() / 4 / (con.shape[0] * env.dt) / 2     # lần chạm/giây/chân
    dv = np.array(rec['dev']); rms = np.sqrt((dv[..., 1:] ** 2).mean(axis=(0, 2, 3)) if False else (dv[..., 1:] ** 2).mean(axis=(0, 1, 3)))      # (4,) biên độ hip/knee mỗi chân
    lr_amp = 0.5 * (min(rms[0], rms[1]) / max(rms[0], rms[1], 1e-6) + min(rms[2], rms[3]) / max(rms[2], rms[3], 1e-6)); cm = con.mean(axis=(0, 1))
    lr_load = 0.5 * (min(cm[0], cm[1]) / max(cm[0], cm[1], 1e-6) + min(cm[2], cm[3]) / max(cm[2], cm[3], 1e-6)); roll = np.degrees(np.arcsin(np.clip(np.array(rec['g']), -1, 1))).std()
    pitch = np.degrees(np.arcsin(np.clip(np.array(rec['gx']), -1, 1))).std()
    print(f"{name:11s} {v[0]:6.2f} {v[1]:6.2f} {v[2]:6.2f} | {np.mean(rec['da']):5.3f} {np.mean(rec['acc']):6.0f} | {air*100:7.0f}% {sync:5.2f} {peak:8.1f} {trans:5.2f} | {lr_amp:6.2f} {lr_load:6.2f} {roll:5.1f} {pitch:5.1f}")
