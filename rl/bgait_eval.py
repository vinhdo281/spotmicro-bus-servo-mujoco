"""python bgait_eval.py runs/biped_gait_h1/model.pt   -- đi 2 chân sau: tốc độ theo lệnh, ngã, nhịp bước (GPU, có nhiễu)"""
import sys, torch, numpy as np
from spot_env import BipedGaitEnv, BipedEnv, quat_rot_inv
from ppo import ActorCritic
ck = torch.load(sys.argv[1]); nobs = next(v.shape[1] for k, v in ck["model"].items() if v.dim() == 2)
Env = BipedGaitEnv if nobs == 47 else BipedEnv
env = Env(256, "cuda:0", push=False); ac = ActorCritic(env.NUM_OBS, 12, tuple(ck["hidden"])).cuda(); ac.load_state_dict(ck["model"]); ac.eval()
print(f"{'lenh':14s} {'v_tien':>7s} {'v_ngang':>7s} {'yaw':>6s} {'te%':>5s} {'cham-doi':>8s} {'tanso':>5s}")
for name, c in {"dung": (0, 0, 0), "tien .1": (.1, 0, 0), "tien .15": (.15, 0, 0), "lui -.1": (-.1, 0, 0), "ngang .05": (0, .05, 0), "xoay .3": (0, 0, .3)}.items():
    env.reset(torch.ones(env.n, dtype=torch.bool, device="cuda:0")); obs = env.obs(); V = []; falls = 0; con = []
    for t in range(400):
        env.cmd[:] = torch.tensor(c, device="cuda:0"); env.t_cmd[:] = 1e9; obs = env.obs()
        with torch.no_grad(): a = ac.dist(obs).mean.clamp(-1, 1)
        obs, r, d, _ = env.step(a); falls += int((d & ~_["timeout"]).sum())
        if t > 100:
            vb = quat_rot_inv(env.qpos[:, 3:7], env.qvel[:, 0:3]); V.append(torch.stack([-vb[:, 2], vb[:, 1], env.qvel[:, 3]], 1).mean(0).cpu().numpy())
            con.append((env.gx[:, env.foot_ids[2:], 2] < 0.024).float().cpu().numpy())
    V = np.mean(V, 0); con = np.array(con); trans = np.abs(np.diff(con, axis=0)).sum(axis=(0, 2)).mean() / 2 / (con.shape[0] * env.dt)
    print(f"{name:14s} {V[0]:7.3f} {V[1]:7.3f} {V[2]:6.2f} {100*falls/env.n/ (400*env.dt/20):5.0f} {100*con.all(2).mean():7.0f}% {trans:5.2f}")
