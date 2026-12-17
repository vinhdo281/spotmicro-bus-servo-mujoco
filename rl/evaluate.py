"""GPU evaluation (deterministic policy, no noise/push):  python evaluate.py loco runs/walk_basic_earlystop/model.pt"""
import sys, torch
from spot_env import SpotEnv, JumpEnv, BipedEnv
from ppo import ActorCritic
task, path = sys.argv[1], sys.argv[2]
ck = torch.load(path); dev = "cuda:0"; N = 512
Env = {"loco": SpotEnv, "jump": JumpEnv, "biped": BipedEnv, "handoff": SpotEnv}[task]
import os
kw = dict(push=False, noise=False, randomize=False, servo_vmax=float(os.environ.get("VMAX", 6)))
def load(env):
    ac = ActorCritic(env.NUM_OBS, 12, tuple(ck["hidden"])).to(dev); ac.load_state_dict(ck["model"]); return ac
def run(env, ac, T, cmd=None, per_step=None):
    env.reset(torch.ones(env.n, dtype=torch.bool, device=dev)); o = env.obs(); stats = []
    for t in range(T):
        if cmd is not None: env.cmd[:] = torch.tensor(cmd, device=dev); env.t_cmd[:] = 1e9
        with torch.no_grad(): a = ac.dist(o).mean
        o, r, d, _ = env.step(a); stats.append((d.float().sum().item(),)) 
        if per_step: per_step(env, t)
    return env
if task == "loco":
    env = Env(N, dev, episode_s=1000, **kw); ac = load(env)
    print("lệnh (vx,vy,yaw) -> v_body(x,y), yaw_rate, % ngã")
    for c in [(0,0,0),(.3,0,0),(-.3,0,0),(0,.15,0),(0,-.15,0),(0,0,.6),(0,0,-.6),(.3,0,.4),(.4,0,0)]:
        env.fall_cnt = 0
        env.reset(torch.ones(N, dtype=torch.bool, device=dev)); o = env.obs(); fell = torch.zeros(N, dtype=torch.bool, device=dev); acc = torch.zeros(3, device=dev); n = 0
        for t in range(500):
            env.cmd[:] = torch.tensor(c, device=dev); env.t_cmd[:] = 1e9
            with torch.no_grad(): a = ac.dist(o).mean
            o, r, d, _ = env.step(a); fell |= d
            if t >= 150:
                from spot_env import quat_rot_inv
                vb = quat_rot_inv(env.qpos[:, 3:7], env.qvel[:, :3]); acc += torch.stack([vb[:, 0].mean(), vb[:, 1].mean(), env.qvel[:, 5].mean()]); n += 1
        print(c, "->", [round(x, 3) for x in (acc / n).tolist()], f"| ngã {100*fell.float().mean():.1f}%")
    if len(sys.argv) > 3: sys.exit()
    # recovery
    env = Env(N, dev, episode_s=1000, recover_frac=1.0, **kw); ac = load(env)
    env.reset(torch.ones(N, dtype=torch.bool, device=dev)); o = env.obs()
    for t in range(500):
        env.cmd[:] = 0; env.t_cmd[:] = 1e9
        with torch.no_grad(): a = ac.dist(o).mean
        o, r, d, _ = env.step(a)
        if t in (50, 150, 300, 499):
            up = (-env.grav()[:, 2]); print(f"recover t={t*env.dt:4.1f}s: thẳng đứng(up>0.85) {100*(up>0.85).float().mean():.0f}% | z TB {env.qpos[:,2].mean():.3f}")
elif task == "handoff":
    task = "loco"; Env = SpotEnv
    env = Env(N, dev, episode_s=1000, handoff_frac=1.0, **kw); ac = load(env)
    env.reset(torch.ones(N, dtype=torch.bool, device=dev)); o = env.obs(); fell = torch.zeros(N, dtype=torch.bool, device=dev); ok = torch.zeros(N, dtype=torch.bool, device=dev)
    for t in range(400):
        env.cmd[:] = 0; env.t_cmd[:] = 1e9
        with torch.no_grad(): a = ac.dist(o).mean
        o, r, d, _ = env.step(a); fell |= d
        up = -env.grav()[:, 2]; stood = (up > 0.85) & (env.qpos[:, 2] > 0.165)
        if t in (25, 50, 100, 200, 399): print(f"handoff t={t*env.dt:4.1f}s: đứng dậy được (z>0.165, thẳng) {100*stood.float().mean():.0f}% | từng bị reset/ngã {100*fell.float().mean():.0f}%")
elif task == "jump":
    env = Env(N, dev, episode_s=1000, **kw); ac = load(env); peaks = torch.zeros(N, device=dev); jumps = torch.zeros(N, device=dev); fell = torch.zeros(N, dtype=torch.bool, device=dev)
    env.reset(torch.ones(N, dtype=torch.bool, device=dev)); o = env.obs(); base = None
    for t in range(600):
        with torch.no_grad(): a = ac.dist(o).mean
        o, r, d, _ = env.step(a); fell |= d
        peaks = torch.maximum(peaks, env.qpos[:, 2])
        if t > 100: jumps = torch.maximum(jumps, (~(env.gx[:, env.foot_ids, 2] < 0.024)).all(1).float())
    print(f"đỉnh z TB {peaks.mean():.3f} m (đứng {env.h_stand:.3f}) -> nhảy cao thêm {1000*(peaks.mean()-env.h_stand):.0f} mm | max {peaks.max():.3f} | có pha bay cả 4 chân: {100*jumps.mean():.0f}% | ngã {100*fell.float().mean():.1f}%")
else:
    for sc, cmds in ((0.0, [(0,0,0)]), (1.0, [(0,0,0),(.15,0,0),(-.1,0,0),(0,0,.3)])):
        env = Env(N, dev, episode_s=1000, cmd_scale=sc, **kw); ac = load(env)
        for c in cmds:
            env.reset(torch.ones(N, dtype=torch.bool, device=dev)); o = env.obs(); fell = torch.zeros(N, dtype=torch.bool, device=dev); acc = torch.zeros(3, device=dev); n = 0
            for t in range(500):
                env.cmd[:] = torch.tensor(c, device=dev); env.t_cmd[:] = 1e9
                with torch.no_grad(): a = ac.dist(o).mean
                o, r, d, _ = env.step(a); fell |= d
                if t >= 150:
                    from spot_env import quat_rot_inv
                    vb = quat_rot_inv(env.qpos[:, 3:7], env.qvel[:, :3]); acc += torch.stack([-vb[:, 2].mean(), vb[:, 1].mean(), env.qvel[:, 3].mean()]); n += 1
            print(f"cmd_scale {sc} lệnh {c} -> (v_fwd, v_lat, yaw) {[round(x,3) for x in (acc/n).tolist()]} | ngã {100*fell.float().mean():.1f}%")
