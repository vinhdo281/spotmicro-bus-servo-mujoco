"""python train.py --envs 2048 --iters 1500 --out runs/walk_basic  (resume: --load runs/walk_basic/model.pt)"""
import argparse, os, time, math, torch
from torch.utils.tensorboard import SummaryWriter
from spot_env import SpotEnv, JumpEnv, BipedEnv, GaitEnv, BipedGaitEnv
from ppo import ActorCritic, PPO, make_mirror

p = argparse.ArgumentParser()
p.add_argument("--envs", type=int, default=2048); p.add_argument("--iters", type=int, default=1500)
p.add_argument("--horizon", type=int, default=24); p.add_argument("--out", default="runs/walk_basic")
p.add_argument("--hidden", default="256,256,128"); p.add_argument("--load", default=None)
p.add_argument("--task", default="loco", choices=["loco", "jump", "biped", "gait", "bgait"]); p.add_argument("--recover", type=float, default=0.0)
p.add_argument("--converge", type=float, default=0.0, help="dừng khi reward hội tụ: cải thiện < tỉ lệ này (vd 0.01=1%%) qua 2 cửa sổ liên tiếp; --iters là giới hạn trên")
p.add_argument("--win", type=int, default=100, help="cỡ cửa sổ (số vòng) để xét hội tụ"); p.add_argument("--min_iters", type=int, default=300)
p.add_argument("--init_std", type=float, default=0.5); p.add_argument("--ent", type=float, default=0.005); p.add_argument("--servo_vmax", type=float, default=6.0)
p.add_argument("--handoff", type=float, default=0.0); p.add_argument("--act_scale", type=float, default=0.25); p.add_argument("--reset_std", action="store_true"); p.add_argument("--hours", type=float, default=0.0, help="dừng sau N giờ (thay cho hội tụ)"); p.add_argument("--snap", type=int, default=500, help="lưu model_<it>.pt mỗi N vòng"); p.add_argument("--rand", type=float, default=1.0, help="mức ngẫu nhiên hoá miền (1=cũ, 2=rất mạnh)"); p.add_argument("--sym", type=float, default=0.0, help="hệ số loss đối xứng gương trái/phải của policy")
p.add_argument("--lock_sh", action="store_true", help="khóa servo vai khi chỉ tiến/lùi"); p.add_argument("--cmd_scale", type=float, default=1.0); p.add_argument("--episode", type=float, default=20.0)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True); dev = "cuda:0"
Env = {"loco": SpotEnv, "jump": JumpEnv, "biped": BipedEnv, "gait": GaitEnv, "bgait": BipedGaitEnv}[a.task]
env = Env(a.envs, dev, recover_frac=a.recover, cmd_scale=a.cmd_scale, episode_s=a.episode, servo_vmax=a.servo_vmax, act_scale=a.act_scale, rand=a.rand, lock_sh=a.lock_sh, **({'handoff_frac': a.handoff} if a.task == 'loco' else ({'handoff_frac': a.handoff, 'handoff_path': 'rearup_states.npz'} if a.task == 'bgait' else {})))
hidden = tuple(int(x) for x in a.hidden.split(","))
ac = ActorCritic(env.NUM_OBS, env.NUM_ACT, hidden, a.init_std).to(dev)
if a.load:                                         # copy weights; pad first layer if the obs got wider
    sd, new = torch.load(a.load)["model"], ac.state_dict()
    for k, v in sd.items():
        if new[k].shape == v.shape: new[k] = v
        elif v.dim() == 2 and new[k].shape[0] == v.shape[0]: new[k][:, :v.shape[1]] = v; new[k][:, v.shape[1]:] = 0
    ac.load_state_dict(new)
    if a.reset_std: ac.log_std.data[:] = math.log(a.init_std)          # model cũ có thể đã kẹt std ở mức kẹp
ppo = PPO(ac, ent=a.ent)
if a.sym > 0: ppo.mirror, ppo.sym = make_mirror(env.NUM_OBS, dev), a.sym
tb = SummaryWriter(a.out)
print("params:", sum(x.numel() for x in ac.actor.parameters()), "(actor)")
T, N = a.horizon, a.envs
obs = env.obs(); best = -1e9; t0 = time.time(); hist = []; stop = False
falls_acc = 0.0; rew_acc = 0.0; met_acc = 0.0
ep_r = torch.zeros(N, device=dev); ep_l = torch.zeros(N, device=dev); fin_r, fin_l = [], []
for it in range(a.iters):
    O = torch.zeros(T, N, env.NUM_OBS, device=dev); A = torch.zeros(T, N, 12, device=dev)
    L = torch.zeros(T, N, device=dev); R = torch.zeros(T, N, device=dev); V = torch.zeros(T, N, device=dev)
    D = torch.zeros(T, N, dtype=torch.bool, device=dev); TB = torch.zeros(T, N, device=dev)
    for t in range(T):
        with torch.no_grad():
            d = ac.dist(obs); act = d.sample(); v = ac.value(obs)
            lp = d.log_prob(act).sum(-1)
        o2, r, done, info = env.step(act)
        O[t], A[t], L[t], R[t], V[t], D[t] = obs, act, lp, r, v, done
        if info["timeout"].any():                      # bootstrap on time-out
            with torch.no_grad(): TB[t] = ac.value(o2) * info["timeout"].float()
        met_acc += env.metric.mean().item() if env.task_metric else r.mean().item()
        ep_r += r; ep_l += 1
        if done.any():
            fin_r += ep_r[done].tolist(); fin_l += ep_l[done].tolist(); ep_r[done] = 0; ep_l[done] = 0
        obs = o2; rew_acc += r.mean().item(); falls_acc += (done & ~info['timeout']).float().sum().item()
    with torch.no_grad(): lv = ac.value(obs)
    # timeout bootstrap: value of the post-reset obs is wrong, so use stored TB (gamma applied in gae)
    adv, ret = ppo.gae(R, V, D, lv, TB)
    st = ppo.update(O, A, L, adv, ret, V)
    mr = sum(fin_r) / max(1, len(fin_r)); ml = sum(fin_l) / max(1, len(fin_l)); fin_r, fin_l = [], []
    tb.add_scalar("rew_step", R.mean().item(), it); tb.add_scalar("task_metric", hist[-1] if hist else 0, it); tb.add_scalar("ep_len", ml, it); tb.add_scalar("lr", ppo.lr, it)
    tb.add_scalar("std", ac.log_std.exp().mean().item(), it)
    sps = (it + 1) * T * N / (time.time() - t0)
    if it % 10 == 0:
        print(f"it {it:5d} metric {(sum(hist[-10:])/max(1,len(hist[-10:]))):5.3f} rew/step {rew_acc/(T*10):6.3f} falls/10it {falls_acc:6.0f} len {ml:6.0f}/{env.max_steps} kl {st['kl']:.4f} lr {ppo.lr:.1e} std {ac.log_std.exp().mean():.2f} {sps:,.0f} sps", flush=True); rew_acc = 0.0; falls_acc = 0.0
    hist.append(met_acc / T); met_acc = 0.0
    if a.converge > 0 and it >= max(a.min_iters, 3 * a.win) and it % 10 == 0:
        W = a.win; w1, w2, w3 = (sum(hist[-W:]) / W, sum(hist[-2 * W:-W]) / W, sum(hist[-3 * W:-2 * W]) / W)
        gain1, gain2 = (w1 - w2) / abs(w1), (w2 - w3) / abs(w2)
        tb.add_scalar("conv_gain", gain1, it)
        if it % 50 == 0: print(f"   [hoi tu?] cua so TB: {w3:.3f} -> {w2:.3f} -> {w1:.3f} | tang {100*gain2:.2f}% , {100*gain1:.2f}% (nguong {100*a.converge:.1f}%)", flush=True)
        if abs(gain1) < a.converge and abs(gain2) < a.converge: stop = True
    if a.hours and time.time() - t0 > a.hours * 3600: stop = True; print(f'HET GIO: {a.hours} h tai vong {it}', flush=True)
    if a.snap and it > 0 and it % a.snap == 0: torch.save({'model': ac.state_dict(), 'hidden': hidden, 'act_scale': a.act_scale, 'lock_sh': a.lock_sh}, f'{a.out}/model_{it}.pt')
    if it % 50 == 0 or it == a.iters - 1 or stop:
        torch.save({"model": ac.state_dict(), "hidden": hidden, "act_scale": a.act_scale, "lock_sh": a.lock_sh}, f"{a.out}/model.pt")
    if stop:
        print(f"HOI TU tai vong {it}: reward/step {sum(hist[-a.win:]) / a.win:.3f}. Da luu {a.out}/model.pt", flush=True)
        open(f"{a.out}/CONVERGED", "w").write(str(it)); break
