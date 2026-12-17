"""Đứng 4 chân -> bật 2 chân trước lên (kịch bản rearup_motion.npy) -> giao cho policy biped giữ/đi bằng 2 chân sau.
    python rearup_test.py runs/biped_stand_best/model.pt [--cmd 0.1 0 0] [--trials 20] [--noise] [--view]
Giao khi: thân dựng (gerr<0.1), z>0.3, chân trước cao >0.08, |omega|<1.5 (hoặc hết giờ kịch bản)."""
import sys, math, argparse, time, numpy as np, torch, mujoco
sys.path.insert(0, "."); from ppo import ActorCritic
import rearup_cem as R
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--cmd", type=float, nargs=3, default=[0, 0, 0]); ap.add_argument("--trials", type=int, default=20)
ap.add_argument("--noise", action="store_true"); ap.add_argument("--view", action="store_true"); ap.add_argument("--motion", default="rearup_motion.npy"); ap.add_argument("--hold", type=float, default=8.0); ap.add_argument("--jump", action="store_true", help="nhảy tại chỗ (jump_motion_v6) trước, tiếp đất rồi mới bật 2 chân trước lên")
a = ap.parse_args(); rng = np.random.default_rng(0)
ck = torch.load(a.model, map_location="cpu"); NOBS = next(v.shape[1] for k, v in ck["model"].items() if v.dim() == 2); ac = ActorCritic(NOBS, 12, tuple(ck["hidden"])); ac.load_state_dict(ck["model"]); ac.eval()
m = mujoco.MjModel.from_xml_path(R.XML); d = mujoco.MjData(m); lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
P = np.load(a.motion); NK = R.NK; ks = [R.pose(P[4 * i:4 * i + 4]) for i in range(NK)]; edges = np.cumsum(np.clip(P[4 * NK:], .1, 1.5))
Q0 = np.zeros(12); Q0[[1, 4]] = .8; Q0[[2, 5]] = 1.4; Q0[[7, 10]] = 1.06; Q0[[8, 11]] = 1.08
ff = [m.geom(f"col_{s}_foot").id for s in ("fl", "fr")]; base_fr = m.geom_friction.copy(); DT, V = 0.02, 6.0
cmd = np.array(a.cmd)

def run(v=None):
    m.geom_friction[:] = base_fr * (rng.uniform(0.6, 1.4) if a.noise else 1.0)
    mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d); tgt = np.zeros(12); last_a = np.zeros(12); state = "script"; t = 0.0; t_h = None; fell = None; phase = 0.0; x2 = None; vlog = []
    if a.jump:                                              # đứng 0.8 s -> crouch -> duỗi bật -> tiếp đất, đứng yên 1.2 s
        hf, kf, hr, kr, hf2, kf2, hr2, kr2, tc = np.load("jump_motion_v6.npy")
        pz = lambda x1, x2, x3, x4: R.pose([x1, x2, x3, x4]); cr, ex = pz(hf, kf, hr, kr), pz(hf2, kf2, hr2, kr2)
        for k in range(int(3.0 / DT)):
            tj = k * DT; want = np.zeros(12) if tj < 0.8 else (cr if tj - 0.8 < tc else (ex if tj - 0.8 < tc + 0.6 else np.zeros(12)))
            tgt = np.clip(np.clip(want, lo, hi), tgt - V * DT, tgt + V * DT); d.ctrl[:] = tgt
            for _ in range(10): mujoco.mj_step(m, d)
            if v is not None: v.sync(); time.sleep(DT)
        if -(d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2] < 0.8: return None, 0.0, 0.0, d.qpos[:3].copy(), 0.0    # nhảy xong mà ngã
    while t < 3.0 + a.hold:
        t0 = time.time(); Rm = d.xmat[1].reshape(3, 3); g = Rm.T @ np.array([0, 0, -1.0]); gerr = ((g - R.G_T) ** 2).sum()
        if state == "script":
            want = ks[int(np.searchsorted(edges, t, side="right"))]; tgt = np.clip(np.clip(want, lo, hi), tgt - V * DT, tgt + V * DT)
            if t > 0.5 and gerr < 0.1 and d.qpos[2] > 0.3 and min(d.geom_xpos[i][2] for i in ff) > 0.08 and np.linalg.norm(d.qvel[3:6]) < 1.5: state = "policy"; t_h = t
            elif t > 2.5: break
        if state == "policy":
            gg = g + (rng.standard_normal(3) * .02 if a.noise else 0); gy = d.qvel[3:6] + (rng.standard_normal(3) * .05 if a.noise else 0)
            q = d.qpos[7:] + (rng.standard_normal(12) * .005 if a.noise else 0); qd = d.qvel[6:] + (rng.standard_normal(12) * .15 if a.noise else 0)
            o = np.concatenate([gg, gy * .25, cmd * [2, 2, .25], q - Q0, qd * .05, last_a])
            if NOBS == 47: o = np.append(o, [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]); phase = (phase + (1.4 + 3.0 * math.hypot(cmd[0], cmd[1], .5 * cmd[2])) * DT) % 1
            o = o.astype(np.float32)
            with torch.no_grad(): act = np.clip(ac.dist(torch.from_numpy(o)[None]).mean[0].numpy(), -1, 1)
            last_a = act; tgt = np.clip(np.clip(Q0 + .25 * act, tgt - V * DT, tgt + V * DT), lo, hi)
            if gerr > 0.7 or d.qpos[2] < 0.25: fell = t; break
            if t - t_h > 2.0: vlog.append(-(Rm.T @ d.qvel[:3])[2])           # tiến = trục -Z thân
        d.ctrl[:] = tgt
        for _ in range(10): mujoco.mj_step(m, d)
        t += DT
        if v is not None: v.sync(); time.sleep(max(0, DT - (time.time() - t0)))
    return t_h, fell, t, d.qpos[:3].copy(), (np.mean(vlog) if vlog else 0.0)

if a.view:
    import mujoco.viewer
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running(): print(run(v)); time.sleep(1)
else:
    res = [run() for _ in range(a.trials)]; ok = [r for r in res if r[0] is not None and r[1] is None]
    print(f"{a.trials} lần: giao được cho policy {sum(r[0] is not None for r in res)}, đứng vững {a.hold:.0f}s sau đó {len(ok)}/{a.trials} | giao lúc TB {np.mean([r[0] for r in res if r[0] is not None]) if any(r[0] is not None for r in res) else float('nan'):.2f}s | ngã lúc {[None if r[1] is None else round(r[1], 1) for r in res][:10]}")
    if ok: print("vị trí cuối TB x,y,z =", np.round(np.mean([r[3] for r in ok], 0), 2), "| vận tốc tiến TB sau 2s: %.3f m/s" % np.mean([r[4] for r in ok]))
