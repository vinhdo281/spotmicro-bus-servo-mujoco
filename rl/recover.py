"""Tự đứng dậy bằng thư viện chuyển động (tìm bằng CEM trong mô phỏng) + chuyển cho policy đứng/đi.
Máy trạng thái (dễ chạy trên MCU): đo vector trọng lực g (từ IMU) -> chọn chuyển động gần nhất -> phát cho tới khi up>0.9
(hoặc hết 4 s thì chọn lại) -> trả quyền cho policy đi.
    python recover.py runs/walk_retrain/model.pt --trials 300
"""
import sys, math, argparse, numpy as np, torch, mujoco
sys.path.insert(0, ".")
from ppo import ActorCritic
import os
_lib = os.environ.get("RECOVER_LIB")
if _lib:                                  # 1 chuyển động duy nhất (npy): dùng cho trạng thái nằm yên trên lưng
    ROLLS = {180: np.load(_lib)}
else:
    LIB = np.load(__file__.replace("recover.py", "recover_library.npz")); ROLLS = {int(k[4:]): LIB[k] for k in LIB.files}
VMAX, DT = 6.0, 0.02
STAND = np.load(__file__.replace('recover.py', 'standup_motion.npy'))      # 3 tư thế khóa + 3 thời lượng (standup_cem.py)
def stand_target(t):
    q = STAND[:36].reshape(3, 12); edges = np.cumsum(np.clip(STAND[36:39], 0.25, 1.6)); return q[min(int(np.searchsorted(edges, t)), 2)], edges[-1]
SEG = float(os.environ.get('RECOVER_SEG', 7.0))     # thời lượng 1 lần phát chuyển động (CEM tối ưu trong 7 s)

def gvec_for_roll(deg):                      # trọng lực trong khung thân khi thân quay quanh trục x góc deg
    h = math.radians(deg) / 2; q = np.array([math.cos(h), math.sin(h), 0, 0]); R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3).T @ np.array([0, 0, -1.0])
GREF = {k: gvec_for_roll(k) for k in ROLLS}

def pick(g, tried=None):                                               # chuyển động có hướng trọng lực gần nhất (phạt cái đã thử mà chưa được)
    tried = tried or {}
    return max(GREF, key=lambda k: GREF[k] @ g - 0.35 * tried.get(k, 0))

def target_of(p, t, lo, hi):
    amp, ph, off, f = p[:12], p[12:24], p[24:36], p[36]
    return np.clip(off + amp * np.sin(2 * math.pi * f * t + ph), lo, hi)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--trials", type=int, default=300); ap.add_argument("--noise", action="store_true"); ap.add_argument("--settle", type=float, default=1.0, help="giây giữ tư thế đứng (mở loop) sau khi lật, trước khi giao cho policy"); ap.add_argument("--wmax", type=float, default=1.0, help="chỉ giao khi |omega|<wmax rad/s")
    a = ap.parse_args(); rng = np.random.default_rng(7)
    ck = torch.load(a.model, map_location="cpu"); ac = ActorCritic(45, 12, tuple(ck["hidden"])); ac.load_state_dict(ck["model"]); ac.eval()
    m = mujoco.MjModel.from_xml_path("../sim/spotmicro_esp32_mujoco.xml"); d = mujoco.MjData(m)
    lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
    ok = 0; times = []; stood = 0; picks = {}
    for tr in range(a.trials):
        mujoco.mj_resetDataKeyframe(m, d, 0)
        q = rng.standard_normal(4); d.qpos[3:7] = q / np.linalg.norm(q); d.qpos[2] = 0.25; d.qvel[:] = 0; mujoco.mj_forward(m, d)
        tgt = np.zeros(12); last_a = np.zeros(12); t = 0.0; tried = {}; seg_t = 0.0; cur = None; reached = None; state = "recover"; t_stand = 0.0
        for _ in range(int(1.5 / DT)):                       # thả xuống, nằm yên (servo giữ tư thế đứng)
            tgt = np.clip(np.zeros(12), tgt - VMAX * DT, tgt + VMAX * DT); d.ctrl[:] = tgt
            for _ in range(10): mujoco.mj_step(m, d)
        while t < 24.0:
            R = d.xmat[1].reshape(3, 3); g = R.T @ np.array([0, 0, -1.0]); up = -g[2]
            if a.noise: g = g + rng.standard_normal(3) * 0.02
            if state == "recover":
                if up > 0.9 and np.linalg.norm(d.qvel[3:6]) < 1.5 and d.ncon >= 3: state = "standup"; reached = t; seg_t = 0.0   # thẳng + quay chậm + chạm đất (đừng chuyển khi đang lăn qua)
                else:
                    if cur is None or seg_t > SEG:
                        if cur is not None: tried[cur] = tried.get(cur, 0) + 1
                        cur = pick(g, tried); seg_t = 0.0; picks[cur] = picks.get(cur, 0) + 1
                    tgt = np.clip(target_of(ROLLS[cur], seg_t, lo, hi), tgt - VMAX * DT, tgt + VMAX * DT); seg_t += DT
            if state == "standup":
                want, total = stand_target(seg_t); tgt = np.clip(np.clip(want, lo, hi), tgt - VMAX * DT, tgt + VMAX * DT); seg_t += DT
                if seg_t > total + 1.0: state = "stand"; t_stand = t
            if state in ("standup", "stand") and up < 0.5:               # ngã lại -> lật tiếp
                state = "recover"; cur = None; reached = None
            if state == "settle":
                tgt = np.clip(np.zeros(12), tgt - VMAX * DT, tgt + VMAX * DT); seg_t += DT
                if seg_t >= a.settle and np.linalg.norm(d.qvel[3:6]) < a.wmax: state = "stand"; t_stand = t
                elif seg_t > a.settle + 3.0: state = "stand"; t_stand = t
            if state == "stand":
                gyro = d.qvel[3:6]; qj, qd = d.qpos[7:], d.qvel[6:]
                o = np.concatenate([g, gyro * .25, np.zeros(3), qj, qd * .05, last_a]).astype(np.float32)
                with torch.no_grad(): act = np.clip(ac.dist(torch.from_numpy(o)[None]).mean[0].numpy(), -1, 1)
                last_a = act; tgt = np.clip(np.clip(0.25 * act, tgt - VMAX * DT, tgt + VMAX * DT), lo, hi)
                if t - t_stand > 5.0: break
            d.ctrl[:] = tgt
            for _ in range(10): mujoco.mj_step(m, d)
            t += DT
        up = -(d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2]
        if reached is not None: ok += 1; times.append(reached)
        if reached is not None and up > 0.85 and d.qpos[2] > 0.15: stood += 1
    print(f"{a.trials} tư thế ngã ngẫu nhiên: thẳng thân được {100*ok/a.trials:.0f}% | thời gian lật TB {np.mean(times):.1f}s (trung vị {np.median(times):.1f}s) | đứng vững 5s sau đó {100*stood/a.trials:.0f}% | chọn: {picks}")
