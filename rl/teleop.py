"""Điều khiển robot bằng bàn phím trong cửa sổ MuJoCo (cửa sổ riêng, tự vẽ bằng GLFW).
    python teleop.py [--walk runs/walk_best_rand2.6/model.pt] [--biped runs/biped_stand_best/model.pt]
    python teleop.py --selftest        # chạy kịch bản phím tự động không cần cửa sổ, in kết quả

PHÍM (giữ để di chuyển, nhả là đứng):
  ↑ / ↓        tiến / lùi            ← / →        xoay trái / phải
  A / D        đi ngang trái / phải  (đi 4 chân; khi đứng 2 chân: ↑↓ tiến lùi, ←→ xoay)
  PHÍM TẮT:
  O  tự đi về chỗ + hướng ban đầu (cũng tự chạy sau khi đứng dậy)
  J  nhảy (đứng yên rồi bấm)        T  thả robot ngã ngẫu nhiên (rồi tự lật + đứng dậy)
  R  tự đứng dậy (khi đang ngã)     P  đẩy ngang (thử độ vững)
  U  bật 2 chân trước lên, đứng bằng 2 chân sau      H  đặt lại: đứng 4 chân
  V  bật/tắt nhiễu cảm biến + trễ 1 bước (chế độ khó)   G  hiện/ẩn hình va chạm
  C  camera bám robot / tự do       + / -  tăng / giảm tốc độ tối đa      Q hoặc Esc  thoát
  chuột: kéo trái = xoay camera, cuộn = zoom"""
import sys, os, math, time, argparse, numpy as np, torch, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
from ppo import ActorCritic

XML = os.path.join(HERE, "..", "sim", "spotmicro_esp32_mujoco.xml")
DT, V = 0.02, 6.0
Q0_BIP = np.zeros(12); Q0_BIP[[1, 4]] = .8; Q0_BIP[[2, 5]] = 1.4; Q0_BIP[[7, 10]] = 1.06; Q0_BIP[[8, 11]] = 1.08


def load_policy(path):
    ck = torch.load(path, map_location="cpu"); nobs = next(v.shape[1] for k, v in ck["model"].items() if v.dim() == 2)
    ac = ActorCritic(nobs, 12, tuple(ck["hidden"])); ac.load_state_dict(ck["model"]); ac.eval(); return ac, nobs, ck.get("act_scale", 0.25)


SHL = 0.12                                                 # giới hạn vai (rad) khi lật / đứng dậy
WN = 12.0                                                  # tần số lọc mượt tư thế đích (rad/s)
SH = [0, 3, 6, 9]                                          # servo trên cùng (vai/abduction) của 4 chân


class Teleop:
    def __init__(self, walk_path, biped_path, seed=0):
        self.m = mujoco.MjModel.from_xml_path(XML); self.d = mujoco.MjData(self.m)
        self.lo, self.hi = self.m.jnt_range[1:, 0], self.m.jnt_range[1:, 1]
        self.walk, self.walk_nobs, self.walk_act = load_policy(walk_path); self.lock_sh = bool(torch.load(walk_path, map_location='cpu').get('lock_sh', False))   # policy huấn luyện với vai bị khóa khi tiến/lùi
        self.bip, self.bip_nobs, self.bip_act = load_policy(biped_path)
        import recover as R; self.R = R
        import rearup_cem as RU; self.RU = RU
        P = np.load("rearup_motion.npy"); self.ru_ks = [RU.pose(P[4 * i:4 * i + 4]) for i in range(RU.NK)]; self.ru_edges = np.cumsum(np.clip(P[4 * RU.NK:], .1, 1.5))
        bj = np.load("jump_motion_v6.npy"); hf, kf, hr, kr, hf2, kf2, hr2, kr2, self.tc = bj; self.jc, self.je = RU.pose([hf, kf, hr, kr]), RU.pose([hf2, kf2, hr2, kr2])
        self.rec_lib = np.load("recover_motion_back.npy")
        self.rng = np.random.default_rng(seed); self.noise = False; self.speed = 1.0
        self.ff = [self.m.geom(f"col_{s}_foot").id for s in ("fl", "fr")]
        self.reset()

    # ---------------------------------------------------------------- trạng thái
    def reset(self):
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0); mujoco.mj_forward(self.m, self.d)
        self.tgt = np.zeros(12); self.last_a = np.zeros(12); self.phase = 0.0; self.mode = "walk"; self.t_mode = 0.0; self.cmd = np.zeros(3)
        self.buf = [np.zeros(12)]; self.msg = "đứng 4 chân"; self.sim_t = 0.0; self.tried = {}; self.cur = None
        self.home = np.array([self.d.qpos[0], self.d.qpos[1], self.yaw()]); self.need_home = False; self.hstage = "turn"
        self.prev_tgt = np.zeros(12); self.xs = np.zeros(12); self.vs = np.zeros(12); self.hold = np.zeros(12); self.blend_w = 1.0

    def set_mode(self, mode, msg=None):
        self.mode, self.t_mode = mode, 0.0
        if msg: self.msg = msg

    def yaw(self): R = self.d.xmat[1].reshape(3, 3); return math.atan2(R[1, 0], R[0, 0])

    def up(self): return -(self.d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2]
    def gvec(self): return self.d.xmat[1].reshape(3, 3).T @ np.array([0, 0, -1.0])

    # ---------------------------------------------------------------- phím tắt (gọi 1 lần mỗi lần bấm)
    def hotkey(self, k):
        k = k.lower()
        if k == "h": self.reset()
        elif k == "v": self.noise = not self.noise; self.msg = "nhiễu + trễ: " + ("BẬT" if self.noise else "tắt")
        elif k == "+": self.speed = min(1.5, self.speed + 0.1); self.msg = f"tốc độ tối đa x{self.speed:.1f}"
        elif k == "-": self.speed = max(0.3, self.speed - 0.1); self.msg = f"tốc độ tối đa x{self.speed:.1f}"
        elif k == "p":
            self.d.xfrc_applied[1, :3] = [0, 6.0 * (1 if self.rng.random() < .5 else -1), 0]; self.push_t = 0.15; self.msg = "đẩy ngang"
        elif k == "j" and self.mode == "walk" and self.up() > 0.9:
            self.set_mode("jump", "nhảy")
        elif k == "t":
            q = self.rng.standard_normal(4); self.d.qpos[3:7] = q / np.linalg.norm(q); self.d.qpos[2] = 0.25; self.d.qvel[:] = 0; mujoco.mj_forward(self.m, self.d)
            self.tgt = np.zeros(12); self.tried = {}; self.cur = None; self.set_mode("drop", "đã thả ngã -> tự đứng dậy")
        elif k == "r" and self.mode in ("walk", "drop") and self.up() < 0.5:
            self.tried = {}; self.cur = None; self.set_mode("flip", "tự lật")
        elif k == "o" and self.mode == "walk" and self.up() > 0.9:
            self.need_home = True; self.hstage = "turn"; self.set_mode("home", "tự đi về chỗ cũ (bấm phím mũi tên để dừng)")
        elif k == "u" and self.mode == "walk" and self.up() > 0.9:
            self.set_mode("rearup", "bật 2 chân trước lên")

    # ---------------------------------------------------------------- 1 bước 50 Hz
    def _rate(self, want):
        self.prev_tgt = self.tgt.copy()
        self.tgt = np.clip(np.clip(want, self.lo, self.hi), self.tgt - V * DT, self.tgt + V * DT)

    def _smooth_start(self):                                   # bắt đầu lọc mượt từ trạng thái đích hiện tại (vận tốc liên tục)
        self.xs = self.tgt.copy(); self.vs = (self.tgt - self.prev_tgt) / DT

    def _smooth(self, want):                                   # lọc bậc 2 tới hạn: vận tốc đích liên tục, không giật khi đổi keyframe
        want = self._shl(want); self.vs += (WN ** 2 * (want - self.xs) - 2 * WN * self.vs) * DT; self.xs = self.xs + self.vs * DT; self._rate(self.xs)

    def _shl(self, want):                                      # hạn chế vai khi lật / đứng dậy
        w = np.array(want, float); w[SH] = np.clip(w[SH], -SHL, SHL); return w

    def _policy_walk(self, cmd):
        d = self.d; g = self.gvec(); gy = d.qvel[3:6].copy(); q = d.qpos[7:].copy(); qd = d.qvel[6:].copy()
        if self.noise: g += self.rng.standard_normal(3) * .02; gy += self.rng.standard_normal(3) * .05; q += self.rng.standard_normal(12) * .005; qd += self.rng.standard_normal(12) * .15
        o = np.concatenate([g, gy * .25, cmd * [2, 2, .25], q, qd * .05, self.last_a])
        if self.walk_nobs == 47: o = np.append(o, [math.sin(2 * math.pi * self.phase), math.cos(2 * math.pi * self.phase)])
        with torch.no_grad(): a = np.clip(self.walk.dist(torch.from_numpy(o.astype(np.float32))[None]).mean[0].numpy(), -1, 1)
        if np.any(cmd) or not getattr(self, 'freeze_idle', True): self.phase = (self.phase + (1.6 + 2.0 * math.hypot(cmd[0], cmd[1], 0.5 * cmd[2])) * DT) % 1
        else:                                                                  # lệnh = 0: để đồng hồ bước chạy tới tư thế đối xứng (pha 0 hoặc 0.5) rồi dừng -> hết dập dình 1.6 Hz
            r = self.phase * 2
            if abs(r - round(r)) > 1e-6: self.phase = (min(math.ceil(r) / 2, self.phase + 1.6 * DT)) % 1
            else: self.phase = round(r) / 2 % 1
        self.last_a = a
        if self.noise: self.buf.append(a); a = self.buf.pop(0)          # trễ 1 bước
        else: self.buf = [a]
        aa = a.copy()
        if self.lock_sh and abs(cmd[1]) < 1e-6 and abs(cmd[2]) < 1e-6: aa[SH] = 0.0   # khóa servo vai khi chỉ tiến/lùi
        pt = self.walk_act * aa
        if self.blend_w < 1.0: pt = self.blend_w * pt + (1 - self.blend_w) * self.hold    # vào policy từ từ (không giật)
        self._rate(pt)

    def _policy_biped(self, cmd):
        d = self.d; g = self.gvec(); gy = d.qvel[3:6].copy(); q = d.qpos[7:].copy(); qd = d.qvel[6:].copy()
        if self.noise: g += self.rng.standard_normal(3) * .02; gy += self.rng.standard_normal(3) * .05; q += self.rng.standard_normal(12) * .005; qd += self.rng.standard_normal(12) * .15
        o = np.concatenate([g, gy * .25, cmd * [2, 2, .25], q - Q0_BIP, qd * .05, self.last_a]).astype(np.float32)
        with torch.no_grad(): a = np.clip(self.bip.dist(torch.from_numpy(o)[None]).mean[0].numpy(), -1, 1)
        self.last_a = a; aa = a.copy()
        if getattr(self, "bip_lock", True) and abs(cmd[2]) < 1e-6: aa[SH] = 0.0              # 2 chân: chỉ dùng vai khi xoay
        self._rate(Q0_BIP + self.bip_act * aa)

    def _home_cmd(self):
        """Lệnh [vx,vy,yaw] để đi về vị trí + hướng ban đầu; None khi đã tới. Chỉ ra lệnh xoay HOẶC tiến (vai chỉ hoạt động khi xoay)."""
        wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
        dx, dy = self.home[0] - self.d.qpos[0], self.home[1] - self.d.qpos[1]; dist = math.hypot(dx, dy); yaw = self.yaw()
        if dist > 0.05:
            err = wrap(math.atan2(dy, dx) - yaw)
            if self.hstage == "turn" and abs(err) < 0.15: self.hstage = "go"
            elif self.hstage == "go" and abs(err) > 0.6: self.hstage = "turn"
            if self.hstage == "turn": return np.array([0, 0, float(np.clip(1.5 * err, -0.6, 0.6)) if abs(err) > 0.08 else 0.0])
            return np.array([min(0.3, 0.12 + 0.8 * dist), 0, float(np.clip(1.0 * err, -0.3, 0.3)) if abs(err) > 0.2 else 0.0])
        yerr = wrap(self.home[2] - yaw)
        if abs(yerr) > 0.08: return np.array([0, 0, float(np.clip(1.5 * yerr, -0.6, 0.6)) if abs(yerr) > 0.08 else 0.0])
        return None

    def step(self, keys):
        """keys: dict {'up','down','left','right','a','d'} -> bool (đang giữ)."""
        d = self.d; self.t_mode += DT; self.sim_t += DT
        if getattr(self, "push_t", 0) > 0:
            self.push_t -= DT
            if self.push_t <= 0: d.xfrc_applied[1, :3] = 0
        s = self.speed
        fwd = (keys.get("up", 0) - keys.get("down", 0)); turn = (keys.get("left", 0) - keys.get("right", 0)); side = (keys.get("a", 0) - keys.get("d", 0))
        mode = self.mode; up = self.up()
        if mode == "walk":
            self.cmd = np.array([0.3 * s if fwd > 0 else (-0.3 * s if fwd < 0 else 0), 0.15 * s * side, 0.6 * s * turn])
            if up < 0.5: self.msg = "đã ngã! bấm R để tự đứng dậy"; self.cmd[:] = 0
            self._policy_walk(self.cmd)
        elif mode == "biped":
            self.cmd = np.array([0.12 * s * fwd, 0, 0.3 * s * turn]); self._policy_biped(self.cmd)
            if self.gvec()[0] > -0.5: self.msg = "đã đổ — bấm H để đặt lại"
        elif mode == "jump":
            t = self.t_mode; want = np.zeros(12) if t < 0.8 else (self.jc if t - 0.8 < self.tc else (self.ex_pose(t)))
            self._rate(want)
            if t > 3.0: self.last_a[:] = 0; self.phase = 0.0; self.buf = [np.zeros(12)]; self.set_mode("walk", "đứng 4 chân")
        elif mode == "drop":
            self._rate(np.zeros(12))
            if self.t_mode > 1.5: self.set_mode("flip", "tự lật")
        elif mode == "flip":
            R = self.R; g = self.gvec(); upv = -g[2]
            if upv > 0.9 and np.linalg.norm(d.qvel[3:6]) < 1.5 and d.ncon >= 3: self._smooth_start(); self.set_mode("standup", "đứng dậy")
            else:
                if self.cur is None or self.t_mode > R.SEG:
                    if self.cur is not None: self.tried[self.cur] = self.tried.get(self.cur, 0) + 1
                    self.cur = 180; self.t_mode = 0.0
                self._rate(self._shl(R.target_of(self.rec_lib, self.t_mode, self.lo, self.hi)))
        elif mode == "standup":
            want, total = self.R.stand_target(self.t_mode); self._smooth(want)
            if up < 0.5: self.set_mode("flip", "ngã lại -> lật tiếp"); self.cur = None
            elif self.t_mode > total + 1.0: self.last_a[:] = 0; self.phase = 0.0; self.buf = [np.zeros(12)]; self.hold = self.tgt.copy(); self.blend_w = 0.0; self.need_home = True; self.set_mode("settle", "giữ thăng bằng")
        elif mode == "settle":
            x = min(1.0, self.t_mode / 1.5); self.blend_w = x * x * (3 - 2 * x); self._policy_walk(np.zeros(3))
            if up < 0.5: self.set_mode("flip", "ngã lại -> lật tiếp"); self.cur = None
            elif self.t_mode > 1.8:
                self.blend_w = 1.0
                if self.need_home: self.hstage = "turn"; self.set_mode("home", "tự đi về chỗ cũ (bấm phím mũi tên để dừng)")
                else: self.set_mode("walk", "đứng 4 chân — điều khiển được")
        elif mode == "home":
            cmd = self._home_cmd()
            if any(keys.get(k, 0) for k in ("up", "down", "left", "right", "a", "d")) or self.t_mode > 45: self.need_home = False; self.set_mode("walk", "đứng 4 chân — điều khiển được")
            elif cmd is None: self.need_home = False; self.set_mode("walk", "đã về chỗ cũ")
            else:
                self.cmd = cmd; self._policy_walk(cmd)
                if up < 0.5: self.set_mode("flip", "ngã lại -> lật tiếp"); self.cur = None
        elif mode == "rearup":
            ts = self.t_mode - getattr(self, "prep", 0.6)                                  # 0.6 s đầu: về tư thế đứng chuẩn (zeros) rồi mới chạy kịch bản
            want = np.zeros(12) if ts < 0 else self.ru_ks[int(np.searchsorted(self.ru_edges, ts, side="right"))]; self._rate(want)
            g = self.gvec(); gerr = ((g - self.RU.G_T) ** 2).sum()
            if ts > 0.5 and gerr < 0.1 and d.qpos[2] > 0.3 and min(d.geom_xpos[i][2] for i in self.ff) > 0.08 and np.linalg.norm(d.qvel[3:6]) < getattr(self, "om", 1.5):
                self.last_a[:] = 0; self.set_mode("biped", "đứng 2 chân sau — ↑↓ tiến lùi, ←→ xoay"); self._policy_biped(np.zeros(3))   # policy hành động ngay bước giao
            elif ts > 2.6: self.msg = "bật chân trước thất bại — bấm H"; self.mode = "dead"
        d.ctrl[:] = self.tgt
        for _ in range(10): mujoco.mj_step(self.m, d)

    def ex_pose(self, t):
        return self.je if t - 0.8 < self.tc + 0.6 else np.zeros(12)


# ====================================================================== chạy
def selftest(tp):
    def run(seconds, keys): [tp.step(keys) for _ in range(int(seconds / DT))]
    def body_v(): R = tp.d.xmat[1].reshape(3, 3); return R.T @ tp.d.qvel[:3]
    print("1) đứng yên 2 s: up=%.2f z=%.3f" % (tp.up(), tp.d.qpos[2]), flush=True); run(2, {})
    for name, keys, exp in (("↑ tiến", {"up": 1}, "vx>0.2"), ("↓ lùi", {"down": 1}, "vx<-0.2"), ("A ngang trái", {"a": 1}, "vy>0.08"), ("D ngang phải", {"d": 1}, "vy<-0.08"), ("← xoay trái", {"left": 1}, "yaw>0.4"), ("→ xoay phải", {"right": 1}, "yaw<-0.4")):
        run(2, keys); vs = []
        for _ in range(100): tp.step(keys); vs.append(np.append(body_v(), tp.d.qvel[5]))
        v = np.mean(vs, 0); print(f"2) {name}: vx={v[0]:.2f} vy={v[1]:.2f} yaw={v[3]:.2f} (mong đợi {exp}) up={tp.up():.2f}", flush=True)
    run(2, {}); tp.hotkey("j"); run(3.6, {}); print("3) nhảy xong: mode=%s up=%.2f z=%.3f" % (tp.mode, tp.up(), tp.d.qpos[2]), flush=True)
    ok = 0; res = []
    for k in range(6):
        tp.hotkey("t"); mx = 0.0; jerk = 0.0; n = 0
        for _ in range(int(60 / DT)):
            tp.step({}); mx = max(mx, np.abs(tp.d.qpos[7:][SH]).max() if tp.mode in ("flip", "standup") else 0); jerk = max(jerk, np.abs(tp.tgt - tp.prev_tgt).max() / DT if tp.mode in ("standup", "settle") else 0)
            if tp.mode == "walk" and tp.t_mode > 0.3: break
        dist = np.hypot(*(tp.d.qpos[:2] - tp.home[:2])); ye = abs((tp.home[2] - tp.yaw() + math.pi) % (2 * math.pi) - math.pi)
        ok += (tp.mode == "walk" and tp.up() > 0.9 and tp.d.qpos[2] > 0.15 and dist < 0.15); res.append((round(dist, 2), round(ye, 2), round(mx, 2), round(jerk, 1), round(tp.sim_t, 0)))
    print(f"4) thả ngã ngẫu nhiên + tự đứng dậy + tự về chỗ cũ: {ok}/6 (mode cuối {tp.mode}) [lệch vị trí m, lệch hướng rad, vai max rad, tốc độ đích max standup/settle rad/s, t]: {res}", flush=True)
    tp.reset(); run(1.5, {}); tp.hotkey("u"); run(3.0, {}); print("5) bật 2 chân trước: mode=%s z=%.3f" % (tp.mode, tp.d.qpos[2]), flush=True)
    run(5, {}); print("   giữ 5 s: mode=%s z=%.3f" % (tp.mode, tp.d.qpos[2]), flush=True)
    x0 = tp.d.qpos[:2].copy(); run(5, {"up": 1}); R = tp.d.xmat[1].reshape(3, 3); print("   ↑ 5 s (2 chân): mode=%s z=%.3f dịch %.2f m" % (tp.mode, tp.d.qpos[2], np.linalg.norm(tp.d.qpos[:2] - x0)), flush=True)
    tp.hotkey("h"); run(1.0, {}); print("6) H đặt lại: mode=%s up=%.2f" % (tp.mode, tp.up()), flush=True)
    tp.hotkey("v"); run(1.0, {"up": 1}); run(5, {"up": 1}); print("7) bật nhiễu+trễ rồi tiến 5 s: up=%.2f" % tp.up(), flush=True)


def gui(tp):
    import glfw
    if not glfw.init(): raise SystemExit("không khởi tạo được GLFW")
    win = glfw.create_window(1280, 800, "Spot — điều khiển bàn phím", None, None); glfw.make_context_current(win); glfw.swap_interval(1)
    m, d = tp.m, tp.d
    scn = mujoco.MjvScene(m, maxgeom=6000); cam = mujoco.MjvCamera(); opt = mujoco.MjvOption(); pert = mujoco.MjvPerturb()
    con = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    mujoco.mjv_defaultFreeCamera(m, cam); cam.distance, cam.azimuth, cam.elevation = 0.9, 135, -22
    st = dict(follow=True, drag=False, last=(0, 0), colshow=False, quit=False)
    KEYS = {"up": glfw.KEY_UP, "down": glfw.KEY_DOWN, "left": glfw.KEY_LEFT, "right": glfw.KEY_RIGHT, "a": glfw.KEY_A, "d": glfw.KEY_D}

    def on_key(w, key, sc, action, mods):
        if action != glfw.PRESS: return
        if key in (glfw.KEY_ESCAPE, glfw.KEY_Q): st["quit"] = True
        elif key == glfw.KEY_C: st["follow"] = not st["follow"]
        elif key == glfw.KEY_G:
            st["colshow"] = not st["colshow"]; opt.geomgroup[3] = opt.geomgroup[4] = int(st["colshow"])
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD): tp.hotkey("+")
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT): tp.hotkey("-")
        elif key == glfw.KEY_BACKSPACE: tp.hotkey("h")
        else:
            name = glfw.get_key_name(key, sc)
            if name and name.lower() in "jtrpuhvo": tp.hotkey(name)
    def on_mouse(w, x, y):
        if st["drag"]: cam.azimuth -= (x - st["last"][0]) * 0.4; cam.elevation = float(np.clip(cam.elevation - (y - st["last"][1]) * 0.4, -89, 10))
        st["last"] = (x, y)
    def on_btn(w, b, a, mods):
        if b == glfw.MOUSE_BUTTON_LEFT: st["drag"] = a == glfw.PRESS
    def on_scroll(w, dx, dy): cam.distance = float(np.clip(cam.distance * (0.9 ** dy), 0.3, 6))
    glfw.set_key_callback(win, on_key); glfw.set_cursor_pos_callback(win, on_mouse); glfw.set_mouse_button_callback(win, on_btn); glfw.set_scroll_callback(win, on_scroll)
    HELP = ("↑↓ tiến/lùi  ←→ xoay  A/D đi ngang\nJ nhảy  T thả ngã (tự đứng dậy)  R đứng dậy  P đẩy\nU bật 2 chân trước (đứng 2 chân sau)  O về chỗ cũ\nH đặt lại  V nhiễu+trễ  G hiện va chạm  C camera\n+/- tốc độ   Q thoát   chuột: kéo=xoay, cuộn=zoom").replace("↑↓", "UP/DOWN").replace("←→", "LEFT/RIGHT")
    # font mặc định của mjr không có dấu tiếng Việt/mũi tên -> bỏ dấu cho phần chữ hiển thị
    import unicodedata
    ascii_ = lambda s: unicodedata.normalize("NFD", s).replace("đ", "d").replace("Đ", "D").encode("ascii", "ignore").decode()
    t_last = time.perf_counter(); acc = 0.0; fps_t = t_last; frames = 0; fps = 0.0
    while not glfw.window_should_close(win) and not st["quit"]:
        glfw.poll_events(); now = time.perf_counter(); acc += min(now - t_last, 0.1); t_last = now
        keys = {k: int(glfw.get_key(win, c) == glfw.PRESS) for k, c in KEYS.items()}
        n = 0
        while acc >= DT and n < 5: tp.step(keys); acc -= DT; n += 1
        if st["follow"]: cam.lookat[:] = d.qpos[:3] * 0.2 + cam.lookat * 0.8
        w, h = glfw.get_framebuffer_size(win); rect = mujoco.MjrRect(0, 0, w, h)
        mujoco.mjv_updateScene(m, d, opt, pert, cam, mujoco.mjtCatBit.mjCAT_ALL, scn); mujoco.mjr_render(rect, scn, con)
        info = f"che do: {tp.mode}\n{ascii_(tp.msg)}\ncmd vx={tp.cmd[0]:+.2f} vy={tp.cmd[1]:+.2f} yaw={tp.cmd[2]:+.2f}\ntoc do x{tp.speed:.1f}  nhieu+tre: {'BAT' if tp.noise else 'tat'}\nz={d.qpos[2]:.3f} up={tp.up():.2f}  fps {fps:.0f}"
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, rect, ascii_(HELP), "", con)
        mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_BIG, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, rect, info, "", con)
        glfw.swap_buffers(win); frames += 1
        if now - fps_t > 0.5: fps = frames / (now - fps_t); frames = 0; fps_t = now
    glfw.terminate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--walk", default="runs/walk_best_rand2.6/model.pt"); ap.add_argument("--biped", default="runs/biped_stand_best/model.pt"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(); tp = Teleop(a.walk, a.biped)
    selftest(tp) if a.selftest else gui(tp)
