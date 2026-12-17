"""GPU-vectorised SpotMicro envs (mujoco_warp).

SpotEnv   : stand / walk / turn on 4 legs  (+ self-recovery from random orientation, recover_frac>0)
JumpEnv   : SpotEnv + 1 extra obs (jump flag) -> vertical jump on command
BipedEnv  : stand / walk on the 2 hind legs (separate policy)

obs (45) = gravity_body(3) gyro*0.25(3) cmd(3) q-q0(12) qd*0.05(12) last_action(12)   [JumpEnv: +jump flag = 46]
action (12) in [-1,1] -> target = q0 + ACT_SCALE*a, rate-limited (servo speed limit), position actuators (kp=22).
Joint order: fl, fr, rl, rr x (shoulder, hip, knee)  (same as XML actuators).
Domain randomisation: floor/foot friction, push, obs noise, joint zero-offset, 1-step action delay.
"""
import os, math, mujoco, torch, warp as wp, mujoco_warp as mjw

wp.config.quiet = True
XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sim", "spotmicro_esp32_mujoco.xml")
FOOT_R = 0.016


def quat_rot_inv(q, v):  # q (N,4) wxyz, rotate v from world into body frame
    w, x, y, z = q[:, 0:1], q[:, 1:2], q[:, 2:3], q[:, 3:4]
    qv = -torch.cat([x, y, z], 1)
    t = 2 * torch.cross(qv, v, dim=1)
    return v + w * t + torch.cross(qv, t, dim=1)


def quat_mul(a, b):
    w1, x1, y1, z1 = a.unbind(1); w2, x2, y2, z2 = b.unbind(1)
    return torch.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                        w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], 1)


def quat_from_yaw(yaw):
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], 1)


def rand_quat(k, dev):
    q = torch.randn(k, 4, device=dev)
    return q / q.norm(dim=1, keepdim=True)


SHOULDER = [0, 3, 6, 9]


class SpotEnv:
    NUM_OBS, NUM_ACT = 45, 12
    task_metric = True
    CMD_LO, CMD_HI = (-0.4, -0.2, -0.8), (0.5, 0.2, 0.8)
    ZERO_FRAC = 0.15

    def __init__(self, num_envs=2048, device="cuda:0", decimation=10, act_scale=0.25, servo_vmax=6.0,
                 episode_s=20.0, push=True, randomize=True, noise=True, recover_frac=0.0, cmd_scale=1.0,
                 solver_iters=20, seed=0, handoff_frac=0.0, handoff_path=None, rand=1.0, lock_sh=False):
        torch.manual_seed(seed)
        self.n, self.dev, self.dec = num_envs, device, decimation
        self.lock_sh = lock_sh                            # khóa servo vai (abduction, trên cùng) khi chỉ tiến/lùi: chân chỉ xoay quanh hông (hip+knee)
        self.rand = rand                                  # mức ngẫu nhiên hoá (1.0 = như cũ; >1 = mạnh hơn: ma sát, đẩy, nhiễu, trễ, khối lượng, servo)
        self.act_scale, self.push, self.noise, self.recover_frac = act_scale, push, noise, recover_frac
        self.handoff_frac = handoff_frac
        if handoff_frac > 0:                              # trạng thái 'vừa lật xong' từ recover.py (collect_handoff.py)
            import numpy as np
            hp = handoff_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "handoff_states.npz")
            hz = np.load(hp); self.h_qpos = torch.tensor(hz["qpos"], dtype=torch.float32, device=device)
            self.h_qvel = torch.tensor(hz["qvel"], dtype=torch.float32, device=device)
        self.dt = decimation * 0.002
        self.max_steps = int(episode_s / self.dt)
        self.vmax_step = servo_vmax * self.dt            # rad per policy step (servo speed limit)
        wp.init()
        mjm = mujoco.MjModel.from_xml_path(XML)
        mjm.opt.iterations, mjm.opt.ls_iterations = solver_iters, 15
        mjd = mujoco.MjData(mjm); mujoco.mj_resetDataKeyframe(mjm, mjd, 0); mujoco.mj_forward(mjm, mjd)
        self.mjm = mjm
        self.m = mjw.put_model(mjm)
        if randomize:                                    # per-world friction (batched model field)
            fr = wp.to_torch(self.m.geom_friction)       # (1, ngeom, 3)
            sc = (1 + (torch.rand(num_envs, 1, 1, device=device) * 2 - 1) * 0.7 * rand).clamp(0.15, 2.5)   # rand=1: 0.3x .. 1.7x
            self.m.geom_friction = wp.from_torch((fr * sc).contiguous(), dtype=wp.vec3)
            self.fric_scale = sc.squeeze()
            if rand > 1.0:                               # ngẫu nhiên động lực học theo từng world: khối lượng thân, kp/kv servo, giảm chấn khớp
                r = rand - 1.0
                def bat(name, f):
                    a = getattr(self.m, name); x = wp.to_torch(a); y = x.expand(num_envs, *x.shape[1:]).clone() * f
                    setattr(self.m, name, wp.from_torch(y.contiguous(), dtype=a.dtype))
                U = lambda lo, hi, *sh: lo + (hi - lo) * torch.rand(*sh, device=device)
                mf = torch.ones(num_envs, 14, device=device); mf[:, 1] = U(1 - 0.3 * r, 1 + 0.4 * r, num_envs)        # thân (+pin/tải) -30%..+40% ở rand=2
                bat("body_mass", mf); bat("body_inertia", mf[:, :, None])
                kpf = U(1 - 0.25 * r, 1 + 0.25 * r, num_envs, 1); kvf = U(1 - 0.3 * r, 1 + 0.3 * r, num_envs, 1)
                gp = torch.ones(num_envs, 12, 10, device=device); gp[:, :, 0] = kpf; bat("actuator_gainprm", gp)
                bp = torch.ones(num_envs, 12, 10, device=device); bp[:, :, 1] = kpf; bp[:, :, 2] = kvf; bat("actuator_biasprm", bp)
                bat("dof_damping", U(1 - 0.5 * r, 1 + 1.0 * r, num_envs, 1))
        try: self.m.opt.warn_overflow = 0
        except Exception: pass
        self.d = mjw.put_data(mjm, mjd, nworld=num_envs, naconmax=num_envs * 48, njmax=200)
        for _ in range(2): mjw.step(self.m, self.d)
        with wp.ScopedCapture() as cap:
            for _ in range(decimation): mjw.step(self.m, self.d)
        self.graph = cap.graph
        self.qpos, self.qvel = wp.to_torch(self.d.qpos), wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.gx = wp.to_torch(self.d.geom_xpos)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)
        self.qfrc = wp.to_torch(self.d.qfrc_actuator)
        foot_ids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, f"col_{l}_foot") for l in ("fl", "fr", "rl", "rr")]
        self.foot_ids = torch.tensor(foot_ids, device=device)
        self.lo = torch.tensor(mjm.jnt_range[1:, 0], dtype=torch.float32, device=device)
        self.hi = torch.tensor(mjm.jnt_range[1:, 1], dtype=torch.float32, device=device)
        self.h0 = float(mjd.qpos[2]); self.h_stand = 0.185
        self.q0 = torch.zeros(12, device=device)         # stand pose = keyframe (all zeros)
        self.setup_task(mjm)
        f = lambda *a: torch.zeros(*a, device=device)
        self.last_a, self.target = f(self.n, 12), f(self.n, 12)
        self.cmd, self.t_cmd = f(self.n, 3), f(self.n)
        self.qbias, self.delay = f(self.n, 12), torch.zeros(self.n, dtype=torch.long, device=device)
        self.hist2, self.again = f(self.n, 12), torch.ones(self.n, 1, device=device)
        self.steps = torch.zeros(self.n, dtype=torch.long, device=device)
        self.air = f(self.n, 4)
        self.prev_up = f(self.n); self.metric = f(self.n)
        self.cmd_lo = torch.tensor(self.CMD_LO, device=device) * cmd_scale
        self.cmd_hi = torch.tensor(self.CMD_HI, device=device) * cmd_scale
        self.reset(torch.ones(self.n, dtype=torch.bool, device=device))
        wp.synchronize()

    # ------------------------------------------------------------------ hooks
    def setup_task(self, mjm): pass

    def init_state(self, idx):
        k = len(idx)
        yaw = (torch.rand(k, device=self.dev) * 2 - 1) * math.pi
        quat = quat_from_yaw(yaw); z = torch.full((k,), self.h0 + 0.01, device=self.dev)
        if self.recover_frac > 0:                        # part of the worlds start in a random orientation
            rec = torch.rand(k, device=self.dev) < self.recover_frac
            quat[rec] = rand_quat(int(rec.sum()), self.dev); z[rec] = 0.25
        self.qpos[idx, 3:7] = quat; self.qpos[idx, 2] = z
        self.qpos[idx, 7:] = self.q0 + (torch.rand(k, 12, device=self.dev) - 0.5) * 0.2
        if self.handoff_frac > 0:
            hs = torch.rand(k, device=self.dev) < self.handoff_frac
            j = torch.randint(0, self.h_qpos.shape[0], (int(hs.sum()),), device=self.dev); ii = idx[hs]
            self.qpos[ii, 2:] = self.h_qpos[j, 2:]; self.qvel[ii] = self.h_qvel[j]

    def extra_reset(self, idx): pass
    def extra_obs(self): return None

    def reward(self, s, a):
        """loco + recovery. returns (rew, fall)."""
        g, q, qd, vb, z = s["g"], s["q"], s["qd"], s["vb"], s["z"]
        up = (-g[:, 2]).clamp(0, 1)
        gate = (up > 0.85).float()
        lin_err = ((self.cmd[:, :2] - vb[:, :2]) ** 2).sum(1)
        yaw_err = (self.cmd[:, 2] - qd[:, 5]) ** 2
        moving = s["moving"]
        swing = ((self.air > 0.05) & (self.air < 0.35)).float().sum(1) * moving
        hold = (self.cmd[:, 2].abs() < 0.05).float() * qd[:, 5] ** 2          # keep heading when not turning
        walk = (1.0 * torch.exp(-lin_err / 0.04) + 0.5 * torch.exp(-yaw_err / 0.1)
                - 2.0 * vb[:, 2] ** 2 - 0.05 * (qd[:, 3:5] ** 2).sum(1) - 2.0 * (g[:, :2] ** 2).sum(1)
                - 20.0 * (z - self.h_stand) ** 2 - 0.5 * hold
                - 0.2 * ((q - self.q0)[:, [0, 3, 6, 9]] ** 2).sum(1) + 0.3 * swing + 0.3)
        pen = (-2e-3 * (s["tau"] ** 2).sum(1) - 0.02 * (s["da"] ** 2).sum(1)) * (0.2 + 0.8 * gate)
        track = torch.exp(-lin_err / 0.04) + 0.5 * torch.exp(-yaw_err / 0.1)
        rew = (gate * walk + 0.5 * up + 0.3 * torch.exp(-((z - self.h_stand) / 0.04) ** 2) * up + pen
               + 5.0 * (up - self.prev_up))                                   # potential shaping: reward getting upright
        self.prev_up = up
        self.metric = gate * track / 1.5 if self.recover_frac == 0 else 0.5 * gate + 0.5 * gate * track / 1.5
        fall = (g[:, 2] > -0.5) | ((z < 0.07) & (self.steps > 150)) if self.recover_frac == 0 else torch.zeros_like(gate, dtype=torch.bool)
        return rew - 5.0 * fall.float(), fall

    # ------------------------------------------------------------------ core
    def reset(self, mask):
        mjw.reset_data(self.m, self.d, reset=wp.from_torch(mask))
        idx = mask.nonzero().squeeze(-1); k = len(idx)
        if k == 0: return
        self.qpos[idx, 0:2] = (torch.rand(k, 2, device=self.dev) - 0.5) * 0.2
        self.qvel[idx] = 0
        self.init_state(idx)
        self.last_a[idx] = 0; self.target[idx] = self.qpos[idx, 7:]; self.ctrl[idx] = self.qpos[idx, 7:]
        self.steps[idx] = 0; self.air[idx] = 0
        self.qbias[idx] = (torch.rand(k, 12, device=self.dev) - 0.5) * 0.06 * self.rand if self.noise else 0
        if self.noise:                                   # trễ 0/1/2 bước (rand=1: 50% trễ 1 bước như cũ); hệ số cánh tay servo 1±0.12*(rand-1)
            u = torch.rand(k, device=self.dev); r = self.rand - 1.0
            self.delay[idx] = (u > max(0.15, 0.5 - 0.25 * r)).long() + (u > max(0.5, 1.0 - 0.35 * r)).long()
            self.again[idx] = 1 + (torch.rand(k, 1, device=self.dev) * 2 - 1) * 0.12 * r
        else: self.delay[idx] = 0
        self.hist2[idx] = 0
        self.prev_up[idx] = (-quat_rot_inv(self.qpos[idx, 3:7], torch.tensor([[0., 0., -1.]], device=self.dev).expand(k, 3))[:, 2]).clamp(0, 1)
        self.extra_reset(idx)
        self._resample_cmd(idx)

    def _resample_cmd(self, idx):
        k = len(idx)
        c = self.cmd_lo + torch.rand(k, 3, device=self.dev) * (self.cmd_hi - self.cmd_lo)
        if self.lock_sh: c[torch.rand(k, device=self.dev) < 0.4, 1:] = 0          # nhiều lệnh tiến/lùi thuần để học khi vai bị khóa
        c[torch.rand(k, device=self.dev) < self.ZERO_FRAC] = 0     # đứng yên
        self.cmd[idx] = c
        self.t_cmd[idx] = (torch.rand(k, device=self.dev) * 3 + 2) / self.dt

    def grav(self):
        return quat_rot_inv(self.qpos[:, 3:7], torch.tensor([[0., 0., -1.]], device=self.dev).expand(self.n, 3))

    def obs(self):
        q, qd, g, gyro = self.qpos[:, 7:] + self.qbias, self.qvel[:, 6:], self.grav(), self.qvel[:, 3:6]
        if self.noise:
            R_ = self.rand; g = g + torch.randn_like(g) * 0.02 * R_; gyro = gyro + torch.randn_like(gyro) * 0.05 * R_
            q = q + torch.randn_like(q) * 0.005 * R_; qd = qd + torch.randn_like(qd) * 0.15 * R_
        o = torch.cat([g, gyro * 0.25, self.cmd * torch.tensor([2., 2., 0.25], device=self.dev),
                       q - self.q0, qd * 0.05, self.last_a], 1)
        e = self.extra_obs()
        return o if e is None else torch.cat([o, e], 1)

    def step(self, a):
        a = a.clamp(-1, 1)
        a_eff = torch.where(self.delay[:, None] == 1, self.last_a, torch.where(self.delay[:, None] == 2, self.hist2, a))       # trễ hành động ngẫu nhiên 0/1/2 bước
        tgt = self.q0 + self.act_scale * self.again * a_eff
        if self.lock_sh:
            lk = ((self.cmd[:, 1].abs() < 0.02) & (self.cmd[:, 2].abs() < 0.05))[:, None]
            tgt[:, SHOULDER] = torch.where(lk, self.q0[SHOULDER].expand(tgt.shape[0], 4), tgt[:, SHOULDER])
        prev = self.target
        self.target = torch.max(torch.min(tgt, prev + self.vmax_step), prev - self.vmax_step).clamp(self.lo, self.hi)
        self.ctrl[:] = self.target
        if self.push:
            p = torch.rand(self.n, device=self.dev) < 0.005 * self.rand
            self.xfrc[:, 1, :2] = 0
            self.xfrc[p, 1, :2] = (torch.rand(int(p.sum()), 2, device=self.dev) - 0.5) * 6.0 * self.rand
        wp.capture_launch(self.graph)
        self.steps += 1
        q, qd = self.qpos, self.qvel
        foot_z = self.gx[:, self.foot_ids, 2]
        contact = foot_z < 0.024
        self.air = (self.air + self.dt) * (~contact)
        s = dict(q=q[:, 7:], qd=qd, z=q[:, 2], g=self.grav(),
                 vb=quat_rot_inv(q[:, 3:7], qd[:, 0:3]), contact=contact, tau=self.qfrc[:, 6:],
                 da=a - self.last_a, moving=(self.cmd.abs().sum(1) > 0.05).float())
        rew, fall = self.reward(s, a)
        timeout = self.steps >= self.max_steps
        self.hist2 = self.last_a.clone(); self.last_a = a
        self.t_cmd -= 1
        rs = (self.t_cmd <= 0).nonzero().squeeze(-1)
        if len(rs): self._resample_cmd(rs)
        self.post_step(s)
        done = fall | timeout
        info = {"timeout": timeout & ~fall}
        if done.any(): self.reset(done)
        return self.obs(), rew, done, info

    def post_step(self, s): pass


class GaitEnv(SpotEnv):
    """Đi tự nhiên: đồng hồ pha (sin,cos) trong obs + thưởng bước đi trot chéo (fl+rr / fr+rl), nhấc chân, không trượt, êm (phạt giật).
    obs 47 = 45 + [sin(2*pi*phase), cos(2*pi*phase)]. Pha chạy FREQ Hz; khi lệnh = 0 thì phải đứng cả 4 chân."""
    NUM_OBS = 47
    W_SYM, W_BAL, W_ROLL, W_PITCH, W_YAW = 2.0, 1.0, 1.0, 1.0, 0.2      # ưu tiên: đối xứng 2 bên, cân bằng roll/pitch, giữ hướng (yaw)
    FREQ, FREQ_K, DUTY, CLEAR = 1.6, 2.0, 0.6, 0.03       # tần số bước = FREQ + FREQ_K*|v_lệnh| (đi nhanh thì bước dồn)

    def extra_reset(self, idx):
        if not hasattr(self, "phase"):
            f = lambda *a: torch.zeros(*a, device=self.dev)
            self.phase, self.last2, self.last2_next = f(self.n), f(self.n, 12), f(self.n, 12)
            self.prev_foot, self._pf_next, self.pf_valid = f(self.n, 4, 2), f(self.n, 4, 2), f(self.n)
            self.ema_dev, self.ema_sq, self.ema_con, self.ema_yr = f(self.n, 4, 3), f(self.n, 4, 3), f(self.n, 4), f(self.n)      # EMA ~0.6 s: lệch khớp, bình phương lệch, tỉ lệ chạm đất / chân
        self.phase[idx] = torch.rand(len(idx), device=self.dev); self.last2[idx] = 0; self.pf_valid[idx] = 0
        self.ema_dev[idx] = 0; self.ema_sq[idx] = 0; self.ema_con[idx] = 0.5; self.ema_yr[idx] = 0
        self.yaw_ref = getattr(self, 'yaw_ref', torch.zeros(self.n, device=self.dev)); self.yaw_ref[idx] = self._yaw()[idx]

    def _yaw(self):
        w, x, y, z = self.qpos[:, 3], self.qpos[:, 4], self.qpos[:, 5], self.qpos[:, 6]
        return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def extra_obs(self):
        a = 2 * math.pi * self.phase
        return torch.stack([torch.sin(a), torch.cos(a)], 1)

    def reward(self, s, a):
        rew, fall = super().reward(s, a)
        g = s["g"]; up = (-g[:, 2]).clamp(0, 1); gate = (up > 0.85).float(); mv = s["moving"]
        c = s["contact"].float()
        ph = torch.stack([self.phase, self.phase + 0.5, self.phase + 0.5, self.phase], 1) % 1      # fl fr rl rr: trot chéo
        stance = (ph < self.DUTY).float()
        match = (c * stance + (1 - c) * (1 - stance)).mean(1)
        fz = (self.gx[:, self.foot_ids, 2] - FOOT_R).clamp(0, self.CLEAR)
        clear = (fz / self.CLEAR * (1 - stance)).sum(1) / 2
        fxy = self.gx[:, self.foot_ids, :2]
        v = (fxy - self.prev_foot) / self.dt
        slip = (c * (v ** 2).sum(-1)).sum(1) * self.pf_valid
        jerk = ((a - 2 * self.last_a + self.last2) ** 2).sum(1)
        smooth = -0.04 * (s["da"] ** 2).sum(1) - 0.02 * jerk - 2e-4 * (s["qd"][:, 6:] ** 2).sum(1)
        rew = rew + gate * (mv * (1.0 * match + 0.6 * clear) + (1 - mv) * (5.0 * c.mean(1) - 0.05 * (s['qd'][:, 6:] ** 2).sum(1))) - 0.4 * slip * gate + smooth * (0.2 + 0.8 * gate)
        # ---- cân bằng 4 chân + đối xứng trái/phải (fl~fr, rl~rr): cùng biên độ, cùng tư thế TB, cùng thời gian chạm đất, thân không nghiêng
        dev = (s["q"] - self.q0).view(-1, 4, 3); al = self.dt / 0.6
        self.ema_dev += al * (dev - self.ema_dev); self.ema_sq += al * (dev ** 2 - self.ema_sq); self.ema_con += al * (c - self.ema_con)
        straight = (1 - self.cmd[:, 1].abs() / 0.1 - self.cmd[:, 2].abs() / 0.3).clamp(0, 1)          # đi thẳng thì 2 bên phải giống nhau
        sym = 0
        for l, r in ((0, 1), (2, 3)):
            sym = sym + ((self.ema_dev[:, l, 1:] - self.ema_dev[:, r, 1:]) ** 2).sum(1) + ((self.ema_sq[:, l] - self.ema_sq[:, r]) ** 2).sum(1)
        bal = ((self.ema_con - self.ema_con.mean(1, keepdim=True)) ** 2).sum(1)          # 4 chân chịu tải/chạm đất đều nhau
        roll = g[:, 1] ** 2
        pitch = g[:, 0] ** 2
        yaw = self._yaw(); turning = self.cmd[:, 2].abs() > 0.05
        self.ema_yr += (self.dt / 0.8) * (s["qd"][:, 5] - self.ema_yr)        # tốc độ yaw trung bình ~0.8 s: phạt TRÔI hướng, không phạt dao động trot
        trk = torch.exp(-((self.cmd[:, :2] - s["vb"][:, :2]) ** 2).sum(1) / 0.04)      # giữ hướng chỉ được thưởng khi VẪN đi đúng tốc độ (đi chậm để khỏi lệch không có lợi)
        self.yaw_ref = torch.where(turning, yaw, self.yaw_ref); herr = torch.atan2(torch.sin(yaw - self.yaw_ref), torch.cos(yaw - self.yaw_ref))      # lệch hướng khi không ra lệnh xoay
        tm = 1 - mv + mv * (0.15 + 0.85 * trk)                       # thưởng ổn định chỉ đầy đủ khi vẫn bám đúng tốc độ lệnh (không 'ổn định' bằng cách đứng/đi chậm)
        rew = (rew + gate * mv * tm * (self.W_SYM * straight * torch.exp(-sym / 0.004) + self.W_BAL * torch.exp(-bal / 0.02))
               + gate * tm * (self.W_ROLL * torch.exp(-roll / 0.002) + self.W_PITCH * torch.exp(-pitch / 0.003))
               + gate * mv * (~turning).float() * trk * (self.W_YAW * torch.exp(-herr ** 2 / 0.05) + 0.2 * torch.exp(-(self.ema_yr - self.cmd[:, 2]) ** 2 / 0.02))      # giữ hướng: tốc độ yaw ≈ 0 (±0.06 rad/s) khi không ra lệnh xoay
               + gate * mv * turning.float() * 0.8 * torch.exp(-(s["qd"][:, 5] - self.cmd[:, 2]) ** 2 / 0.02) - gate * 0.1 * (s["qd"][:, 3:5] ** 2).sum(1))
        self.sym_m, self.bal_m = sym, bal
        if self.recover_frac == 0: self.metric = gate * (0.6 * (torch.exp(-((self.cmd[:, :2] - s["vb"][:, :2]) ** 2).sum(1) / 0.04) + 0.5 * torch.exp(-(self.cmd[:, 2] - s["qd"][:, 5]) ** 2 / 0.1)) / 1.5 + 0.15 * torch.exp(-sym / 0.004) + 0.15 * torch.exp(-roll / 0.002) + 0.1 * torch.exp(-pitch / 0.003))
        self.last2_next = self.last_a.clone(); self._pf_next = fxy.clone()
        return rew, fall

    def post_step(self, s):
        spd = torch.sqrt(self.cmd[:, 0] ** 2 + self.cmd[:, 1] ** 2 + (0.5 * self.cmd[:, 2]) ** 2)
        self.phase = (self.phase + (self.FREQ + self.FREQ_K * spd) * self.dt) % 1
        self.last2 = self.last2_next; self.prev_foot = self._pf_next; self.pf_valid[:] = 1


class JumpEnv(SpotEnv):
    """Ground policy with a jump command: obs[45]=1 during a 0.6 s window -> jump straight up, land and stand."""
    NUM_OBS = 46
    task_metric = False
    WIN = 0.6

    def __init__(self, *a, **kw):
        self._flag = None
        super().__init__(*a, **kw)

    def extra_reset(self, idx):
        if self._flag is None:
            self._flag = torch.zeros(self.n, device=self.dev); self._tnext = torch.zeros(self.n, device=self.dev)
            self._since = torch.zeros(self.n, device=self.dev)
        self._flag[idx] = 0
        self._tnext[idx] = (torch.rand(len(idx), device=self.dev) * 2.5 + 1.5) / self.dt
        self._since[idx] = 1e6

    def extra_obs(self): return self._flag[:, None]

    def post_step(self, s):
        self._tnext -= 1; self._since += 1
        start = (self._tnext <= 0) & (self._flag == 0)
        self._flag[start] = 1; self._since[start] = 0
        self._tnext[start] = (torch.rand(int(start.sum()), device=self.dev) * 2.5 + 2.0) / self.dt
        end = (self._flag > 0) & (self._since * self.dt > self.WIN)
        self._flag[end] = 0
        self.cmd[self._flag > 0] = 0                    # no walking command while jumping

    def reward(self, s, a):
        rew, fall = super().reward(s, a)
        z, g = s["z"], s["g"]
        win = (self._flag > 0).float()
        after = ((self._flag == 0) & (self._since * self.dt < 1.2)).float()      # flight + landing period
        off = (~s["contact"]).float().sum(1)
        up = (-g[:, 2]).clamp(0, 1)
        rew = rew + win * up * (6.0 * (z - self.h_stand).clamp(0, 0.25) + 0.5 * off / 4) \
                  + (win + after) * up * 4.0 * (off >= 4).float() - after * 0.5 * s["vb"][:, 2].clamp(max=0) ** 2
        return rew, fall


class BipedEnv(SpotEnv):
    """Stand/walk on the 2 hind legs. body pitched nose-up ~90 deg, hind legs bent, front legs tucked."""
    CMD_LO, CMD_HI = (-0.15, -0.08, -0.4), (0.2, 0.08, 0.4)
    PITCH, REAR_HIP, REAR_KNEE, FRONT_HIP, FRONT_KNEE = math.radians(90), 1.06, 1.08, 0.8, 1.4

    def default_pose(self):
        q = torch.zeros(12, device=self.dev)
        q[[1, 4]] = self.FRONT_HIP; q[[2, 5]] = self.FRONT_KNEE            # fl, fr
        q[[7, 10]] = self.REAR_HIP; q[[8, 11]] = self.REAR_KNEE            # rl, rr
        return q

    def setup_task(self, mjm):
        self.q0 = self.default_pose()
        d = mujoco.MjData(mjm); th = self.PITCH
        d.qpos[3:7] = [math.cos(-th / 2), 0, math.sin(-th / 2), 0]
        d.qpos[7:] = self.q0.cpu().numpy(); mujoco.mj_forward(mjm, d)
        rear = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, f"col_{s}_foot") for s in ("rl", "rr")]
        low = min(d.geom_xpos[g][2] for g in rear) - FOOT_R
        self.z0 = float(d.qpos[2] - low + 0.003)                    # base height with rear feet on the floor
        self.q_pitch = torch.tensor([math.cos(-th / 2), 0, math.sin(-th / 2), 0], device=self.dev)
        self.g_t = quat_rot_inv(self.q_pitch[None], torch.tensor([[0., 0., -1.]], device=self.dev))[0]
        self.h_stand = self.z0
        print(f"[biped] z0={self.z0:.3f} g_target={self.g_t.tolist()}")

    def init_state(self, idx):
        k = len(idx)
        pitch_noise = (torch.rand(k, device=self.dev) - 0.5) * 0.1
        z = torch.zeros(k, device=self.dev); half = pitch_noise / 2
        qn = torch.stack([torch.cos(half), torch.zeros_like(z), torch.sin(half), torch.zeros_like(z)], 1)
        self.qpos[idx, 3:7] = quat_mul(qn, self.q_pitch[None].expand(k, 4))
        self.qpos[idx, 2] = self.z0 + 0.005
        self.qpos[idx, 7:] = self.q0 + (torch.rand(k, 12, device=self.dev) - 0.5) * 0.1

    def reward(self, s, a):
        g, z, qd, vb, c = s["g"], s["z"], s["qd"], s["vb"], s["contact"]
        gerr = ((g - self.g_t) ** 2).sum(1)
        v_fwd, v_lat, yaw = -vb[:, 2], vb[:, 1], qd[:, 3]
        lin_err = (self.cmd[:, 0] - v_fwd) ** 2 + (self.cmd[:, 1] - v_lat) ** 2
        yaw_err = (self.cmd[:, 2] - yaw) ** 2
        swing = ((self.air[:, 2:] > 0.05) & (self.air[:, 2:] < 0.35)).float().sum(1) * s["moving"]
        rew = (3.0 * torch.exp(-gerr / 0.05) + 1.5 * torch.exp(-((z - self.z0) / 0.04) ** 2)
               + 0.5 * c[:, 2:].float().sum(1) / 2 - 1.0 * c[:, :2].float().sum(1)
               + 1.0 * torch.exp(-lin_err / 0.02) + 0.5 * torch.exp(-yaw_err / 0.1) + 0.2 * swing
               - 0.05 * (qd[:, 3:6] ** 2).sum(1) - 2e-3 * (s["tau"] ** 2).sum(1) - 0.02 * (s["da"] ** 2).sum(1))
        track = torch.exp(-lin_err / 0.02) + 0.5 * torch.exp(-yaw_err / 0.1)
        self.metric = 0.5 * torch.exp(-gerr / 0.05) + 0.5 * track / 1.5
        fall = (gerr > 0.7) | (z < self.z0 - 0.08)
        return rew - 5.0 * fall.float(), fall


class BipedGaitEnv(BipedEnv):
    """Đi 2 chân sau theo nhịp: 2 chân sau luân phiên (rl: pha, rr: pha+0.5), nhấc chân, không trượt, êm, đối xứng trái/phải.
    obs 47 = 45 + [sin, cos] pha. Một phần env khởi tạo từ trạng thái 'vừa bật 2 chân trước lên' (rearup_states.npz)."""
    NUM_OBS = 47
    FREQ, FREQ_K, DUTY, CLEAR = 1.4, 3.0, 0.65, 0.025
    W_MATCH, W_CLEAR, W_SLIP = 3.0, 1.5, 0.1
    extra_reset = GaitEnv.extra_reset
    extra_obs = GaitEnv.extra_obs
    post_step = GaitEnv.post_step
    _yaw = GaitEnv._yaw

    def init_state(self, idx):
        BipedEnv.init_state(self, idx)
        if self.handoff_frac > 0:
            hs = torch.rand(len(idx), device=self.dev) < self.handoff_frac
            j = torch.randint(0, self.h_qpos.shape[0], (int(hs.sum()),), device=self.dev); ii = idx[hs]
            self.qpos[ii, 2:] = self.h_qpos[j, 2:]; self.qvel[ii] = self.h_qvel[j]

    def reward(self, s, a):
        rew, fall = BipedEnv.reward(self, s, a)
        c = s["contact"].float()[:, 2:]; mv = s["moving"]; g = s["g"]
        ph = torch.stack([self.phase, self.phase + 0.5], 1) % 1
        stance = (ph < self.DUTY).float()
        match = (c * stance + (1 - c) * (1 - stance)).mean(1)
        fz = (self.gx[:, self.foot_ids[2:], 2] - FOOT_R).clamp(0, self.CLEAR)
        clear = (fz / self.CLEAR * (1 - stance)).sum(1)
        fxy = self.gx[:, self.foot_ids, :2]; v = (fxy - self.prev_foot) / self.dt
        slip = (s["contact"].float() * (v ** 2).sum(-1))[:, 2:].sum(1) * self.pf_valid
        jerk = ((a - 2 * self.last_a + self.last2) ** 2).sum(1)
        smooth = -0.04 * (s["da"] ** 2).sum(1) - 0.02 * jerk - 2e-4 * (s["qd"][:, 6:] ** 2).sum(1)
        dev = (s["q"] - self.q0).view(-1, 4, 3); al = self.dt / 0.6
        self.ema_dev += al * (dev - self.ema_dev); self.ema_sq += al * (dev ** 2 - self.ema_sq); self.ema_con[:, 2:] += al * (c - self.ema_con[:, 2:])
        sym = ((self.ema_dev[:, 2, 1:] - self.ema_dev[:, 3, 1:]) ** 2).sum(1) + ((self.ema_sq[:, 2] - self.ema_sq[:, 3]) ** 2).sum(1)
        bal = (self.ema_con[:, 2] - self.ema_con[:, 3]) ** 2
        straight = (1 - self.cmd[:, 1].abs() / 0.05 - self.cmd[:, 2].abs() / 0.2).clamp(0, 1)
        roll = g[:, 1] ** 2
        rew = (rew + mv * (self.W_MATCH * match + self.W_CLEAR * clear) + (1 - mv) * 0.3 * c.mean(1) - self.W_SLIP * slip + smooth
               + mv * (0.6 * straight * torch.exp(-sym / 0.004) + 0.4 * torch.exp(-bal / 0.02)) + 0.3 * torch.exp(-roll / 0.002))
        self.last2_next = self.last_a.clone(); self._pf_next = fxy.clone()
        gerr = ((g - self.g_t) ** 2).sum(1); lin = (self.cmd[:, 0] + s['vb'][:, 2]) ** 2 + (self.cmd[:, 1] - s['vb'][:, 1]) ** 2
        self.metric = 0.3 * torch.exp(-gerr / 0.05) + 0.4 * (torch.exp(-lin / 0.02) + 0.5 * torch.exp(-(self.cmd[:, 2] - s['qd'][:, 3]) ** 2 / 0.1)) / 1.5 + 0.3 * (mv * match + (1 - mv) * c.mean(1))
        return rew, fall
