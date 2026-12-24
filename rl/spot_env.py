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


class SpotEnv:
    NUM_OBS, NUM_ACT = 45, 12
    CMD_LO, CMD_HI = (-0.4, -0.2, -0.8), (0.5, 0.2, 0.8)

    def __init__(self, num_envs=2048, device="cuda:0", decimation=10, act_scale=0.25, servo_vmax=6.0,
                 episode_s=20.0, push=True, randomize=True, noise=True, recover_frac=0.0, cmd_scale=1.0,
                 solver_iters=20, seed=0):
        torch.manual_seed(seed)
        self.n, self.dev, self.dec = num_envs, device, decimation
        self.act_scale, self.push, self.noise, self.recover_frac = act_scale, push, noise, recover_frac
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
            sc = (torch.rand(num_envs, 1, 1, device=device) * 1.4 + 0.3)   # 0.3x .. 1.7x
            self.m.geom_friction = wp.from_torch((fr * sc).contiguous(), dtype=wp.vec3)
            self.fric_scale = sc.squeeze()
        try: self.m.opt.warn_overflow = 0
        except Exception: pass
        self.d = mjw.put_data(mjm, mjd, nworld=num_envs, naconmax=num_envs * 12, njmax=60)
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
        self.qbias, self.delay = f(self.n, 12), torch.zeros(self.n, dtype=torch.bool, device=device)
        self.steps = torch.zeros(self.n, dtype=torch.long, device=device)
        self.air = f(self.n, 4)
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
        pen = -2e-3 * (s["tau"] ** 2).sum(1) - 0.02 * (s["da"] ** 2).sum(1)
        rew = gate * walk + 2.0 * up + 1.0 * torch.exp(-((z - self.h_stand) / 0.04) ** 2) * up + pen
        fall = (g[:, 2] > -0.5) | (z < 0.07) if self.recover_frac == 0 else torch.zeros_like(gate, dtype=torch.bool)
        return rew - 5.0 * fall.float(), fall

    # ------------------------------------------------------------------ core
    def reset(self, mask):
        mjw.reset_data(self.m, self.d, reset=wp.from_torch(mask))
        idx = mask.nonzero().squeeze(-1); k = len(idx)
        if k == 0: return
        self.qpos[idx, 0:2] = (torch.rand(k, 2, device=self.dev) - 0.5) * 0.2
        self.init_state(idx)
        self.qvel[idx] = 0
        self.last_a[idx] = 0; self.target[idx] = self.qpos[idx, 7:]; self.ctrl[idx] = self.qpos[idx, 7:]
        self.steps[idx] = 0; self.air[idx] = 0
        self.qbias[idx] = (torch.rand(k, 12, device=self.dev) - 0.5) * 0.06 if self.noise else 0
        self.delay[idx] = (torch.rand(k, device=self.dev) < 0.5) if self.noise else False
        self.extra_reset(idx)
        self._resample_cmd(idx)

    def _resample_cmd(self, idx):
        k = len(idx)
        c = self.cmd_lo + torch.rand(k, 3, device=self.dev) * (self.cmd_hi - self.cmd_lo)
        c[torch.rand(k, device=self.dev) < 0.15] = 0     # 15%: standing still
        self.cmd[idx] = c
        self.t_cmd[idx] = (torch.rand(k, device=self.dev) * 3 + 2) / self.dt

    def grav(self):
        return quat_rot_inv(self.qpos[:, 3:7], torch.tensor([[0., 0., -1.]], device=self.dev).expand(self.n, 3))

    def obs(self):
        q, qd, g, gyro = self.qpos[:, 7:] + self.qbias, self.qvel[:, 6:], self.grav(), self.qvel[:, 3:6]
        if self.noise:
            g = g + torch.randn_like(g) * 0.02; gyro = gyro + torch.randn_like(gyro) * 0.05
            q = q + torch.randn_like(q) * 0.005; qd = qd + torch.randn_like(qd) * 0.15
        o = torch.cat([g, gyro * 0.25, self.cmd * torch.tensor([2., 2., 0.25], device=self.dev),
                       q - self.q0, qd * 0.05, self.last_a], 1)
        e = self.extra_obs()
        return o if e is None else torch.cat([o, e], 1)

    def step(self, a):
        a = a.clamp(-1, 1)
        a_eff = torch.where(self.delay[:, None], self.last_a, a)       # random 1-step action delay
        tgt = self.q0 + self.act_scale * a_eff
        prev = self.target
        self.target = torch.max(torch.min(tgt, prev + self.vmax_step), prev - self.vmax_step).clamp(self.lo, self.hi)
        self.ctrl[:] = self.target
        if self.push:
            p = torch.rand(self.n, device=self.dev) < 0.005
            self.xfrc[:, 1, :2] = 0
            self.xfrc[p, 1, :2] = (torch.rand(int(p.sum()), 2, device=self.dev) - 0.5) * 6.0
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
        self.last_a = a
        self.t_cmd -= 1
        rs = (self.t_cmd <= 0).nonzero().squeeze(-1)
        if len(rs): self._resample_cmd(rs)
        self.post_step(s)
        done = fall | timeout
        info = {"timeout": timeout & ~fall}
        if done.any(): self.reset(done)
        return self.obs(), rew, done, info

    def post_step(self, s): pass


class JumpEnv(SpotEnv):
    """Ground policy with a jump command: obs[45]=1 during a 0.6 s window -> jump straight up, land and stand."""
    NUM_OBS = 46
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
        fall = (gerr > 0.7) | (z < self.z0 - 0.08)
        return rew - 5.0 * fall.float(), fall
