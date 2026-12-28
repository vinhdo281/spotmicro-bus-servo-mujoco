"""GPU-vectorised Residual PPO trainer (mujoco_warp) on top of vmc.trot_ref for a natural, smooth,
high-lift, long-stride SpotMicro 4-leg gait around q = 0 (Image 2 silhouette).

- Base trajectory: analytical high-lift (48 mm) long-stride (64-136 mm) diagonal trot (vmc.trot_ref),
  with shoulders strictly locked at 0 rad (90 deg vertical) whenever |cmd_wz| < 0.05 rad/s.
- Residual MLP (48 -> 256 -> 256 -> 128 -> 12): learns closed-loop pitch/roll/yaw balance, exact 1:1
  vx & wz tracking, push recovery, and uniform front/rear high foot clearance without ever deforming
  the standing Spot silhouette.
- Exact left-right mirror symmetry loss (FL<->FR, RL<->RR, phase shift +0.5 -> negate sin/cos).

Usage:
  python isaac_rl/train_natural_walk.py --envs 1024 --iters 450 --out isaac_rl/runs/walk_natural_v1
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn as nn
import warp as wp

import vmc as V

wp.config.quiet = True

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
XML = os.path.join(REPO, "sim", "spotmicro_esp32_mujoco.xml")

FOOT_R = 0.016
SHOULDERS = [0, 3, 6, 9]
TURN_WZ = V.TURN_WZ
RES_SCALE_12 = V.TROT_RES_SCALE


def quat_rot_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[..., 0:1], q[..., 1:2], q[..., 2:3], q[..., 3:4]
    qv = -torch.cat([x, y, z], dim=-1)
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + w * t + torch.cross(qv, t, dim=-1)


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw * 0.5), z, z, torch.sin(yaw * 0.5)], dim=1)


def torch_fk(qh: torch.Tensor, qk: torch.Tensor):
    """Vectorised exact match to vmc.fk(qh, qk)."""
    (l1x, l1z), (l2x, l2z) = V.L1, V.L2
    ck, sk = torch.cos(qk), torch.sin(qk)
    bx = l1x + l2x * ck + l2z * sk
    bz = l1z - l2x * sk + l2z * ck
    ch, sh = torch.cos(qh), torch.sin(qh)
    return bx * ch + bz * sh, -bx * sh + bz * ch


def torch_ik(x: torch.Tensor, z: torch.Tensor):
    """Vectorised exact match to vmc.ik(x, z)."""
    (l1x, l1z), (l2x, l2z) = V.L1, V.L2
    c = ((x * x + z * z - V.A * V.A - V.B * V.B) / (2.0 * V.A * V.B)).clamp(-1.0, 1.0)
    qk = -torch.acos(c) - V.D0
    bx = l1x + l2x * torch.cos(qk) + l2z * torch.sin(qk)
    bz = l1z - l2x * torch.sin(qk) + l2z * torch.cos(qk)
    qh = torch.atan2(bz, bx) - torch.atan2(z, x)
    qh = torch.atan2(torch.sin(qh), torch.cos(qh))
    return qh.clamp(V.HIP_LO, V.HIP_HI), qk.clamp(V.KNEE_LO, V.KNEE_HI)


def torch_walk_vmc_targets(tgt12: torch.Tensor, Dp: torch.Tensor, Dr: torch.Tensor, Dx: torch.Tensor) -> torch.Tensor:
    """Vectorised exact match to vmc.walk_vmc_targets(tgt12, Dp, Dr, Dx). Shapes: (N,12), (N,), (N,), (N,)."""
    dev = tgt12.device
    sp = torch.tensor(V.WV_SIGN_P, dtype=torch.float32, device=dev)[None, :]
    sr = torch.tensor(V.WV_SIGN_R, dtype=torch.float32, device=dev)[None, :]
    qh = tgt12[:, 1::3]
    qk = tgt12[:, 2::3]
    x, z = torch_fk(qh, qk)
    dz = (Dp[:, None] * sp + Dr[:, None] * sr).clamp(-0.045, 0.045)
    x1 = x + Dx[:, None]
    z1 = z + dz
    r = torch.hypot(x1, z1).clamp(min=1e-6)
    sc = torch.where(r > V.REACH_MAX, V.REACH_MAX / r, torch.ones_like(r))
    x1 = x1 * sc
    z1 = z1 * sc
    h0, k0 = torch_ik(x, z)
    h1, k1 = torch_ik(x1, z1)
    dh = torch.atan2(torch.sin(h1 - h0), torch.cos(h1 - h0))
    out = tgt12.clone()
    out[:, 1::3] = (qh + dh).clamp(V.HIP_LO, V.HIP_HI)
    out[:, 2::3] = (qk + (k1 - k0)).clamp(V.KNEE_LO, V.KNEE_HI)
    return out


def torch_trot_ref(phase: torch.Tensor, vx: torch.Tensor, wz: torch.Tensor, amp: torch.Tensor, vy: torch.Tensor | None = None, diff_wz: torch.Tensor | None = None) -> torch.Tensor:
    """Vectorised exact match to vmc.trot_ref(phase, vx, wz, amp, vy, diff_wz). Returns (N, 12)."""
    N = phase.shape[0]
    dev = phase.device
    if vy is None:
        vy = torch.zeros_like(vx)
    if diff_wz is None:
        diff_wz = torch.zeros_like(vx)
    xn, zn = V.fk(0.0, 0.0)
    sw = 1.0 - V.TROT_DUTY
    moving = (vx.abs() >= 0.015) | (vy.abs() >= 0.015) | (wz.abs() >= TURN_WZ)
    eff_amp = torch.where(moving, amp, torch.zeros_like(amp))

    sx = 0.5 * vx * V.TROT_DUTY * V.TROT_T * 1.45
    min_sx = 0.030 * (vx.abs() / 0.12).clamp(max=1.0)
    sx = torch.where(vx.abs() >= 0.015, torch.sign(vx) * torch.maximum(sx.abs(), min_sx), torch.zeros_like(sx))
    sx = sx.clamp(-0.068, 0.068) * eff_amp

    sh_yaw = torch.where(
        wz.abs() >= TURN_WZ,
        (wz * 0.5 * V.TROT_DUTY * V.TROT_T * 1.25).clamp(-0.24, 0.24) * eff_amp,
        torch.zeros_like(wz),
    )
    sy_m = 0.5 * vy * V.TROT_DUTY * V.TROT_T * 2.15
    min_sy = 0.012 * (vy.abs() / 0.08).clamp(max=1.0)
    sy_m = torch.where(vy.abs() >= 0.015, torch.sign(vy) * torch.maximum(sy_m.abs(), min_sy), torch.zeros_like(sy_m))
    sh_lat = (sy_m / max(abs(zn), 0.12)).clamp(-0.22, 0.22) * eff_amp

    pure_lat = (vy.abs() >= 0.015) & (vx.abs() < 0.015) & (wz.abs() < TURN_WZ)
    lift = torch.where(pure_lat, torch.full_like(eff_amp, V.TROT_LIFT_LAT), torch.full_like(eff_amp, V.TROT_LIFT)) * eff_amp
    x_off = V.TROT_X_OFF * eff_amp
    straight_mv = (vx.abs() >= 0.015) & (vy.abs() < 0.015) & (wz.abs() < TURN_WZ)
    dsx = torch.where(straight_mv, (0.026 * diff_wz).clamp(-0.020, 0.020) * eff_amp, torch.zeros_like(vx))

    leg_off = torch.tensor([0.0, 0.5, 0.5, 0.0], dtype=torch.float32, device=dev)  # (4,)
    sh_sign = torch.tensor([1.0, 1.0, -1.0, -1.0], dtype=torch.float32, device=dev)  # (4,)
    diff_sign = torch.tensor([-1.0, 1.0, -1.0, 1.0], dtype=torch.float32, device=dev)  # (4,) -left, +right

    p = (phase[:, None] - leg_off[None, :]) % 1.0  # (N, 4)
    in_sw = p < sw
    s_sw = (p / sw).clamp(0.0, 1.0)
    sm = s_sw * s_sw * (3.0 - 2.0 * s_sw)
    s_st = ((p - sw) / V.TROT_DUTY).clamp(0.0, 1.0)

    sx4 = (sx[:, None] + dsx[:, None] * diff_sign[None, :]).clamp(-0.072, 0.072)
    sh4 = (sh_yaw[:, None] * sh_sign[None, :] + sh_lat[:, None]).clamp(-0.26, 0.26)
    dx = torch.where(in_sw, -sx4 + 2.0 * sx4 * sm, sx4 - 2.0 * sx4 * s_st)
    up = torch.where(in_sw, lift[:, None] * torch.pow(torch.sin(math.pi * s_sw).clamp(min=0.0), 1.5), torch.zeros_like(p))
    sh = torch.where(in_sw, -sh4 + 2.0 * sh4 * sm, sh4 - 2.0 * sh4 * s_st)

    z_comp = abs(zn) * (1.0 / torch.cos(sh).clamp(min=0.85) - 1.0)
    qh, qk = torch_ik(xn + dx + x_off[:, None], zn + up - z_comp)

    out = torch.zeros(N, 12, dtype=torch.float32, device=dev)
    out[:, 0::3] = sh
    out[:, 1::3] = torch.where(eff_amp[:, None] > 1e-4, qh, torch.zeros_like(qh))
    out[:, 2::3] = torch.where(eff_amp[:, None] > 1e-4, qk, torch.zeros_like(qk))
    return out


def build_training_hfield(seed: int = 7, crisp: bool = False):
    """Build a compact 6-tile rough-terrain heightfield for GPU fine-tuning:
    (0,0) flat | (1,0) bumps +-1.5cm | (2,0) 10.5deg pyramid slope | (0,1) 2.2cm stairs | (1,1) +-1.1cm blocks | (2,1) 10.5deg side ridge.
    With crisp=True uses exact 1.0 cm grid resolution (matching terrain_map.py) so 2 cm stair risers are sharp vertical steps!"""
    rng = np.random.default_rng(seed)
    res = 0.01 if crisp else 0.02
    x_lo, x_hi = -6.0, 6.0
    y_lo, y_hi = -4.0, 4.0
    nx = int(round((x_hi - x_lo) / res)) + 1  # 1201 (crisp) or 601
    ny = int(round((y_hi - y_lo) / res)) + 1  # 801 (crisp) or 401
    xs = x_lo + res * np.arange(nx)
    ys = y_lo + res * np.arange(ny)
    Z = np.zeros((ny, nx), dtype=np.float32)

    tiles = [
        ("flat",   -4.0,  2.0),
        ("bumps",   0.0,  2.0),
        ("slope",   4.0,  2.0),
        ("stairs", -4.0, -2.0),
        ("blocks",  0.0, -2.0),
        ("ridge",   4.0, -2.0),
    ]
    from scipy.interpolate import RegularGridInterpolator
    for kind, xc, yc in tiles:
        if kind == "flat":
            continue
        ix = np.nonzero(np.abs(xs - xc) <= 1.90)[0]
        iy = np.nonzero(np.abs(ys - yc) <= 1.90)[0]
        U, Vg = np.meshgrid(xs[ix] - xc, ys[iy] - yc)
        taper = np.clip((1.90 - np.maximum(np.abs(U), np.abs(Vg))) / 0.20, 0.0, 1.0)
        if kind == "bumps":
            g = np.arange(-2.0, 2.01, 0.12)
            levels = np.arange(-0.015, 0.0151, 0.002)
            fn = RegularGridInterpolator((g, g), rng.choice(levels, size=(len(g), len(g))))
            h = fn(np.stack([Vg, U], -1)) * taper
        elif kind == "slope":
            s_grad = 0.19 if crisp else 0.18  # ~10.8 deg pyramid up and down
            r = np.maximum(np.abs(U), np.abs(Vg))
            h = s_grad * np.clip(1.75 - r, 0.0, 1.35)
        elif kind == "stairs":
            # Crisp 2.2 cm (or 2.0 cm) pyramid stairs, 25 cm treads
            step_h = 0.022 if crisp else 0.020
            r = np.maximum(np.abs(U), np.abs(Vg))
            k = np.floor((1.75 - r) / 0.25) + 1.0
            h = step_h * np.clip(k, 0.0, 4.0) * (taper > 0.0)
        elif kind == "blocks":
            b_amp = 0.011 if crisp else 0.010
            nb = int(np.ceil(4.0 / 0.24))
            cells = rng.uniform(-b_amp, b_amp, size=(nb, nb))
            ci = np.clip(((Vg + 2.0) / 0.24).astype(int), 0, nb - 1)
            cj = np.clip(((U + 2.0) / 0.24).astype(int), 0, nb - 1)
            h = cells[ci, cj] * (taper > 0.2)
        elif kind == "ridge":
            s_grad = 0.19 if crisp else 0.18
            h = s_grad * np.clip(np.minimum(1.75 - np.abs(Vg), 1.75 - np.abs(U)), 0.0, 1.35)
        Z[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1] = h.astype(np.float32)

    return xs, ys, Z, tiles, res


class NaturalResidualEnv:
    NUM_OBS = 48        # 46 standard sim_panel obs + [sin(2*pi*phase), cos(2*pi*phase)]
    NUM_PRIV = 20       # privileged critic channels: vb(3) + z_err(1) + clear(4) + contact(4) + push(2) + slope(2) + fr4(4)
    NUM_CRITIC_OBS = NUM_OBS + NUM_PRIV
    NUM_ACT = 12
    CMD_LO = (-0.25, -0.20, -0.75)
    CMD_HI = (0.35, 0.20, 0.75)

    def __init__(
        self,
        num_envs: int = 1024,
        device: str = "cuda:0",
        decimation: int = 10,
        act_filter: float = 0.40,
        servo_vmax: float = 6.0,
        episode_s: float = 16.0,
        seed: int = 42,
        finetune: bool = False,
        terrain: bool = False,
        asymmetric: bool = False,
        crisp_terrain: bool = False,
        v6_polish: bool = False,
        facet_deploy: bool = False,
    ):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.n = num_envs
        self.dev = device
        self.dec = decimation
        self.dt = decimation * 0.002  # 0.02 s (50 Hz)
        self.act_filter = act_filter
        self.finetune = finetune
        self.terrain = terrain
        self.asymmetric = asymmetric
        self.crisp_terrain = crisp_terrain
        self.v6_polish = v6_polish
        self.facet_deploy = facet_deploy
        self.max_steps = int(episode_s / self.dt)
        self.vmax_step = servo_vmax * self.dt
        self.res_scale = torch.tensor(RES_SCALE_12, dtype=torch.float32, device=device)
        self.cmd_scale_obs = torch.tensor([2.0, 2.0, 0.25], dtype=torch.float32, device=device)

        wp.init()
        spec = mujoco.MjSpec.from_file(XML)
        if facet_deploy:
            # Stage-5 exact deployable rear TPU boot collision mesh (facet_12_12_p5, condim=4, torsional friction 0.013)
            for _k, _v in (("SPOT_FACET_MM", "12"), ("SPOT_FACET_TILT", "12"), ("SPOT_FACET_PAD", "5")):
                os.environ[_k] = _v
            import biped_ref as _br
            import facet_geom as _fg
            _br.use_sole_reference()
            verts, faces = _fg.hull(_br.FACET_MM / 1000.0)
            fmesh = spec.add_mesh()
            fmesh.name = "facet"
            fmesh.uservert = verts.astype(np.float32).flatten()
            fmesh.userface = faces.astype(np.int32).flatten()
            for n in ("rl", "rr"):
                body = (getattr(spec, "find_body", None) or spec.body)(f"{n}_lower_leg")
                ball = [g for g in body.geoms if g.name == f"col_{n}_foot"][0]
                ball.contype, ball.conaffinity = 0, 0
                shank = [g for g in body.geoms if g.name == f"col_{n}_lower_leg"][0]
                ft = np.array(shank.fromto, dtype=float)
                u = (ft[3:] - ft[:3]) / np.linalg.norm(ft[3:] - ft[:3])
                shank.fromto = list(np.concatenate([ft[:3], ft[3:] - 0.025 * u]))
                body.add_geom(
                    name=f"sole_{n}",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname="facet",
                    mass=0.0,
                    pos=list(ball.pos),
                    friction=[1.0, 0.013, 0.001],
                    condim=4,
                    group=3,
                )
        if terrain:
            xs, ys, Z, tiles, res = build_training_hfield(seed, crisp=crisp_terrain)
            self.hf_x0, self.hf_y0, self.hf_res = float(xs[0]), float(ys[0]), float(res)
            self.hf_ny, self.hf_nx = Z.shape
            self.hf_z = torch.tensor(Z, dtype=torch.float32, device=device)
            self.tile_centers = torch.tensor([[xc, yc] for _, xc, yc in tiles], dtype=torch.float32, device=device)
            lo = float(Z.min())
            top = max(float(Z.max()) - lo, 1e-3)
            hx = (xs[-1] - xs[0]) * 0.5
            hy = (ys[-1] - ys[0]) * 0.5
            hf = spec.add_hfield()
            hf.name = "rough_train"
            hf.size = [hx, hy, top, 0.1]
            hf.nrow, hf.ncol = Z.shape
            hf.userdata = ((Z - lo) / top).astype(np.float32).ravel().tolist()
            for g in spec.worldbody.geoms:
                if g.name == "floor":
                    g.pos = [0.0, 0.0, lo - 0.5]
            spec.worldbody.add_geom(
                name="rough_train",
                type=mujoco.mjtGeom.mjGEOM_HFIELD,
                hfieldname="rough_train",
                pos=[xs[0] + hx, ys[0] + hy, lo],
                friction=[1.0, 0.01, 0.001],
                condim=3,
            )
            mjm = spec.compile()
        elif facet_deploy:
            self.hf_z = None
            mjm = spec.compile()
        else:
            self.hf_z = None
            mjm = mujoco.MjModel.from_xml_path(XML)
        mjm.opt.iterations = 20
        mjm.opt.ls_iterations = 15
        mjd = mujoco.MjData(mjm)
        mujoco.mj_resetDataKeyframe(mjm, mjd, 0)
        mujoco.mj_forward(mjm, mjd)
        self.mjm = mjm

        self.m = mjw.put_model(mjm)
        fr = wp.to_torch(self.m.geom_friction).clone()
        sc = torch.rand(num_envs, 1, 1, device=device) * 0.90 + 0.55
        fr = fr * sc
        # Randomize per-foot & rear-vs-front friction (on sole_rl/rr when facet_deploy else col_rl/rr_foot)
        fl_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "col_fl_foot")
        fr_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "col_fr_foot")
        rl_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "sole_rl" if facet_deploy else "col_rl_foot")
        rr_id = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "sole_rr" if facet_deploy else "col_rr_foot")
        if rl_id >= 0 and rr_id >= 0:
            rear_sc = torch.rand(num_envs, 1, device=device) * 0.60 + 0.85
            fr[:, rl_id, 0] *= rear_sc[:, 0]
            fr[:, rr_id, 0] *= rear_sc[:, 0]
        if finetune or terrain:
            for fid in (fl_id, fr_id, rl_id, rr_id):
                if fid >= 0:
                    fr[:, fid, 0] *= (torch.rand(num_envs, device=device) * 0.30 + 0.85)
        self.m.geom_friction = wp.from_torch(fr.contiguous(), dtype=wp.vec3)
        if facet_deploy:
            # Per-env ZL-20kg actuator DR (KP 19..25, KD 0.68..0.96, torque 1.40..2.05 Nm modeling DC speed-torque droop & battery sag!)
            kp_r = torch.rand(num_envs, 12, device=device) * 6.0 + 19.0
            kv_r = torch.rand(num_envs, 12, device=device) * 0.28 + 0.68
            tau_r = torch.rand(num_envs, 12, device=device) * 0.65 + 1.40
            gp = wp.to_torch(self.m.actuator_gainprm).clone().expand(num_envs, -1, -1).contiguous()
            bp = wp.to_torch(self.m.actuator_biasprm).clone().expand(num_envs, -1, -1).contiguous()
            fr_a = wp.to_torch(self.m.actuator_forcerange).clone().expand(num_envs, -1, -1).contiguous()
            gp[:, :, 0] = kp_r
            bp[:, :, 1] = -kp_r
            bp[:, :, 2] = -kv_r
            fr_a[:, :, 0] = -tau_r
            fr_a[:, :, 1] = tau_r
            self.m.actuator_gainprm = wp.from_torch(gp, dtype=self.m.actuator_gainprm.dtype)
            self.m.actuator_biasprm = wp.from_torch(bp, dtype=self.m.actuator_biasprm.dtype)
            self.m.actuator_forcerange = wp.from_torch(fr_a, dtype=wp.vec2)
        self.foot_fr = torch.stack(
            [fr[:, fid, 0] if fid >= 0 else torch.ones(num_envs, device=device) for fid in (fl_id, fr_id, rl_id, rr_id)],
            dim=1,
        )  # (N, 4) privileged per-foot friction
        try:
            self.m.opt.warn_overflow = 0
        except Exception:
            pass

        nacon = num_envs * (36 if (terrain and facet_deploy) else (24 if terrain else 16))
        njm = 128 if (terrain and facet_deploy) else (96 if terrain else 60)
        self.d = mjw.put_data(mjm, mjd, nworld=num_envs, naconmax=nacon, njmax=njm)
        for _ in range(2):
            mjw.step(self.m, self.d)
        with wp.ScopedCapture() as cap:
            for _ in range(decimation):
                mjw.step(self.m, self.d)
        self.graph = cap.graph

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.gx = wp.to_torch(self.d.geom_xpos)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)
        self.qfrc = wp.to_torch(self.d.qfrc_actuator)

        foot_ids = [mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, f"col_{l}_foot") for l in ("fl", "fr", "rl", "rr")]
        self.foot_ids = torch.tensor(foot_ids, device=device)
        # Exact resting center height above ground: front spheres 16.0mm, rear facet_12_12_p5 boots 13.0mm!
        self.foot_r4 = torch.tensor([0.016, 0.016, 0.013, 0.013] if facet_deploy else [FOOT_R] * 4, dtype=torch.float32, device=device)[None, :]
        self.body_masses = torch.tensor(mjm.body_mass[1:], dtype=torch.float32, device=device)  # (13,)
        self.lo = torch.tensor(mjm.jnt_range[1:, 0], dtype=torch.float32, device=device)
        self.hi = torch.tensor(mjm.jnt_range[1:, 1], dtype=torch.float32, device=device)
        self.h0 = float(mjd.qpos[2])
        self.h_stand = 0.185
        self.world_down = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device)

        z = lambda *s: torch.zeros(*s, dtype=torch.float32, device=device)
        self.last_a = z(num_envs, 12)
        self.prev_a = z(num_envs, 12)
        self.delayed_tgt = z(num_envs, 12)
        self.delayed_tgt2 = z(num_envs, 12)
        self.delay_steps = torch.ones(num_envs, dtype=torch.long, device=device)
        self.target = z(num_envs, 12)
        self.cmd = z(num_envs, 3)
        self.cmd_eff = z(num_envs, 3)
        self.t_cmd = z(num_envs)
        self.phase = z(num_envs)
        self.gait_amp = z(num_envs)
        self.yaw_ref = z(num_envs)
        self.yaw_int = z(num_envs)
        self.hh_diff_wz = z(num_envs)
        self.qbias = z(num_envs, 12)
        self.use_delay = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.last_foot_clear = z(num_envs, 4)
        self.last_foot_vxy = z(num_envs, 4)
        self.last_leg_peak = torch.full((num_envs, 4), 0.035, dtype=torch.float32, device=device)

        # Stage-2 fine-tuning domain randomization buffers: exact tilted-gravity slopes, sustained pushes, payload, WalkVmc
        self.g_unit = self.world_down.expand(num_envs, 3).clone()
        self.slope_df = z(num_envs, len(self.body_masses), 3)
        self.payload_f = z(num_envs, 6)
        self.push_f = z(num_envs, 2)
        self.push_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.use_wvmc = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.wv_gxf = z(num_envs)
        self.wv_gyf = z(num_envs)
        self.wv_wxf = z(num_envs)
        self.wv_wyf = z(num_envs)
        self.wv_ip = z(num_envs)
        self.wv_ir = z(num_envs)
        self.wv_Dp = z(num_envs)
        self.wv_Dr = z(num_envs)
        self.wv_Dx = z(num_envs)

        self.prev_contact = torch.ones(num_envs, 4, dtype=torch.bool, device=device)
        self.air_t = z(num_envs, 4)
        self.peak_z = z(num_envs, 4)
        self.prev_foot_w = z(num_envs, 4, 3)
        self.liftoff_xy = z(num_envs, 4, 2)

        self.m_peak_mm = 0.0
        self.m_stride_mm = 0.0
        self.m_air_ms = 0.0
        self.m_land_cnt = 0

        self.cmd_lo = torch.tensor(self.CMD_LO, dtype=torch.float32, device=device)
        self.cmd_hi = torch.tensor(self.CMD_HI, dtype=torch.float32, device=device)

        self.reset(torch.ones(num_envs, dtype=torch.bool, device=device))
        wp.synchronize()

    def _ground_z(self, xy: torch.Tensor) -> torch.Tensor:
        """O(1) GPU lookup of terrain height under world (..., 2) XY coordinates."""
        if self.hf_z is None:
            return torch.zeros(xy.shape[:-1], dtype=torch.float32, device=self.dev)
        ix = ((xy[..., 0] - self.hf_x0) / self.hf_res).round().long().clamp(0, self.hf_nx - 1)
        iy = ((xy[..., 1] - self.hf_y0) / self.hf_res).round().long().clamp(0, self.hf_ny - 1)
        return self.hf_z[iy, ix]

    def _get_yaw(self) -> torch.Tensor:
        q = self.qpos[:, 3:7]
        return torch.atan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))

    def _resample_cmd(self, idx: torch.Tensor) -> None:
        k = len(idx)
        c = torch.zeros(k, 3, dtype=torch.float32, device=self.dev)
        u = torch.rand(k, device=self.dev)
        if self.finetune:
            # 8% stand | 28% straight walk | 30% pure sideways strafe | 14% pure yaw | 10% diagonal (vx+vy) | 10% curves
            m_walk = (u >= 0.08) & (u < 0.36)
            m_strafe = (u >= 0.36) & (u < 0.66)
            m_yaw = (u >= 0.66) & (u < 0.80)
            m_diag = (u >= 0.80) & (u < 0.90)
            m_curve = u >= 0.90
        else:
            # 10% stand | 30% straight walk | 30% pure sideways strafe | 15% pure yaw | 15% omni/curve
            m_walk = (u >= 0.10) & (u < 0.40)
            m_strafe = (u >= 0.40) & (u < 0.70)
            m_yaw = (u >= 0.70) & (u < 0.85)
            m_diag = torch.zeros(k, dtype=torch.bool, device=self.dev)
            m_curve = u >= 0.85

        vx_rand = self.cmd_lo[0] + torch.rand(k, device=self.dev) * (self.cmd_hi[0] - self.cmd_lo[0])
        vx_rand = torch.where(vx_rand.abs() < 0.06, torch.sign(vx_rand + 1e-6) * 0.12, vx_rand)
        vy_rand = self.cmd_lo[1] + torch.rand(k, device=self.dev) * (self.cmd_hi[1] - self.cmd_lo[1])
        vy_rand = torch.where(vy_rand.abs() < 0.05, torch.sign(vy_rand + 1e-6) * 0.10, vy_rand)
        wz_rand = self.cmd_lo[2] + torch.rand(k, device=self.dev) * (self.cmd_hi[2] - self.cmd_lo[2])
        wz_rand = torch.where(wz_rand.abs() < 0.12, torch.sign(wz_rand + 1e-6) * 0.25, wz_rand)

        c[m_walk, 0] = vx_rand[m_walk]
        c[m_strafe, 1] = vy_rand[m_strafe]
        c[m_yaw, 2] = wz_rand[m_yaw]
        if m_diag.any():
            c[m_diag, 0] = vx_rand[m_diag] * 0.80
            c[m_diag, 1] = vy_rand[m_diag] * 0.80
        sub = torch.rand(k, device=self.dev) < 0.5
        mc1 = m_curve & sub
        mc2 = m_curve & (~sub)
        c[mc1, 0] = vx_rand[mc1]
        c[mc1, 2] = wz_rand[mc1] * 0.65
        c[mc2, 1] = vy_rand[mc2]
        c[mc2, 2] = wz_rand[mc2] * 0.35

        self.cmd[idx] = c
        self.cmd_eff[idx] = c
        self.yaw_ref[idx] = self._get_yaw()[idx]
        self.yaw_int[idx] = 0.0
        self.hh_diff_wz[idx] = 0.0
        self.t_cmd[idx] = (torch.rand(k, device=self.dev) * 3.0 + 2.5) / self.dt

    def reset(self, mask: torch.Tensor) -> None:
        mjw.reset_data(self.m, self.d, reset=wp.from_torch(mask))
        idx = mask.nonzero().squeeze(-1)
        k = len(idx)
        if k == 0:
            return
        yaw = (torch.rand(k, device=self.dev) * 2.0 - 1.0) * math.pi
        if self.terrain:
            # Spawn across 6 tiles (facet_deploy balances 36% flat for crisp 1:1 speed + 35% stairs/slope + 29% bumps/blocks/ridge!)
            if self.facet_deploy:
                probs = torch.tensor([0.36, 0.11, 0.17, 0.18, 0.09, 0.09], device=self.dev)
            elif self.v6_polish:
                probs = torch.tensor([0.26, 0.10, 0.22, 0.22, 0.10, 0.10], device=self.dev)
            else:
                probs = torch.tensor([0.30, 0.14, 0.15, 0.15, 0.13, 0.13], device=self.dev)
            ti = torch.multinomial(probs, k, replacement=True)
            xy = self.tile_centers[ti] + (torch.rand(k, 2, device=self.dev) - 0.5) * 1.8
            self.qpos[idx, 0:2] = xy
            gz = self._ground_z(xy)
            self.qpos[idx, 2] = gz + self.h0 + 0.014
        else:
            self.qpos[idx, 0:2] = (torch.rand(k, 2, device=self.dev) - 0.5) * 0.2
            self.qpos[idx, 2] = self.h0 + 0.004
        self.qpos[idx, 3:7] = quat_from_yaw(yaw)
        q_init = (torch.rand(k, 12, device=self.dev) - 0.5) * 0.06
        q_init[:, SHOULDERS] = 0.0
        self.qpos[idx, 7:] = q_init
        self.qvel[idx] = 0.0

        self.last_a[idx] = 0.0
        self.prev_a[idx] = 0.0
        self.target[idx] = q_init
        self.delayed_tgt[idx] = q_init
        self.delayed_tgt2[idx] = q_init
        self.ctrl[idx] = q_init
        self.steps[idx] = 0
        self.phase[idx] = torch.rand(k, device=self.dev)
        self.gait_amp[idx] = 0.0
        self.qbias[idx] = (torch.rand(k, 12, device=self.dev) - 0.5) * (0.022 if self.asymmetric else 0.018)
        self.use_delay[idx] = torch.rand(k, device=self.dev) < 0.85
        # Variable 0/1/2-step UART bus transport delay (0ms 10%, 20ms 65%, 40ms 25%) in Stage-4 asymmetric mode
        u_del = torch.rand(k, device=self.dev)
        self.delay_steps[idx] = torch.where(u_del < 0.10, torch.zeros_like(idx), torch.where(u_del < 0.75, torch.ones_like(idx), torch.full_like(idx, 2)))
        self.last_foot_clear[idx] = 0.0
        self.last_foot_vxy[idx] = 0.0
        self.last_leg_peak[idx] = 0.035

        self.push_f[idx] = 0.0
        self.push_steps[idx] = 0
        self.wv_gxf[idx] = 0.0
        self.wv_gyf[idx] = 0.0
        self.wv_wxf[idx] = 0.0
        self.wv_wyf[idx] = 0.0
        self.wv_ip[idx] = 0.0
        self.wv_ir[idx] = 0.0
        self.wv_Dp[idx] = 0.0
        self.wv_Dr[idx] = 0.0
        self.wv_Dx[idx] = 0.0

        if self.finetune:
            if self.terrain:
                # Real 3D hfield provides slopes/stairs/bumps/blocks directly; keep world gravity vertical!
                self.g_unit[idx] = self.world_down.expand(k, 3)
                self.slope_df[idx] = 0.0
            else:
                # 50% flat, 50% exact tilted-gravity slope up to +-9 deg pitch & +-9 deg roll (combined <= 11 deg)
                sloped = torch.rand(k, device=self.dev) < 0.50
                sp = (torch.rand(k, device=self.dev) * 2.0 - 1.0) * math.radians(9.0) * sloped.float()
                sr = (torch.rand(k, device=self.dev) * 2.0 - 1.0) * math.radians(9.0) * sloped.float()
                ang = torch.hypot(sp, sr).clamp(min=1e-6)
                cap = math.radians(11.0)
                scale = torch.where(ang > cap, cap / ang, torch.ones_like(ang))
                sp = sp * scale
                sr = sr * scale
                gu = torch.stack([-torch.sin(sp), -torch.sin(sr) * torch.cos(sp), -torch.cos(sr) * torch.cos(sp)], dim=1)
                self.g_unit[idx] = gu
                dg = (gu - self.world_down) * 9.81  # (k, 3)
                self.slope_df[idx] = self.body_masses[None, :, None] * dg[:, None, :]
            # Random payload & CoM shift (+-0.18 kg vertical, +-0.025 Nm pitch/roll torque)
            pf = torch.zeros(k, 6, dtype=torch.float32, device=self.dev)
            pf[:, 2] = (torch.rand(k, device=self.dev) * 2.0 - 1.0) * 1.8
            pf[:, 3:5] = (torch.rand(k, 2, device=self.dev) * 2.0 - 1.0) * 0.025
            self.payload_f[idx] = pf
            # 75% run with exact WalkVmc (matching sim_panel & STM32), 25% raw policy
            self.use_wvmc[idx] = torch.rand(k, device=self.dev) < 0.75
        else:
            self.g_unit[idx] = self.world_down.expand(k, 3)
            self.slope_df[idx] = 0.0
            self.payload_f[idx] = 0.0
            self.use_wvmc[idx] = False

        self.prev_contact[idx] = True
        self.air_t[idx] = 0.0
        self.peak_z[idx] = self.foot_r4.expand(k, 4)
        fw = self.gx[idx][:, self.foot_ids, :]
        self.prev_foot_w[idx] = fw
        self.liftoff_xy[idx] = fw[:, :, :2]
        self._resample_cmd(idx)

    def grav(self) -> torch.Tensor:
        return quat_rot_inv(self.qpos[:, 3:7], self.g_unit)

    def _update_cmd_eff(self, integrate: bool = False) -> None:
        self.cmd_eff = self.cmd.clone()
        self.hh_diff_wz.zero_()
        if not self.finetune:
            return
        yaw_now = self._get_yaw()
        yawing = self.cmd[:, 2].abs() >= TURN_WZ
        self.yaw_ref = torch.where(yawing, yaw_now, self.yaw_ref)
        dyaw_err = torch.atan2(torch.sin(self.yaw_ref - yaw_now), torch.cos(self.yaw_ref - yaw_now))
        strafing = self.cmd[:, 1].abs() >= 0.015
        moving = (self.cmd[:, 0].abs() >= 0.015) | strafing
        if self.facet_deploy:
            kp_hh = torch.where(strafing, torch.full_like(dyaw_err, 3.4), torch.full_like(dyaw_err, 2.6))
            ki_hh = torch.where(strafing, torch.full_like(dyaw_err, 1.6), torch.full_like(dyaw_err, 1.8))
            mx_hh = torch.where(strafing, torch.full_like(dyaw_err, 0.60), torch.full_like(dyaw_err, 0.55))
            if integrate:
                self.yaw_int = torch.where(
                    yawing,
                    torch.zeros_like(self.yaw_int),
                    torch.where(moving, (self.yaw_int + ki_hh * dyaw_err * self.dt).clamp(-0.32, 0.32), self.yaw_int * 0.90),
                )
            wz_hh = (kp_hh * dyaw_err + self.yaw_int - 0.14 * self.qvel[:, 5]).clamp(-mx_hh, mx_hh)
            self.cmd_eff[:, 2] = torch.where(yawing, self.cmd[:, 2], wz_hh)
            self.hh_diff_wz = torch.where((~yawing) & (~strafing) & moving, wz_hh, torch.zeros_like(wz_hh))
        else:
            kp_hh = torch.where(strafing, torch.full_like(dyaw_err, 3.2), torch.full_like(dyaw_err, 2.0))
            mx_hh = torch.where(strafing, torch.full_like(dyaw_err, 0.55), torch.full_like(dyaw_err, 0.45))
            wz_hh = (kp_hh * dyaw_err).clamp(-mx_hh, mx_hh)
            self.cmd_eff[:, 2] = torch.where(yawing, self.cmd[:, 2], wz_hh)

    def obs(self) -> torch.Tensor:
        self._update_cmd_eff()
        q = self.qpos[:, 7:] + self.qbias
        qd = self.qvel[:, 6:]
        g = self.grav()
        gyro = self.qvel[:, 3:6]
        g = g + (torch.rand_like(g) * 2.0 - 1.0) * 0.015
        gyro = gyro + (torch.rand_like(gyro) * 2.0 - 1.0) * 0.025
        q = q + (torch.rand_like(q) * 2.0 - 1.0) * 0.008
        qd = qd + (torch.rand_like(qd) * 2.0 - 1.0) * 0.04
        jflag = torch.zeros(self.n, 1, dtype=torch.float32, device=self.dev)
        ph2 = 2.0 * math.pi * self.phase
        clk = torch.stack([torch.sin(ph2), torch.cos(ph2)], dim=1) * self.gait_amp[:, None]
        return torch.cat([g, gyro * 0.25, self.cmd_eff * self.cmd_scale_obs, q, qd * 0.05, self.last_a, jflag, clk], dim=1)

    def critic_obs(self, actor_obs: torch.Tensor) -> torch.Tensor:
        """68-dim privileged observation for Asymmetric Critic (zero deployment overhead on STM32/ROS2!)."""
        if not self.asymmetric:
            return actor_obs
        vb = quat_rot_inv(self.qpos[:, 3:7], self.qvel[:, 0:3])
        z_rel = (self.qpos[:, 2] - self._ground_z(self.qpos[:, 0:2]) - self.h_stand) * 10.0
        xy = self.qpos[:, 0:2]
        if self.hf_z is not None:
            dx = torch.tensor([[0.10, 0.0]], device=self.dev)
            dy = torch.tensor([[0.0, 0.10]], device=self.dev)
            sx = (self._ground_z(xy + dx) - self._ground_z(xy - dx)) / 0.20
            sy = (self._ground_z(xy + dy) - self._ground_z(xy - dy)) / 0.20
            slp = torch.stack([sx, sy], dim=1) * 5.0
        else:
            slp = torch.zeros(self.n, 2, dtype=torch.float32, device=self.dev)
        push_active = self.push_f * (self.push_steps > 0).float()[:, None] * 0.1
        priv = torch.cat([
            vb * 2.0,
            z_rel[:, None],
            self.last_foot_clear * 20.0,
            self.prev_contact.float(),
            push_active,
            slp,
            self.foot_fr - 1.0,
        ], dim=1)
        return torch.cat([actor_obs, priv], dim=1)

    def _step_walk_vmc(self, g: torch.Tensor, gyro: torch.Tensor):
        dt = self.dt
        a = dt / (V.WV_TAU + dt)
        self.wv_gxf = self.wv_gxf + a * (g[:, 0] - self.wv_gxf)
        self.wv_gyf = self.wv_gyf + a * (g[:, 1] - self.wv_gyf)
        aw = dt / (0.06 + dt)
        self.wv_wxf = self.wv_wxf + aw * (gyro[:, 0] - self.wv_wxf)
        self.wv_wyf = self.wv_wyf + aw * (gyro[:, 1] - self.wv_wyf)
        active = self.use_wvmc & (g[:, 2] < -0.82)
        gx_e = self.wv_gxf - self.wv_gxf.clamp(-V.WV_DEAD, V.WV_DEAD)
        gy_e = self.wv_gyf - self.wv_gyf.clamp(-V.WV_DEAD, V.WV_DEAD)
        ep = -gx_e * 0.103
        er = -gy_e * 0.100
        dep = -self.wv_wyf * 0.103
        der = self.wv_wxf * 0.100
        ip_a = (self.wv_ip + V.WV_KI * ep * dt).clamp(-V.WV_ZMAX, V.WV_ZMAX)
        ir_a = (self.wv_ir + V.WV_KI * er * dt).clamp(-V.WV_ZMAX, V.WV_ZMAX)
        flat_leak = max(0.0, 1.0 - dt / 1.5)
        ip_a = torch.where(self.wv_gxf.abs() < V.WV_DEAD, ip_a * flat_leak, ip_a)
        ir_a = torch.where(self.wv_gyf.abs() < V.WV_DEAD, ir_a * flat_leak, ir_a)
        Dp_a = (ip_a + V.WV_KP * ep + V.WV_KD * dep).clamp(-V.WV_ZMAX, V.WV_ZMAX)
        Dr_a = (ir_a + V.WV_KP * er + V.WV_KD * der).clamp(-V.WV_ZMAX, V.WV_ZMAX)
        Dx_a = (-V.WV_DX_K * (ip_a / 0.103)).clamp(-0.022, 0.022)
        lk = max(0.0, 1.0 - dt / V.WL_LEAK)
        self.wv_ip = torch.where(active, ip_a, self.wv_ip * lk)
        self.wv_ir = torch.where(active, ir_a, self.wv_ir * lk)
        self.wv_Dp = torch.where(active, Dp_a, self.wv_Dp * lk)
        self.wv_Dr = torch.where(active, Dr_a, self.wv_Dr * lk)
        self.wv_Dx = torch.where(active, Dx_a, self.wv_Dx * lk)
        return self.wv_Dp, self.wv_Dr, self.wv_Dx

    def step(self, raw_act: torch.Tensor):
        a = raw_act.clamp(-1.0, 1.0)
        a_filt = self.last_a + self.act_filter * (a - self.last_a)
        da = a_filt - self.last_a
        dda = a_filt - 2.0 * self.last_a + self.prev_a

        self._update_cmd_eff(integrate=True)
        moving_bool = (self.cmd[:, 0].abs() >= 0.015) | (self.cmd[:, 1].abs() >= 0.015) | (self.cmd[:, 2].abs() >= TURN_WZ)
        # Smoothly ramp gait_amp in/out over 0.35s
        amp_step = self.dt / 0.35
        self.gait_amp = torch.where(moving_bool, (self.gait_amp + amp_step).clamp(max=1.0), (self.gait_amp - amp_step).clamp(min=0.0))
        self.phase = (self.phase + torch.where(self.gait_amp > 0.01, self.dt / V.TROT_T, 0.0)) % 1.0

        # Base smooth high-lift omni cycloidal trot + learned residual (matches sim_panel & STM32 exactly!)
        yawing_b = self.cmd[:, 2].abs() >= TURN_WZ
        strafing_b = self.cmd[:, 1].abs() >= 0.015
        wz_ref = torch.where(yawing_b, self.cmd[:, 2], torch.where(strafing_b, self.cmd_eff[:, 2], torch.zeros_like(self.cmd[:, 2])))
        q_ref = torch_trot_ref(self.phase, self.cmd[:, 0], wz_ref, self.gait_amp, self.cmd[:, 1], self.hh_diff_wz if self.facet_deploy else None)
        raw_tgt = q_ref + a_filt * self.res_scale

        # Strictly lock shoulders at 0 rad (90 deg vertical) whenever NOT yawing and NOT strafing!
        lock_sh = (~yawing_b) & (~strafing_b)
        raw_tgt[:, SHOULDERS] = torch.where(lock_sh[:, None], torch.zeros_like(raw_tgt[:, SHOULDERS]), raw_tgt[:, SHOULDERS])

        if self.finetune:
            Dp, Dr, Dx = self._step_walk_vmc(self.grav(), self.qvel[:, 3:6])
            raw_tgt = torch_walk_vmc_targets(raw_tgt, Dp, Dr, Dx)

        next_tgt = torch.max(torch.min(raw_tgt, self.target + self.vmax_step), self.target - self.vmax_step).clamp(self.lo, self.hi)
        if self.asymmetric:
            cmd_to_sim = torch.where(
                self.delay_steps[:, None] == 0,
                next_tgt,
                torch.where(self.delay_steps[:, None] == 1, self.delayed_tgt, self.delayed_tgt2),
            )
            self.delayed_tgt2 = self.delayed_tgt.clone()
            self.delayed_tgt = next_tgt.clone()
        else:
            cmd_to_sim = torch.where(self.use_delay[:, None], self.delayed_tgt, next_tgt)
            self.delayed_tgt = next_tgt.clone()
        self.target = next_tgt
        self.ctrl[:] = cmd_to_sim

        # Apply exact tilted-gravity slope forces + payload + sustained multi-step external pushes!
        self.xfrc.zero_()
        if self.finetune:
            self.xfrc[:, 1:, :3] = self.slope_df
            self.xfrc[:, 1, :] = self.xfrc[:, 1, :] + self.payload_f
            # Start new multi-step push (4-15 N for 100-280 ms) with p=0.005/step when not currently pushed
            new_p = (self.push_steps <= 0) & (torch.rand(self.n, device=self.dev) < 0.005)
            if new_p.any():
                k = int(new_p.sum().item())
                ang = torch.rand(k, device=self.dev) * (2.0 * math.pi)
                mag_hi = 15.0 if self.asymmetric else 13.5
                mag = torch.rand(k, device=self.dev) * (mag_hi - 4.0) + 4.0
                self.push_f[new_p, 0] = mag * torch.cos(ang)
                self.push_f[new_p, 1] = mag * torch.sin(ang)
                self.push_steps[new_p] = torch.randint(5, 15, (k,), device=self.dev)
            active_p = self.push_steps > 0
            if active_p.any():
                self.xfrc[active_p, 1, :2] = self.xfrc[active_p, 1, :2] + self.push_f[active_p]
                self.push_steps = (self.push_steps - 1).clamp(min=0)
        else:
            p_push = torch.rand(self.n, device=self.dev) < 0.004
            if p_push.any():
                self.xfrc[p_push, 1, :2] = (torch.rand(int(p_push.sum()), 2, device=self.dev) - 0.5) * 5.0

        wp.capture_launch(self.graph)
        self.steps += 1

        qpos, qvel = self.qpos, self.qvel
        q = qpos[:, 7:]
        qd = qvel[:, 6:]
        g = self.grav()
        gyro = qvel[:, 3:6]
        vb = quat_rot_inv(qpos[:, 3:7], qvel[:, 0:3])
        z_ground = self._ground_z(qpos[:, 0:2])
        z = qpos[:, 2] - z_ground
        tau = self.qfrc[:, 6:]

        foot_w = self.gx[:, self.foot_ids, :]
        foot_v_xy = torch.linalg.norm((foot_w[:, :, :2] - self.prev_foot_w[:, :, :2]) / self.dt, dim=-1)
        foot_gz = self._ground_z(foot_w[:, :, :2])
        foot_h = foot_w[:, :, 2] - foot_gz
        foot_clear = (foot_h - self.foot_r4).clamp(min=0.0)
        contact = foot_h < (self.foot_r4 + 0.008)

        just_lifted = (~contact) & self.prev_contact
        just_landed = contact & (~self.prev_contact)
        self.liftoff_xy = torch.where(just_lifted[:, :, None], foot_w[:, :, :2], self.liftoff_xy)
        self.peak_z = torch.where(just_lifted, foot_h, torch.maximum(self.peak_z, foot_h))
        land_air = self.air_t.clone()
        land_peak = (self.peak_z - self.foot_r4).clamp(min=0.0)
        land_stride = torch.linalg.norm(foot_w[:, :, :2] - self.liftoff_xy, dim=-1)
        self.air_t = (self.air_t + self.dt) * (~contact).float()
        self.peak_z = torch.where(contact, self.foot_r4.expand_as(self.peak_z), self.peak_z)

        # ---- REWARD ----
        moving = moving_bool.float()
        still = 1.0 - moving
        yawing = (self.cmd[:, 2].abs() >= TURN_WZ).float()
        strafing = (self.cmd[:, 1].abs() >= 0.015).float()

        # 1. Exact vx, vy & wz tracking + strict yaw-angle hold during straight/sideways walking!
        err_vx = (self.cmd[:, 0] - vb[:, 0]) ** 2
        err_vy = (self.cmd[:, 1] - vb[:, 1]) ** 2
        if self.facet_deploy:
            err_lin = err_vx + 1.90 * err_vy
            err_wz = (self.cmd_eff[:, 2] - gyro[:, 2]) ** 2
            # Asymmetric under-speed deficit penalty eliminates flat/uphill/stair speed sag (unlocks 1:1 0.30 m/s & 6/6 rough terrain!)
            vx_def = torch.relu(self.cmd[:, 0].abs() - torch.sign(self.cmd[:, 0]) * vb[:, 0]) * (self.cmd[:, 0].abs() >= 0.05).float()
            vy_def = torch.relu(self.cmd[:, 1].abs() - torch.sign(self.cmd[:, 1]) * vb[:, 1]) * (self.cmd[:, 1].abs() >= 0.05).float()
            r_lin = (
                5.0 * torch.exp(-err_lin / 0.05)
                + 7.5 * torch.exp(-err_lin / 0.004)
                - 10.0 * err_lin.clamp(max=0.25)
                - 16.0 * (vx_def ** 2 + 1.5 * (vy_def ** 2)).clamp(max=0.16)
            )
            r_ang = 2.8 * torch.exp(-err_wz / 0.16) + 3.6 * torch.exp(-err_wz / 0.018)
        elif self.v6_polish:
            err_lin = err_vx + 1.90 * err_vy
            err_wz = (self.cmd_eff[:, 2] - gyro[:, 2]) ** 2
            # High-authority 1:1 speed tracking (strong quadratic pull eliminates uphill/stair/strafe speed sag!)
            r_lin = 4.5 * torch.exp(-err_lin / 0.06) + 7.0 * torch.exp(-err_lin / 0.005) - 8.5 * err_lin.clamp(max=0.25)
            r_ang = 2.8 * torch.exp(-err_wz / 0.16) + 3.6 * torch.exp(-err_wz / 0.018)
        elif self.asymmetric:
            err_lin = err_vx + 1.80 * err_vy
            err_wz = (self.cmd_eff[:, 2] - gyro[:, 2]) ** 2
            # Sharp Gaussian + quadratic deficit penalty so steep 10 deg uphills & full 0.30/0.16 commands never lag!
            r_lin = 4.2 * torch.exp(-err_lin / 0.06) + 5.8 * torch.exp(-err_lin / 0.006) - 3.5 * err_lin.clamp(max=0.25)
            r_ang = 2.8 * torch.exp(-err_wz / 0.16) + 3.4 * torch.exp(-err_wz / 0.018)
        elif self.finetune:
            err_lin = err_vx + 1.60 * err_vy
            err_wz = (self.cmd_eff[:, 2] - gyro[:, 2]) ** 2
            r_lin = 4.0 * torch.exp(-err_lin / 0.06) + 5.2 * torch.exp(-err_lin / 0.008)
            r_ang = 2.6 * torch.exp(-err_wz / 0.16) + 3.2 * torch.exp(-err_wz / 0.020)
        else:
            err_lin = err_vx + 1.35 * err_vy
            err_wz = (self.cmd[:, 2] - gyro[:, 2]) ** 2
            r_lin = 4.0 * torch.exp(-err_lin / 0.08) + 4.5 * torch.exp(-err_lin / 0.012)
            r_ang = 2.5 * torch.exp(-err_wz / 0.20) + 2.8 * torch.exp(-err_wz / 0.025)
        yaw_now = self._get_yaw()
        dyaw = torch.atan2(torch.sin(yaw_now - self.yaw_ref), torch.cos(yaw_now - self.yaw_ref))
        # Reset yaw_ref whenever yawing so we only lock heading when wz == 0 (straight walk & pure strafe!)
        self.yaw_ref = torch.where(yawing > 0.5, yaw_now, self.yaw_ref)
        if self.finetune:
            p_yaw_drift = -(3.2 + 2.5 * strafing) * (1.0 - yawing) * (gyro[:, 2] ** 2 + 2.2 * (dyaw ** 2))
        else:
            p_yaw_drift = -(2.5 + 2.0 * strafing) * (1.0 - yawing) * (gyro[:, 2] ** 2 + 1.5 * (dyaw ** 2))

        # 2. Gimbal-smooth Pitch, Roll, Height = 0.185 m ALWAYS (including sideways, slopes, pushes & yaw!)
        r_height = 2.8 * torch.exp(-((z - self.h_stand) / 0.016) ** 2) - 45.0 * (z - self.h_stand) ** 2
        p_orient = -28.0 * (g[:, 0] ** 2 + g[:, 1] ** 2) - 0.95 * (gyro[:, 0] ** 2 + gyro[:, 1] ** 2) - 4.0 * (vb[:, 2] ** 2)

        # 3. Follow the clean cycloidal trot silhouette (facet_deploy ALSO regularizes mean_knee so rear knees never stilt straight!)
        p_res = (-0.05 if self.facet_deploy else (-0.08 if self.v6_polish else (-0.11 if self.asymmetric else (-0.16 if self.finetune else -0.35)))) * (a_filt ** 2).sum(dim=1)
        mean_hip_f = 0.5 * (q[:, 1] + q[:, 4])
        mean_hip_r = 0.5 * (q[:, 7] + q[:, 10])
        mean_knee_f = 0.5 * (q[:, 2] + q[:, 5])
        mean_knee_r = 0.5 * (q[:, 8] + q[:, 11])
        p_bias = (-2.0 if (self.v6_polish or self.facet_deploy) else (-2.4 if self.asymmetric else (-2.8 if self.finetune else -4.0))) * (mean_hip_f ** 2 + mean_hip_r ** 2)
        if self.facet_deploy:
            p_bias = p_bias - 2.2 * (mean_knee_f ** 2 + mean_knee_r ** 2)
        p_still = -6.0 * still * (q ** 2).sum(dim=1)

        # 4. Reward smooth high foot lift & clean diagonal contact matching trot_ref
        sw = 1.0 - V.TROT_DUTY
        leg_off = torch.tensor([0.0, 0.5, 0.5, 0.0], dtype=torch.float32, device=self.dev)
        p_leg = (self.phase[:, None] - leg_off[None, :]) % 1.0
        want_sw = (p_leg < sw) & moving_bool[:, None]
        want_st = ~want_sw

        pure_lat = (self.cmd[:, 1].abs() >= 0.015) & (self.cmd[:, 0].abs() < 0.015) & (self.cmd[:, 2].abs() < TURN_WZ)
        lift_tgt = torch.where(pure_lat, torch.full_like(moving, V.TROT_LIFT_LAT), torch.full_like(moving, V.TROT_LIFT))
        s_sw = (p_leg / sw).clamp(0.0, 1.0)
        z_des = lift_tgt[:, None] * torch.pow(torch.sin(math.pi * s_sw).clamp(min=0.0), 1.5)
        r_swing_z = (2.8 if self.facet_deploy else (3.2 if self.v6_polish else 2.0)) * (want_sw.float() * torch.exp(-((foot_clear - z_des) / 0.016) ** 2)).sum(dim=1) * moving
        r_stance = 0.6 * (want_st.float() * contact.float()).sum(dim=1) * moving
        p_slip = -2.2 * (contact.float() * (foot_v_xy ** 2)).sum(dim=1)

        # Soft touchdown bonus, lowest-foot lift guarantee (prevents rear toe-stubbing on 2 cm stairs!), & stumble penalty
        foot_vz = (foot_w[:, :, 2] - self.prev_foot_w[:, :, 2]) / self.dt
        p_impact = (-0.85 if self.facet_deploy else (-0.9 if self.v6_polish else (-1.0 if self.finetune else -0.8))) * (just_landed.float() * (foot_vz ** 2)).sum(dim=1)
        valid_step = just_landed & (land_air > 0.08) & (land_air < 0.45)
        self.last_leg_peak = torch.where(valid_step, land_peak, self.last_leg_peak)
        if self.facet_deploy:
            r_min_lift = 3.0 * (self.last_leg_peak.amin(dim=1) / 0.038).clamp(0.0, 1.0) * moving
        elif self.v6_polish:
            # Guarantee ALL 4 feet (including rear feet!) clear >= 42 mm cleanly over 2.0-2.2 cm stair risers
            r_min_lift = 3.2 * (self.last_leg_peak.amin(dim=1) / 0.042).clamp(0.0, 1.0) * moving
        elif self.asymmetric:
            r_min_lift = 1.8 * (self.last_leg_peak.amin(dim=1) / 0.036).clamp(0.0, 1.0) * moving
        else:
            r_min_lift = 0.0
        # Stumble = sharp horizontal foot arrest while trying to swing low (< 26 mm clearance)
        stumble = want_sw & (foot_clear < 0.026) & ((self.last_foot_vxy - foot_v_xy) > 0.30)
        p_stumble = (-1.8 if (self.v6_polish or self.facet_deploy) else -1.2) * stumble.float().sum(dim=1) * moving if self.asymmetric else 0.0
        r_td = (
            (2.2 if (self.v6_polish or self.facet_deploy) else 1.6) * (valid_step.float() * (land_peak / 0.044).clamp(0.0, 1.15)).sum(dim=1)
            + (2.6 if self.facet_deploy else (2.4 if self.v6_polish else 2.0)) * (valid_step.float() * (land_stride / 0.095).clamp(0.0, 1.30)).sum(dim=1)
        ) * moving + r_min_lift + p_stumble

        # 5. ULTRA-SMOOTH actuators: keep strong da/dda anti-jitter while avoiding qd/tau speed choke on climb & stride!
        if self.facet_deploy:
            p_smooth = (
                -0.36 * (da ** 2).sum(dim=1)
                - 0.26 * (dda ** 2).sum(dim=1)
                - 0.0020 * (qd ** 2).sum(dim=1)
                - 0.0008 * (tau ** 2).sum(dim=1)
            )
        elif self.v6_polish:
            p_smooth = (
                -0.42 * (da ** 2).sum(dim=1)
                - 0.32 * (dda ** 2).sum(dim=1)
                - 0.0040 * (qd ** 2).sum(dim=1)
                - 0.0018 * (tau ** 2).sum(dim=1)
            )
        elif self.finetune:
            p_smooth = (
                -0.42 * (da ** 2).sum(dim=1)
                - 0.32 * (dda ** 2).sum(dim=1)
                - 0.010 * (qd ** 2).sum(dim=1)
                - 0.005 * (tau ** 2).sum(dim=1)
            )
        else:
            p_smooth = (
                -0.35 * (da ** 2).sum(dim=1)
                - 0.25 * (dda ** 2).sum(dim=1)
                - 0.008 * (qd ** 2).sum(dim=1)
                - 0.004 * (tau ** 2).sum(dim=1)
            )

        fall = (g[:, 2] > -0.55) | (z < 0.09)
        if self.terrain:
            # Reset cleanly if robot walks off outer 5.7m / 3.7m border of heightfield
            oob = (qpos[:, 0].abs() > 5.7) | (qpos[:, 1].abs() > 3.7)
            timeout_oob = oob & ~fall
        else:
            timeout_oob = torch.zeros_like(fall)
        rew = (
            r_lin + r_ang + p_yaw_drift
            + r_height + p_orient
            + p_res + p_bias + p_still
            + r_swing_z + r_stance + p_slip + p_impact + r_td
            + p_smooth
            - (14.0 if self.finetune else 10.0) * fall.float()
        ).clamp(min=-8.0)

        mv_land = valid_step & moving_bool[:, None]
        if mv_land.any():
            cnt = int(mv_land.sum().item())
            self.m_peak_mm += float(land_peak[mv_land].sum().item()) * 1000.0
            self.m_stride_mm += float(land_stride[mv_land].sum().item()) * 1000.0
            self.m_air_ms += float(land_air[mv_land].sum().item()) * 1000.0
            self.m_land_cnt += cnt

        self.prev_contact = contact
        self.last_foot_clear = foot_clear
        self.last_foot_vxy = foot_v_xy
        self.prev_foot_w = foot_w.clone()
        self.prev_a = self.last_a.clone()
        self.last_a = a_filt

        timeout = (self.steps >= self.max_steps) | timeout_oob
        self.t_cmd -= 1
        rs = (self.t_cmd <= 0).nonzero().squeeze(-1)
        if len(rs):
            self._resample_cmd(rs)

        done = fall | timeout
        info = {
            "timeout": timeout & ~fall,
            "z": float(z.mean().item()),
            "tilt_deg": float(torch.rad2deg(torch.hypot(g[:, 0], g[:, 1])).mean().item()),
            "hip_f_deg": float(torch.rad2deg(mean_hip_f.abs()).mean().item()),
            "hip_r_deg": float(torch.rad2deg(mean_hip_r.abs()).mean().item()),
            "vx_err": float((self.cmd[:, 0] - vb[:, 0]).abs().mean().item()),
            "vy_err": float((self.cmd[:, 1] - vb[:, 1]).abs().mean().item()),
            "wz_err": float((self.cmd[:, 2] - gyro[:, 2]).abs().mean().item()),
        }
        if done.any():
            self.reset(done)
        return self.obs(), rew, done, info


_PERM_12 = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
_SIGN_12 = [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0]
# Mirroring left<->right swaps diagonal pairs -> phase shifts by +0.5 -> sin & cos both negate!
_OBS_PERM = [0, 1, 2, 3, 4, 5, 6, 7, 8] + [9 + i for i in _PERM_12] + [21 + i for i in _PERM_12] + [33 + i for i in _PERM_12] + [45, 46, 47]
_OBS_SIGN = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0] + _SIGN_12 + _SIGN_12 + _SIGN_12 + [1.0, -1.0, -1.0]


class ActorCritic(nn.Module):
    def __init__(self, n_obs: int, n_act: int, hidden=(256, 256, 128), init_std: float = 0.25, n_critic_obs: int | None = None):
        super().__init__()
        c_obs = n_obs if n_critic_obs is None else n_critic_obs

        def mlp(in_dim: int, out_dim: int):
            layers, d = [], in_dim
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ELU()]
                d = h
            layers.append(nn.Linear(d, out_dim))
            return nn.Sequential(*layers)

        self.actor = mlp(n_obs, n_act)
        # Initialize final actor layer near zero so iter 0 starts right at clean trot_ref!
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.critic = mlp(c_obs, 1)
        self.log_std = nn.Parameter(torch.full((n_act,), math.log(init_std)))

    def dist(self, o: torch.Tensor):
        std = self.log_std.clamp(-3.2, -0.3).exp()
        return torch.distributions.Normal(self.actor(o), std)

    def value(self, co: torch.Tensor) -> torch.Tensor:
        return self.critic(co).squeeze(-1)


class PPO:
    def __init__(self, ac: ActorCritic, lr=5e-4, clip=0.2, ent=0.002, epochs=5, mbs=4, gamma=0.99, lam=0.95, kl_target=0.01, mirror_coef=0.5):
        self.ac, self.clip, self.ent, self.epochs, self.mbs = ac, clip, ent, epochs, mbs
        self.gamma, self.lam, self.kl_t, self.lr, self.mirror_coef = gamma, lam, kl_target, lr, mirror_coef
        self.opt = torch.optim.Adam(ac.parameters(), lr=lr)
        dev = next(ac.parameters()).device
        self._op = torch.tensor(_OBS_PERM, dtype=torch.long, device=dev)
        self._os = torch.tensor(_OBS_SIGN, dtype=torch.float32, device=dev)
        self._ap = torch.tensor(_PERM_12, dtype=torch.long, device=dev)
        self._as = torch.tensor(_SIGN_12, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def gae(self, rew, val, done, last_val, tmo_boot):
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        last = 0.0
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val[t + 1]
            nd = 1.0 - done[t].float()
            delta = rew[t] + self.gamma * (nv * nd + tmo_boot[t]) - val[t]
            last = delta + self.gamma * self.lam * nd * last
            adv[t] = last
        return adv, adv + val

    def update(self, obs, cobs, act, logp, adv, ret, critic_only: bool = False):
        T, N = obs.shape[:2]
        B = T * N
        obs = obs.reshape(B, -1)
        cobs = cobs.reshape(B, -1)
        act = act.reshape(B, -1)
        logp = logp.reshape(B)
        adv = adv.reshape(B)
        ret = ret.reshape(B)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        kl_acc = 0.0
        n_upd = 0
        for _ in range(self.epochs):
            perm = torch.randperm(B, device=obs.device)
            for mb in perm.chunk(self.mbs):
                ob = obs[mb]
                cob = cobs[mb]
                vl = 0.5 * (ret[mb] - self.ac.value(cob)).pow(2).mean()
                if critic_only:
                    loss = vl
                else:
                    d = self.ac.dist(ob)
                    nl = d.log_prob(act[mb]).sum(-1)
                    ratio = (nl - logp[mb]).exp()
                    pl = -torch.min(ratio * adv[mb], ratio.clamp(1.0 - self.clip, 1.0 + self.clip) * adv[mb]).mean()
                    mir_loss = 0.0
                    if self.mirror_coef > 0:
                        ob_m = ob[:, self._op] * self._os
                        mu_m = self.ac.actor(ob_m)
                        mu_ref = (d.mean[:, self._ap] * self._as).detach()
                        mir_loss = self.mirror_coef * (mu_m - mu_ref).pow(2).mean()
                    loss = pl + vl - self.ent * d.entropy().sum(-1).mean() + mir_loss
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), 1.0)
                self.opt.step()
                if not critic_only:
                    with torch.no_grad():
                        kl_acc += float(((logp[mb] - nl) / 12.0).abs().mean().item())
                        n_upd += 1
            if not critic_only:
                k = kl_acc / max(1, n_upd)
                if k > 2.0 * self.kl_t:
                    self.lr = max(4e-5, self.lr / 1.4)
                elif k < 0.5 * self.kl_t and k > 0:
                    self.lr = min(1.0e-3, self.lr * 1.2)
                for g in self.opt.param_groups:
                    g["lr"] = self.lr
        return kl_acc / max(1, n_upd)


def save_ckpt(ac: ActorCritic, out_dir: str, it: int, name: str = "model.pt") -> None:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    torch.save({"model_state_dict": ac.state_dict(), "hidden": (256, 256, 128), "iter": it}, path)
    dep_path = os.path.join(out_dir, "deploy.json")
    with open(dep_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "act_filter": 0.4,
                "walk_level": False,
                "calib": "off",
                "native_gait": True,
                "trot_residual": True,
                "omni_strafe": True,
                "note": "Ultra-smooth omni-directional (vx+vy+wz) cycloidal trot + Residual PPO around q=0 with strict yaw hold",
            },
            f,
            indent=1,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "walk_natural_v5"))
    ap.add_argument("--load", default=None)
    ap.add_argument("--finetune", action="store_true", help="Stage-2 robustness & precision fine-tuning (slopes, pushes, locked-shoulder steering, WalkVmc)")
    ap.add_argument("--terrain", action="store_true", help="Stage-3 real 3D rough-terrain heightfield (flat, +-1.5cm bumps, 10deg slope/ridge, 2cm stairs, +-1cm blocks)")
    ap.add_argument("--asymmetric", action="store_true", help="Stage-4 SOTA Asymmetric Actor-Critic (68-dim privileged critic, 48-dim deployable actor, 0-2 step delay DR, min-lift & stumble)")
    ap.add_argument("--crisp_terrain", action="store_true", help="Use exact 1 cm heightfield resolution (sharp 2.2 cm stair risers & 10.8 deg slopes)")
    ap.add_argument("--v6_polish", action="store_true", help="Stage-4B climb & 1:1 speed polish: 42mm min-lift guarantee, 44% stair/slope sampling, unchoked qd/tau with full da/dda smoothness")
    ap.add_argument("--facet_deploy", action="store_true", help="Stage-5 TRUE deploy-geometry training: exact facet_12_12_p5 rear TPU boots + DC-motor KP/KD/torque DR + PID diff_wz + anti-stiff-knee + under-speed deficit pull")
    ap.add_argument("--critic_warmup", type=int, default=15, help="Critic-only warmup iters when expanding critic to asymmetric 68-dim")
    ap.add_argument("--init_std", type=float, default=0.14, help="Reset actor std on --finetune resume")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    dev = "cuda:0"
    env = NaturalResidualEnv(
        num_envs=args.envs,
        device=dev,
        seed=args.seed,
        finetune=args.finetune,
        terrain=args.terrain,
        asymmetric=args.asymmetric,
        crisp_terrain=args.crisp_terrain,
        v6_polish=args.v6_polish,
        facet_deploy=args.facet_deploy,
    )
    c_obs_dim = env.NUM_CRITIC_OBS if args.asymmetric else env.NUM_OBS
    ac = ActorCritic(env.NUM_OBS, env.NUM_ACT, (256, 256, 128), init_std=args.init_std if args.finetune else 0.25, n_critic_obs=c_obs_dim).to(dev)
    critic_expanded = False
    if args.load:
        ck = torch.load(args.load, map_location=dev, weights_only=False)
        sd = ck.get("model_state_dict", ck.get("model"))
        old_c0 = sd.get("critic.0.weight")
        if old_c0 is not None and old_c0.shape[1] != c_obs_dim:
            # Smoothly expand 48-in pretrained critic -> 68-in privileged critic (zero-init new 20 privileged columns!)
            new_sd = ac.state_dict()
            for k, v in sd.items():
                if k == "critic.0.weight":
                    w_new = torch.zeros_like(new_sd[k])
                    w_new[:, : v.shape[1]] = v
                    new_sd[k] = w_new
                elif k in new_sd and new_sd[k].shape == v.shape:
                    new_sd[k] = v
            ac.load_state_dict(new_sd)
            critic_expanded = True
        else:
            ac.load_state_dict(sd)
        if args.finetune:
            with torch.no_grad():
                ac.log_std.fill_(math.log(args.init_std))
        print(
            f"Resumed from {args.load} (finetune={args.finetune}, asym={args.asymmetric}, crisp={args.crisp_terrain}, "
            f"critic_expanded={critic_expanded}, std={ac.log_std.exp().mean().item():.3f})",
            flush=True,
        )

    ppo = PPO(
        ac,
        lr=2.5e-4 if args.finetune else 5e-4,
        ent=0.0006 if args.asymmetric else (0.0008 if args.finetune else 0.002),
        kl_target=0.008 if args.finetune else 0.01,
        mirror_coef=0.85 if args.asymmetric else (0.8 if args.finetune else 0.5),
    )
    T, N = args.horizon, args.envs
    obs = env.obs()
    cobs = env.critic_obs(obs)
    t0 = time.time()
    best_rew = -1e9
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")

    O = torch.zeros(T, N, env.NUM_OBS, device=dev)
    CO = torch.zeros(T, N, c_obs_dim, device=dev)
    A = torch.zeros(T, N, 12, device=dev)
    L = torch.zeros(T, N, device=dev)
    R = torch.zeros(T, N, device=dev)
    V_buf = torch.zeros(T, N, device=dev)
    D = torch.zeros(T, N, dtype=torch.bool, device=dev)
    TB = torch.zeros(T, N, device=dev)

    warmup_iters = args.critic_warmup if (args.asymmetric and (critic_expanded or args.v6_polish or args.facet_deploy)) else 0
    for it in range(args.iters):
        if args.finetune:
            frac = max(0, it - warmup_iters) / max(1, args.iters - warmup_iters - 1)
            lr_cap = 2.5e-5 + 0.5 * (2.5e-4 - 2.5e-5) * (1.0 + math.cos(math.pi * frac))
            if ppo.lr > lr_cap:
                ppo.lr = lr_cap
                for pg in ppo.opt.param_groups:
                    pg["lr"] = ppo.lr
        rew_sum = 0.0
        falls = 0
        TB.zero_()
        last_info = {}
        for t in range(T):
            with torch.no_grad():
                dist = ac.dist(obs)
                act = dist.sample()
                val = ac.value(cobs)
                lp = dist.log_prob(act).sum(-1)
            o2, r, done, info = env.step(act)
            co2 = env.critic_obs(o2)
            O[t], CO[t], A[t], L[t], R[t], V_buf[t], D[t] = obs, cobs, act, lp, r, val, done
            if info["timeout"].any():
                with torch.no_grad():
                    TB[t] = ac.value(co2) * info["timeout"].float()
            obs, cobs = o2, co2
            rew_sum += float(r.mean().item())
            falls += int((done & ~info["timeout"]).sum().item())
            last_info = info

        with torch.no_grad():
            lv = ac.value(cobs)
        adv, ret = ppo.gae(R, V_buf, D, lv, TB)
        kl = ppo.update(O, CO, A, L, adv, ret, critic_only=(it < warmup_iters))
        mean_r = rew_sum / T

        if it % 10 == 0 or it == args.iters - 1:
            sps = (it + 1) * T * N / max(1e-3, time.time() - t0)
            pk = env.m_peak_mm / max(1, env.m_land_cnt)
            st = env.m_stride_mm / max(1, env.m_land_cnt)
            air = env.m_air_ms / max(1, env.m_land_cnt)
            std_m = float(ac.log_std.clamp(-3.2, -0.3).exp().mean().item())
            rec = {
                "it": it, "rew": round(mean_r, 4), "falls": falls, "z": round(last_info["z"], 4),
                "tilt_deg": round(last_info["tilt_deg"], 3), "vx_err": round(last_info["vx_err"], 4),
                "vy_err": round(last_info["vy_err"], 4), "wz_err": round(last_info["wz_err"], 4),
                "lift_mm": round(pk, 2), "stride_mm": round(st, 2), "air_ms": round(air, 1),
                "std": round(std_m, 4), "lr": ppo.lr, "kl": round(kl, 5), "sps": round(sps, 1),
            }
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")
            if it % 20 == 0 or it == args.iters - 1:
                env.m_peak_mm = env.m_stride_mm = env.m_air_ms = 0.0
                env.m_land_cnt = 0
                tag = " [CRITIC-WARMUP]" if it < warmup_iters else ""
                print(
                    f"it {it:4d}/{args.iters} | r={mean_r:6.2f} falls={falls:4d} z={last_info['z']:.3f} "
                    f"tilt={last_info['tilt_deg']:4.1f}° hipF/R={last_info['hip_f_deg']:4.1f}/{last_info['hip_r_deg']:4.1f}° "
                    f"vxE={last_info['vx_err']:.3f} vyE={last_info['vy_err']:.3f} wzE={last_info['wz_err']:.3f} | "
                    f"lift={pk:4.1f}mm stride={st:4.1f}mm air={air:3.0f}ms | std={std_m:.2f} lr={ppo.lr:.1e} {sps:,.0f} sps{tag}",
                    flush=True,
                )

        if it >= max(warmup_iters + 30, 40 if args.finetune else 60) and mean_r > best_rew:
            best_rew = mean_r
            save_ckpt(ac, args.out, it, "model_best.pt")
        if it % 100 == 0 or it == args.iters - 1:
            save_ckpt(ac, args.out, it, "model.pt")

    print(f"Done! Saved final model to {os.path.join(args.out, 'model.pt')} (best_rew={best_rew:.2f})", flush=True)


if __name__ == "__main__":
    main()
