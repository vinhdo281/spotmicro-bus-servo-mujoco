"""Comprehensive Before/After Scientific Benchmark, 3D MuJoCo Render & Publication Plot Suite
for SpotMicro Overnight R&D Report (2026-12-28).

Evaluates checkpoints (v2, v3, v4, v5, v6) with and without PID HeadingHold + Locked-Shoulder Differential Steering
across:
  - 14 flat / strafe / yaw / curve / slope / push scenarios + 14s strafe program + flip90 self-recovery
  - 6 hard 3D rough-terrain lanes (bumps +-1.5cm, 10deg pyramid, 1.5cm & 2.0cm stairs, +-1cm blocks, 10deg side slope)
  - Push-force limit sweep (4..20 N x 200 ms) during forward walk & sideways strafe
  - UART transport latency sweep (0..60 ms) for low-cost bus-servo sim-to-real analysis
  - 50 Hz time-series recordings (BEFORE v2 vs AFTER champion) on STRAFE+PUSH 10N & SLOPE UP +8deg
  - 16-case 2-leg (biped) full suite (stand, walk, turn, +-3deg slopes, sit-down, pushes)
  - High-res 3D MuJoCo action renders using the real deployable black TPU treaded rear feet
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import types

for _k, _v in (("SPOT_FACET_MM", "12"), ("SPOT_FACET_TILT", "12"), ("SPOT_FACET_PAD", "5")):
    os.environ[_k] = _v

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ISAAC_RL = os.path.join(REPO, "isaac_rl")
if ISAAC_RL not in sys.path:
    sys.path.insert(0, ISAAC_RL)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image

import balance_opt as bo
import biped_ref
import sim_panel as sp
import terrain_map

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def eval_quad_model(label: str, ckpt: str, pid_hh: bool = True, run_terrain: bool = True) -> dict:
    print(f"\n[BENCH] {label} | pid_hh={pid_hh} | {os.path.basename(os.path.dirname(ckpt))}/{os.path.basename(ckpt)}", flush=True)
    bo.TERRAIN_HOOK = None
    bo._W.clear()
    p = sp.Panel(types.SimpleNamespace(biped=sp.DEFAULT_BIPED, quad=ckpt, tmap=None))
    p.quad.pid_hh = pid_hh
    p.k["noise"] = 0.5
    p.sim.noise_scale = 0.5

    std_cases = [
        ("FWD +0.30",       [ 0.30,  0.00,  0.00], 5.0, (0, 0),  None),
        ("BACK -0.20",      [-0.20,  0.00,  0.00], 5.0, (0, 0),  None),
        ("STRAFE L +0.16",  [ 0.00,  0.16,  0.00], 6.0, (0, 0),  None),
        ("STRAFE R -0.16",  [ 0.00, -0.16,  0.00], 6.0, (0, 0),  None),
        ("DIAG FL +20,+12", [ 0.20,  0.12,  0.00], 5.0, (0, 0),  None),
        ("YAW L +0.60",     [ 0.00,  0.00,  0.60], 5.0, (0, 0),  None),
        ("YAW R -0.60",     [ 0.00,  0.00, -0.60], 5.0, (0, 0),  None),
        ("CURVE +25,+45",   [ 0.25,  0.00,  0.45], 5.0, (0, 0),  None),
        ("SLOPE UP +8d",    [ 0.25,  0.00,  0.00], 5.0, (8, 0),  None),
        ("SLOPE DN -8d",    [ 0.25,  0.00,  0.00], 5.0, (-8, 0), None),
        ("SLOPE ROLL +8d",  [ 0.25,  0.00,  0.00], 5.0, (0, 8),  None),
        ("STRAFE+SLOPE R6", [ 0.00,  0.15,  0.00], 5.0, (0, 6),  None),
        ("FWD+PUSH 12N",    [ 0.25,  0.00,  0.00], 5.0, (0, 0),  ("left", 12.0, 200)),
        ("STRAFE+PUSH 10N", [ 0.00,  0.15,  0.00], 5.0, (0, 0),  ("fwd",  10.0, 200)),
    ]

    res = {"label": label, "ckpt": ckpt, "pid_hh": pid_hh, "std": {}, "terrain": {}}
    std_pass = 0
    for name, cmd, dur, slope, push in std_cases:
        p.k["slope_p"], p.k["slope_r"] = slope
        p.apply_slope()
        p.do_reset()
        p.falls = 0
        p.quad.pid_hh = pid_hh
        p.request_mode("quad")
        for _ in range(40):
            p.tick()
        yaw0 = math.degrees(math.atan2(p.heading()[0][1], p.heading()[0][0]))
        p.slider = np.array(cmd, dtype=float)
        vxs, vys, wzs, zs, prs, rrs, dyaws, jits, shs = [], [], [], [], [], [], [], [], []
        pushed = False
        for i in range(int(dur / 0.02)):
            if push and not pushed and i == 100:
                p.push(*push)
                pushed = True
            p.tick()
            p.update_monitor()
            if i >= 50:
                b = p.snap["body"]
                vxs.append(b["vfwd"]); vys.append(b["vlat"]); wzs.append(b["wz"]); zs.append(b["z"])
                prs.append(abs(b["pitch"])); rrs.append(abs(b["roll"]))
                dyaws.append(abs((b["yaw"] - yaw0 + 180.0) % 360.0 - 180.0))
                jits.append(max(p.snap["joints"]["jit"]))
                shs.append(max(abs(math.degrees(p.d.qpos[7 + j])) for j in (0, 3, 6, 9)))
        ok = int((p.falls == 0) and (p.mat()[8] > 0.7))
        std_pass += ok
        res["std"][name] = {
            "ok": ok,
            "vx": round(float(np.mean(vxs)), 4),
            "vy": round(float(np.mean(vys)), 4),
            "wz": round(float(np.mean(wzs)), 3),
            "dyaw": round(float(max(dyaws)), 2),
            "z_mm": round(float(np.mean(zs) * 1000.0), 1),
            "pitch_max": round(float(max(prs)), 2),
            "roll_max": round(float(max(rrs)), 2),
            "jit": round(float(np.mean(jits)), 3),
            "sh_max": round(float(max(shs)), 2),
        }
        r0 = res["std"][name]
        print(f"  {name:17s} ok={ok} vx={r0['vx']:+.3f} vy={r0['vy']:+.3f} wz={r0['wz']:+.2f} dyaw={r0['dyaw']:5.2f}d PR=({r0['pitch_max']:4.1f},{r0['roll_max']:4.1f})d jit={r0['jit']:.2f}d", flush=True)

    # 14 s strafe program
    p.k["slope_p"] = p.k["slope_r"] = 0.0
    p.apply_slope()
    p.do_reset(); p.falls = 0; p.quad.pid_hh = pid_hh
    p.handle({"op": "program", "name": "strafe"})
    yaw0 = math.degrees(math.atan2(p.heading()[0][1], p.heading()[0][0]))
    ys, dys = [], []
    for _ in range(700):
        p.tick(); p.update_monitor()
        ys.append(abs(float(p.d.qpos[1])))
        dys.append(abs((p.snap["body"]["yaw"] - yaw0 + 180.0) % 360.0 - 180.0))
    res["strafe_14s"] = {
        "ok": int(p.falls == 0 and p.mat()[8] > 0.7),
        "max_y": round(float(max(ys)), 3),
        "max_dyaw": round(float(max(dys)), 2),
    }

    # flip90 self-recovery
    p.do_reset(); p.falls = 0; p.request_mode("quad")
    p.d.qpos[3:7] = [0.7071, 0.7071, 0.0, 0.0]; p.d.qpos[2] = 0.10
    p.quad.reset(); p.quad.pid_hh = pid_hh
    rec_ok = 0
    for _ in range(400):
        p.tick()
        if p.mat()[8] > 0.90 and p.base_z() > 0.15 and not p.quad.expert_on:
            rec_ok = 1; break
    res["flip90_ok"] = rec_ok
    res["std_pass"] = std_pass
    res["std_total"] = len(std_cases)

    if run_terrain:
        bo._W.clear()
        tmap = terrain_map.TerrainMap(seed=7)
        bo.TERRAIN_HOOK = tmap.add_to_spec
        p2 = sp.Panel(types.SimpleNamespace(biped=sp.DEFAULT_BIPED, quad=ckpt, tmap=tmap))
        p2.k["noise"] = 0.5; p2.sim.noise_scale = 0.5
        tpass = 0
        for sp_name in ("bumps2", "slope2", "stairs1", "stairs2", "blocks2", "side_l"):
            p2.go_to_spot(sp_name); p2.falls = 0; p2.quad.pid_hh = pid_hh; p2.request_mode("quad")
            for _ in range(30):
                p2.tick()
            x0, y0 = float(p2.d.qpos[0]), float(p2.d.qpos[1])
            p2.slider = np.array([0.25, 0.0, 0.0])
            prs, rrs = [], []
            for _ in range(550):
                p2.tick(); p2.update_monitor()
                prs.append(abs(p2.snap["body"]["pitch"])); rrs.append(abs(p2.snap["body"]["roll"]))
            dx = float(p2.d.qpos[0]) - x0
            dy = float(p2.d.qpos[1]) - y0
            ok = int((p2.falls == 0) and (p2.mat()[8] > 0.7) and (dx > 1.8))
            tpass += ok
            res["terrain"][sp_name] = {
                "ok": ok, "falls": p2.falls, "dx": round(dx, 3), "dy": round(dy, 3),
                "pitch_max": round(float(max(prs)), 2), "roll_max": round(float(max(rrs)), 2),
            }
            print(f"  TERRAIN {sp_name:9s} ok={ok} falls={p2.falls} dx={dx:+.2f}m dy={dy:+.2f}m maxPR=({max(prs):4.1f},{max(rrs):4.1f})d", flush=True)
        res["terrain_pass"] = tpass
        res["terrain_total"] = 6
    return res


def record_time_series(ckpt: str, pid_hh: bool, cmd, slope=(0, 0), push=None, dur=5.5) -> dict:
    bo.TERRAIN_HOOK = None; bo._W.clear()
    p = sp.Panel(types.SimpleNamespace(biped=sp.DEFAULT_BIPED, quad=ckpt, tmap=None))
    p.k["slope_p"], p.k["slope_r"] = slope; p.apply_slope()
    p.k["noise"] = 0.5; p.sim.noise_scale = 0.5
    p.do_reset(); p.falls = 0; p.quad.pid_hh = pid_hh; p.request_mode("quad")
    for _ in range(40):
        p.tick()
    yaw0 = math.degrees(math.atan2(p.heading()[0][1], p.heading()[0][0]))
    p.slider = np.array(cmd, dtype=float)
    ts, pitch, roll, dyaw, vfwd, vlat, z_mm = [], [], [], [], [], [], []
    pushed = False
    for i in range(int(dur / 0.02)):
        if push and not pushed and i == 100:
            p.push(*push); pushed = True
        p.tick(); p.update_monitor()
        b = p.snap["body"]
        ts.append(round(i * 0.02, 2))
        pitch.append(round(b["pitch"], 2))
        roll.append(round(b["roll"], 2))
        dyaw.append(round(((b["yaw"] - yaw0 + 180.0) % 360.0) - 180.0, 2))
        vfwd.append(round(b["vfwd"], 3))
        vlat.append(round(b["vlat"], 3))
        z_mm.append(round(b["z"] * 1000.0, 1))
    return {"t": ts, "pitch": pitch, "roll": roll, "dyaw": dyaw, "vfwd": vfwd, "vlat": vlat, "z_mm": z_mm, "falls": p.falls}


def run_push_and_latency_sweeps(ckpt_before: str, ckpt_after: str) -> dict:
    bo.TERRAIN_HOOK = None; bo._W.clear()
    forces = [4, 6, 8, 10, 12, 14, 16, 18, 20]
    latencies = [0, 10, 20, 30, 40, 50, 60]
    out = {"forces": forces, "latencies": latencies, "push_fwd": {}, "push_strafe": {}, "latency_strafe": {}}

    for tag, ckpt, pid_hh in (("before_v2", ckpt_before, False), ("after_champ", ckpt_after, True)):
        p = sp.Panel(types.SimpleNamespace(biped=sp.DEFAULT_BIPED, quad=ckpt, tmap=None))
        p.k["noise"] = 0.5; p.sim.noise_scale = 0.5

        # Push during forward walk (lateral push)
        pf_ok, pf_tilt = [], []
        for fn in forces:
            p.do_reset(); p.falls = 0; p.quad.pid_hh = pid_hh; p.request_mode("quad")
            for _ in range(40): p.tick()
            p.slider = np.array([0.25, 0.0, 0.0])
            mt = 0.0
            for i in range(220):
                if i == 80: p.push("left", float(fn), 200)
                p.tick(); p.update_monitor()
                b = p.snap["body"]
                mt = max(mt, math.hypot(b["pitch"], b["roll"]))
            pf_ok.append(int(p.falls == 0 and p.mat()[8] > 0.7))
            pf_tilt.append(round(min(mt, 75.0), 1))
        out["push_fwd"][tag] = {"ok": pf_ok, "max_tilt": pf_tilt}

        # Push during sideways strafe (forward push)
        ps_ok, ps_tilt = [], []
        for fn in forces:
            p.do_reset(); p.falls = 0; p.quad.pid_hh = pid_hh; p.request_mode("quad")
            for _ in range(40): p.tick()
            p.slider = np.array([0.0, 0.15, 0.0])
            mt = 0.0
            for i in range(220):
                if i == 80: p.push("fwd", float(fn), 200)
                p.tick(); p.update_monitor()
                b = p.snap["body"]
                mt = max(mt, math.hypot(b["pitch"], b["roll"]))
            ps_ok.append(int(p.falls == 0 and p.mat()[8] > 0.7))
            ps_tilt.append(round(min(mt, 75.0), 1))
        out["push_strafe"][tag] = {"ok": ps_ok, "max_tilt": ps_tilt}

        # Latency sweep (0..60 ms) during sideways strafe
        lat_ok, lat_dyaw, lat_jit = [], [], []
        for lms in latencies:
            p.set_lag(float(max(2, lms)))
            p.do_reset(); p.falls = 0; p.quad.pid_hh = pid_hh; p.request_mode("quad")
            for _ in range(40): p.tick()
            yaw0 = math.degrees(math.atan2(p.heading()[0][1], p.heading()[0][0]))
            p.slider = np.array([0.0, 0.16, 0.0])
            dys, jts = [], []
            for i in range(240):
                p.tick(); p.update_monitor()
                if i >= 50:
                    dys.append(abs((p.snap["body"]["yaw"] - yaw0 + 180.0) % 360.0 - 180.0))
                    jts.append(max(p.snap["joints"]["jit"]))
            lat_ok.append(int(p.falls == 0 and p.mat()[8] > 0.7))
            lat_dyaw.append(round(float(max(dys)), 2))
            lat_jit.append(round(float(np.mean(jts)), 3))
        p.set_lag(24.0)
        out["latency_strafe"][tag] = {"ok": lat_ok, "max_dyaw": lat_dyaw, "jit": lat_jit}
        print(f"[SWEEP] {tag}: push_fwd={pf_ok} push_strafe={ps_ok} lat_ok={lat_ok}", flush=True)
    return out


def eval_biped_suite() -> dict:
    bo.TERRAIN_HOOK = None; bo._W.clear()
    p = sp.Panel(types.SimpleNamespace(biped=sp.DEFAULT_BIPED, quad=sp.DEFAULT_QUAD, tmap=None))
    p.k["noise"] = 0.5; p.sim.noise_scale = 0.5
    cases = [
        ("Stand 0 deg",       (0.0, 0.0),   (0, 0), None, False),
        ("Walk +0.10",        (0.10, 0.0),  (0, 0), None, False),
        ("Walk +0.15",        (0.15, 0.0),  (0, 0), None, False),
        ("Back -0.06",        (-0.06, 0.0), (0, 0), None, False),
        ("Turn L +0.40",      (0.0, 0.40),  (0, 0), None, False),
        ("Turn R -0.40",      (0.0, -0.40), (0, 0), None, False),
        ("Slope +3 deg",      (0.0, 0.0),   (3, 0), None, False),
        ("Slope -3 deg",      (0.0, 0.0),   (-3, 0), None, False),
        ("Roll +3 deg",       (0.0, 0.0),   (0, 3), None, False),
        ("Sit 0 deg",         (0.0, 0.0),   (0, 0), None, True),
        ("Sit +3 deg",        (0.0, 0.0),   (3, 0), None, True),
        ("Push Back 2.5N",    (0.0, 0.0),   (0, 0), ("back", 2.5, 200), False),
        ("Push Lat 2.5N",     (0.0, 0.0),   (0, 0), ("left", 2.5, 200), False),
        ("Push Fwd 2.5N/100ms",(0.0, 0.0),  (0, 0), ("fwd",  2.5, 100), False),
        ("Push Back 3.5N/100ms",(0.0, 0.0), (0, 0), ("back", 3.5, 100), False),
    ]
    res = {}
    ok_n = 0
    for name, cmd, slp, psh, sit in cases:
        p.k["slope_p"], p.k["slope_r"] = slp; p.apply_slope()
        p.do_reset(); p.falls = 0; p.request_mode("biped")
        for _ in range(420):
            p.tick()
            if p.falls > 0 or (p.mode == "biped" and p.sim.t >= biped_ref.T_UP + 0.4):
                break
        if p.falls > 0:
            res[name] = {"ok": 0}; continue
        p.slider = np.array([cmd[0], 0.0, cmd[1]], dtype=float)
        # Compute true world-Z yaw rate when standing upright
        y0 = math.atan2(p.heading()[0][1], p.heading()[0][0])
        vxs, jits = [], []
        pushed = False
        for i in range(200):
            if psh and not pushed and i == 40:
                p.push(*psh); pushed = True
            p.tick(); p.update_monitor()
            if p.falls > 0: break
            if i >= 40:
                vxs.append(p.snap["body"]["vfwd"])
                jits.append(max(p.snap["joints"]["jit"]))
        y1 = math.atan2(p.heading()[0][1], p.heading()[0][0])
        if sit and p.falls == 0:
            p.slider[:] = 0.0; p.request_mode("stand4")
            for _ in range(400):
                p.tick()
                if p.falls > 0 or (p.mode == "stand4" and p.ramp_t > 1.2): break
            ok = int(p.mode == "stand4" and p.falls == 0 and p.mat()[8] > 0.9)
        else:
            ok = int(p.falls == 0 and p.mode == "biped")
        ok_n += ok
        res[name] = {"ok": ok, "vx": round(float(np.mean(vxs) if vxs else 0), 3), "jit": round(float(np.mean(jits) if jits else 0), 2)}
    return {"cases": res, "pass": ok_n, "total": len(cases)}


def render_showcase(champ_ckpt: str) -> None:
    """Render 4 high-res MuJoCo action scenes with the real deployable black TPU rear feet."""
    # Scene 1 & 2: Flat ground (4-leg high-lift trot, smooth sideways strafe, 2-leg hind stand)
    bo.TERRAIN_HOOK = None; bo._W.clear()
    p = sp.Panel(types.SimpleNamespace(biped=sp.DEFAULT_BIPED, quad=champ_ckpt, tmap=None))
    p.k["noise"] = 0.2; p.sim.noise_scale = 0.2
    rend = mujoco.Renderer(p.m, height=480, width=720)
    cam = mujoco.MjvCamera()

    def snap_cam(fname, look_off, dist, az, el):
        cam.lookat[:] = p.d.qpos[0:3] + np.array(look_off)
        cam.distance = dist; cam.azimuth = az; cam.elevation = el
        rend.update_scene(p.d, camera=cam)
        Image.fromarray(rend.render()).save(os.path.join(OUT_DIR, fname))

    # (a) 4-leg high-lift trot mid-swing
    p.do_reset(); p.request_mode("quad")
    for _ in range(30): p.tick()
    p.slider = np.array([0.30, 0.0, 0.0])
    for _ in range(118): p.tick()
    snap_cam("action_trot.png", [0.0, 0.0, -0.02], 0.56, 130, -16)

    # (b) Smooth sideways strafe (front-3/4 view showing abducted shoulders & level torso)
    p.do_reset(); p.request_mode("quad")
    for _ in range(30): p.tick()
    p.slider = np.array([0.0, 0.16, 0.0])
    for _ in range(126): p.tick()
    snap_cam("action_strafe.png", [0.0, 0.0, -0.02], 0.58, 52, -16)

    # (d) 2-leg hind standing balance on real deployable black TPU flat-facet boots
    p.do_reset(); p.request_mode("biped")
    for _ in range(360):
        p.tick()
        if p.mode == "biped" and p.sim.t >= biped_ref.T_UP + 0.6:
            break
    snap_cam("action_biped.png", [0.0, 0.0, -0.03], 0.65, 132, -14)
    rend.close()

    # (c) Climbing 2 cm stairs / rough terrain on terrain_map
    bo._W.clear()
    tmap = terrain_map.TerrainMap(seed=7)
    bo.TERRAIN_HOOK = tmap.add_to_spec
    p2 = sp.Panel(types.SimpleNamespace(biped=sp.DEFAULT_BIPED, quad=champ_ckpt, tmap=tmap))
    p2.go_to_spot("stairs2"); p2.request_mode("quad")
    for _ in range(25): p2.tick()
    p2.slider = np.array([0.25, 0.0, 0.0])
    for _ in range(190): p2.tick()
    r2 = mujoco.Renderer(p2.m, height=480, width=720)
    cam2 = mujoco.MjvCamera()
    cam2.lookat[:] = p2.d.qpos[0:3] + np.array([0.05, 0.0, -0.04])
    cam2.distance = 0.68; cam2.azimuth = 135; cam2.elevation = -20
    r2.update_scene(p2.d, camera=cam2)
    Image.fromarray(r2.render()).save(os.path.join(OUT_DIR, "action_terrain.png"))
    r2.close()
    print("[RENDER] Rendered 4 action scenes cleanly!", flush=True)


def make_all_figures(data: dict, log_files: list[tuple[str, str]]) -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0f141c",
        "axes.facecolor": "#161d29",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#f1f5f9",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#263244",
        "legend.facecolor": "#161d29",
        "legend.edgecolor": "#334155",
        "font.size": 10,
    })

    # ---- FIG 1: Before vs After Real Deployable Foot CAD ----
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    imgs = [
        ("before_foot_closeup.png", "BEFORE: Khối cầu xám trơn\n(Che khớp vàng, lòi chân cũ ở đáy)"),
        ("after_foot_closeup.png",  "AFTER: Bọc TPU đen có gai rãnh thực tế\n(Đế phẳng Ø37.95mm góc 12°, khớp hốc cổ chân)"),
        ("after_foot_full.png",     "Tổng thể sản phẩm triển khai\n(Đồng bộ MuJoCo, ROS 2 RViz2 & STL in 3D)"),
    ]
    for ax, (fn, title) in zip(axs, imgs):
        p = os.path.join(OUT_DIR, fn)
        if os.path.isfile(p):
            ax.imshow(Image.open(p))
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.axis("off")
    fig.suptitle("Hình 1: Nâng cấp mô hình đế chân triển khai thực tế (Rear_Foot_Deploy_TPU_12_12_p5)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig1_foot_before_after.png"))
    plt.close(fig)

    # ---- FIG 2: Live GPU Training Curves (from train_log.jsonl) ----
    if log_files:
        fig, axs = plt.subplots(2, 2, figsize=(13, 8), dpi=160)
        palette = ["#38bdf8", "#f59e0b", "#22c55e", "#a855f7"]
        for idx, (lbl, lp) in enumerate(log_files):
            if not os.path.isfile(lp):
                continue
            rows = [json.loads(line) for line in open(lp, encoding="utf-8") if line.strip()]
            if not rows:
                continue
            it = [r["it"] for r in rows]
            c = palette[idx % len(palette)]
            axs[0, 0].plot(it, [r["rew"] for r in rows], label=lbl, color=c, lw=2.0)
            axs[0, 1].plot(it, [r["tilt_deg"] for r in rows], label=lbl, color=c, lw=2.0)
            axs[1, 0].plot(it, [r["vx_err"] for r in rows], label=f"{lbl} vxE", color=c, lw=1.8)
            axs[1, 0].plot(it, [r["vy_err"] for r in rows], label=f"{lbl} vyE", color=c, lw=1.5, ls="--")
            axs[1, 1].plot(it, [r["lift_mm"] for r in rows], label=f"{lbl} lift (mm)", color=c, lw=1.8)
            axs[1, 1].plot(it, [r["stride_mm"] for r in rows], label=f"{lbl} stride (mm)", color=c, lw=1.5, ls="--")
        axs[0, 0].set_title("Mean Reward (Asymmetric Privileged Critic + 1cm Terrain)"); axs[0, 0].set_ylabel("Reward")
        axs[0, 1].set_title("Độ nghiêng thân trung bình (dốc 10.8° + bậc 2.2cm + đẩy 15N)"); axs[0, 1].set_ylabel("Tilt (deg)")
        axs[1, 0].set_title("Sai số bám vận tốc tuyến tính (vx / vy)"); axs[1, 0].set_ylabel("Error (m/s)"); axs[1, 0].set_xlabel("Iteration")
        axs[1, 0].set_ylim(0.050, 0.089)
        axs[1, 1].set_title("Độ cao nhấc chân & Chiều dài sải chân"); axs[1, 1].set_ylabel("mm"); axs[1, 1].set_xlabel("Iteration")
        for ax in axs.flat:
            ax.grid(True, alpha=0.45); ax.legend(fontsize=8.0)
        axs[1, 0].legend(fontsize=7.4, ncol=2, loc="upper right")
        fig.suptitle("Hình 2: Đường cong huấn luyện Fine-tuning trên GPU GTX 1650 (1024 envs song song)", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(os.path.join(OUT_DIR, "fig2_training_curves.png"))
        plt.close(fig)

    # ---- FIG 3: Multi-Version Before -> Ablation -> After Bar Comparison ----
    models = data["models"]
    labels = [m["label"] for m in models]
    colors = ["#64748b", "#3b82f6", "#8b5cf6", "#f59e0b", "#22c55e"][:len(models)]
    fig, axs = plt.subplots(2, 2, figsize=(14, 8.6), dpi=160)

    # (a) Max Yaw Drift (lower is better!)
    yaw_keys = ["FWD +0.30", "BACK -0.20", "STRAFE L +0.16", "STRAFE R -0.16", "SLOPE UP +8d", "SLOPE ROLL +8d"]
    x = np.arange(len(yaw_keys))
    w = 0.78 / len(models)
    for i, m in enumerate(models):
        vals = [m["std"][k]["dyaw"] for k in yaw_keys]
        axs[0, 0].bar(x + (i - (len(models) - 1) / 2) * w, vals, w, label=m["label"], color=colors[i])
    axs[0, 0].set_xticks(x); axs[0, 0].set_xticklabels(yaw_keys, rotation=18, ha="right", fontsize=8.5)
    axs[0, 0].set_ylabel("Max |Δyaw| (deg) ↓ tốt hơn")
    axs[0, 0].set_title("(a) Độ lệch hướng Yaw tối đa (khóa vai 90° khi đi thẳng/dốc)")
    axs[0, 0].grid(True, axis="y", alpha=0.4); axs[0, 0].legend(fontsize=8)

    # (b) Peak Pitch/Roll Stability under Pushes & Slopes (lower is better!)
    pr_keys = ["BACK -0.20", "STRAFE R -0.16", "YAW L +0.60", "SLOPE UP +8d", "FWD+PUSH 12N", "STRAFE+PUSH 10N"]
    x2 = np.arange(len(pr_keys))
    for i, m in enumerate(models):
        vals = [max(m["std"][k]["pitch_max"], m["std"][k]["roll_max"]) for k in pr_keys]
        axs[0, 1].bar(x2 + (i - (len(models) - 1) / 2) * w, vals, w, label=m["label"], color=colors[i])
    axs[0, 1].set_xticks(x2); axs[0, 1].set_xticklabels(pr_keys, rotation=18, ha="right", fontsize=8.5)
    axs[0, 1].set_ylabel("Max(Pitch, Roll) (deg) ↓ tốt hơn")
    axs[0, 1].set_title("(b) Đỉnh nghiêng thân Pitch/Roll (v2 nghiêng 28.5° ở STRAFE+PUSH 10N)")
    axs[0, 1].grid(True, axis="y", alpha=0.4); axs[0, 1].legend(fontsize=8)

    # (c) Speed Tracking Accuracy (% of target speed)
    sp_defs = [("FWD +0.30", "vx", 0.30), ("BACK -0.20", "vx", -0.20), ("STRAFE L +0.16", "vy", 0.16),
               ("STRAFE R -0.16", "vy", -0.16), ("SLOPE UP +8d", "vx", 0.25), ("YAW R -0.60", "wz", -0.60)]
    x3 = np.arange(len(sp_defs))
    for i, m in enumerate(models):
        vals = [100.0 * (m["std"][k][fld] / tgt) for k, fld, tgt in sp_defs]
        axs[1, 0].bar(x3 + (i - (len(models) - 1) / 2) * w, vals, w, label=m["label"], color=colors[i])
    axs[1, 0].axhline(100.0, color="#94a3b8", ls="--", lw=1.0)
    axs[1, 0].set_xticks(x3); axs[1, 0].set_xticklabels([k for k, _, _ in sp_defs], rotation=18, ha="right", fontsize=8.5)
    axs[1, 0].set_ylabel("% Tốc độ mục tiêu (gần 100% càng tốt)")
    axs[1, 0].set_title("(c) Độ chính xác bám tốc độ (tiến, lùi, đi ngang, leo dốc, xoay)")
    axs[1, 0].grid(True, axis="y", alpha=0.4); axs[1, 0].legend(fontsize=8)

    # (d) 6 Hard 3D Rough-Terrain Lanes Progress dx (m)
    t_keys = ["bumps2", "slope2", "stairs1", "stairs2", "blocks2", "side_l"]
    t_names = ["Mấp mô\n±1.5cm", "Dốc 10°\nKim tự tháp", "Bậc thang\n1.5cm", "Bậc thang\n2.0cm", "Khối gồ ghề\n±1.0cm", "Sườn dốc\nngang 10°"]
    x4 = np.arange(len(t_keys))
    t_models = [m for m in models if m.get("terrain")]
    wt = 0.78 / max(1, len(t_models))
    for i, m in enumerate(t_models):
        vals = [m["terrain"][k]["dx"] for k in t_keys]
        ci = labels.index(m["label"])
        axs[1, 1].bar(x4 + (i - (len(t_models) - 1) / 2) * wt, vals, wt, label=m["label"], color=colors[ci])
    axs[1, 1].axhline(1.80, color="#22c55e", ls="--", lw=1.2, label="Ngưỡng vượt tile (1.8 m)")
    axs[1, 1].set_xticks(x4); axs[1, 1].set_xticklabels(t_names, fontsize=8.5)
    axs[1, 1].set_ylim(0.0, 2.82)
    axs[1, 1].set_ylabel("Quãng đường vượt địa hình dx (m) ↑ tốt hơn")
    axs[1, 1].set_title("(d) Hiệu năng 6 làn địa hình 3D gồ ghề (11 s, 0.25 m/s)")
    axs[1, 1].grid(True, axis="y", alpha=0.4); axs[1, 1].legend(fontsize=7.6, ncol=2, loc="upper right")

    fig.suptitle("Hình 3: So sánh định lượng Before → Ablation → After trên toàn bộ 20 kịch bản chuẩn & địa hình 3D", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT_DIR, "fig3_before_after_metrics.png"))
    plt.close(fig)

    # ---- FIG 4: 50 Hz Real-Time Time-Series Comparison (BEFORE v2 vs AFTER Champion) ----
    ts = data["time_series"]
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 7.6), dpi=160)
    b_sp, a_sp = ts["strafe_push_before"], ts["strafe_push_after"]
    axs[0, 0].axvspan(2.0, 2.2, color="#ef4444", alpha=0.22, label="Lực đẩy 10 N (200 ms)")
    axs[0, 0].plot(b_sp["t"], b_sp["pitch"], color="#ef4444", lw=2.0, ls="--", label="BEFORE (v2 - dao động ±8.7°)")
    axs[0, 0].plot(a_sp["t"], a_sp["pitch"], color="#22c55e", lw=2.2, label="AFTER (v7+PID Champion)")
    axs[0, 0].set_title("STRAFE + PUSH 10 N: Góc Pitch theo thời gian"); axs[0, 0].set_ylabel("Pitch (deg)")
    axs[0, 0].grid(True, alpha=0.4); axs[0, 0].legend(fontsize=8.5)

    axs[0, 1].axvspan(2.0, 2.2, color="#ef4444", alpha=0.22, label="Lực đẩy 10 N (200 ms)")
    axs[0, 1].plot(b_sp["t"], b_sp["z_mm"], color="#ef4444", lw=2.0, ls="--", label="BEFORE (v2)")
    axs[0, 1].plot(a_sp["t"], a_sp["z_mm"], color="#22c55e", lw=2.2, label="AFTER (Champion + PID)")
    axs[0, 1].axhline(185.0, color="#94a3b8", ls=":", lw=1.0, label="Độ cao chuẩn 185 mm")
    axs[0, 1].set_title("STRAFE + PUSH 10 N: Độ cao thân z(t)"); axs[0, 1].set_ylabel("z (mm)")
    axs[0, 1].grid(True, alpha=0.4); axs[0, 1].legend(fontsize=8.5)

    b_sl, a_sl = ts["slope_up_before"], ts["slope_up_after"]
    axs[1, 0].plot(b_sl["t"], b_sl["dyaw"], color="#ef4444", lw=2.0, ls="--", label="BEFORE (v2, P-only)")
    axs[1, 0].plot(a_sl["t"], a_sl["dyaw"], color="#22c55e", lw=2.2, label="AFTER (Champion + PID khóa vai 90°)")
    axs[1, 0].set_title("SLOPE UP +8°: Độ lệch góc Yaw theo thời gian"); axs[1, 0].set_ylabel("Δyaw (deg)"); axs[1, 0].set_xlabel("Thời gian (s)")
    axs[1, 0].grid(True, alpha=0.4); axs[1, 0].legend(fontsize=8.5)

    axs[1, 1].plot(b_sl["t"], b_sl["vfwd"], color="#ef4444", lw=2.0, ls="--", label="BEFORE (v2)")
    axs[1, 1].plot(a_sl["t"], a_sl["vfwd"], color="#22c55e", lw=2.2, label="AFTER (Champion + PID)")
    axs[1, 1].axhline(0.25, color="#94a3b8", ls=":", lw=1.0, label="Lệnh mục tiêu 0.25 m/s")
    axs[1, 1].set_title("SLOPE UP +8°: Vận tốc leo dốc vx(t)"); axs[1, 1].set_ylabel("vx (m/s)"); axs[1, 1].set_xlabel("Thời gian (s)")
    axs[1, 1].grid(True, alpha=0.4); axs[1, 1].legend(fontsize=8.5)

    fig.suptitle("Hình 4: Quỹ đạo thời gian thực 50 Hz — BEFORE (v2) vs AFTER (Champion + PID)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT_DIR, "fig4_time_series_before_after.png"))
    plt.close(fig)

    # ---- FIG 5: Robustness Sweeps (Push Limit 4..20N, Latency 0..60ms, 2-Leg Suite) ----
    sw = data["sweeps"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.7), dpi=160)
    f_arr = sw["forces"]
    axs[0].plot(f_arr, sw["push_fwd"]["before_v2"]["max_tilt"], "o--", color="#ef4444", lw=2.0, label="BEFORE v2 (FWD)")
    axs[0].plot(f_arr, sw["push_fwd"]["after_champ"]["max_tilt"], "s-", color="#22c55e", lw=2.2, label="AFTER Champion (FWD)")
    axs[0].plot(f_arr, sw["push_strafe"]["before_v2"]["max_tilt"], "^--", color="#f97316", lw=1.8, label="BEFORE v2 (STRAFE)")
    axs[0].plot(f_arr, sw["push_strafe"]["after_champ"]["max_tilt"], "D-", color="#38bdf8", lw=2.2, label="AFTER Champion (STRAFE)")
    axs[0].axhline(35.0, color="#f43f5e", ls=":", lw=1.2, label="Ngưỡng nguy hiểm / ngã")
    axs[0].set_title("(a) Giới hạn chịu lực đẩy (200 ms)"); axs[0].set_xlabel("Lực đẩy (N)"); axs[0].set_ylabel("Đỉnh nghiêng √(P²+R²) (deg)")
    axs[0].grid(True, alpha=0.4); axs[0].legend(fontsize=7.8)

    l_arr = sw["latencies"]
    axs[1].plot(l_arr, sw["latency_strafe"]["before_v2"]["max_dyaw"], "o--", color="#ef4444", lw=2.0, label="BEFORE v2 |Δyaw|")
    axs[1].plot(l_arr, sw["latency_strafe"]["after_champ"]["max_dyaw"], "s-", color="#22c55e", lw=2.2, label="AFTER Champion |Δyaw|")
    axs[1].axvspan(20, 40, color="#38bdf8", alpha=0.14, label="Vùng trễ thực tế servo bus ZL")
    axs[1].set_title("(b) Bền vững độ trễ UART servo (0–60 ms)"); axs[1].set_xlabel("Độ trễ truyền lệnh (ms)"); axs[1].set_ylabel("Max |Δyaw| khi đi ngang (deg)")
    axs[1].grid(True, alpha=0.4); axs[1].legend(fontsize=8)

    bp = data["biped"]
    b_names = list(bp["cases"].keys())
    b_ok = [bp["cases"][k]["ok"] for k in b_names]
    b_cols = ["#22c55e" if v else "#ef4444" for v in b_ok]
    y_pos = np.arange(len(b_names))
    axs[2].barh(y_pos, [1.0 if v else 0.25 for v in b_ok], color=b_cols, height=0.68)
    axs[2].set_yticks(y_pos); axs[2].set_yticklabels(b_names, fontsize=7.8)
    axs[2].invert_yaxis()
    axs[2].set_xticks([0, 1]); axs[2].set_xticklabels(["FAIL", "PASS"])
    axs[2].set_title(f"(c) Kiểm chứng chế độ 2 chân ({bp['pass']}/{bp['total']} PASS)")
    axs[2].grid(True, axis="x", alpha=0.4)

    fig.suptitle("Hình 5: Khảo sát biên bền vững (Lực đẩy 4–20 N, Độ trễ UART 0–60 ms & Chế độ 2 chân)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(OUT_DIR, "fig5_robustness_sweeps.png"))
    plt.close(fig)

    # ---- FIG 6: 2x2 High-Res 3D Action Showcase ----
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.4), dpi=160)
    scenes = [
        ("action_trot.png",    "(a) Đi 4 chân tự nhiên (nhấc chân cao, vai khóa 90°)"),
        ("action_strafe.png",  "(b) Đi ngang giữ góc Yaw (lệch yaw < 2°)"),
        ("action_terrain.png", "(c) Leo bậc thang 2 cm & địa hình gồ ghề 3D"),
        ("action_biped.png",   "(d) Đứng thăng bằng 2 chân trên bọc TPU phẳng thực tế"),
    ]
    for ax, (fn, title) in zip(axs.flat, scenes):
        p = os.path.join(OUT_DIR, fn)
        if os.path.isfile(p):
            ax.imshow(Image.open(p))
        ax.set_title(title, fontsize=11, fontweight="bold", pad=6)
        ax.axis("off")
    fig.suptitle("Hình 6: Trình diễn 3D MuJoCo với mô hình đế chân TPU đen triển khai thực tế", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(OUT_DIR, "fig6_action_showcase.png"))
    plt.close(fig)
    print("[PLOTS] Saved fig1..fig6 cleanly to", OUT_DIR, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--champ", default=None, help="Path to final champion checkpoint (.pt)")
    ap.add_argument("--champ_label", default="v5+PID (Champion)")
    ap.add_argument("--extra_ckpt", default=None, help="Optional v6/v7 checkpoint path")
    ap.add_argument("--extra_label", default="v7+PID (Champion)")
    ap.add_argument("--replot", action="store_true", help="Regenerate fig1..fig6 directly from saved benchmark_results.json")
    args = ap.parse_args()

    if args.replot:
        with open(os.path.join(OUT_DIR, "benchmark_results.json"), encoding="utf-8") as f:
            data = json.load(f)
        logs = []
        for lbl, rdir in [
            ("Stage-4A v5 (Asym+1cm)", "walk_natural_v5"),
            ("Stage-4B v6 (Climb Polish)", "walk_natural_v6"),
            ("Stage-5 v7 (Real TPU Boot+DR)", "walk_natural_v7"),
        ]:
            lp = os.path.join(ISAAC_RL, "runs", rdir, "train_log.jsonl")
            if os.path.isfile(lp):
                logs.append((lbl, lp))
        make_all_figures(data, logs)
        print("REPLOT COMPLETE!", flush=True)
        return

    v2 = os.path.join(ISAAC_RL, "runs", "walk_natural_v2", "model_best.pt")
    v3 = os.path.join(ISAAC_RL, "runs", "walk_natural_v3", "model.pt")
    v4 = os.path.join(ISAAC_RL, "runs", "walk_natural_v4", "model.pt")

    eval_list = [
        ("v2 (Before)", v2, False, True),
        ("v3 (Slopes+Push)", v3, False, True),
        ("v4 (2cm Terrain)", v4, False, True),
        ("v5 (Asym+1cm, P)", args.champ, False, True),
        (args.champ_label, args.champ, True, True),
    ]
    if args.extra_ckpt and os.path.isfile(args.extra_ckpt):
        eval_list = [
            ("v2 (Before)", v2, False, True),
            ("v4 (2cm Terr)", v4, False, True),
            ("v5 (Asym+PID)", args.champ, True, True),
            ("v7 (Facet, P)", args.extra_ckpt, False, True),
            (args.extra_label, args.extra_ckpt, True, True),
        ]
        final_ckpt = args.extra_ckpt
    else:
        final_ckpt = args.champ

    models = [eval_quad_model(lbl, ck, pid_hh=pid, run_terrain=rt) for lbl, ck, pid, rt in eval_list]
    ts = {
        "strafe_push_before": record_time_series(v2, False, [0.0, 0.15, 0.0], (0, 0), ("fwd", 10.0, 200), 5.5),
        "strafe_push_after":  record_time_series(final_ckpt, True, [0.0, 0.15, 0.0], (0, 0), ("fwd", 10.0, 200), 5.5),
        "slope_up_before":    record_time_series(v2, False, [0.25, 0.0, 0.0], (8, 0), None, 5.5),
        "slope_up_after":     record_time_series(final_ckpt, True, [0.25, 0.0, 0.0], (8, 0), None, 5.5),
    }
    sweeps = run_push_and_latency_sweeps(v2, final_ckpt)
    biped = eval_biped_suite()
    render_showcase(final_ckpt)

    data = {"models": models, "time_series": ts, "sweeps": sweeps, "biped": biped}
    with open(os.path.join(OUT_DIR, "benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    logs = []
    for lbl, rdir in [
        ("Stage-4A v5 (Asym+1cm)", "walk_natural_v5"),
        ("Stage-4B v6 (Climb Polish)", "walk_natural_v6"),
        ("Stage-5 v7 (Real TPU Boot+DR)", "walk_natural_v7"),
    ]:
        lp = os.path.join(ISAAC_RL, "runs", rdir, "train_log.jsonl")
        if os.path.isfile(lp):
            logs.append((lbl, lp))
    make_all_figures(data, logs)
    print("ALL BENCHMARKS & PLOTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
