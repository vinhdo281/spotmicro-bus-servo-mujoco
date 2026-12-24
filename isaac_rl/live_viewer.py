"""Interactive 60 FPS MuJoCo viewer + Roll/Pitch/Yaw monitor for SpotMicro policies.

Controls (when MuJoCo or SpotMicro Monitor window is focused):
  Arrow Keys : Up/Down = forward/back, Left/Right = turn yaw, Shift+Left/Right (or Z/C) = strafe
  J / Num 5  : Trigger vertical jump
  Numpad 0-9 : Switch modes directly (or click mode buttons in Monitor window):
      Num 1 -> Manual Arrow Drive (default)
      Num 2 -> Standstill (locked shoulder 90 deg)
      Num 3 -> Auto Forward
      Num 4 -> Auto Backward
      Num 5 -> Trigger Jump
      Num 6 -> Auto Turn Left
      Num 7 -> Auto Strafe Right
      Num 8 -> Fall Self-Recovery (press again to cycle: side +90 -> side -90 -> upside-down 180)
      Num 9 -> Auto Demo Cycle
      Num 0 -> Reset upright stand at origin

Monitors:
  - 3D RGB body axes (Red=Roll/X, Green=Pitch/Y, Blue=Yaw/Z) + floating degree labels inside MuJoCo
  - Live Roll / Pitch / Yaw HUD window with artificial horizon, yaw compass, heading drift & velocities
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import math
import os
import queue
import re
import sys
import time

if "--facet" in sys.argv:       # rear feet with a flat facet cut into the tread: MM and DEG, read by biped_ref (SPOT_FACET_*)
    _i = sys.argv.index("--facet")
    os.environ["SPOT_FACET_MM"], os.environ["SPOT_FACET_TILT"] = sys.argv[_i + 1], sys.argv[_i + 2]
    del sys.argv[_i:_i + 3]
    sys.argv.append("--sole")
import tkinter as tk

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import mujoco
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recover_expert import expert_action_from_obs  # noqa: E402
import jump_script  # noqa: E402
from cmd_calib import calibrate as calibrate_cmd  # noqa: E402
import biped_ref  # noqa: E402
import balance_ctrl  # noqa: E402
import balance_opt  # noqa: E402
import balance_walk_opt  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XML_PATH = os.path.join(REPO_ROOT, "sim", "spotmicro_esp32_mujoco.xml")
STEP_DT = 0.02
DECIMATION = 10

# Must stay in sync with isaac_rl/spotmicro_cfg.py and firmware/robot/src/core/config.h
ACT_SCALE_12 = (0.52, 1.57, 1.57) * 4
RECOVER_SCALE_12 = (1.00, 2.25, 1.57) * 4
JOINT_LO_3 = (-1.00, -2.25, -1.20)
JOINT_HI_3 = (1.00, 2.25, 1.57)
SHOULDER_INDICES = (0, 3, 6, 9)
SERVO_VMAX = 6.0
# DC-motor servo model (same as Isaac DelayedDCMotor): PD + torque-speed droop + bus/servo command lag
SERVO_KP, SERVO_KD, SERVO_TAU, SERVO_NOLOAD = 22.0, 0.8, 1.962, 6.98
SERVO_LAG_STEPS = 12  # 24 ms at 500 Hz (Isaac randomizes 10..40 ms)
# Outer-loop heading hold (same as SpotMicroWalkEnvCfg.heading_hold_kp/max and robot.cpp): while the user yaw-rate
# command is ~0, the policy receives cmd_wz = clip(KP * (yaw_ref - yaw), +-MAX). Shoulder lock keeps the USER cmd.
HEADING_HOLD_KP = 2.0
HEADING_HOLD_MAX = 0.30


def use_torque_servos(model: mujoco.MjModel) -> None:
    """Turn the XML position actuators into raw torque motors; PD + droop are computed by dcmotor_torque()."""
    model.actuator_gainprm[:, :] = 0.0
    model.actuator_gainprm[:, 0] = 1.0
    model.actuator_biasprm[:, :] = 0.0
    model.actuator_ctrllimited[:] = 0


def dcmotor_torque(target: np.ndarray, data: mujoco.MjData) -> np.ndarray:
    v = np.clip(data.qvel[6:18], -SERVO_NOLOAD, SERVO_NOLOAD)
    eff = SERVO_KP * (target - data.qpos[7:19]) - SERVO_KD * v
    top = np.minimum(SERVO_TAU * (1.0 - v / SERVO_NOLOAD), SERVO_TAU)
    bot = np.maximum(SERVO_TAU * (-1.0 - v / SERVO_NOLOAD), -SERVO_TAU)
    return np.clip(eff, bot, top)

# Win32 virtual keys for smooth hold-to-move arrow driving
VK_SHIFT = 0x10
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28
VK_Z = 0x5A
VK_C = 0x43
VK_J = 0x4A
VK_NUMPAD0 = 0x60

# GLFW keycodes
GLFW_KP_0 = 320
GLFW_KP_SUB = 333
GLFW_KP_ADD = 334
GLFW_KEY_J = 74
GLFW_KEY_MINUS = 45
GLFW_KEY_EQUAL = 61

MODES = {
    1: ("Num 1: Manual (Mui ten)", "manual"),
    2: ("Num 2: Standstill (Dung yen)", "stand"),
    3: ("Num 3: Auto Forward (Tien)", "fwd"),
    4: ("Num 4: Auto Backward (Lui)", "back"),
    5: ("Num 5: Jump (Nhay)", "jump"),
    6: ("Num 6: Auto Turn Left (Re trai)", "turn"),
    7: ("Num 7: Auto Strafe Right (Ngang phai)", "strafe"),
    8: ("Num 8: Fall Recover (+90/-90/180)", "recover"),
    9: ("Num 9: Auto Demo Cycle", "auto"),
    0: ("Num 0: Reset Stand (Ve tam)", "reset"),
}


def find_latest_ckpt(watch_dir: str) -> str | None:
    if os.path.isfile(watch_dir):
        return watch_dir
    if not os.path.isdir(watch_dir):
        return None
    final_pt = os.path.join(watch_dir, "model.pt")
    numbered = []
    for p in glob.glob(os.path.join(watch_dir, "model_*.pt")):
        m = re.search(r"model_(\d+)\.pt$", p)
        if m:
            numbered.append((int(m.group(1)), p))
    if numbered:
        numbered.sort()
        best = numbered[-1][1]
        if os.path.isfile(final_pt) and os.path.getmtime(final_pt) >= os.path.getmtime(best):
            return final_pt
        return best
    return final_pt if os.path.isfile(final_pt) else None


def load_cpu_actor(ckpt_path: str) -> nn.Module:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck["model"]
    idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight"))
    layers: list[nn.Module] = []
    for i, li in enumerate(idx):
        w = sd[f"actor.{li}.weight"]
        b = sd[f"actor.{li}.bias"]
        lin = nn.Linear(w.shape[1], w.shape[0])
        with torch.no_grad():
            lin.weight.copy_(w)
            lin.bias.copy_(b)
        layers.append(lin)
        if i < len(idx) - 1:
            layers.append(nn.ELU())
    return nn.Sequential(*layers).eval()


def build_obs(data: mujoco.MjData, cmd: np.ndarray, last_act: np.ndarray, jump_flag: float | None) -> np.ndarray:
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, data.qpos[3:7])
    mat = mat.reshape(3, 3)
    grav_b = (-mat[2, :]).astype(np.float32)
    gyro_b = (data.qvel[3:6] * 0.25).astype(np.float32)
    cmd_scaled = (cmd * np.array([2.0, 2.0, 0.25], dtype=np.float32)).astype(np.float32)
    q = data.qpos[7:19].astype(np.float32)
    qd = (data.qvel[6:18] * 0.05).astype(np.float32)
    parts = [grav_b, gyro_b, cmd_scaled, q, qd, last_act]
    if jump_flag is not None:
        parts.append(np.array([jump_flag], dtype=np.float32))
    return np.concatenate(parts, axis=0)


def quat_to_rpy_deg(quat: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def reset_robot(model: mujoco.MjModel, data: mujoco.MjData, fallen: bool | str = False) -> None:
    mujoco.mj_resetData(model, data)
    if fallen in ("side", "side-"):
        data.qpos[0:3] = [0.0, 0.0, 0.14]
        data.qpos[3:7] = [0.7071068, 0.7071068 if fallen == "side" else -0.7071068, 0.0, 0.0]
        data.qpos[7:19] = 0.0
    elif fallen:
        data.qpos[0:3] = [0.0, 0.0, 0.22]
        data.qpos[3:7] = [0.0, 1.0, 0.0, 0.0]
        data.qpos[7:19] = 0.0
    else:
        data.qpos[0:3] = [0.0, 0.0, 0.192]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[7:19] = 0.0
    data.ctrl[:] = data.qpos[7:19]
    mujoco.mj_forward(model, data)


def update_rpy_axes_3d(viewer: mujoco.viewer.Handle, data: mujoco.MjData, rpy: tuple[float, float, float]) -> None:
    """Render live 3D RGB Roll/Pitch/Yaw axes on robot + world heading reference in MuJoCo."""
    scn = viewer.user_scn
    if scn is None:
        return
    mat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(mat, data.qpos[3:7])
    rot = mat.reshape(3, 3)
    origin = data.qpos[0:3].astype(np.float64) + np.array([0.0, 0.0, 0.08], dtype=np.float64)
    floor_o = np.array([data.qpos[0], data.qpos[1], 0.006], dtype=np.float64)

    roll_d, pitch_d, yaw_d = rpy
    axes = [
        (origin, rot[:, 0] * 0.24, np.array([1.0, 0.20, 0.20, 0.95], np.float32), 0.007, f"Roll(X) {roll_d:+.1f} deg"),
        (origin, rot[:, 1] * 0.22, np.array([0.20, 1.0, 0.30, 0.95], np.float32), 0.007, f"Pitch(Y) {pitch_d:+.1f} deg"),
        (origin, rot[:, 2] * 0.24, np.array([0.25, 0.65, 1.0, 0.95], np.float32), 0.007, f"Yaw(Z) {yaw_d:+.1f} deg"),
        # Ground-projected heading (+X forward) and world north reference for yaw comparison
        (floor_o, np.array([rot[0, 0], rot[1, 0], 0.0]) * 0.28, np.array([1.0, 0.85, 0.15, 0.85], np.float32), 0.004, ""),
        (floor_o, np.array([0.25, 0.0, 0.0]), np.array([0.7, 0.7, 0.7, 0.35], np.float32), 0.003, "World +X"),
    ]
    eye = np.eye(3, dtype=np.float64).ravel()
    zeros = np.zeros(3, dtype=np.float64)
    with viewer.lock():
        scn.ngeom = len(axes)
        for idx, (p0, vec, rgba, width, label) in enumerate(axes):
            g = scn.geoms[idx]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, zeros, zeros, eye, rgba)
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, p0, p0 + vec)
            g.label = label


def viewer_or_hud_focused() -> bool:
    if sys.platform != "win32":
        return True
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        title = buf.value.lower()
        return ("mujoco" in title) or ("spotmicro" in title)
    except Exception:
        return True


def key_down(vk: int) -> bool:
    if sys.platform != "win32":
        return False
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


class TelemetryHUD:
    """Always-visible live Roll / Pitch / Yaw monitor, speed slider, and clickable Numpad mode panel."""

    def __init__(self, on_mode, on_jump, on_speed):
        self.closed = False
        self.root = tk.Tk()
        self.root.title("SpotMicro RPY Monitor & Modes")
        self.root.geometry("375x745+20+20")
        self.root.configure(bg="#11151c")
        self.root.attributes("-topmost", True)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

        self._on_mode = on_mode
        self._on_jump = on_jump
        self._on_speed = on_speed
        self.root.bind("<KeyPress>", self._on_tk_key)

        hdr = tk.Label(
            self.root, text="SPOTMICRO TELEMETRY & RPY MONITOR", fg="#f0b90b", bg="#11151c", font=("Consolas", 11, "bold")
        )
        hdr.pack(pady=(6, 2))

        self.mode_lbl = tk.Label(self.root, text="Mode: Num 1 Manual", fg="#58d68d", bg="#1a222d", font=("Consolas", 10, "bold"), width=40, pady=4)
        self.mode_lbl.pack(pady=3)

        # Roll / Pitch / Yaw digital gauges + Peak R/P stability badge
        self.rpy_lbl = tk.Label(
            self.root, text="ROLL :  +0.0°\nPITCH:  +0.0°\nYAW  :  +0.0°",
            fg="#ecf0f1", bg="#161b24", font=("Consolas", 13, "bold"), justify="left", width=33, pady=5
        )
        self.rpy_lbl.pack(pady=3)

        self.rates_lbl = tk.Label(
            self.root, text="dYaw=+0.0° | maxRP=0.0°/0.0° | z=0.19m | v=[0,0] wz=0",
            fg="#95a5a6", bg="#11151c", font=("Consolas", 8)
        )
        self.rates_lbl.pack(pady=2)

        # Graphical Horizon (Roll+Pitch) & Yaw Compass side by side
        self.canvas = tk.Canvas(self.root, width=320, height=145, bg="#0d1117", highlightthickness=1, highlightbackground="#2d3748")
        self.canvas.pack(pady=3)

        # Speed control slider (also adjustable via Numpad +/- or =/- keys)
        spd_frm = tk.Frame(self.root, bg="#161b24", pady=4)
        spd_frm.pack(fill="x", padx=12, pady=3)
        self.spd_lbl = tk.Label(spd_frm, text="Toc do (Speed): 0.35 m/s  [Num +/-]", fg="#38bdf8", bg="#161b24", font=("Consolas", 9, "bold"))
        self.spd_lbl.pack()
        self.spd_var = tk.DoubleVar(value=0.35)
        self.spd_scale = tk.Scale(
            spd_frm, from_=0.10, to=0.50, resolution=0.02, orient="horizontal",
            variable=self.spd_var, showvalue=False, bg="#161b24", fg="#e2e8f0",
            troughcolor="#334155", highlightthickness=0, length=310,
            command=lambda v: self._on_speed(float(v)),
        )
        self.spd_scale.pack()

        # Key controls legend
        help_txt = (
            "Mui ten (↑ ↓ ← →): Tien / Lui / Xoay Yaw | +/-: Chinh toc do\n"
            "Shift+←/→ (hoac Z/C): Di ngang | J / Num5: Nhay"
        )
        tk.Label(self.root, text=help_txt, fg="#cbd5e1", bg="#11151c", font=("Consolas", 8)).pack(pady=(2, 3))

        # Mode buttons (matching Numpad 1..9, 0)
        frm = tk.Frame(self.root, bg="#11151c")
        frm.pack(pady=2, padx=10, fill="x")
        self.btns: dict[int, tk.Button] = {}
        for m_id in [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]:
            label, _ = MODES[m_id]
            b = tk.Button(
                frm, text=label, anchor="w", bg="#1e293b", fg="#e2e8f0", activebackground="#334155",
                activeforeground="#ffffff", relief="flat", font=("Consolas", 9),
                command=lambda k=m_id: self._on_mode(k),
            )
            b.pack(fill="x", pady=1)
            self.btns[m_id] = b

    def _close(self) -> None:
        self.closed = True
        try:
            self.root.destroy()
        except Exception:
            pass

    def _on_tk_key(self, ev) -> None:
        ks = ev.keysym
        kc = ev.keycode
        if ks in ("j", "J") or kc == VK_J:
            self._on_jump()
            return
        if ks in ("plus", "equal", "KP_Add") or kc == 107:
            self._on_speed(round(min(0.50, self.spd_var.get() + 0.04), 2), from_key=True)
            return
        if ks in ("minus", "underscore", "KP_Subtract") or kc == 109:
            self._on_speed(round(max(0.10, self.spd_var.get() - 0.04), 2), from_key=True)
            return
        if 96 <= kc <= 105:
            self._on_mode(kc - 96)
        elif ks.isdigit() and len(ks) == 1:
            self._on_mode(int(ks))

    def set_speed_display(self, spd: float) -> None:
        if not self.closed:
            self.spd_var.set(spd)
            self.spd_lbl.config(text=f"Toc do (Speed): {spd:.2f} m/s  [Num +/-]")

    def update(self, active_mode: int, rpy: tuple[float, float, float], peak_rp: tuple[float, float], yaw_drift: float, z: float, v_xy: tuple[float, float], wz: float, cmd: np.ndarray, spd: float, cmd_pol: np.ndarray | None = None) -> None:
        if self.closed:
            return
        roll_d, pitch_d, yaw_d = rpy
        m_txt = MODES.get(active_mode, ("?", ""))[0]
        pol_txt = "" if cmd_pol is None else f" -> pol=[{cmd_pol[0]:+.2f},{cmd_pol[1]:+.2f},{cmd_pol[2]:+.2f}]"
        self.mode_lbl.config(text=f"{m_txt} | cmd=[{cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f}]{pol_txt}")
        rp_max = max(abs(roll_d), abs(pitch_d))
        rp_col = "#4ade80" if rp_max < 4.5 else ("#fbbf24" if rp_max < 10.0 else "#f87171")
        self.rpy_lbl.config(
            fg=rp_col,
            text=f"ROLL (X): {roll_d:+6.1f}°\nPITCH(Y): {pitch_d:+6.1f}°\nYAW  (Z): {yaw_d:+6.1f}°",
        )
        self.rates_lbl.config(
            text=f"dY={yaw_drift:+.1f}° | maxRP={peak_rp[0]:.1f}°/{peak_rp[1]:.1f}° | z={z:.3f} | v=[{v_xy[0]:+.2f},{v_xy[1]:+.2f}] wz={wz:+.2f}"
        )
        self.set_speed_display(spd)
        for m_id, btn in self.btns.items():
            btn.config(bg="#2563eb" if m_id == active_mode else "#1e293b")

        c = self.canvas
        c.delete("all")
        # Left dial: Roll/Pitch horizon (center 80, 75, r=56)
        cx1, cy1, r = 80, 75, 54
        c.create_oval(cx1 - r, cy1 - r, cx1 + r, cy1 + r, outline="#475569", width=2)
        rr = math.radians(roll_d)
        dy_p = max(-r + 6, min(r - 6, pitch_d * 1.0))
        dx = math.cos(-rr) * (r - 6)
        dy = math.sin(-rr) * (r - 6)
        c.create_line(cx1 - dx, cy1 + dy_p - dy, cx1 + dx, cy1 + dy_p + dy, fill="#22c55e", width=3)
        c.create_line(cx1 - 14, cy1, cx1 + 14, cy1, fill="#f59e0b", width=2)
        c.create_text(cx1, 140, text="ROLL / PITCH", fill="#94a3b8", font=("Consolas", 8, "bold"))

        # Right dial: Yaw Compass (center 235, 75, r=54)
        cx2, cy2 = 235, 75
        c.create_oval(cx2 - r, cy2 - r, cx2 + r, cy2 + r, outline="#475569", width=2)
        c.create_text(cx2, cy2 - r + 10, text="0°", fill="#64748b", font=("Consolas", 7))
        yr = math.radians(yaw_d)
        nx = cx2 - math.sin(yr) * (r - 10)
        ny = cy2 - math.cos(yr) * (r - 10)
        c.create_line(cx2, cy2, nx, ny, fill="#38bdf8", width=3, arrow=tk.LAST)
        c.create_text(cx2, 140, text=f"YAW ({yaw_d:+.1f}°)", fill="#38bdf8", font=("Consolas", 8, "bold"))

        try:
            self.root.update_idletasks()
            self.root.update()
        except tk.TclError:
            self.closed = True


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive 60 FPS SpotMicro MuJoCo viewer with RPY monitor.")
    parser.add_argument("--task", default="walk", choices=["walk", "biped", "biped_stand", "biped_walk", "balance", "balance_walk"])
    parser.add_argument("--watch_dir", default=os.path.join(REPO_ROOT, "isaac_rl", "runs", "walk_nosole_v2", "model.pt"))
    parser.add_argument("--reload_sec", type=float, default=5.0)
    parser.add_argument("--no_expert_recover", action="store_true",
                        help="Disable hybrid keyframe recovery (policy alone drives servos while fallen)")
    parser.add_argument("--no_heading_hold", action="store_true",
                        help="Disable outer-loop heading hold (policy alone, yaw drifts slowly)")
    parser.add_argument("--calib", default="nosole_v2", choices=["mujoco", "isaac", "off", "nosole_v1", "nosole_v2"],
                        help="User->policy command calibration profile (cmd_calib.py). 'mujoco' matches this "
                             "simulator and the firmware, 'isaac' is obsolete, 'off' feeds the raw command, "
                             "'nosole_v1' / 'nosole_v2' belong to runs/walk_nosole_v1|v2/model.pt")
    parser.add_argument("--ideal_servo", action="store_true",
                        help="Use ideal MuJoCo position servos (no torque-speed droop / lag); default is DC-motor model")
    parser.add_argument("--gains", default=None,
                        help="balance: gains.json (default runs/balance/gains.json); balance_walk: gait.json "
                             "(default runs/balance/gait.json)")
    parser.add_argument("--sole", action="store_true",
                        help="biped_stand / biped_walk: robot with rear soles and the sole stand-up reference")
    parser.add_argument("--jump_script", action="store_true",
                        help="walk: J / Num 5 runs the scripted jump (jump_script.py) instead of the policy's jump")
    args = parser.parse_args()
    linear = None
    if args.sole:
        biped_ref.use_sole_reference()
    if args.task.startswith("balance"):     # linear balance controller (balance_ctrl.py), no neural network
        path = args.gains or os.path.join(REPO_ROOT, "isaac_rl", "runs", "balance",
                                          "gains.json" if args.task == "balance" else "gait.json")
        if args.task == "balance":
            linear = balance_ctrl.load(path)
        else:
            vec, stand = balance_walk_opt.load_gait(path)
            p = stand.copy()
            p[balance_walk_opt.SEG3] = vec[balance_ctrl.N_GAIT:]
            kin = balance_ctrl.Kinematics(balance_ctrl.constants_from_model(mujoco.MjModel.from_xml_path(XML_PATH)))
            linear = balance_ctrl.GaitController(p, kin, vec[: balance_ctrl.N_GAIT])
        print(f"[LiveViewer] Linear balance controller: {path}", flush=True)

    if args.sole:
        model = balance_opt.build_model((biped_ref.SOLE_HALF, biped_ref.SOLE_HALF))
    else:
        model = mujoco.MjModel.from_xml_path(XML_PATH)
    if not args.ideal_servo:
        use_torque_servos(model)
    data = mujoco.MjData(model)
    reset_robot(model, data, fallen=False)
    lag_buf: list[np.ndarray] = [np.zeros(12, dtype=np.float32) for _ in range(SERVO_LAG_STEPS)]

    act_scale = np.array(ACT_SCALE_12, dtype=np.float32)
    joint_lo = np.array(JOINT_LO_3 * 4, dtype=np.float32)
    joint_hi = np.array(JOINT_HI_3 * 4, dtype=np.float32)
    vmax_step = SERVO_VMAX * STEP_DT
    sh_idx = list(SHOULDER_INDICES)

    actor: nn.Module | None = None
    loaded_ckpt: str | None = None
    loaded_mtime = 0.0
    last_check = 0.0

    last_act = np.zeros(12, dtype=np.float32)
    target_pos = np.zeros(12, dtype=np.float32)

    schedule = [
        ("Standstill (shoulder 90 lock)", (0.0, 0.0, 0.0), 4.0, False, False),
        ("Forward +0.35 (shoulder 90 lock)", (0.35, 0.0, 0.0), 5.0, False, False),
        ("Turn Left wz=+0.60 (unlocked)", (0.15, 0.0, 0.60), 4.0, False, False),
        ("Backward -0.25 (shoulder 90 lock)", (-0.25, 0.0, 0.0), 4.0, False, False),
        ("Strafe Right vy=-0.15 (unlocked)", (0.0, -0.15, 0.0), 4.0, False, False),
        ("Jump (jump_flag=1)", (0.0, 0.0, 0.0), 3.0, True, False),
        ("Side Fall Self-Recovery (+90 deg)", (0.0, 0.0, 0.0), 5.0, False, "side"),
        ("Upside-Down Self-Recovery (180 deg)", (0.0, 0.0, 0.0), 6.0, False, "upside"),
    ]

    ev_q: queue.Queue[tuple[str, float]] = queue.Queue()
    state = {
        "mode": 1,
        "up_time": 0.0,
        "speed": 0.35,
        "jump_left": 0.0,
        "cmd": np.zeros(3, dtype=np.float32),
        "seg_i": 0,
        "seg_t": 0.0,
        "need_reset": False,
        "yaw_ref": 0.0,
        "hh_ref": 0.0,
        "hh_on": False,
        "was_hold_yaw": False,
        "peak_r": 0.0,
        "peak_p": 0.0,
        "rec_i": 0,
    }

    def trigger_mode(m_id: int) -> None:
        ev_q.put(("mode", float(m_id)))

    def trigger_jump() -> None:
        ev_q.put(("jump", 1.0))

    def trigger_speed(val: float, from_key: bool = False) -> None:
        ev_q.put(("speed", float(val)))

    def glfw_key_cb(keycode: int) -> None:
        if GLFW_KP_0 <= keycode <= GLFW_KP_0 + 9:
            trigger_mode(keycode - GLFW_KP_0)
        elif 48 <= keycode <= 57:
            trigger_mode(keycode - 48)
        elif keycode == GLFW_KEY_J:
            trigger_jump()
        elif keycode in (GLFW_KP_ADD, GLFW_KEY_EQUAL):
            ev_q.put(("speed_delta", +0.04))
        elif keycode in (GLFW_KP_SUB, GLFW_KEY_MINUS):
            ev_q.put(("speed_delta", -0.04))

    hud = TelemetryHUD(on_mode=trigger_mode, on_jump=trigger_jump, on_speed=trigger_speed)

    print("[LiveViewer] Controls: Arrow keys=Move/Turn, Shift+Left/Right (or Z/C)=Strafe, J/Num5=Jump, Numpad 0..9=Modes")
    with mujoco.viewer.launch_passive(model, data, key_callback=glfw_key_cb) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, 0.16]
        viewer.cam.distance = 0.95
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -22.0

        step_cnt = 0
        while viewer.is_running() and not hud.closed:
            t0 = time.perf_counter()
            now = time.time()
            if linear is None and now - last_check >= args.reload_sec:
                last_check = now
                cand = find_latest_ckpt(args.watch_dir)
                if cand is not None:
                    mt = os.path.getmtime(cand)
                    if cand != loaded_ckpt or mt > loaded_mtime:
                        try:
                            actor = load_cpu_actor(cand)
                            loaded_ckpt = cand
                            loaded_mtime = mt
                            # anti-jitter action low-pass the run was trained with (deploy.json, walk task)
                            state["act_filter"] = 1.0
                            dj = os.path.join(os.path.dirname(cand), "deploy.json")
                            if args.task == "walk" and os.path.exists(dj):
                                import json
                                with open(dj) as f:
                                    state["act_filter"] = float(json.load(f).get("act_filter", 1.0))
                            print(f"[LiveViewer] Loaded {os.path.basename(cand)}"
                                  + (f" (act_filter {state['act_filter']})" if state["act_filter"] < 1.0 else ""), flush=True)
                        except Exception:
                            pass

            # Drain mode/jump/speed events from Numpad / HUD buttons
            while not ev_q.empty():
                kind, fval = ev_q.get_nowait()
                if kind == "speed":
                    state["speed"] = float(np.clip(fval, 0.10, 0.50))
                elif kind == "speed_delta":
                    state["speed"] = float(np.clip(round(state["speed"] + fval, 2), 0.10, 0.50))
                    print(f"[LiveViewer] Speed -> {state['speed']:.2f} m/s", flush=True)
                elif kind == "jump":
                    state["jump_left"] = 0.6
                    print("[LiveViewer] Action -> Jump!", flush=True)
                elif kind == "mode" and int(fval) in MODES:
                    val = int(fval)
                    state["peak_r"] = 0.0
                    state["peak_p"] = 0.0
                    if val == 5:
                        state["jump_left"] = 0.6
                        print("[LiveViewer] Mode -> Num 5: Jump!", flush=True)
                    elif val == 0:
                        reset_robot(model, data, fallen=False)
                        state["up_time"] = 0.0
                        if linear is not None:
                            linear.reset()
                        state["hh_on"] = False
                        last_act[:] = 0.0
                        target_pos[:] = data.qpos[7:19].astype(np.float32)
                        lag_buf[:] = [target_pos.copy() for _ in range(SERVO_LAG_STEPS)]
                        state["mode"] = 1
                        state["cmd"][:] = 0.0
                        print("[LiveViewer] Mode -> Num 0: Reset Stand (Manual)", flush=True)
                    elif val == 8:
                        kinds = ("side", "side-", "upside")
                        k_now = kinds[state["rec_i"] % 3]
                        state["rec_i"] += 1
                        reset_robot(model, data, fallen=k_now)
                        state["hh_on"] = False
                        last_act[:] = 0.0
                        target_pos[:] = data.qpos[7:19].astype(np.float32)
                        lag_buf[:] = [target_pos.copy() for _ in range(SERVO_LAG_STEPS)]
                        state["mode"] = 8
                        state["cmd"][:] = 0.0
                        print(f"[LiveViewer] Mode -> Num 8: Fall Recover ({ {'side': '+90', 'side-': '-90', 'upside': '180'}[k_now] } deg)", flush=True)
                    elif val == 9:
                        state["mode"] = 9
                        state["seg_i"] = 0
                        state["seg_t"] = 0.0
                        state["need_reset"] = True
                        print("[LiveViewer] Mode -> Num 9: Auto Demo Cycle", flush=True)
                    else:
                        state["mode"] = val
                        print(f"[LiveViewer] Mode -> {MODES[val][0]}", flush=True)

            spd = state["speed"]
            back_spd = round(min(0.38, 0.76 * spd), 3)
            strafe_spd = round(min(0.20, 0.43 * spd), 3)
            turn_spd = round(float(np.clip(1.6 * spd, 0.25, 0.80)), 3)

            if args.task == "biped":   # training command range: vx -0.15..0.20, vy +-0.08, wz +-0.4
                spd_v = state["speed"]
                spd = round(min(0.20, 0.30 * spd_v), 3)
                back_spd = round(min(0.15, 0.25 * spd_v), 3)
                strafe_spd = round(min(0.08, 0.17 * spd_v), 3)
                turn_spd = round(min(0.40, 0.86 * spd_v), 3)

            if args.task in ("biped_walk", "balance_walk"):   # training range: vx -0.08..0.15, wz +-0.5, no strafing (no hip roll joint)
                spd_v = state["speed"]
                spd = round(min(0.15, 0.30 * spd_v), 3)
                back_spd = round(min(0.08, 0.17 * spd_v), 3)
                strafe_spd = 0.0
                turn_spd = round(min(0.50, 1.1 * spd_v), 3)

            # Read live arrow keys when viewer or HUD window is focused
            arrow_active = False
            des_cmd = np.zeros(3, dtype=np.float32)
            if viewer_or_hud_focused():
                up_k = key_down(VK_UP)
                dn_k = key_down(VK_DOWN)
                lt_k = key_down(VK_LEFT)
                rt_k = key_down(VK_RIGHT)
                sh_k = key_down(VK_SHIFT)
                z_k = key_down(VK_Z)
                c_k = key_down(VK_C)
                if up_k or dn_k or lt_k or rt_k or z_k or c_k:
                    arrow_active = True
                    if state["mode"] != 1:
                        state["mode"] = 1
                        state["peak_r"] = 0.0
                        state["peak_p"] = 0.0
                    if up_k:
                        des_cmd[0] += spd
                    if dn_k:
                        des_cmd[0] -= back_spd
                    if sh_k:
                        if lt_k:
                            des_cmd[1] += strafe_spd
                        if rt_k:
                            des_cmd[1] -= strafe_spd
                    else:
                        if lt_k:
                            des_cmd[2] += turn_spd
                        if rt_k:
                            des_cmd[2] -= turn_spd
                    if z_k:
                        des_cmd[1] += strafe_spd
                    if c_k:
                        des_cmd[1] -= strafe_spd

            jump_flag: float | None = None
            mode_id = state["mode"]
            if args.task == "walk":
                if mode_id == 1:
                    alpha = 0.25 if arrow_active else 0.35
                    state["cmd"] = state["cmd"] + alpha * (des_cmd - state["cmd"])
                    state["cmd"][np.abs(state["cmd"]) < 0.005] = 0.0
                elif mode_id == 2 or mode_id == 8:
                    state["cmd"][:] = 0.0
                elif mode_id == 3:
                    state["cmd"][:] = [spd, 0.0, 0.0]
                elif mode_id == 4:
                    state["cmd"][:] = [-back_spd, 0.0, 0.0]
                elif mode_id == 6:
                    state["cmd"][:] = [0.0, 0.0, turn_spd]
                elif mode_id == 7:
                    state["cmd"][:] = [0.0, -strafe_spd, 0.0]
                elif mode_id == 9:
                    name, cmd_tup, dur, do_jump, fallen = schedule[state["seg_i"]]
                    if state["need_reset"]:
                        if fallen or data.qpos[2] < 0.05:
                            reset_robot(model, data, fallen=fallen)
                            state["hh_on"] = False
                            last_act[:] = 0.0
                            target_pos[:] = data.qpos[7:19].astype(np.float32)
                            lag_buf[:] = [target_pos.copy() for _ in range(SERVO_LAG_STEPS)]
                        print(f"[LiveViewer] Demo -> {name}", flush=True)
                        state["need_reset"] = False
                    state["cmd"][:] = cmd_tup
                    if do_jump and 0.6 <= state["seg_t"] < 0.62:
                        state["jump_left"] = 0.6
                    state["seg_t"] += STEP_DT
                    if state["seg_t"] >= dur:
                        state["seg_t"] = 0.0
                        state["seg_i"] = (state["seg_i"] + 1) % len(schedule)
                        state["need_reset"] = True

                if state["jump_left"] > 0.0:
                    jump_flag = 1.0
                    state["jump_left"] = max(0.0, state["jump_left"] - STEP_DT)
                else:
                    jump_flag = 0.0
                cmd = state["cmd"].copy()
                if jump_flag > 0.5:
                    cmd[:] = 0.0
            else:
                preset = {2: (0.0, 0.0, 0.0), 3: (spd, 0.0, 0.0), 4: (-back_spd, 0.0, 0.0),
                          6: (0.0, 0.0, turn_spd), 7: (0.0, -strafe_spd, 0.0)}
                if mode_id == 1:
                    state["cmd"] = state["cmd"] + (0.25 if arrow_active else 0.35) * (des_cmd - state["cmd"])
                    state["cmd"][np.abs(state["cmd"]) < 0.005] = 0.0
                else:
                    state["cmd"][:] = preset.get(mode_id, (0.0, 0.0, 0.0))
                cmd = state["cmd"].copy()

            # Calibrated command for the policy observation (user cmd still drives shoulder lock & heading hold gate)
            cmd_eff = calibrate_cmd(cmd, args.calib) if args.task == "walk" and jump_flag < 0.5 else cmd.copy()
            if args.task == "walk" and not args.no_heading_hold:
                mq = np.zeros(9)
                mujoco.mju_quat2Mat(mq, data.qpos[3:7])
                upright_now = mq[8] > 0.85
                yaw_now = math.atan2(2.0 * (data.qpos[3] * data.qpos[6] + data.qpos[4] * data.qpos[5]),
                                     1.0 - 2.0 * (data.qpos[5] ** 2 + data.qpos[6] ** 2))
                hh = abs(cmd[2]) <= 0.05 and upright_now
                if hh and not state["hh_on"]:
                    state["hh_ref"] = yaw_now
                state["hh_on"] = hh
                if hh:
                    err = math.atan2(math.sin(state["hh_ref"] - yaw_now), math.cos(state["hh_ref"] - yaw_now))
                    cmd_eff[2] = cmd[2] + float(np.clip(HEADING_HOLD_KP * err, -HEADING_HOLD_MAX, HEADING_HOLD_MAX))
            if args.task == "biped_stand":      # staged stand-up: no walking command yet, slot 45 = phase
                cmd_eff = np.zeros(3, dtype=np.float32)
                jump_flag = biped_ref.phase(state["up_time"])
            gait_moving = False
            if args.task == "biped_walk":       # same command filter and gait clock as SpotMicroBipedWalkEnv
                goal = cmd if state["up_time"] > biped_ref.T_UP + 0.3 else np.zeros(3, dtype=np.float32)
                if state["up_time"] > biped_ref.T_UP + 0.3 and not args.no_heading_hold:
                    mh = np.zeros(9)
                    mujoco.mju_quat2Mat(mh, data.qpos[3:7])
                    hold = state.setdefault("hold", biped_ref.HeadingHold())
                    goal = goal.copy()
                    goal[2] = hold(float(goal[0]), float(goal[2]), float(mh[6:9] @ data.qvel[3:6]), STEP_DT)
                fc = state.get("fcmd", np.zeros(3, dtype=np.float32))
                fc = fc + biped_ref.CMD_ALPHA * (goal - fc) if state["up_time"] > 0.0 else np.zeros(3, dtype=np.float32)
                state["fcmd"] = fc.astype(np.float32)
                gait_moving = abs(fc[0]) > biped_ref.MOVE_VX or abs(fc[2]) > biped_ref.MOVE_WZ
                state["gait"] = ((state.get("gait", 0.0) + 2.0 * math.pi * biped_ref.GAIT_HZ * STEP_DT) % (2.0 * math.pi)
                                 if gait_moving and state["up_time"] > 0.0 else 0.0)
                cmd_eff = state["fcmd"]
                jump_flag = biped_ref.phase(state["up_time"])
            obs = build_obs(data, cmd_eff, last_act, jump_flag)
            if args.task == "biped_walk":
                clock = [math.sin(state["gait"]), math.cos(state["gait"])] if gait_moving else [0.0, 0.0]
                obs = np.concatenate([obs, np.array(clock, dtype=np.float32)])
            if actor is not None:
                with torch.no_grad():
                    act = actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy().clip(-1.0, 1.0)
            else:
                act = np.zeros(12, dtype=np.float32)
            # Hybrid recovery (matches training env expert_recover + robot.cpp): keyframe expert while up < 0.76
            expert_now = False
            if args.task == "walk" and not args.no_expert_recover:
                with torch.no_grad():
                    e_act, e_on = expert_action_from_obs(torch.from_numpy(obs).unsqueeze(0))
                if bool(e_on[0]):
                    act = e_act[0].numpy().astype(np.float32)
                    expert_now = True
            if args.task == "walk" and not expert_now and state.get("act_filter", 1.0) < 1.0:
                # same low-pass as training (the keyframe recovery bypasses it); the obs carries the filtered action
                act = (last_act + state["act_filter"] * (act - last_act)).astype(np.float32)

            last_act[:] = act
            rec_blend = 0.0 if args.task != "walk" else float(np.clip((0.80 + obs[2]) / 0.35, 0.0, 1.0))
            scale = np.array(ACT_SCALE_12, dtype=np.float32) + rec_blend * (
                np.array(RECOVER_SCALE_12, dtype=np.float32) - np.array(ACT_SCALE_12, dtype=np.float32)
            )
            raw_tgt = act * scale
            if args.task in ("biped_stand", "biped_walk"):   # reference + residual, shoulders locked (as in training)
                act[list(biped_ref.SHOULDERS)] = 0.0
                last_act[:] = act
                raw_tgt = biped_ref.ref_state(state["up_time"])[0] + act * biped_ref.RES_SCALE_12
                if args.task == "biped_walk":
                    raw_tgt = raw_tgt + biped_ref.swing_offset(state["gait"], gait_moving, float(state["fcmd"][2]))

            if linear is not None:
                ml = np.zeros(9)
                mujoco.mju_quat2Mat(ml, data.qpos[3:7])
                pitch = math.atan2(ml[6], ml[8])
                q_now = data.qpos[7:19]
                if args.task == "balance":
                    off = linear.offsets(state["up_time"], pitch, -data.qvel[4], q_now)
                else:
                    roll = math.asin(max(-1.0, min(1.0, ml[7])))
                    roll_dot = math.cos(pitch) * data.qvel[3] - math.sin(pitch) * data.qvel[5]
                    off = linear.step(state["up_time"], (cmd[0], cmd[2]), pitch, -data.qvel[4], roll, roll_dot, q_now)
                raw_tgt = biped_ref.ref_state(state["up_time"])[0] + off

            if args.task == "walk":
                grav_z = obs[2]
                if grav_z < -0.75 and abs(cmd[1]) < 0.02 and abs(cmd[2]) < 0.02:
                    raw_tgt[sh_idx] = 0.0

            if args.jump_script and args.task == "walk":      # scripted jump: steps the target, no rate limit
                if jump_flag > 0.5 and state.get("js_t") is None and obs[2] < -0.9:
                    state["js_t"] = 0.0
                if state.get("js_t") is not None and (obs[2] > -0.76 or state["js_t"] >= jump_script.duration()):
                    state["js_t"], state["jump_left"] = None, 0.0       # finished, or fell over
            if args.task == "walk" and state.get("js_t") is not None:
                raw_tgt = jump_script.jump_target(state["js_t"], target_pos)
                state["js_t"] += STEP_DT
                last_act[:] = np.clip(raw_tgt / np.array(ACT_SCALE_12, dtype=np.float32), -1.0, 1.0)
                target_pos = raw_tgt.copy()
            else:
                target_pos = np.clip(raw_tgt, target_pos - vmax_step, target_pos + vmax_step)
            target_pos = np.clip(target_pos, joint_lo, joint_hi)
            if args.ideal_servo:
                data.ctrl[:] = target_pos
            for _ in range(DECIMATION):
                if not args.ideal_servo:
                    lag_buf.append(target_pos.copy())
                    data.ctrl[:] = dcmotor_torque(lag_buf.pop(0), data)
                mujoco.mj_step(model, data)

            # Biped: auto reset to the 4-leg stance after a fall (not nose-up 2.5 s after a reset, or rolled over)
            if args.task == "biped":
                mb = np.zeros(9)
                mujoco.mju_quat2Mat(mb, data.qpos[3:7])
                nose_up, side = mb[6], abs(mb[7])          # -gravity_x, |gravity_y| in body frame
                state["up_time"] += STEP_DT
                if state["up_time"] > 2.5 and (nose_up < 0.6 or side > 0.8 or data.qpos[2] < 0.18):
                    print("[LiveViewer] Biped fell -> reset to stance", flush=True)
                    reset_robot(model, data, fallen=False)
                    state["up_time"] = 0.0
                    state["cmd"][:] = 0.0
                    last_act[:] = 0.0
                    target_pos[:] = data.qpos[7:19].astype(np.float32)
                    lag_buf[:] = [target_pos.copy() for _ in range(SERVO_LAG_STEPS)]

            if args.task in ("biped_stand", "biped_walk") or linear is not None:
                mb = np.zeros(9)
                mujoco.mju_quat2Mat(mb, data.qpos[3:7])
                theta = math.atan2(mb[6], mb[8])           # body pitch nose-up
                state["up_time"] += STEP_DT
                th_ref = biped_ref.ref_state(state["up_time"])[1]
                low = args.task in ("biped_walk", "balance_walk") and state["up_time"] > biped_ref.T_UP and data.qpos[2] < 0.22
                if abs(theta - th_ref) > 0.8 or abs(mb[7]) > 0.6 or data.qpos[2] < 0.10 or low:
                    state["fall_t"] = state.get("fall_t", 0.0) + STEP_DT
                else:
                    state["fall_t"] = 0.0
                if state.get("fall_t", 0.0) > 1.0:          # show the fall for 1 s, then start over
                    print(f"[LiveViewer] Stand-up fell at t={state['up_time'] - 1.0:.1f}s -> restart", flush=True)
                    reset_robot(model, data, fallen=False)
                    state["up_time"] = 0.0
                    state["fall_t"] = 0.0
                    state["cmd"][:] = 0.0
                    if linear is not None:
                        linear.reset()
                    last_act[:] = 0.0
                    target_pos[:] = data.qpos[7:19].astype(np.float32)
                    lag_buf[:] = [target_pos.copy() for _ in range(SERVO_LAG_STEPS)]

            rpy = quat_to_rpy_deg(data.qpos[3:7])
            if mode_id != 8:
                state["peak_r"] = max(state["peak_r"], abs(rpy[0]))
                state["peak_p"] = max(state["peak_p"], abs(rpy[1]))
            hold_now = abs(cmd[2]) < 0.05 and obs[2] < -0.75
            if hold_now and not state["was_hold_yaw"]:
                state["yaw_ref"] = rpy[2]
            state["was_hold_yaw"] = hold_now
            yaw_drift = wrap_deg(rpy[2] - state["yaw_ref"]) if hold_now else 0.0

            update_rpy_axes_3d(viewer, data, rpy)
            viewer.cam.lookat[0] = data.qpos[0]
            viewer.cam.lookat[1] = data.qpos[1]
            viewer.sync()

            step_cnt += 1
            if step_cnt % 2 == 0:
                mat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(mat, data.qpos[3:7])
                v_body = mat.reshape(3, 3).T @ data.qvel[0:3]
                hud.update(
                    mode_id,
                    rpy,
                    (state["peak_r"], state["peak_p"]),
                    yaw_drift,
                    float(data.qpos[2]),
                    (float(v_body[0]), float(v_body[1])),
                    float(data.qvel[5]),
                    cmd,
                    state["speed"],
                    cmd_eff if args.task == "walk" else None,
                )

            dt_wall = time.perf_counter() - t0
            if dt_wall < STEP_DT:
                time.sleep(STEP_DT - dt_wall)
    hud._close()


if __name__ == "__main__":
    main()
