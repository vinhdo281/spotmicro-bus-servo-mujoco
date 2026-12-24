"""Xuat quy dao dung 2 chan sau (isaac_rl/biped_ref.py) + hang so di 2 chan -> src/core/stand_ref.h.

    # chan sau vat mat (facet 12 mm / 12 deg, dem cao su 5 mm) + thong so luc train mang hind (deploy.json):
    python firmware/robot/tools/export_stand_ref.py --facet 12 12 --pad 5 --deploy isaac_rl/runs/facet12_smooth_s11/deploy.json
    # de gan them (cu):
    python firmware/robot/tools/export_stand_ref.py

Bang lay mau 0.1 s, noi suy giong SpotMicroBipedStandEnv._ref (searchsorted right): t >= T_UP giu dong T_UP dau tien.
SWING_HIP / SWING_KNEE da nhan swing_scale; RES_FRONT_UP = front_res (bien do bu chan truoc sau T_LIFT).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--facet", type=float, nargs=2, default=None, metavar=("MM", "DEG"), help="chan sau vat mat (nhu train.py --facet)")
ap.add_argument("--pad", type=float, default=0.0, help="dem cao su truoc khi vat [mm] (train.py --facet_pad)")
ap.add_argument("--deploy", default=None, help="deploy.json cua mang hind (swing_scale, front_res)")
a = ap.parse_args()
if a.facet:                                   # truoc khi import biped_ref (doc bien moi truong)
    os.environ["SPOT_FACET_MM"], os.environ["SPOT_FACET_TILT"] = "%g" % a.facet[0], "%g" % a.facet[1]
    if a.pad > 0:
        os.environ["SPOT_FACET_PAD"] = "%g" % a.pad
dep = {}
if a.deploy:
    with open(a.deploy) as f:
        dep = json.load(f)
swing_scale = float(dep.get("swing_scale", 1.0))
front_res = float(dep.get("front_res", 0.4))

sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "isaac_rl"))
import biped_ref  # noqa: E402

biped_ref.use_sole_reference()      # facet keys when SPOT_FACET_MM is set, else the add-on soles; flat-foot swing / turn
K = np.asarray(biped_ref.KEYS, dtype=np.float64)
src = os.path.basename(biped_ref.FACET_REF) if biped_ref.FACET_MM > 0 else "KEYS_SOLE"


def ref_row(t):
    """Same as SpotMicroBipedStandEnv._ref: right-searchsorted segment, clamped to the key range."""
    tt = min(max(t, K[0, 0]), K[-1, 0])
    i = int(np.clip(np.searchsorted(K[:, 0], tt, side="right"), 1, len(K) - 1))
    span = max(K[i, 0] - K[i - 1, 0], 1e-4)
    w = (tt - K[i - 1, 0]) / span
    v = K[i - 1, 1:] + w * (K[i, 1:] - K[i - 1, 1:])
    return [float(v[k]) for k in range(5)]   # front hip, front knee, rear hip, rear knee, pitch


STEP = 0.1
times = np.round(np.arange(0.0, biped_ref.T_UP + 1e-6, STEP), 3)
rows = [ref_row(t) for t in times]
out = os.path.join(HERE, "..", "src", "core", "stand_ref.h")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write("#pragma once\n// TU SINH boi tools/export_stand_ref.py tu isaac_rl/biped_ref.py (%s). Khong sua tay.\n" % src)
    if a.deploy:
        f.write("// Thong so mang hind: %s\n" % os.path.relpath(a.deploy, os.path.join(HERE, "..", "..", "..")).replace("\\", "/"))
    f.write("// Dung 2 chan sau: phat xuoi = dung day, phat nguoc = ngoi xuong. Vai luon 0.\n")
    f.write("namespace standref {\n")
    f.write(f"constexpr int N = {len(rows)};\nconstexpr float STEP = {STEP}f;    // s giua hai dong\n")
    f.write(f"constexpr float T_UP = {biped_ref.T_UP:.2f}f;  // s, dung thang\n")
    f.write(f"constexpr float T_LIFT = {biped_ref.T_LIFT:.2f}f;  // s, 2 chan truoc da gap len\n")
    f.write("// nhip buoc khi di 2 chan (giong SpotMicroBipedWalkEnv); SWING_HIP/KNEE da nhan swing_scale = %g\n" % swing_scale)
    for name, v in (("GAIT_HZ", biped_ref.GAIT_HZ), ("SWING_HIP", biped_ref.SWING_HIP * swing_scale),
                    ("SWING_KNEE", biped_ref.SWING_KNEE * swing_scale), ("SWING_TURN", biped_ref.SWING_TURN),
                    ("CMD_ALPHA", biped_ref.CMD_ALPHA), ("MOVE_VX", biped_ref.MOVE_VX), ("MOVE_WZ", biped_ref.MOVE_WZ),
                    ("HOLD_KP", biped_ref.HOLD_KP), ("HOLD_MAX", biped_ref.HOLD_MAX),
                    ("CMD_VX_LO", -0.08), ("CMD_VX_HI", 0.15), ("CMD_WZ_MAX", 0.5)):
        f.write(f"constexpr float {name} = {v:.4f}f;\n")
    f.write("// bien do mang bu cho vai, hong, goi (chan truoc) roi (chan sau); chan truoc doi sang RES_FRONT_UP sau T_LIFT\n")
    r = biped_ref.RES_SCALE_12
    f.write("constexpr float RES_SCALE_FRONT[3] = {%.2ff, %.2ff, %.2ff};\n" % tuple(r[:3]))
    f.write("constexpr float RES_FRONT_UP[3] = {0.00f, %.2ff, %.2ff};\n" % (front_res, front_res))
    f.write("constexpr float RES_SCALE_REAR[3] = {%.2ff, %.2ff, %.2ff};\n" % tuple(r[6:9]))
    arr = lambda v: "{" + ", ".join("%.4ff" % x for x in v) + "}"
    b = biped_ref
    f.write("// bu doc san (slope.h): hong truoc, goi truoc, hong sau, goi sau tren 1 rad doc; thoi diem vao / ra [s]; gioi han [rad];\n")
    f.write("// so do (doc, nghieng) tren san phang khi dung yen 4 chan; vung chet\n")
    f.write(f"constexpr float SLOPE_K[4] = {arr(b.SLOPE_K)};\nconstexpr float SLOPE_T[4] = {arr(b.SLOPE_T)};\n")
    f.write(f"constexpr float SLOPE_MAX = {b.SLOPE_MAX:.4f}f;\nconstexpr float SLOPE_ZERO[2] = {arr(b.SLOPE_ZERO_QUIET)};\n")
    f.write(f"constexpr float SLOPE_DEAD[2] = {arr(b.SLOPE_DEAD)};\n")
    f.write("// ngoi xuong: dung buoc + em SIT_SETTLE (cho toi da SIT_WAIT) -> phat nguoc bang toi SIT_T, mang van bat ->\n")
    f.write("// duoi chan truoc do (SIT_LAND, SIT_LAND_S) -> ve 4 chan trong SIT_RAMP_S; ra lenh truoc SIT_LAND_FROM thi ve 4 chan luon\n")
    f.write(f"constexpr float SIT_SETTLE = {b.SIT_SETTLE:.4f}f, SIT_WAIT = {b.SIT_WAIT:.4f}f;\n")
    f.write(f"constexpr float SIT_CALM_PITCH = {b.SIT_CALM[0]:.4f}f, SIT_CALM_RATE = {b.SIT_CALM[1]:.4f}f;   // rad, rad/s\n")
    f.write(f"constexpr float SIT_T = {b.SIT_T:.4f}f, SIT_LAND_FROM = {b.SIT_LAND_FROM:.4f}f;\n")
    f.write(f"constexpr float SIT_LAND[4] = {arr(b.SIT_LAND)};   // hong truoc, goi truoc, hong sau, goi sau\n")
    f.write(f"constexpr float SIT_LAND_S = {b.SIT_LAND_S:.4f}f, SIT_RAMP_S = {b.SIT_RAMP_S:.4f}f;\n")
    f.write(f"constexpr float SIT_UP_MIN = {b.SIT_UP_MIN:.4f}f;   // cos goc nghieng sau khi ngoi; duoi muc nay = ngoi bet -> tu dung day\n")
    f.write("// hong truoc, goi truoc, hong sau, goi sau [rad], goc ngang than chui len [rad]\n")
    f.write("constexpr float KEY[N][5] = {\n")
    for r in rows:
        f.write("  {%+.4ff, %+.4ff, %+.4ff, %+.4ff, %+.4ff},\n" % tuple(r))
    f.write("};\n}\n")
print(f"{len(rows)} dong ({src}, swing x{swing_scale:g}, front_res {front_res:g}) -> {os.path.normpath(out)}")
