"""Build the real deployable TPU-95A flat-sole rear foot mesh (12 mm cut, 12 deg tilt, 5 mm pad)
matching SpotMicro's front-foot tactical treaded aesthetic AND exact facet_12_12_p5 contact geometry.

Outputs:
  1. E:/Dog Robot/sim/meshes/rear_foot_deploy_12_12_p5.stl       (meters, centered at foot center, shank frame)
  2. E:/Dog Robot/sim/meshes/rl_lower_leg_knee_dark.stl         (rl_lower_leg_dark with old protruding round foot removed)
  3. E:/Dog Robot/sim/meshes/rr_lower_leg_knee_dark.stl         (rr_lower_leg_dark with old protruding round foot removed)
  4. E:/Dog Robot/DogRobot_3D/Print/Rear_Foot_Deploy_TPU_12_12_p5.stl (mm, flat sole on Z=0 for support-free 3D printing)
"""
from __future__ import annotations

import math
import os
import struct
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM_MESH = os.path.join(REPO, "sim", "meshes")
PRINT_DIR = os.path.join(REPO, "DogRobot_3D", "Print")

# Exact contact geometry matching SPOT_FACET_MM=12, SPOT_FACET_TILT=12 deg, SPOT_FACET_PAD=5 mm
TILT_DEG = 12.0
R_PAD = 0.021          # 21.0 mm outer padded radius
D_CUT = 0.009          # 9.0 mm from foot center to flat contact plane along normal
R_FLAT = math.sqrt(R_PAD * R_PAD - D_CUT * D_CUT)  # 18.974 mm -> 37.95 mm flat sole diameter


def read_stl(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        data = np.frombuffer(f.read(n * 50), dtype=dt)
    return data["v"].copy()


def write_stl(path: str, tris: np.ndarray, header: str = "SpotMicro Deployable Rear Foot TPU") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    nrm = np.cross(v1 - v0, v2 - v0)
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(ln > 1e-12, nrm / np.maximum(ln, 1e-12), 0.0)
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    buf = np.zeros(len(tris), dtype=dt)
    buf["n"] = nrm.astype(np.float32)
    buf["v"] = tris.astype(np.float32)
    hdr = header.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    with open(path, "wb") as f:
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        f.write(buf.tobytes())


def build_deploy_foot_tris(n_theta: int = 120):
    """Build watertight tactical treaded TPU boot in sole-aligned coordinates (u=fwd, v=lat, w=up; sole at w=-D_CUT).
    Features:
      - Exact flat sole at w = -9.0 mm (diameter 37.95 mm matching facet_12_12_p5 contact patch)
      - 0.7 mm anti-snag bottom bevel for smooth 2 cm stair & carpet transitions
      - 24 molded radial tire-tread ribs along the lower rubber bumper skirt (matches SpotMicro front tire style)
      - Sleek tapered oval ankle collar (w = -3.0 -> +5.2 mm) exposing the yellow Wrist fork cleanly (no bulky gray dome!)
      - Twin side bolt-bosses along the wrist cross-pin axis
    """
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    # 24 crisp square-ish tread ribs around circumference
    tread = 0.5 + 0.5 * np.tanh(3.5 * np.cos(24.0 * th))

    # Vertical profile slices: (w [m], rx [m], ry [m], tread_amp [m])
    # Flat sole at w = -0.0090 m; ankle collar finishes cleanly at w = +0.0052 m (never hides yellow leg!)
    slices = [
        (-0.0090, R_FLAT - 0.0007, R_FLAT - 0.0007, 0.0000),   # flat anti-slip contact pad (36.55 mm inner flat)
        (-0.0083, R_FLAT + 0.0000, R_FLAT + 0.0000, 0.0005),   # 0.7 mm beveled rim (exact 37.95 mm effective patch)
        (-0.0072, R_FLAT + 0.0003, R_FLAT + 0.0002, 0.0010),   # lower treaded bumper
        (-0.0052, R_FLAT + 0.0002, R_FLAT - 0.0004, 0.0011),   # mid treaded rubber skirt
        (-0.0034, R_FLAT - 0.0006, R_FLAT - 0.0016, 0.0008),   # upper tread shoulder
        (-0.0018, 0.0176,          0.0154,          0.0002),   # transition groove (boot waist)
        ( 0.0004, 0.0170,          0.0144,          0.0000),   # contoured TPU ankle cuff
        ( 0.0028, 0.0164,          0.0136,          0.0000),   # tapered collar hugging yellow fork
        ( 0.0048, 0.0150,          0.0120,          0.0000),   # top chamfer outer
        ( 0.0060, 0.0132,          0.0104,          0.0000),   # top rim (flushes neatly into yellow wrist)
    ]

    rings = []
    for w, rx, ry, tamp in slices:
        # Subtle flattened-stadium shape on upper collar so it hugs the rectangular yellow wrist cleanly
        r_scale = 1.0 + (tamp / max(rx, 1e-4)) * tread
        u = rx * ct * r_scale
        v = ry * st * r_scale
        rings.append(np.stack([u, v, np.full_like(u, w)], axis=1))

    tris = []
    # Side walls between consecutive rings
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for j in range(n_theta):
            jn = (j + 1) % n_theta
            a, b, c, d = r0[j], r0[jn], r1[jn], r1[j]
            tris.append([a, b, c])
            tris.append([a, c, d])

    # Bottom flat sole cap (outward normal = -w) with subtle concentric anti-slip ring recess visual
    c_bot = np.array([0.0, 0.0, slices[0][0]])
    r_bot = rings[0]
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        tris.append([c_bot, r_bot[jn], r_bot[j]])

    # Top cap (outward normal = +w)
    c_top = np.array([0.0, 0.0, slices[-1][0]])
    r_top = rings[-1]
    for j in range(n_theta):
        jn = (j + 1) % n_theta
        tris.append([c_top, r_top[j], r_top[jn]])

    # Add twin side cross-pin bolt bosses (centered at u=0, w=+0.0005, protruding cleanly to y = +-0.0155 m)
    nb = 24
    ba = np.linspace(0.0, 2.0 * math.pi, nb, endpoint=False)
    for sgn in (-1.0, 1.0):
        y0, y1 = sgn * 0.0120, sgn * 0.0156
        rb0, rb1 = 0.0044, 0.0036
        ring0 = np.stack([rb0 * np.cos(ba), np.full(nb, y0), 0.0004 + rb0 * np.sin(ba)], axis=1)
        ring1 = np.stack([rb1 * np.cos(ba), np.full(nb, y1), 0.0004 + rb1 * np.sin(ba)], axis=1)
        cap = np.array([0.0, y1, 0.0004])
        for j in range(nb):
            jn = (j + 1) % nb
            if sgn > 0:
                tris.append([ring0[j], ring0[jn], ring1[jn]])
                tris.append([ring0[j], ring1[jn], ring1[j]])
                tris.append([cap, ring1[j], ring1[jn]])
            else:
                tris.append([ring0[jn], ring0[j], ring1[j]])
                tris.append([ring0[jn], ring1[j], ring1[jn]])
                tris.append([cap, ring1[jn], ring1[j]])

    tris_sole = np.asarray(tris, dtype=np.float64)

    # Transform sole-aligned (u, v, w) -> shank local frame:
    #   e_u = (cos t, 0, sin t), e_v = (0, 1, 0), e_w = (-sin t, 0, cos t)
    t = math.radians(TILT_DEG)
    R_shank = np.array([
        [math.cos(t), 0.0, -math.sin(t)],
        [0.0,         1.0,  0.0        ],
        [math.sin(t), 0.0,  math.cos(t)],
    ], dtype=np.float64)
    tris_shank = tris_sole @ R_shank.T

    # Also build print-ready version in millimeters with flat sole lying flush on Z = 0.000 mm
    tris_print_mm = tris_sole.copy()
    tris_print_mm[..., 2] += D_CUT
    tris_print_mm *= 1000.0
    return tris_shank, tris_print_mm


def strip_old_foot(src_stl: str, dst_stl: str, foot_center: np.ndarray, radius: float = 0.028) -> None:
    """Remove old round foot triangles from rl/rr_lower_leg_dark.stl while keeping the knee hub & bolts intact."""
    tris = read_stl(src_stl)
    cent = tris.mean(axis=1)
    keep = np.linalg.norm(cent - foot_center[None, :], axis=1) >= radius
    kept = tris[keep]
    write_stl(dst_stl, kept, f"SpotMicro Knee Hub Only ({os.path.basename(dst_stl)})")
    print(f"Stripped old foot from {os.path.basename(src_stl)}: {len(tris)} -> {len(kept)} tris -> {os.path.basename(dst_stl)}")


def main() -> None:
    tris_shank, tris_print_mm = build_deploy_foot_tris()
    out_sim = os.path.join(SIM_MESH, "rear_foot_deploy_12_12_p5.stl")
    out_print = os.path.join(PRINT_DIR, "Rear_Foot_Deploy_TPU_12_12_p5.stl")
    write_stl(out_sim, tris_shank, "SpotMicro Deployable Rear Foot TPU (m, shank frame)")
    write_stl(out_print, tris_print_mm, "SpotMicro Deployable Rear Foot TPU (mm, print Z=0)")
    print(f"Wrote deployable foot: {out_sim} ({len(tris_shank)} tris)")
    print(f"Wrote print-ready STL: {out_print} (Z=[{tris_print_mm[...,2].min():.2f}, {tris_print_mm[...,2].max():.2f}] mm)")

    # Strip protruding old round rear feet from rl/rr_lower_leg_dark.stl
    strip_old_foot(
        os.path.join(SIM_MESH, "rl_lower_leg_dark.stl"),
        os.path.join(SIM_MESH, "rl_lower_leg_knee_dark.stl"),
        np.array([0.08351, 0.02495, -0.08900]),
    )
    strip_old_foot(
        os.path.join(SIM_MESH, "rr_lower_leg_dark.stl"),
        os.path.join(SIM_MESH, "rr_lower_leg_knee_dark.stl"),
        np.array([0.08351, -0.02485, -0.08900]),
    )


if __name__ == "__main__":
    main()
