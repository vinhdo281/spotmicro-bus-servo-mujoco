r"""
Modify 'Circuitboard Mount (Template)' -> flat mounting deck, ONE layer (top face z=5):
  - both big stadium slots (x=+-10..40, y=+-55) are FILLED (plate becomes a flat solid deck)
  - MPU-6500 sits at the plate centre, bolted on 2 standoff posts with screw holes
  - ZLink, STM32H523 Black Pill, ESP32-S3 sit flat on the face and are located by corner L-brackets
  - engraved arrow marks the IMU X axis (= +Y of the plate)
Run:  E:\envs\cadocp\Scripts\python.exe -I build_circuitboard_mount.py

!! Board sizes / MPU hole pattern are ASSUMED (see BOARDS) - edit and re-run.
Plate frame: X across robot (+-53.3), Y along robot (+-75), plate top Z=5.0.
Headers must point UP (boards lie flat on the deck).
"""
import math
from pathlib import Path
from OCP.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_AsIs
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.gp import gp_Pnt, gp_Ax1, gp_Ax2, gp_Dir, gp_Vec, gp_Trsf
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.TopoDS import TopoDS_Compound
from OCP.BRep import BRep_Builder
from OCP.BRepCheck import BRepCheck_Analyzer

ROOT = Path(r"E:\Dog Robot\cad\step")
SRC = ROOT / "parts" / "Circuitboard_Mount_from_assembly.step"   # exact deck used in the assembly (108 mm wide, press-fit in Chassis_Side)
OUT = ROOT / "parts_modified" / "Circuitboard_Mount_STM32_ESP32S3_IMU_ZLink.step"
OUT_PREVIEW = ROOT / "parts_modified" / "Circuitboard_Mount_STM32_ESP32S3_IMU_ZLink_PREVIEW_with_boards.step"

Z_TOP = 5.0
PCB_T = 1.6
CLR = 0.2          # clearance board <-> bracket
BR_T, BR_LEG, BR_H = 1.2, 4.0, 3.0
PAD_H, PAD_S = 0.8, 4.0   # corner pads lift boards so bottom SMD parts (~0.55 mm) clear the deck   # corner bracket: thickness, leg length, height
POST_OD, POST_H, PILOT_D, PILOT_DEPTH = 6.0, 2.0, 2.6, 6.0   # MPU standoff (M3 self-tapping pilot)
ARROW_DEPTH = 0.6

# cx, cy = board centre on plate; usb = +1 (USB end toward +Y) or -1
# W = size along X, L = size along Y (long axis along robot length)
BOARDS = [
    # MPU-6500 GY-6500: hshop.vn says "15 x 25 mm"; hole pattern NOT stated -> ASSUMED, measure yours
    dict(name="MPU6500_GY6500", W=15.0, L=25.0, cx=0.0, cy=0.0, usb=+1, screws=True,
         hole_pitch=12.0, hole_from_end=3.0, note="(15x25 per hshop; holes ASSUMED 12.0 apart, 3.0 from -Y end)"),
    # WeAct STM32H523 Black Pill: 52.8 x 20.8, from the official WeAct 3D STEP (no mounting holes)
    dict(name="STM32H523_BlackPill", W=20.8, L=52.8, cx=-22.4, cy=+5.0, usb=+1, pad=True, pcb_t=1.5,
         note="(52.8x20.8 official WeAct STEP)"),
    # ESP32-S3-DevKitC-1 N16R8: standard 69 x 25.4 (ASSUMED; shop page text says 50.1x13 - conflicting)
    dict(name="ESP32S3_DevKitC1", W=25.4, L=69.0, cx=+24.7, cy=0.0, usb=+1, pad=True,
         note="(ASSUMED 69x25.4 standard DevKitC-1; shop says 50.1x13 -> measure!)"),
    dict(name="ZLink", W=33.0, L=42.0, cx=-23.0, cy=-50.0, usb=-1, pad=True,
         note="(ASSUMED 42x33 - NOT verified, Taobao page not readable)"),
]


def box(x0, y0, z0, x1, y1, z1):
    return BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()


def cyl(x, y, z0, r, h):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z0), gp_Dir(0, 0, 1)), r, h).Shape()


def cut(a, b):
    return BRepAlgoAPI_Cut(a, b).Shape()


def fuse(a, b):
    return BRepAlgoAPI_Fuse(a, b).Shape()


def vol(s):
    p = GProp_GProps()
    BRepGProp.VolumeProperties_s(s, p)
    return p.Mass()


def clean(s):
    u = ShapeUpgrade_UnifySameDomain(s, True, True, True)
    u.Build()
    return u.Shape()


def load(path):
    r = STEPControl_Reader()
    r.ReadFile(str(path))
    r.TransferRoots()
    return r.OneShape()


def save(shapes, path):
    comp = TopoDS_Compound()
    BRep_Builder().MakeCompound(comp)
    for s in shapes:
        BRep_Builder().Add(comp, s)
    w = STEPControl_Writer()
    w.Transfer(comp, STEPControl_AsIs)
    w.Write(str(path))


def polygon_prism(pts, z_top, depth):
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in pts:
        poly.Add(gp_Pnt(x, y, z_top))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, -depth)).Shape()


def corner_bracket(px, py, sx, sy):
    """L bracket whose inner corner is at (px,py); sx,sy = direction pointing OUTWARD from the board."""
    xa, xb = (px, px + sx * BR_T)
    ya, yb = (py, py + sy * BR_T)
    h = box(min(px - sx * BR_LEG, xb), min(ya, yb), Z_TOP, max(px - sx * BR_LEG, xb), max(ya, yb), Z_TOP + BR_H)
    v = box(min(xa, xb), min(py - sy * BR_LEG, yb), Z_TOP, max(xa, xb), max(py - sy * BR_LEG, yb), Z_TOP + BR_H)
    return fuse(h, v)


def board_features(b):
    """Return (add_solids, cut_solids) for one board."""
    W, L, cx, cy = b["W"], b["L"], b["cx"], b["cy"]
    add, cutl = [], []
    px, py = W / 2 + CLR, L / 2 + CLR
    for sx in (-1, 1):
        for sy in (-1, 1):
            if b.get("screws") and sy == -1:      # screw end has posts instead of brackets
                continue
            add.append(corner_bracket(cx + sx * px, cy + sy * py, sx, sy))
    if b.get("pad"):
        for sx in (-1, 1):
            for sy in (-1, 1):
                qx, qy = cx + sx * W / 2, cy + sy * L / 2
                add.append(box(min(qx, qx - sx * PAD_S), min(qy, qy - sy * PAD_S), Z_TOP,
                               max(qx, qx - sx * PAD_S), max(qy, qy - sy * PAD_S), Z_TOP + PAD_H))
    if b.get("screws"):
        for sx in (-1, 1):
            hx = cx + sx * b["hole_pitch"] / 2
            hy = cy - L / 2 + b["hole_from_end"]
            add.append(cyl(hx, hy, Z_TOP, POST_OD / 2, POST_H))
            cutl.append(cyl(hx, hy, Z_TOP + POST_H - PILOT_DEPTH, PILOT_D / 2, PILOT_DEPTH + 0.1))
    return add, cutl


def dummy_board(b):
    W, L, cx, cy = b["W"], b["L"], b["cx"], b["cy"]
    z0 = Z_TOP + (POST_H if b.get("screws") else 0.0) + (PAD_H if b.get("pad") else 0.0)
    t = b.get("pcb_t", PCB_T)
    parts = [box(cx - W / 2, cy - L / 2, z0, cx + W / 2, cy + L / 2, z0 + t)]
    u = b["usb"]
    yend = cy + u * L / 2
    parts.append(box(cx - 4.5, min(yend, yend - u * 6.0) - (1.0 if u < 0 else 0), z0 + t,
                     cx + 4.5, max(yend, yend - u * 6.0) + (1.0 if u > 0 else 0), z0 + t + 3.2))
    return parts


def main():
    plate = load(SRC)
    v0 = vol(plate)

    # ---- 1. fill the two big stadium slots (slightly oversized into solid so faces fuse cleanly) ----
    filler = None
    for sx in (-1, 1):
        parts = [box(sx * 25 - 15.0, -40.0, 0.0, sx * 25 + 15.0, 40.0, Z_TOP)]
        parts += [cyl(sx * 25, sy * 40.0, 0.0, 15.0, Z_TOP) for sy in (-1, 1)]
        for p in parts:
            filler = p if filler is None else fuse(filler, p)
    new = clean(fuse(plate, filler))
    v_fill = vol(new)

    # ---- 2. board locating brackets, MPU posts, arrow ----
    adds, cuts = [], []
    for b in BOARDS:
        a, c = board_features(b)
        adds += a
        cuts += c
    for a in adds:
        new = fuse(new, a)
    for c in cuts:
        new = cut(new, c)
    # engraved arrow (IMU X axis -> +Y) just above the MPU
    ay0 = 21.0
    arrow = polygon_prism([(-1.5, ay0), (1.5, ay0), (1.5, ay0 + 9), (4.5, ay0 + 9), (0, ay0 + 16), (-4.5, ay0 + 9), (-1.5, ay0 + 9)],
                          Z_TOP, ARROW_DEPTH)
    new = clean(cut(new, arrow))

    # ---- checks ----
    ok = BRepCheck_Analyzer(new).IsValid()
    print(f"plate volume {v0:.0f} -> filled {v_fill:.0f} (+{v_fill-v0:.0f}, expected ~+{2*(30*80+math.pi*225)*5:.0f}) -> final {vol(new):.0f} mm3, valid={ok}")
    boards = [(b, dummy_board(b)) for b in BOARDS]
    # replace the Black Pill stand-in by the official WeAct 3D model (USB-C end -> +Y)
    h523 = ROOT.parent / "vendor" / "weact_h523" / "h523_CxTx.step"
    if h523.exists():
        for i, (b, _) in enumerate(boards):
            if b["name"].startswith("STM32H523"):
                rot = gp_Trsf(); rot.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), -math.pi / 2)   # (x,y)->(y,-x)
                tr = gp_Trsf(); tr.SetTranslation(gp_Vec(b["cx"] - b["W"] / 2, b["cy"] + b["L"] / 2, Z_TOP + PAD_H + 1.5))
                real = BRepBuilderAPI_Transform(load(h523), tr.Multiplied(rot), True).Shape()
                boards[i] = (b, [real])
    worst = 0.0
    rects = []
    for b, parts in boards:
        c = sum(vol(BRepAlgoAPI_Common(new, p).Shape()) for p in parts)
        worst = max(worst, c)
        x0, x1 = b["cx"] - b["W"] / 2 - CLR - BR_T, b["cx"] + b["W"] / 2 + CLR + BR_T
        y0, y1 = b["cy"] - b["L"] / 2 - CLR - BR_T, b["cy"] + b["L"] / 2 + CLR + BR_T
        rects.append((b["name"], x0, x1, y0, y1))
        print(f"  {b['name']:22s} X[{b['cx']-b['W']/2:6.1f},{b['cx']+b['W']/2:6.1f}] Y[{b['cy']-b['L']/2:6.1f},{b['cy']+b['L']/2:6.1f}] overlap={c:.3f} mm3 {b['note']}")
        assert x0 > -52.0 and x1 < 52.0 and y0 > -73.5 and y1 < 73.5, f"{b['name']} out of plate"
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            a, c = rects[i], rects[j]
            gapx = max(a[1] - c[2], c[1] - a[2]); gapy = max(a[3] - c[4], c[3] - a[4])
            gap = max(gapx, gapy)
            print(f"  gap {a[0]} <-> {c[0]}: {gap:.1f} mm")
            assert gap >= 0.8, "bracket envelopes overlap"
    assert worst < 1e-3, "board/mount collision"
    # support check: every board footprint is fully on solid plate (sample z = 4.9, 1 mm grid)
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from OCP.TopAbs import TopAbs_IN
    clf = BRepClass3d_SolidClassifier(new)
    unsupported = 0
    for b in BOARDS:
        n = 0
        xx = b["cx"] - b["W"] / 2 + 0.5
        while xx < b["cx"] + b["W"] / 2:
            yy = b["cy"] - b["L"] / 2 + 0.5
            while yy < b["cy"] + b["L"] / 2:
                clf.Perform(gp_Pnt(xx, yy, Z_TOP - 0.1), 1e-6)
                in_hole = b.get("screws") and any(
                    math.hypot(xx - (b["cx"] + sx * b["hole_pitch"] / 2), yy - (b["cy"] - b["L"] / 2 + b["hole_from_end"])) < PILOT_D / 2 + 0.05
                    for sx in (-1, 1))
                if clf.State() != TopAbs_IN and not in_hole:
                    n += 1
                yy += 1.0
            xx += 1.0
        unsupported += n
        print(f"  support {b['name']}: {n} unsupported sample points")
    assert unsupported == 0, "some board area hangs over empty space"
    OUT.parent.mkdir(exist_ok=True)
    save([new], OUT)
    save([new] + [p for _, parts in boards for p in parts], OUT_PREVIEW)
    print("wrote", OUT)
    print("wrote", OUT_PREVIEW)


main()
