"""
Build print-ready 3D CAD (.STL + .STEP, in millimeters) for the two rear flat-facet feet
matching the exact 12 / 12 / 5 mm geometry used in MuJoCo simulation & 2-leg policy
(SPOT_FACET_MM=12, SPOT_FACET_TILT=12 deg, SPOT_FACET_PAD=5 mm):

  - Outer radius R = 16.0 + 5.0 = 21.0 mm centered at exact CAD Foot_Tip sphere center
  - Flat bottom sole cut at d = R - 12.0 = 9.0 mm below sphere center along normal
    n = [sin(12 deg), 0, -cos(12 deg)] -> flat contact disc diameter = 37.95 mm
  - Preserves exact original SpotMicro Foot_Tip collar & Wrist mating socket
    (boolean-cut with Wrist001 / Wrist001_Mirror + optional 0.20 mm print clearance)
  - Oriented with the flat 12 deg sole lying flush on Z = 0 for support-free 3D printing!

Outputs to E:/Dog Robot/DogRobot_3D/Print/:
  - Rear_Foot_RL_Facet_12_12_p5.stl  (Left rear foot, print flat on sole)
  - Rear_Foot_RR_Facet_12_12_p5.stl  (Right rear foot, print flat on sole)
  - Rear_Foot_RL_Facet_12_12_p5.step
  - Rear_Foot_RR_Facet_12_12_p5.step
  - Wrist_RR_Mirror.stl              (Right rear lower leg matching Wrist001.STL if missing)
"""
from __future__ import annotations

import math
import os

from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepOffsetAPI import BRepOffsetAPI_MakeThickSolid
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeHalfSpace, BRepPrimAPI_MakeSphere
from OCP.collections import Sequence_TDF_Label
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool

STEP_PATH = r"E:\Dog Robot\cad\step\SpotMicroESP32_Modified_20kg.step"
OUT_DIR = r"E:\Dog Robot\DogRobot_3D\Print"

FACET_PAD_MM = 5.0
FACET_CUT_MM = 12.0
FACET_TILT_DEG = 12.0
BASE_R_MM = 16.0
R_OUT_MM = BASE_R_MM + FACET_PAD_MM        # 21.0 mm
D_CUT_MM = R_OUT_MM - FACET_CUT_MM         # 9.0 mm from sphere center along normal


def get_name(lbl: TDF_Label) -> str:
    att = TDataStd_Name()
    return att.Get().ToExtString() if lbl.FindAttribute(TDataStd_Name.GetID_s(), att) else ""


def shape_vol(sh) -> float:
    pr = GProp_GProps()
    BRepGProp.VolumeProperties_s(sh, pr)
    return pr.Mass()


def shape_bbox(sh):
    b = Bnd_Box()
    BRepBndLib.Add_s(sh, b)
    c0, c1 = b.CornerMin(), b.CornerMax()
    return (c0.X(), c0.Y(), c0.Z(), c1.X(), c1.Y(), c1.Z())


def make_cut_box_below_plane(origin: gp_Pnt, cut_outward_dir: gp_Dir):
    """Finite 120x120x120 mm solid box covering the region (p - origin) . cut_outward_dir >= 0 to subtract via Cut."""
    ax = gp_Ax2(origin, cut_outward_dir)
    # Build box spanning [-60, +60] in local X, Y and [0, +120] along local +Z (= cut_outward_dir)
    box_local = BRepPrimAPI_MakeBox(gp_Pnt(-60.0, -60.0, 0.0), gp_Pnt(60.0, 60.0, 120.0)).Solid()
    tr = gp_Trsf()
    tr.SetTransformation(ax, gp_Ax2())  # maps local (0,0,0), Z=cut_outward_dir -> world origin, cut_outward_dir
    return BRepBuilderAPI_Transform(box_local, tr.Inverted(), False).Shape()


def build_faceted_foot(foot_world, wrist_world, leg_tag: str):
    fb = shape_bbox(foot_world)
    cx = 0.5 * (fb[0] + fb[3])
    cy = 0.5 * (fb[1] + fb[4])
    cz = fb[2] + BASE_R_MM  # exact sphere center matching MJCF col_rl_foot / col_rr_foot

    t_rad = math.radians(FACET_TILT_DEG)
    nx, nz = math.sin(t_rad), -math.cos(t_rad)  # outward normal of the flat cut face (down & slightly forward)

    # First transform Foot_Tip and Wrist into the clean bed-aligned coordinate frame:
    #   - sphere center -> (0, 0, 0)
    #   - rotate around +Y by +12 deg so normal n = (sin12, 0, -cos12) aligns with (0, 0, -1)
    #   - shift Z up by +D_CUT_MM (+9.0 mm) so the flat cut plane sits EXACTLY at Z = 0.000 mm!
    t_center = gp_Trsf()
    t_center.SetTranslation(gp_Vec(-cx, -cy, -cz))
    t_rot = gp_Trsf()
    t_rot.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 1.0, 0.0)), t_rad)
    t_bed = gp_Trsf()
    t_bed.SetTranslation(gp_Vec(0.0, 0.0, D_CUT_MM))
    t_final = t_bed.Multiplied(t_rot.Multiplied(t_center))

    foot_bed = BRepBuilderAPI_Transform(foot_world, t_final, False).Shape()
    wrist_bed = BRepBuilderAPI_Transform(wrist_world, t_final, False).Shape()

    # 1. Outer padded sphere R = 21.0 mm centered at (0, 0, D_CUT_MM = 9.0)
    sph = BRepPrimAPI_MakeSphere(gp_Pnt(0.0, 0.0, D_CUT_MM), R_OUT_MM).Solid()

    # 2. Trim top cleanly along original Foot_Tip top plane (world Z = fb[5]) so boot stays sleek & never grabs upper Wrist
    top_box = BRepPrimAPI_MakeBox(gp_Pnt(cx - 60.0, cy - 60.0, fb[5]), gp_Pnt(cx + 60.0, cy + 60.0, fb[5] + 100.0)).Solid()
    top_box_bed = BRepBuilderAPI_Transform(top_box, t_final, False).Shape()
    ball = BRepAlgoAPI_Cut(sph, top_box_bed).Shape()

    # 3. Fuse outer padded ball with original Foot_Tip (preserves original upper collar & profile)
    fused = BRepAlgoAPI_Fuse(ball, foot_bed).Shape()

    # 4. Cut everything below Z = 0.000 mm cleanly with a finite box -> EXACT flat sole at Z = 0.000 mm!
    bottom_cut_box = BRepPrimAPI_MakeBox(gp_Pnt(-80.0, -80.0, -80.0), gp_Pnt(80.0, 80.0, 0.0)).Solid()
    flat_boot = BRepAlgoAPI_Cut(fused, bottom_cut_box).Shape()

    # 5. Subtract exact Wrist geometry (plus ±0.20 mm print clearance copies so printed boot slips cleanly onto Wrist)
    bed_shape = flat_boot
    offsets = [
        (0.0, 0.0, 0.0),
        (0.20, 0.0, 0.0), (-0.20, 0.0, 0.0),
        (0.0, 0.20, 0.0), (0.0, -0.20, 0.0),
        (0.0, 0.0, -0.15),
    ]
    for dx, dy, dz in offsets:
        if dx or dy or dz:
            tr = gp_Trsf()
            tr.SetTranslation(gp_Vec(dx, dy, dz))
            w_sh = BRepBuilderAPI_Transform(wrist_bed, tr, False).Shape()
        else:
            w_sh = wrist_bed
        bed_shape = BRepAlgoAPI_Cut(bed_shape, w_sh).Shape()

    # Verify zero collision with actual Wrist and exact Z_min == 0.00
    ov_vol = shape_vol(BRepAlgoAPI_Common(bed_shape, wrist_bed).Shape())
    bb = shape_bbox(bed_shape)
    print(f"[{leg_tag}] Built faceted foot: vol={shape_vol(bed_shape):.1f} mm^3, Wrist collision={ov_vol:.4f} mm^3")
    print(
        f"[{leg_tag}] Print-bed bbox (mm): X=[{bb[0]:.2f},{bb[3]:.2f}] ({bb[3]-bb[0]:.2f}), "
        f"Y=[{bb[1]:.2f},{bb[4]:.2f}] ({bb[4]-bb[1]:.2f}), Z=[{bb[2]:.2f},{bb[5]:.2f}] ({bb[5]-bb[2]:.2f})"
    )
    assert abs(bb[2]) < 0.05, f"Expected Z_min=0.00, got {bb[2]}"
    assert ov_vol < 0.01, f"Unexpected Wrist collision: {ov_vol}"
    return bed_shape, wrist_bed


def export_stl(shape, path: str) -> None:
    BRepMesh_IncrementalMesh(shape, 0.05, False, 0.15, True)
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    ok = writer.Write(shape, path)
    if not ok:
        raise RuntimeError(f"Failed writing STL: {path}")
    print(f"  -> STL:  {path} ({os.path.getsize(path)/1024.0:.1f} KB)")


def export_step(shape, path: str) -> None:
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    status = writer.Write(path)
    if int(status) != 1:
        raise RuntimeError(f"Failed writing STEP: {path}")
    print(f"  -> STEP: {path} ({os.path.getsize(path)/1024.0:.1f} KB)")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    rd = STEPCAFControl_Reader()
    rd.SetNameMode(True)
    rd.ReadFile(STEP_PATH)
    rd.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = Sequence_TDF_Label()
    st.GetFreeShapes(roots)

    found = {}

    def walk(lbl, tr, path):
        n = get_name(lbl)
        if st.IsReference_s(lbl):
            t = TDF_Label()
            if st.GetReferredShape_s(lbl, t):
                walk(t, tr.Multiplied(st.GetLocation_s(lbl).Transformation()), path + "/" + get_name(t))
            return
        cs = Sequence_TDF_Label()
        st.GetComponents_s(lbl, cs)
        if len(cs) == 0:
            pl, nl = path.lower(), n.lower()
            if ("rl leg_20kg" in pl or "rr leg_20kg" in pl) and ("foot_tip" in nl or "wrist" in nl) and "counterpart" not in nl:
                sh = BRepBuilderAPI_Transform(st.GetShape_s(lbl), tr, False).Shape()
                tag = ("RL_" if "rl leg_20kg" in pl else "RR_") + ("Foot" if "foot" in nl else "Wrist")
                found[tag] = sh
            return
        for c in cs:
            walk(c, tr, path)

    walk(roots.Value(1), gp_Trsf(), get_name(roots.Value(1)))

    for leg in ("RL", "RR"):
        bed_shape, _ = build_faceted_foot(found[f"{leg}_Foot"], found[f"{leg}_Wrist"], leg)
        export_stl(bed_shape, os.path.join(OUT_DIR, f"Rear_Foot_{leg}_Facet_12_12_p5.stl"))
        export_step(bed_shape, os.path.join(OUT_DIR, f"Rear_Foot_{leg}_Facet_12_12_p5.step"))

    # Also export RR mirrored Wrist STL (DogRobot_3D/Print currently only has RL Wrist001.STL)
    rr_wrist = found["RR_Wrist"]
    wb = shape_bbox(rr_wrist)
    t_w = gp_Trsf()
    t_w.SetTranslation(gp_Vec(-0.5 * (wb[0] + wb[3]), -0.5 * (wb[1] + wb[4]), -wb[2]))
    rr_wrist_bed = BRepBuilderAPI_Transform(rr_wrist, t_w, False).Shape()
    export_stl(rr_wrist_bed, os.path.join(OUT_DIR, "Wrist_RR_Mirror.stl"))


if __name__ == "__main__":
    main()
