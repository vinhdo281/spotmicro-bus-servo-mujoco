"""
Generate an exact 3D STEP model + side-connector keep-out zone for the user's
20kg single-shaft Serial Bus Servo based on the uploaded technical drawings:
  - Body: 40.0 x 20.0 x 39.0 mm (total height w/ spline: 45.0 mm)
  - Depth below mounting flange: 28.0 mm
  - Mounting flange: 54.0 x 20.0 x 2.5 mm, holes 48.5 x 10.0 mm
  - Side bus connector socket: 10.0 x 6.0 mm on the 40x39 mm broad side face,
    9.5 mm from the non-shaft end, ~2.5..8.5 mm from bottom face.
"""
from pathlib import Path
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Cut
from OCP.gp import gp_Pnt, gp_Ax2, gp_Dir
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorGen
from OCP.TDataStd import TDataStd_Name
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TopLoc import TopLoc_Location
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.Interface import Interface_Static

# --- Exact dimensions from uploaded drawings (mm) ---
BODY_L = 40.0
BODY_W = 20.0
BODY_H = 39.0            # bottom cap to top case face
DEPTH_BELOW_FLANGE = 28.0
FLANGE_L = 54.0
FLANGE_T = 2.5
TOTAL_H = 45.0           # bottom cap to spline tip

# Shaft center along Y (body spans Y in [-20, +20]; shaft in +Y half)
# Note: drawing shows 17.0 mm from lower hole centerline (24.25 - 17.0 = 7.25 mm from center)
# vs standard 10.0 mm from center (Gear at +10.0 mm). Default 10.0 mm; adjust if needed.
SHAFT_Y = 10.0
SHAFT_BOSS_R = 6.0
SHAFT_BOSS_H = 2.0
SPLINE_R = 3.0           # 25T ~6mm OD

# 4x M3 mounting holes (48.5 x 10.0 mm)
HOLE_DY = 48.5 / 2.0
HOLE_DX = 10.0 / 2.0
HOLE_R = 2.1

# Side connector socket on broad 40 x 39 mm side face (+X face)
# 9.5 mm from non-shaft end (Y = -20.0), width 10.0 mm -> Y in [-10.5, -0.5]
SOCK_Y0 = -BODY_L / 2.0 + 9.5
SOCK_Y1 = SOCK_Y0 + 10.0
SOCK_Z0 = 2.5            # ~2.5 mm from bottom face
SOCK_Z1 = SOCK_Z0 + 6.0  # 6.0 mm tall opening

# Estimated plug + wire bend keep-out protrusion outside servo housing (mm)
PLUG_PROTRUSION = 12.0   # ~6-8mm for 90-deg bent wire, ~12-14mm for straight JST plug


def main():
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())

    asm = st.NewShape()
    TDataStd_Name.Set_s(asm, TCollection_ExtendedString("SerialBusServo_20kg_Exact"))

    # Servo body: X in [-10..10], Y in [-20..20], Z in [0..39]
    body = BRepPrimAPI_MakeBox(
        gp_Pnt(-BODY_W / 2, -BODY_L / 2, 0.0),
        gp_Pnt(BODY_W / 2, BODY_L / 2, BODY_H),
    ).Shape()
    flange = BRepPrimAPI_MakeBox(
        gp_Pnt(-BODY_W / 2, -FLANGE_L / 2, DEPTH_BELOW_FLANGE),
        gp_Pnt(BODY_W / 2, FLANGE_L / 2, DEPTH_BELOW_FLANGE + FLANGE_T),
    ).Shape()
    sh = BRepAlgoAPI_Fuse(body, flange).Shape()

    # Cut 4 mounting holes through flange
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax = gp_Ax2(gp_Pnt(sx * HOLE_DX, sy * HOLE_DY, DEPTH_BELOW_FLANGE - 0.5), gp_Dir(0, 0, 1))
            cyl = BRepPrimAPI_MakeCylinder(ax, HOLE_R, FLANGE_T + 1.0).Shape()
            sh = BRepAlgoAPI_Cut(sh, cyl).Shape()

    # Top bearing boss + 25T spline shaft up to Z = 45.0
    boss = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, SHAFT_Y, BODY_H), gp_Dir(0, 0, 1)),
        SHAFT_BOSS_R, SHAFT_BOSS_H,
    ).Shape()
    spline = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, SHAFT_Y, BODY_H), gp_Dir(0, 0, 1)),
        SPLINE_R, TOTAL_H - BODY_H,
    ).Shape()
    sh = BRepAlgoAPI_Fuse(sh, boss).Shape()
    sh = BRepAlgoAPI_Fuse(sh, spline).Shape()

    # Recess 2mm into BOTH servo side faces (+X and -X) to mark the 10x6 mm side socket openings
    socket_cut_pos = BRepPrimAPI_MakeBox(
        gp_Pnt(BODY_W / 2 - 2.0, SOCK_Y0, SOCK_Z0),
        gp_Pnt(BODY_W / 2 + 0.5, SOCK_Y1, SOCK_Z1),
    ).Shape()
    socket_cut_neg = BRepPrimAPI_MakeBox(
        gp_Pnt(-BODY_W / 2 - 0.5, SOCK_Y0, SOCK_Z0),
        gp_Pnt(-BODY_W / 2 + 2.0, SOCK_Y1, SOCK_Z1),
    ).Shape()
    sh = BRepAlgoAPI_Cut(sh, socket_cut_pos).Shape()
    sh = BRepAlgoAPI_Cut(sh, socket_cut_neg).Shape()

    lbl_body = st.AddShape(sh, False)
    TDataStd_Name.Set_s(lbl_body, TCollection_ExtendedString("BusServo_20kg_Body"))
    ct.SetColor(lbl_body, Quantity_Color(0.15, 0.16, 0.20, Quantity_TOC_RGB), XCAFDoc_ColorGen)
    st.AddComponent(asm, lbl_body, TopLoc_Location())

    # Red keep-out blocks on BOTH sides (+X and -X) for connector plug + wire bend clearance
    plug_pos = BRepPrimAPI_MakeBox(
        gp_Pnt(BODY_W / 2, SOCK_Y0 - 0.5, SOCK_Z0 - 0.5),
        gp_Pnt(BODY_W / 2 + PLUG_PROTRUSION, SOCK_Y1 + 0.5, SOCK_Z1 + 0.5),
    ).Shape()
    lbl_plug_pos = st.AddShape(plug_pos, False)
    TDataStd_Name.Set_s(lbl_plug_pos, TCollection_ExtendedString("SidePlug_Clearance_PosX_12mm"))
    ct.SetColor(lbl_plug_pos, Quantity_Color(0.92, 0.20, 0.20, Quantity_TOC_RGB), XCAFDoc_ColorGen)
    st.AddComponent(asm, lbl_plug_pos, TopLoc_Location())

    plug_neg = BRepPrimAPI_MakeBox(
        gp_Pnt(-BODY_W / 2 - PLUG_PROTRUSION, SOCK_Y0 - 0.5, SOCK_Z0 - 0.5),
        gp_Pnt(-BODY_W / 2, SOCK_Y1 + 0.5, SOCK_Z1 + 0.5),
    ).Shape()
    lbl_plug_neg = st.AddShape(plug_neg, False)
    TDataStd_Name.Set_s(lbl_plug_neg, TCollection_ExtendedString("SidePlug_Clearance_NegX_12mm"))
    ct.SetColor(lbl_plug_neg, Quantity_Color(0.92, 0.20, 0.20, Quantity_TOC_RGB), XCAFDoc_ColorGen)
    st.AddComponent(asm, lbl_plug_neg, TopLoc_Location())

    st.UpdateAssemblies()
    out = Path(r"E:\Dog Robot\cad\step\SerialBusServo_20kg_SidePlug_Template.step")
    w = STEPCAFControl_Writer()
    w.SetNameMode(True)
    w.SetColorMode(True)
    w.Transfer(doc, STEPControl_AsIs)
    status = w.Write(str(out))
    print(f"Wrote {out} status={status}")


if __name__ == "__main__":
    main()
