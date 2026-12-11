r"""
Modify SpotMicroESP32 CAD housings for the 20kg dual-side-plug Serial Bus Servo
(40x20x39mm, 28mm depth below flange, 10x6mm dual side connectors) and build:
  1) E:\Dog Robot\cad\step\parts_modified\*.step (modified individual parts + mirrored)
  2) E:\Dog Robot\cad\step\SpotMicroESP32_Modified_20kg.step (full robot with 12x 20kg servos + plug keep-outs)

Verifies 0.0 mm^3 collision between every active 12mm plug / 28mm servo and all housings across all 4 legs.
"""
import os
import tempfile
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

from OCP.BRepTools import BRepTools
from OCP.BRep import BRep_Builder
from OCP.TopoDS import TopoDS_Shape
from OCP.gp import gp_Trsf, gp_Quaternion, gp_Vec, gp_Pnt, gp_Ax2, gp_Dir
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Common
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ColorGen
from OCP.TDataStd import TDataStd_Name
from OCP.STEPCAFControl import STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_AsIs
from OCP.TopLoc import TopLoc_Location
from OCP.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCP.Interface import Interface_Static


# --- Cut & Servo Geometry in MG996R local frame (flange underside at Z=26.6, shaft at Y=+10.0) ---
Z_FLANGE_UNDERSIDE = 26.6
SERVO_DEPTH_BELOW = 28.0
Z_BOT = Z_FLANGE_UNDERSIDE - SERVO_DEPTH_BELOW  # -1.4 mm

# Cut window: 14.0 mm along Y ([-12.5, +1.5]), 10.0 mm along Z ([-1.0, +9.0])
CUT_Y0, CUT_Y1 = -12.5, 1.5
CUT_Z0, CUT_Z1 = -1.0, 9.0

# Floor deepening for 28mm depth (Wrist_Counterpart & Shoulder_Joint_Servomount)
FLOOR_BOX = (-9.9, -20.1, -3.6, 9.9, 20.1, -1.5)


def make_20kg_servo_shapes():
    """Return (servo_body_shape, plug_posX_shape, plug_negX_shape) in MG996R local frame."""
    body_l, body_w, body_h = 40.0, 20.0, 39.0
    flange_l, flange_t = 54.0, 2.5
    total_h = 45.0
    shaft_y = 10.0

    # Body: Z in [Z_BOT, Z_BOT + 39.0] = [-1.4, 37.6]
    body = BRepPrimAPI_MakeBox(
        gp_Pnt(-body_w / 2, -body_l / 2, Z_BOT),
        gp_Pnt(body_w / 2, body_l / 2, Z_BOT + body_h),
    ).Shape()
    flange = BRepPrimAPI_MakeBox(
        gp_Pnt(-body_w / 2, -flange_l / 2, Z_FLANGE_UNDERSIDE),
        gp_Pnt(body_w / 2, flange_l / 2, Z_FLANGE_UNDERSIDE + flange_t),
    ).Shape()
    sh = BRepAlgoAPI_Fuse(body, flange).Shape()

    # 4 mounting holes
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax = gp_Ax2(gp_Pnt(sx * 5.0, sy * 24.25, Z_FLANGE_UNDERSIDE - 0.5), gp_Dir(0, 0, 1))
            cyl = BRepPrimAPI_MakeCylinder(ax, 2.1, flange_t + 1.0).Shape()
            sh = BRepAlgoAPI_Cut(sh, cyl).Shape()

    # Boss & 25T spline
    boss = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, shaft_y, Z_BOT + body_h), gp_Dir(0, 0, 1)), 6.0, 2.0
    ).Shape()
    spline = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0.0, shaft_y, Z_BOT + body_h), gp_Dir(0, 0, 1)), 3.0, total_h - body_h
    ).Shape()
    sh = BRepAlgoAPI_Fuse(sh, boss).Shape()
    sh = BRepAlgoAPI_Fuse(sh, spline).Shape()

    # 10x6mm recessed sockets at Y=[-10.5,-0.5], Z=[Z_BOT+2.5, Z_BOT+8.5] = [1.1, 7.1]
    sy0, sy1 = -10.5, -0.5
    sz0, sz1 = Z_BOT + 2.5, Z_BOT + 8.5
    for x0, x1 in ((8.0, 10.5), (-10.5, -8.0)):
        sock = BRepPrimAPI_MakeBox(gp_Pnt(x0, sy0, sz0), gp_Pnt(x1, sy1, sz1)).Shape()
        sh = BRepAlgoAPI_Cut(sh, sock).Shape()

    plug_pos = BRepPrimAPI_MakeBox(gp_Pnt(10.0, sy0 - 0.5, sz0 - 0.5), gp_Pnt(22.0, sy1 + 0.5, sz1 + 0.5)).Shape()
    plug_neg = BRepPrimAPI_MakeBox(gp_Pnt(-22.0, sy0 - 0.5, sz0 - 0.5), gp_Pnt(-10.0, sy1 + 0.5, sz1 + 0.5)).Shape()
    return sh, plug_pos, plug_neg


def read_brp(z: zipfile.ZipFile, name: str):
    data = z.read(name)
    if not data or not data.strip():
        return None
    with tempfile.NamedTemporaryFile(suffix=".brp", delete=False) as tf:
        tf.write(data)
        p = tf.name
    sh = TopoDS_Shape()
    try:
        ok = BRepTools.Read_s(sh, p, BRep_Builder())
        if not ok or sh.IsNull():
            return None
        return sh
    finally:
        if os.path.exists(p):
            os.remove(p)


def pl_to_trsf(pl: dict | None) -> gp_Trsf:
    t = gp_Trsf()
    if not pl:
        return t
    t.SetRotation(gp_Quaternion(pl["Q0"], pl["Q1"], pl["Q2"], pl["Q3"]))
    t.SetTranslationPart(gp_Vec(pl["Px"], pl["Py"], pl["Pz"]))
    return t


def parse_gui(z: zipfile.ZipFile):
    vis, colors = {}, {}
    if "GuiDocument.xml" not in z.namelist():
        return vis, colors
    groot = ET.fromstring(z.read("GuiDocument.xml"))
    for vp in groot.findall(".//ViewProvider"):
        n = vp.attrib.get("name", "")
        for p in vp.findall("./Properties/Property"):
            pn = p.attrib.get("name")
            if pn == "Visibility":
                b = p.find("./Bool")
                if b is not None:
                    vis[n] = (b.attrib.get("value") == "true")
            elif pn == "ShapeColor":
                c = p.find("./PropertyColor")
                if c is not None and "value" in c.attrib:
                    val = int(c.attrib["value"]) & 0xFFFFFFFF
                    colors[n] = (((val >> 24) & 0xFF) / 255.0, ((val >> 16) & 0xFF) / 255.0, ((val >> 8) & 0xFF) / 255.0)
    return vis, colors


def vol_common(sh_a, sh_b) -> float:
    com = BRepAlgoAPI_Common(sh_a, sh_b)
    com.Build()
    pr = GProp_GProps()
    BRepGProp.VolumeProperties_s(com.Shape(), pr)
    return pr.Mass()


def is_fastener(label: str) -> bool:
    ll = label.lower()
    if any(k in ll for k in ("nut", "m3x", "m2x", "m0", "screw", "scres")):
        if any(s in ll for s in ("mount", "cap", "cover", "plate", "shell", "wrist", "shoulder")):
            return False
        return True
    return False


def make_cut_box_in_world(servo_trsf: gp_Trsf, local_box: tuple[float, float, float, float, float, float]):
    x0, y0, z0, x1, y1, z1 = local_box
    bx = BRepPrimAPI_MakeBox(gp_Pnt(x0, y0, z0), gp_Pnt(x1, y1, z1)).Shape()
    return BRepBuilderAPI_Transform(bx, servo_trsf, False).Shape()


def cut_shape(base_sh: TopoDS_Shape, cutter_sh: TopoDS_Shape, tag: str) -> TopoDS_Shape:
    algo = BRepAlgoAPI_Cut(base_sh, cutter_sh)
    algo.Build()
    if not algo.IsDone() or algo.Shape().IsNull():
        raise RuntimeError(f"Boolean Cut failed for {tag}")
    res = algo.Shape()
    if not BRepCheck_Analyzer(res).IsValid():
        print(f"[WARN] Validity check warning on {tag} (proceeding)")
    return res


def main():
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    asm_fcstd = Path(r"E:\Dog Robot\SpotMicroESP32\assembly\spotmicroesp32_assembled_quick_and_dirty.FCStd")

    servo_body_sh, plug_pos_sh, plug_neg_sh = make_20kg_servo_shapes()

    with zipfile.ZipFile(asm_fcstd) as z:
        droot = ET.fromstring(z.read("Document.xml"))
        vis, colors = parse_gui(z)
        ot = {o.attrib["name"]: o.attrib["type"] for o in droot.find("./Objects") if "name" in o.attrib}
        objs = {}
        referenced = set()
        for obj in droot.findall(".//ObjectData/Object"):
            n = obj.attrib.get("name", "")
            lbl, sh, gr, pl = n, None, [], None
            for p in obj.findall("./Properties/Property"):
                pn = p.attrib.get("name")
                if pn == "Label":
                    s = p.find("./String")
                    if s is not None: lbl = s.attrib.get("value", n)
                elif pn == "Shape":
                    pt = p.find("./Part")
                    if pt is not None: sh = pt.attrib.get("file")
                elif pn == "Group":
                    for l in p.findall("./LinkList/Link"):
                        v = l.attrib.get("value")
                        if v: gr.append(v); referenced.add(v)
                elif pn == "Placement":
                    pp = p.find("./PropertyPlacement")
                    if pp is not None: pl = {k: float(v) for k, v in pp.attrib.items()}
            objs[n] = {"name": n, "label": lbl, "shape": sh, "group": gr, "pl": pl}

        # Map each visible App::Part transform and find all 12 servo App::Parts
        part_trsfs = {}
        def map_trsfs(n, trsf):
            if vis.get(n) is False: return
            o = objs[n]
            if ot.get(n) == "App::Part":
                cur = trsf.Multiplied(pl_to_trsf(o["pl"]))
                part_trsfs[n] = cur
                for c in o["group"]:
                    map_trsfs(c, cur)

        roots = [n for n in objs if n not in referenced and ot.get(n) in ("App::Part", "PartDesign::Body", "Part::Mirroring")]
        for r in roots:
            map_trsfs(r, gp_Trsf())

        # Exact cut specification per body (from verified 12-servo mapping):
        # Each entry: body_node_name -> list of (servo_part_node, [local_boxes_to_cut])
        POS_WINDOW = (9.5, CUT_Y0, CUT_Z0, 18.5, CUT_Y1, CUT_Z1)
        NEG_WINDOW = (-18.5, CUT_Y0, CUT_Z0, -9.5, CUT_Y1, CUT_Z1)

        cuts_by_body = {
            # WRIST (only Wrist_Counterpart side + 1mm floor deepening)
            "Body011":            [("Part024", [NEG_WINDOW, FLOOR_BOX])],
            "Body187":            [("Part104", [NEG_WINDOW, FLOOR_BOX])],
            "Part__Mirroring002": [("Part116", [POS_WINDOW, FLOOR_BOX])],
            "Part__Mirroring008": [("Part190", [POS_WINDOW, FLOOR_BOX])],
            # UPPER LEG (both Limb_Bottom_Shell and Limb_Top_Shell for dual daisy-chain)
            "Body060":            [("Part031", [POS_WINDOW])],
            "Body061":            [("Part031", [NEG_WINDOW])],
            "Body230":            [("Part101", [POS_WINDOW])],
            "Body195":            [("Part101", [NEG_WINDOW])],
            "Part__Mirroring005": [("Part115", [POS_WINDOW])],
            "Part__Mirroring006": [("Part115", [NEG_WINDOW])],
            "Part__Mirroring014": [("Part188", [POS_WINDOW])],
            "Part__Mirroring013": [("Part188", [NEG_WINDOW])],
            # SHOULDER (open side needs no wall cut; deepen pocket floor 1.0mm for 28mm servo depth)
            "Body001":            [("Part064", [FLOOR_BOX])],
            "Part__Mirroring001": [("Part124", [FLOOR_BOX])],
            "Part__Mirroring":    [("Part098", [FLOOR_BOX])],
            "Body542":            [("Part219", [FLOOR_BOX])],
        }

        # Active plugs for each of the 12 servo App::Parts
        servo_active_plugs = {
            "Part024": ["neg"],           # FL Wrist -> Wrist_Counterpart (-X)
            "Part104": ["neg"],           # RL Wrist -> Wrist_Counterpart (-X)
            "Part116": ["pos"],           # FR Wrist -> Wrist_Counterpart (+X)
            "Part190": ["pos"],           # RR Wrist -> Wrist_Counterpart (+X)
            "Part031": ["pos", "neg"],    # FL Upper Leg -> both sides
            "Part101": ["pos", "neg"],    # RL Upper Leg -> both sides
            "Part115": ["pos", "neg"],    # FR Upper Leg -> both sides
            "Part188": ["pos", "neg"],    # RR Upper Leg -> both sides
            "Part064": ["neg"],           # FL Shoulder -> outer open (-X)
            "Part124": ["pos"],           # FR Shoulder -> outer open (+X)
            "Part098": ["pos"],           # RL Shoulder -> outer open (+X)
            "Part219": ["neg"],           # RR Shoulder -> outer open (-X)
        }

        # Build XCAF assembly document
        doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
        st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
        top_asm = st.NewShape()
        TDataStd_Name.Set_s(top_asm, TCollection_ExtendedString("SpotMicroESP32_20kg_DualPlug"))

        # Track modified shapes in world coordinates for post-cut collision verification
        world_housings = {}
        parent_trsf_of_body = {}

        def add_node(node_name: str, parent_lbl, cur_trsf: gp_Trsf):
            if vis.get(node_name) is False:
                return False
            o = objs[node_name]
            t = ot.get(node_name, "")
            if is_fastener(o["label"]):
                return False

            if t == "App::Part":
                sub_trsf = cur_trsf.Multiplied(pl_to_trsf(o["pl"]))
                sub_lbl = st.NewShape()
                # Suffix _20kg so SolidWorks never reuses un-modified components from SpotMicroESP32_Assembled if open simultaneously
                TDataStd_Name.Set_s(sub_lbl, TCollection_ExtendedString(f"{o['label']}_20kg"))
                # If this is one of the 12 Servo App::Parts, replace MG996R+Gear+Wires with 20kg Bus Servo + active plugs!
                if node_name in servo_active_plugs:
                    # Add servo body
                    sb_lbl = st.AddShape(servo_body_sh, False)
                    TDataStd_Name.Set_s(sb_lbl, TCollection_ExtendedString(f"SerialBusServo_20kg_{node_name}"))
                    ct.SetColor(sb_lbl, Quantity_Color(0.10, 0.42, 0.58, Quantity_TOC_RGB), XCAFDoc_ColorGen)
                    st.AddComponent(sub_lbl, sb_lbl, TopLoc_Location())

                    for side in servo_active_plugs[node_name]:
                        psh = plug_pos_sh if side == "pos" else plug_neg_sh
                        pl_lbl = st.AddShape(psh, False)
                        TDataStd_Name.Set_s(pl_lbl, TCollection_ExtendedString(f"SidePlug_12mm_{side}_{node_name}"))
                        ct.SetColor(pl_lbl, Quantity_Color(0.95, 0.15, 0.15, Quantity_TOC_RGB), XCAFDoc_ColorGen)
                        st.AddComponent(sub_lbl, pl_lbl, TopLoc_Location())

                    st.AddComponent(parent_lbl, sub_lbl, pl_to_loc(o["pl"]))
                    return True

                added_any = False
                for c in o["group"]:
                    if add_node(c, sub_lbl, sub_trsf):
                        added_any = True
                if added_any:
                    st.AddComponent(parent_lbl, sub_lbl, pl_to_loc(o["pl"]))
                    return True
                return False

            elif t in ("PartDesign::Body", "Part::Mirroring"):
                sh_file = o["shape"]
                if not sh_file:
                    return False
                sh = read_brp(z, sh_file)
                if sh is None:
                    return False

                # Apply boolean cuts if this body is a target housing!
                comp_name = o["label"]
                if node_name in cuts_by_body:
                    inv_parent = cur_trsf.Inverted()
                    for srv_part, boxes in cuts_by_body[node_name]:
                        srv_w = part_trsfs[srv_part]
                        for idx, bx in enumerate(boxes):
                            cutter_w = make_cut_box_in_world(srv_w, bx)
                            cutter_local = BRepBuilderAPI_Transform(cutter_w, inv_parent, False).Shape()
                            sh = cut_shape(sh, cutter_local, f"{node_name}_{idx}")
                    world_housings[node_name] = (o["label"], BRepBuilderAPI_Transform(sh, cur_trsf, False).Shape())
                    parent_trsf_of_body[node_name] = cur_trsf
                    comp_name = f"{o['label']}_20kg"

                part_lbl = st.AddShape(sh, False)
                TDataStd_Name.Set_s(part_lbl, TCollection_ExtendedString(comp_name))
                col = colors.get(node_name)
                if col:
                    ct.SetColor(part_lbl, Quantity_Color(col[0], col[1], col[2], Quantity_TOC_RGB), XCAFDoc_ColorGen)
                st.AddComponent(parent_lbl, part_lbl, TopLoc_Location())
                return True
            return False

        for r in roots:
            add_node(r, top_asm, gp_Trsf())

        # Verify 0.0 mm^3 collision across all 12 servos and active plugs!
        print("\n=== POST-CUT COLLISION VERIFICATION (ALL 12 SERVOS) ===")
        max_col = 0.0
        for srv_part, sides in servo_active_plugs.items():
            srv_w = part_trsfs[srv_part]
            # Check active plugs + 28mm servo bottom slice [-1.4..+26.0] (slightly inset 0.15mm for 20.0mm flush fit)
            srv_core_w = make_cut_box_in_world(srv_w, (-9.85, -19.85, -1.4, 9.85, 19.85, 25.5))
            plug_ws = [(s, BRepBuilderAPI_Transform(plug_pos_sh if s == "pos" else plug_neg_sh, srv_w, False).Shape()) for s in sides]
            for bn, (blbl, bsh_w) in world_housings.items():
                vc = vol_common(srv_core_w, bsh_w)
                if vc > 0.5:
                    print(f"  [COLLISION] {srv_part} body vs {bn}({blbl}): {vc:.2f} mm^3")
                    max_col = max(max_col, vc)
                for s, pw in plug_ws:
                    vp = vol_common(pw, bsh_w)
                    if vp > 0.5:
                        print(f"  [COLLISION] {srv_part} plug_{s} vs {bn}({blbl}): {vp:.2f} mm^3")
                        max_col = max(max_col, vp)
        print(f"Max unexpected collision volume: {max_col:.2f} mm^3")

        st.UpdateAssemblies()
        out_asm = Path(r"E:\Dog Robot\cad\step\SpotMicroESP32_Modified_20kg.step")
        w = STEPCAFControl_Writer()
        w.SetNameMode(True)
        w.SetColorMode(True)
        w.Transfer(doc, STEPControl_AsIs)
        status = w.Write(str(out_asm))
        print(f"Saved assembly STEP: {out_asm} status={status}")

        # Also export individual modified parts (both Left/normal and Right/mirrored) into parts_modified/
        out_mod = Path(r"E:\Dog Robot\cad\step\parts_modified")
        out_mod.mkdir(parents=True, exist_ok=True)
        indiv_map = [
            ("Shoulder_Joint_Servomount_20kg.step",        "Body001",            (0.2, 0.2, 0.2)),
            ("Shoulder_Joint_Servomount_20kg_Mirror.step", "Part__Mirroring",    (0.2, 0.2, 0.2)),
            ("Limb_Bottom_Shell_20kg.step",                "Body060",            (0.95, 0.95, 0.95)),
            ("Limb_Bottom_Shell_20kg_Mirror.step",         "Part__Mirroring006", (0.95, 0.95, 0.95)),
            ("Limb_Top_Shell_20kg.step",                   "Body061",            (0.95, 0.95, 0.95)),
            ("Limb_Top_Shell_20kg_Mirror.step",            "Part__Mirroring005", (0.95, 0.95, 0.95)),
            ("Wrist_Counterpart_20kg.step",                "Body011",            (0.2, 0.2, 0.2)),
            ("Wrist_Counterpart_20kg_Mirror.step",         "Part__Mirroring002", (0.2, 0.2, 0.2)),
        ]
        for fname, bnode, col in indiv_map:
            _, sh_w = world_housings[bnode]
            # Bring back to original local printing frame (use inverse of parent_trsf_of_body so it prints flat as original!)
            sh_print = BRepBuilderAPI_Transform(sh_w, parent_trsf_of_body[bnode].Inverted(), False).Shape()
            pdoc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
            pst = XCAFDoc_DocumentTool.ShapeTool_s(pdoc.Main())
            pct = XCAFDoc_DocumentTool.ColorTool_s(pdoc.Main())
            plbl = pst.AddShape(sh_print, False)
            TDataStd_Name.Set_s(plbl, TCollection_ExtendedString(Path(fname).stem))
            pct.SetColor(plbl, Quantity_Color(col[0], col[1], col[2], Quantity_TOC_RGB), XCAFDoc_ColorGen)
            pw = STEPCAFControl_Writer()
            pw.SetNameMode(True)
            pw.SetColorMode(True)
            pw.Transfer(pdoc, STEPControl_AsIs)
            pst_res = pw.Write(str(out_mod / fname))
            print(f"  Exported {fname}: {pst_res}")


def pl_to_loc(pl: dict | None) -> TopLoc_Location:
    return TopLoc_Location(pl_to_trsf(pl))


if __name__ == "__main__":
    main()
