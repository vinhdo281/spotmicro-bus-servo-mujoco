"""
Export the modified 20kg dual-side-plug SpotMicroESP32 CAD assembly
(E:/Dog Robot/cad/step/SpotMicroESP32_Modified_20kg.step) into:
  - Binary STL visual meshes in E:/Dog Robot/sim/meshes/ (scaled to meters)
  - Standard URDF with <mujoco> compiler tag: E:/Dog Robot/sim/spotmicro_esp32.urdf
  - Native MuJoCo MJCF with calibrated 20kg actuators, primitive collisions,
    IMU/joint sensors, and standing keyframe: E:/Dog Robot/sim/spotmicro_esp32_mujoco.xml

Coordinate convention (right-handed ROS / MuJoCo standard):
  +X forward, +Y left, +Z up.
  base_link origin = chassis geometric center (-108.0, -100.0, 204.0) mm in CAD.
  Each leg link origin = its parent joint rotation center.
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.collections import Sequence_TDF_Label
from OCP.gp import gp_Pnt, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.TopoDS import TopoDS_Compound, TopoDS_Shape
from OCP.BRep import BRep_Builder
from OCP.XCAFDoc import XCAFDoc_DocumentTool

STEP_PATH = r"E:\Dog Robot\cad\step\SpotMicroESP32_Modified_20kg.step"
OUT_DIR = r"E:\Dog Robot\sim"
MESH_DIR = os.path.join(OUT_DIR, "meshes")

# World CAD (mm) origin of base_link: chassis center
BASE_CAD_ORIGIN_MM = (-108.0, -100.0, 204.0)

# Exact 12 servo spline joint centers in world CAD (mm) extracted from gear bodies
JOINT_CENTERS_CAD_MM: Dict[str, Tuple[float, float, float]] = {
    "fl_shoulder_joint": (19.87, -60.85, 210.39),
    "fl_hip_joint": (-4.94, -34.20, 200.37),
    "fl_knee_joint": (-82.53, -25.20, 120.97),
    "fr_shoulder_joint": (20.27, -138.95, 210.34),
    "fr_hip_joint": (-5.04, -166.00, 200.17),
    "fr_knee_joint": (-82.63, -175.25, 120.77),
    "rl_shoulder_joint": (-235.97, -61.35, 210.54),
    "rl_hip_joint": (-210.94, -34.20, 200.37),
    "rl_knee_joint": (-288.53, -25.20, 120.97),
    "rr_shoulder_joint": (-235.72, -138.95, 210.39),
    "rr_hip_joint": (-210.79, -165.95, 200.37),
    "rr_knee_joint": (-288.38, -175.00, 120.97),
}

LINK_TO_ORIGIN_MM: Dict[str, Tuple[float, float, float]] = {
    "base_link": BASE_CAD_ORIGIN_MM,
    "fl_shoulder": JOINT_CENTERS_CAD_MM["fl_shoulder_joint"],
    "fl_upper_leg": JOINT_CENTERS_CAD_MM["fl_hip_joint"],
    "fl_lower_leg": JOINT_CENTERS_CAD_MM["fl_knee_joint"],
    "fr_shoulder": JOINT_CENTERS_CAD_MM["fr_shoulder_joint"],
    "fr_upper_leg": JOINT_CENTERS_CAD_MM["fr_hip_joint"],
    "fr_lower_leg": JOINT_CENTERS_CAD_MM["fr_knee_joint"],
    "rl_shoulder": JOINT_CENTERS_CAD_MM["rl_shoulder_joint"],
    "rl_upper_leg": JOINT_CENTERS_CAD_MM["rl_hip_joint"],
    "rl_lower_leg": JOINT_CENTERS_CAD_MM["rl_knee_joint"],
    "rr_shoulder": JOINT_CENTERS_CAD_MM["rr_shoulder_joint"],
    "rr_upper_leg": JOINT_CENTERS_CAD_MM["rr_hip_joint"],
    "rr_lower_leg": JOINT_CENTERS_CAD_MM["rr_knee_joint"],
}

# Material / component mass parameters (SI: kg, kg/m^3)
SERVO_20KG_MASS_KG = 0.060       # Single-axis Serial Bus Servo 20KG half-metal (~60 g)
STEEL_BEARING_DENSITY = 7850.0   # 625ZZ bearings
PCB_SENSOR_DENSITY = 1600.0      # FR4 + TFT/camera/sonar modules
# Effective density for 3D-printed PLA/PETG shells (~35-45% infill + perimeters + M3/M2 hardware)
# SpotMicroESP32 README reports ~996 g printed filament across 1,140+ cm^3 solid CAD volume + hardware.
PLA_EFFECTIVE_DENSITY = 880.0

# Internal battery + ESP32 controller + ZLink adapter + wiring inside base_link (not in CAD)
# CoM near Circuitboard Mount center: CAD (-108, -100, 204) -> base_link local (0.0, 0.0, 0.0)
LIPO_AND_ESP32_MASS_KG = 0.300   # ~220 g 2S LiPo + ~80 g ESP32/ZLink/DC-DC/wiring
LIPO_AND_ESP32_BOX_M = (0.130, 0.082, 0.032)  # X, Y, Z dimensions (m)


@dataclass
class LeafSolid:
    link: str
    path: str
    name: str
    visual_group: str  # "accent" (yellow Spot shells) or "dark" (servos/frame/feet/electronics)
    shape_world_mm: TopoDS_Shape
    mass_kg: float
    bbox_mm: Tuple[float, float, float, float, float, float]


def get_name(lbl: TDF_Label) -> str:
    att = TDataStd_Name()
    if lbl.FindAttribute(TDataStd_Name.GetID_s(), att):
        return att.Get().ToExtString()
    return ""


def classify_link(path: str, name: str) -> Optional[str]:
    pl = path.lower()
    nl = name.lower()
    if "sideplug_" in nl:
        return None  # Exclude red cable-plug clearance blocks
    for leg_key, leg_name in [
        ("fl leg_20kg", "fl"),
        ("fr leg_20kg", "fr"),
        ("rl leg_20kg", "rl"),
        ("rr leg_20kg", "rr"),
    ]:
        if leg_key in pl:
            if "lower leg" in pl:
                return f"{leg_name}_lower_leg"
            if "upper leg" in pl:
                return f"{leg_name}_upper_leg"
            if "shoulder joint" in pl or "part159_20kg" in pl:
                return f"{leg_name}_shoulder"
    return "base_link"


def classify_visual_and_mass(path: str, name: str, vol_mm3: float) -> Tuple[str, float]:
    nl = name.lower()
    pl = path.lower()
    vol_m3 = vol_mm3 * 1e-9

    # 12x 20kg Serial Bus Servos
    if "serialbusservo_20kg" in nl:
        return "dark", SERVO_20KG_MASS_KG

    # Steel 625ZZ bearings (`Body*` inside `Ball Bearing*` folders only, not plastic counterparts)
    parts = path.split("/")
    parent_folder = parts[-2].lower() if len(parts) >= 2 else ""
    if parent_folder.startswith("ball bearing") and nl.startswith("body"):
        return "dark", vol_m3 * STEEL_BEARING_DENSITY

    # Electronics / sensors
    if any(k in nl for k in ("pcb", "tft", "hc-sr04", "kamera", "led 5mm", "push button")):
        return "dark", vol_m3 * PCB_SENSOR_DENSITY

    # Dark structural / mechanical parts (chassis frame, inner/outer shoulders, servos horns, foot tips, dampeners)
    if any(
        k in nl
        for k in (
            "foot_tip",
            "rubber dampener",
            "futuba",
            "chassis_side",
            "circuitboard mount",
            "inner_shoulder",
            "outer_shoulder",
            "bottom_shoulder",
            "top_shoulder",
            "shoulder_joint_servomount",
            "shoulder_joint_ball_bearing_pin",
            "cameramount",
            "sensormount",
        )
    ):
        return "dark", vol_m3 * PLA_EFFECTIVE_DENSITY

    # Outer shell / leg covers / wrist / top-bottom-front-rear body covers -> Spot yellow accent
    return "accent", vol_m3 * PLA_EFFECTIVE_DENSITY


def compute_shape_inertia_m(shape_local_m: TopoDS_Shape, mass_kg: float):
    pr = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape_local_m, pr)
    vol_m3 = pr.Mass()
    c = pr.CentreOfMass()
    com = (c.X(), c.Y(), c.Z())
    if vol_m3 <= 0 or mass_kg <= 0:
        return 0.0, com, [[0.0] * 3 for _ in range(3)]
    scale = mass_kg / vol_m3
    mat = pr.MatrixOfInertia()
    I = [[mat.Value(i, j) * scale for j in range(1, 4)] for i in range(1, 4)]
    return mass_kg, com, I


def combine_inertias(items: List[Tuple[float, Tuple[float, float, float], List[List[float]]]]):
    tot_m = sum(m for m, _, _ in items)
    if tot_m <= 0:
        return 1e-4, (0.0, 0.0, 0.0), [[1e-6, 0.0, 0.0], [0.0, 1e-6, 0.0], [0.0, 0.0, 1e-6]]
    cx = sum(m * c[0] for m, c, _ in items) / tot_m
    cy = sum(m * c[1] for m, c, _ in items) / tot_m
    cz = sum(m * c[2] for m, c, _ in items) / tot_m
    I = [[0.0] * 3 for _ in range(3)]
    for m, c, Ii in items:
        dx, dy, dz = c[0] - cx, c[1] - cy, c[2] - cz
        d2 = dx * dx + dy * dy + dz * dz
        d = (dx, dy, dz)
        for r in range(3):
            for col in range(3):
                steiner = m * ((d2 if r == col else 0.0) - d[r] * d[col])
                I[r][col] += Ii[r][col] + steiner
    return tot_m, (cx, cy, cz), I


def box_inertia(mass: float, dims: Tuple[float, float, float]) -> List[List[float]]:
    lx, ly, lz = dims
    ixx = mass * (ly * ly + lz * lz) / 12.0
    iyy = mass * (lx * lx + lz * lz) / 12.0
    izz = mass * (lx * lx + ly * ly) / 12.0
    return [[ixx, 0.0, 0.0], [0.0, iyy, 0.0], [0.0, 0.0, izz]]


def transform_to_link_meters(shape_world_mm: TopoDS_Shape, origin_mm: Tuple[float, float, float]) -> TopoDS_Shape:
    t_shift = gp_Trsf()
    t_shift.SetTranslation(gp_Vec(-origin_mm[0], -origin_mm[1], -origin_mm[2]))
    t_scale = gp_Trsf()
    t_scale.SetScale(gp_Pnt(0.0, 0.0, 0.0), 0.001)
    t_final = t_scale.Multiplied(t_shift)
    return BRepBuilderAPI_Transform(shape_world_mm, t_final, False).Shape()


def export_stl(shapes: List[TopoDS_Shape], out_path: str) -> None:
    builder = BRep_Builder()
    comp = TopoDS_Compound()
    builder.MakeCompound(comp)
    for sh in shapes:
        builder.Add(comp, sh)
    BRepMesh_IncrementalMesh(comp, 0.00025, False, 0.45, True)
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    ok = writer.Write(comp, out_path)
    if not ok:
        raise RuntimeError(f"Failed writing STL: {out_path}")


def vec_to_rpy(dx: float, dy: float, dz: float) -> Tuple[float, float, float]:
    """Return RPY Euler angles rotating +Z axis onto (dx, dy, dz)."""
    norm = math.sqrt(dx * dx + dy * dy + dz * dz)
    if norm < 1e-9:
        return (0.0, 0.0, 0.0)
    ux, uy, uz = dx / norm, dy / norm, dz / norm
    # Align +Z to u via rotation axis k = (0,0,1) x u = (-uy, ux, 0)
    yaw = math.atan2(uy, ux)
    xy = math.sqrt(ux * ux + uy * uy)
    pitch = math.atan2(xy, uz)
    return (0.0, pitch, yaw)


def main() -> None:
    os.makedirs(MESH_DIR, exist_ok=True)
    print(f"Loading STEP assembly: {STEP_PATH}")
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.SetColorMode(False)
    status = reader.ReadFile(STEP_PATH)
    if int(status) != 1:
        raise RuntimeError(f"STEP read failed with status {status}")
    reader.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots = Sequence_TDF_Label()
    st.GetFreeShapes(roots)

    leaves: List[LeafSolid] = []

    def walk(lbl: TDF_Label, trsf: gp_Trsf, path: str) -> None:
        n = get_name(lbl)
        if st.IsReference_s(lbl):
            loc = st.GetLocation_s(lbl).Transformation()
            tgt = TDF_Label()
            if st.GetReferredShape_s(lbl, tgt):
                walk(tgt, trsf.Multiplied(loc), path + "/" + get_name(tgt))
            return
        cs = Sequence_TDF_Label()
        st.GetComponents_s(lbl, cs)
        if len(cs) == 0:
            sh = st.GetShape_s(lbl)
            if sh.IsNull():
                return
            link = classify_link(path, n)
            if link is None:
                return
            sh_w = BRepBuilderAPI_Transform(sh, trsf, False).Shape()
            pr = GProp_GProps()
            BRepGProp.VolumeProperties_s(sh_w, pr)
            vol_mm3 = pr.Mass()
            if vol_mm3 <= 1e-3:
                return
            bb = Bnd_Box()
            BRepBndLib.Add_s(sh_w, bb)
            c0, c1 = bb.CornerMin(), bb.CornerMax()
            vgroup, mass_kg = classify_visual_and_mass(path, n, vol_mm3)
            leaves.append(
                LeafSolid(
                    link=link,
                    path=path,
                    name=n,
                    visual_group=vgroup,
                    shape_world_mm=sh_w,
                    mass_kg=mass_kg,
                    bbox_mm=(c0.X(), c0.Y(), c0.Z(), c1.X(), c1.Y(), c1.Z()),
                )
            )
            return
        for c in cs:
            walk(c, trsf, path)

    root = roots.Value(1)
    walk(root, gp_Trsf(), get_name(root))
    print(f"Collected {len(leaves)} solid parts across 13 rigid links.")

    by_link: Dict[str, List[LeafSolid]] = defaultdict(list)
    for leaf in leaves:
        by_link[leaf.link].append(leaf)

    # Export meshes & calculate exact inertia per link
    link_inertial: Dict[str, Tuple[float, Tuple[float, float, float], List[List[float]]]] = {}
    link_meshes: Dict[str, Dict[str, str]] = {}
    foot_centers_local_m: Dict[str, Tuple[float, float, float]] = {}
    knee_local_m: Dict[str, Tuple[float, float, float]] = {}
    foot_radius_m = 0.0160  # Match CAD Foot_Tip thickness (~32 mm diameter, z=[15.97, 38.46])

    min_foot_z_mm = 1e9
    for leg in ("fl", "fr", "rl", "rr"):
        foot_leaf = [l for l in by_link[f"{leg}_lower_leg"] if "foot_tip" in l.name.lower()][0]
        bb = foot_leaf.bbox_mm
        min_foot_z_mm = min(min_foot_z_mm, bb[2])
        origin = LINK_TO_ORIGIN_MM[f"{leg}_lower_leg"]
        # Foot sphere center in lower_leg local frame (in meters): bottom at exact CAD foot bottom + radius
        fx_m = (0.5 * (bb[0] + bb[3]) - origin[0]) * 1e-3
        fy_m = (0.5 * (bb[1] + bb[4]) - origin[1]) * 1e-3
        fz_m = (bb[2] - origin[2]) * 1e-3 + foot_radius_m
        foot_centers_local_m[leg] = (fx_m, fy_m, fz_m)

    for leg in ("fl", "fr", "rl", "rr"):
        hip_o = LINK_TO_ORIGIN_MM[f"{leg}_upper_leg"]
        knee_o = LINK_TO_ORIGIN_MM[f"{leg}_lower_leg"]
        knee_local_m[leg] = (
            (knee_o[0] - hip_o[0]) * 1e-3,
            (knee_o[1] - hip_o[1]) * 1e-3,
            (knee_o[2] - hip_o[2]) * 1e-3,
        )

    for link, origin_mm in LINK_TO_ORIGIN_MM.items():
        items = by_link[link]
        inertia_parts = []
        grouped_shapes: Dict[str, List[TopoDS_Shape]] = defaultdict(list)

        for item in items:
            sh_local = transform_to_link_meters(item.shape_world_mm, origin_mm)
            grouped_shapes[item.visual_group].append(sh_local)
            inertia_parts.append(compute_shape_inertia_m(sh_local, item.mass_kg))

        if link == "base_link":
            # Add internal 2S LiPo battery + ESP32 + ZLink + DC-DC + wiring in chassis bay
            inertia_parts.append(
                (LIPO_AND_ESP32_MASS_KG, (0.0, 0.0, 0.0), box_inertia(LIPO_AND_ESP32_MASS_KG, LIPO_AND_ESP32_BOX_M))
            )

        link_inertial[link] = combine_inertias(inertia_parts)
        link_meshes[link] = {}
        for vgroup, shs in grouped_shapes.items():
            fname = f"{link}_{vgroup}.stl"
            fpath = os.path.join(MESH_DIR, fname)
            export_stl(shs, fpath)
            link_meshes[link][vgroup] = fname
            size_kb = os.path.getsize(fpath) / 1024.0
            print(f"  Exported {fname:28s} ({len(shs):2d} parts, {size_kb:6.1f} KB)")

    total_mass = sum(v[0] for v in link_inertial.values())
    print(f"\nTotal calibrated robot mass: {total_mass:.3f} kg")
    for link, (m, com, I) in link_inertial.items():
        print(f"  {link:15s}: mass={m:.4f} kg, com=({com[0]:+.4f},{com[1]:+.4f},{com[2]:+.4f}), diagI=({I[0][0]:.2e},{I[1][1]:.2e},{I[2][2]:.2e})")

    # Relative joint offsets (child_origin - parent_origin) in meters
    def rel_m(parent_link: str, child_link: str) -> Tuple[float, float, float]:
        p = LINK_TO_ORIGIN_MM[parent_link]
        c = LINK_TO_ORIGIN_MM[child_link]
        return ((c[0] - p[0]) * 1e-3, (c[1] - p[1]) * 1e-3, (c[2] - p[2]) * 1e-3)

    # Initial base Z so lowest foot sphere touches floor z = 0
    stand_base_z_m = (BASE_CAD_ORIGIN_MM[2] - min_foot_z_mm) * 1e-3 + 0.0005

    # Joint kinematics definitions: (joint_name, parent, child, axis, range_rad)
    joints = []
    for leg in ("fl", "fr", "rl", "rr"):
        joints.append((f"{leg}_shoulder_joint", "base_link", f"{leg}_shoulder", (1, 0, 0), (-0.52, 0.52)))
        joints.append((f"{leg}_hip_joint", f"{leg}_shoulder", f"{leg}_upper_leg", (0, 1, 0), (-1.57, 1.57)))
        joints.append((f"{leg}_knee_joint", f"{leg}_upper_leg", f"{leg}_lower_leg", (0, 1, 0), (-1.10, 1.57)))

    # 1. Write standard URDF with <mujoco> compiler tag
    urdf_lines = [
        '<?xml version="1.0"?>',
        '<robot name="spotmicro_esp32">',
        '  <!-- MuJoCo URDF compiler settings (also compatible with ROS2 / Isaac Sim) -->',
        '  <mujoco>',
        '    <compiler meshdir="meshes" strippath="true" balanceinertia="true" fusestatic="false" discardvisual="false"/>',
        '  </mujoco>',
        '',
        '  <material name="spot_yellow">',
        '    <color rgba="0.93 0.72 0.14 1.0"/>',
        '  </material>',
        '  <material name="matte_dark">',
        '    <color rgba="0.18 0.19 0.21 1.0"/>',
        '  </material>',
        '',
    ]

    for link in LINK_TO_ORIGIN_MM:
        m, com, I = link_inertial[link]
        urdf_lines.append(f'  <link name="{link}">')
        urdf_lines.append('    <inertial>')
        urdf_lines.append(f'      <origin xyz="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" rpy="0 0 0"/>')
        urdf_lines.append(f'      <mass value="{m:.6f}"/>')
        urdf_lines.append(
            f'      <inertia ixx="{I[0][0]:.8f}" ixy="{I[0][1]:.8f}" ixz="{I[0][2]:.8f}" '
            f'iyy="{I[1][1]:.8f}" iyz="{I[1][2]:.8f}" izz="{I[2][2]:.8f}"/>'
        )
        urdf_lines.append('    </inertial>')
        for vgroup, mat_name in (("accent", "spot_yellow"), ("dark", "matte_dark")):
            if vgroup in link_meshes[link]:
                fname = link_meshes[link][vgroup]
                urdf_lines.append('    <visual>')
                urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
                urdf_lines.append(f'      <geometry><mesh filename="meshes/{fname}"/></geometry>')
                urdf_lines.append(f'      <material name="{mat_name}"/>')
                urdf_lines.append('    </visual>')
        # Clean primitive collision geometries
        if link == "base_link":
            urdf_lines.append('    <collision>')
            urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
            urdf_lines.append('      <geometry><box size="0.300 0.102 0.074"/></geometry>')
            urdf_lines.append('    </collision>')
        elif link.endswith("_shoulder"):
            urdf_lines.append('    <collision>')
            urdf_lines.append('      <origin xyz="0 0 0" rpy="0 0 0"/>')
            urdf_lines.append('      <geometry><box size="0.045 0.036 0.052"/></geometry>')
            urdf_lines.append('    </collision>')
        elif link.endswith("_upper_leg"):
            leg = link[:2]
            kx, ky, kz = knee_local_m[leg]
            mx, my, mz = kx * 0.5, ky * 0.5, kz * 0.5
            length = math.sqrt(kx * kx + ky * ky + kz * kz)
            r, p, y = vec_to_rpy(kx, ky, kz)
            urdf_lines.append('    <collision>')
            urdf_lines.append(f'      <origin xyz="{mx:.5f} {my:.5f} {mz:.5f}" rpy="{r:.5f} {p:.5f} {y:.5f}"/>')
            urdf_lines.append(f'      <geometry><cylinder radius="0.017" length="{length:.5f}"/></geometry>')
            urdf_lines.append('    </collision>')
        elif link.endswith("_lower_leg"):
            leg = link[:2]
            fx, fy, fz = foot_centers_local_m[leg]
            mx, my, mz = fx * 0.5, fy * 0.5, fz * 0.5
            length = math.sqrt(fx * fx + fy * fy + fz * fz)
            r, p, y = vec_to_rpy(fx, fy, fz)
            urdf_lines.append('    <collision>')
            urdf_lines.append(f'      <origin xyz="{mx:.5f} {my:.5f} {mz:.5f}" rpy="{r:.5f} {p:.5f} {y:.5f}"/>')
            urdf_lines.append(f'      <geometry><cylinder radius="0.012" length="{length:.5f}"/></geometry>')
            urdf_lines.append('    </collision>')
            urdf_lines.append('    <collision>')
            urdf_lines.append(f'      <origin xyz="{fx:.5f} {fy:.5f} {fz:.5f}" rpy="0 0 0"/>')
            urdf_lines.append(f'      <geometry><sphere radius="{foot_radius_m:.4f}"/></geometry>')
            urdf_lines.append('    </collision>')
        urdf_lines.append('  </link>')
        urdf_lines.append('')

    for jname, parent, child, axis, (lo, hi) in joints:
        ox, oy, oz = rel_m(parent, child)
        urdf_lines.extend([
            f'  <joint name="{jname}" type="revolute">',
            f'    <parent link="{parent}"/>',
            f'    <child link="{child}"/>',
            f'    <origin xyz="{ox:.6f} {oy:.6f} {oz:.6f}" rpy="0 0 0"/>',
            f'    <axis xyz="{axis[0]} {axis[1]} {axis[2]}"/>',
            f'    <limit lower="{lo:.4f}" upper="{hi:.4f}" effort="1.962" velocity="6.98"/>',
            '    <dynamics damping="0.15" friction="0.03"/>',
            '  </joint>',
            '',
        ])

    urdf_lines.append('</robot>')
    urdf_path = os.path.join(OUT_DIR, "spotmicro_esp32.urdf")
    with open(urdf_path, "w", encoding="utf-8") as f:
        f.write("\n".join(urdf_lines) + "\n")
    print(f"Wrote URDF: {urdf_path}")

    # 2. Write complete native MuJoCo MJCF model
    def body_xml(link: str, indent: int, pos_str: str, joint_xml: Optional[str] = None, children_xml: Optional[List[str]] = None) -> List[str]:
        pad = "  " * indent
        m, com, I = link_inertial[link]
        lines = [f'{pad}<body name="{link}" pos="{pos_str}">']
        if joint_xml:
            lines.append(f'{pad}  {joint_xml}')
        lines.append(
            f'{pad}  <inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" mass="{m:.6f}" '
            f'fullinertia="{I[0][0]:.8f} {I[1][1]:.8f} {I[2][2]:.8f} {I[0][1]:.8f} {I[0][2]:.8f} {I[1][2]:.8f}"/>'
        )
        if link == "base_link":
            lines.append(f'{pad}  <site name="imu_site" pos="0 0 0" size="0.008" rgba="0.1 0.8 0.2 1"/>')
        for vgroup, mat in (("accent", "spot_yellow"), ("dark", "matte_dark")):
            if vgroup in link_meshes[link]:
                lines.append(f'{pad}  <geom class="visual" mesh="{link}_{vgroup}" material="{mat}"/>')
        if link == "base_link":
            lines.append(f'{pad}  <geom name="col_base" class="collision" type="box" pos="0 0 0" size="0.150 0.051 0.037"/>')
        elif link.endswith("_shoulder"):
            lines.append(f'{pad}  <geom name="col_{link}" class="collision" type="box" pos="0 0 0" size="0.0225 0.018 0.026"/>')
        elif link.endswith("_upper_leg"):
            leg = link[:2]
            kx, ky, kz = knee_local_m[leg]
            lines.append(
                f'{pad}  <geom name="col_{link}" class="collision" type="capsule" '
                f'fromto="0 0 0 {kx:.5f} {ky:.5f} {kz:.5f}" size="0.017"/>'
            )
        elif link.endswith("_lower_leg"):
            leg = link[:2]
            fx, fy, fz = foot_centers_local_m[leg]
            lines.append(
                f'{pad}  <geom name="col_{link}" class="collision" type="capsule" '
                f'fromto="0 0 0 {fx:.5f} {fy:.5f} {fz:.5f}" size="0.012"/>'
            )
            lines.append(
                f'{pad}  <geom name="col_{leg}_foot" class="foot" type="sphere" '
                f'pos="{fx:.5f} {fy:.5f} {fz:.5f}" size="{foot_radius_m:.4f}"/>'
            )
        if children_xml:
            lines.extend(children_xml)
        lines.append(f'{pad}</body>')
        return lines

    mjcf_lines = [
        '<mujoco model="spotmicro_esp32_20kg">',
        '  <compiler angle="radian" meshdir="meshes" autolimits="true"/>',
        '  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>',
        '',
        '  <visual>',
        '    <global offwidth="1280" offheight="720"/>',
        '    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>',
        '  </visual>',
        '',
        '  <default>',
        '    <default class="visual">',
        '      <geom type="mesh" contype="0" conaffinity="0" group="1"/>',
        '    </default>',
        '    <default class="collision">',
        '      <geom contype="1" conaffinity="1" group="3" friction="0.6 0.005 0.0001" rgba="0.8 0.2 0.2 0.35"/>',
        '    </default>',
        '    <default class="foot">',
        '      <geom contype="1" conaffinity="1" group="3" friction="1.0 0.01 0.001" solref="0.015 1.0" solimp="0.9 0.95 0.001" rgba="0.2 0.85 0.3 0.5"/>',
        '    </default>',
        '    <default class="servo_20kg">',
        '      <joint armature="0.004" damping="0.15" frictionloss="0.03" limited="true"/>',
        '      <!-- Single-axis Serial Bus Servo 20KG: stall torque 20 kg*cm = 1.962 N*m -->',
        '      <position kp="22.0" kv="0.8" forcerange="-1.962 1.962" inheritrange="1"/>',
        '    </default>',
        '  </default>',
        '',
        '  <asset>',
        '    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1=".18 .20 .24" rgb2=".26 .29 .34"/>',
        '    <material name="grid" texture="grid" texrepeat="20 20" texuniform="true" reflectance="0.15"/>',
        '    <material name="spot_yellow" rgba="0.93 0.72 0.14 1.0" specular="0.35" shininess="0.4"/>',
        '    <material name="matte_dark" rgba="0.18 0.19 0.21 1.0" specular="0.25" shininess="0.3"/>',
    ]

    for link in LINK_TO_ORIGIN_MM:
        for vgroup, fname in link_meshes[link].items():
            mjcf_lines.append(f'    <mesh name="{link}_{vgroup}" file="{fname}"/>')

    mjcf_lines.extend([
        '  </asset>',
        '',
        '  <worldbody>',
        '    <light name="top_light" pos="0 0 2.5" dir="0 0 -1" directional="true"/>',
        '    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="1" condim="3" friction="1.0 0.01 0.001"/>',
    ])

    leg_trees: List[str] = []
    for leg in ("fl", "fr", "rl", "rr"):
        o_sh = rel_m("base_link", f"{leg}_shoulder")
        o_hip = rel_m(f"{leg}_shoulder", f"{leg}_upper_leg")
        o_knee = rel_m(f"{leg}_upper_leg", f"{leg}_lower_leg")

        lower_xml = body_xml(
            f"{leg}_lower_leg", 5,
            f"{o_knee[0]:.6f} {o_knee[1]:.6f} {o_knee[2]:.6f}",
            f'<joint name="{leg}_knee_joint" class="servo_20kg" axis="0 1 0" range="-1.10 1.57"/>',
        )
        upper_xml = body_xml(
            f"{leg}_upper_leg", 4,
            f"{o_hip[0]:.6f} {o_hip[1]:.6f} {o_hip[2]:.6f}",
            f'<joint name="{leg}_hip_joint" class="servo_20kg" axis="0 1 0" range="-1.57 1.57"/>',
            lower_xml,
        )
        sh_xml = body_xml(
            f"{leg}_shoulder", 3,
            f"{o_sh[0]:.6f} {o_sh[1]:.6f} {o_sh[2]:.6f}",
            f'<joint name="{leg}_shoulder_joint" class="servo_20kg" axis="1 0 0" range="-0.52 0.52"/>',
            upper_xml,
        )
        leg_trees.extend(sh_xml)

    base_xml = body_xml(
        "base_link", 2,
        f"0 0 {stand_base_z_m:.5f}",
        '<freejoint name="root_free"/>',
        leg_trees,
    )
    mjcf_lines.extend(base_xml)
    mjcf_lines.extend([
        '  </worldbody>',
        '',
        '  <contact>',
    ])
    for leg in ("fl", "fr", "rl", "rr"):
        mjcf_lines.append(f'    <exclude body1="base_link" body2="{leg}_upper_leg"/>')
        mjcf_lines.append(f'    <exclude body1="{leg}_shoulder" body2="{leg}_lower_leg"/>')
    mjcf_lines.extend([
        '  </contact>',
        '',
        '  <actuator>',
    ])
    for leg in ("fl", "fr", "rl", "rr"):
        mjcf_lines.append(f'    <position name="{leg}_shoulder_act" class="servo_20kg" joint="{leg}_shoulder_joint"/>')
        mjcf_lines.append(f'    <position name="{leg}_hip_act" class="servo_20kg" joint="{leg}_hip_joint"/>')
        mjcf_lines.append(f'    <position name="{leg}_knee_act" class="servo_20kg" joint="{leg}_knee_joint"/>')
    mjcf_lines.extend([
        '  </actuator>',
        '',
        '  <sensor>',
        '    <framequat name="base_quat" objtype="site" objname="imu_site"/>',
        '    <gyro name="imu_gyro" site="imu_site"/>',
        '    <accelerometer name="imu_acc" site="imu_site"/>',
    ])
    for leg in ("fl", "fr", "rl", "rr"):
        for jtype in ("shoulder", "hip", "knee"):
            mjcf_lines.append(f'    <jointpos name="{leg}_{jtype}_pos" joint="{leg}_{jtype}_joint"/>')
            mjcf_lines.append(f'    <jointvel name="{leg}_{jtype}_vel" joint="{leg}_{jtype}_joint"/>')
    mjcf_lines.extend([
        '  </sensor>',
        '',
        '  <keyframe>',
        f'    <key name="stand" qpos="0 0 {stand_base_z_m:.5f} 1 0 0 0  0 0 0  0 0 0  0 0 0  0 0 0" ctrl="0 0 0  0 0 0  0 0 0  0 0 0"/>',
        '  </keyframe>',
        '</mujoco>',
    ])

    mjcf_path = os.path.join(OUT_DIR, "spotmicro_esp32_mujoco.xml")
    with open(mjcf_path, "w", encoding="utf-8") as f:
        f.write("\n".join(mjcf_lines) + "\n")
    print(f"Wrote MuJoCo MJCF: {mjcf_path}")


if __name__ == "__main__":
    main()
