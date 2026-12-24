"""URDF of the robot with a flat facet cut into the tread of both rear feet (facet_geom.py).

    python isaac_rl/make_facet_urdf.py 8 10        # cut depth [mm], facet angle against the shank [deg]
    python isaac_rl/make_facet_urdf.py 13 10 5     # optional: 5 mm of extra rubber over the tread first, then cut 13 mm

Writes sim/spotmicro_esp32_facet_<mm>_<deg>.urdf and sim/meshes/facet_<mm>_<deg>.stl. Compared with sim/spotmicro_esp32.urdf the
rear foot sphere is replaced by the cut shape (convex mesh) and the shank cylinder ends 25 mm earlier, as in balance_opt.build_model.
"""
from __future__ import annotations

import math
import os
import re
import sys

mm, deg = float(sys.argv[1]), float(sys.argv[2])
pad = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0       # extra rubber [mm], the cut depth mm is from the padded bottom
os.environ["SPOT_FACET_MM"], os.environ["SPOT_FACET_TILT"], os.environ["SPOT_FACET_PAD"] = "%g" % mm, "%g" % deg, "%g" % pad
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

import facet_geom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = "facet_%g_%g%s" % (mm, deg, "_p%g" % pad if pad > 0 else "")
verts, faces = facet_geom.hull(mm / 1000.0)
trimesh.Trimesh(vertices=verts, faces=faces).export(os.path.join(ROOT, "sim", "meshes", tag + ".stl"))

text = open(os.path.join(ROOT, "sim", "spotmicro_esp32.urdf"), encoding="utf-8").read()
pat = re.compile(r'(<link name="(r[lr])_lower_leg">.*?)'
                 r'<collision>\s*<origin xyz="([^"]+)" rpy="([^"]+)"/>\s*<geometry><cylinder radius="([^"]+)" length="([^"]+)"/></geometry>\s*</collision>\s*'
                 r'<collision>\s*<origin xyz="([^"]+)" rpy="0 0 0"/>\s*<geometry><sphere radius="[^"]+"/></geometry>\s*</collision>', re.S)


def repl(m):
    head, leg = m.group(1), m.group(2)
    cyl_xyz = np.array([float(v) for v in m.group(3).split()])
    cyl_rpy = [float(v) for v in m.group(4).split()]
    radius, length = float(m.group(5)), float(m.group(6))
    hub = np.array([float(v) for v in m.group(7).split()])
    axis = Rotation.from_euler("xyz", cyl_rpy).as_matrix()[:, 2]
    if np.dot(hub - cyl_xyz, axis) < 0:
        axis = -axis
    new_xyz = cyl_xyz - 0.0125 * axis
    return (f'{head}<collision>\n      <origin xyz="{new_xyz[0]:.5f} {new_xyz[1]:.5f} {new_xyz[2]:.5f}" rpy="{m.group(4)}"/>\n'
            f'      <geometry><cylinder radius="{radius}" length="{length - 0.025:.5f}"/></geometry>\n    </collision>\n'
            f'    <collision>\n      <origin xyz="{hub[0]:.5f} {hub[1]:.5f} {hub[2]:.5f}" rpy="0 0 0"/>\n'
            f'      <geometry><mesh filename="meshes/{tag}.stl"/></geometry>\n    </collision>')


out, n = pat.subn(repl, text)
assert n == 2, f"expected two rear legs, replaced {n}"
dest = os.path.join(ROOT, "sim", f"spotmicro_esp32_{tag}.urdf")
open(dest, "w", encoding="utf-8").write(out)
print("wrote", dest, "and meshes/%s.stl" % tag, "| flat %.1f mm" % (facet_geom.flat_diameter(mm / 1000) * 1000))
