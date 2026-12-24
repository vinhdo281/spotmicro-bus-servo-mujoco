"""Rear foot with a flat facet cut into the tread (replaces the old add-on box sole).

The rear foot is the tread ring of the lower leg, modelled as the sphere of radius R (16 mm) around the foot centre,
as everywhere else in the simulation. The facet is a plane at distance d = R - h from the foot centre whose normal
points down and slightly forward, in the shank frame, at biped_ref.FACET_TILT (about 12 deg: level when the robot sits
up with the front legs just lifted; the old sole needed 17 deg, which the knee limit cannot reach there). h is the depth cut off the tread [m].

The cut face is a disc of diameter 2*sqrt(R^2 - d^2): h = 5 mm -> 23.6 mm, 8 mm -> 27.7 mm, 10 mm -> 29.5 mm.
(The real tread is slightly flatter than the sphere, so the real flat is a little longer than this model.)
"""
from __future__ import annotations

import math

import numpy as np

import biped_ref

R = 0.016          # tread sphere of the sim model (front feet too)


def rp() -> float:
    """Radius of the rear foot before the cut: the tread plus the extra rubber (SPOT_FACET_PAD)."""
    return R + biped_ref.FACET_PAD_MM / 1000.0


def normal() -> np.ndarray:
    """Unit vector from the foot centre to the facet plane, shank frame (down and a little forward)."""
    t = float(biped_ref.FACET_TILT)
    return np.array([math.sin(t), 0.0, -math.cos(t)])


def flat_diameter(h: float) -> float:
    R = rp()
    d = R - h
    return 2.0 * math.sqrt(max(R * R - d * d, 0.0))


def hull(h: float, n_sph: int = 700, n_rim: int = 72):
    """Convex shape = sphere cut by the facet plane. -> (verts[N,3], faces[M,3]) relative to the foot centre."""
    from scipy.spatial import ConvexHull

    R = rp()
    d, n = R - h, normal()
    i = np.arange(n_sph) + 0.5
    phi, th = np.arccos(1.0 - 2.0 * i / n_sph), math.pi * (1.0 + 5 ** 0.5) * i
    p = R * np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)
    p = p[p @ n < d - 1e-9]
    t = float(biped_ref.FACET_TILT)
    e1, e2 = np.array([math.cos(t), 0.0, math.sin(t)]), np.array([0.0, 1.0, 0.0])
    a = np.linspace(0.0, 2.0 * math.pi, n_rim, endpoint=False)
    rim = d * n + math.sqrt(R * R - d * d) * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)
    pts = np.vstack([p, rim])
    hl = ConvexHull(pts)
    idx = {v: k for k, v in enumerate(hl.vertices)}
    verts = pts[hl.vertices]
    centre = verts.mean(axis=0)
    faces = []
    for s in hl.simplices:
        a_, b_, c_ = (verts[idx[k]] for k in s)
        f = [idx[k] for k in s]
        if np.dot(np.cross(b_ - a_, c_ - a_), a_ - centre) < 0:
            f = [f[0], f[2], f[1]]
        faces.append(f)
    return verts, np.array(faces)


if __name__ == "__main__":
    for h in (3, 5, 8, 10, 12):
        print(f"h {h:2d} mm: flat diameter {flat_diameter(h / 1000) * 1000:5.1f} mm, rear leg shorter by about {h} mm")
