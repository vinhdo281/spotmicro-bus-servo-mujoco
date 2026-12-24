"""Terrain test map for MuJoCo: the terrain types of the Isaac training curriculum (spot_terrain.py) side by side in
one 1 cm height field, to drive the 4-leg policy over them in sim_panel.py (--terrain_map).

Top view, x = forward from the start, y = to the left. The robot starts at the origin on a flat strip facing +x.
Five lanes for the 4-leg policy, one terrain type each; along a lane three tiles get harder (easy / medium / hard;
hard = Isaac level 9 = the limits the user asked for on 2026-12-23: slopes 10 deg, bumps +-1.5 cm, steps 2 cm), and one
gentle lane for the 2-leg stand-up / walk / sit-down with slope compensation:
    y = +8.4  gentle 3 deg    roof 1.9 m up, 0.4 m flat, 1.9 m down, then a ridge with 3 deg flanks (side slope)
    y = +5.6  bumps           +-0.8 / 1.1 / 1.5 cm on a 12 cm grid
    y = +2.8  pyramid slope   3.3 / 6.7 / 10 deg: up to the top platform and down the other side
    y =  0    pyramid stairs  0.9 / 1.5 / 2.0 cm steps, 25 cm treads: 3 up, 1 m platform, 3 down
    y = -2.8  blocks          24 cm cells at +-0.5 / 0.7 / 1.0 cm (neighbours differ by up to 2 cm)
    y = -5.6  side slope      one 8 m ridge with 10 deg flanks: walk along a flank (body roll test)
Lanes are 2.4 m wide with 0.4 m flat aisles; every tile meets the aisles at height 0 (no walls).
spots() lists the places where the panel can put the robot down: in front of each tile, or on a 3 deg slope.
"""
from __future__ import annotations

import numpy as np

RES = 0.01                          # m per height sample
TILE, AISLE = 2.4, 0.4
PITCH = TILE + AISLE
X0 = 0.8                            # x where the first tile of every lane starts
X_LO = -1.6
X_HI = X0 + 3 * TILE + 2 * AISLE + 0.8
Y_LO = -(2 * PITCH + TILE / 2 + 0.6)
Y_HI = 3 * PITCH + TILE / 2 + 0.6
DIFF = (1.0 / 3.0, 2.0 / 3.0, 1.0)
EDGE = 0.1                          # flat rim inside a tile
LANES = (("bumps", 2), ("slope", 1), ("stairs", 0), ("blocks", -1), ("side", -2), ("gentle", 3))
GENTLE = float(np.tan(np.radians(3.0)))         # slope of the 2-leg lane
ROOF_L, ROOF_UP, ROOF_TOP = 4.4, 1.9, 0.4       # roof tile: length, one side, flat top [m]
RIDGE_L = 3.2                                   # 3 deg ridge tile behind the roof
LEGEND_VI = {
    "bumps": "Mấp mô ±0,8 / 1,1 / 1,5 cm",
    "slope": "Dốc kim tự tháp 3 / 7 / 10° (lên đỉnh rồi xuống)",
    "stairs": "Bậc kim tự tháp 0,9 / 1,5 / 2 cm (3 bậc lên, sàn, 3 bậc xuống)",
    "blocks": "Khối gồ ghề ±0,5 / 0,7 / 1 cm (ô 24 cm)",
    "side": "Sống dốc ngang 10°: đi dọc sườn để thử giữ roll",
    "gentle": "Làn 2 chân, dốc thoải 3°: lên – sàn – xuống, rồi dốc ngang 3°",
}


def _label(name: str, d: float) -> str:
    """ASCII label for the 3-D view (MuJoCo's font has no Vietnamese accents)."""
    if name == "bumps":
        return f"MAP MO +-{100 * (0.004 + 0.011 * d):.1f} cm"
    if name == "slope":
        return f"DOC {10 * d:.0f} do"
    if name == "stairs":
        return f"BAC {100 * (0.004 + 0.016 * d):.1f} cm"
    if name == "blocks":
        return f"KHOI +-{100 * (0.002 + 0.008 * d):.1f} cm"
    return "DOC NGANG 10 do (di doc suon)"


def _bumps(U, V, d, rng):
    from scipy.interpolate import RegularGridInterpolator
    amp = 0.004 + 0.011 * d                       # Isaac ScaledRandomUniformTerrainCfg noise_range (0.004, 0.015)
    g = np.arange(-TILE / 2, TILE / 2 + 0.121, 0.12)
    levels = np.arange(-amp, amp + 1e-9, 0.002)
    f = RegularGridInterpolator((g, g), rng.choice(levels, size=(len(g), len(g))))
    taper = np.clip((TILE / 2 - np.maximum(np.abs(U), np.abs(V))) / 0.15, 0.0, 1.0)
    return f(np.stack([V, U], -1)) * taper


def _slope(U, V, d, rng):
    s = 0.18 * d                                  # Isaac HfPyramidSlopedTerrainCfg slope_range (0, 0.18)
    r = np.maximum(np.abs(U), np.abs(V))
    return s * np.clip(TILE / 2 - EDGE - r, 0.0, TILE / 2 - EDGE - 0.3)


def _stairs(U, V, d, rng):
    step = 0.004 + 0.016 * d                      # Isaac MeshPyramidStairsTerrainCfg step_height_range (0.004, 0.020)
    k = np.floor((TILE / 2 - EDGE - np.maximum(np.abs(U), np.abs(V))) / 0.25) + 1
    return step * np.clip(k, 0, 3)


def _blocks(U, V, d, rng):
    h = 0.002 + 0.008 * d                         # Isaac MeshRandomGridTerrainCfg grid_height_range (0.002, 0.010)
    n = int(np.ceil(TILE / 0.24))
    cells = rng.uniform(-h, h, size=(n, n))
    i = np.clip(((V + TILE / 2) / 0.24).astype(int), 0, n - 1)
    j = np.clip(((U + TILE / 2) / 0.24).astype(int), 0, n - 1)
    inside = np.maximum(np.abs(U), np.abs(V)) < TILE / 2 - EDGE
    return np.where(inside, cells[i, j], 0.0)


def _ridge(U, V, length, s=np.tan(np.radians(10.0))):
    return s * np.clip(np.minimum(TILE / 2 - EDGE - np.abs(V), length / 2 - EDGE - np.abs(U)), 0.0, None)


def _roof(U, V):
    """3 deg up, flat top, 3 deg down along x; the last 0.3 m to the aisles fall off at 20 deg instead of a wall."""
    along = GENTLE * np.clip(ROOF_TOP / 2 + ROOF_UP - np.abs(U), 0.0, ROOF_UP)
    return np.minimum(along, np.tan(np.radians(20.0)) * np.clip(TILE / 2 - EDGE - np.abs(V), 0.0, None))


FUNCS = {"bumps": _bumps, "slope": _slope, "stairs": _stairs, "blocks": _blocks}


def build(seed: int = 7):
    """-> xs, ys, Z (rows along y, columns along x, as a MuJoCo height field) and [(x, y, z, label)] for the view."""
    rng = np.random.default_rng(seed)
    nx = int(round((X_HI - X_LO) / RES)) + 1
    ny = int(round((Y_HI - Y_LO) / RES)) + 1
    xs = X_LO + RES * np.arange(nx)
    ys = Y_LO + RES * np.arange(ny)
    Z = np.zeros((ny, nx))
    labels = []

    def put(xc, yc, wx, f):
        ix = np.nonzero(np.abs(xs - xc) <= wx / 2)[0]
        iy = np.nonzero(np.abs(ys - yc) <= TILE / 2)[0]
        U, V = np.meshgrid(xs[ix] - xc, ys[iy] - yc)
        Z[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1] = f(U, V)

    for name, lane in LANES:
        yc = lane * PITCH
        if name == "side":
            length = 3 * TILE + 2 * AISLE
            put(X0 + length / 2, yc, length, lambda U, V: _ridge(U, V, length))
            labels.append((X0 + 1.0, yc - 0.6, 0.45, _label(name, 1.0)))
            continue
        if name == "gentle":
            put(X0 + ROOF_L / 2, yc, ROOF_L, _roof)
            xr = X0 + ROOF_L + AISLE + RIDGE_L / 2
            put(xr, yc, RIDGE_L, lambda U, V: _ridge(U, V, RIDGE_L, GENTLE))
            labels += [(X0 + 0.7, yc + 0.7, 0.5, "2 CHAN: LEN DOC 3 do"),
                       (X0 + ROOF_L - 0.9, yc + 0.7, 0.5, "2 CHAN: XUONG DOC 3 do"), (xr, yc, 0.5, "2 CHAN: DOC NGANG 3 do")]
            continue
        for k, d in enumerate(DIFF):
            xc = X0 + TILE / 2 + k * PITCH
            put(xc, yc, TILE, lambda U, V, d=d: FUNCS[name](U, V, d, rng))
            labels.append((xc - TILE / 2 + 0.3, yc, 0.45 + (0.2 if name == "slope" else 0.0), _label(name, d)))
    return xs, ys, Z, labels


def spots():
    """[(id, group, text, x, y)]: places to put the robot down, always facing +x."""
    out = [("start", "Chung", "Chỗ xuất phát (phẳng)", 0.0, 0.0)]
    y = 3 * PITCH
    xr = X0 + ROOF_L + AISLE + RIDGE_L / 2
    g = "Làn 2 chân, dốc thoải 3°"
    out += [("g_flat", g, "Chỗ phẳng, trước dốc lên", X0 - AISLE / 2, y),
            ("g_up", g, "Trên dốc LÊN 3°", X0 + 0.8, y),
            ("g_down", g, "Trên dốc XUỐNG 3°", X0 + ROOF_L / 2 + ROOF_TOP / 2 + 0.6, y),
            ("g_left", g, "Trên dốc NGANG 3°, bên trái thấp", xr - 0.5, y + 0.55),
            ("g_right", g, "Trên dốc NGANG 3°, bên phải thấp", xr - 0.5, y - 0.55)]
    size = {"bumps": ("Mấp mô ±0,8 cm", "Mấp mô ±1,1 cm", "Mấp mô ±1,5 cm"), "slope": ("Dốc 3°", "Dốc 7°", "Dốc 10°"),
            "stairs": ("Bậc 0,9 cm", "Bậc 1,5 cm", "Bậc 2 cm"), "blocks": ("Khối ±0,5 cm", "Khối ±0,7 cm", "Khối ±1 cm")}
    g = "Làn 4 chân (đặt ở chỗ phẳng trước ô)"
    for name, lane in LANES:
        if name in size:
            out += [(f"{name}{k}", g, t, X0 + k * PITCH - AISLE / 2, lane * PITCH) for k, t in enumerate(size[name])]
        elif name == "side":
            # on the flank itself: walking up the end of the ridge the robot stalls on the edge between end and flank
            out += [("side_l", g, "Trên sườn dốc ngang 10°, bên trái thấp", X0 + 1.5, lane * PITCH + 0.55),
                    ("side_r", g, "Trên sườn dốc ngang 10°, bên phải thấp", X0 + 1.5, lane * PITCH - 0.55)]
    return out


class TerrainMap:
    """Height field + lookup; add_to_spec() is a balance_opt.TERRAIN_HOOK."""

    def __init__(self, seed: int = 7):
        self.xs, self.ys, self.Z, self.labels = build(seed)

    def add_to_spec(self, spec):
        import mujoco
        hx = (self.xs[-1] - self.xs[0]) / 2
        hy = (self.ys[-1] - self.ys[0]) / 2

        def field(name, Z, **geom):
            lo = float(Z.min())                     # MuJoCo scales every height field to its own 0..1 range
            top = max(float(Z.max()) - lo, 1e-3)
            hf = spec.add_hfield()
            hf.name = name
            hf.size = [hx, hy, top, 0.1]
            hf.nrow, hf.ncol = Z.shape
            hf.userdata = ((Z - lo) / top).astype(np.float32).ravel().tolist()
            spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_HFIELD, hfieldname=name,
                                    pos=[self.xs[0] + hx, self.ys[0] + hy, lo], rgba=[0.62, 0.66, 0.70, 1.0], **geom)

        for g in spec.worldbody.geoms:              # the original floor plane goes under the map
            if g.name == "floor":
                g.pos = [0.0, 0.0, float(self.Z.min()) - 0.3]
        # The feet touch the 1 cm grid (group 3 = hidden like the robot's collision shapes); a 2 cm copy is what the window
        # draws: 2 million points took 0.1-0.15 s per frame. Both grids have an odd size, so the copy spans the same area.
        field("terrain_map", self.Z, friction=[1.0, 0.01, 0.001], condim=3, group=3)
        field("terrain_view", self.Z[::2, ::2], contype=0, conaffinity=0, group=1)

    def height_at(self, x: float, y: float) -> float:
        """Ground height under a world point (nearest sample; 0 outside the map)."""
        j = int(round((x - self.xs[0]) / RES))
        i = int(round((y - self.ys[0]) / RES))
        if 0 <= i < self.Z.shape[0] and 0 <= j < self.Z.shape[1]:
            return float(self.Z[i, j])
        return 0.0


    def plane_at(self, x: float, y: float, dx: float = 0.10, dy: float = 0.08):
        """Height and x / y gradients of the ground under a robot standing at (x, y)."""
        h = [[self.height_at(x + i * dx, y + j * dy) for j in (-1, 1)] for i in (-1, 1)]
        return (float(np.mean(h)), (h[1][0] + h[1][1] - h[0][0] - h[0][1]) / (4 * dx),
                (h[0][1] + h[1][1] - h[0][0] - h[1][0]) / (4 * dy))


if __name__ == "__main__":     # quick look at the map extents and heights
    tm = TerrainMap()
    print(f"map {tm.xs[0]:.1f}..{tm.xs[-1]:.1f} x {tm.ys[0]:.1f}..{tm.ys[-1]:.1f} m, {tm.Z.shape[1]} x {tm.Z.shape[0]} samples, "
          f"z {tm.Z.min() * 100:.1f}..{tm.Z.max() * 100:.1f} cm")
    for x, y, z, s in tm.labels:
        print(f"  ({x:4.1f}, {y:+4.1f})  {s}")
