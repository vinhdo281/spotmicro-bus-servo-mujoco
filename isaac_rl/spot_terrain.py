"""Rough-terrain curriculum for the SpotMicro 4-leg walk task, plus a terrain height map for the rewards.

Terrain the user asked for (2026-12-23): slopes up to 10 deg, random bumps +-1.5 cm, low steps up to 2 cm.
The actor stays blind (same 46-dim observation as the firmware); only rewards / critic / curriculum use the height map.

Rows of the generator are difficulty levels (curriculum), columns are terrain types:
  flat, pyramid slope (spawn on top -> walk down), inverted slope (spawn in the pit -> walk up), random bumps,
  pyramid stairs up / down, random grid of low blocks.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import interpolate

import isaaclab.terrains as terrain_gen
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporter
from isaaclab.terrains.height_field.hf_terrains_cfg import HfRandomUniformTerrainCfg, HfTerrainBaseCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh


@height_field_to_mesh
def scaled_random_uniform_terrain(difficulty: float, cfg: "ScaledRandomUniformTerrainCfg") -> np.ndarray:
    """Like Isaac Lab's random_uniform_terrain, but the bump half-amplitude grows with the difficulty:
    amp = noise_range[0] + difficulty * (noise_range[1] - noise_range[0]); heights ~ U(-amp, amp)."""
    amp = cfg.noise_range[0] + difficulty * (cfg.noise_range[1] - cfg.noise_range[0])
    width_pixels = int(cfg.size[0] / cfg.horizontal_scale)
    length_pixels = int(cfg.size[1] / cfg.horizontal_scale)
    ds = cfg.downsampled_scale or cfg.horizontal_scale
    width_ds = max(4, int(cfg.size[0] / ds))
    length_ds = max(4, int(cfg.size[1] / ds))
    steps = max(1, int(round(amp / cfg.noise_step)))
    levels = np.arange(-steps, steps + 1) * cfg.noise_step
    hf_ds = np.random.choice(levels, size=(width_ds, length_ds)) / cfg.vertical_scale
    x = np.linspace(0.0, 1.0, width_ds)
    y = np.linspace(0.0, 1.0, length_ds)
    func = interpolate.RectBivariateSpline(x, y, hf_ds, kx=1, ky=1)       # bilinear: no overshoot past +-amp
    z = func(np.linspace(0.0, 1.0, width_pixels), np.linspace(0.0, 1.0, length_pixels))
    return np.rint(z).astype(np.int16)


@configclass
class ScaledRandomUniformTerrainCfg(HfRandomUniformTerrainCfg):
    function = scaled_random_uniform_terrain


# Small robot (body 0.37 m, feet ~0.2 x 0.17 m apart, normal swing peak 1.5-3 cm) -> small tiles, fine resolution.
SPOT_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(3.0, 3.0),
    border_width=3.0,
    num_rows=10,
    num_cols=16,
    horizontal_scale=0.04,
    vertical_scale=0.002,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    seed=7,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.10),
        # slope = tan(angle): 0.18 -> 10.2 deg at the hardest level
        "slope_down": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.18), platform_width=0.6, border_width=0.2
        ),
        "slope_up": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.18), platform_width=0.6, border_width=0.2
        ),
        # bumps: half-amplitude 0.4 -> 1.5 cm, 12 cm apart (bilinear in between)
        "bumps": ScaledRandomUniformTerrainCfg(
            proportion=0.20, noise_range=(0.004, 0.015), noise_step=0.002, downsampled_scale=0.12, border_width=0.2
        ),
        "stairs_up": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.12, step_height_range=(0.004, 0.020), step_width=0.25, platform_width=0.8, border_width=0.25
        ),
        "stairs_down": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.12, step_height_range=(0.004, 0.020), step_width=0.25, platform_width=0.8, border_width=0.25
        ),
        # 24 cm blocks at +-h, h up to 1 cm -> neighbouring blocks differ by up to 2 cm
        # (the tile size must not be a multiple of grid_width: Isaac Lab needs a border > 0)
        "blocks": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.16, grid_width=0.24, grid_height_range=(0.002, 0.010), platform_width=0.6
        ),
    },
)


@height_field_to_mesh
def tilted_plane_terrain(difficulty: float, cfg: "TiltedPlaneCfg") -> np.ndarray:
    """The whole tile is one tilted plane (rising toward +x), so the robot also stands up on the slope; its random
    yaw makes it uphill, downhill or across. slope = tan(angle)."""
    slope = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
    nx, ny = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    x = (np.arange(nx) - nx / 2) * cfg.horizontal_scale
    return np.rint(np.tile((slope * x / cfg.vertical_scale)[:, None], (1, ny))).astype(np.int16)


@configclass
class TiltedPlaneCfg(HfTerrainBaseCfg):
    function = tilted_plane_terrain
    slope_range: tuple = (0.0, 0.1)


@height_field_to_mesh
def low_blocks_terrain(difficulty: float, cfg: "LowBlocksCfg") -> np.ndarray:
    """Square cells at random heights +-amp over the whole tile (no flat platform in the middle)."""
    amp = cfg.height_range[0] + difficulty * (cfg.height_range[1] - cfg.height_range[0])
    nx, ny = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    n = max(1, int(round(cfg.cell / cfg.horizontal_scale)))
    h = np.random.uniform(-amp, amp, size=(nx // n + 1, ny // n + 1))
    return np.rint(np.kron(h, np.ones((n, n)))[:nx, :ny] / cfg.vertical_scale).astype(np.int16)


@configclass
class LowBlocksCfg(HfTerrainBaseCfg):
    function = low_blocks_terrain
    height_range: tuple = (0.001, 0.006)
    cell: float = 0.24


# Two-leg task (user request 2026-12-23: stand up and walk on two legs on some uneven surfaces too). Much milder than the
# 4-leg set: the robot balances on two rubber facets +-19 mm long and has no ankle or hip-roll joint.
BIPED_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(3.0, 3.0), border_width=3.0, num_rows=10, num_cols=16, horizontal_scale=0.04, vertical_scale=0.0005,
    slope_threshold=0.75, curriculum=True, use_cache=False, seed=7,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=3.0 / 16),
        "tilt": TiltedPlaneCfg(proportion=6.0 / 16, slope_range=(0.005, 0.105), border_width=0.0),      # 0.3 -> 6 deg
        "bumps": ScaledRandomUniformTerrainCfg(
            proportion=4.0 / 16, noise_range=(0.001, 0.008), noise_step=0.0005, downsampled_scale=0.12, border_width=0.0
        ),
        "blocks": LowBlocksCfg(proportion=3.0 / 16, border_width=0.0),
    },
)


def climb_terrains() -> TerrainGeneratorCfg:
    """Same tiles, more of them where the robot has to step up (inverted stairs: spawn in the pit, climb out; blocks)."""
    cfg = SPOT_TERRAINS_CFG.copy()
    share = {"flat": 1, "slope_down": 1, "slope_up": 2, "bumps": 3, "stairs_up": 1, "stairs_down": 5, "blocks": 3}   # /16
    for name, sub in cfg.sub_terrains.items():
        sub.proportion = share[name] / 16.0
    return cfg


class HeightMapTerrainImporter(TerrainImporter):
    """TerrainImporter that also rasterises the generated mesh into a 2-D height map (ray cast straight down), so the
    env can measure foot clearance / base height above the ground under the robot. `height_at` is bilinear."""

    HM_RES = 0.02   # m

    def import_mesh(self, name: str, mesh):
        super().import_mesh(name, mesh)
        self._build_height_map(mesh)

    def _build_height_map(self, mesh):
        lo, hi = mesh.bounds[0], mesh.bounds[1]
        res = self.HM_RES
        nx = int(np.ceil((hi[0] - lo[0]) / res)) + 1
        ny = int(np.ceil((hi[1] - lo[1]) / res)) + 1
        wmesh = convert_to_warp_mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), device=self.device)
        xs = float(lo[0]) + res * torch.arange(nx, device=self.device, dtype=torch.float32)
        ys = float(lo[1]) + res * torch.arange(ny, device=self.device, dtype=torch.float32)
        z0 = float(hi[2]) + 1.0
        hmap = torch.zeros((nx, ny), device=self.device)
        rows_per = max(1, 1_000_000 // ny)
        for i in range(0, nx, rows_per):
            gx, gy = torch.meshgrid(xs[i:i + rows_per], ys, indexing="ij")
            starts = torch.stack([gx.reshape(-1), gy.reshape(-1), torch.full_like(gx.reshape(-1), z0)], dim=-1)
            dirs = torch.zeros_like(starts)
            dirs[:, 2] = -1.0
            hits = raycast_mesh(starts.contiguous(), dirs.contiguous(), wmesh, max_dist=z0 - float(lo[2]) + 1.0)[0]
            h = hits[:, 2]
            h = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
            hmap[i:i + rows_per] = h.view(gx.shape)
        self.hmap = hmap
        self.hmap_lo = (float(lo[0]), float(lo[1]))
        self.hmap_res = res
        print(f"[terrain] height map {nx}x{ny} @ {res * 100:.0f} cm, z {hmap.min().item():.3f}..{hmap.max().item():.3f} m",
              flush=True)

    def height_at(self, xy: torch.Tensor) -> torch.Tensor:
        """Ground height under world points xy (..., 2) -> (...)."""
        nx, ny = self.hmap.shape
        u = ((xy[..., 0] - self.hmap_lo[0]) / self.hmap_res).clamp(0.0, nx - 1.001)
        v = ((xy[..., 1] - self.hmap_lo[1]) / self.hmap_res).clamp(0.0, ny - 1.001)
        i0 = u.floor().long()
        j0 = v.floor().long()
        fu = u - i0
        fv = v - j0
        h = self.hmap
        return (h[i0, j0] * (1 - fu) * (1 - fv) + h[i0 + 1, j0] * fu * (1 - fv)
                + h[i0, j0 + 1] * (1 - fu) * fv + h[i0 + 1, j0 + 1] * fu * fv)
