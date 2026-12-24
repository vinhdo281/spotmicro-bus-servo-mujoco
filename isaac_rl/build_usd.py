"""Convert calibrated SpotMicro URDF into Isaac Sim USD with self-collision filtering & physics checks."""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Build and verify SpotMicro USD for Isaac Lab.")
parser.add_argument("--sole", action="store_true", help="build the variant with rear soles")
parser.add_argument("--facet", type=float, nargs=2, default=None, metavar=("MM", "DEG"), help="rear feet with a flat facet (make_facet_urdf.py)")
parser.add_argument("--facet_pad", type=float, default=0.0, help="extra rubber [mm] over the tread before the cut")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
if args_cli.facet:
    os.environ["SPOT_FACET_MM"], os.environ["SPOT_FACET_TILT"] = "%g" % args_cli.facet[0], "%g" % args_cli.facet[1]
    os.environ["SPOT_FACET_PAD"] = "%g" % args_cli.facet_pad
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
from pxr import PhysxSchema, Usd, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from spotmicro_cfg import FACET_URDF_PATH, FACET_USD_PATH, REPO_ROOT, SOLE_URDF_PATH, SOLE_USD_PATH, URDF_PATH, USD_PATH, make_spotmicro_cfg

if args_cli.facet:
    URDF_PATH, USD_PATH = FACET_URDF_PATH, FACET_USD_PATH
elif args_cli.sole:
    URDF_PATH, USD_PATH = SOLE_URDF_PATH, SOLE_USD_PATH


def apply_adjacent_filtered_pairs_and_offsets(usd_path: str) -> None:
    """Filter only direct hinge-pin parent-child body pairs; keep all non-adjacent self-collisions active."""
    stage = Usd.Stage.Open(usd_path)
    default_prim = stage.GetDefaultPrim()
    assert default_prim.IsValid(), f"Invalid default prim in {usd_path}"

    # Map link name -> Prim
    links: dict[str, Usd.Prim] = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            links[prim.GetName()] = prim
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            pc = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            pc.CreateContactOffsetAttr().Set(0.004)
            pc.CreateRestOffsetAttr().Set(0.0)

    print(f"[USD] Rigid links found ({len(links)}): {sorted(links.keys())}")
    total_mass = 0.0
    for name in sorted(links.keys()):
        mass_api = UsdPhysics.MassAPI(links[name])
        m = mass_api.GetMassAttr().Get() or 0.0
        com = mass_api.GetCenterOfMassAttr().Get()
        iner = mass_api.GetDiagonalInertiaAttr().Get()
        total_mass += float(m)
        print(f"  {name:15s}: mass={m:.4f} kg, com={com}, diagI={iner}")
    print(f"[USD] Total rigid mass = {total_mass:.4f} kg")

    # Filter ONLY direct mechanical joint hinge neighbors (12 pairs total)
    # All non-adjacent pairs (base<->upper_leg, base<->lower_leg, shoulder<->lower_leg, leg<->leg) STAY ACTIVE!
    adj_pairs = []
    for leg in ("fl", "fr", "rl", "rr"):
        adj_pairs.append(("base_link", f"{leg}_shoulder"))
        adj_pairs.append((f"{leg}_shoulder", f"{leg}_upper_leg"))
        adj_pairs.append((f"{leg}_upper_leg", f"{leg}_lower_leg"))

    for parent_name, child_name in adj_pairs:
        p_prim = links.get(parent_name)
        c_prim = links.get(child_name)
        if p_prim is None or c_prim is None:
            raise RuntimeError(f"Missing rigid link for filtered pair ({parent_name}, {child_name})")
        fp = UsdPhysics.FilteredPairsAPI.Apply(p_prim)
        fp.GetFilteredPairsRel().AddTarget(c_prim.GetPath())

    stage.GetRootLayer().Save()
    print(f"[USD] Saved {usd_path} with {len(adj_pairs)} adjacent hinge FilteredPairsAPI entries.")


def verify_physics_drop(usd_path: str) -> None:
    """Spawn SpotMicro on flat ground in PhysX, run 2s hold, check zero floor clipping and zero explosion."""
    sim_cfg = sim_utils.SimulationCfg(
        dt=0.002,
        device="cuda:0",
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    ground_cfg = sim_utils.GroundPlaneCfg(
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
    )
    ground_cfg.func("/World/ground", ground_cfg)

    robot_cfg = make_spotmicro_cfg(usd_path).replace(prim_path="/World/Robot")
    robot = Articulation(robot_cfg)
    sim.reset()
    robot.update(sim.cfg.dt)

    masses = robot.root_physx_view.get_masses()[0]
    print(f"[Verify] PhysX articulation total mass = {masses.sum().item():.4f} kg across {len(masses)} links")

    min_z_seen = 1e9
    max_vel = 0.0
    for _ in range(1000):  # 2.0 s
        robot.set_joint_position_target(torch.zeros((1, 12), device="cuda:0"))
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim.cfg.dt)
        pos_z = robot.data.body_pos_w[0, :, 2]
        min_z_seen = min(min_z_seen, float(pos_z.min().item()))
        max_vel = max(max_vel, float(robot.data.root_lin_vel_w[0].norm().item()))

    final_z = float(robot.data.root_pos_w[0, 2].item())
    final_q_err = float(robot.data.joint_pos[0].abs().max().item())
    print(
        f"[Verify] 2s stand test: final_base_z={final_z:.4f} m, min_link_z={min_z_seen:.4f} m, "
        f"max_base_vel={max_vel:.4f} m/s, max_joint_err={final_q_err:.4f} rad"
    )
    assert final_z > 0.14 and final_z < 0.22, f"Unexpected settled base height: {final_z}"
    assert min_z_seen > 0.0, f"Link dropped below ground plane z=0: {min_z_seen}"
    assert max_vel < 1.0, f"Unexpected velocity spike (self-collision?): {max_vel}"
    print("[Verify] PASSED: zero self-collision explosion, zero ground fall-through!", flush=True)
    del robot
    sim.clear_instance()


def main() -> None:
    usd_dir = os.path.dirname(USD_PATH)
    usd_file = os.path.basename(USD_PATH)
    os.makedirs(usd_dir, exist_ok=True)
    conv_cfg = UrdfConverterCfg(
        asset_path=URDF_PATH,
        usd_dir=usd_dir,
        usd_file_name=usd_file,
        force_usd_conversion=True,
        make_instanceable=True,
        fix_base=False,
        merge_fixed_joints=True,
        link_density=0.0,  # Preserve exact calibrated URDF per-link masses & inertia tensors
        self_collision=True,
        collider_type="convex_hull",
        replace_cylinders_with_capsules=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=22.0, damping=0.8),
        ),
    )
    print(f"[BuildUSD] Converting {URDF_PATH} -> {USD_PATH}")
    UrdfConverter(conv_cfg)
    apply_adjacent_filtered_pairs_and_offsets(USD_PATH)
    verify_physics_drop(USD_PATH)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    simulation_app.close()
