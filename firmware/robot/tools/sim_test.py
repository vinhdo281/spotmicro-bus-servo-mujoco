#!/usr/bin/env python3
"""Chay dung code C++ cua firmware trong MuJoCo (vong kin), truoc khi nap len robot.

  python sim_test.py ../../../rl/runs/b1/model.pt            (can torch, mujoco, numpy, g++)

So sanh: (1) mang float + quan sat ly tuong nhu play.py  (2) code firmware voi so servo doc
lai moi nhip = 12, 2, 1, 0. Cot nay cho biet bus servo can nhanh den dau.
"""
import argparse
import ctypes as C
import os
import subprocess
import sys
import tempfile
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import export_policy as ex  # noqa: E402
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "isaac_rl"))
from cmd_calib import calibrate  # noqa: E402  (giong Robot::policyCmd, profile nosole_v2)

FP = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")


def build(model, recover, work):
    hdr = os.path.join(work, "policy_under_test.h")
    body, _ = ex.export("walk", model, recover)
    with open(hdr, "w") as f:
        f.write("#pragma once\n" + body + "const Policy *const POLICIES[] = {&walk_policy};\nconst int N_POLICIES = 1;\n")
    so = os.path.join(work, "fw.so")
    core = os.path.join(HERE, "..", "src", "core")
    subprocess.check_call(["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-I", core, f'-DPOLICY_HEADER="{hdr}"',
                           os.path.join(HERE, "sim_api.cpp")] +
                          [os.path.join(core, f) for f in ("robot.cpp", "policy.cpp", "servo_zl.cpp")] + ["-o", so])
    L = C.CDLL(so)
    L.sim_init.argtypes = [FP]
    L.sim_imu.argtypes = [FP, FP, C.c_float, C.c_uint]
    L.sim_joint.argtypes = [C.c_int, C.c_float, C.c_uint]
    L.sim_target.argtypes = L.sim_obs.argtypes = [FP]
    L.sim_policy.argtypes = [FP, FP]
    L.sim_cmd.argtypes = [C.c_float] * 3 + [C.c_uint]
    L.sim_stand.restype = L.sim_run.restype = L.sim_reason.restype = C.c_char_p
    L.sim_selftest.restype = C.c_float
    return L


def scene():
    m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "..", "..", "..", "sim", "spotmicro_esp32_mujoco.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.ctrl[:] = 0
    mujoco.mj_forward(m, d)
    return m, d


def stats(d, vs, fell, T):
    v = np.array(vs)[len(vs) // 4:]
    if fell is not None:
        return f"NGA o t={fell:.1f}s"
    return f"dung vung {T:.0f}s | vx {v[:, 0].mean():+.3f} vy {v[:, 1].mean():+.3f} m/s"


def run_ideal(layers, cmd, T, latency):
    m, d = scene()
    last, target, queue, vs, t = np.zeros(12), np.zeros(12), [np.zeros(12)] * latency, [], 0.0
    nin = layers[0][0].shape[1]
    cmd_pol = calibrate(cmd, "nosole_v2") if nin == 46 else np.array(cmd)  # firmware hieu chinh lenh cho mang walk
    while t < T:
        R = d.xmat[1].reshape(3, 3)
        o = np.concatenate([R.T @ [0, 0, -1.0], d.qvel[3:6] * .25, cmd_pol * [2, 2, .25],
                            d.qpos[7:], d.qvel[6:] * .05, last] + ([[0.0]] if nin == 46 else [])).astype(np.float32)
        act = ex.run_float(layers, o)
        last = act
        queue.append(act)
        act = queue.pop(0)
        raw_t = np.array([0.52, 1.57, 1.57] * 4, dtype=np.float32) * act
        if R[2, 2] > 0.75 and abs(cmd[1]) < 0.02 and abs(cmd[2]) < 0.02:
            raw_t[[0, 3, 6, 9]] = 0.0
        target = np.clip(np.clip(raw_t, target - 0.12, target + 0.12), m.jnt_range[1:, 0], m.jnt_range[1:, 1])
        d.ctrl[:] = target
        for _ in range(10):
            mujoco.mj_step(m, d)
        t += 0.02
        vs.append(d.xmat[1].reshape(3, 3).T @ d.qvel[:3])
        if d.xmat[1][8] < 0.5 or d.qpos[2] < 0.07:
            return stats(d, vs, t, T)
    return stats(d, vs, None, T)


def run_firmware(L, cmd, T, reads, latency, noise, seed=0):
    rng = np.random.default_rng(seed)
    m, d = scene()
    for _ in range(500):                        # cho robot dat xuong san nhu ngoai doi
        mujoco.mj_step(m, d)
    q = np.ascontiguousarray(d.qpos[7:], np.float32)
    L.sim_init(q)
    tgt = np.zeros(12, np.float32)
    ms, rr, queue, vs, t = 1000, 0, [np.zeros(12)] * latency, [], 0.0

    def feed_imu(dt, now):
        gyr = d.sensor("imu_gyro").data + noise * rng.normal(0, 0.05, 3)
        acc = d.sensor("imu_acc").data + noise * rng.normal(0, 0.2, 3)
        L.sim_imu(gyr.astype(np.float32), acc.astype(np.float32), dt, now)

    def step_world():
        nonlocal ms, rr
        L.sim_tick(ms)
        L.sim_target(tgt)
        queue.append(tgt.copy())
        d.ctrl[:] = queue.pop(0)
        for s in range(10):
            mujoco.mj_step(m, d)
            if s in (1, 4, 6, 9):                       # ~200 Hz
                feed_imu(0.005, ms + 2 * (s + 1))
        ms += 20
        for _ in range(reads):
            L.sim_joint(rr, float(d.qpos[7 + rr] + noise * rng.normal(0, 0.005)), ms)
            rr = (rr + 1) % 12

    feed_imu(0.005, ms)
    why = L.sim_stand(ms)
    assert why is None, why
    for _ in range(175):                                # dung day + giu 1 giay
        if reads == 0:                                  # khong doc lai: chi doc luc IDLE
            saved, reads = reads, 0
        step_world()
    why = L.sim_run(ms)
    assert why is None, why
    while t < T:
        L.sim_cmd(*cmd, ms)
        step_world()
        t += 0.02
        vs.append(d.xmat[1].reshape(3, 3).T @ d.qvel[:3])
        if d.xmat[1][8] < 0.5 or d.qpos[2] < 0.07:
            return stats(d, vs, t, T)
        if L.sim_state() != 3:
            return "firmware tu cat: " + L.sim_reason().decode()
    return stats(d, vs, None, T)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--recover", action="store_true")
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.3, 0, 0])
    ap.add_argument("--time", type=float, default=10)
    ap.add_argument("--latency", type=int, default=0, help="tre lenh (nhip 20 ms)")
    ap.add_argument("--noise", action="store_true")
    a = ap.parse_args()
    layers = ex.load(a.model)
    with tempfile.TemporaryDirectory() as work:
        L = build(os.path.abspath(a.model), a.recover or layers[0][0].shape[1] == 46, work)
        rng = np.random.default_rng(3)
        worst = 0.0
        act = np.zeros(12, np.float32)
        for _ in range(500):
            o = (rng.standard_normal(layers[0][0].shape[1]) * 0.4).astype(np.float32)
            L.sim_policy(o, act)
            worst = max(worst, float(np.abs(act - ex.run_float(layers, o)).max()))
        print(f"tu kiem tra {L.sim_selftest():.4f} | sai so C++ int8 so voi float, 500 mau: {worst:.4f}")
        print(f"lenh {a.cmd}, tre {a.latency}, nhieu {a.noise}")
        print(f"  mang float, quan sat ly tuong : {run_ideal(layers, a.cmd, a.time, a.latency)}")
        for reads in (12, 2, 1, 0):
            print(f"  firmware, doc {reads:2d} servo/nhip  : "
                  f"{run_firmware(L, a.cmd, a.time, reads, a.latency, a.noise)}")


if __name__ == "__main__":
    main()
