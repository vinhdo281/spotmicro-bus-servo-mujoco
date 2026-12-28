#!/usr/bin/env python3
"""Doi model.pt (PPO) thanh src/policy_data.h cho STM32. Chay tren may train (chi can torch + numpy).

  python export_policy.py --walk runs/b1/model.pt                      # di + tu dung day + nhay
  python export_policy.py --walk runs/b1/model.pt --biped runs/d2/model.pt
  python export_policy.py --walk runs/c1/model.pt --recover

Loai mang tu nhan theo so ngo vao (45 = di, 46 = di + nhay). Mang train voi --recover > 0
phai them --recover (model.pt khong luu thong tin nay); mang 46 ngo vao (b1) mac dinh co recover.
"""
import argparse
import json
import os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BIPED_Q0 = [0] * 12   # SpotMicroBipedEnv bat dau tu 4 chan (q0=0) -> nhay 2 chan truoc len
TASK = {"loco": 0, "jump": 1, "biped": 2, "hind": 3}


def arr(name, ctype, data, per_line=16):
    data = np.asarray(data).ravel()
    fmt = (lambda v: str(int(v))) if ctype == "int8_t" else (lambda v: f"{v:.8e}f")
    rows = [",".join(fmt(v) for v in data[i:i + per_line]) for i in range(0, len(data), per_line)]
    return f"static const {ctype} {name}[{len(data)}] = {{\n" + ",\n".join(rows) + "};\n"


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"] if "model_state_dict" in ck else ck["model"]
    idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight"))
    return [(sd[f"actor.{i}.weight"].numpy().astype(np.float32),
             sd[f"actor.{i}.bias"].numpy().astype(np.float32)) for i in idx]


def run_float(layers, x):
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    return np.clip(x, -1, 1)


def act_filter_of(path):
    """deploy.json next to the checkpoint (train.py writes it): anti-jitter low-pass the policy was trained with."""
    dj = os.path.join(os.path.dirname(os.path.abspath(path)), "deploy.json")
    if not os.path.exists(dj):
        return 1.0
    with open(dj) as f:
        return float(json.load(f).get("act_filter", 1.0))


def walk_level_of(path):
    """deploy.json "walk_level": trained with the roll-levelling layer, the firmware must add it (vmc::WalkLevel)."""
    dj = os.path.join(os.path.dirname(os.path.abspath(path)), "deploy.json")
    if not os.path.exists(dj):
        return False
    with open(dj) as f:
        return bool(json.load(f).get("walk_level", False))


def trot_residual_of(path):
    dj = os.path.join(os.path.dirname(os.path.abspath(path)), "deploy.json")
    if not os.path.exists(dj):
        return False
    with open(dj) as f:
        return bool(json.load(f).get("trot_residual", False))


def export(key, path, recover):
    layers = load(path)
    alpha = act_filter_of(path)
    trot_res = trot_residual_of(path)
    n_in, n_out = layers[0][0].shape[1], layers[-1][0].shape[0]
    assert n_out == 12 and n_in in ((48,) if (key == "hind" or trot_res) else (45, 46)), f"{path}: mang {n_in}->{n_out} khong dung"
    assert max(w.shape[0] for w, _ in layers) <= 256, "lop rong hon MAX_WIDTH = 256"
    task = key if key in ("biped", "hind") else ("loco" if trot_res else ("jump" if n_in == 46 else "loco"))
    assert not (task == "biped" and n_in != 45), "mang biped phai co 45 ngo vao"

    src, dense, quant = "", [], []
    for i, (w, b) in enumerate(layers):
        s = np.maximum(np.abs(w).max(1) / 127, 1e-12).astype(np.float32)
        q = np.round(w / s[:, None]).astype(np.int8)
        quant.append((q.astype(np.float32) * s[:, None], b))
        n = f"{key}_{i}"
        src += arr(n + "_w", "int8_t", q, 24) + arr(n + "_s", "float", s, 8) + arr(n + "_b", "float", b, 8)
        dense.append(f"{{{w.shape[1]},{w.shape[0]},{n}_w,{n}_s,{n}_b}}")

    # mau kiem tra: quan sat ngau nhien quanh tu the dung; dap an tinh bang torch/float
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((8, n_in)) * 0.3).astype(np.float32)
    x[:, 0:3] = [0, 0, -1]
    y = run_float(layers, x)
    err = float(np.abs(run_float(quant, x) - y).max())
    q0 = BIPED_Q0 if task == "biped" else [0] * 12
    src += f"static const Dense {key}_layers[] = {{{', '.join(dense)}}};\n"
    src += arr(key + "_q0", "float", q0, 12) + arr(key + "_tin", "float", x, 9) + arr(key + "_tout", "float", y, 12)
    src += (f"static const Policy {key}_policy = {{\"{key}\", (Task){TASK[task]}, {str(recover).lower()}, {n_in}, "
            f"{len(layers)}, {key}_layers, {key}_q0, 8, {key}_tin, {key}_tout, {alpha:.4f}f, "
            f"{str(walk_level_of(path)).lower()}, {str(trot_res).lower()}}};\n\n")
    size = sum(w.size + 8 * w.shape[0] for w, _ in layers)
    print(f"{key}: {path} | {n_in} ngo vao, task {task}, recover {recover}, loc lenh {alpha:g} | "
          f"{size / 1024:.0f} KB | sai so int8 tren mau {err:.4f}")
    return src, size


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--walk", help="mang di (a*, c1) hoac di + nhay (b1)")
    ap.add_argument("--recover", action="store_true", help="mang --walk da train tu dung day")
    ap.add_argument("--biped", help="mang dung 2 chan sau (d2)")
    ap.add_argument("--hind", help="mang di 2 chan sau tren de (task biped_walk, 48 ngo vao)")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "src", "policy_data.h"))
    a = ap.parse_args()
    if not (a.walk or a.biped or a.hind):
        ap.error("can --walk, --biped va/hoac --hind")
    body, names, total = "", [], 0
    for key, path in (("walk", a.walk), ("biped", a.biped), ("hind", a.hind)):
        if not path:
            continue
        recover = key == "walk" and (a.recover or load(path)[0][0].shape[1] == 46)
        src, size = export(key, path, recover)
        body += src
        names.append(f"&{key}_policy")
        total += size
    assert total < 340 * 1024, "qua nhieu mang, khong vua flash 512 KB"
    with open(a.out, "w") as f:
        f.write("// Sinh boi tools/export_policy.py, khong sua tay.\n#pragma once\n\n" + body)
        f.write(f"const Policy *const POLICIES[] = {{{', '.join(names)}}};\nconst int N_POLICIES = {len(names)};\n")
    print("da ghi", os.path.normpath(a.out))


if __name__ == "__main__":
    main()
