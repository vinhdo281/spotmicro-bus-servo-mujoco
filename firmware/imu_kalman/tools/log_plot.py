#!/usr/bin/env python3
"""Ghi du lieu IMU tu board va ve goc cua tung bo loc.

    python3 tools/log_plot.py --record 20            # ghi 20 s tu /dev/ttyACM* vao logs/, roi ve
    python3 tools/log_plot.py logs/x.csv             # ve lai file da ghi
    python3 tools/log_plot.py logs/x.csv --replay    # chay lai bo loc hien tai trong src/ tren PC roi ve
"""
import argparse
import csv
import glob
import os
import subprocess
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILTERS = ["COMP", "KF", "EKF", "UKF", "HINF"]
COLS = (["ms", "ax", "ay", "az", "gx", "gy", "gz"]
        + ["roll_" + f for f in FILTERS] + ["pitch_" + f for f in FILTERS]
        + ["bias_roll", "bias_pitch"])


def record(seconds, port):
    import serial
    port = port or next(iter(sorted(glob.glob("/dev/ttyACM*"))), None)
    if not port:
        raise SystemExit("Khong thay /dev/ttyACM*. Cam USB-C cua board vao may.")
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    path = os.path.join(ROOT, "logs", time.strftime("imu_%Y%m%d_%H%M%S.csv"))
    n = 0
    with serial.Serial(port, 115200, timeout=1) as s, open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(COLS)
        s.reset_input_buffer()
        end = time.time() + 8       # cho board calib gyro roi moi co mau
        print("GIU YEN board: dang calib gyro tren %s ..." % port)
        while time.time() < end:
            line = s.readline().decode("ascii", "replace").strip()
            if line.startswith("!"):
                print(line)
            p = line.split(",")
            if p[0] == "$" and len(p) == len(COLS) + 1:
                if not n:
                    end = time.time() + seconds
                    print("Dang ghi %g s ..." % seconds)
                out.writerow(p[1:])
                n += 1
    print("%d mau -> %s" % (n, path))
    if not n:
        raise SystemExit("Khong nhan duoc mau nao (da nap firmware imu_kalman chua?)")
    return path


def replay(path):
    with tempfile.TemporaryDirectory() as d:
        exe = os.path.join(d, "test_kalman")
        subprocess.check_call(["g++", "-O2", "-std=c++17", "-I" + os.path.join(ROOT, "src"),
                               os.path.join(ROOT, "tools", "test_kalman.cpp"), "-o", exe])
        out = os.path.splitext(path)[0] + "_replay.csv"
        subprocess.check_call([exe, path, out])
    return out


def plot(path, save):
    import matplotlib
    if save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("File rong: " + path)
    t = [(float(r["ms"]) - float(rows[0]["ms"])) / 1000 for r in rows]
    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(12, 9))
    for a, axis in zip(ax, ["roll", "pitch"]):
        for name in FILTERS:
            a.plot(t, [float(r[axis + "_" + name]) for r in rows], label=name, linewidth=1)
        a.set_ylabel(axis + " (deg)")
        a.legend(loc="upper right", ncol=5)
        a.grid(True)
    for k in ["ax", "ay", "az"]:
        ax[2].plot(t, [float(r[k]) for r in rows], label=k, linewidth=1)
    ax[2].set_ylabel("m/s^2")
    ax[2].set_xlabel("s")
    ax[2].legend(loc="upper right", ncol=3)
    ax[2].grid(True)
    fig.suptitle(os.path.basename(path))
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=120)
        print("->", save)
    else:
        plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--record", type=float, metavar="GIAY")
    ap.add_argument("--port")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--save", metavar="PNG", help="luu anh thay vi mo cua so")
    a = ap.parse_args()
    if bool(a.record) == bool(a.csv):
        ap.error("chon mot trong hai: --record GIAY hoac file csv")
    path = record(a.record, a.port) if a.record else a.csv
    if a.replay:
        path = replay(path)
    plot(path, a.save)


if __name__ == "__main__":
    main()
