#!/usr/bin/env python3
r"""
Web test 1 ben chan (3 hoac 6 servo) + MPU6500 + Man ST7789.
Ho tro ca ST-Link (mac dinh, khong can cap USB) lan USB-C Serial (--serial COMx).

Chay tren Windows (PowerShell):
  C:\Users\ADMIN\.platformio\penv\Scripts\python.exe firmware\leg_test\tools\web_test.py --open
Hoac qua cong COM USB-C (khong can ST-Link):
  C:\Users\ADMIN\.platformio\penv\Scripts\python.exe firmware\leg_test\tools\web_test.py --serial COM5 --open
Hoac noi THANG ZLink (cap USB-serial CH340 vao bus servo, khong can STM32):
  C:\Users\ADMIN\.platformio\penv\Scripts\python.exe firmware\leg_test\tools\web_test.py --direct COM3 --open
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import queue
import re
import struct
import subprocess
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import rear_legs

HERE = os.path.dirname(os.path.abspath(__file__))
FW_ROOT = os.path.dirname(HERE)
ELF_STLINK = os.path.join(FW_ROOT, ".pio", "build", "stlink", "firmware.elf")
ELF_DFU = os.path.join(FW_ROOT, ".pio", "build", "dfu", "firmware.elf")

MBOX_MAGIC, MBOX_IN_SIZE, MBOX_OUT_SIZE = 0x5E2B0001, 128, 4096
IN_HEAD, OUT_HEAD, IN_BUF, OUT_BUF = 4, 12, 16, 16 + MBOX_IN_SIZE

WEB_MAGIC, MAXS, RING = 0x4C454731, 12, 128
HDR = struct.Struct("<7I6i3f6f9f24s20s44s")
JOINT = struct.Struct("<9i2f4I")
SAMPLE = struct.Struct("<I3i")
RING_OFF = HDR.size + MAXS * JOINT.size
WEB_SIZE = RING_OFF + RING * SAMPLE.size
assert HDR.size == 212 and JOINT.size == 60 and RING_OFF == 932 and WEB_SIZE == 2980

CMD_RE = re.compile(
    r"^(scan( \d{1,3})?|side (L|R|\d{1,3}( \d{1,3}){5})|leg (FL|FR|RL|RR|\d{1,3} \d{1,3} \d{1,3})|"
    r"check|checkone \d{1,3}|sweepfull \d{1,3}|info \d{1,3}|pmod \d{1,3} [1-8]|mode270 \d{1,3}|"
    r"spin \d{1,3} \d{3,4}( \d{1,4})?|goto \d{1,3} \d{1,3}(\.\d+)?( \d{1,4})?|"
    r"raw #[0-9A-Za-z+\-.!]{1,32}|"
    r"gait|tilt|home|zero|release|stop|page|imucal|"
    r"jog \d{1,3} -?\d{1,2}(\.\d+)?|dir \d{1,3} -?1|"
    r"amp \d{1,2}(\.\d+)?|freq \d(\.\d+)?|"
    r"rear (ref|checked|cool|home|heat [01]|hold (33|100)|(dir|range) [0-5]|run (script|(squat|par|walk) -?\d{1,2} \d{1,2} [01](\.\d+)? \d{1,2}))|"
    r"imumap [+-][xyz] [+-][xyz] [+-][xyz]|setid \d{1,3} \d{1,3})$"
)


def decode_cstr(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


def find_elf() -> str:
    avail = [p for p in (ELF_STLINK, ELF_DFU) if os.path.exists(p)]
    if avail:
        return max(avail, key=os.path.getmtime)
    raise RuntimeError("Chua thay firmware.elf. Hay chay: pio run -d firmware\\leg_test -e stlink")


def find_nm() -> str:
    pats = [
        os.path.expanduser("~/.platformio/packages/toolchain-gccarmnoneeabi*/bin/arm-none-eabi-nm.exe"),
        os.path.expanduser("~/.platformio/packages/toolchain-gccarmnoneeabi*/bin/arm-none-eabi-nm"),
    ]
    for pat in pats:
        hits = glob.glob(pat)
        if hits:
            return hits[0]
    raise RuntimeError("Thieu toolchain-gccarmnoneeabi (arm-none-eabi-nm)")


def find_h5_pack() -> str | None:
    p = os.path.expanduser("~/.platformio/packs/Keil.STM32H5xx_DFP.2.3.1.pack")
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.expanduser("~/.platformio/packs/*STM32H5*.pack"))
    return hits[0] if hits else None


def elf_symbols(*names: str) -> dict[str, int]:
    nm = find_nm()
    elf = find_elf()
    out: dict[str, int] = {}
    want = set(names)
    for line in subprocess.check_output([nm, elf], text=True).splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[2] in want:
            out[parts[2]] = int(parts[0], 16)
    missing = want - set(out)
    if missing:
        raise RuntimeError(f"Khong thay symbol {missing} trong {elf}. Hay nap lai firmware!")
    return out


class Mailbox:
    def __init__(self, target, addr: int):
        self.t, self.addr = target, addr
        if target.read32(addr) != MBOX_MAGIC:
            raise RuntimeError("Board khong chay firmware leg_test ban moi. Hay nap lai: pio run -d firmware\\leg_test -e stlink -t upload")
        self.tail = target.read32(addr + OUT_HEAD)

    def history(self):
        self.tail = max(0, self.tail - MBOX_OUT_SIZE)

    def send(self, line: str):
        head = self.t.read32(self.addr + IN_HEAD)
        for b in (line + "\n").encode("ascii", "replace")[:MBOX_IN_SIZE]:
            self.t.write8(self.addr + IN_BUF + (head % MBOX_IN_SIZE), b)
            head += 1
        self.t.write32(self.addr + IN_HEAD, head & 0xFFFFFFFF)
        self.t.flush()

    def receive(self) -> str:
        head = self.t.read32(self.addr + OUT_HEAD)
        if head < self.tail:
            self.tail = 0
        self.tail = max(self.tail, head - MBOX_OUT_SIZE)
        data = bytearray()
        while self.tail < head:
            off = self.tail % MBOX_OUT_SIZE
            n = min(head - self.tail, MBOX_OUT_SIZE - off)
            data += bytes(self.t.read_memory_block8(self.addr + OUT_BUF + off, n))
            self.tail += n
        return data.decode("utf-8", "replace")


class BaseLink(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.jobs: queue.Queue[str] = queue.Queue()
        self.error = "dang ket noi..."
        self.epoch = 0
        self.seq = 0
        self.up = 0
        self.mode = 0
        self.page = 0
        self.busy = ""
        self.side = ""
        self.note = ""
        self.volt = -1.0
        self.amp = 16.0
        self.freq = 1.5
        self.imu = {}
        self.joints = []
        self.samples = deque(maxlen=2500)
        self.log = deque(maxlen=200)
        self.sent_at = 0.0

    def state(self, since: int, epoch: int) -> dict:
        with self.lock:
            if epoch != self.epoch:
                since = 0
            return {
                "error": self.error,
                "epoch": self.epoch,
                "seq": self.seq,
                "up": self.up,
                "mode": self.mode,
                "page": self.page,
                "busy": self.busy,
                "side": self.side,
                "note": self.note,
                "volt": self.volt,
                "amp": self.amp,
                "freq": self.freq,
                "imu": self.imu,
                "joints": self.joints,
                "samples": [s for s in self.samples if s[0] > since],
                "log": list(self.log),
            }

    def submit(self, cmd: str) -> bool:
        with self.lock:
            if self.error:
                return False
            if cmd not in ("stop", "release"):
                min_gap = 0.05 if cmd.startswith("goto ") else 0.25
                if self.busy or time.time() - self.sent_at < min_gap:
                    return False
                self.sent_at = time.time()
        self.jobs.put(cmd)
        return True

    def _clear_jobs(self):
        while not self.jobs.empty():
            self.jobs.get_nowait()

    def _push_log(self, lines: list[str], partial: str) -> str:
        with self.lock:
            for ln in lines:
                s = ln.rstrip("\r")
                if s and s != ">":
                    self.log.append(s)
        return partial


class StLinkWorker(BaseLink):
    def run(self):
        from pyocd.core.helpers import ConnectHelper

        self.error = "dang tim ST-Link..."
        pack = find_h5_pack()
        opts = {"connect_mode": "attach", "frequency": 4000000, "resume_on_disconnect": False}
        if pack:
            opts["pack"] = pack

        while True:
            try:
                syms = elf_symbols("g_mbox", "g_web")
                with ConnectHelper.session_with_chosen_probe(
                    blocking=False,
                    return_first=True,
                    target_override="stm32h523cetx",
                    options=opts,
                ) as s:
                    if s is None:
                        raise RuntimeError("Khong thay ST-Link (kiem tra driver WinUSB / cap USB)")
                    self._serve(s.target, syms["g_mbox"], syms["g_web"])
            except Exception as e:
                with self.lock:
                    self.error = str(e) or type(e).__name__
                    self.busy = ""
                self._clear_jobs()
                time.sleep(1.8)

    @staticmethod
    def _read_bytes(t, addr: int, size: int) -> bytes:
        words = t.read_memory_block32(addr, size // 4)
        return struct.pack(f"<{len(words)}I", *words)

    def _serve(self, t, mbox_addr: int, web_addr: int):
        box = Mailbox(t, mbox_addr)
        if t.read32(web_addr) != WEB_MAGIC or t.read32(web_addr + 4) != WEB_SIZE:
            raise RuntimeError("Firmware tren board chua co WebSnap (hay nap lai leg_test ban moi).")
        box.history()
        head = max(0, t.read32(web_addr + 24) - RING)
        partial = ""
        last_up = 0
        with self.lock:
            self.epoch += 1
            self.samples.clear()
            self.log.clear()
            self.error = ""

        while True:
            while not self.jobs.empty():
                cmd = self.jobs.get_nowait()
                if cmd in ("stop", "release"):
                    box.send("x")
                    time.sleep(0.15)
                    box.send("release")
                else:
                    box.send(cmd)

            partial += box.receive()
            *lines, partial = partial.split("\n")
            if lines:
                self._push_log(lines, partial)

            raw = self._read_bytes(t, web_addr, RING_OFF)
            vals = HDR.unpack_from(raw)
            magic, _, up, mode, page, count, new_head = vals[:7]
            if magic != WEB_MAGIC or up < last_up:
                raise RuntimeError("Board vua reset, dang ket noi lai...")
            last_up = up

            imu_ok, cal_done, imu_hz, ax0, ax1, ax2 = vals[7:13]
            volt, amp, freq = vals[13:16]
            roll_d, pitch_d, kf_r, kf_p, yaw_dps, acc_g = vals[16:22]
            acc = list(vals[22:25])
            gyro = list(vals[25:28])
            grav = list(vals[28:31])
            busy = decode_cstr(vals[31])
            side = decode_cstr(vals[32])
            note = decode_cstr(vals[33])

            joints = []
            for i in range(min(count, MAXS)):
                jid, leg_idx, role, jdir, zero, active, pos, target, torque, temp_c, jv, seen, ok, fail, lat = (
                    JOINT.unpack_from(raw, HDR.size + i * JOINT.size)
                )
                joints.append({
                    "id": jid, "leg": leg_idx, "role": role, "dir": jdir, "zero": zero, "active": bool(active),
                    "pos": pos, "target": target, "torque": torque,
                    "temp": round(temp_c, 1) if temp_c >= 0 else None,
                    "volt": round(jv, 2) if jv > 0 else None,
                    "age": round((up - seen) / 1000.0, 2) if seen else None,
                    "ok": ok, "fail": fail, "latUs": lat,
                })

            new_samples = []
            if new_head > head:
                head = max(head, new_head - RING)
                while head < new_head:
                    off = (head % RING) * SAMPLE.size
                    ms, sid, spos, stgt = SAMPLE.unpack_from(self._read_bytes(t, web_addr + RING_OFF + off, SAMPLE.size))
                    if ms:
                        new_samples.append((ms, sid, spos, stgt))
                    head += 1

            with self.lock:
                self.error = ""
                self.up, self.mode, self.page = up, mode, page
                self.busy, self.side, self.note = busy, side, note
                self.volt, self.amp, self.freq = volt, amp, freq
                self.imu = {
                    "ok": bool(imu_ok), "cal": bool(cal_done), "hz": imu_hz,
                    "axis": [ax0, ax1, ax2],
                    "roll": roll_d, "pitch": pitch_d, "kfRoll": kf_r, "kfPitch": kf_p,
                    "yawRate": yaw_dps, "accG": acc_g, "acc": acc, "gyro": gyro, "grav": grav,
                }
                self.joints = joints
                for ms, sid, spos, stgt in new_samples:
                    self.seq += 1
                    self.samples.append((self.seq, ms, sid, spos, stgt))
            time.sleep(0.08)


class SerialWorker(BaseLink):
    def __init__(self, port: str, baud: int = 115200):
        super().__init__()
        self.port = port
        self.baud = baud
        self.error = f"dang mo {port}..."

    def _pick_port(self) -> str:
        if self.port != "auto":
            return self.port
        from serial.tools import list_ports

        for p in list_ports.comports():
            if p.vid == 0x0483 or "USB Serial" in (p.description or "") or "CDC" in (p.description or ""):
                return p.device
        raise RuntimeError("Khong tim thay cong USB Serial STM32 (cam cap USB-C vao board)")

    def run(self):
        import serial

        while True:
            try:
                dev = self._pick_port()
                with serial.Serial(dev, self.baud, timeout=0.05) as ser:
                    with self.lock:
                        self.epoch += 1
                        self.error = ""
                        self.samples.clear()
                        self.log.clear()
                    buf = ""
                    last_stat = 0.0
                    while True:
                        while not self.jobs.empty():
                            cmd = self.jobs.get_nowait()
                            if cmd in ("stop", "release"):
                                ser.write(b"x\n")
                                time.sleep(0.15)
                                ser.write(b"release\n")
                            else:
                                ser.write((cmd + "\n").encode("ascii", "replace"))
                            ser.flush()
                        now = time.time()
                        if self.mode == 0 and now - last_stat >= 0.12:
                            last_stat = now
                            ser.write(b"webstat\n")
                        raw = ser.read(ser.in_waiting or 1)
                        if raw:
                            buf += raw.decode("utf-8", "replace")
                            while "\n" in buf:
                                ln, buf = buf.split("\n", 1)
                                s = ln.strip()
                                if s.startswith("@@"):
                                    self._parse_stat(s[2:])
                                elif s and s != ">":
                                    with self.lock:
                                        self.log.append(s)
            except Exception as e:
                with self.lock:
                    self.error = str(e) or type(e).__name__
                    self.busy = ""
                self._clear_jobs()
                time.sleep(1.5)

    def _parse_stat(self, payload: str):
        d = json.loads(payload)
        im = d["imu"]
        joints = []
        new_samp = []
        up = d["up"]
        for row in d["j"]:
            jid, leg_idx, role, jdir, zero, active, pos, target, torque, temp_c, jv, ok, fail = row
            joints.append({
                "id": jid, "leg": leg_idx, "role": role, "dir": jdir, "zero": zero, "active": bool(active),
                "pos": pos, "target": target, "torque": torque,
                "temp": temp_c if temp_c >= 0 else None,
                "volt": jv if jv > 0 else None, "age": 0.0, "ok": ok, "fail": fail, "latUs": 0,
            })
            if pos >= 0:
                new_samp.append((up, jid, pos, target))
        with self.lock:
            self.error = ""
            self.up, self.mode, self.page = up, d["mode"], d["page"]
            self.side, self.volt, self.amp, self.freq = d["side"], d["volt"], d["amp"], d["freq"]
            self.busy = "" if d["mode"] == 0 else f"mode {d['mode']}"
            self.imu = {
                "ok": bool(im[0]), "cal": bool(im[1]), "hz": im[2],
                "roll": im[3], "pitch": im[4], "kfRoll": im[5], "kfPitch": im[6],
                "yawRate": im[7], "accG": im[8], "acc": im[9], "gyro": im[10], "grav": im[11], "axis": im[12],
            }
            self.joints = joints
            for ms, sid, spos, stgt in new_samp:
                self.seq += 1
                self.samples.append((self.seq, ms, sid, spos, stgt))


ZL_PER_DEG = 2000.0 / 270.0
ZL_POS_MIN, ZL_POS_MAX = 500, 2500
ZL_POS_TOL = 28
HOT_C, HOT_RISE = 80.0, 35.0    # nguong ngat; do tang cho phep khi da bam "Servo deu nguoi"


def zl_parse_pos(s: str, sid: int):
    head = f"#{sid:03d}"
    i = s.find(head)
    while i >= 0:
        p = s[i + 4:]
        if p[:1] == "P" and len(p) >= 6 and p[1:5].isdigit() and p[5] == "!":
            v = int(p[1:5])
            if 0 <= v <= 3000:
                return v
        i = s.find(head, i + 4)
    return None


def zl_parse_tv(s: str, sid: int):
    """Tra ve (nhiet do F, volt) tu cau tra loi PRTV, hoac None."""
    head = f"#{sid:03d}"
    i = s.find(head)
    while i >= 0:
        p = s[i + 4:]
        i = s.find(head, i + 4)
        if p.startswith("PRTV"):
            continue
        end = p.find("!")
        if end < 0:
            continue
        mt = re.search(r"T(-?\d+(?:\.\d+)?)", p[:end])
        mv = re.search(r"V(\d+(?:\.\d+)?)", p[:end])
        if not mt or not mv:
            continue
        a, b = float(mt[1]), float(mv[1])
        if b > 100:
            b /= 1000.0
        elif b > 20:
            b /= 10.0
        if 0 <= a <= 300 and 3 <= b <= 20:
            return a, b
    return None


class DirectWorker(BaseLink):
    """Noi THANG qua ZLink (cap USB-serial CH340 noi bus servo), khong can mach STM32.
    Dung giao thuc ASCII ZL giong firmware/leg_test, cung giao dien web."""

    def __init__(self, port: str, baud: int = 115200):
        super().__init__()
        self.port = port
        self.baud = baud
        self.error = f"dang mo {port}..."
        self.slots: dict[int, dict] = {}
        self.t0 = time.time()
        self.abort = False
        self.ser = None
        self.amp = 16.0
        self.freq = 1.5
        self.side = "CHUA CHON"
        self.note = ""
        self._busy_label = ""
        self.heat_off = False       # cong tac bo qua nhiet do; tu bat lai bao ve khi mo lai chuong trinh
        self.rear = rear_legs.Rear(self)

    # ----- API cho handler -----
    def state(self, since: int, epoch: int) -> dict:
        return {**super().state(since, epoch), "rear": self.rear.c, "heatOff": self.heat_off}

    def submit(self, cmd: str) -> bool:
        if cmd in ("stop", "release"):
            self.abort = True
        return super().submit(cmd)

    # ----- tien ich -----
    def _say(self, text: str):
        with self.lock:
            self.log.append(text)

    def _publish(self):
        now = time.time()
        js = []
        for s in sorted(self.slots.values(), key=lambda x: x["id"]):
            js.append({
                "id": s["id"], "leg": s["leg"], "role": s["role"], "dir": s["dir"], "zero": s["zero"],
                "active": s["active"], "pos": s["pos"], "target": s["target"], "torque": s["torque"],
                "temp": s["temp"], "volt": s["volt"],
                "age": round(now - s["seen"], 2) if s["seen"] else None,
                "ok": s["ok"], "fail": s["fail"], "latUs": s["lat"],
            })
        with self.lock:
            self.joints = js
            self.up = int((now - self.t0) * 1000)
            self.busy = self._busy_label
            self.mode = 1 if self._busy_label else 0
            self.error = ""

    def _xfer(self, cmd: str, timeout: float = 0.06) -> str:
        ser = self.ser
        ser.reset_input_buffer()
        ser.write(cmd.encode("ascii", "replace"))
        ser.flush()
        t0 = time.time()
        buf = ""
        while time.time() - t0 < timeout:
            raw = ser.read(ser.in_waiting or 1)
            if raw:
                buf += raw.decode("ascii", "replace")
                if "!" in buf.replace(cmd, "", 1):
                    break
        time.sleep(0.003)
        return buf.replace(cmd, "", 1)

    def _send(self, cmd: str):
        self.ser.write(cmd.encode("ascii"))
        self.ser.flush()

    def _slot(self, sid: int) -> dict:
        s = self.slots.get(sid)
        if s is None:
            role, leg = -1, -1
            if 1 <= sid <= 12:
                role = (sid - 1) % 3
                leg = 0 if 4 <= sid <= 9 else 1    # ID 1-3 = RL, 4-6 = FR, 7-9 = FL, 10-12 = RR
            s = {"id": sid, "leg": leg, "role": role, "dir": 1, "zero": 1500, "active": False,
                 "pos": -1, "target": -1, "torque": -1, "temp": None, "tempF": None, "volt": None,
                 "seen": 0.0, "rtv": 0.0, "ok": 0, "fail": 0, "lat": 0}
            self.slots[sid] = s
        return s

    def _read_pos(self, sid: int, tries: int = 3, timeout: float = 0.05):
        s = self._slot(sid)
        for _ in range(tries):
            t0 = time.time()
            p = zl_parse_pos(self._xfer(f"#{sid:03d}PRAD!", timeout), sid)
            if p is not None:
                s["pos"], s["seen"] = p, time.time()
                s["ok"] += 1
                s["lat"] = int((time.time() - t0) * 1e6)
                with self.lock:
                    self.seq += 1
                    self.samples.append((self.seq, int((time.time() - self.t0) * 1000), sid, p, s["target"]))
                return p
            time.sleep(0.004)
        s["fail"] += 1
        return None

    def _read_tv(self, sid: int):
        s = self._slot(sid)
        s["rtv"] = time.time()
        r = zl_parse_tv(self._xfer(f"#{sid:03d}PRTV!", 0.07), sid)
        if r:
            s["tempF"], s["volt"] = r[0], r[1]
            s["temp"] = round((r[0] - 32.0) * 5.0 / 9.0, 1)
            s["seen"] = time.time()
            with self.lock:
                self.volt = r[1]
        return r

    def _move(self, s: dict, tgt: int, ms: int):
        tgt = max(ZL_POS_MIN, min(ZL_POS_MAX, int(tgt)))
        ms = max(0, min(9999, int(ms)))
        s["target"] = tgt
        self._send(f"#{s['id']:03d}P{tgt:04d}T{ms:04d}!")

    def _engage(self, s: dict) -> bool:
        if s["torque"] != 1:
            self._send(f"#{s['id']:03d}PULR!")
            s["torque"] = 1
            time.sleep(0.008)
        return True

    def _release_all(self):
        ids = sorted(self.slots) or list(range(0, 21))
        for sid in ids:
            self._send(f"#{sid:03d}PDST!")
            time.sleep(0.002)
            self._send(f"#{sid:03d}PULK!")
            time.sleep(0.002)
        for s in self.slots.values():
            s["torque"] = 0
            s["target"] = -1
        self.ser.reset_input_buffer()

    def _wait(self, sec: float) -> bool:
        t_end = time.time() + sec
        while time.time() < t_end:
            if self.abort:
                return False
            time.sleep(0.02)
        return True

    def _hot(self, s: dict) -> bool:
        # Cam bien nhiet cua cac servo lech nhau va doi theo dien ap: da xac nhan nguoi thi tinh theo do tang
        if self.heat_off:
            return False
        lim = HOT_C if s.get("cold") is None else s["cold"] + HOT_RISE
        return s["temp"] is not None and s["temp"] >= lim

    def _active(self, n: int = 6):
        act = [s for s in sorted(self.slots.values(), key=lambda x: x["id"]) if s["active"]][:n]
        return act or sorted(self.slots.values(), key=lambda x: x["id"])[:n]

    def _select_auto(self):
        ids = sorted(self.slots)
        for s in self.slots.values():
            s["active"] = False
        for sid in ids[:6]:
            self.slots[sid]["active"] = True
        self.side = f"{min(len(ids), 6)} SERVO" if ids else "CHUA CHON"

    def _select_custom(self, ids, two_legs: bool, label: str):
        for s in self.slots.values():
            s["active"] = False
        for k, sid in enumerate(ids):
            s = self._slot(sid)
            s["active"] = True
            s["role"] = k % 3
            s["leg"] = (k // 3) if two_legs else 0
        self.side = label

    # ----- cac lenh -----
    def _scan(self, max_id: int, quiet: bool = False):
        if not quiet:
            self._say(f"Dang quet servo ID 0..{max_id} (ZLink {self.port})...")
        found = 0
        for sid in range(0, max_id + 1):
            if self.abort:
                break
            p = zl_parse_pos(self._xfer(f"#{sid:03d}PRAD!", 0.045), sid)
            if p is None:
                continue
            s = self._slot(sid)
            s["pos"], s["seen"] = p, time.time()
            s["ok"] += 1
            self._read_tv(sid)
            found += 1
            if not quiet:
                d_abs = (p - ZL_POS_MIN) / ZL_PER_DEG
                tf = f"{s['tempF']:.0f}F ({s['temp']:.0f}C)" if s["temp"] is not None else "?"
                self._say(f"  ID {sid:2d}: pos={p:4d} ({d_abs:.1f} deg)  {tf}  {s['volt'] or 0:.2f}V")
            self._publish()
        if found:
            self._select_auto()
        if not quiet:
            self._say(f"Ket qua scan: {found} servo. Active group: {self.side}")
            if not found:
                self._say("Khong thay servo nao -> kiem tra nguon servo 6-8.4V, GND chung, day ZLink, baud 115200.")
        self._publish()

    def _goto(self, sid: int, deg: float, ms: int):
        s = self._slot(sid)
        if self._hot(s):
            return self._say(f"QUA NHIET ID {sid} ({s['tempF']:.0f}F) -> HUY.")
        deg = max(0.0, min(270.0, deg))
        tgt = ZL_POS_MIN + round(deg * ZL_PER_DEG)
        if s["torque"] != 1:
            cur = self._read_pos(sid, tries=2, timeout=0.05)
            if cur is None:
                return self._say(f"LOI: ID {sid} khong doc duoc PRAD -> HUY (khong cap luc).")
            self._send(f"#{sid:03d}PULR!")
            s["torque"] = 1
            time.sleep(0.008)
            self._move(s, cur, 200)
            time.sleep(0.08)
        cur_pos = s["pos"] if s["pos"] >= 0 else tgt
        delta_deg = abs(tgt - cur_pos) / ZL_PER_DEG
        # Scale move time gently on large jumps to prevent current spikes & CH340 USB brownout at ~6V
        min_ms = int(min(1500, 120 + delta_deg * 8.0))
        ms = max(min_ms, min(4000, ms))
        self._move(s, tgt, ms)
        if self.jobs.empty():
            time.sleep(0.004)
            self._read_pos(sid, tries=1, timeout=0.04)

    def _engage_group(self, group) -> dict | None:
        start = {}
        for s in group:
            p = self._read_pos(s["id"])
            if p is None:
                self._say(f"LOI: ID {s['id']} khong doc duoc PRAD -> HUY (khong quay).")
                return None
            start[s["id"]] = p
            self._read_tv(s["id"])
            if self._hot(s):
                self._say(f"CANH BAO: ID {s['id']} qua nhiet {s['tempF']:.0f}F -> HUY.")
                return None
            self._say(f"  ID {s['id']}: pos={p} ({(p - ZL_POS_MIN) / ZL_PER_DEG:.1f} deg abs), "
                      f"{s['tempF'] or 0:.0f}F, {s['volt'] or 0:.2f}V")
        for s in group:
            self._send(f"#{s['id']:03d}PULR!")
            s["torque"] = 1
            time.sleep(0.008)
        for s in group:
            self._move(s, start[s["id"]], 350)
        if not self._wait(0.42):
            self._release_all()
            self._say("Da dung theo yeu cau, da nha luc.")
            return None
        return start

    def _move_verify(self, s: dict, tgt: int, ms: int) -> bool:
        self._move(s, tgt, ms)
        if not self._wait(ms / 1000.0 + 0.26):
            return False
        p = self._read_pos(s["id"])
        self._publish()
        if p is None:
            self._say(f"  ID {s['id']} -> {tgt}: MAT PHAN HOI")
            return False
        ok = abs(p - tgt) <= ZL_POS_TOL
        self._say(f"  ID {s['id']}: tgt={tgt} doc={p} (lech {p - tgt:+d} cnts) {'OK' if ok else '<-- LECH'}")
        return ok

    def _check(self, group, label: str):
        self._say(f"== {label} ({len(group)} servo, +/-{self.amp:.0f} deg) ==")
        start = self._engage_group(group)
        if start is None:
            return
        all_ok = True
        for s in group:
            if self.abort:
                break
            d = 12.0 if (s["role"] == 0 and self.amp > 12.0) else self.amp
            delta = round(d * ZL_PER_DEG)
            p0 = start[s["id"]]
            self._say(f"Khop ID {s['id']}:")
            all_ok &= self._move_verify(s, max(ZL_POS_MIN, p0 - delta), 700)
            all_ok &= self._move_verify(s, min(ZL_POS_MAX, p0 + delta), 850)
            all_ok &= self._move_verify(s, p0, 700)
        was_abort = self.abort
        self._release_all()
        self.abort = False
        self._say("== DA DUNG & NHA LUC ==" if was_abort else ("== CHECK DAT 100% (da nha luc) ==" if all_ok else "== CO LOI LECH / MAT KET NOI =="))

    def _sweepfull(self, sid: int):
        s = self._slot(sid)
        self._say(f"== QUET FULL 10..260 DEG ID {sid} (CHI DUNG KHI THAO ROI!) ==")
        if self._engage_group([s]) is None:
            return
        cnt = lambda d: ZL_POS_MIN + round(d * ZL_PER_DEG)
        ok = self._move_verify(s, cnt(10), 1600)
        ok &= self._move_verify(s, cnt(260), 2400)
        ok &= self._move_verify(s, cnt(135), 1600)
        self._release_all()
        self.abort = False
        self._say("== QUET FULL 270 OK (da nha luc) ==" if ok else "== QUET FULL CO LECH / CHAM GIOI HAN ==")

    def _jog(self, sid: int, deg: float):
        if abs(deg) > 25.0:
            return self._say("An toan: jog trong [-25, +25] deg.")
        s = self._slot(sid)
        p0 = self._read_pos(sid)
        if p0 is None:
            return self._say(f"ID {sid} khong phan hoi.")
        self._engage(s)
        tgt = max(ZL_POS_MIN, min(ZL_POS_MAX, p0 + round(s["dir"] * deg * ZL_PER_DEG)))
        self._move(s, tgt, 600)
        self._wait(0.9)
        p1 = self._read_pos(sid)
        self._say(f"JOG ID {sid} {deg:+.1f} deg: {p0} -> {tgt} (doc={p1}). Neu nguoc chieu URDF: 'dir {sid} {-s['dir']}'")
        self._release_all()
        self.abort = False

    def _spin(self, sid: int, pwm: int, ms: int):
        s = self._slot(sid)
        pwm = max(ZL_POS_MIN, min(ZL_POS_MAX, pwm))
        ms = max(150, min(6000, ms))
        self._say(f"== TEST QUAY 360 ID {sid}: pwm={pwm} trong {ms} ms (nhan Dung de ngat!) ==")
        self._send(f"#{sid:03d}PULR!")
        s["torque"] = 1
        time.sleep(0.005)
        self._move(s, pwm, 0)
        first = self._read_pos(sid, timeout=0.06)
        last = first
        t_end = time.time() + ms / 1000.0
        while time.time() < t_end and not self.abort:
            p = self._read_pos(sid, tries=1, timeout=0.05)
            if p is not None:
                last = p
            self._publish()
            time.sleep(0.025)
        self._move(s, 1500, 0)
        time.sleep(0.02)
        self._release_all()
        self.abort = False
        self._say(f"Xong SPIN 360 ID {sid} (pos {first} -> {last}). Neu khong quay: xem 'info {sid}' hoac thu 'pmod {sid} 7'.")

    def _info(self, sid: int):
        self._say(f"== INFO SERVO ID {sid} ==")
        for op in ("PRAD", "PMOD", "PVER", "PRTV", "PSTB"):
            self._say(f"  {op} -> '{self._xfer(f'#{sid:03d}{op}!', 0.12).strip()}'")

    def _pmod(self, sid: int, mode: int):
        q = f"#{sid:03d}PMOD{mode}!"
        self._say(f"Gui {q} -> '{self._xfer(q, 0.2).strip()}'")
        time.sleep(0.08)
        self._say(f"Doc lai PMOD -> '{self._xfer(f'#{sid:03d}PMOD!', 0.1).strip()}'")

    def _do(self, cmd: str):
        a = cmd.split()
        c = a[0]
        if c == "scan":
            self._scan(int(a[1]) if len(a) > 1 else 20)
        elif c in ("stop", "release"):
            self._release_all()
            self.abort = False
            self._say("Da nha luc.")
        elif c == "rear":
            self.rear.cmd(a[1:])
        elif c == "goto":
            self._goto(int(a[1]), float(a[2]), int(a[3]) if len(a) > 3 else 120)
        elif c == "jog":
            self._jog(int(a[1]), float(a[2]))
        elif c == "check":
            self._check(self._active(6), "CHECK TUNG KHOP")
        elif c == "checkone":
            self._check([self._slot(int(a[1]))], f"CHECK 1 SERVO ID {a[1]}")
        elif c == "sweepfull":
            self._sweepfull(int(a[1]))
        elif c == "spin":
            self._spin(int(a[1]), int(a[2]), int(a[3]) if len(a) > 3 else 2000)
        elif c == "info":
            self._info(int(a[1]))
        elif c == "pmod":
            self._pmod(int(a[1]), int(a[2]))
        elif c == "mode270":
            sid = int(a[1])
            self._send(f"#{sid:03d}P1500T0000!")
            time.sleep(0.02)
            self._pmod(sid, 1)
            self._release_all()
            self._say(f"Da dua ID {sid} ve che do goc 270 (PMOD1) & nha luc.")
        elif c == "raw":
            self._say(f"raw -> '{self._xfer(cmd[4:].strip(), 0.12).strip()}'")
        elif c == "dir":
            s = self._slot(int(a[1]))
            s["dir"] = -1 if int(a[2]) < 0 else 1
            self._say(f"ID {s['id']} dir = {s['dir']:+d}")
        elif c == "zero":
            for s in self._active(6):
                p = self._read_pos(s["id"])
                if p is not None:
                    s["zero"] = p
                self._say(f"  ID {s['id']} zero = {s['zero']}")
            self.note = "DA LAY MOC 0!"
        elif c == "home":
            group = self._active(6)
            start = self._engage_group(group)
            if start is not None:
                for s in group:
                    self._move(s, s["zero"], 1000)
                self._wait(1.3)
                for s in group:
                    self._say(f"  ID {s['id']} -> zero {s['zero']} (doc {self._read_pos(s['id'])})")
                self._release_all()
                self._say("Da dua ve zero va nha luc.")
            self.abort = False
        elif c == "leg":
            if len(a) == 2:
                base = {"FL": 7, "FR": 4, "RL": 1, "RR": 10}[a[1].upper()]
                ids, label = [base, base + 1, base + 2], a[1].upper()
            else:
                ids, label = [int(x) for x in a[1:4]], "1 CHAN (3)"
            self._select_custom(ids, False, label)
            self._say(f"Active 1 chan {label}: {ids}")
        elif c == "side":
            if len(a) == 2:
                ids = [7, 8, 9, 1, 2, 3] if a[1].upper() == "L" else [4, 5, 6, 10, 11, 12]
                label = "BEN TRAI" if a[1].upper() == "L" else "BEN PHAI"
            else:
                ids, label = [int(x) for x in a[1:7]], "1 BEN (6)"
            self._select_custom(ids, True, label)
            self._say(f"Active: {label} {ids}")
        elif c == "amp":
            self.amp = max(5.0, min(40.0, float(a[1])))
            self._say(f"amp = {self.amp:.1f} deg")
        elif c == "freq":
            self.freq = max(0.5, min(3.0, float(a[1])))
            self._say(f"freq = {self.freq:.2f} Hz")
        elif c == "setid":
            q = f"#{int(a[1]):03d}PID{int(a[2]):03d}!"
            self._say(f"Gui {q} -> '{self._xfer(q, 0.25).strip()}' (chi cam 1 servo khi doi ID!)")
        else:
            self._say(f"'{c}' can firmware STM32 (IMU/gait) - khong co o che do ZLink truc tiep.")

    def _idle_step(self, state: dict):
        sl = sorted(self.slots)
        if not sl:
            if time.time() - state["scan"] > 3.0:
                state["scan"] = time.time()
                self._scan(20, quiet=True)
            return
        sid = sl[state["i"] % len(sl)]
        state["i"] += 1
        s = self.slots[sid]
        if time.time() - s["rtv"] >= 1.5:
            self._read_tv(sid)
            if s["torque"] == 1 and self._hot(s):
                self._release_all()
                self.note = "QUA NHIET -> NHA LUC!"
                self._say(f"QUA NHIET ID {sid} ({s['tempF']:.0f}F) -> da nha luc.")
        else:
            self._read_pos(sid, tries=1, timeout=0.04)

    def _serve(self, ser):
        self.ser = ser
        self.abort = False
        self.t0 = time.time()
        with self.lock:
            self.epoch += 1
            self.samples.clear()
            self.error = ""
        self._say(f"[ZLink] da mo {self.port} @ {self.baud}")
        for s in self.slots.values():
            s["torque"] = 0
            s["target"] = -1
        self._release_all()
        self._busy_label = "scan"
        self._scan(20)
        self._busy_label = ""
        state = {"i": 0, "scan": time.time()}
        while True:
            if not self.jobs.empty():
                cmd = self.jobs.get_nowait()
                if self.abort and cmd not in ("stop", "release"):
                    continue  # a stop is queued behind this command: skip straight to it
                is_move = cmd.startswith(("goto ", "jog "))
                self._busy_label = "" if is_move else cmd
                try:
                    self._do(cmd)
                except Exception as e:
                    self._say(f"LOI khi chay '{cmd}': {e}")
                self._busy_label = ""
            else:
                self._idle_step(state)
                time.sleep(0.08)
            self._publish()

    def _resolve_port(self) -> str:
        from serial.tools import list_ports

        ports = list(list_ports.comports())
        names = [p.device for p in ports]
        if self.port in names:
            return self.port
        ch340 = [p.device for p in ports if p.vid == 0x1A86]
        if ch340:
            self.port = ch340[0]
            return self.port
        return self.port

    def run(self):
        import serial

        while True:
            try:
                dev = self._resolve_port()
                with serial.Serial(dev, self.baud, timeout=0.02) as ser:
                    self._serve(ser)
            except Exception as e:
                if self.ser is not None:            # dang noi thi rot: giu lai dau vet trong log
                    self.ser = None
                    self._say(f"!! {time.strftime('%H:%M:%S')} MAT CONG {self.port} khi "
                              + (f"dang chay '{self._busy_label}'" if self._busy_label else "ranh")
                              + f", ap doc cuoi {self.volt:.1f}V: {type(e).__name__}")
                    self._busy_label = ""
                with self.lock:
                    self.error = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
                    self.busy = ""
                self._clear_jobs()
                time.sleep(1.5)


def make_handler(link: BaseLink, port: int):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    html_path = os.path.join(HERE, "web_test.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, code: int, ctype: str = "", body: bytes = b""):
            self.send_response(code)
            if ctype:
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/":
                with open(html_path, "rb") as f:
                    return self.reply(200, "text/html; charset=utf-8", f.read())
            if path == "/data":
                m = re.fullmatch(r"since=(\d+)&epoch=(\d+)", query)
                since, epoch = (int(m[1]), int(m[2])) if m else (0, 0)
                return self.reply(200, "application/json", json.dumps(link.state(since, epoch)).encode("utf-8"))
            self.reply(404)

        def do_POST(self):
            if self.path != "/cmd" or self.headers.get("Host") not in hosts or self.headers.get("X-LegTest") != "1":
                return self.reply(403)
            n = int(self.headers.get("Content-Length") or 0)
            cmd = self.rfile.read(min(n, 96)).decode("ascii", "replace").strip()
            if not CMD_RE.fullmatch(cmd):
                return self.reply(400)
            self.reply(204 if link.submit(cmd) else 409)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8768, help="Cong web local (mac dinh 8768)")
    ap.add_argument("--serial", default=None, help="Dung USB-C Serial thay cho ST-Link (vd COM5 hoac auto)")
    ap.add_argument("--direct", default=None, help="Noi THANG qua ZLink (USB-serial CH340) khong can STM32, vd COM3")
    ap.add_argument("--open", action="store_true", help="Tu mo trinh duyet")
    args = ap.parse_args()

    logging.disable(logging.CRITICAL)
    if args.direct:
        link: BaseLink = DirectWorker(args.direct)
    else:
        link = SerialWorker(args.serial) if args.serial else StLinkWorker()
    link.start()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(link, args.port))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Web test 1 ben chan + MPU + TFT: {url}  (Ctrl+C de dung & nha luc)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        link.submit("stop")
        time.sleep(0.6)


if __name__ == "__main__":
    main()
