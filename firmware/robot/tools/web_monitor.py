#!/usr/bin/env python3
"""Web monitor doc bien g_mon trong RAM cua STM32 qua ST-Link (SWD), khong dung chip.

    ~/pyocd-venv/bin/python tools/web_monitor.py [--env bench] [--port 8765]

Chi nghe tren 127.0.0.1. Khong co lenh nao lam servo chuyen dong.
"""
import argparse
import glob
import json
import logging
import os
import queue
import struct
import subprocess
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pyocd.core.helpers import ConnectHelper

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAGIC = 0x444F474D

# dung thu tu cua struct Monitor trong src/monitor.h (moi truong 4 byte)
FIELDS = [
    "magic I", "size I", "seq I", "cpuHz I", "uptimeMs I", "resetFlags I",
    "state I", "style I", "imuOk I", "servoSeen I", "demo I", "load I",
    "grav 3f", "gyro 3f", "volt f",
    "tickHz I", "tickMinUs I", "tickMaxUs I", "workMaxUs I", "loopMaxUs I", "overruns I",
    "imuReadUs I", "renderUs I", "frameUs I", "chunkMaxUs I", "fps I",
    "inferUs I", "inferMinUs I", "inferMaxUs I", "params I", "selfTestErr f",
    "benchRuns I", "benchRender 4I", "benchPushUs I",
    "busReads I", "busTimeouts I", "keyDown I", "stopDown I",
    "fbAddr I", "snapState I", "cmdSeq I", "cmd I",
]
FMT = "<" + "".join(f.split()[1] for f in FIELDS)
SIZE = struct.calcsize(FMT)
assert SIZE == 49 * 4
OFF = {}
_o = 0
for f in FIELDS:
    OFF[f.split()[0]] = _o
    _o += struct.calcsize("<" + f.split()[1])

COMMANDS = {"style": 1, "stop": 2, "demo": 3, "load": 4, "bench": 5}
MC_SNAP, MC_RESUME = 6, 7
W = H = 240


def symbol(env, name):
    elf = os.path.join(ROOT, ".pio", "build", env, "firmware.elf")
    nm = glob.glob(os.path.expanduser("~/.platformio/packages/toolchain-gccarmnoneeabi*/bin/arm-none-eabi-nm"))
    if not nm or not os.path.exists(elf):
        raise SystemExit("Thieu toolchain hoac %s (chay: pio run -e %s)" % (elf, env))
    for line in subprocess.check_output([nm[0], elf], text=True).splitlines():
        p = line.split()
        if len(p) == 3 and p[2] == name:
            return int(p[0], 16)
    raise SystemExit("Khong thay %s trong %s" % (name, elf))


def parse(raw):
    vals = list(struct.unpack(FMT, raw))
    out = {}
    for f in FIELDS:
        name, code = f.split()
        n = int(code[:-1] or 1)
        out[name] = vals[:n] if n > 1 else vals[0]
        del vals[:n]
    return out


def png565(buf):
    rows = bytearray()
    for y in range(H):
        rows.append(0)
        for (v,) in struct.iter_unpack("<H", buf[y * W * 2:(y + 1) * W * 2]):
            r, g, b = v >> 11, (v >> 5) & 63, v & 31
            rows += bytes(((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(rows), 6)) + chunk(b"IEND", b""))


class Link(threading.Thread):
    """Luong duy nhat duoc dung toi ST-Link."""

    def __init__(self, addr):
        super().__init__(daemon=True)
        self.addr = addr
        self.lock = threading.Lock()
        self.jobs = queue.Queue()
        self.data, self.error, self.history = None, "dang ket noi ST-Link", []
        self.png, self.png_id = None, 0

    def state(self):
        with self.lock:
            return {"data": self.data, "error": self.error, "history": self.history, "shot": self.png_id}

    def read(self, t):
        raw = struct.pack("<%dI" % (SIZE // 4), *t.read_memory_block32(self.addr, SIZE // 4))
        return parse(raw)

    def send(self, t, code):
        seq = t.read32(self.addr + OFF["cmdSeq"])
        t.write32(self.addr + OFF["cmd"], code)
        t.write32(self.addr + OFF["cmdSeq"], (seq + 1) & 0xFFFFFFFF)
        t.flush()

    def snapshot(self, t):
        self.send(t, MC_SNAP)
        end = time.time() + 1.5
        while t.read32(self.addr + OFF["snapState"]) != 1:
            if time.time() > end:
                return
            time.sleep(0.02)
        fb = t.read32(self.addr + OFF["fbAddr"])
        words = t.read_memory_block32(fb, W * H // 2)
        self.send(t, MC_RESUME)
        png = png565(struct.pack("<%dI" % len(words), *words))
        with self.lock:
            self.png, self.png_id = png, self.png_id + 1

    def run(self):
        while True:
            try:
                # resume_on_disconnect=False: mac dinh cua pyocd lam chip bi watchdog reset khi ngat ket noi
                # (robot dang dung se mat luc). Ta khong bao gio dung chip nen khong can "resume".
                with ConnectHelper.session_with_chosen_probe(
                        blocking=False, return_first=True, target_override="stm32h523cetx",
                        options={"connect_mode": "attach", "frequency": 4000000, "resume_on_disconnect": False}) as s:
                    if s is None:
                        raise RuntimeError("khong thay ST-Link tren USB")
                    self.poll(s.target)
            except Exception as e:  # rut day, board tat dien...: thu lai
                with self.lock:
                    self.error, self.data = str(e) or type(e).__name__, None
                time.sleep(2)

    def poll(self, t):
        next_hist, last_up = 0, 0
        while True:
            d = self.read(t)
            booted = d["magic"] == MAGIC and d["size"] == SIZE
            with self.lock:
                self.data = d if booted else None
                self.error = None if booted else (
                    "da noi ST-Link nhung firmware chua khoi dong xong (magic %08x, reset %08x)"
                    % (d["magic"], d["resetFlags"]))
                if booted:
                    if d["uptimeMs"] < last_up:
                        self.history = []
                    last_up = d["uptimeMs"]
                    if time.time() >= next_hist and d["tickHz"]:
                        next_hist = time.time() + 1
                        self.history = (self.history + [{
                            "up": d["uptimeMs"] / 1000, "work": d["workMaxUs"] / 1000,
                            "loop": d["loopMaxUs"] / 1000, "infer": d["inferUs"] / 1000}])[-120:]
            try:
                job = self.jobs.get(timeout=0.25)
            except queue.Empty:
                continue
            if booted:
                if job == "shot":
                    self.snapshot(t)
                else:
                    self.send(t, COMMANDS[job])


def handler(link, port):
    hosts = {"127.0.0.1:%d" % port, "localhost:%d" % port}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self.reply(403, "text/plain", b"")
            path = self.path.split("?")[0]
            if path == "/":
                with open(os.path.join(HERE, "web_monitor.html"), "rb") as f:
                    self.reply(200, "text/html; charset=utf-8", f.read())
            elif path == "/data":
                self.reply(200, "application/json", json.dumps(link.state()).encode())
            elif path == "/screen.png" and link.png:
                self.reply(200, "image/png", link.png)
            else:
                self.reply(404, "text/plain", b"")

        def do_POST(self):
            name = self.path.rsplit("/", 1)[-1]
            # header rieng: trang web la khong gui duoc lenh toi localhost
            if self.headers.get("Host") not in hosts or self.headers.get("X-Monitor") != "1":
                return self.reply(403, "text/plain", b"")
            if name != "shot" and name not in COMMANDS:
                return self.reply(404, "text/plain", b"")
            link.jobs.put(name)
            self.reply(204, "text/plain", b"")

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env", default="bench", help="ban firmware dang nap tren board")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    logging.disable(logging.CRITICAL)
    link = Link(symbol(a.env, "g_mon"))
    link.start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(link, a.port))
    print("Mo http://127.0.0.1:%d  (Ctrl+C de thoat)" % a.port, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
