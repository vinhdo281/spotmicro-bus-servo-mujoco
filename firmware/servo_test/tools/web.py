#!/usr/bin/env python3
"""
Web test va giam sat servo qua ST-Link, cho firmware servo_test. Khong can cap USB cua board.

    ~/pyocd-venv/bin/python tools/web.py          # roi mo http://127.0.0.1:8766

Firmware tu doc thong so servo vao RAM; trang web chi doc RAM (khong dung chip, khong lam dung
test). Lenh quay chi gui khi bam nut. Tat web truoc khi nap firmware hoac chay console.py.
"""
import argparse
import json
import logging
import os
import queue
import re
import struct
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from console import Mailbox, session, symbol

HERE = os.path.dirname(os.path.abspath(__file__))
STAT_MAGIC, MAXS, RING = 0x5E2B5747, 12, 256
HDR = struct.Struct("<5I32s")                 # magic size uptimeMs count head busy
SERVO = struct.Struct("<6i5I16s40s24s16s")    # xem struct ServoStat trong src/main.cpp
SAMPLE = struct.Struct("<Iiii")               # ms id pos target
RING_OFF = HDR.size + MAXS * SERVO.size
STAT_SIZE = RING_OFF + RING * SAMPLE.size
COMMAND = re.compile(r"scan( \d{1,3})?|(test|stream) \d{1,3}( \d{1,3})?|move \d{1,3} \d{1,3}(\.\d)?|"
                     r"amp \d{1,3}|setid \d{1,3} \d{1,3}|release|stop")


def text(b):
    return b.split(b"\0")[0].decode("ascii", "replace")


def read_bytes(t, addr, size):
    words = t.read_memory_block32(addr, size // 4)
    return struct.pack("<%dI" % len(words), *words)


class Link(threading.Thread):
    """Luong duy nhat duoc dung toi ST-Link."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.jobs = queue.Queue()
        self.error = "dang ket noi ST-Link"
        self.servos, self.busy, self.up, self.epoch = [], "", 0, 0
        self.samples, self.seq = deque(maxlen=3000), 0
        self.log = deque(maxlen=200)
        self.sent_at = 0

    def state(self, since, epoch):
        with self.lock:
            if epoch != self.epoch:
                since = 0
            return {"error": self.error, "epoch": self.epoch, "up": self.up, "busy": self.busy,
                    "servos": self.servos, "seq": self.seq, "log": list(self.log),
                    "samples": [s for s in self.samples if s[0] > since]}

    def submit(self, cmd):
        """False = board dang ban, chi nhan 'stop'."""
        with self.lock:
            if self.error:
                return False
            if cmd != "stop":
                if self.busy or time.time() - self.sent_at < 0.6:
                    return False
                self.sent_at = time.time()
        self.jobs.put(cmd)
        return True

    def run(self):
        while True:
            try:
                with session() as s:
                    self.serve(s.target)
            except Exception as e:          # rut day, board tat dien, sai firmware: thu lai
                with self.lock:
                    self.error, self.servos, self.busy = str(e) or type(e).__name__, [], ""
                while not self.jobs.empty():   # khong de lenh quay cu chay khi noi lai
                    self.jobs.get()
                time.sleep(2)

    def serve(self, t):
        box = Mailbox(t, symbol("g_mbox"))
        addr = symbol("g_stat")
        if t.read32(addr) != STAT_MAGIC or t.read32(addr + 4) != STAT_SIZE:
            raise RuntimeError("Board chua co bang so lieu. Tat web, nap lai: pio run -t upload")
        box.history()
        head = max(0, t.read32(addr + 16) - RING)
        partial, last_up = "", 0
        with self.lock:
            self.epoch += 1
            self.samples.clear()
            self.log.clear()
        while True:
            while not self.jobs.empty():
                cmd = self.jobs.get()
                if cmd == "stop":
                    box.send("x")           # ky tu bat ky = dung lenh dang chay
                    time.sleep(0.4)
                    box.send("release")
                else:
                    box.send(cmd)
            partial += box.receive()
            *lines, partial = partial.split("\n")

            raw = read_bytes(t, addr, RING_OFF)
            magic, _, up, count, new_head, busy = HDR.unpack_from(raw)
            if magic != STAT_MAGIC or up < last_up:
                raise RuntimeError("board vua reset, dang noi lai")
            last_up = up
            servos = []
            for i in range(min(count, MAXS)):
                (sid, pos, target, t_raw, v_raw, torque, seen, _, ok, fail, lat,
                 mode, ver, rtv, stb) = SERVO.unpack_from(raw, HDR.size + i * SERVO.size)
                servos.append({"id": sid, "pos": pos, "target": target, "t": t_raw, "v": v_raw,
                               "torque": torque, "age": (up - seen) / 1000 if seen else None,
                               "ok": ok, "fail": fail, "latUs": lat, "mode": text(mode),
                               "ver": text(ver), "rtv": text(rtv), "stb": text(stb)})

            head = max(head, new_head - RING)
            new = []
            while head < new_head:
                i = head % RING
                n = min(new_head - head, RING - i)
                chunk = read_bytes(t, addr + RING_OFF + i * SAMPLE.size, n * SAMPLE.size)
                new += [SAMPLE.unpack_from(chunk, k * SAMPLE.size) for k in range(n)]
                head += n

            with self.lock:
                self.error, self.servos, self.up, self.busy = None, servos, up, text(busy)
                for ms, sid, pos, target in new:
                    self.seq += 1
                    self.samples.append((self.seq, ms, sid, pos, target))
                self.log.extend(lines)
            time.sleep(0.08)


def handler(link, port):
    hosts = {"127.0.0.1:%d" % port, "localhost:%d" % port}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, ctype="text/plain", body=b""):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.headers.get("Host") not in hosts:
                return self.reply(403)
            path, _, query = self.path.partition("?")
            if path == "/":
                with open(os.path.join(HERE, "web.html"), "rb") as f:
                    return self.reply(200, "text/html; charset=utf-8", f.read())
            if path == "/data":
                m = re.fullmatch(r"since=(\d+)&epoch=(\d+)", query)
                since, epoch = (int(m[1]), int(m[2])) if m else (0, 0)
                return self.reply(200, "application/json", json.dumps(link.state(since, epoch)).encode())
            self.reply(404)

        def do_POST(self):
            # server nay lam servo quay: header rieng + Host de trang web la khong gui duoc lenh
            if self.path != "/cmd" or self.headers.get("Host") not in hosts or self.headers.get("X-Monitor") != "1":
                return self.reply(403)
            length = int(self.headers.get("Content-Length") or 0)
            cmd = self.rfile.read(min(length, 64)).decode("ascii", "replace")
            if not COMMAND.fullmatch(cmd):
                return self.reply(400)
            self.reply(204 if link.submit(cmd) else 409)

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    logging.disable(logging.CRITICAL)
    link = Link()
    link.start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), handler(link, a.port))
    print("Mo http://127.0.0.1:%d  (Ctrl+C de thoat)" % a.port, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        link.submit("stop")                 # thoat web thi nha luc
        time.sleep(1)


if __name__ == "__main__":
    main()
