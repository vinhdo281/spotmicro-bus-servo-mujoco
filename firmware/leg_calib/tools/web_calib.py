#!/usr/bin/env python3
r"""
Web hieu chinh moc 0 chan sau trai (servo ID 1 vai, 2 hong, 3 goi), chay cung firmware/leg_calib qua USB-C Serial.

  C:\Users\ADMIN\.platformio\penv\Scripts\python.exe firmware\leg_calib\tools\web_calib.py --open
  (them --serial COM5 neu khong tu tim duoc cong; --port 8769 doi cong web)

Hai che do:
  - Qua mach STM32 chay firmware/leg_calib (cong USB-C CDC, VID 0483): tu nhan ra.
  - TRUC TIEP qua ZLink (cap USB-serial CH340 noi thang bus servo), khong can mach STM32: --direct COM3
    (tu chon khi chi co mot cong USB-serial va khong thay STM32). Cung cac lenh va cung trang web.

Dong Serial Monitor truoc khi chay (mot chuong trinh giu cong COM tai mot thoi diem).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
import webbrowser
from queue import Empty, Queue
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))

CMD_RE = re.compile(
    r"^(help|scan|pos|free|live|show|zero|home|web|(free|zero|home) [123]|zero [123] -?\d{1,3}(\.\d+)?|nudge [123] -?\d{1,2}(\.\d+)?|go [123] -?\d{1,3}(\.\d+)?|"
    r"jog [123] -?\d{1,3}(\.\d+)?|limit [123] -?\d{1,3} -?\d{1,3}|dir [123] -?1|set [123] \d{3,4}|"
    r"q -?\d{1,3}(\.\d+)? -?\d{1,3}(\.\d+)? -?\d{1,3}(\.\d+)?)$"
)


def find_port() -> str | None:
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == 0x0483 and p.pid == 0x5740:
            return p.device
    others = [p for p in ports if p.vid != 0x1A86]       # CH340 (ZLink) khong phai mach STM32
    return others[0].device if len(others) == 1 else None


class Link:
    def __init__(self, port: str | None):
        self.port_arg = port
        self.ser = None
        self.lock = threading.Lock()
        self.state = {"p": [-1, -1, -1], "z": [1500] * 3, "d": [1, 1, 1], "t": 0.0}
        self.log: deque = deque(maxlen=400)
        self.seq = 0
        self.dev = ""
        threading.Thread(target=self.run, daemon=True).start()

    def add(self, text: str) -> None:
        with self.lock:
            self.seq += 1
            self.log.append((self.seq, text))

    def run(self) -> None:
        import serial

        while True:
            dev = self.port_arg if self.port_arg and self.port_arg != "auto" else find_port()
            if not dev:
                self.dev = ""
                time.sleep(1.0)
                continue
            try:
                with serial.Serial(dev, 115200, timeout=0.05) as ser:
                    self.ser, self.dev = ser, dev
                    self.add(f"[web] ket noi {dev}")
                    ser.write(b"web\n")
                    buf = b""
                    while True:
                        buf += ser.read(256)
                        while b"\n" in buf:
                            raw, buf = buf.split(b"\n", 1)
                            self.line(raw.decode("utf-8", "replace").strip())
            except Exception as e:      # rut cap, cong bi chuong trinh khac giu...
                self.ser, self.dev = None, ""
                self.add(f"[web] mat ket noi: {e}")
                time.sleep(1.0)

    def line(self, s: str) -> None:
        if s.startswith("@P "):
            v = s[3:].split()
            if len(v) == 9:
                try:
                    n = [int(x) for x in v]
                except ValueError:
                    return
                self.state = {"p": n[0:3], "z": n[3:6], "d": n[6:9], "t": time.time()}
            return
        if s:
            self.add(s)

    def send(self, cmd: str) -> bool:
        if not self.ser:
            return False
        try:
            self.ser.write((cmd + "\n").encode())
            self.add("> " + cmd)
            return True
        except Exception:
            return False


class DirectLink(Link):
    """Giao thuc ZL gui thang tu may tinh qua ZLink (USB-serial), cung tap lenh nhu firmware/leg_calib."""

    NAME = ["vai", "hong", "goi"]
    PER_DEG = 2000.0 / 270.0

    def __init__(self, port: str):
        self.joints = [{"id": i + 1, "sign": 1, "zero": 1500, "pos": -1} for i in range(3)]
        self.lim = [[-135.0, 135.0], [-135.0, 135.0], [-40.0, 135.0]]     # gioi han goc tung khop [do]; goi khong qua -40 do
        self.eng = [False] * 3      # khop dang co luc (do jog/go/nudge bat)
        self.tgt = [0.0] * 3        # goc muc tieu gan nhat [do]
        self.cmds: Queue = Queue()
        self.bus_lock = threading.Lock()
        super().__init__(port)

    # ---- bus ----
    def _flush(self):
        self.ser.reset_input_buffer()

    def _busCmd(self, id: int, op: str):
        self.ser.write(f"#{id:03d}{op}!".encode())
        self.ser.flush()

    def _read_once(self, id: int):
        self._flush()
        self._busCmd(id, "PRAD")
        buf, t0 = "", time.time()
        while time.time() - t0 < 0.06:
            buf += self.ser.read(32).decode("latin-1")
            for m in re.finditer(rf"#{id:03d}P(\d{{4}})!", buf):
                v = int(m.group(1))
                if 0 <= v <= 3000:
                    return v
        return -1

    def _read(self, id: int):
        for _ in range(3):
            v = self._read_once(id)
            if v >= 0:
                return v
            time.sleep(0.005)
        return -1

    def _release(self, mask: int = 7):
        for i, j in enumerate(self.joints):
            if mask >> i & 1:
                self._busCmd(j["id"], "PDST"); time.sleep(0.002)
                self._busCmd(j["id"], "PULK"); time.sleep(0.002)
                self.eng[i] = False

    def _deg(self, i: int, p: int) -> float:
        j = self.joints[i]
        return j["sign"] * (p - j["zero"]) / self.PER_DEG

    def _counts(self, i: int, deg: float) -> int:
        j = self.joints[i]
        return max(500, min(2500, int(round(j["zero"] + j["sign"] * deg * self.PER_DEG))))

    def _move(self, deg: dict, ms: int) -> bool:
        for i in list(deg):
            c = max(self.lim[i][0], min(self.lim[i][1], deg[i]))
            if c != deg[i]:
                self.add(f"GIOI HAN khop {i + 1} ({self.NAME[i]}): {deg[i]:+.1f} do bi cat ve {c:+.1f} do (gioi han {self.lim[i][0]:+.0f}..{self.lim[i][1]:+.0f})")
                deg[i] = c
        for i in deg:        # servo quay 270 do (500..2500 xung): bao loi thay vi cat im lang
            j = self.joints[i]
            raw = j["zero"] + j["sign"] * deg[i] * self.PER_DEG
            if not 500 <= raw <= 2500:
                self.add(f"LOI: khop {i + 1} toi {deg[i]:+.1f} do vuot hanh trinh servo (xung {raw:.0f}, cho phep 500..2500) -> HUY")
                return False
        cur = {}
        for i in deg:
            cur[i] = self._read(self.joints[i]["id"])
            if cur[i] < 0:
                self.add(f"LOI: servo ID {self.joints[i]['id']} khong tra loi -> HUY")
                return False
        for i in deg:
            self._busCmd(self.joints[i]["id"], "PULR"); time.sleep(0.004)
        self.ser.write("".join(f"#{self.joints[i]['id']:03d}P{cur[i]:04d}T0300!" for i in deg).encode()); self.ser.flush()
        time.sleep(0.32)
        self.ser.write("".join(f"#{self.joints[i]['id']:03d}P{self._counts(i, deg[i]):04d}T{ms:04d}!" for i in deg).encode()); self.ser.flush()
        for i in deg:
            self.eng[i], self.tgt[i] = True, deg[i]
        return True

    # ---- vong doc + thuc thi lenh ----
    def run(self) -> None:
        import serial

        while True:
            dev = self.port_arg
            try:
                with serial.Serial(dev, 115200, timeout=0.02) as ser:
                    self.ser, self.dev = ser, dev
                    self.add(f"[web] ket noi truc tiep ZLink {dev} (khong qua mach STM32)")
                    self._release()          # giong firmware: luon nha luc luc khoi dong
                    last = 0.0
                    while True:
                        try:
                            c = self.cmds.get(timeout=0.02)
                            self.handle(c)
                        except Empty:
                            pass
                        if time.time() - last > 0.16:
                            last = time.time()
                            p = [self._read(j["id"]) for j in self.joints]
                            self.state = {"p": p, "z": [j["zero"] for j in self.joints], "d": [j["sign"] for j in self.joints], "t": time.time()}
            except Exception as e:
                self.ser, self.dev = None, ""
                self.add(f"[web] mat ket noi: {e}")
                time.sleep(1.0)

    def send(self, cmd: str) -> bool:
        if not self.ser:
            return False
        self.add("> " + cmd)
        self.cmds.put(cmd)
        return True

    def handle(self, cmd: str) -> None:
        a = cmd.split()
        c, n = a[0], len(a)
        say = self.add

        def jt(k):
            return int(k) - 1

        if c in ("scan", "pos"):
            for i, j in enumerate(self.joints):
                p = self._read(j["id"])
                say(f"  {self.NAME[i]} (ID {j['id']}): " + ("khong tra loi" if p < 0 else f"{p} xung, {self._deg(i, p):+.1f} do tu zero"))
        elif c == "free":
            if n >= 2:
                self._release(1 << jt(a[1])); say(f"DA NHA LUC khop {a[1]} ({self.NAME[jt(a[1])]}).")
            else:
                self._release(); say("DA NHA LUC.")
        elif c == "zero":
            idx = [jt(a[1])] if n >= 2 else [0, 1, 2]
            at = float(a[2]) if n >= 3 else 0.0          # "zero J DEG": vi tri hien tai LA DEG do (vd goc so voi phuong ngang)
            sums = {i: [] for i in idx}
            for _ in range(10):
                for i in idx:
                    p = self._read_once(self.joints[i]["id"])
                    if p >= 0:
                        sums[i].append(p)
                time.sleep(0.015)
            for i in idx:
                if len(sums[i]) < 6:
                    return say(f"LOI: servo ID {self.joints[i]['id']} chi doc duoc {len(sums[i])}/10 lan -> HUY, khong doi zero nao")
            new = {}
            for i in idx:
                z = sum(sums[i]) / len(sums[i]) - self.joints[i]["sign"] * at * self.PER_DEG
                if not 500 <= z <= 2500:
                    return say(f"LOI: moc 0 = {z:.0f} xung ngoai 500..2500 -> HUY")
                new[i] = int(round(z))
            for i in idx:
                self.joints[i]["zero"] = new[i]
                self.eng[i] = False
            if at and n >= 2:
                say(f"DA DAT: vi tri hien tai cua khop {a[1]} ({self.NAME[idx[0]]}) = {at:+.1f} do -> moc 0 = {new[idx[0]]} xung.")
            else:
                say("DA LAY MOC 0: " + ", ".join(f"{self.NAME[i]} {self.joints[i]['zero']}" for i in idx) + " (xung).")
        elif c == "dir":
            i = jt(a[1]); self.joints[i]["sign"] = -1 if int(a[2]) < 0 else 1
            say(f"khop {a[1]} ({self.NAME[i]}) dir = {self.joints[i]['sign']:+d}")
        elif c == "limit":
            i, lo, hi = jt(a[1]), float(a[2]), float(a[3])
            if lo < hi and lo >= -135 and hi <= 135:
                self.lim[i] = [lo, hi]; say(f"khop {a[1]} ({self.NAME[i]}) gioi han {lo:+.0f}..{hi:+.0f} do")
            else:
                say("limit J LO HI: -135 <= LO < HI <= 135")
        elif c == "set":
            i, v = jt(a[1]), int(a[2])
            if 500 <= v <= 2500:
                self.joints[i]["zero"] = v; say(f"khop {a[1]} ({self.NAME[i]}) zero = {v}")
            else:
                say("XUNG 500..2500")
        elif c == "jog":
            i, d = jt(a[1]), float(a[2])
            if abs(d) > 45:
                return say("toi da 45 do moi lan")
            p = self._read(self.joints[i]["id"])
            if p < 0:
                return say(f"servo ID {self.joints[i]['id']} khong tra loi")
            if self._move({i: self._deg(i, p) + d}, 800):
                say(["vai: DUONG = chan sang TRAI robot", "hong: DUONG = dui quay ra SAU", "goi: DUONG = ban chan ha xuong (am = nhac len)"][i])
                say(f"Dang nhich {d:+.0f} do. Neu chan di NGUOC mo ta tren: dir {i + 1} {-self.joints[i]['sign']}")
        elif c == "nudge":        # che do jog: nhich nhanh, khong doc lai vi tri neu khop dang co luc
            i, d = jt(a[1]), float(a[2])
            if abs(d) > 10:
                return say("nudge toi da 10 do")
            if not self.eng[i]:
                p = self._read(self.joints[i]["id"])
                if p < 0:
                    return say(f"servo ID {self.joints[i]['id']} khong tra loi")
                self._move({i: self._deg(i, p) + d}, 300)
            else:
                want = self.tgt[i] + d
                t = max(self.lim[i][0], min(self.lim[i][1], want))
                raw = self.joints[i]["zero"] + self.joints[i]["sign"] * t * self.PER_DEG
                if not 500 <= raw <= 2500:
                    return say(f"LOI: khop {i + 1} cham hanh trinh servo")
                self.ser.write(f"#{self.joints[i]['id']:03d}P{self._counts(i, t):04d}T0150!".encode()); self.ser.flush()
                self.tgt[i] = t
                if t != want:
                    say(f"GIOI HAN khop {i + 1}: {t:+.1f} do")
        elif c == "go":
            i, d = jt(a[1]), float(a[2])
            if abs(d) > 135:
                return say("toi da +-135 do (servo quay 270 do)")
            if self._move({i: d}, 1000):
                say(f"Khop {i + 1} ({self.NAME[i]}) di toi {d:+.0f} do. 'free {i + 1}' de nha luc.")
        elif c == "home":
            idx = [jt(a[1])] if n >= 2 else [0, 1, 2]
            if self._move({i: 0.0 for i in idx}, 1200):
                say("Dang ve moc 0. 'free' de nha luc.")
        elif c == "q":
            d = [float(x) for x in a[1:4]]
            if any(abs(x) > 135 for x in d):
                return say("moi goc toi da +-135 do")
            if self._move({i: d[i] for i in range(3)}, 1200):
                say(f"Dang ve {d[0]:+.0f} {d[1]:+.0f} {d[2]:+.0f} do. 'free' de nha luc.")
        elif c in ("show", "save"):
            say("--- Dan vao Serial Monitor cua firmware/robot (chan RL = khop 6 7 8, ID 7 8 9) roi 'save' ---")
            for i in range(3): say(f"map {6 + i} {7 + i}")
            for i in range(3): say(f"dir {6 + i} {self.joints[i]['sign']}")
            for i in range(3): say(f"setzero {6 + i} {self.joints[i]['zero']}")
            say("save")
        else:
            say(f"(che do truc tiep) lenh '{c}' khong dung o day")


def make_handler(link: Link):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/api/state"):
                m = re.search(r"since=(\d+)", self.path)
                since = int(m.group(1)) if m else 0
                with link.lock:
                    lines = [[i, t] for i, t in link.log if i > since]
                    seq = link.seq
                st = dict(link.state)
                st["age"] = round(time.time() - st["t"], 2) if st["t"] else None
                out = {"connected": link.ser is not None, "dev": link.dev, "state": st, "log": lines, "seq": seq}
                return self.reply(200, json.dumps(out).encode(), "application/json")
            with open(os.path.join(HERE, "web_calib.html"), "rb") as f:
                self.reply(200, f.read(), "text/html; charset=utf-8")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                cmd = json.loads(self.rfile.read(n))["cmd"].strip()
            except Exception:
                return self.reply(400, b'{"ok":false,"err":"bad json"}', "application/json")
            if not CMD_RE.match(cmd):
                return self.reply(400, json.dumps({"ok": False, "err": "lenh khong hop le"}).encode(), "application/json")
            ok = link.send(cmd)
            self.reply(200, json.dumps({"ok": ok}).encode(), "application/json")

    return H


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8769, help="cong web local (mac dinh 8769)")
    ap.add_argument("--serial", default=None, help="cong COM (vd COM5) cua mach STM32 chay leg_calib, mac dinh tu tim STM32 CDC")
    ap.add_argument("--direct", default=None, help="cong COM cua ZLink (CH340): gui giao thuc servo thang tu may tinh, khong can mach STM32")
    ap.add_argument("--open", action="store_true", help="tu mo trinh duyet")
    args = ap.parse_args()
    port = args.direct
    if not port and not args.serial and not find_port():
        from serial.tools import list_ports

        ports = [p.device for p in list_ports.comports() if p.vid == 0x1A86]      # CH340 = ZLink
        if len(ports) == 1:
            port = ports[0]
            print(f"Khong thay mach STM32, thay ZLink {port} -> che do truc tiep")
    link = DirectLink(port) if port else Link(args.serial)
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(link))
    url = f"http://127.0.0.1:{args.port}/"
    print("Web hieu chinh chan sau trai:", url, "(Ctrl+C de dung)")
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
