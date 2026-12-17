#!/usr/bin/env python3
"""
Monitor cho firmware servo_test qua ST-Link, khong can cap USB cua board.

    ~/pyocd-venv/bin/python tools/console.py              # go lenh + Enter, Ctrl+C de thoat
    ~/pyocd-venv/bin/python tools/console.py "scan 254"   # chay mot lenh roi thoat

Ctrl+C gui 'release' (nha luc) truoc khi thoat. Thoat console truoc khi nap firmware
(va tat web_monitor): ST-Link chi mot chuong trinh dung duoc mot luc.
"""
import glob
import os
import select
import subprocess
import sys
import time

from pyocd.core.helpers import ConnectHelper

ELF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".pio", "build", "stlink", "firmware.elf")
MAGIC, IN_SIZE, OUT_SIZE = 0x5E2B0001, 128, 4096
IN_HEAD, OUT_HEAD, IN_BUF, OUT_BUF = 4, 12, 16, 16 + IN_SIZE


def symbol(name):
    nm = glob.glob(os.path.expanduser("~/.platformio/packages/toolchain-gccarmnoneeabi*/bin/arm-none-eabi-nm"))
    if not nm or not os.path.exists(ELF):
        raise RuntimeError("Thieu toolchain hoac firmware.elf (chay: pio run)")
    for line in subprocess.check_output([nm[0], ELF], text=True).splitlines():
        if line.endswith(" " + name):
            return int(line.split()[0], 16)
    raise RuntimeError("Khong thay %s trong firmware.elf" % name)


def session():
    # attach, khong dung chip; resume_on_disconnect=False de thoat ra khong lam chip bi reset
    s = ConnectHelper.session_with_chosen_probe(
        blocking=False, return_first=True, target_override="stm32h523cetx",
        options={"connect_mode": "attach", "frequency": 4000000, "resume_on_disconnect": False})
    if s is None:
        raise RuntimeError("Khong thay ST-Link tren USB")
    return s


class Mailbox:
    def __init__(self, target, addr):
        self.t, self.addr = target, addr
        if target.read32(addr) != MAGIC:
            raise RuntimeError("Board khong chay firmware servo_test ban nay. Nap lai: pio run -t upload")
        self.tail = target.read32(addr + OUT_HEAD)

    def history(self):
        self.tail = max(0, self.tail - OUT_SIZE)

    def send(self, line):
        head = self.t.read32(self.addr + IN_HEAD)
        for b in (line + "\n").encode()[:IN_SIZE]:
            self.t.write8(self.addr + IN_BUF + head % IN_SIZE, b)
            head += 1
        self.t.write32(self.addr + IN_HEAD, head & 0xFFFFFFFF)
        self.t.flush()

    def receive(self):
        head = self.t.read32(self.addr + OUT_HEAD)
        if head < self.tail:                      # board vua reset
            self.tail = 0
        self.tail = max(self.tail, head - OUT_SIZE)
        data = bytearray()
        while self.tail < head:
            off = self.tail % OUT_SIZE
            n = min(head - self.tail, OUT_SIZE - off)
            data += bytes(self.t.read_memory_block8(self.addr + OUT_BUF + off, n))
            self.tail += n
        return data.decode("utf-8", "replace")


def run_one(box, cmd):
    box.send(cmd)
    text, t_end = "", time.time() + 90
    while time.time() < t_end:
        new = box.receive()
        if new:
            print(new, end="", flush=True)
            text += new
            if text.endswith("\n>\n") or text == ">\n":
                return 0
        time.sleep(0.05)
    print("Khong thay board bao xong lenh.")
    return 1


def interactive(box):
    box.history()
    while True:
        print(box.receive(), end="", flush=True)
        if select.select([sys.stdin], [], [], 0.05)[0]:
            line = sys.stdin.readline()
            if not line:
                return 0
            box.send(line.rstrip("\n"))


def main():
    try:
        addr = symbol("g_mbox")
        with session() as s:
            box = Mailbox(s.target, addr)
            try:
                return run_one(box, sys.argv[1]) if len(sys.argv) > 1 else interactive(box)
            except KeyboardInterrupt:
                box.send("release")
                time.sleep(0.5)
                print(box.receive(), end="")
                return 0
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    sys.exit(main())
