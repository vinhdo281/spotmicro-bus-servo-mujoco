#!/usr/bin/env python3
"""Lai robot bang ban phim qua cap USB:  python3 teleop.py [/dev/ttyACM0]

  t dung day    r chay mang    SPACE tat luc NGAY    q thoat (tat luc)
  w/s tien lui  a/d sang ngang  z/c quay    x dung tai cho    j nhay
"""
import select
import sys
import termios
import time
import tty

import serial

port = serial.Serial(sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0", 115200, timeout=0)
old = termios.tcgetattr(sys.stdin)
cmd = [0.0, 0.0, 0.0]
keys = {"w": (0, .05), "s": (0, -.05), "a": (1, .02), "d": (1, -.02), "z": (2, .1), "c": (2, -.1)}
words = {"t": "stand", "r": "run", "j": "jump", " ": "stop"}


def send(text):
    port.write((text + "\n").encode())


print(__doc__)
tty.setcbreak(sys.stdin.fileno())
try:
    last = 0.0
    while True:
        if select.select([sys.stdin], [], [], 0.05)[0]:
            k = sys.stdin.read(1)
            if k == "q":
                break
            if k in keys:
                i, step = keys[k]
                cmd[i] = round(cmd[i] + step, 3)
            elif k == "x":
                cmd = [0.0, 0.0, 0.0]
            elif k in words:
                if k == " ":
                    cmd = [0.0, 0.0, 0.0]
                send(words[k])
            print(f"\rvx {cmd[0]:+.2f}  vy {cmd[1]:+.2f}  wz {cmd[2]:+.2f}   ", end="", flush=True)
        if time.time() - last > 0.1:          # firmware dung robot neu mat lenh > 0.5 s
            send("v %.3f %.3f %.3f" % tuple(cmd))
            last = time.time()
        out = port.read(4096)
        if out:
            print("\r" + out.decode(errors="replace"), end="")
finally:
    send("stop")
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
    print()
