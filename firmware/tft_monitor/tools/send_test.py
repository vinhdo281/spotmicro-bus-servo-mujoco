#!/usr/bin/env python3
"""Bom du lieu thu tu may tinh vao man hinh: python3 send_test.py /dev/ttyACM0"""
import math
import sys
import time

import serial

port = serial.Serial()
port.port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0"
port.baudrate = 115200
port.open()

t0 = time.time()
while True:
    t = time.time() - t0
    roll, pitch = 8 * math.sin(t), 5 * math.sin(t * 0.7)
    lines = [f"$T,WALK,7.90,{roll:.1f},{pitch:.1f},0,0.20,0,0.10,50,1,1,0"]
    lines += [f"$S,{i},{20 * math.sin(t + i):.1f},{40 + i},{30 + i},1" for i in range(12)]
    port.write(("\n".join(lines) + "\n").encode())
    time.sleep(0.1)
