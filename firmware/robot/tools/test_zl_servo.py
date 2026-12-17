#!/usr/bin/env python3
"""
Test servo bus ZL (众灵 ZP, giao thức ASCII) qua mạch ZLink cắm USB vào PC.

    python3 test_zl_servo.py --scan            # chỉ quét ID, không quay
    python3 test_zl_servo.py --set-id 0 1      # đổi ID (CHỈ cắm 1 servo)
    python3 test_zl_servo.py --ids 1 2         # test 2 servo
    python3 test_zl_servo.py                   # tự quét rồi test

Servo 270°: số 500..2500 ứng với 0..270°, giữa là 135° (1500).
Mặc định quay quanh vị trí hiện tại ±30°, xong về chỗ cũ và nhả lực.
--center 135 : quay quanh 135° thay vì vị trí hiện tại.
--range 60   : biên độ ±60°.
--full       : quét hết 0..270°, chỉ dùng khi servo CHƯA lắp vào chân.
In nguyên văn mọi câu trả lời của servo để đối chiếu với src/core/servo_zl.cpp.
"""
import argparse
import re
import sys
import time

import serial
from serial.tools import list_ports

POS_MIN, POS_MAX = 500, 2500
RANGE_DEG = 270                        # góc ứng với POS_MIN..POS_MAX
PER_DEG = (POS_MAX - POS_MIN) / RANGE_DEG


def to_pos(deg):
    return round(POS_MIN + deg * PER_DEG)


def to_deg(pos):
    return (pos - POS_MIN) / PER_DEG


class Bus:
    def __init__(self, port, baud):
        self.ser = serial.Serial(port, baud, timeout=0.005)

    def send(self, s):
        self.ser.reset_input_buffer()
        self.ser.write(s.encode())
        self.ser.flush()

    def query(self, s, wait=0.05):
        """Gửi lệnh, trả về phần trả lời (đã bỏ tiếng vọng nếu mạch dội lại)."""
        self.send(s)
        buf, t_end = b"", time.time() + wait
        while time.time() < t_end:
            d = self.ser.read(64)
            if d:
                buf += d
                t_end = max(t_end, time.time() + 0.01)   # còn byte đến thì đợi tiếp
        return buf.decode("ascii", "replace").replace(s, "").strip()

    def position(self, sid):
        r = self.query(f"#{sid:03d}PRAD!")
        m = re.search(rf"#{sid:03d}P(\d{{4}})!", r)
        return (int(m.group(1)) if m else None), r


def find_port():
    ports = [p.device for p in list_ports.comports() if p.vid is not None]
    if len(ports) == 1:
        return ports[0]
    sys.exit(f"Không tự chọn được cổng (thấy: {ports or 'không có'}). "
             "Kiểm tra cáp USB-C (phải là cáp truyền dữ liệu) hoặc chỉ định --port.")


def scan(bus, id_max):
    print(f"Quét ID 0..{id_max} ...")
    found = []
    for sid in range(id_max + 1):
        _, r = bus.position(sid)
        if r:
            print(f"  ID {sid}: {r!r}")
            found.append(sid)
    print(f"Tìm thấy: {found or 'không có servo nào'}")
    return found


def clamp(p):
    return max(POS_MIN, min(POS_MAX, p))


def move(bus, targets, ms):
    """targets {id: pos}. Nhiều servo thì ghép trong một lần gửi để chạy cùng lúc."""
    frames = "".join(f"#{i:03d}P{p:04d}T{ms:04d}!" for i, p in targets.items())
    bus.send(frames if len(targets) == 1 else "{" + frames + "}")
    time.sleep(ms / 1000 + 0.3)
    ok = True
    for sid, tgt in targets.items():
        pos, raw = bus.position(sid)
        good = pos is not None and abs(pos - tgt) <= 25
        ok &= good
        got = f"{to_deg(pos):.1f}° ({pos})" if pos is not None else repr(raw)
        print(f"    ID {sid}: mục tiêu {to_deg(tgt):.1f}° ({tgt}), đọc {got}"
              f"  {'OK' if good else '<-- LỖI'}")
    return ok


def run_test(bus, ids, center, rng, ms):
    start = {}
    print("\n[1] Đọc thông tin")
    for sid in ids:
        pos, raw = bus.position(sid)
        print(f"  ID {sid}: PRAD={raw!r}  PVER={bus.query(f'#{sid:03d}PVER!')!r}")
        print(f"         PRTV={bus.query(f'#{sid:03d}PRTV!')!r}  PMOD={bus.query(f'#{sid:03d}PMOD!')!r}")
        if pos is None:
            print(f"ID {sid} không đọc được vị trí, dừng (không quay).")
            return False
        start[sid] = pos
        print(f"         đang ở {to_deg(pos):.1f}°")

    home = {s: clamp(center if center is not None else start[s]) for s in ids}
    lo = {s: clamp(home[s] - rng) for s in ids}
    hi = {s: clamp(home[s] + rng) for s in ids}
    ok = True
    try:
        for sid in ids:
            bus.send(f"#{sid:03d}PULR!")          # khôi phục lực
            time.sleep(0.05)
        print("\n[2] Về điểm giữa")
        ok &= move(bus, home, ms)
        print("\n[3] Từng servo")
        for sid in ids:
            for tgt in (lo[sid], hi[sid], home[sid]):
                ok &= move(bus, {sid: tgt}, ms)
        if len(ids) > 1:
            print("\n[4] Cùng lúc")
            a, b = ids[:2]
            for t in ({a: lo[a], b: lo[b]}, {a: hi[a], b: hi[b]},
                      {a: lo[a], b: hi[b]}, {a: hi[a], b: lo[b]}):
                ok &= move(bus, t, ms)
        print("\n[5] Về vị trí cuối")
        ok &= move(bus, start if center is None else home, ms)
    finally:
        for sid in ids:                            # nhả lực, kể cả khi Ctrl+C
            bus.send(f"#{sid:03d}PDST!")
            time.sleep(0.02)
            bus.send(f"#{sid:03d}PULK!")
            time.sleep(0.02)
        print("\nĐã nhả lực.")
    return ok


def main():
    ap = argparse.ArgumentParser(description="Test servo bus ZL qua ZLink")
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--scan-max", type=int, default=20, help="quét tới ID này (tối đa 254)")
    ap.add_argument("--set-id", type=int, nargs=2, metavar=("CU", "MOI"))
    ap.add_argument("--ids", type=int, nargs="+")
    ap.add_argument("--center", type=float, help="góc giữa 0..270, mặc định là vị trí hiện tại")
    ap.add_argument("--range", type=float, default=30, help="biên độ ± (độ)")
    ap.add_argument("--full", action="store_true", help="quét hết 0..270°")
    ap.add_argument("--time", type=int, help="thời gian mỗi lần quay (ms), mặc định 1000, --full 2000")
    a = ap.parse_args()
    if a.full:
        a.center, a.range = RANGE_DEG / 2, RANGE_DEG / 2
    if a.time is None:
        a.time = 2000 if a.full else 1000
    if a.center is not None and not 0 <= a.center <= RANGE_DEG:
        ap.error("--center phải trong 0..270")
    if not 0 < a.range <= RANGE_DEG / 2:
        ap.error("--range phải trong 0..135")
    if not 0 <= a.time <= 9999:
        ap.error("--time phải trong 0..9999")
    if any(not 0 <= i <= 254 for i in (a.ids or []) + (a.set_id or [])):
        ap.error("ID phải trong 0..254 (255 là địa chỉ phát chung)")

    port = a.port or find_port()
    bus = Bus(port, a.baud)
    print(f"Mở {port} @ {a.baud}")

    if a.set_id:
        old, new = a.set_id
        input(f"Đổi ID {old} -> {new}. Đảm bảo CHỈ cắm 1 servo, rồi nhấn Enter (Ctrl+C để huỷ) ")
        if not bus.position(old)[1]:
            sys.exit(f"ID {old} không trả lời.")
        print(f"  trả lời: {bus.query(f'#{old:03d}PID{new:03d}!', 0.2)!r}")
        time.sleep(0.2)
        pos, raw = bus.position(new)
        print(f"  ID {new}: {raw!r} -> {'OK' if pos is not None else 'LỖI'}")
        sys.exit(0 if pos is not None else 1)

    if a.scan:
        sys.exit(0 if scan(bus, a.scan_max) else 1)

    ids = a.ids or scan(bus, a.scan_max)
    if not ids:
        sys.exit("Không servo nào trả lời. Kiểm tra nguồn ngoài cho servo, chiều giắc, baud.")
    if len(ids) == 1 and not a.ids:
        print("Chỉ thấy 1 ID. Nếu đang cắm 2 servo thì chúng trùng ID: rút 1 con ra và đổi ID.")
    center = None if a.center is None else to_pos(a.center)
    ok = run_test(bus, ids, center, round(a.range * PER_DEG), a.time)
    print(f"\n===== KẾT QUẢ: {'PASS' if ok else 'FAIL'} =====")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
