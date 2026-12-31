"""Hai chan sau chay song song / buoc di, noi thang ZLink (dung boi web_test.py DirectWorker).

Goc khop q theo URDF (rad), hinh hoc giong isaac_rl/vmc.py. Moc servo lay tai TU THE GAP (do nguoi dung dat 30/12/2026):
vai thang, dui chech ra TRUOC 45 do, cang chan gap sat song song voi dui:
    xung = moc + chieu * (q - q_gap) * 2000/dai_goc moi do      (trai chieu +, phai chieu -)
Vai luon khoa tai moc. CHI chay khi robot duoc KE CAO, ban chan khong cham dat: hai chan sau khong tu giu thang bang.
"""
from __future__ import annotations

import json
import math
import os
import re
import time

CFG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rear_legs.json")
PER_DEG = 2000.0 / 270.0
CNT_LO, CNT_HI = 540, 2460              # chua le 2 dau hanh trinh servo
L1, L2 = (-0.07759, -0.07940), (0.08351, -0.08900)   # hong -> goi, goi -> tam ban chan (x truoc, z len) tai q = 0
A, B = math.hypot(*L1), math.hypot(*L2)
D0 = math.atan2(L1[1], L1[0]) - math.atan2(L2[1], L2[0])
Q_REF = (0.0, math.radians(-89.34), math.radians(-92.48))
HIP_LIM, KNEE_LIM = (-1.6, 0.9), (-1.10, 1.30)
X0, Z0 = 0.006, -0.165                  # ban chan so voi truc hong khi dung
DUTY = 0.6                              # phan chu ky ban chan "cham dat"
DT = 0.04
V_MIN = 5.5
STALL_DEG, STALL_N, LOST_N = 12.0, 4, 6    # lech ngoai dai goc vua gui, so lan lien tiep
STUCK_CMD, STUCK_GOT, STUCK_N = 7.0, 1.0, 12   # 12 lan doc lien tiep (~3.5 s): lenh doi >= 7 do ma servo dung yen -> ket
JOINTS = ("vai", "hong", "goi")

# (che do, sai buoc mm, nhac chan mm, tan so Hz, so chu ky). par = 2 chan cung pha, walk = lech nua chu ky
SCENARIO = [
    ("squat", 0, 25, 0.4, 3),
    ("par", 40, 20, 0.5, 4),
    ("walk", 0, 25, 0.6, 4),
    ("walk", 40, 25, 0.6, 6),
    ("walk", 50, 25, 0.9, 8),
    ("walk", -35, 25, 0.6, 4),
]
NAMES = {"squat": "nhun song song", "par": "buoc song song", "walk": "buoc di so le"}


def _rot(v, th):
    c, s = math.cos(th), math.sin(th)
    return v[0] * c + v[1] * s, -v[0] * s + v[1] * c


def fk(qh, qk):
    b = _rot(L2, qk)
    return _rot((L1[0] + b[0], L1[1] + b[1]), qh)


def ik(x, z):
    k = (x * x + z * z - A * A - B * B) / (2 * A * B)
    qk = -math.acos(max(-1.0, min(1.0, k))) - D0
    b = _rot(L2, qk)
    qh = math.atan2(L1[1] + b[1], L1[0] + b[0]) - math.atan2(z, x)
    return math.atan2(math.sin(qh), math.cos(qh)), qk


def foot(ph, step, lift, squat=False):
    """Vi tri ban chan (m) theo pha 0..1; van toc lien tuc tai luc cham / nhac chan nen khong giat."""
    ph %= 1.0
    if squat:
        return X0, Z0 + lift * 0.5 * (1 - math.cos(2 * math.pi * ph))
    if ph < DUTY:
        return X0 + step * (0.5 - ph / DUTY), Z0
    s = (ph - DUTY) / (1 - DUTY)
    m = -step * (1 - DUTY) / DUTY       # van toc cuoi pha dat, tinh theo s
    x = (2*s**3 - 3*s**2 + 1) * -step/2 + (s**3 - 2*s**2 + s) * m + (3*s**2 - 2*s**3) * step/2 + (s**3 - s**2) * m
    return X0 + x, Z0 + lift * math.sin(math.pi * s) ** 2


def segment(mode, step_mm, lift_mm, freq, cycles):
    """Sinh (qh, qk) cho [trai, phai] moi DT; bien do tang dan o dau va giam dan ve tu the dung o cuoi."""
    T = cycles / freq
    ramp = min(1.0 / freq, T / 2)
    n = int(round(T / DT))
    for i in range(n + 1):
        t = i * DT
        a = max(0.0, min(1.0, t / ramp, (T - t) / ramp))
        a = a * a * (3 - 2 * a)
        out = []
        for side in (0, 1):
            ph = t * freq + (0.5 if mode == "walk" and side else 0.0)
            out.append(ik(*foot(ph, a * step_mm / 1000, a * lift_mm / 1000, mode == "squat")))
        yield out


def load():
    c = {"ids": [1, 2, 3, 10, 11, 12], "ref": [875, 500, 505, 2130, 2500, 2500],
         "dir": [1, 1, 1, -1, -1, -1], "mode": [1, 1, 1, 1, 3, 1], "range": [270, 270, 270, 270, 180, 270], "checked": False}
    try:
        with open(CFG_FILE, encoding="utf-8") as f:
            saved = json.load(f)
        c.update({k: v for k, v in saved.items() if k in c} if "range" in saved else {})
    except (OSError, ValueError):
        pass
    return c


def save(c):
    with open(CFG_FILE, "w", encoding="utf-8") as f:
        json.dump(c, f, indent=1)


class Rear:
    """w = DirectWorker (cung thread, dung chung cong serial)."""

    def __init__(self, w):
        self.w, self.c, self.st = w, load(), {"vmin": 99.0}

    def name(self, k):
        return f"{'TRAI' if k < 3 else 'PHAI'}-{JOINTS[k % 3]} (ID {self.c['ids'][k]})"

    def counts(self, k, q):
        c = self.c
        return round(c["ref"][k] + c["dir"][k] * math.degrees(q - Q_REF[k % 3]) * 2000.0 / c["range"][k])

    def targets(self, legs):
        return [self.counts(3 * s + i, q) for s in (0, 1) for i, q in enumerate((0.0, *legs[s]))]

    def cmd(self, a):
        w, c, op = self.w, self.c, a[0]
        if op == "ref":
            pos = [w._read_pos(i) for i in c["ids"]]
            modes = self.modes()
            if None in pos or None in modes:
                return w._say("LOI: khong doc du 6 servo -> chua luu moc.")
            c.update(ref=pos, mode=modes, range=[180 if m in (3, 4) else 270 for m in modes], checked=False)
            w._say(f"Da luu moc tu the gap: {pos}, PMOD {modes}")
        elif op == "dir":
            k = int(a[1])
            c["dir"][k], c["checked"] = -c["dir"][k], False
            w._say(f"{self.name(k)}: chieu = {c['dir'][k]:+d}")
        elif op == "range":
            k = int(a[1])
            c["range"][k], c["checked"] = 450 - c["range"][k], False
            w._say(f"{self.name(k)}: dai goc = {c['range'][k]} do")
        elif op == "checked":
            c["checked"] = True
            w._say("Da xac nhan tu the dung cua 2 chan.")
        elif op == "cool":
            if any(s["torque"] == 1 for s in w.slots.values()):
                return w._say("LOI: nha luc truoc, so tay thay nguoi roi moi bam.")
            for s in w.slots.values():
                w._read_tv(s["id"])
                s["cold"] = s["temp"]
            return w._say("Lay so nhiet hien tai lam moc nguoi: "
                          + ", ".join(f"ID {s['id']} {s['temp']:.0f}C" for s in w.slots.values() if s["temp"] is not None))
        elif op == "heat":
            w.heat_off = a[1] == "0"
            w.note = ""
            return w._say("!! DA TAT BAO VE NHIET: khong ngat khi servo nong, tu so tay kiem tra !!" if w.heat_off
                          else "Da bat lai bao ve nhiet.")
        elif op == "home":
            return self.run([], 0.0, home=True)
        elif op == "hold":
            return self.run([], int(a[1]) / 100.0)
        elif op == "run":
            seg = SCENARIO if a[1] == "script" else [(a[1], float(a[2]), float(a[3]), float(a[4]), int(a[5]))]
            return self.run(seg)
        save(c)

    def modes(self):
        out = []
        for i in self.c["ids"]:
            m = None
            for _ in range(3):
                m = m or re.search(rf"#{i:03d}P?MOD(\d)!", self.w._xfer(f"#{i:03d}PMOD!", 0.08))
            out.append(int(m[1]) if m else None)
        return out

    def range_errors(self, segs):
        lo, hi, bad = [9999] * 6, [-9999] * 6, []
        prev, vmax = None, 0.0
        for s in segs:
            for legs in segment(*s):
                for qh, qk in legs:
                    if not (HIP_LIM[0] <= qh <= HIP_LIM[1] and KNEE_LIM[0] <= qk <= KNEE_LIM[1]):
                        return ["buoc qua dai / nhac qua cao, vuot gioi han khop"]
                if prev:
                    vmax = max(vmax, *(abs(math.degrees(p - q)) / DT for a, b in zip(prev, legs) for p, q in zip(a, b)))
                prev = legs
                for k, v in enumerate(self.targets(legs)):
                    lo[k], hi[k] = min(lo[k], v), max(hi[k], v)
        if vmax > 220:
            bad.append(f"khop quay {vmax:.0f} do/s > 220, giam tan so hoac buoc")
        return bad + [f"{self.name(k)} can xung {lo[k]}..{hi[k]} (cho phep {CNT_LO}..{CNT_HI})"
                      for k in range(6) if lo[k] < CNT_LO or hi[k] > CNT_HI]

    def _send_all(self, slots, tgt, ms, first=0):
        """first: servo se duoc doc ngay sau do, nhan lenh DAU goi (servo vua nhan lenh cuoi goi khong kip tra loi)."""
        for s, t in zip(slots, tgt):
            s["target"] = t
        w, pairs = self.w, list(zip(slots, tgt))
        w._send("".join(f"#{s['id']:03d}P{t:04d}T{ms:04d}!" for s, t in pairs[first:] + pairs[:first]))
        time.sleep(0.002)

    def run(self, segs, part=1.0, home=False):
        """Mo chan tu tu the gap ra tu the dung (part = 1/3: chi mo mot phan de xem), chay segs, ve lai cho cu, nha luc.
        home: chi dua chan ve moc (tu the gap) va giu luc o do."""
        w, c = self.w, self.c
        if segs and not c["checked"]:
            return w._say("LOI: chay 'Dung thu' va bam 'Dung tu the' truoc.")
        bad = self.range_errors(segs or [("squat", 0, 0, 1.0, 1)])
        if bad:
            return w._say("LOI: khong chay: " + "; ".join(bad))
        modes = self.modes()
        if modes != c["mode"]:
            return w._say(f"LOI: PMOD dang la {modes}, luc lay moc la {c['mode']} -> dat chan ve tu the gap va luu moc lai.")
        slots = [w._slot(i) for i in c["ids"]]
        for s in slots:
            if not w._read_tv(s["id"]):
                return w._say(f"LOI: ID {s['id']} khong tra loi nhiet do / ap -> khong chay.")
            if w._hot(s):
                return w._say(f"LOI: ID {s['id']} bao {s['temp']:.0f}C. So tay: neu nguoi that thi bam 'Servo deu nguoi'.")
        why = "loi"
        try:
            start = self._engage(slots)
            if start is None:
                return
            if home:
                w._say(f"Ve moc ban dau {c['ref']}...")
                self.st = self._new_state()
                why = self._glide(slots, [start[s["id"]] for s in slots], list(c["ref"]), self.st, (0, 2, 1))
                if not why and w._wait(0.5):
                    pos = [w._read_pos(i) for i in c["ids"]]
                    off = [f"{self.name(k)} doc {pos[k]}, moc {c['ref'][k]}" for k in range(6)
                           if pos[k] is None or abs(pos[k] - c["ref"][k]) > 5 * PER_DEG]
                    why = "chua ve toi moc: " + "; ".join(off) if off else None
                if not why and not w.abort:
                    return w._say("== DA VE MOC, dang giu luc. Bam 'Nha luc tat ca' neu khong dung nua ==")
                why = why or "nguoi dung bam DUNG"
            else:
                why = self._play(slots, start, segs, part)
        finally:
            if why or not home:                     # ve moc thanh cong thi giu luc
                w._release_all()
        w._say(f"== DUNG: {why}. Da nha luc ==" if why else "== XONG, da nha luc ==")
        w._say(f"Dien ap thap nhat luc chay: {self.st['vmin']:.1f}V")

    def _engage(self, slots):
        """Cap luc tung servo mot, tai goc dang dung: 6 con cap luc cung luc lam sut nguon va rot cong USB cua ZLink."""
        w, start = self.w, {}
        for k, s in enumerate(slots):
            p = w._read_pos(s["id"])
            if p is None:
                return w._say(f"LOI: {self.name(k)} khong tra loi -> khong chay.")
            start[s["id"]] = p
            w._say(f"Cap luc {self.name(k)} tai {p}")
            w._publish()
            w._engage(s)
            w._move(s, p, 300)
            if not w._wait(0.35):
                return w._say("Da dung theo yeu cau.")
            tv = w._read_tv(s["id"])
            if tv and tv[1] < V_MIN:
                return w._say(f"LOI: ID {s['id']} chi con {tv[1]:.1f}V khi cap luc -> nguon qua yeu.")
        return start

    def _new_state(self):
        return {"i": 0, "stall": [0] * 6, "lost": [0] * 6, "next": time.perf_counter(), "hist": [], "vmin": 99.0, "seen": [[] for _ in range(6)]}

    def _play(self, slots, start, segs, part):
        w = self.w
        stand = self.targets([ik(X0, Z0)] * 2)
        fold = self.targets([Q_REF[1:]] * 2)
        first = [round(a + (b - a) * part) for a, b in zip(fold, stand)]
        p0 = [start[s["id"]] for s in slots]
        st = self._new_state()
        self.st = st
        w._say("Mo chan ra tu the dung..." if part == 1 else f"Mo chan {90 * part:.0f} do...")
        why = self._glide(slots, p0, first, st, (0, 1, 2))
        if why:
            return why
        if not segs:
            w._say("Giu 6 giay: hai chan phai giong het nhau"
                   + (", dui chech ra SAU ~45 do, cang chan chech ra TRUOC ~45 do." if part == 1 else "."))
            for _ in range(int(6 / DT)):
                why = self._tick(slots, first, st)
                if why:
                    return why
        for s in segs:
            w._say(f"-- {NAMES[s[0]]}: buoc {s[1]:.0f} mm, nhac {s[2]:.0f} mm, {s[3]:.2f} Hz, {s[4]} chu ky")
            for legs in segment(*s):
                why = self._tick(slots, self.targets(legs), st)
                if why:
                    return why
            for _ in range(int(0.4 / DT)):
                why = self._tick(slots, stand, st)
                if why:
                    return why
        w._say("Ve lai vi tri luc dau...")
        return self._glide(slots, first, p0, st, (2, 1, 0))

    def _glide(self, slots, a, b, st, order):
        """Di cham tu a toi b, tung cap khop trai + phai mot (0 vai, 1 hong, 2 goi): toi da 2 servo quay cung luc."""
        cur = list(a)
        for joint in order:
            ks = (joint, joint + 3)
            far = max(abs(b[k] - a[k]) * self.c["range"][k] / 2000.0 for k in ks)
            n = max(8, int(far / 20.0 / DT))       # trung binh 20 do/s
            for i in range(1, n + 1):
                u = i / n
                u = u * u * (3 - 2 * u)
                for k in ks:
                    cur[k] = round(a[k] + (b[k] - a[k]) * u)
                why = self._tick(slots, list(cur), st)
                if why:
                    return why
        return None

    def _tick(self, slots, tgt, st):
        """Gui 6 goc, doc lai 1 servo (xoay vong). Tra ve ly do neu phai dung."""
        w = self.w
        if w.abort:
            return "nguoi dung bam DUNG"
        self._send_all(slots, tgt, int(DT * 1000) + 10, st["i"] % 6)
        st["hist"] = (st["hist"] + [tgt])[-6:]
        i, st["i"] = st["i"], st["i"] + 1
        k = i % 6
        s = slots[k]
        if i % 5 == 4:                              # 5 va 6 nguyen to cung nhau -> do nhiet / ap lan luot ca 6 con
            tv = w._read_tv(s["id"])
            if tv:
                st["vmin"] = min(st["vmin"], tv[1])
                if tv[1] < V_MIN:
                    return f"ID {s['id']} chi con {tv[1]:.1f}V, nguon sut"
            if w._hot(s):
                return f"ID {s['id']} nong {s['temp']:.0f}C"
        else:
            p = w._read_pos(s["id"], tries=1, timeout=0.02)
            if p is None:
                st["lost"][k] += 1
                if st["lost"][k] >= LOST_N:
                    return f"ID {s['id']} mat tin hieu"
            else:
                st["lost"][k] = 0
                # servo tre ~0.1-0.2 s: so voi dai goc da gui gan day, khong phai chi goc moi nhat
                rec = [h[k] for h in st["hist"]]
                err = max(min(rec) - p, p - max(rec), 0) / PER_DEG
                st["stall"][k] = st["stall"][k] + 1 if err > STALL_DEG else 0
                if st["stall"][k] >= STALL_N:
                    return f"ID {s['id']} lech {err:.0f} do, co the bi ket"
                seen = st["seen"][k] = (st["seen"][k] + [(tgt[k], p)])[-STUCK_N:]
                want, got = ((max(c) - min(c)) / PER_DEG for c in zip(*seen))
                if len(seen) == STUCK_N and want >= STUCK_CMD and got < STUCK_GOT:
                    return f"ID {s['id']} dung yen khi lenh doi {want:.0f} do, co the bi ket"
        if i % 3 == 0:
            w._publish()
        st["next"] += DT
        wait = st["next"] - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        elif wait < -0.1:
            st["next"] = time.perf_counter()
        return None
