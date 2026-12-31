# Electronics bay in the body: deck, board stands, power tray and battery cradle (needs: pip install cadquery).
# FIRST VERSION. In use now: make_electronics_bay_2x2.py (battery box 2x2). It takes the frame, the STM32 / ESP32 stands and the
# stand-in boards from this file; deck, power tray, cradle and stop of this file are not used any more.
#   python make_electronics_bay.py <STEP folder> <STL folder>
# Frame = frame of "Circuitboard Mount (Template)": +X right of the robot, +Y front, +Z up, deck z 0..5.
# In the assembly: x = Y - 108, y = -X - 100, z = Z + 194.0 (0.25 mm lower than the old deck: it rests on the lips of the sides).
#
# Under the deck: 2S2P pack of 21700 cells (4 cells side by side, cell axis along the robot). It cannot sit in the middle:
#   the bottom cover has two screw bosses at Y 23..34 that reach up to Z -21.5, so the cradle ends at Y = 22.
# On the deck: IMU on a T-slot rail in the middle, STM32 left, ESP32-S3 right (antenna to the front), ZLink + 5 V buck behind.
# Boards stand on their two header strips (pins DOWN, parts UP), 23 mm above the deck so that Dupont plugs fit on the pins;
# two zip ties per board hold them. No screw goes through the deck above the battery.
import math, os, sys
import cadquery as cq

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
H523_STEP = os.path.join(REPO, "cad", "vendor", "weact_h523", "h523_CxTx.step")
BUCK_STEP = os.path.join(REPO, "DogRobot_3D", "step", "electronics", "LM2596S.step")

# ------------------------------------------------------------------ sizes to change when your parts differ
CELL_D, CELL_PITCH, PACK_L = 21.2, 21.4, 72.0      # 21700 cells; pack length with nickel strips and shrink wrap
FOAM = 1.1                                        # foam under / over the pack
BOARD_H = 23.0                                    # PCB underside above the deck (Dupont housing 14 + strip 2.5 + bend)
STM32 = dict(row=15.24, n=20, pcb=(20.8, 52.8, 1.5))    # WeAct STM32H523 (official STEP); strips sit 0.875 mm towards the USB end
STM_OFF = 0.875
ESP_28 = dict(row=25.40, n=22, pcb=(28.0, 57.0, 1.6))   # ESP32-S3 board 28 mm wide, two USB-C
ESP_25 = dict(row=22.86, n=22, pcb=(25.4, 62.7, 1.6))   # ESP32-S3-DevKitC-1 by Espressif, 25.4 mm wide
ZLINK = (33.0, 42.0)                              # WRONG: the real ZLink is 24 x 40 mm, the tray below does not fit it
BUCK = (21.0, 43.5)                               # LM2596 module

# ------------------------------------------------------------------ layout on the deck
T = 5.0                                           # deck thickness
PAD_H = 4.0                                       # pads under the stands: room for cables, zip ties and the cradle hooks
BASE = 3.0                                        # base thickness of stands and tray
Z0 = T + PAD_H                                    # underside of stands and tray
ZP = T + BOARD_H                                  # underside of STM32 / ESP32 PCB
PILOT_D, PILOT_Z, HOLE = 2.6, 1.5, 3.4            # M3 straight into plastic; blind, 1.5 mm left above the battery
STM_C, ESP_C = (-34.5, 27.0), (29.5, 38.0)        # centre of the header strips
STM_SCREWS = [(0, -13), (0, 13)]                  # relative to the centre
ESP_SCREWS = [(4.0, -16), (0, 6.5)]
ZL_C, BUCK_C = (-29.5, -43.0), (5.0, -43.0)
TRAY = (-47.6, 17.8, -66.0, -20.0)
TRAY_SCREWS = [(-9.2, -61.5), (-9.2, -24.5), (-38.0, -17.0)]
TRAY_REST = (-42.5, -61.0)                        # pad without screw
IMU_C, IMU_L = (-3.5, 6.0), 28.0                  # T-slot rail along X
HOOK_X, HOOK_W = 22.0, 10.0                       # cradle hooks
TAB = (39.5, -68.0)                               # cradle screws (nuts on top of the deck, behind the tray)
WIRE_HOLE = (18.4, 32.2, -72.0, -55.5)            # battery cable, an XT60 goes through

# cradle profile: 1.5 mm inside the bottom cover (flat to |X| = 29.5, then radius 25 about (29.5, -3))
CAX, CAZ, COVER_R, COVER_Z = 29.5, -3.0, 25.0, -28.0
GAP, WALL, HALF_OUT = 1.55, 2.2, 47.5
Y_FRONT, Y_REAR = 22.0, -73.5
FRONT_T = 2.4
TOP = -0.35                                       # cradle top edge (deck underside is 0)


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl(x, y, z0, z1, d):
    return cq.Workplane("XY").circle(d / 2).extrude(z1 - z0).translate((x, y, z0))


def hexa(x, y, z0, z1, af):                       # flats parallel to Y
    return cq.Workplane("XY").polygon(6, af / math.cos(math.pi / 6)).extrude(z1 - z0).rotate((0, 0, 0), (0, 0, 1), 30).translate((x, y, z0))


def prism(pts, plane, a, b):
    """Polygon extruded from a to b along the normal axis of the plane. XY: (x, y) along z; XZ: (x, z) along y; YZ: (y, z) along x."""
    if plane == "XZ":                             # the normal of the XZ plane is -Y
        return cq.Workplane("XZ").polyline(pts).close().extrude(-(b - a)).translate((0, a, 0))
    w = cq.Workplane(plane).polyline(pts).close().extrude(b - a)
    return w.translate((0, 0, a) if plane == "XY" else (a, 0, 0))


def slot_box(x0, x1, y0, y1, z0, z1, r):
    return box(x0, x1, y0, y1, z0, z1).edges("|Z").fillet(r)


# ------------------------------------------------------------------ printed parts
def deck_blank():
    """Outline of the original deck without its two big slots, with 0.3 mm play per side: the original is wider than the
    gap between the chassis sides (0.5 mm per side at the tongue, 1 mm per side at the ends)."""
    d = box(-53.2, 53.2, -59.5, 59.5, 0, T).union(box(-48.2, 48.2, -74.8, 74.8, 0, T))
    d = d.edges("|Z").chamfer(0.4)
    d = d.faces("<Z or >Z").edges().chamfer(0.4)
    # The tongue ends (|Y| 50..60) sit in a slot 5.5 mm high. Ribs of 0.4 mm take up the play, so deck and IMU do not rattle;
    # scrape them if the fit is too tight.
    for sx in (-1, 1):
        for y in (-57.4, -52.6, 52.6, 57.4):
            d = d.union(prism([(sx * x, z) for x, z in ((48.7, T - 0.5), (48.7, T + 0.4), (51.2, T + 0.4), (52.6, T), (52.6, T - 0.5))], "XZ", y - 0.7, y + 0.7))
    return d


def deck():
    d = deck_blank()
    d = d.cut(slot_box(-17.5, 10.5, 31, 71, -1, T + 1, 6))                       # cables to the head / front legs
    d = d.cut(slot_box(*WIRE_HOLE, -1, T + 1, 2.5))
    pads = [(STM_C[0] + x, STM_C[1] + y, 12, 9, True) for x, y in STM_SCREWS]
    pads += [(ESP_C[0] + ESP_SCREWS[0][0], ESP_C[1] + ESP_SCREWS[0][1], 11, 9, True), (ESP_C[0] + ESP_SCREWS[1][0], ESP_C[1] + ESP_SCREWS[1][1], 18, 9, True)]
    pads += [(x, y, 9, 9, True) for x, y in TRAY_SCREWS] + [(*TRAY_REST, 8, 8, False)]
    for x, y, a, b, screw in pads:
        d = d.union(box(x - a / 2, x + a / 2, y - b / 2, y + b / 2, T - 0.5, Z0))
    # IMU rail: M3 nuts slide in the channel, so any hole spacing works
    x, y = IMU_C
    d = d.union(box(x - IMU_L / 2, x + IMU_L / 2, y - 5, y + 5, T - 0.5, T + 6.5))
    d = d.cut(box(x - IMU_L, x + IMU_L, y - 2.95, y + 2.95, T + 2.1, T + 5.0).intersect(box(x - IMU_L / 2 - 1, x + IMU_L / 2 + 1, -99, 99, 0, 20)))
    d = d.cut(box(x - IMU_L / 2 + 1.5, x + IMU_L / 2 - 1.5, y - 1.7, y + 1.7, T - 2.5, T + 7))
    for px, py, a, b, screw in pads:
        if screw:
            d = d.cut(cyl(px, py, PILOT_Z, Z0 + 1, PILOT_D))
    for sx in (-1, 1):                            # cradle: two slots for the hooks, two nut pockets
        d = d.cut(box(sx * HOOK_X - HOOK_W / 2 - 0.3, sx * HOOK_X + HOOK_W / 2 + 0.3, Y_FRONT - FRONT_T - 0.2, Y_FRONT + 4.8, -1, T + 1))
        d = d.cut(cyl(sx * TAB[0], TAB[1], -1, T + 1, HOLE)).cut(hexa(sx * TAB[0], TAB[1], 2.3, T + 1, 5.75))
    # front arrow and names
    d = d.cut(prism([(-4.6, 14), (-2.4, 14), (-2.4, 21), (0, 21), (-3.5, 27.5), (-7, 21), (-4.6, 21)], "XY", T - 0.6, T + 1))
    for s, tx, ty, rot in (("STM32", STM_C[0], STM_C[1], 90), ("ESP32", ESP_C[0] + 10.5, ESP_C[1] - 5, 90), ("ZLINK", ZL_C[0], ZL_C[1], 0),
                           ("5V", BUCK_C[0], BUCK_C[1], 0), ("PIN", 34.0, -47, 0)):
        d = d.cut(cq.Workplane("XY").text(s, 6.5, 2, combine=False).rotate((0, 0, 0), (0, 0, 1), rot).translate((tx, ty, T - 0.6)))
    return d


def dev_stand(b, screws, ties):
    """Stand for a board with two header strips (pins down). The walls sit between the strips, the ears hold the strip ends."""
    rin, rout, half = b["row"] / 2 - 1.27, b["row"] / 2 + 1.27, b["n"] * 1.27
    wo = rin - 0.25; wi = wo - 2.2
    L = half + 0.3 + 2.4
    s = box(-wo, wo, -L, L, Z0, Z0 + BASE)
    for sx in (-1, 1):
        a, c = sorted((sx * wi, sx * wo))
        s = s.union(box(a, c, -L, L, Z0, ZP))
    s = s.cut(box(-99, 99, half - 10, 99, ZP - 1.6, 99)).cut(box(-99, 99, -99, -half + 10, ZP - 1.6, 99))   # solder joints of the USB / SWD connectors
    we, zt = rout - 0.2, ZP - 1.0
    for sx in (-1, 1):
        for sy in (-1, 1):
            y0, y1 = sorted((sy * (half + 0.3), sy * L))
            s = s.union(prism([(sx * wi, zt), (sx * we, zt), (sx * we, zt - 1.7), (sx * wo, zt - 1.7 - (we - wo)), (sx * wi, zt - 1.7 - (we - wo))], "XZ", y0, y1))
    for sy in (-1, 1):                            # cross walls near the ends keep the long walls straight
        y0, y1 = sorted((sy * (L - 2.2), sy * L))
        s = s.union(box(-wo, wo, y0, y1, Z0, Z0 + 9))
    for y in (-half / 2 - 1, half / 2 + 1):       # windows: pointed top, no support
        s = s.cut(prism([(y - 5, Z0 + 6), (y + 5, Z0 + 6), (y + 5, Z0 + 10), (y, Z0 + 15), (y - 5, Z0 + 10)], "YZ", -99, 99))
    for x, y in screws:
        s = s.cut(cyl(x, y, Z0 - 1, Z0 + BASE + 1, HOLE))
    for y, w in ties:                             # zip tie grooves under the base
        s = s.cut(box(-99, 99, y - w / 2, y + w / 2, Z0 - 1, Z0 + 0.8))
        for sx in (-1, 1):
            a, c = sorted((sx * (wo - 0.9), sx * 99))
            s = s.cut(box(a, c, y - w / 2, y + w / 2, Z0 - 1, Z0 + BASE + 2))
    return s


def power_tray():
    x0, x1, y0, y1 = TRAY
    s = slot_box(x0, x1, y0, y1, Z0, Z0 + BASE, 2)
    ex, ey = TRAY_SCREWS[2]
    s = s.union(slot_box(ex - 5, ex + 5, y1 - 6, ey + 5, Z0, Z0 + BASE, 2))      # ear for the front left screw
    zt = Z0 + BASE
    for sx in (-1, 1):                            # ZLink rests on two ribs near its edges
        cx = ZL_C[0] + sx * (ZLINK[0] / 2 - 2.5)
        s = s.union(box(cx - 1.5, cx + 1.5, ZL_C[1] - 18, ZL_C[1] + 18, zt - 0.5, zt + 4))
    for px, py in ((-7.5, -14.9), (7.5, 14.9)):   # LM2596: two M3 posts on its diagonal holes
        s = s.union(cyl(BUCK_C[0] + px, BUCK_C[1] + py, zt - 0.5, zt + 4, 6.5))
        s = s.cut(cyl(BUCK_C[0] + px, BUCK_C[1] + py, Z0 - 1, zt + 5, PILOT_D))      # through: M3x8 ends in the gap above the deck
    for px, py in ((7.5, -14.9), (-7.5, 14.9)):   # plain rests on the other two corners
        s = s.union(cyl(BUCK_C[0] + px, BUCK_C[1] + py, zt - 0.5, zt + 4, 5))
    for px, py in ((-8.6, -19.6), (8.6, -19.6), (-8.6, 19.6), (8.6, 19.6)):       # room for soldered pins / wires of the LM2596
        s = s.cut(cyl(BUCK_C[0] + px, BUCK_C[1] + py, Z0 - 1, zt + 1, 5.5))
    for y in (-50.0, -33.0):                      # zip ties: notches at the outer edges, slots between the boards
        s = s.cut(box(x0 - 1, x0 + 2.2, y - 2.6, y + 2.6, Z0 - 1, zt + 9))
        s = s.cut(box(x1 - 2.0, x1 + 1, y - 2.6, y + 2.6, Z0 - 1, zt + 9))
        s = s.cut(slot_box(-12.6, -5.8, y - 2.6, y + 2.6, Z0 - 1, zt + 1, 1))
    for x, y in TRAY_SCREWS:
        s = s.cut(cyl(x, y, Z0 - 1, zt + 1, HOLE))
    return s


def _profile(r, z, half, top):
    """Closed trough section (XZ), arcs concentric with the bottom cover."""
    dx = half - CAX
    za = CAZ - math.sqrt(r * r - dx * dx)
    m = math.radians(-90 + 0.5 * math.degrees(math.asin(dx / r)))
    mid = (CAX + r * math.cos(m), CAZ + r * math.sin(m))
    return (cq.Workplane("XZ").moveTo(-CAX, z).lineTo(CAX, z).threePointArc(mid, (half, za)).lineTo(half, top)
            .lineTo(-half, top).lineTo(-half, za).threePointArc((-mid[0], mid[1]), (-CAX, z)).close())


def cradle():
    ro, zo = COVER_R - GAP, COVER_Z + GAP
    L = Y_FRONT - Y_REAR
    s = _profile(ro, zo, HALF_OUT, TOP).extrude(L).translate((0, Y_FRONT, 0))
    inner = _profile(ro - WALL, zo + WALL, HALF_OUT - WALL + 0.1, TOP + 5).extrude(L).translate((0, Y_FRONT - FRONT_T, 0))
    s = s.cut(inner)
    s = s.cut(box(-99, 99, -99, -60, -99, -12))   # open at the rear: cable and stops
    hi = HALF_OUT - WALL + 0.1
    for sx in (-1, 1):
        s = s.union(prism([(sx * (hi + 0.5), -50.0), (sx * hi, -50.0), (sx * 33.5, -50.0 - (hi - 33.5)), (sx * 33.5, Y_REAR), (sx * (hi + 0.5), Y_REAR)], "XY", TOP - 2.5, TOP))
        s = s.cut(cyl(sx * TAB[0], TAB[1], -9, 9, HOLE))
        x0, x1 = sx * HOOK_X - HOOK_W / 2, sx * HOOK_X + HOOK_W / 2
        s = s.union(box(x0, x1, Y_FRONT - FRONT_T, Y_FRONT, TOP - 1, T + 2.8))
        s = s.union(box(x0, x1, Y_FRONT - 6.4, Y_FRONT, T + 0.35, T + 2.8))
    for x in (-20, 0, 20):                        # windows, 45 deg point to the rear: printed standing on the front wall
        for y in (4, -31):
            s = s.cut(prism([(x - 7.5, y + 9), (x + 7.5, y + 9), (x + 7.5, y - 4), (x, y - 11.5), (x - 7.5, y - 4)], "XY", zo - 3, zo + 6))
    s = s.cut(cq.Workplane("XZ").rect(34, 9).extrude(9).translate((0, Y_FRONT + 3, -13)))
    return s


def battery_stop(shift=0.0):
    """Symmetric about its screw, so the same part fits left and right. Slides +3 / -2.5 mm: packs of about 70..77 mm."""
    z1 = TOP - 2.5; z0 = z1 - 2.5
    c, h = TAB[0], 5.7
    s = box(c - h, c + h, -71.5, -55.8, z0, z1)
    s = s.union(box(c - h, c + h, -58.3, -55.8, -16, z1))
    for x in (c - h, c + h - 2.0):
        s = s.union(prism([(-58.3, z0), (-64.0, z0), (-58.3, z0 - 8)], "YZ", x, x + 2.0))
    s = s.cut(box(c - HOLE / 2, c + HOLE / 2, -80, -65.5, -9, 0)).cut(cyl(c, -65.5, -9, 0, HOLE))
    return s.translate((0, shift, 0))


# ------------------------------------------------------------------ stand-ins for the bought parts (check + assembly only)
def strips(b):
    s = None
    for sx in (-1, 1):
        x = sx * b["row"] / 2
        q = box(x - 1.27, x + 1.27, -b["n"] * 1.27, b["n"] * 1.27, ZP - 2.5, ZP)
        for i in range(b["n"]):
            y = (i - (b["n"] - 1) / 2) * 2.54
            q = q.union(box(x - 0.32, x + 0.32, y - 0.32, y + 0.32, ZP - 8.5, ZP - 2.4))
        s = q if s is None else s.add(q)
    return s


def mock_stm32():
    keep = {}                                     # without the parts under 2 mm (resistors, solder) and without doubled solids
    for x in cq.importers.importStep(H523_STEP).solids().vals():
        q = x.BoundingBox()
        if max(q.xlen, q.ylen, q.zlen) >= 2:
            keep[tuple(round(v, 1) for v in (q.xmin, q.ymin, q.zmin, q.xmax, q.ymax, q.zmax))] = x
    c = cq.Compound.makeCompound(list(keep.values())).rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), 90)   # USB end to -Y
    c = c.translate(cq.Vector(STM32["pcb"][0] / 2, -STM32["pcb"][1] / 2 + STM_OFF, ZP + 1.5))
    return cq.Workplane(obj=c).add(strips(STM32)).translate((*STM_C, 0))


def mock_esp(b):
    w, l, t = b["pcb"]
    s = slot_box(-w / 2, w / 2, -l / 2, l / 2, ZP, ZP + t, 1)
    s = s.union(box(-9, 9, l / 2 - 25.5, l / 2, ZP + t, ZP + t + 0.8)).union(box(-8.8, 8.8, l / 2 - 24.5, l / 2 - 6.5, ZP + t, ZP + t + 3.2))
    for sx in (-1, 1):
        s = s.union(box(sx * 6.6 - 4.5, sx * 6.6 + 4.5, -l / 2 - 0.8, -l / 2 + 6.6, ZP + t, ZP + t + 3.2))
    return s.add(strips(b)).translate((*ESP_C, 0))


def mock_imu():
    z = T + 6.5; x, y = IMU_C                      # hole spacing is only a drawing: the rail takes any
    s = box(x - 12.75, x + 12.75, y - 12.6, y + 2.8, z, z + 1.6)
    for dx in (-10.0, 10.0):
        s = s.cut(cyl(x + dx, y, z - 1, z + 3, 3.0))
    s = s.union(box(x - 1.5, x + 1.5, y - 6.5, y - 3.5, z + 1.6, z + 2.5))
    return s.union(box(x - 12.7, x + 12.7, y - 12.4, y - 9.9, z + 1.6, z + 4.1))


def mock_zlink():
    z = Z0 + BASE + 4; w, l = ZLINK; x, y = ZL_C
    return box(x - w / 2, x + w / 2, y - l / 2, y + l / 2, z, z + 1.6).union(box(x - w / 2 + 3, x + w / 2 - 3, y - l / 2 + 4, y + l / 2 - 4, z + 1.6, z + 9.6))


def mock_buck():
    sol = cq.importers.importStep(BUCK_STEP).solids().vals()
    sol = [x for x in sol if x.BoundingBox().xlen > 3 or abs(x.Center().x) + abs(x.Center().y) > 0.5]   # its 4 terminal pins are misplaced at the origin
    z = min(x.BoundingBox().zmin for x in sol if x.BoundingBox().ylen > 40)
    c = cq.Compound.makeCompound(sol)
    return cq.Workplane(obj=c.translate(cq.Vector(*BUCK_C, Z0 + BASE + 4 - z)))


def mock_pack():
    r = CELL_D / 2; z = COVER_Z + GAP + WALL + FOAM + r + 0.3; y1 = Y_FRONT - FRONT_T - 1.0
    s = cq.Workplane("XZ").slot2D(3 * CELL_PITCH + CELL_D + 0.6, CELL_D + 0.6).extrude(PACK_L).translate((0, y1, z))
    return s


PARTS = dict(
    Circuitboard_Mount_Electronics=deck,
    # STM32 ties: over the USB shell and over the MCU (clear of KEY / BOOT0 / NRST and of the SWD header); third groove = spare
    STM32_Stand=lambda: dev_stand(STM32, STM_SCREWS, [(-21.5, 5), (1.0, 5), (24.0, 4)]).translate((*STM_C, 0)),
    ESP32S3_Stand_28mm=lambda: dev_stand(ESP_28, ESP_SCREWS, [(-24.5, 6), (16.5, 6)]).translate((*ESP_C, 0)),
    ESP32S3_Stand_25mm=lambda: dev_stand(ESP_25, ESP_SCREWS, [(-24.5, 6), (16.5, 6)]).translate((*ESP_C, 0)),
    Power_Tray=power_tray,
    Battery_Cradle=cradle,
    Battery_Stop=lambda: battery_stop(2.0),
)
MOCKS = dict(
    Mock_Battery_2S2P_21700=mock_pack, Mock_STM32H523=mock_stm32, Mock_ESP32S3=lambda: mock_esp(ESP_28),
    Mock_GY6500=mock_imu, Mock_ZLink=mock_zlink, Mock_LM2596=mock_buck,
)
# print orientation: rotation (axis, degrees) that puts the flat side on the bed
PRINT_ROT = dict(Battery_Cradle=((1, 0, 0), -90), Battery_Stop=((1, 0, 0), 180))


def shape(w):
    v = w.vals()
    return v[0] if len(v) == 1 else cq.Compound.makeCompound(v)


def main():
    step_dir, stl_dir = sys.argv[1], sys.argv[2]
    os.makedirs(step_dir, exist_ok=True); os.makedirs(stl_dir, exist_ok=True)
    from OCP.Interface import Interface_Static
    from OCP.STEPControl import STEPControl_Controller
    STEPControl_Controller.Init_s()
    assert Interface_Static.SetIVal_s("write.step.assembly", 0)      # several solids -> one part, not an assembly
    built = {}
    for n, f in {**PARTS, **MOCKS}.items():
        w = f(); s = shape(w); built[n] = s
        sol = s.Solids()
        if n in PARTS:
            assert len(sol) == 1 and s.isValid(), (n, "solids", len(sol), "valid", s.isValid())
        b = s.BoundingBox()
        print(f"{n:32s} vol {sum(x.Volume() for x in sol) / 1000:7.2f} cm3  X {b.xmin:6.1f}..{b.xmax:5.1f}  Y {b.ymin:6.1f}..{b.ymax:5.1f}  Z {b.zmin:6.1f}..{b.zmax:5.1f}")
        cq.exporters.export(cq.Workplane(obj=s), os.path.join(step_dir, n + ".step"), opt={"write_pcurves": n in PARTS})   # smaller files for the stand-ins
        if n in PARTS:
            ax, deg = PRINT_ROT.get(n, ((0, 0, 1), 0))
            p = s.rotate(cq.Vector(0, 0, 0), cq.Vector(*ax), deg)
            q = p.BoundingBox()
            p = p.translate(cq.Vector(-q.xmin, -q.ymin, -q.zmin))
            cq.exporters.export(cq.Workplane(obj=p), os.path.join(stl_dir, n + ".STL"), tolerance=0.02, angularTolerance=0.15)
    return built


if __name__ == "__main__":
    main()
