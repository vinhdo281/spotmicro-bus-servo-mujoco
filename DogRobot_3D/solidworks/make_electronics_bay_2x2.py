# Electronics bay with the 2S2P pack as a 2x2 block of 21700 cells in its own box (needs: pip install cadquery).
#   python make_electronics_bay_2x2.py <STEP folder> <STL folder>
# Frame, board stands and stand-in boards come from make_electronics_bay.py (that version has the 4 cells flat under the deck).
#
# The box is 48 mm high, but there are only 27.8 mm under and 37.8 mm above the deck: it goes through a cut-out in the deck,
# cells across the robot. It is pushed in from below and held by 4 screws under the deck, so the pack comes out through the
# bottom cover without touching the boards.
# Behind the box: ZLink, its USB / power end to the right. In front: STM32 left, IMU and 5 V buck in the middle, ESP32-S3 right.
import json, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cadquery as cq
import make_electronics_bay as m
from make_electronics_bay import BASE, HOLE, PILOT_D, PILOT_Z, T, Z0, box, cyl, hexa, prism, slot_box

# ------------------------------------------------------------------ battery box, cells along X
CELL_D, CELL_L = 21.2, 70.2
PITCH, CELL_R, WALL = 21.8, 11.2, 1.8             # room 44.2 x 44.2 mm: the thickest cells (21.7 mm) + shrink wrap; no walls between
                                                  # the cells, a welded pack slides in as one block
END, CAV, LID = 2.4, 75.0, 4.0                    # closed end, room for cells + nickel strips + wires, lid
HB, XL = PITCH / 2 + CELL_R + WALL, (END + CAV + LID) / 2      # half height / half length outside
YB, ZB = -22.0, HB - 24.0                         # centre of the box; its bottom is at Z -24, 1.4 mm above the bottom cover
LID_P = 20.6                                      # lid screws, from the box axis
FLANGE, FLANGE_T = 9.0, 4.0
BOX_SCREWS = [(sx * 24.0, YB + sy * (HB + FLANGE / 2)) for sx in (-1, 1) for sy in (-1, 1)]

# ------------------------------------------------------------------ boards
STM_C, ESP_C = (-34.5, 30.8), (31.0, 38.0)
IMU_C, IMU_L = (-3.5, 15.5), 28.0
BUCK_C, BUCK_Z, BUCK_SCREWS = (2.5, 44.5), T + BASE + 4, [(0, -8.5), (0, 8.5)]
ZL_C, ZL_Z = (-15.5, -60.5), T + 6.5              # ZLink V1.0.3: 40 x 24 mm, two 3.2 mm holes 16 mm apart in the middle (product page)
OPENINGS = [(-22.0, -9.5, 24.0, 71.0), (28.0, 46.0, -72.0, -54.5), (-44.0, -37.5, -73.0, -54.5)]     # cables


def rail(x, y, length, along="X", notch=0.0):
    """T-slot for M3 nuts: takes any hole spacing. notch = half width of a gap in the middle (solder joints of the board)."""
    s = box(-length / 2, length / 2, -5, 5, T - 0.5, T + 6.5)
    c = box(-length / 2 - 1, length / 2 + 1, -2.95, 2.95, T + 2.1, T + 5.0).union(box(-length / 2 + 1.5, length / 2 - 1.5, -1.7, 1.7, T - 2.5, T + 7))
    if notch:
        c = c.union(box(-notch, notch, -6, 6, T + 3.5, T + 7))
    a = 90 if along == "Y" else 0
    return [w.rotate((0, 0, 0), (0, 0, 1), a).translate((x, y, 0)) for w in (s, c)]


def deck():
    d = m.deck_blank().cut(slot_box(-XL - 0.6, XL + 0.6, YB - HB - 0.5, YB + HB + 0.5, -1, T + 1, 2.0))     # the box ends are chamfered 1.2 mm
    for o in OPENINGS:
        d = d.cut(slot_box(*o, -1, T + 1, 3))
    pads = [(STM_C[0] + x, STM_C[1] + y, 12, 9) for x, y in m.STM_SCREWS]
    pads += [(ESP_C[0] + x, ESP_C[1] + y, w, 9) for (x, y), w in zip(m.ESP_SCREWS, (11, 18))]
    for x, y, a, b in pads:
        d = d.union(box(x - a / 2, x + a / 2, y - b / 2, y + b / 2, T - 0.5, Z0))
    rails = [rail(*IMU_C, IMU_L), rail(*ZL_C, 26.0, "Y", 5.8)]
    for s, c in rails:
        d = d.union(s)
    x, y = ZL_C                                   # ZLink: rest under the servo plugs, two small ones at the other end
    d = d.union(box(x - 15.95, x - 13.35, y - 10, y + 10, T - 0.5, ZL_Z))
    for sy in (-1, 1):
        a, b = sorted((sy * 10.4, sy * 12.0))
        d = d.union(box(x + 13.5, x + 17.5, y + a, y + b, T - 0.5, ZL_Z))
    for s, c in rails:
        d = d.cut(c)
    for x, y, a, b in pads:
        d = d.cut(cyl(x, y, PILOT_Z, Z0 + 1, PILOT_D))
    for x, y in BUCK_SCREWS:
        d = d.cut(cyl(BUCK_C[0] + x, BUCK_C[1] + y, -1, T + 1, PILOT_D))
    for x, y in BOX_SCREWS:                       # screws from below, nuts pressed in from above
        d = d.cut(cyl(x, y, -1, T + 1, HOLE)).cut(hexa(0, 0, 2.3, T + 1, 5.75).rotate((0, 0, 0), (0, 0, 1), 30).translate((x, y, 0)))
    d = d.cut(prism([(17.4, 60), (19.6, 60), (19.6, 65.5), (22, 65.5), (18.5, 72), (15, 65.5), (17.4, 65.5)], "XY", T - 0.6, T + 1).translate((-16, 1.6, 0)))
    for s, tx, ty, rot, h in (("STM32", *STM_C, 90, 4.5), ("ESP32", ESP_C[0] + 13.5, ESP_C[1] - 5, 90, 6), ("ZLINK", 17.5, -63, 0, 5), ("5V", BUCK_C[0] + 0.5, BUCK_C[1], 0, 6)):
        d = d.cut(cq.Workplane("XY").text(s, h, 2, combine=False).rotate((0, 0, 0), (0, 0, 1), rot).translate((tx, ty, T - 0.6)))
    return d


def _square(length):
    return cq.Workplane("YZ").rect(2 * HB, 2 * HB).extrude(length).edges("|X").fillet(3.0)


def _x_cyl(y, z, x0, x1, d):
    return cq.Workplane("YZ").center(y, z).circle(d / 2).extrude(x1 - x0).translate((x0, 0, 0))


def battery_box():
    """One section extruded along the cells: printed standing on the closed end, no support."""
    n = END + CAV
    s = _square(n).faces("<X").chamfer(1.2)
    f = box(0, n, -HB - FLANGE, HB + FLANGE, -ZB - FLANGE_T, -ZB).edges("|Z").chamfer(3.0)
    s = s.union(f)
    q = box(END, n + 1, -17.5, 17.5, -17.5, 17.5)
    for sy in (-1, 1):
        for sz in (-1, 1):
            q = q.union(_x_cyl(sy * PITCH / 2, sz * PITCH / 2, END, n + 1, 2 * CELL_R))
            s = s.cut(_x_cyl(sy * LID_P, sz * LID_P, n - 12, n + 1, PILOT_D))
    s = s.cut(q)
    s = s.cut(box(n - 9, n + 1, -5, 5, 15, HB + 1))              # wires leave at the top, between the cells
    for x in (19.0, 39.0, 59.0):                                 # vents at the bottom, between the cells
        s = s.cut(box(x - 6, x + 6, -1.5, 1.5, -HB - 1, -15))
    for x, y in BOX_SCREWS:
        s = s.cut(cyl(x + XL, y - YB, -ZB - FLANGE_T - 1, -ZB + 1, HOLE))
    return s.translate((-XL, YB, ZB))


def battery_lid():
    s = _square(LID).faces(">X").chamfer(1.2)
    for sy in (-1, 1):
        for sz in (-1, 1):
            s = s.cut(_x_cyl(sy * LID_P, sz * LID_P, -1, LID + 1, HOLE)).cut(_x_cyl(sy * LID_P, sz * LID_P, LID - 2.0, LID + 1, 6.2))
    s = s.cut(cq.Workplane("YZ").text("2S2P  8.4V", 6, 1, combine=False).translate((LID - 0.5, 0, 0)))
    return s.translate((XL - LID, YB, ZB))


def buck_tray():
    s = slot_box(-11.7, 11.7, -23, 23, T, T + BASE, 2)
    zt = T + BASE
    for px, py, pilot in ((-7.5, -14.9, 1), (7.5, 14.9, 1), (7.5, -14.9, 0), (-7.5, 14.9, 0)):       # LM2596: M3 on its diagonal holes, two rests
        s = s.union(cyl(px, py, zt - 0.5, BUCK_Z, 6.5 if pilot else 5))
        if pilot:
            s = s.cut(cyl(px, py, T - 1, BUCK_Z + 1, PILOT_D))
    for px, py in ((-8.6, -19.6), (8.6, -19.6), (-8.6, 19.6), (8.6, 19.6)):      # its soldered pins / wires
        s = s.cut(cyl(px, py, T - 1, zt + 1, 5.5))
    for y in (-4.0, 4.0):                         # module with other hole positions: two zip ties, they pass between tray and deck
        s = s.cut(box(-99, 99, y - 2.1, y + 2.1, T - 1, T + 1.5))
        for sx in (-1, 1):
            a, b = sorted((sx * 10.2, sx * 99))
            s = s.cut(box(a, b, y - 2.1, y + 2.1, T - 1, zt + 1))
    for x, y in BUCK_SCREWS:
        s = s.cut(cyl(x, y, T - 1, zt + 1, HOLE))
    return s.translate((*BUCK_C, 0))


# ------------------------------------------------------------------ stand-ins (check + assembly only)
def mock_pack():
    """4 cells and the nickel strips: series plate at the closed end, + and - strip at the lid end."""
    x0 = -XL + END + 0.8; r = CELL_D / 2; p = CELL_D / 2 + 0.05; s = None
    for sy in (-1, 1):
        for sz in (-1, 1):
            c = _x_cyl(sy * p, sz * p, x0, x0 + CELL_L, CELL_D)
            g = x0 + (CELL_L - 3.4 if sy < 0 else 2.6)            # groove = plus end
            c = c.cut(_x_cyl(sy * p, sz * p, g, g + 0.8, CELL_D + 1).cut(_x_cyl(sy * p, sz * p, g, g + 0.8, CELL_D - 1.2)))
            s = c if s is None else s.add(c)
    s = s.add(box(x0 - 0.2, x0, -15, 15, -15, 15))
    for sy in (-1, 1):
        a, b = sorted((sy * 6.6, sy * 14.6))
        s = s.add(box(x0 + CELL_L, x0 + CELL_L + 0.2, a, b, -15, 15))
    return s.translate((0, YB, ZB))


def mock_zlink():
    """Connector positions measured on the product photo; +y = servo sockets."""
    z = ZL_Z; s = slot_box(-12, 12, -20, 20, z, z + 1.6, 3)
    for sx in (-1, 1):
        s = s.cut(cyl(sx * 8, 0, z - 1, z + 3, 3.2))
    for x0, x1, y0, y1, h in ((-10.2, 0.1, 14.3, 20.0, 7.0), (0.4, 10.8, 14.3, 20.0, 7.0), (-4.8, 5.5, 9.4, 14.2, 6.0), (-6.0, 6.1, 5.6, 8.9, 8.5),
                              (-5.0, 5.4, 2.9, 5.4, 2.5), (-8.9, 0.0, -21.9, -7.4, 13.0), (1.0, 9.3, -20.4, -12.6, 3.3)):
        s = s.union(box(x0, x1, y0, y1, z + 1.5, z + 1.6 + h))
    return s.rotate((0, 0, 0), (0, 0, 1), 90).translate((*ZL_C, 0))


PARTS = dict(Circuitboard_Mount_2x2=deck, Battery_Box_2x2=battery_box, Battery_Box_2x2_Lid=battery_lid, Buck_Tray=buck_tray)
MOCKS = dict(Mock_Pack_2x2_21700=mock_pack, Mock_ZLink_40x24=mock_zlink)
# parts of make_electronics_bay.py that are used again, and how far they move (dx, dy, dz)
_d = lambda a, b, z=0.0: (round(a[0] - b[0], 3), round(a[1] - b[1], 3), z)
REUSED = dict(STM32_Stand=_d(STM_C, m.STM_C), Mock_STM32H523=_d(STM_C, m.STM_C), ESP32S3_Stand_28mm=_d(ESP_C, m.ESP_C), Mock_ESP32S3=_d(ESP_C, m.ESP_C),
              Mock_GY6500=_d(IMU_C, m.IMU_C), Mock_LM2596=_d(BUCK_C, m.BUCK_C, BUCK_Z - (m.Z0 + m.BASE + 4)))
PRINT_ROT = dict(Battery_Box_2x2=((0, 1, 0), -90), Battery_Box_2x2_Lid=((0, 1, 0), -90))


def main():
    m.PARTS, m.MOCKS, m.PRINT_ROT = PARTS, MOCKS, PRINT_ROT      # the exporter is the same
    built = m.main()
    with open(os.path.join(sys.argv[1], "offsets_2x2.json"), "w") as f:         # for insert_electronics_bay.py
        json.dump(REUSED, f, indent=1)
    return built


if __name__ == "__main__":
    main()
