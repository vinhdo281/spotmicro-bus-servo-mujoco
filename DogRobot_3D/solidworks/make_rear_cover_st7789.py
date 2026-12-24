# Rear cover: replace the 1.8" TFT mount with a 1.54" 8-pin ST7789 240x240 module (vendor drawing) at the old position.
# Module (drawing): PCB 32 x 43.7 x 1.08; glass (BL) 31.52 x 33.72 x 1.5, 4.97 mm from the header end;
# active area 27.72 sq, starts 6.40 mm from the header end; 4 holes R1.77 at 26.95 x 38.7 (2.5 mm from PCB ends);
# 8-pin header row 1.45 mm from the header end, pin tails stick out on the glass side.
import shutil, atexit, win32com.client, pythoncom
from win32com.client import VARIANT
D = r"D:\HUST\Project\spotmicro-bus-servo-mujoco\DogRobot_3D\solidworks"
SRC, DST = D + r"\Rear_Cover.SLDPRT", D + r"\Rear_Cover_ST7789_154.SLDPRT"
mm = 1e-3
PCB_L, PCB_W = 43.7, 32.0          # along cover X (header end at +X), along cover Y
AA_C_FROM_TOP = 6.40 + 27.72 / 2  # active-area centre measured from the header end
HOLE_DX, HOLE_DY = 38.7, 26.95     # hole spacing (X along PCB length, Y across)
HDR_FROM_TOP = 1.45
GLASS_T = 1.5
WIN = 28.6                         # window over the 27.72 active area
CLR_X, CLR_Y = 0.3, 0.6            # pocket clearance per side (Y larger: folded FPC on one side edge)
WALL, PLATE = 1.6, 2.0
BOSS_R, PILOT_R, SKIN = 2.2, 0.85, 0.6   # M2 self-tap pilot 1.7 mm, blind, 0.6 mm front skin
CX, CY = 37.5, 40.0                # old screen-window centre -> active-area centre
OLD_WIN = (18.9, 24.9, 56.1, 55.1)
OLD_HOLES = [(14.5, 25.0), (14.5, 55.0), (64.5, 25.0), (64.5, 55.0)]
OLD_FRAME_IN_X0 = 12.25

top = CX + AA_C_FROM_TOP                      # PCB header-end edge (x)
bot = top - PCB_L
px0, px1 = bot - CLR_X, top + CLR_X
py0, py1 = CY - PCB_W / 2 - CLR_Y, CY + PCB_W / 2 + CLR_Y
hx = [top - (PCB_L - HOLE_DX) / 2, top - (PCB_L - HOLE_DX) / 2 - HOLE_DX]
holes = [(x, CY + s * HOLE_DY / 2) for x in hx for s in (-1, 1)]
z_pcb = PLATE + GLASS_T                       # PCB front face (glass rests on the plate)
hdr_x = top - HDR_FROM_TOP

sw = win32com.client.Dispatch("SldWorks.Application")
def M(o, *n):
    for x in n: o._FlagAsMethod(x)
    return o
M(sw, "OpenDoc6", "ActivateDoc3", "GetOpenDocumentByName", "CloseDoc", "GetUserPreferenceToggle", "SetUserPreferenceToggle")
PREFS = [9, 95, 249] + list(range(266, 281))   # auto relations, infer-from-model, inference, all snaps
saved = {k: sw.GetUserPreferenceToggle(k) for k in PREFS}
for k in PREFS: sw.SetUserPreferenceToggle(k, False)
atexit.register(lambda: [sw.SetUserPreferenceToggle(k, v) for k, v in saved.items()] and print("restored sketch prefs"))
old = sw.GetOpenDocumentByName(DST)
if old is not None: sw.CloseDoc(M(old, "GetTitle").GetTitle()); print("closed previous copy")
shutil.copyfile(SRC, DST)
err = VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0); wrn = VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
doc = sw.OpenDoc6(DST, 1, 1, "", err, wrn); print("open", err.value, wrn.value)
M(doc, "SetAddToDB", "SetDisplayWhenAdded", "ClearSelection2", "GetBodies2", "ForceRebuild3", "Save3", "SaveAs3", "GetTitle", "GetActiveSketch2")
sw.ActivateDoc3(doc.GetTitle(), False, 0, err)
ext, sm, fm = doc.Extension, doc.SketchManager, doc.FeatureManager
M(ext, "SelectByID2"); M(sm, "InsertSketch", "CreateCornerRectangle", "CreateCircleByRadius"); M(fm, "FeatureExtrusion2", "FeatureCut4")
NONE = VARIANT(pythoncom.VT_DISPATCH, None)
doc.SetAddToDB(True); doc.SetDisplayWhenAdded(False); sm.AddToDB = True
def vol():
    return sum(M(x, "GetMassProperties").GetMassProperties(1.0)[3] for x in doc.GetBodies2(0, True)) * 1e9
def sketch(rects=(), circles=()):
    doc.ClearSelection2(True)
    assert ext.SelectByID2("Front Plane", "PLANE", 0, 0, 0, False, 0, NONE, 0)
    sm.InsertSketch(True)
    for (x0, y0, x1, y1) in rects:
        sm.CreateCornerRectangle(x0 * mm, y0 * mm, 0, x1 * mm, y1 * mm, 0)
    for (cx, cy, r) in circles:
        sm.CreateCircleByRadius(cx * mm, cy * mm, 0, r * mm)
    sk = doc.GetActiveSketch2(); M(sk, "GetSketchSegments")
    want = sorted(round(v, 3) for (x0, y0, x1, y1) in rects for v in (x0, x1, y0, y1) * 2)
    got, arcs = [], []
    for seg in sk.GetSketchSegments():
        t = M(seg, "GetType").GetType()
        if t == 0:
            M(seg, "GetStartPoint2", "GetEndPoint2"); a, b = seg.GetStartPoint2(), seg.GetEndPoint2()
            got += [round(a.X * 1000, 3), round(b.X * 1000, 3)] if abs(a.Y - b.Y) < 1e-9 else [round(a.Y * 1000, 3), round(b.Y * 1000, 3)]
        else:
            M(seg, "GetCenterPoint2", "GetRadius"); c = seg.GetCenterPoint2()
            arcs.append((round(c.X * 1000, 3), round(c.Y * 1000, 3), round(seg.GetRadius() * 1000, 3)))
    assert sorted(got) == want, f"sketch snapped! want {want} got {sorted(got)}"
    assert sorted(arcs) == sorted((round(a, 3), round(b, 3), round(r, 3)) for a, b, r in circles), f"circles snapped {arcs}"
    sm.InsertSketch(True)
def boss(depth, start=0.0):          # boss default direction on Front Plane = +Z (into the cover)
    return fm.FeatureExtrusion2(True, False, False, 0, 0, depth * mm, 0, False, False, False, False, 0, 0,
                                False, False, False, False, True, True, True, 3 if start else 0, start * mm, False)
def cut(depth, start=0.0):           # cut default = -Z, so Dir=True -> +Z
    return fm.FeatureCut4(True, False, True, 0, 0, depth * mm, 0, False, False, False, False, 0, 0,
                          False, False, False, False, False, True, True, True, True, False,
                          3 if start else 0, start * mm, False, False)
def step(name, fn):
    v0 = vol(); f = fn(); v1 = vol()
    assert f is not None, name + " failed"
    f.Name = name
    print(f"{name:16s} vol {v0:9.1f} -> {v1:9.1f} mm3 (d={v1 - v0:+.1f})")
print("start vol", round(vol(), 1))
sketch([OLD_WIN], [(x, y, 1.05) for (x, y) in OLD_HOLES]); step("FillOld18TFT", lambda: boss(PLATE))
sketch([(OLD_FRAME_IN_X0 - 0.75, py0 - WALL, px1 + WALL, py1 + WALL), (px0, py0, px1, py1)])
step("TFT154_Ring", lambda: boss(3.0, PLATE))                       # wall z 2 -> 5 (PCB back at 4.58)
sketch([(px0, py0, px1, py1)]); step("TFT154_Pocket", lambda: cut(20.0, PLATE))
sketch(circles=[(x, y, BOSS_R) for x, y in holes]); step("TFT154_M2Boss", lambda: boss(GLASS_T, PLATE))
sketch(circles=[(x, y, PILOT_R) for x, y in holes]); step("TFT154_M2Pilot", lambda: cut(20.0, SKIN))
sketch([(hdr_x - 1.5, CY - 10.2, hdr_x + 1.5, CY + 10.2)]); step("TFT154_PinRelief", lambda: cut(1.0, PLATE - 1.0))
sketch([(CX - WIN / 2, CY - WIN / 2, CX + WIN / 2, CY + WIN / 2)]); step("TFT154_Window", lambda: cut(PLATE))
doc.ForceRebuild3(False)
print("save", doc.Save3(1, err, wrn), err.value, wrn.value)
print("stl", doc.SaveAs3(D + r"\Rear_Cover_ST7789_154.STL", 0, 2))
print(f"PCB x[{bot:.2f},{top:.2f}] pocket x[{px0:.2f},{px1:.2f}] y[{py0:.2f},{py1:.2f}]")
print("M2 holes:", [(round(x, 2), round(y, 2)) for x, y in holes], f"boss top z={z_pcb}  header x={hdr_x:.2f}")
print(f"glass x[{top - 4.97 - 33.72:.2f},{top - 4.97:.2f}]  window x[{CX - WIN/2:.2f},{CX + WIN/2:.2f}]")
