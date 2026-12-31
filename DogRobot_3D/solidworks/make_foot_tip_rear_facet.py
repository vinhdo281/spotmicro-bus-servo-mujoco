# Rear foot tip with a flat facet for standing on two legs = the foot of the simulation "pad 5 / cut 12 / tilt 12"
# (isaac_rl/facet_geom.py). Start: a copy of Foot_Tip001.SLDPRT (socket and screw holes stay as they are).
# Foot frame: origin on the foot axis (Y), +Z down to the ground, +X to the front of the robot.
#   1. tread 5 mm thicker: sphere radius 20 -> 25 about the origin, same width (28 mm), smooth
#   2. flat cut, normal 12 deg from +Z towards +X, 14.5 mm from the foot axis
# 14.5 mm: the simulated foot centre lies 5.63 mm below the foot axis and its facet 21 - 12 = 9 mm from it:
# 5.63 * cos(12 deg) + 9 = 14.5. This leaves 1.75 mm of rubber over the socket (radius 12.75).
# The part is symmetric in Y: the same part fits RL and RR.
import atexit, math, os, shutil, sys
import pythoncom, win32com.client
from win32com.client import VARIANT

D = os.path.dirname(os.path.abspath(__file__))
SRC, DST = os.path.join(D, "Foot_Tip001.SLDPRT"), os.path.join(D, "Foot_Tip_Rear_Facet.SLDPRT")
STL = sys.argv[1]                       # output STL (CAD orientation)
mm = 1e-3
R0, PAD, HALF_W, TILT, DIST = 20.0, 5.0, 14.0, math.radians(12.0), 14.5
R = R0 + PAD

sw = win32com.client.dynamic.Dispatch(pythoncom.GetActiveObject("SldWorks.Application").QueryInterface(pythoncom.IID_IDispatch))
def call(o, name, *a):
    o._FlagAsMethod(name)
    return getattr(o, name)(*a)
def i4():
    return VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
NONE = VARIANT(pythoncom.VT_DISPATCH, None)

PREFS = [9, 95, 249] + list(range(266, 281))     # sketch snapping / auto relations off while drawing, restored at exit
saved = {k: call(sw, "GetUserPreferenceToggle", k) for k in PREFS}
atexit.register(lambda: [call(sw, "SetUserPreferenceToggle", k, v) for k, v in saved.items()])
for k in PREFS:
    call(sw, "SetUserPreferenceToggle", k, False)

assert call(sw, "GetOpenDocumentByName", DST) is None, "close Foot_Tip_Rear_Facet.SLDPRT in SolidWorks first"
shutil.copyfile(SRC, DST)
doc = call(sw, "OpenDoc6", DST, 1, 1, "", i4(), i4())
title = call(doc, "GetTitle")
call(sw, "ActivateDoc3", title, False, 2, i4())
sm, fm = doc.SketchManager, doc.FeatureManager
sm.AddToDB = True

def vol():
    return sum(call(b, "GetMassProperties", 1.0)[3] for b in map(win32com.client.dynamic.Dispatch, call(doc, "GetBodies2", 0, True))) * 1e9
def sketch(plane, to2d, lines=(), arcs=(), axis=None):
    """lines: 3D point pairs, arcs: (centre, start, end) counter-clockwise in the sketch; checks that nothing snapped."""
    call(doc, "ClearSelection2", True)
    assert call(doc.Extension, "SelectByID2", plane, "PLANE", 0, 0, 0, False, 0, NONE, 0), plane
    call(sm, "InsertSketch", True)
    sk = call(doc, "GetActiveSketch2")
    T = sk.ModelToSketchTransform.ArrayData
    def p2(p):                           # model -> sketch with the real transform (row vectors)
        q = [sum(p[i] * T[3 * i + j] for i in range(3)) + T[9 + j] / mm for j in range(3)]
        assert abs(q[2]) < 1e-6, (plane, p, q)
        return q[0], q[1]
    want = []
    for a, b in lines:
        a, b = p2(a), p2(b)
        call(sm, "CreateLine", a[0] * mm, a[1] * mm, 0, b[0] * mm, b[1] * mm, 0); want.append(sorted([a, b]))
    for c, a, b in arcs:
        c, a, b = p2(c), p2(a), p2(b)
        ccw = 1 if (a[0] - c[0]) * (b[1] - c[1]) - (a[1] - c[1]) * (b[0] - c[0]) > 0 else -1
        call(sm, "CreateArc", c[0] * mm, c[1] * mm, 0, a[0] * mm, a[1] * mm, 0, b[0] * mm, b[1] * mm, 0, ccw); want.append(sorted([a, b]))
    if axis:
        a, b = p2(axis[0]), p2(axis[1])
        call(sm, "CreateCenterLine", a[0] * mm, a[1] * mm, 0, b[0] * mm, b[1] * mm, 0); want.append(sorted([a, b]))
    got = []
    for s in map(win32com.client.dynamic.Dispatch, call(sk, "GetSketchSegments")):
        a, b = call(s, "GetStartPoint2"), call(s, "GetEndPoint2")
        got.append(sorted([(a.X / mm, a.Y / mm), (b.X / mm, b.Y / mm)]))
    for w in want:
        assert any(max(abs(w[i][j] - g[i][j]) for i in (0, 1) for j in (0, 1)) < 1e-4 for g in got), ("sketch snapped", w, got)
    assert len(got) == len(want)
    call(sm, "InsertSketch", True)
def step(name, fn):
    v0 = vol(); f = fn(); v1 = vol()
    assert f is not None, name + " failed"
    f.Name = name
    print(f"{name:12s} volume {v0:8.1f} -> {v1:8.1f} mm3")
def loop(pts):
    return list(zip(pts, pts[1:] + pts[:1]))
def cut_mid(depth):
    return call(fm, "FeatureCut4", True, False, False, 6, 0, depth * mm, 0, False, False, False, False, 0, 0,
                False, False, False, False, False, True, True, True, True, False, 0, 0, False, False)

# 1. thicker tread: ring profile in the YZ plane, revolved +-90 deg about Y; it overlaps the old rubber and fills its grooves
zr = math.sqrt(R * R - HALF_W ** 2)
P = lambda y, z: (0.0, y, z)
pts = [P(-HALF_W, zr), P(-HALF_W, 8), P(-10.5, 8), P(-10.5, 13.5), P(10.5, 13.5), P(10.5, 8), P(HALF_W, 8), P(HALF_W, zr)]
sketch("Right Plane", None, list(zip(pts, pts[1:])), [(P(0, 0), pts[-1], pts[0])], axis=(P(-20, 0), P(20, 0)))
step("Tread_5mm", lambda: call(fm, "FeatureRevolve2", True, True, False, False, False, False, 6, 0, math.pi, 0,
                               False, False, 0, 0, 0, 0, 0, True, True, True))
# 2. same slanted ends as the original (z = 0.75 |x| - 11.25), so that nothing new touches the shank
for s, nm in ((1, "End_front"), (-1, "End_rear")):
    sketch("Top Plane", None, loop([(s * 15, 0, 0), (s * 35, 0, 15.0), (s * 35, 0, -5), (s * 15, 0, -5)]))
    step(nm, lambda: cut_mid(60))
# 3. the facet
n, e = (math.sin(TILT), math.cos(TILT)), (math.cos(TILT), -math.sin(TILT))
Q = lambda u, v: (u * e[0] + v * n[0], 0.0, u * e[1] + v * n[1])
sketch("Top Plane", None, loop([Q(-40, DIST), Q(40, DIST), Q(40, DIST + 25), Q(-40, DIST + 25)]))
step("Facet", lambda: cut_mid(60))

call(doc, "ForceRebuild3", False)
nb = len(call(doc, "GetBodies2", 0, False))
print("bodies", nb); assert nb == 1
print("save", call(doc, "Save3", 1, i4(), i4()))
call(doc, "SaveAs3", STL, 0, 3)
print("stl", os.path.getsize(STL))
call(sw, "CloseDoc", title)
