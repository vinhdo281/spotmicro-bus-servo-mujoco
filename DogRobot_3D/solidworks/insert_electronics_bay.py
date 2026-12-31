# Imports the STEP files of make_electronics_bay.py or make_electronics_bay_2x2.py into the running SolidWorks (pywin32), saves
# them as SLDPRT, builds the bay assembly and puts it into "Chassis All_20kg.SLDASM" in place of the old "Circuitboard Mount
# (Template)" or of the other bay.
#   python insert_electronics_bay.py 2x2 parts | asm | chassis        battery box 2x2 (in use), one step at a time
#   python insert_electronics_bay.py flat parts | asm | chassis       first version, 4 cells flat under the deck
#   python insert_electronics_bay.py 2x2 update <part name> ...       new geometry for existing parts, assemblies may stay open
import atexit, contextlib, json, os, sys
import pythoncom, win32com.client
from win32com.client import VARIANT

D = os.path.dirname(os.path.abspath(__file__))
STEP = os.path.join(os.path.dirname(D), "step", "parts_modified", "electronics_bay")
CHASSIS = os.path.join(D, "Chassis All_20kg.SLDASM")
LAYOUT, STEPNAME = sys.argv[1], sys.argv[2]
ORANGE = (.95, .60, .15)
BOARDS = {"STM32_Stand": ORANGE, "ESP32S3_Stand_28mm": ORANGE, "Mock_STM32H523": (.12, .20, .50), "Mock_ESP32S3": (.15, .15, .18),
          "Mock_GY6500": (.50, .20, .55), "Mock_LM2596": (.10, .30, .70)}      # in both versions
if LAYOUT == "2x2":                               # part: colour (printed parts light, bought parts dark)
    BAY = os.path.join(D, "Electronics_Bay_2x2_20kg.SLDASM")
    NEW = {"Circuitboard_Mount_2x2": (.80, .82, .85), "Battery_Box_2x2": (.35, .60, .90), "Battery_Box_2x2_Lid": (.85, .25, .25),
           "Buck_Tray": (.95, .78, .30), "Mock_Pack_2x2_21700": (.20, .60, .35), "Mock_ZLink_40x24": (.10, .45, .45)}
    SHIFT = json.load(open(os.path.join(STEP, "offsets_2x2.json")))            # written by make_electronics_bay_2x2.py
    PLACES = [(n, (0, 0, 0)) for n in NEW] + [(n, SHIFT[n]) for n in BOARDS]
else:
    assert LAYOUT == "flat", "first argument: 2x2 or flat"
    BAY = os.path.join(D, "Electronics_Bay_20kg.SLDASM")
    NEW = {"Circuitboard_Mount_Electronics": (.80, .82, .85), "Power_Tray": (.95, .78, .30), "Battery_Cradle": (.35, .60, .90),
           "Battery_Stop": (.85, .25, .25), "Mock_Battery_2S2P_21700": (.20, .60, .35), "Mock_ZLink": (.10, .45, .45), **BOARDS,
           "ESP32S3_Stand_25mm": ORANGE}          # the last one is for a 25.4 mm wide board: imported, not in the assembly
    PLACES = [(n, (0, 0, 0)) for n in NEW if n != "ESP32S3_Stand_25mm"] + [("Battery_Stop", (-79, 0, 0))]      # second stop on the left

W = lambda o: win32com.client.dynamic.Dispatch(o) if o is not None else None
sw = W(pythoncom.GetActiveObject("SldWorks.Application").QueryInterface(pythoncom.IID_IDispatch))


def call(o, name, *a):
    o._FlagAsMethod(name)
    return getattr(o, name)(*a)


def i4():
    return VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)


NONE = VARIANT(pythoncom.VT_DISPATCH, None)
R8 = lambda v: VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_R8, [float(x) for x in v])
user_doc = call(W(sw.ActiveDoc), "GetTitle") if sw.ActiveDoc else None


@atexit.register
def back():                                       # give the user's window back
    if user_doc:
        call(sw, "ActivateDoc3", user_doc, False, 2, i4())


def bodies(doc):
    return [W(b) for b in call(doc, "GetBodies2", 0, False) or []]


@contextlib.contextmanager
def plain_import():
    """3D Interconnect off (real bodies, no link to the STEP file) and no import diagnostics dialog."""
    old = {k: call(sw, "GetUserPreferenceToggle", k) for k in (691, 290, 291)}
    try:
        for k in old:
            call(sw, "SetUserPreferenceToggle", k, False)
        yield
    finally:
        for k, v in old.items():
            call(sw, "SetUserPreferenceToggle", k, v)


def import_step(n):
    e = i4()
    with plain_import():
        doc = W(call(sw, "LoadFile4", os.path.join(STEP, n + ".step"), "r", NONE, e))
    assert doc is not None, (n, "import error", e.value)
    assert call(doc, "GetType") == 1, (n, "not a part")
    return doc


def report(n, doc):
    b = bodies(doc)
    print(f"{n:32s} bodies {len(b):4d} volume {sum(call(x, 'GetMassProperties', 1.0)[3] for x in b) * 1e6:8.3f} cm3")


def parts():
    for n, c in NEW.items():
        dst = os.path.join(D, n + ".SLDPRT")
        assert not os.path.exists(dst), dst + " exists: use update"
        doc = import_step(n)
        doc.MaterialPropertyValues = R8([*c, 1, 1, .5, .3125, 0, 0])
        assert call(doc, "SaveAs3", dst, 0, 1) == 0
        report(n, doc)
        call(sw, "CloseDoc", call(doc, "GetTitle"))


def update():
    """SolidWorks locks the files of open parts, so the bodies are exchanged inside the part."""
    for n in sys.argv[3:]:
        new = import_step(n); b = [W(call(x, "Copy")) for x in bodies(new)]
        call(sw, "CloseDoc", call(new, "GetTitle"))
        path = os.path.join(D, n + ".SLDPRT"); was = W(call(sw, "GetOpenDocumentByName", path)); shown = was is not None and was.Visible
        doc = W(call(sw, "OpenDoc6", path, 1, 1, "", i4(), i4()))
        call(sw, "ActivateDoc3", call(doc, "GetTitle"), False, 2, i4())
        f = W(call(doc, "FirstFeature")); old = []; after = False
        while f is not None:                      # everything behind the origin
            if after:
                old.append(f)
            after = after or call(f, "GetTypeName2") == "OriginProfileFeature"
            f = W(call(f, "GetNextFeature"))
        call(doc, "ClearSelection2", True)
        for f in old:
            assert call(f, "Select2", True, 0)
        assert call(W(doc.Extension), "DeleteSelection2", 0) and not bodies(doc)
        for x in b:
            assert call(doc, "CreateFeatureFromBody3", x, False, 0) is not None
        call(doc, "ForceRebuild3", False); report(n, doc)
        assert call(doc, "Save3", 1, i4(), i4())
        if not shown:                             # a window that the user has open stays open
            call(sw, "CloseDoc", call(doc, "GetTitle"))


def place(a, c, T):
    """Move a component of assembly a to the transform T and fix it there."""
    pick = lambda: (call(a, "ClearSelection2", True), call(c, "Select4", False, NONE, False))
    pick(); call(a, "UnfixComponent")
    c.Transform2 = call(W(call(sw, "GetMathUtility")), "CreateTransform", R8(T))
    pick(); call(a, "FixComponent"); call(a, "ClearSelection2", True)


def upright(a):
    """Standard views and scene floor for Z up, Front = the robot's front (+Y)."""
    m = [-1, 0, 0, 0, 0, 1, 0, 1, 0]              # columns: screen right, screen up, towards the viewer
    W(a.ActiveView).Orientation3 = call(W(call(sw, "GetMathUtility")), "CreateTransform", R8(m + [0, 0, 0, 1, 0, 0, 0]))
    assert call(W(a.Extension), "UpdateStandardViews", "*Front", 1)
    W(call(W(call(a, "GetActiveConfiguration")), "GetScene")).FloorAlignment = 1
    call(a, "ShowNamedView2", "", 7); call(a, "ViewZoomtofit2")


def asm():
    assert not os.path.exists(BAY), BAY + " exists"
    names = sorted({n for n, _ in PLACES})
    for n in names:
        call(sw, "OpenDoc6", os.path.join(D, n + ".SLDPRT"), 1, 1, "", i4(), i4())
    a = W(call(sw, "NewDocument", call(sw, "GetUserPreferenceStringValue", 9), 0, 0, 0))
    call(a, "SaveAs3", BAY, 0, 1)
    call(sw, "ActivateDoc3", call(a, "GetTitle"), False, 2, i4())
    for n, t in PLACES:
        c = W(call(a, "AddComponent5", os.path.join(D, n + ".SLDPRT"), 0, "", False, "", 0.0, 0.0, 0.0))
        assert c is not None, n
        place(a, c, [1, 0, 0, 0, 1, 0, 0, 0, 1, *(x * 1e-3 for x in t), 1, 0, 0, 0])
    call(a, "ForceRebuild3", False)
    for c in map(W, call(a, "GetComponents", True)):
        T = W(c.Transform2).ArrayData
        print(f"{c.Name2:36s} fixed {call(c, 'IsFixed')} R {[round(x, 3) for x in T[:9]]} t {[round(x * 1e3, 3) for x in T[9:12]]}")
    upright(a)
    print("save", call(a, "Save3", 1, i4(), i4()))
    for n in names:
        call(sw, "CloseDoc", call(W(call(sw, "GetOpenDocumentByName", os.path.join(D, n + ".SLDPRT"))), "GetTitle"))
    call(sw, "CloseDoc", call(a, "GetTitle"))


def chassis():
    d = W(call(sw, "OpenDoc6", CHASSIS, 2, 1, "", i4(), i4())); t = call(d, "GetTitle")
    call(sw, "ActivateDoc3", t, False, 2, i4())
    assert not call(d, "IsOpenedReadOnly")
    find = lambda s: [c for c in map(W, call(d, "GetComponents", True)) if c.Name2.startswith(s)]
    for c in find("Circuitboard Mount") + find("Electronics_Bay"):
        if os.path.normcase(call(c, "GetPathName")) == os.path.normcase(BAY):
            continue
        call(d, "ClearSelection2", True); assert call(c, "Select4", False, NONE, False)
        print("replace", call(d, "ReplaceComponents2", BAY, "", False, 0, False))
    c, = find("Electronics_Bay"); T = list(W(c.Transform2).ArrayData)
    T[11] = -0.010                                # = robot z 194.0 (this frame is 204 mm higher): the deck rests on the lips of the
                                                  # chassis sides, the old deck floated 0.25 mm above them
    place(d, c, T); call(d, "ForceRebuild3", False)
    T = W(c.Transform2).ArrayData
    print("bay R", [round(x, 6) for x in T[:9]], "t mm", [round(x * 1e3, 4) for x in T[9:12]], "fixed", call(c, "IsFixed"))
    print("components", [x.Name2 for x in map(W, call(d, "GetComponents", True))])
    print("save", call(d, "Save3", 1, i4(), i4()))
    call(sw, "CloseDoc", t)


{"parts": parts, "update": update, "asm": asm, "chassis": chassis}[STEPNAME]()
