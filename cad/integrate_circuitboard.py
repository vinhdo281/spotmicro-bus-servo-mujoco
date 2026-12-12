r"""
Swap the modified circuit-board deck into the full robot assembly and check it.
  in : step/SpotMicroESP32_Modified_20kg.step               (assembly with 20 kg servos)
       step/parts_modified/Circuitboard_Mount_STM32_ESP32S3_IMU_ZLink.step (new deck)
       step/parts_modified/..._PREVIEW_with_boards.step                    (deck + stand-in boards)
  out: step/SpotMicroESP32_Modified_20kg_Electronics.step              (assembly, new deck only)
       step/SpotMicroESP32_Modified_20kg_Electronics_WithBoards.step   (same + board stand-ins)
Run:  E:\envs\cadocp\Scripts\python.exe -I integrate_circuitboard.py
"""
from pathlib import Path
from OCP.STEPCAFControl import STEPCAFControl_Reader, STEPCAFControl_Writer
from OCP.STEPControl import STEPControl_Reader, STEPControl_AsIs
from OCP.XCAFApp import XCAFApp_Application
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool, XCAFDoc_ShapeTool
from OCP.TDF import TDF_Label
from OCP.collections import Sequence_TDF_Label as Seq
from OCP.TDataStd import TDataStd_Name
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Iterator
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp

STEP = Path(r"E:\Dog Robot\cad\step")
ASM = STEP / "SpotMicroESP32_Modified_20kg.step"
DECK = STEP / "parts_modified" / "Circuitboard_Mount_STM32_ESP32S3_IMU_ZLink.step"
PREV = STEP / "parts_modified" / "Circuitboard_Mount_STM32_ESP32S3_IMU_ZLink_PREVIEW_with_boards.step"
OUT = STEP / "SpotMicroESP32_Modified_20kg_Electronics.step"
OUT_B = STEP / "SpotMicroESP32_Modified_20kg_Electronics_WithBoards.step"
PLATE = "Circuitboard Mount (Template)"


def vol(s):
    p = GProp_GProps(); BRepGProp.VolumeProperties_s(s, p); return p.Mass()


def bbox(sh):
    b = Bnd_Box(); BRepBndLib.Add_s(sh, b)
    if b.IsVoid(): return None
    a, c = b.CornerMin(), b.CornerMax(); return (a.X(), c.X(), a.Y(), c.Y(), a.Z(), c.Z())


def step_shape(p):
    r = STEPControl_Reader(); r.ReadFile(str(p)); r.TransferRoots(); return r.OneShape()


def name(l):
    a = TDataStd_Name()
    return a.Get().ToExtString() if l.FindAttribute(TDataStd_Name.GetID_s(), a) else "?"


def new_doc():
    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)
    rd = STEPCAFControl_Reader(); rd.SetColorMode(True); rd.SetNameMode(True)
    rd.ReadFile(str(ASM)); rd.Transfer(doc)
    return doc


def collect(st):
    out = []
    def walk(l, parent):
        ref = TDF_Label(); inst = XCAFDoc_ShapeTool.GetReferredShape_s(l, ref)
        proto = ref if inst else l
        loc = parent.Multiplied(XCAFDoc_ShapeTool.GetLocation_s(l)) if inst else parent
        if XCAFDoc_ShapeTool.IsAssembly_s(proto):
            comps = Seq(); XCAFDoc_ShapeTool.GetComponents_s(proto, comps)
            for i in range(1, comps.Length() + 1): walk(comps.Value(i), loc)
        else:
            out.append((name(proto), loc, XCAFDoc_ShapeTool.GetShape_s(proto), proto))
    free = Seq(); st.GetFreeShapes(free)
    for i in range(1, free.Length() + 1): walk(free.Value(i), TopLoc_Location())
    return out


def write(doc, path):
    w = STEPCAFControl_Writer(); w.SetNameMode(True); w.SetColorMode(True)
    w.Transfer(doc, STEPControl_AsIs); st = w.Write(str(path)); print("wrote", path, "status", st)


def main():
    deck = step_shape(DECK)
    for variant in ("deck", "boards"):
        doc = new_doc(); st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
        parts = collect(st)
        plates = [p for p in parts if p[0] == PLATE]
        assert len(plates) == 1, f"expected 1 deck, found {len(plates)}"
        pname, ploc, pshape, plabel = plates[0]
        old_v = vol(pshape)
        print(f"[{variant}] deck found: old volume {old_v:.0f} mm3 -> new {vol(deck):.0f} mm3")
        if variant == "deck":
            nb = bbox(deck); ob = bbox(pshape)
            print("  frame check old/new local bbox:", [round(v, 1) for v in ob], [round(v, 1) for v in nb])
            # ---- collisions of the new deck with everything else (world frame) ----
            wd = deck.Moved(ploc); wb = bbox(wd); worst = 0.0; nhit = 0
            for n, l, s, _ in parts:
                if n == PLATE: continue
                sh = s.Moved(l); b = bbox(sh)
                if b is None or b[0] > wb[1] or b[1] < wb[0] or b[2] > wb[3] or b[3] < wb[2] or b[4] > wb[5] or b[5] < wb[4]:
                    continue
                v = vol(BRepAlgoAPI_Common(wd, sh).Shape())
                if v > 0.5:
                    nhit += 1; worst = max(worst, v); print(f"  [COLLISION] deck vs {n}: {v:.1f} mm3")
            # reference: same test for the ORIGINAL deck, so pre-existing contacts are not blamed on the new design
            wo = pshape.Moved(ploc); base = 0.0
            for n, l, s, _ in parts:
                if n == PLATE: continue
                sh = s.Moved(l); b = bbox(sh)
                if b is None or b[0] > wb[1] or b[1] < wb[0] or b[2] > wb[3] or b[3] < wb[2] or b[4] > wb[5] or b[5] < wb[4]:
                    continue
                v = vol(BRepAlgoAPI_Common(wo, sh).Shape())
                if v > 0.5: base = max(base, v); print(f"  (original deck also touches {n}: {v:.1f} mm3)")
            print(f"  new-deck collisions: {nhit}, worst {worst:.1f} mm3 (original worst {base:.1f})")
        st.SetShape(plabel, deck)
        if variant == "boards":
            top = step_shape(PREV)
            it = TopoDS_Iterator(top); kids = []
            while it.More(): kids.append(it.Value()); it.Next()
            for i, k in enumerate(kids[1:], 1):               # kids[0] is the deck itself
                lbl = st.AddShape(k.Moved(ploc), False)
                TDataStd_Name.Set_s(lbl, TCollection_ExtendedString(f"board_standin_{i:02d}"))
            print(f"  added {len(kids)-1} stand-in solids")
        st.UpdateAssemblies()
        write(doc, OUT if variant == "deck" else OUT_B)


main()
