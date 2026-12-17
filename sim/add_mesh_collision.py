"""Thêm lưới cầu va chạm (chỉ va chạm với SÀN) bám sát mặt ngoài của mọi mesh khâu -> không khâu nào chui xuống mặt phẳng.
Mỗi khâu: lấy bao lồi của các mesh hiển thị, chọn k đỉnh xa nhau nhất (farthest point sampling), đặt cầu bán kính R, tâm lùi vào trong R.
Cầu: contype=2 conaffinity=0; sàn: conaffinity=3 -> cầu chỉ va chạm sàn, không va chạm nhau hay với hình hộp/capsule cũ.
    python add_mesh_collision.py [k_chan=16] [k_than=24]      (đọc spotmicro_esp32_mujoco_old_before_meshcol.xml, ghi spotmicro_esp32_mujoco.xml)"""
import sys, re, numpy as np, mujoco
from scipy.spatial import ConvexHull
K_LEG = int(sys.argv[1]) if len(sys.argv) > 1 else 40; K_BASE = int(sys.argv[2]) if len(sys.argv) > 2 else 60; R = 0.0025
SOLREF, SOLIMP = '0.004 1', '0.97 0.995 0.0003'                  # tiếp xúc cứng hơn: sàn/cầu/chân không lún quá ~1–2 mm khi va chạm
SRC = "spotmicro_esp32_mujoco_old_before_meshcol.xml"
m = mujoco.MjModel.from_xml_path(SRC); d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0); mujoco.mj_forward(m, d)
pts = {}
for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    a = m.mesh_vertadr[m.geom_dataid[g]]; V = m.mesh_vert[a:a + m.mesh_vertnum[m.geom_dataid[g]]]
    w = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]; b = m.geom_bodyid[g]
    pts.setdefault(b, []).append((w - d.xpos[b]) @ d.xmat[b].reshape(3, 3))      # sang khung thân của khâu
TOL = float(sys.argv[3]) if len(sys.argv) > 3 else 0.001       # sai số cho phép của điểm thấp nhất theo mọi hướng (m)
def fibo(n):
    i = np.arange(n) + 0.5; phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
U = fibo(3000)
def fps(P, k):
    """Chọn ít đỉnh nhất sao cho với MỌI hướng u (sàn tiếp xúc từ hướng nào cũng được): max_{đã chọn} u.p >= max_{bao lồi} u.p - TOL. k = trần số cầu."""
    D = U @ P.T; best = D.max(1); sel = []; cur = np.full(len(U), -9.0)
    while len(sel) < k:
        gap = best - cur
        if gap.max() <= TOL: break
        u = int(np.argmax(gap)); i = int(np.argmax(D[u]))          # đỉnh hỗ trợ của hướng xấu nhất
        sel.append(i); cur = np.maximum(cur, D[:, i])
    print("   chon", len(sel), "dinh, sai so cuoi %.2f mm" % (1000 * (best - cur).max()))
    return P[sel]
blocks = {}
for b, L in pts.items():
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b); P = np.vstack(L); hv = P[ConvexHull(P).vertices]; c = hv.mean(0)
    S = fps(hv, K_BASE if name == "base_link" else K_LEG); dirs = S - c; dirs /= np.linalg.norm(dirs, axis=1, keepdims=True); C = S - R * dirs
    blocks[name] = "".join(f'        <geom name="cl_{name}_{i}" type="sphere" size="{R}" pos="{x:.5f} {y:.5f} {z:.5f}" contype="2" conaffinity="0" group="4" friction="0.8 0.005 0.0001" solref="{SOLREF}" solimp="{SOLIMP}" rgba="0.2 0.4 1 0.25"/>\n' for i, (x, y, z) in enumerate(C))
s = open(SRC, encoding="utf-8").read(); out = []; lines = s.split("\n"); cur = None; done = set(); pending = None
for ln in lines:
    out.append(ln); mb = re.search(r'<body name="(\w+)"', ln)
    if mb: pending = mb.group(1)
    if pending and 'name="col_' in ln and pending in blocks and pending not in done:
        out.append(blocks[pending].rstrip("\n")); done.add(pending); pending = None
s2 = "\n".join(out)
s2 = s2.replace('friction="0.6 0.005 0.0001" rgba="0.8 0.2 0.2 0.35"', 'friction="0.6 0.005 0.0001" solref="%s" solimp="%s" rgba="0.8 0.2 0.2 0.35"' % (SOLREF, SOLIMP))
s2 = s2.replace('solref="0.015 1.0" solimp="0.9 0.95 0.001"', 'solref="%s" solimp="%s"' % (SOLREF, SOLIMP))
s2 = s2.replace('condim="3" friction="1.0 0.01 0.001"/>', 'condim="3" friction="1.0 0.01 0.001" solref="%s" solimp="%s"/>' % (SOLREF, SOLIMP)).replace('<geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="1"', '<geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="1" conaffinity="3"')
assert len(done) == len(blocks) == 13, (len(done), len(blocks), set(blocks) - done)
open("spotmicro_esp32_mujoco.xml", "w", encoding="utf-8").write(s2)
print("them", sum(b.count("<geom") for b in blocks.values()), "cau cho", len(blocks), "khau")
