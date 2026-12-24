"""Xuat tu the tu dung day (isaac_rl/recover_expert.py) -> src/core/recover_keys.h.

    python firmware/robot/tools/export_recover_keys.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "isaac_rl"))
import recover_expert as r  # noqa: E402

out = os.path.join(HERE, "..", "src", "core", "recover_keys.h")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write("#pragma once\n// TU SINH boi tools/export_recover_keys.py tu isaac_rl/recover_expert.py. Khong sua tay.\n")
    f.write("namespace reckeys {\n")
    f.write(f"constexpr float EXPERT_UP_MAX = {r.EXPERT_UP_MAX:.4f}f;   // chuyen gia cam lai khi up = -grav_z nho hon muc nay\n")
    f.write(f"constexpr float WHIP_TRIG = {r.WHIP_TRIG:.4f}f;\n")
    for name, v in (("S1_A", r.P_S1_A), ("S1_B", r.P_S1_B), ("S2", r.P_S2)):
        f.write(f"constexpr float {name}[12] = {{" + ", ".join(f"{x:+.3f}f" for x in v) + "};\n")
    f.write("// doi xung trai <-> phai\n")
    f.write("constexpr int MIR_IDX[12] = {" + ", ".join(str(i) for i in r.MIR_IDX) + "};\n")
    f.write("constexpr float MIR_SGN[12] = {" + ", ".join(f"{s:+.0f}.0f" for s in r.MIR_SGN) + "};\n")
    f.write("}\n")
print("->", os.path.normpath(out))
