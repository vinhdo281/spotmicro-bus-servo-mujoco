#pragma once
// TU SINH boi tools/export_recover_keys.py tu isaac_rl/recover_expert.py. Khong sua tay.
namespace reckeys {
constexpr float EXPERT_UP_MAX = 0.7600f;   // chuyen gia cam lai khi up = -grav_z nho hon muc nay
constexpr float WHIP_TRIG = 0.3300f;
constexpr float S1_A[12] = {+0.000f, +1.300f, -0.390f, -0.270f, +1.310f, +0.630f, +0.440f, +1.080f, -0.140f, +0.940f, +1.830f, -0.300f};
constexpr float S1_B[12] = {-0.120f, -1.890f, -0.200f, +0.460f, +0.250f, -0.360f, +0.190f, -2.020f, -0.390f, -0.920f, +2.190f, +1.520f};
constexpr float S2[12] = {-0.460f, +2.210f, -1.200f, -0.230f, +0.030f, +1.010f, -0.460f, +2.210f, -1.200f, -0.230f, +0.030f, +1.010f};
// doi xung trai <-> phai
constexpr int MIR_IDX[12] = {3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8};
constexpr float MIR_SGN[12] = {-1.0f, +1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, +1.0f, -1.0f, +1.0f, +1.0f};
}
