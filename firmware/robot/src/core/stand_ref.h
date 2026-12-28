#pragma once
// TU SINH boi tools/export_stand_ref.py tu isaac_rl/biped_ref.py (facet_ref_12_12_p5.npz). Khong sua tay.
// Thong so mang hind: isaac_rl/runs/facet12_smooth_s11/deploy.json
// Dung 2 chan sau: phat xuoi = dung day, phat nguoc = ngoi xuong. Vai luon 0.
namespace standref {
constexpr int N = 69;
constexpr float STEP = 0.1f;    // s giua hai dong
constexpr float T_UP = 6.80f;  // s, dung thang
constexpr float T_LIFT = 3.50f;  // s, 2 chan truoc da gap len
// nhip buoc khi di 2 chan (giong SpotMicroBipedWalkEnv); SWING_HIP/KNEE da nhan swing_scale = 1.25
constexpr float GAIT_HZ = 2.6000f;
constexpr float SWING_HIP = 0.3750f;
constexpr float SWING_KNEE = -0.3750f;
constexpr float SWING_TURN = -0.7500f;
constexpr float CMD_ALPHA = 0.1000f;
constexpr float MOVE_VX = 0.0200f;
constexpr float MOVE_WZ = 0.0500f;
constexpr float HOLD_KP = 1.5000f;
constexpr float HOLD_MAX = 0.2500f;
constexpr float CMD_VX_LO = -0.0800f;
constexpr float CMD_VX_HI = 0.1500f;
constexpr float CMD_WZ_MAX = 0.5000f;
// bien do mang bu cho vai, hong, goi (chan truoc) roi (chan sau); chan truoc doi sang RES_FRONT_UP sau T_LIFT
constexpr float RES_SCALE_FRONT[3] = {0.00f, 0.40f, 0.40f};
constexpr float RES_FRONT_UP[3] = {0.00f, 0.40f, 0.40f};
constexpr float RES_SCALE_REAR[3] = {0.00f, 0.60f, 0.60f};
// bu doc san (slope.h): hong truoc, goi truoc, hong sau, goi sau tren 1 rad doc; thoi diem vao / ra [s]; gioi han [rad];
// so do (doc, nghieng) tren san phang khi dung yen 4 chan; vung chet
constexpr float SLOPE_K[4] = {1.9000f, -3.1000f, 1.2800f, -2.2800f};
constexpr float SLOPE_T[4] = {0.5000f, 1.3000f, 2.0000f, 2.6000f};
constexpr float SLOPE_MAX = 0.1400f;
constexpr float SLOPE_ZERO[2] = {0.0160f, 0.0000f};
constexpr float SLOPE_DEAD[2] = {0.0120f, 0.0260f};
// ngoi xuong: dung buoc + em SIT_SETTLE (cho toi da SIT_WAIT) -> phat nguoc bang toi SIT_T, mang van bat ->
// duoi chan truoc do (SIT_LAND, SIT_LAND_S) -> ve 4 chan trong SIT_RAMP_S; ra lenh truoc SIT_LAND_FROM thi ve 4 chan luon
constexpr float SIT_SETTLE = 1.0000f, SIT_WAIT = 4.0000f;
constexpr float SIT_CALM_PITCH = 0.0600f, SIT_CALM_RATE = 0.2500f;   // rad, rad/s
constexpr float SIT_T = 5.3000f, SIT_LAND_FROM = 3.0000f;
constexpr float SIT_LAND[4] = {-0.3000f, 0.0000f, -0.3000f, 0.2000f};   // hong truoc, goi truoc, hong sau, goi sau
constexpr float SIT_LAND_S = 0.5500f, SIT_RAMP_S = 1.0000f;
constexpr float YAW_FF = 0.58f, YAW_KP = 0.28f, YAW_KI = 0.80f, YAW_TAU = 0.18f, VX_GAIN = 1.28f;
constexpr float SIT_UP_MIN = 0.8500f;   // cos goc nghieng sau khi ngoi; duoi muc nay = ngoi bet -> tu dung day
// hong truoc, goi truoc, hong sau, goi sau [rad], goc ngang than chui len [rad]
constexpr float KEY[N][5] = {
  {-0.0100f, +0.0000f, +0.0029f, +0.0282f, +0.0148f},
  {-0.0100f, +0.0000f, +0.0063f, +0.0316f, +0.0148f},
  {-0.0100f, +0.0000f, -0.0043f, +0.0131f, +0.0148f},
  {-0.0100f, +0.0000f, -0.0107f, +0.0256f, +0.0148f},
  {-0.0100f, +0.0000f, +0.0258f, -0.0049f, +0.0148f},
  {-0.0100f, +0.0000f, -0.1363f, +0.0973f, +0.0148f},
  {-0.0181f, +0.0081f, -0.1704f, +0.0850f, -0.0190f},
  {-0.0460f, +0.0360f, -0.3952f, +0.3214f, -0.0189f},
  {-0.0740f, +0.0640f, -0.6770f, +0.5808f, -0.0930f},
  {-0.1019f, +0.0919f, -0.5770f, +0.5558f, -0.0928f},
  {-0.1617f, +0.1597f, -0.9007f, +0.8747f, -0.1007f},
  {-0.2345f, +0.2437f, -0.7914f, +0.8024f, -0.1002f},
  {-0.3074f, +0.3277f, -0.9914f, +1.0797f, -0.0516f},
  {-0.3841f, +0.4227f, -0.8839f, +1.0038f, -0.0512f},
  {-0.4850f, +0.5852f, -1.0776f, +1.3448f, +0.0231f},
  {-0.5858f, +0.7477f, -1.0545f, +1.3184f, +0.0603f},
  {-0.6866f, +0.9101f, -1.0829f, +1.3783f, +0.0921f},
  {-0.7715f, +1.0534f, -1.0885f, +1.4079f, +0.1141f},
  {-0.8443f, +1.1823f, -1.0920f, +1.4192f, +0.1297f},
  {-0.9172f, +1.3111f, -1.1182f, +1.4402f, +0.1411f},
  {-0.9900f, +1.4400f, -1.0196f, +1.4552f, +0.1485f},
  {-0.9900f, +1.4400f, -0.9506f, +1.4331f, +0.2620f},
  {-0.9900f, +1.4400f, -1.0502f, +1.4759f, +0.2621f},
  {-0.9900f, +1.4400f, -1.0068f, +1.5037f, +0.2620f},
  {-0.9521f, +1.3767f, -1.0446f, +1.5017f, +0.2620f},
  {-0.8426f, +1.1952f, -1.0828f, +1.5513f, +0.2620f},
  {-0.7331f, +1.0137f, -1.0359f, +1.5152f, +0.2620f},
  {-0.6236f, +0.8322f, -1.0361f, +1.5377f, +0.2620f},
  {-0.5055f, +0.6364f, -1.0187f, +1.5274f, +0.2620f},
  {-0.3530f, +0.3834f, -1.0155f, +1.5231f, +0.2620f},
  {-0.2005f, +0.1304f, -1.0489f, +1.5110f, +0.2620f},
  {-0.0480f, -0.1226f, -1.0478f, +1.5069f, +0.2620f},
  {+0.0881f, -0.3484f, -1.0495f, +1.5060f, +0.2620f},
  {+0.1588f, -0.4656f, -1.0477f, +1.5063f, +0.2620f},
  {+0.2294f, -0.5828f, -1.0449f, +1.5083f, +0.2620f},
  {+0.3000f, -0.7000f, -1.0491f, +1.5053f, +0.2620f},
  {+0.3000f, -0.7000f, -1.0536f, +1.5032f, +0.2620f},
  {+0.3000f, -0.7000f, -1.0476f, +1.5074f, +0.2620f},
  {+0.3000f, -0.7000f, -1.0502f, +1.5039f, +0.2620f},
  {+0.3000f, -0.7000f, -1.0639f, +1.4938f, +0.2617f},
  {+0.3000f, -0.7000f, -1.0664f, +1.4938f, +0.2617f},
  {+0.3000f, -0.7000f, -1.0645f, +1.4949f, +0.2617f},
  {+0.3000f, -0.7000f, -1.0633f, +1.4956f, +0.2617f},
  {+0.3000f, -0.7000f, -1.0605f, +1.4991f, +0.2617f},
  {+0.3000f, -0.7000f, -1.0480f, +1.4914f, +0.2617f},
  {+0.3000f, -0.7000f, -1.1029f, +1.5213f, +0.2622f},
  {+0.3000f, -0.7000f, -0.8158f, +1.4380f, +0.2735f},
  {+0.3000f, -0.7000f, -0.5753f, +1.2118f, +0.3087f},
  {+0.3000f, -0.7000f, -0.8192f, +1.2411f, +0.3376f},
  {+0.3000f, -0.7000f, -0.6152f, +1.3054f, +0.3841f},
  {+0.3000f, -0.7000f, -0.5374f, +1.2390f, +0.4322f},
  {+0.3000f, -0.7000f, -0.4790f, +1.2374f, +0.4861f},
  {+0.3000f, -0.7000f, -0.3764f, +1.2010f, +0.5446f},
  {+0.3000f, -0.7000f, -0.2841f, +1.1645f, +0.6069f},
  {+0.3000f, -0.7000f, -0.1780f, +1.1258f, +0.6721f},
  {+0.3000f, -0.7000f, -0.0651f, +1.0849f, +0.7392f},
  {+0.3000f, -0.7000f, +0.0427f, +1.0352f, +0.8072f},
  {+0.3000f, -0.7000f, +0.1625f, +0.9883f, +0.8752f},
  {+0.3000f, -0.7000f, +0.2765f, +0.9369f, +0.9423f},
  {+0.3000f, -0.7000f, +0.3882f, +0.8846f, +1.0075f},
  {+0.3000f, -0.7000f, +0.4970f, +0.8341f, +1.0698f},
  {+0.3000f, -0.7000f, +0.5986f, +0.7849f, +1.1284f},
  {+0.3000f, -0.7000f, +0.6933f, +0.7398f, +1.1822f},
  {+0.3000f, -0.7000f, +0.7754f, +0.6984f, +1.2303f},
  {+0.3000f, -0.7000f, +0.8432f, +0.6614f, +1.2718f},
  {+0.3000f, -0.7000f, +0.8958f, +0.6316f, +1.3058f},
  {+0.3000f, -0.7000f, +0.9293f, +0.6097f, +1.3312f},
  {+0.3000f, -0.7000f, +0.9416f, +0.5985f, +1.3471f},
  {+0.3000f, -0.7000f, +0.9354f, +0.5969f, +1.3526f},
};
}
