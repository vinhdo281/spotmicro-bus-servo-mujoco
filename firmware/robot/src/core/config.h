#pragma once
// Hang so PHAI KHOP voi moi truong train (rl/spot_env.py, rl/play.py, sim/spotmicro_esp32_mujoco.xml).
// model.pt khong luu cac so nay: doi o ben train thi phai doi o day.
namespace cfg {
constexpr float DT = 0.02f;          // 50 Hz: decimation 10 x timestep 0.002
constexpr float ACT_SCALE = 1.57f;   // fallback scalar scale
constexpr float ACT_SCALE_3[3] = {0.52f, 1.57f, 1.57f};     // khi dung thang (di bo / biped / nhay)
constexpr float RECOVER_SCALE_3[3] = {1.00f, 2.25f, 1.57f}; // mo rong servo 270 deg khi bi nga de tu lat
constexpr float SERVO_VMAX = 6.0f;   // rad/s, gioi han toc do target
// Dung 2 chan sau theo bang (stand_ref.h). CHI bat khi DA GAN DE (7 x 3 cm) o 2 ban chan sau: khong de la nga.
#ifdef HAS_REAR_SOLES
constexpr bool REAR_SOLES = true;
#else
constexpr bool REAR_SOLES = false;
#endif
// Giu huong khi dung thang (di bo 4 chan): mang khong biet goc xoay. Khong co lenh xoay thi bu cmd_wz ve goc cu.
constexpr float HEADING_KP = 2.0f, HEADING_MAX = 0.30f;   // giong live_viewer.py
constexpr float HIND_TILT_MAX = 0.50f;   // rad, lech goc chui so voi bang -> coi nhu nga
constexpr float HIND_ROLL_MAX = 0.45f;   // thanh phan trong luc ngang -> nga
constexpr float SHOULDER_LOCK_GZ = -0.75f; // khoa khop vai ve 0 rad khi thang dung & di thang/dung yen
constexpr uint32_t BIPED_GRACE_MS = 3000;  // thoi gian boc dau 2 chan truoc len 2 chan sau
constexpr float GYRO_OBS = 0.25f;
constexpr float QD_OBS = 0.05f;
constexpr float CMD_OBS[3] = {2.0f, 2.0f, 0.25f};
constexpr float JUMP_WIN = 0.6f;     // JumpEnv.WIN
// Khop: FL, FR, RL, RR x (vai, hong, goi)
constexpr float JOINT_LO[3] = {-1.00f, -2.25f, -1.20f};
constexpr float JOINT_HI[3] = {1.00f, 2.25f, 1.57f};
// Dai lenh luc train (SpotEnv / BipedEnv CMD_LO, CMD_HI)
constexpr float LOCO_LO[3] = {-0.4f, -0.2f, -0.8f}, LOCO_HI[3] = {0.5f, 0.2f, 0.8f};
constexpr float BIPED_LO[3] = {-0.15f, -0.08f, -0.4f}, BIPED_HI[3] = {0.2f, 0.08f, 0.4f};
constexpr float BIPED_G[3] = {-1.0f, 0.0f, 0.0f};   // trong luc trong he than khi dung 2 chan sau

// Hieu chinh lenh nguoi dung -> lenh dua vao mang walk (ban sao cua isaac_rl/cmd_calib.py, profile "nosole_v2").
// Do tren MuJoCo (mo hinh servo DC) cho mang runs/walk_nosole_v2 (walk_v5 train tiep tren physics da sua, robot khong de).
// Bang cu cua mang walk_v5 (profile "mujoco") khong con dung cho mang nay; bang "isaac" do khi Isaac bi loi max_angular_velocity.
// Moi truc/chieu la cac diem (u = toc do muon co, p = lenh cho mang), noi suy tuyen tinh; tu 0 den diem dau di qua
// goc toa do (diem dau u=0.03 -> san = buoc cham nhat), qua diem cuoi doc 1, cat ve LOCO_LO/HI. n = 0: giu nguyen lenh.
// Xoay co san: duoi ~0.35 rad/s (trai) / ~0.55 rad/s (phai) mang van xoay het muc cham nhat.
// Khoa vai va giu huong van dung lenh nguoi dung (Robot::cmd). Robot that: chay tung muc ~5 s, do quang duong, sua.
struct CmdCal { uint8_t n; float u[8]; float p[8]; };
constexpr float CAL_DEADBAND = 0.02f;
constexpr CmdCal CAL_VX_POS = {8, {0.030f, 0.085f, 0.145f, 0.202f, 0.247f, 0.294f, 0.323f, 0.371f},
                                  {0.075f, 0.100f, 0.150f, 0.200f, 0.250f, 0.300f, 0.350f, 0.420f}};
constexpr CmdCal CAL_VX_NEG = {8, {0.030f, 0.044f, 0.150f, 0.185f, 0.278f, 0.324f, 0.356f, 0.390f},
                                  {0.097f, 0.100f, 0.110f, 0.130f, 0.200f, 0.250f, 0.300f, 0.350f}};
constexpr CmdCal CAL_VY_POS = {6, {0.031f, 0.088f, 0.129f, 0.151f, 0.194f, 0.230f},
                                  {0.050f, 0.080f, 0.100f, 0.120f, 0.150f, 0.200f}};
constexpr CmdCal CAL_VY_NEG = {6, {0.037f, 0.073f, 0.089f, 0.106f, 0.136f, 0.205f},
                                  {0.050f, 0.080f, 0.100f, 0.120f, 0.150f, 0.200f}};
constexpr CmdCal CAL_WZ_POS = {7, {0.030f, 0.320f, 0.388f, 0.616f, 0.831f, 1.001f, 1.219f},
                                  {0.180f, 0.180f, 0.200f, 0.300f, 0.400f, 0.600f, 0.800f}};
constexpr CmdCal CAL_WZ_NEG = {6, {0.030f, 0.527f, 0.561f, 0.632f, 0.833f, 0.993f},
                                  {0.280f, 0.280f, 0.300f, 0.400f, 0.600f, 0.800f}};
constexpr float CAL_VX_FF_STRAFE = 0.03f;  // bu vx khi di ngang thuan
constexpr float CAL_VX_FF_TURN = 0.06f;    // bu vx khi xoay tai cho
}
