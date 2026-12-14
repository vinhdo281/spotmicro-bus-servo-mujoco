#pragma once
// Hang so PHAI KHOP voi moi truong train (rl/spot_env.py, rl/play.py, sim/spotmicro_esp32_mujoco.xml).
// model.pt khong luu cac so nay: doi o ben train thi phai doi o day.
namespace cfg {
constexpr float DT = 0.02f;          // 50 Hz: decimation 10 x timestep 0.002
constexpr float ACT_SCALE = 0.25f;   // target = q0 + ACT_SCALE * action
constexpr float SERVO_VMAX = 6.0f;   // rad/s, gioi han toc do target
constexpr float GYRO_OBS = 0.25f;
constexpr float QD_OBS = 0.05f;
constexpr float CMD_OBS[3] = {2.0f, 2.0f, 0.25f};
constexpr float JUMP_WIN = 0.6f;     // JumpEnv.WIN
// Khop: FL, FR, RL, RR x (vai, hong, goi)
constexpr float JOINT_LO[3] = {-0.52f, -1.57f, -1.10f};
constexpr float JOINT_HI[3] = {0.52f, 1.57f, 1.57f};
// Dai lenh luc train (SpotEnv / BipedEnv CMD_LO, CMD_HI)
constexpr float LOCO_LO[3] = {-0.4f, -0.2f, -0.8f}, LOCO_HI[3] = {0.5f, 0.2f, 0.8f};
constexpr float BIPED_LO[3] = {-0.15f, -0.08f, -0.4f}, BIPED_HI[3] = {0.2f, 0.08f, 0.4f};
constexpr float BIPED_G[3] = {-1.0f, 0.0f, 0.0f};   // trong luc trong he than khi dung 2 chan sau
}
