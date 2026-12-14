#pragma once
// Bo dieu khien: loc tu the, uoc luong khop, ghep quan sat, chay mang, may trang thai an toan.
// C++ thuan (khong phu thuoc Arduino) de chay thu duoc trong MuJoCo.
#include <stdint.h>
#include "config.h"
#include "policy.h"

enum State : uint8_t { ST_IDLE, ST_RAMP, ST_HOLD, ST_RUN, ST_FAULT };

struct Joint {
  float model = 0;      // vi tri du doan theo lenh
  float corr = 0;       // sai lech do duoc (vi tri that - du doan)
  float rate = 0;       // van toc du doan
  float meas = 0, measRate = 0;
  uint32_t measMs = 0;
  bool seen = false, lost = false;
  float temp = -1;
};

class Robot {
 public:
  State state = ST_IDLE;
  const Policy *policy = nullptr;
  float grav[3] = {0, 0, -1}, gyro[3] = {0, 0, 0};
  float cmd[3] = {0, 0, 0};
  float action[12] = {0};
  float target[12] = {0};
  float volt = 0;                 // <= 0: khong do duoc
  Joint joint[12];
  char reason[24] = "";
  float obsNow[46] = {0};

  // cam bien (he than: x toi, y trai, z len)
  void imu(const float gyr[3], const float acc[3], float dt, uint32_t ms);
  void jointRead(int j, float q, uint32_t ms);
  void jointLost(int j, bool lost) { joint[j].lost = lost; }

  // nguoi dung: tra ve nullptr neu duoc, nguoc lai la ly do tu choi
  const char *stand(uint32_t ms);
  const char *run(uint32_t ms);
  void stop();                              // nha luc, ve IDLE
  void fault(const char *why);              // nha luc, khoa lai
  void command(float vx, float vy, float wz, uint32_t ms);
  void jump(uint32_t ms) { if (state == ST_RUN) jumpMs = ms ? ms : 1; }
  bool usePolicy(const Policy *p);          // chi khi IDLE

  void tick(uint32_t ms);                   // goi dung 50 Hz
  bool torqueOn() const { return state == ST_RAMP || state == ST_HOLD || state == ST_RUN; }
  bool jumping(uint32_t ms) const { return jumpMs && ms - jumpMs < (uint32_t)(cfg::JUMP_WIN * 1000); }
  float q(int j) const { return joint[j].model + joint[j].corr; }
  float q0(int j) const { return policy ? policy->q0[j] : 0.0f; }

 private:
  uint32_t imuMs = 0, cmdMs = 0, jumpMs = 0, lowVoltMs = 0;
  bool gravInit = false;
  float rampFrom[12] = {0};
  float rampT = 0;
  void buildObs(uint32_t ms);
  const char *preflight(uint32_t ms) const;
  void checkSafety(uint32_t ms);
};
