#pragma once
#include <stdint.h>

enum Mode : uint8_t { M_BOOT, M_CALIB, M_STAND, M_WALK, M_RECOVER, M_JUMP, M_BIPED, M_FAULT, M_IDLE, M_COUNT };
static const char *const MODE_NAME[M_COUNT] = {"BOOT", "CALIB", "STAND", "WALK", "RECOVER", "JUMP", "BIPED", "FAULT", "IDLE"};

enum ServoState : uint8_t { SV_UNKNOWN, SV_OK, SV_LOST };

struct Servo {
  float angle = 0;      // deg
  float temp = -1;      // C,  < 0 = chua co
  float load = -1;      // %,  < 0 = servo khong bao tai
  ServoState state = SV_UNKNOWN;
};

// Thu tu servo: FL, FR, RL, RR  x  (vai, hong, goi)
struct Telemetry {
  Mode mode = M_BOOT;
  float volt = 0;       // <= 0 = chua co
  float roll = 0, pitch = 0, yawRate = 0;
  float vx = 0, vy = 0, wz = 0;
  int hz = 0;
  bool imu = false, bus = false, ppo = false;
  char note[32] = "";   // thong bao uu tien cao nhat tren man (ly do loi...)
  uint32_t upSec = 0;
  Servo servo[12];
};
