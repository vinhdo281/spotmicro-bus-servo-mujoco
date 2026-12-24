#pragma once
#include <stdint.h>

enum TestMode : uint8_t {
  TM_IDLE = 0,
  TM_SWEEP,
  TM_GAIT,
  TM_TILT,
  TM_JOG,
  TM_HOME,
  TM_BRIDGE,
  TM_FAULT,
};

enum Page : uint8_t {
  PG_BENCH = 0,
  PG_MPU = 1,
  PG_BUS = 2,
  PG_COUNT = 3,
};

static const int MAX_SLOTS = 12;

struct JointSlot {
  int16_t id = -1;       // Servo ID (0..254), -1 = rong
  int8_t legIdx = -1;    // 0 = Truoc (F), 1 = Sau (R), -1 = chung
  int8_t role = -1;      // 0 = Vai, 1 = Hong, 2 = Goi, -1 = chung
  int8_t dir = 1;        // +1 / -1
  uint16_t zero = 1500;  // Moc 0 rad (1500 = 135 deg)
  bool active = false;   // Nam trong nhom dang chon de test
  int16_t pos = -1;      // Vi tri doc duoc (500..2500), -1 = chua doc
  int16_t target = -1;   // Vi tri muc tieu dang gui
  int8_t torque = -1;    // -1 = ?, 0 = nha, 1 = co luc
  float tempF = -1.0f;   // Nhiet do tho tu PRTV (thang do F)
  float tempC = -1.0f;   // Quy doi sang do C de kiem tra qua nhiet
  float volt = -1.0f;    // Dien ap (V)
  uint32_t seenMs = 0;
  uint32_t rtvMs = 0;
  uint32_t ok = 0;
  uint32_t fail = 0;
  uint32_t latUs = 0;
};

struct ImuState {
  bool ok = false;
  bool calDone = false;
  int8_t axis[3] = {1, 2, 3};   // Truc than X, Y, Z lay tu MPU (+-1, +-2, +-3)
  float acc[3] = {0, 0, -9.81f};
  float gyro[3] = {0, 0, 0};    // rad/s
  float gyroBias[3] = {0, 0, 0};
  float grav[3] = {0, 0, -1.0f};
  float rollDeg = 0.0f;
  float pitchDeg = 0.0f;
  float kfRollDeg = 0.0f;
  float kfPitchDeg = 0.0f;
  float yawRateDps = 0.0f;
  float accelG = 1.0f;
  uint32_t reads = 0;
  int hz = 0;
};

struct BenchState {
  TestMode mode = TM_IDLE;
  Page page = PG_BENCH;
  char sideLabel[18] = "CHUA CHON";
  char note[44] = "";
  uint32_t noteUntilMs = 0;
  uint32_t upSec = 0;
  float volt = -1.0f;
  float ampDeg = 16.0f;
  float freqHz = 1.5f;
  uint8_t count = 0;          // So servo da tim thay (0..MAX_SLOTS)
  JointSlot s[MAX_SLOTS];
  ImuState imu;
};

extern BenchState g_bench;

// Bo cuc co dinh 4-byte aligned de ST-Link (web_test.py) doc thang tu RAM khong dung chip.
static const uint32_t WEB_MAGIC = 0x4C454731;   // "LEG1"
static const int WEB_RING = 128;

struct WebJoint {
  int32_t id, legIdx, role, dir, zero, active;
  int32_t pos, target, torque;
  float tempC, volt;
  uint32_t seenMs, ok, fail, latUs;
};

struct WebSample {
  uint32_t ms;
  int32_t id, pos, target;
};

struct WebSnap {
  uint32_t magic, size, uptimeMs, mode, page, count, head;
  int32_t imuOk, calDone, imuHz, ax0, ax1, ax2;
  float volt, ampDeg, freqHz;
  float rollDeg, pitchDeg, kfRollDeg, kfPitchDeg, yawRateDps, accelG;
  float acc[3], gyro[3], grav[3];
  char busy[24], sideLabel[20], note[44];
  WebJoint j[MAX_SLOTS];
  WebSample ring[WEB_RING];
};

static_assert(sizeof(WebJoint) == 60 && sizeof(WebSample) == 16 &&
              sizeof(WebSnap) == 212 + MAX_SLOTS * 60 + WEB_RING * 16,
              "web_test.py phu thuoc bo cuc WebSnap");

extern "C" volatile WebSnap g_web;

