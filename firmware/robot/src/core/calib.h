#pragma once
#include <stdint.h>
#include "servo_zl.h"

// Luu trong flash. Quy doi giua goc khop cua mo phong (rad) va so servo.
struct Calib {
  uint32_t magic;
  uint8_t id[12];
  int8_t sign[12];          // +1 / -1
  uint16_t zero[12];        // so servo khi goc khop = 0
  uint16_t rangeDeg;        // goc ung voi 500..2500
  uint32_t baud;            // toc do bus servo phia STM32
  int8_t imuAxis[3];        // truc than x,y,z lay tu truc IMU nao: +-1, +-2, +-3
  uint8_t zeroed;           // da chay lenh 'zero'
};
constexpr uint32_t CALIB_MAGIC = 0xD06C0002;

inline void calibDefault(Calib &c) {
  c.magic = CALIB_MAGIC;
  for (int j = 0; j < 12; j++) { c.id[j] = j + 1; c.sign[j] = 1; c.zero[j] = 1500; }
  c.rangeDeg = 270;
  c.baud = 115200;
  c.imuAxis[0] = 1; c.imuAxis[1] = 2; c.imuAxis[2] = 3;
  c.zeroed = 0;
}
inline float countsPerRad(const Calib &c) { return (servo::POS_MAX - servo::POS_MIN) / (c.rangeDeg * 0.0174532925f); }
inline int toCounts(const Calib &c, int j, float q) {
  float v = c.zero[j] + c.sign[j] * q * countsPerRad(c);
  return (int)(v + (v >= 0 ? 0.5f : -0.5f));
}
inline float toRad(const Calib &c, int j, int counts) { return c.sign[j] * (counts - c.zero[j]) / countsPerRad(c); }
inline void imuRemap(const Calib &c, const float in[3], float out[3]) {
  for (int i = 0; i < 3; i++) {
    int a = c.imuAxis[i];
    out[i] = a > 0 ? in[a - 1] : -in[-a - 1];
  }
}
