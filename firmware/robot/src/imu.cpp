#include <Arduino.h>
#include <Wire.h>
#include "imu.h"

static uint8_t addr = 0x68;

static bool wr(uint8_t reg, uint8_t v) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(v);
  return Wire.endTransmission() == 0;
}
static bool rd(uint8_t reg, uint8_t *b, int n) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((int)addr, n) != n) return false;
  for (int i = 0; i < n; i++) b[i] = Wire.read();
  return true;
}

// MPU bi ngat giua giao dich (reset chip, long/doi day) co the khong tra loi nua cho den khi co them
// xung clock: bom 9 xung SCL roi tao STOP de giai phong bus truoc khi giao cho phan cung I2C.
static void busRecover() {
  auto put = [](uint32_t pin, int v) { digitalWrite(pin, v); delayMicroseconds(5); };
  pinMode(IMU_SDA, INPUT_PULLUP);
  pinMode(IMU_SCL, OUTPUT_OPEN_DRAIN);
  for (int i = 0; i < 9; i++) { put(IMU_SCL, LOW); put(IMU_SCL, HIGH); }
  put(IMU_SCL, LOW);
  pinMode(IMU_SDA, OUTPUT_OPEN_DRAIN);
  put(IMU_SDA, LOW);
  put(IMU_SCL, HIGH);
  put(IMU_SDA, HIGH);                  // STOP: SDA len trong luc SCL cao
}

bool imuBegin() {
  static bool begun = false;
  if (begun) Wire.end();
  begun = true;
  busRecover();
  Wire.setSCL(IMU_SCL);
  Wire.setSDA(IMU_SDA);
  Wire.begin();
  Wire.setClock(400000);
  uint8_t who = 0;
  for (addr = 0x68; addr <= 0x69; addr++)
    if (rd(0x75, &who, 1) && (who == 0x70 || who == 0x68 || who == 0x71)) break;
  if (addr > 0x69) { addr = 0x68; return false; }
  wr(0x6B, 0x80);
  delay(100);
  return wr(0x6B, 0x01) && wr(0x1A, 0x03) && wr(0x19, 0x00) && wr(0x1B, 0x08) && wr(0x1C, 0x10) && wr(0x1D, 0x03);
}

bool imuRead(float gyr[3], float acc[3]) {
  uint8_t b[14];
  if (!rd(0x3B, b, 14)) return false;
  auto s16 = [&](int i) { return (int16_t)((b[i] << 8) | b[i + 1]); };
  for (int i = 0; i < 3; i++) {
    acc[i] = s16(2 * i) * (9.81f / 4096.0f);
    gyr[i] = s16(8 + 2 * i) * (0.0174532925f / 65.5f);
  }
  return true;
}
