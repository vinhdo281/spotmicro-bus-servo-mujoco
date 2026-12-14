// Doc MPU6500 200 Hz, chay cac bo loc, gui CSV qua USB CDC. Khong dung toi servo.
//
//   $,ms,ax,ay,az,gx,gy,gz,roll x5,pitch x5,bias_roll,bias_pitch
//   (ax..: m/s^2; gx..: rad/s, gyro da tru bias khoi dong; goc: do; bias: do/s; thu tu loc: COMP KF EKF UKF HINF)
//
// Truc la truc cua chip (chua doi sang truc than robot).
#include <Arduino.h>
#include "imu.h"
#include "estimator.h"

extern void cacheOn();   // clock.cpp

static Estimator est;
static bool imuOk = false;
static float gyroBias[3] = {0, 0, 0};

// Nhu calibrateGyro() cua robot/src/main.cpp: 400 mau, board phai nam yen.
static void calibrateGyro() {
  float sum[3] = {0}, sq[3] = {0}, g[3], a[3];
  int n = 0, fail = 0;
  for (int k = 0; k < 3; k++) gyroBias[k] = 0;
  for (int i = 0; i < 400 && fail < 10; i++) {
    if (imuRead(g, a)) {
      for (int k = 0; k < 3; k++) { sum[k] += g[k]; sq[k] += g[k] * g[k]; }
      n++;
      fail = 0;
    } else if (++fail == 5) {
      imuBegin();
    }
    delay(4);
  }
  if (n < 300) { Serial.println("!,GYRO: loi doc IMU, khong tru bias"); return; }
  float mean[3];
  for (int k = 0; k < 3; k++) {
    mean[k] = sum[k] / n;
    if (sq[k] / n - mean[k] * mean[k] > 0.0016f) {   // > 2 do/s
      Serial.println("!,GYRO: board bi rung, khong tru bias (GIU YEN roi ghi lai)");
      return;
    }
  }
  for (int k = 0; k < 3; k++) gyroBias[k] = mean[k];
  Serial.println("!,GYRO: da tru bias");
}

void setup() {
  Serial.begin(115200);
  cacheOn();
  imuOk = imuBegin();
}

void loop() {
  static uint32_t lastUs = 0, lastTry = 0;
  static int fail = 0;
  static bool connected = false;
  if (!imuOk) {
    if (millis() - lastTry < 1000) return;
    lastTry = millis();
    imuOk = imuBegin();
    if (!imuOk) Serial.println("!,khong thay MPU (SCL=PB6 SDA=PB7)");
    return;
  }
  // moi lan may tinh mo cong: calib gyro va khoi dong lai bo loc (file ghi chay lai tren PC ra gan nhu tren board)
  if (!Serial) { connected = false; return; }
  if (!connected) {
    connected = true;
    delay(200);
    calibrateGyro();
    est = Estimator();
    lastUs = 0;
  }
  uint32_t now = micros();
  if (now - lastUs < 5000) return;
  float dt = lastUs ? (now - lastUs) * 1e-6f : 0.005f;
  lastUs = now;

  float w[3], a[3];
  if (!imuRead(w, a)) {
    if (++fail >= 5) { imuOk = false; fail = 0; }
    return;
  }
  fail = 0;
  for (int k = 0; k < 3; k++) w[k] -= gyroBias[k];
  est.update(w, a, dt < 0.05f ? dt : 0.05f);

  const float D = 57.29578f;
  static char out[256];
  int n = snprintf(out, sizeof(out), "$,%lu", (unsigned long)millis());
  for (int i = 0; i < 3; i++) n += snprintf(out + n, sizeof(out) - n, ",%.3f", a[i]);
  for (int i = 0; i < 3; i++) n += snprintf(out + n, sizeof(out) - n, ",%.4f", w[i]);
  for (int f = 0; f < F_COUNT; f++) n += snprintf(out + n, sizeof(out) - n, ",%.2f", est.roll[f] * D);
  for (int f = 0; f < F_COUNT; f++) n += snprintf(out + n, sizeof(out) - n, ",%.2f", est.pitch[f] * D);
  n += snprintf(out + n, sizeof(out) - n, ",%.3f,%.3f\n", est.biasRoll() * D, est.biasPitch() * D);
  Serial.write((const uint8_t *)out, n);
}
