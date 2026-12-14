#pragma once
// Chay song song cac bo loc tren cung mot mau IMU. Khong phu thuoc Arduino: firmware va test PC dung chung.
//
//   COMP : loc bu vector trong luc dang chay tren robot (Robot::imu trong robot.cpp) - moc de so sanh
//   KF, EKF, UKF, HINF : Filters.h, moi truc (roll, pitch) mot bo loc rieng
//
// Goc (rad): pitch duong = chui mui, roll duong = nghieng sang phai (truc x truoc, y trai, z len).
#include <math.h>
#include "Filters.h"

enum { F_COMP, F_KF, F_EKF, F_UKF, F_HINF, F_COUNT };
static const char *const FILTER_NAME[F_COUNT] = {"COMP", "KF", "EKF", "UKF", "HINF"};

struct Estimator {
  float roll[F_COUNT] = {0}, pitch[F_COUNT] = {0};

  // gyr: rad/s, acc: m/s^2, dt: s
  void update(const float gyr[3], const float acc[3], float dt) {
    float an = sqrtf(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
    if (!ready) {
      if (an < 1.0f) return;
      init(acc, an);
      return;
    }
    comp(gyr, acc, an, dt);

    // goc do tu gia toc ke (ax tang khi nga ra sau len: chui mui thi ax am)
    float zPitch = atan2f(-acc[0], sqrtf(acc[1] * acc[1] + acc[2] * acc[2]));
    float zRoll = atan2f(acc[1], sqrtf(acc[0] * acc[0] + acc[2] * acc[2]));
    float sPitch = an > 1.0f ? -acc[0] / an : 0, sRoll = an > 1.0f ? acc[1] / an : 0;

    // dung thang toc do goc truc x/y lam dao ham roll/pitch: chi dung khi nghieng nho
    float wr = gyr[0], wp = gyr[1];
    pitch[F_KF] = kfP.update(wp, zPitch, dt);
    roll[F_KF] = kfR.update(wr, zRoll, dt);
    pitch[F_EKF] = ekfP.update(wp, sPitch, dt);
    roll[F_EKF] = ekfR.update(wr, sRoll, dt);
    pitch[F_UKF] = ukfP.update(wp, sPitch, dt);
    roll[F_UKF] = ukfR.update(wr, sRoll, dt);
    pitch[F_HINF] = hinfP.update(wp, zPitch, dt);
    roll[F_HINF] = hinfR.update(wr, zRoll, dt);
  }

  // bias gyro ma KF uoc luong duoc (rad/s)
  float biasRoll() const { return kfR.x[1]; }
  float biasPitch() const { return kfP.x[1]; }

 private:
  bool ready = false;
  float g[3] = {0, 0, -1};
  pf::KF kfR, kfP;
  pf::EKF ekfR, ekfP;
  pf::UKF ukfR, ukfP;
  pf::HINF hinfR, hinfP;

  void init(const float acc[3], float an) {
    for (int i = 0; i < 3; i++) g[i] = -acc[i] / an;
    float p = atan2f(-acc[0], sqrtf(acc[1] * acc[1] + acc[2] * acc[2]));
    float r = atan2f(acc[1], sqrtf(acc[0] * acc[0] + acc[2] * acc[2]));
    kfP.init(p); ekfP.init(p); ukfP.init(p); hinfP.init(p);
    kfR.init(r); ekfR.init(r); ukfR.init(r); hinfR.init(r);
    for (int f = 0; f < F_COUNT; f++) { pitch[f] = p; roll[f] = r; }
    ready = true;
  }

  // chep tu Robot::imu (GRAV_TAU = 1 s, chi tin gia toc khi |a| trong 0.85..1.15 g)
  void comp(const float w[3], const float acc[3], float an, float dt) {
    const float TAU = 1.0f;
    float o[3] = {g[0], g[1], g[2]};
    g[0] -= (w[1] * o[2] - w[2] * o[1]) * dt;
    g[1] -= (w[2] * o[0] - w[0] * o[2]) * dt;
    g[2] -= (w[0] * o[1] - w[1] * o[0]) * dt;
    if (an > 0.85f * 9.81f && an < 1.15f * 9.81f) {
      float a = dt / (TAU + dt);
      for (int i = 0; i < 3; i++) g[i] += a * (-acc[i] / an - g[i]);
    }
    float n = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    if (n > 1e-3f)
      for (int i = 0; i < 3; i++) g[i] /= n;
    // g = huong trong luc trong he than = -(huong "len")
    pitch[F_COMP] = atan2f(g[0], sqrtf(g[1] * g[1] + g[2] * g[2]));
    roll[F_COMP] = atan2f(-g[1], sqrtf(g[0] * g[0] + g[2] * g[2]));
  }
};
