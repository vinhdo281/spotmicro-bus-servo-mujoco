#pragma once
// Bu doc san cho bang dung 2 chan (stand_ref.h lap cho san phang). Ban C++ cua slope_offset / SlopeEstimator trong
// isaac_rl/biped_ref.py, PHAI giu giong file do; hang so xuat tu do sang stand_ref.h (SLOPE_*).
//
// Do doc = do nghieng than (trong luc) + mat phang qua 4 ban chan trong he than (goc khop -> FK).
//   quiet()  moi nhip dang dung yen 4 chan (ST_HOLD), loc 0.30 s
//   ready()  da do du 0.60 s; 'stand2' cho toi luc do (do trong luc dang dung day sai toi 2 do nen khong dung)
//   seal()   luc bat dau dung day: giu so do;  turn() sau T1: tich phan toc do xoay de doi so do sang huong hien tai
//   pitch()  doc theo huong robot [rad], + = san cao dan ve phia truoc; duoi 0.7 do coi la phang, bu du tu 1.5 do
// MuJoCo (mang s11): dung day duoc tren doc toi ~3 do, 5 do thi khong tin cay.
#include <math.h>
#include "stand_ref.h"
#include "vmc.h"

namespace slope {

constexpr float T1 = 0.48f;                              // s tren bang: bat dau bu / tich phan goc xoay
constexpr float QUIET_TAU = 0.30f, QUIET_MIN = 0.60f;    // s

// do lech hong truoc, goi truoc, hong sau, goi sau [rad] cho san doc a [rad] tai thoi diem t tren bang
inline void offset(float t, float a, float out[4]) {
  using namespace standref;
  a = vmc::clampf(a, -SLOPE_MAX, SLOPE_MAX);
  float w = vmc::clampf((t - SLOPE_T[0]) / (SLOPE_T[1] - SLOPE_T[0]), 0.0f, 1.0f);
  float wf = w * vmc::clampf((SLOPE_T[3] - t) / (SLOPE_T[3] - SLOPE_T[2]), 0.0f, 1.0f);
  out[0] = SLOPE_K[0] * wf * a;
  out[1] = SLOPE_K[1] * wf * a;
  out[2] = SLOPE_K[2] * w * a;
  out[3] = SLOPE_K[3] * w * a;
}

// bu doc ngang (roll) cho 2 chan sau (vai giu 0): vi sai chieu dai 2 chan sau RL / RR
constexpr float ROLL_SLOPE_RK = 0.60f, ROLL_SLOPE_RH = 0.20f;
inline void rollOffset(float t, float r, float out[4]) {
  using namespace standref;
  r = vmc::clampf(r, -SLOPE_MAX, SLOPE_MAX);
  float w = vmc::clampf((t - SLOPE_T[0]) / (SLOPE_T[1] - SLOPE_T[0]), 0.0f, 1.0f);
  float drk = ROLL_SLOPE_RK * w * r, drh = ROLL_SLOPE_RH * w * r;
  out[0] = drh;   // RL hip
  out[1] = -drk;  // RL knee
  out[2] = -drh;  // RR hip
  out[3] = drk;   // RR knee
}

// san trong he the gioi [rad]: p + = cao dan ve truoc, r + = cao dan ve trai
inline void measure(const float g[3], const float q[12], float &p, float &r) {
  float x[4], z[4];
  for (int i = 0; i < 4; i++) {
    float fx, fz;
    vmc::fk(q[3 * i + 1], q[3 * i + 2], fx, fz);
    x[i] = vmc::HIP_X[i] + fx;
    z[i] = vmc::HIP_Z[i] + fz;
  }
  float dx = 0.5f * (x[0] + x[1] - x[2] - x[3]);
  float dy = 0.5f * (vmc::FOOT_Y[0] + vmc::FOOT_Y[2] - vmc::FOOT_Y[1] - vmc::FOOT_Y[3]);
  p = atan2f(-g[0], -g[2]) + atan2f(0.5f * (z[0] + z[1] - z[2] - z[3]), dx);
  r = atan2f(-g[1], -g[2]) + atan2f(0.5f * (z[0] + z[2] - z[1] - z[3]), dy);
}

struct Estimator {
  float p = 0, r = 0, yaw = 0, tq = 0;

  void reset() { p = r = yaw = tq = 0; }
  bool ready() const { return tq >= QUIET_MIN; }
  void quiet(const float g[3], const float q[12], float dt) {
    float mp, mr;
    measure(g, q, mp, mr);
    float k = tq == 0.0f ? 1.0f : dt / (QUIET_TAU + dt);
    p += k * (mp - p);
    r += k * (mr - r);
    tq += dt;
  }
  void seal() { yaw = 0; }
  void turn(float t, float yawRate, float dt) {
    if (t >= T1) yaw += yawRate * dt;
  }
  // san luc do [rad]: rise + = cao dan ve truoc, side + = cao dan ve trai (da tru sai lech co san cua ban chan vat)
  float rise() const { return p - standref::SLOPE_ZERO[0]; }
  float side() const { return r - standref::SLOPE_ZERO[1]; }
  float pitch(float t) const {
    if (!ready() || t < T1) return 0.0f;
    float a = rise() * cosf(yaw) + side() * sinf(yaw);
    a *= vmc::clampf((fabsf(a) - standref::SLOPE_DEAD[0]) / (standref::SLOPE_DEAD[1] - standref::SLOPE_DEAD[0]), 0.0f, 1.0f);
    return vmc::clampf(a, -standref::SLOPE_MAX, standref::SLOPE_MAX);
  }
  float roll(float t) const {
    if (!ready() || t < T1) return 0.0f;
    float r = -rise() * sinf(yaw) + side() * cosf(yaw);
    r *= vmc::clampf((fabsf(r) - standref::SLOPE_DEAD[0]) / (standref::SLOPE_DEAD[1] - standref::SLOPE_DEAD[0]), 0.0f, 1.0f);
    return vmc::clampf(r, -standref::SLOPE_MAX, standref::SLOPE_MAX);
  }
};

}  // namespace slope
