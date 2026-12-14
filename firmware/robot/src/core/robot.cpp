#include "robot.h"
#include <math.h>
#include <string.h>

using namespace cfg;

static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// hang so loc
static const float GRAV_TAU = 1.0f;        // s, tin con quay ngan han, gia toc dai han
static const float SERVO_TAU = 0.04f;      // s, do tre bac nhat cua servo trong bo uoc luong
static const float RAMP_TIME = 2.5f;       // s

void Robot::imu(const float gyr[3], const float acc[3], float dt, uint32_t ms) {
  for (int i = 0; i < 3; i++) gyro[i] = gyr[i];
  float an = sqrtf(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
  bool accOk = an > 0.85f * 9.81f && an < 1.15f * 9.81f;
  if (!gravInit) {
    if (an < 1.0f) return;
    for (int i = 0; i < 3; i++) grav[i] = -acc[i] / an;     // gia toc ke do +g huong len
    gravInit = true;
  } else {
    // trong luc co dinh trong khong gian: trong he than dg/dt = -w x g
    float g[3] = {grav[0], grav[1], grav[2]};
    grav[0] -= (gyr[1] * g[2] - gyr[2] * g[1]) * dt;
    grav[1] -= (gyr[2] * g[0] - gyr[0] * g[2]) * dt;
    grav[2] -= (gyr[0] * g[1] - gyr[1] * g[0]) * dt;
    if (accOk) {
      float a = dt / (GRAV_TAU + dt);
      for (int i = 0; i < 3; i++) grav[i] += a * (-acc[i] / an - grav[i]);
    }
    float n = sqrtf(grav[0] * grav[0] + grav[1] * grav[1] + grav[2] * grav[2]);
    if (n > 1e-3f)
      for (int i = 0; i < 3; i++) grav[i] /= n;
  }
  imuMs = ms ? ms : 1;
}

void Robot::jointRead(int j, float meas, uint32_t ms) {
  Joint &s = joint[j];
  bool fresh = s.seen && ms - s.measMs <= 30;             // hai lan doc o hai nhip lien tiep
  s.measRate = fresh ? (meas - s.meas) / DT : s.rate;
  s.meas = meas;
  s.measMs = ms;
  if (!torqueOn()) { s.model = meas; s.corr = 0; }
  else s.corr = meas - s.model;
  s.seen = true;
  s.lost = false;
}

void Robot::command(float vx, float vy, float wz, uint32_t ms) {
  bool biped = policy && policy->task == TASK_BIPED;
  const float *lo = biped ? BIPED_LO : LOCO_LO, *hi = biped ? BIPED_HI : LOCO_HI;
  float c[3] = {vx, vy, wz};
  for (int i = 0; i < 3; i++) cmd[i] = isfinite(c[i]) ? clampf(c[i], lo[i], hi[i]) : 0;
  cmdMs = ms ? ms : 1;
}

bool Robot::usePolicy(const Policy *p) {
  if (state != ST_IDLE) return false;
  policy = p;
  memset(action, 0, sizeof(action));
  return true;
}

void Robot::stop() {
  state = ST_IDLE;
  reason[0] = 0;
  jumpMs = 0;
  for (int i = 0; i < 3; i++) cmd[i] = 0;
}

void Robot::fault(const char *why) {
  if (state == ST_FAULT) return;
  stop();
  state = ST_FAULT;
  strncpy(reason, why, sizeof(reason) - 1);
}

const char *Robot::preflight(uint32_t ms) const {
  if (state == ST_FAULT) return "dang loi, go 'stop' truoc";
  if (!imuMs || ms - imuMs > 100) return "khong co IMU";
  for (const Joint &s : joint) {
    if (!s.seen) return "chua doc duoc du 12 servo";
    if (s.lost) return "co servo mat ket noi";
    if (s.temp >= 70) return "servo qua nong";
  }
  if (volt > 0 && volt < 6.6f) return "pin yeu";
  return nullptr;
}

const char *Robot::stand(uint32_t ms) {
  if (state != ST_IDLE) return "chi dung day tu IDLE";
  if (const char *why = preflight(ms)) return why;
  for (int j = 0; j < 12; j++) {
    rampFrom[j] = target[j] = joint[j].model = q(j);
    joint[j].corr = joint[j].rate = 0;
  }
  rampT = 0;
  state = ST_RAMP;
  return nullptr;
}

const char *Robot::run(uint32_t ms) {
  if (state != ST_HOLD) return "phai 'stand' xong truoc";
  if (!policy) return "chua co mang PPO";
  if (const char *why = preflight(ms)) return why;
  if (policy->task == TASK_BIPED) {
    float e = 0;
    for (int i = 0; i < 3; i++) e += (grav[i] - BIPED_G[i]) * (grav[i] - BIPED_G[i]);
    if (e > 0.15f) return "giu robot dung thang 2 chan sau";
  } else if (!policy->recover && grav[2] > -0.9f) {
    return "robot chua thang dung";
  }
  memset(action, 0, sizeof(action));
  for (int i = 0; i < 3; i++) cmd[i] = 0;
  jumpMs = 0;
  state = ST_RUN;
  return nullptr;
}

void Robot::buildObs(uint32_t ms) {
  float *o = obsNow;
  for (int i = 0; i < 3; i++) *o++ = grav[i];
  for (int i = 0; i < 3; i++) *o++ = gyro[i] * GYRO_OBS;
  bool jumpNow = jumping(ms);
  for (int i = 0; i < 3; i++) *o++ = (jumpNow ? 0.0f : cmd[i]) * CMD_OBS[i];   // khong di khi dang nhay
  for (int j = 0; j < 12; j++) *o++ = q(j) - q0(j);
  for (int j = 0; j < 12; j++) {
    const Joint &s = joint[j];
    *o++ = (s.measMs && ms - s.measMs <= 30 ? s.measRate : s.rate) * QD_OBS;
  }
  for (int j = 0; j < 12; j++) *o++ = action[j];
  *o++ = jumpNow ? 1.0f : 0.0f;            // chi dung khi mang co 46 ngo vao
}

void Robot::checkSafety(uint32_t ms) {
  if (!torqueOn()) return;
  if (!imuMs || ms - imuMs > 100) return fault("MAT IMU");
  for (const Joint &s : joint) {
    if (s.lost) return fault("MAT SERVO");
    if (s.temp >= 70) return fault("SERVO QUA NONG");
  }
  if (volt > 0 && volt < 6.4f) {
    if (!lowVoltMs) lowVoltMs = ms ? ms : 1;
    else if (ms - lowVoltMs > 2000) return fault("PIN YEU");
  } else {
    lowVoltMs = 0;
  }
  if (state != ST_RUN || !policy) return;
  if (policy->task == TASK_BIPED) {
    float e = 0;
    for (int i = 0; i < 3; i++) e += (grav[i] - BIPED_G[i]) * (grav[i] - BIPED_G[i]);
    if (e > 0.7f) return fault("NGA (BIPED)");
  } else if (!policy->recover && grav[2] > -0.5f) {
    return fault("NGA");
  }
}

void Robot::tick(uint32_t ms) {
  checkSafety(ms);
  if (cmdMs && ms - cmdMs > 500)               // mat lenh dieu khien -> dung tai cho
    for (int i = 0; i < 3; i++) cmd[i] = 0;

  if (state == ST_RAMP) {
    rampT += DT;
    float k = clampf(rampT / RAMP_TIME, 0, 1);
    k = k * k * (3 - 2 * k);
    for (int j = 0; j < 12; j++) target[j] = rampFrom[j] + (q0(j) - rampFrom[j]) * k;
    if (rampT >= RAMP_TIME) state = ST_HOLD;
  } else if (state == ST_RUN) {
    buildObs(ms);
    policyRun(*policy, obsNow, action);
    for (int j = 0; j < 12; j++) {
      float t = q0(j) + ACT_SCALE * action[j];
      t = clampf(t, target[j] - SERVO_VMAX * DT, target[j] + SERVO_VMAX * DT);
      target[j] = clampf(t, JOINT_LO[j % 3], JOINT_HI[j % 3]);
    }
  }

  // bo uoc luong: servo bam theo target voi do tre va gioi han toc do
  for (int j = 0; j < 12; j++) {
    Joint &s = joint[j];
    if (!torqueOn()) { s.rate = 0; continue; }
    float step = (target[j] - s.model) * (DT / (SERVO_TAU + DT));
    step = clampf(step, -SERVO_VMAX * DT, SERVO_VMAX * DT);
    s.model += step;
    s.rate = step / DT;
  }
}
