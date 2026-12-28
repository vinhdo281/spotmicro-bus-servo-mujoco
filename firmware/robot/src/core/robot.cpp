#include "robot.h"
#include "stand_ref.h"
#include "recover_keys.h"
#include <math.h>
#include <string.h>

using namespace cfg;

static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// Loc chong rung (Policy::actAlpha), giong SpotMicroWalkEnv / SpotMicroBipedWalkEnv: a_f += alpha * (a - a_f).
// 'act' giu a_f: chinh no la 'action truoc' trong quan sat va la lenh dua ra servo.
static void filterInto(const Policy &p, const float raw[12], float act[12]) {
  float a = p.actAlpha;
  bool on = a > 0.0f && a < 1.0f;
  for (int j = 0; j < 12; j++) act[j] = on ? act[j] + a * (raw[j] - act[j]) : raw[j];
}

// hang so loc
static const float GRAV_TAU = 1.0f;        // s, tin con quay ngan han, gia toc dai han
static const float SERVO_TAU = 0.04f;      // s, do tre bac nhat cua servo trong bo uoc luong
static const float RAMP_TIME = 2.5f;       // s
static const float SIT_CHECK = 0.2f;       // s, sau khi ngoi xong moi xet da nam ngang chua
// Do sau khi nga tu 2 chan: keyframe tu dung day lam cho robot 4 chan nam nghieng / ngua. Ap ngay S2 len robot con dung
// tren 2 chan sau, dang chui ve truoc, thi chan sau dap va hat robot lat ngua (MuJoCo: day truoc 10 N -> 4.4 s, lung cham
// dat). Nen truoc het duoi chan truoc ve tu the dung de do than, chan sau giu nguyen; het do khi da tiep dat (up > 0.85),
// da ngua / nghieng han (up < 0.3, |gy| > 0.45) hoac sau 1 s. MuJoCo: day truoc 6..20 N deu khong lat, 0.2..1.3 s.
static const float CATCH_TIME = 1.0f, CATCH_UP_LO = 0.30f, CATCH_UP_HI = 0.85f, CATCH_GY = 0.45f;

void Robot::imu(const float gyr[3], const float acc[3], float dt, uint32_t ms) {
  for (int i = 0; i < 3; i++) gyro[i] = gyr[i];
  float an = sqrtf(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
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
    // Tron thang gia toc: KHONG chuan hoa tung mau, KHONG bo mau xa 1 g. Khi dang buoc, gia toc dao dong +-1..3 g nhung
    // trung binh van dung bang g; chuan hoa / bo mau lam trung binh do lech -> goc nghieng sai 4..8 do (dung 2 chan
    // xoay tai cho la nga, MuJoCo). Can cam bien khong bao hoa: +-8 g (imu.cpp).
    float a = dt / (GRAV_TAU + dt);
    for (int i = 0; i < 3; i++) grav[i] += a * (-acc[i] / 9.81f - grav[i]);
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
  static const float HIND_LO[3] = {standref::CMD_VX_LO, 0.0f, -standref::CMD_WZ_MAX};
  static const float HIND_HI[3] = {standref::CMD_VX_HI, 0.0f, standref::CMD_WZ_MAX};
  if (state == ST_HIND) { lo = HIND_LO; hi = HIND_HI; }
  float c[3] = {vx, vy, wz};
  for (int i = 0; i < 3; i++) cmd[i] = isfinite(c[i]) ? clampf(c[i], lo[i], hi[i]) : 0;
  cmdMs = ms ? ms : 1;
  if (cmdLatch) {        // vua nga xong: teleop van gui lai lenh cu moi 0.1 s, dung day xong khong duoc tu chay di
    if (fabsf(cmd[0]) < 0.01f && fabsf(cmd[1]) < 0.01f && fabsf(cmd[2]) < 0.01f) cmdLatch = false;
    for (int i = 0; i < 3; i++) cmd[i] = 0;
  }
}

// Noi suy tuyen tinh qua cac diem (nguoi dung, mang); tu 0 den diem dau di qua goc toa do, qua diem cuoi doc 1.
static float calAxis(const CmdCal &c, float u) {
  float a = fabsf(u);
  if (a < CAL_DEADBAND) return 0.0f;
  if (c.n == 0) return u;
  float p;
  if (a >= c.u[c.n - 1]) {
    p = c.p[c.n - 1] + (a - c.u[c.n - 1]);
  } else {
    float u0 = 0, p0 = 0;
    int i = 0;
    while (a > c.u[i]) { u0 = c.u[i]; p0 = c.p[i]; i++; }
    p = p0 + (c.p[i] - p0) * (a - u0) / (c.u[i] - u0);
  }
  return u > 0 ? p : -p;
}

void Robot::policyCmd(const float user[3], float out[3]) const {
  if (policy && (policy->task == TASK_BIPED || policy->trotResidual)) {
    for (int i = 0; i < 3; i++) out[i] = clampf(user[i], LOCO_LO[i], LOCO_HI[i]);
    return;
  }
  const CmdCal *pos[3] = {&CAL_VX_POS, &CAL_VY_POS, &CAL_WZ_POS};
  const CmdCal *neg[3] = {&CAL_VX_NEG, &CAL_VY_NEG, &CAL_WZ_NEG};
  for (int i = 0; i < 3; i++) out[i] = calAxis(user[i] > 0 ? *pos[i] : *neg[i], user[i]);
  if (out[0] == 0.0f) {   // di ngang / xoay tai cho bi troi lui: bu vx tang dan theo |vy|, |wz|
    float a = CAL_VX_FF_STRAFE * clampf(fabsf(out[1]) / 0.06f, 0, 1);
    float b = CAL_VX_FF_TURN * clampf(fabsf(out[2]) / 0.20f, 0, 1);
    out[0] = a > b ? a : b;
  }
  for (int i = 0; i < 3; i++) out[i] = clampf(out[i], LOCO_LO[i], LOCO_HI[i]);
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
  cmdLatch = false;
  catchT = -1;
  vmcOn = false;
  vmcStill = 0;
  walkLvl.reset();
  walkVmc.reset();
  trotPhase = trotAmp = 0;
  resetAssist();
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
  // dang chay mang 4 chan (vd vua tu dung day sau khi nga): ve tu the dung q0 ma khong nha luc -> 'stand2' lai duoc
  if (state == ST_RUN && policy && policy->task != TASK_BIPED) {
    if (grav[2] > -0.9f) return "chua dung thang 4 chan";
    if (fabsf(cmd[0]) > 0.02f || fabsf(cmd[1]) > 0.02f || fabsf(cmd[2]) > 0.02f) return "dung tai cho truoc (lenh 0)";
    if (const char *why = preflight(ms)) return why;
    for (int j = 0; j < 12; j++) rampFrom[j] = target[j];
    jumpMs = 0;
    rampT = 0;
    vmcOn = false;
    vmcStill = 0;
    walkLvl.reset();
    resetAssist();
    state = ST_RAMP;
    return nullptr;
  }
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
  if (policy->task == TASK_HIND) return "mang nay chi dung cho stand2";
  if (const char *why = preflight(ms)) return why;
  if (policy->task == TASK_BIPED) {
    float e = 0;
    for (int i = 0; i < 3; i++) e += (grav[i] - BIPED_G[i]) * (grav[i] - BIPED_G[i]);
    if (grav[2] > -0.9f && e > 0.15f) return "dat robot dung 4 chan (hoac giu thang 2 chan sau)";
  } else if (!policy->recover && grav[2] > -0.9f) {
    return "robot chua thang dung";
  }
  memset(action, 0, sizeof(action));
  for (int i = 0; i < 3; i++) cmd[i] = 0;
  jumpMs = 0;
  runStartMs = ms ? ms : 1;
  yaw = yawRef = yawInt = hhDiffWz = 0;
  holding = false;
  catchT = -1;
  vmcOn = false;
  vmcStill = 0;
  walkLvl.reset();
  walkVmc.reset();
  trotPhase = trotAmp = 0;
  resetAssist();
  state = ST_RUN;
  return nullptr;
}

// noi suy bang dung 2 chan: out = hong truoc, goi truoc, hong sau, goi sau, goc chui
static void hindRef(float t, float out[5]) {
  float x = clampf(t / standref::STEP, 0.0f, (float)(standref::N - 1));
  int i = (int)x;
  if (i > standref::N - 2) i = standref::N - 2;
  float a = x - i;
  for (int k = 0; k < 5; k++) out[k] = standref::KEY[i][k] + a * (standref::KEY[i + 1][k] - standref::KEY[i][k]);
}

const char *Robot::standHind(uint32_t ms) {
  if (!REAR_SOLES) return "chua gan de chan sau";
  if (state != ST_HOLD) return "phai 'stand' xong truoc";
  if (const char *why = preflight(ms)) return why;
  if (grav[2] > -0.95f) return "dat robot tren san phang";
  if (slopeEnable && !slopeEst.ready()) return "dang do doc san, cho 0.6 s";
  hindT = 0;
  sitAsked = sitDown = false;
  sitStill = sitWait = 0;
  landT = -1;
  hindUp = gait = hindYaw = hindYawRef = hindWf = hindWi = 0;
  hindEpf = hindWpf = hindWrf = hindIr = 0;
  slopeEst.seal();                          // do doc do trong luc dung yen o ST_HOLD
  memset(action, 0, sizeof(action));
  for (int i = 0; i < 3; i++) cmd[i] = hindCmd[i] = 0;
  state = ST_HIND;
  return nullptr;
}

const char *Robot::sitHind() {
  if (state != ST_HIND) return "dang khong dung 2 chan";
  sitAsked = true;
  return nullptr;
}

const Policy *Robot::hindPolicy() const {
  for (int i = 0; i < N_POLICIES; i++)
    if (POLICIES[i] && POLICIES[i]->task == TASK_HIND && POLICIES[i]->nIn == 48) return POLICIES[i];
  return nullptr;
}

// Mot nhip cuoi cua viec ngoi: chan truoc duoi ra do than, roi ca 4 chan ve tu the dung. Giong che do "sit" / "stand4"
// trong isaac_rl/sim_panel.py.
void Robot::landTick(uint32_t ms) {
  using namespace standref;
  float want[12];
  bool ramp = landT >= SIT_LAND_S - 0.5f * DT;
  if (ramp) {
    rampT += DT;
    float k = clampf(rampT / SIT_RAMP_S, 0.0f, 1.0f);
    k = k * k * (3 - 2 * k);
    for (int j = 0; j < 12; j++) want[j] = rampFrom[j] + (q0(j) - rampFrom[j]) * k;
  } else {
    landT += DT;
    float u = clampf(landT / SIT_LAND_S, 0.0f, 1.0f);
    u = u * u * (3.0f - 2.0f * u);
    for (int j = 0; j < 12; j++) {
      float goal = j % 3 == 0 ? 0.0f : SIT_LAND[(j < 6 ? 0 : 2) + j % 3 - 1];
      want[j] = rampFrom[j] + (goal - rampFrom[j]) * u;
    }
  }
  for (int j = 0; j < 12; j++) {
    float t = clampf(want[j], target[j] - SERVO_VMAX * DT, target[j] + SERVO_VMAX * DT);
    target[j] = clampf(t, JOINT_LO[j % 3], JOINT_HI[j % 3]);
    if (!ramp && landT >= SIT_LAND_S - 0.5f * DT) rampFrom[j] = target[j];
  }
  if (!ramp || rampT < SIT_RAMP_S + SIT_CHECK) return;
  landT = -1;
  if (grav[2] > -SIT_UP_MIN) {              // ngoi bet tren 2 chan sau, mui ngang ~47 do: tu no khong ve 4 chan duoc
    onFall(ms, "NGOI BET");
    catchT = -1;                            // chan truoc da duoi san, khong can cho do
    return;
  }
  slopeEst.reset();
  state = ST_HOLD;                          // da ngoi lai 4 chan
}

// Mot nhip dung / di bang 2 chan sau: bang + bu doc san + nhip buoc + mang bu. Khop voi SpotMicroBipedWalkEnv.
void Robot::hindTick(uint32_t ms) {
  using namespace standref;
  if (landT < 0.0f && sitAsked) {
    if (!sitDown) {                         // dung buoc va dung em da; dang dung day do thi quay lai ngay
      float r0[5];
      hindRef(hindT, r0);
      bool step = fabsf(hindCmd[0]) > MOVE_VX || fabsf(hindCmd[2]) > MOVE_WZ;
      bool calm = fabsf(atan2f(-grav[0], -grav[2]) - r0[4]) < SIT_CALM_PITCH && fabsf(gyro[1]) < SIT_CALM_RATE;
      sitStill = calm && !step ? sitStill + DT : 0.0f;
      sitWait = step ? 0.0f : sitWait + DT;
      sitDown = sitStill >= SIT_SETTLE || sitWait >= SIT_WAIT || hindT < T_UP;
    }
    float thNow = atan2f(-grav[0], -grav[2]);
    if (sitDown && (hindT <= SIT_T || thNow < 0.56f)) {        // chan truoc con sat dat thi ve 4 chan luon
      landT = hindT > SIT_LAND_FROM ? 0.0f : SIT_LAND_S;
      rampT = 0;
      for (int j = 0; j < 12; j++) rampFrom[j] = target[j];
    }
  }
  if (landT >= 0.0f) {
    landTick(ms);
    return;
  }
  const Policy *p = hindPolicy();
  bool sitting = sitAsked;
  float yawRate = -(gyro[0] * grav[0] + gyro[1] * grav[1] + gyro[2] * grav[2]);   // quanh phuong trong luc
  slopeEst.turn(hindT, yawRate, DT);
  // di duoc khi da dung thang 0.3 s; muon ngoi thi dung buoc truoc
  float goal[3] = {0, 0, 0};
  if (hindUp > 0.3f && !sitting) {
    goal[0] = fabsf(cmd[0]) > MOVE_VX ? clampf(cmd[0] * VX_GAIN, -0.09f, 0.18f) : cmd[0];
    goal[1] = 0.0f;
    hindYaw += yawRate * DT;
    hindWf += DT / (YAW_TAU + DT) * (yawRate - hindWf);
    if (fabsf(cmd[2]) > MOVE_WZ) {
      hindYawRef = hindYaw;
      float err = cmd[2] - hindWf;
      hindWi = clampf(hindWi + YAW_KI * err * DT, -0.25f, 0.25f);
      goal[2] = clampf(YAW_FF * cmd[2] + YAW_KP * err + hindWi, -0.55f, 0.55f);
    } else {
      hindWi *= clampf(1.0f - DT / 0.25f, 0.0f, 1.0f);
      if (fabsf(cmd[0]) <= MOVE_VX) { hindYawRef = hindYaw; goal[2] = cmd[2]; }
      else goal[2] = clampf(HOLD_KP * (hindYawRef - hindYaw), -HOLD_MAX, HOLD_MAX);
    }
  }
  for (int i = 0; i < 3; i++) hindCmd[i] += CMD_ALPHA * (goal[i] - hindCmd[i]);
  bool moving = p && !sitDown && (fabsf(hindCmd[0]) > MOVE_VX || fabsf(hindCmd[2]) > MOVE_WZ);
  gait = moving ? fmodf(gait + 6.2831853f * GAIT_HZ * DT, 6.2831853f) : 0.0f;

  float ref[5], so[4], rso[4] = {0, 0, 0, 0};
  hindRef(hindT, ref);
  slope::offset(hindT, slopeUsed(), so);
  for (int k = 0; k < 4; k++) ref[k] += so[k];
  if (slopeEnable) slope::rollOffset(hindT, slopeEst.roll(hindT), rso);
  float q[12] = {0, ref[0], ref[1], 0, ref[0], ref[1], 0, ref[2] + rso[0], ref[3] + rso[1], 0, ref[2] + rso[2], ref[3] + rso[3]};
  if (moving) {
    float s = sinf(gait);
    float l = s > 0 ? s : 0, r = s < 0 ? -s : 0;
    q[7] += SWING_HIP * l + SWING_TURN * hindCmd[2] * s;
    q[8] += SWING_KNEE * l;
    q[10] += SWING_HIP * r + SWING_TURN * hindCmd[2] * s;
    q[11] += SWING_KNEE * r;
  }
  if (p) {
    float *o = obsHind;
    for (int i = 0; i < 3; i++) *o++ = grav[i];
    for (int i = 0; i < 3; i++) *o++ = gyro[i] * GYRO_OBS;
    for (int i = 0; i < 3; i++) *o++ = hindCmd[i] * CMD_OBS[i];
    for (int j = 0; j < 12; j++) *o++ = this->q(j);
    for (int j = 0; j < 12; j++) {
      const Joint &s = joint[j];
      *o++ = (s.measMs && ms - s.measMs <= 30 ? s.measRate : s.rate) * QD_OBS;
    }
    for (int j = 0; j < 12; j++) *o++ = action[j];
    *o++ = clampf(hindT / T_UP, 0.0f, 1.0f);
    *o++ = moving ? sinf(gait) : 0.0f;
    *o++ = moving ? cosf(gait) : 0.0f;
    float raw[12];
    policyRun(*p, obsHind, raw);
    for (int j = 0; j < 12; j += 3) raw[j] = 0;         // vai khoa (truoc bo loc, nhu luc train)
    filterInto(*p, raw, action);
    float wf = clampf((hindT - T_LIFT) / 0.5f, 0.0f, 1.0f);
    for (int j = 0; j < 12; j++) {
      float sc = j < 6 ? RES_SCALE_FRONT[j % 3] + wf * (RES_FRONT_UP[j % 3] - RES_SCALE_FRONT[j % 3]) : RES_SCALE_REAR[j % 3];
      q[j] += action[j] * sc;
    }
  }
  // Bo ho tro ngoi xuong & on dinh 2 chan (dong bo voi isaac_rl/biped_ref.py)
  float theta = atan2f(-grav[0], -grav[2]);
  if (sitDown) {
    float u = clampf((6.70f - hindT) / (6.70f - SIT_T), 0.0f, 1.0f);
    float e = theta > ref[4] ? (theta - ref[4]) : 0.0f;
    q[1] -= 0.25f * u; q[4] -= 0.25f * u;
    q[2] += 0.30f * u; q[5] += 0.30f * u;
    float dRh = clampf(-0.40f * e - 0.08f * u, -0.30f, 0.0f);
    float dRk = clampf(-0.22f * e, -0.22f, 0.0f);
    q[7] += dRh; q[10] += dRh;
    q[8] += dRk; q[11] += dRk;
  } else if (hindT >= T_UP) {
    float ep = theta - ref[4], wp = -gyro[1];
    float roll = asinf(clampf(-grav[1], -1.0f, 1.0f));
    float wr = -grav[2] * gyro[0] + grav[0] * gyro[2];
    float aw = DT / (0.020f + DT);
    hindWpf += aw * (wp - hindWpf);
    hindWrf += aw * (wr - hindWrf);
    auto dead = [](float v, float d) { return fabsf(v) <= d ? 0.0f : v - (v > 0 ? d : -d); };
    float wk = moving ? 0.30f : 1.0f;
    float urk = clampf(wk * (0.32f * dead(ep, 0.032f) + 0.075f * dead(hindWpf, 0.22f)), -0.24f, 0.24f);
    q[8] += urk; q[11] += urk;
    float erd = dead(roll, 0.028f);
    if (!moving) hindIr = clampf(hindIr + 0.32f * erd * DT, -0.14f, 0.14f);
    else hindIr *= clampf(1.0f - DT / 4.0f, 0.0f, 1.0f);
    float ur = clampf(hindIr + wk * (0.40f * erd + 0.08f * dead(hindWrf, 0.22f)), -0.20f, 0.20f);
    q[7] += 0.30f * ur; q[8] -= ur; q[10] -= 0.30f * ur; q[11] += ur;
  }
  for (int j = 0; j < 12; j++) {
    float t = clampf(q[j], target[j] - SERVO_VMAX * DT, target[j] + SERVO_VMAX * DT);
    target[j] = clampf(t, JOINT_LO[j % 3], JOINT_HI[j % 3]);
  }
  hindT = clampf(sitDown ? hindT - 0.95f * DT : hindT + DT, 0.0f, T_UP);
  if (!sitting && hindT >= T_UP) hindUp += DT;
}

// Ban C++ cua recover_expert.expert_action_from_obs: chi phu thuoc quan sat (trong luc, goc khop, action truoc).
// Dang nga thi ghi tu the mau vao 'out' va tra ve true.
bool Robot::expertAction(float *out) {
  using namespace reckeys;
  const float *g = obsNow, *qo = obsNow + 9, *last = obsNow + 33;
  float up = -g[2];
  if (up >= EXPERT_UP_MAX) return false;                 // du thang: mang PPO cam lai
  bool leftUp = g[1] >= -0.25f;
  bool whip = qo[leftUp ? 1 : 4] > WHIP_TRIG || last[leftUp ? 1 : 4] < -0.25f;
  const float *k = S2;
  bool mirror = g[1] < -0.02f;
  if (up < -0.15f) {                                     // dang ngua bung: lat nghieng truoc
    k = whip ? S1_B : S1_A;
    mirror = !leftUp;
  }
  float blend = clampf((0.80f - up) / 0.35f, 0.0f, 1.0f);
  for (int j = 0; j < 12; j++) {
    float goal = mirror ? MIR_SGN[j] * k[MIR_IDX[j]] : k[j];
    float sc = ACT_SCALE_3[j % 3] + blend * (RECOVER_SCALE_3[j % 3] - ACT_SCALE_3[j % 3]);
    out[j] = clampf(goal / sc, -1.0f, 1.0f);
  }
  return true;
}

void Robot::resetAssist() {
  feetWatch.reset();
  kick.reset();
  wide = 0;
  expertOn = false;
  for (int i = 0; i < 3; i++) cmdGo[i] = 0;
}

// Dang vai + go ket chan (vmc.h), giong dau ham QuadWalk.target trong isaac_rl/sim_panel.py. Goi truoc buildObs.
void Robot::walkAssist(uint32_t ms) {
  for (int j = 0; j < 12; j++) tgtBase[j] = target[j] - wideOf(j);
  feetWatch.push(tgtBase);
  float f = kick.step(cmd[0], cmd[1], feetWatch, kickEnable && upright() && !jumping(ms), DT);
  if (!walkTask()) f = 1.0f;
  cmdGo[0] = cmd[0] * f;
  cmdGo[1] = cmd[1] * f;
  cmdGo[2] = cmd[2];
}

bool Robot::vmcStanding(uint32_t ms) const {
  return vmcEnable && walkTask() && catchT < 0.0f && !jumping(ms) &&
         fabsf(cmd[0]) < 0.005f && fabsf(cmd[1]) < 0.005f && fabsf(cmd[2]) < 0.005f;
}

// Dung yen 4 chan -> VMC giu than phang (vmc.h). Giong QuadWalk.target trong isaac_rl/sim_panel.py:
//  nhan: da dung yen vmc::ENTER_STILL_S (vmcStill, dem o tick) va 4 chan lenh deu cham dat; ban chan giu cho target hien tai
//  tra: co lenh, nghieng > EXIT_TILT hoac xo > EXIT_RATE -> mang chay tiep tu dung lenh VMC dang gui (action = target/scale)
bool Robot::vmcTick(uint32_t ms) {
  float tilt = sqrtf(grav[0] * grav[0] + grav[1] * grav[1]);
  float rate = sqrtf(gyro[0] * gyro[0] + gyro[1] * gyro[1]);
  if (vmcOn && !(vmcStanding(ms) && tilt < vmc::EXIT_TILT && rate < vmc::EXIT_RATE)) {
    vmcOn = false;
    vmcStill = 0;
    float base[12];
    memcpy(base, tgtBase, sizeof(base));
    if (walkLevelOn()) {
      walkLvl.reset(vmc::walkLevelOf(tgtBase), grav[1]);
      vmc::walkLevelApply(base, -walkLvl.D);
    } else if (policy && policy->trotResidual) {
      walkVmc.reset(0.0f, vmc::walkLevelOf(tgtBase), grav[0], grav[1]);
    }
    for (int j = 0; j < 12; j++)
      obsNow[33 + j] = action[j] = (policy && policy->trotResidual) ? 0.0f : clampf((base[j] - q0(j)) / ACT_SCALE_3[j % 3], -1.0f, 1.0f);
  }
  if (!vmcOn && vmcStill >= vmc::ENTER_STILL_S &&
      vmc::vmcMayStart(tgtBase, walkLevelOn() ? walkLvl.D : (policy && policy->trotResidual ? walkVmc.Dr : 0.0f), feetWatch, vmcStill - vmc::ENTER_STILL_S)) {
    vmcOn = true;
    vmcCtl.start(tgtBase, grav);
  }
  if (!vmcOn) return false;
  expertOn = false;
  trotAmp = 0.0f;
  float q[12];
  vmcCtl.step(grav, gyro, DT, q, true);
  for (int j = 0; j < 12; j++) {
    float t = clampf(q[j] + wideOf(j), target[j] - SERVO_VMAX * DT, target[j] + SERVO_VMAX * DT);
    target[j] = clampf(t, JOINT_LO[j % 3], JOINT_HI[j % 3]);
    action[j] = clampf((target[j] - wideOf(j) - q0(j)) / ACT_SCALE_3[j % 3], -1.0f, 1.0f);
  }
  return true;
}

void Robot::buildObs(uint32_t ms) {
  float *o = obsNow;
  for (int i = 0; i < 3; i++) *o++ = grav[i];
  for (int i = 0; i < 3; i++) *o++ = gyro[i] * GYRO_OBS;
  bool jumpNow = jumping(ms);
  policyCmd(cmdGo, cmdPol);
  if (jumpNow) for (int i = 0; i < 3; i++) cmdPol[i] = 0.0f;                  // khong di khi dang nhay
  // giu huong PID chong tran tich phan + giam chan gyro_z + lai vi sai khoa vai 90 do khi di thang
  float wzWorld = -(gyro[0] * grav[0] + gyro[1] * grav[1] + gyro[2] * grav[2]);
  yaw += wzWorld * DT;
  bool hold = !jumpNow && policy->task != TASK_BIPED && fabsf(cmd[2]) <= 0.05f && grav[2] < -0.85f;
  hhDiffWz = 0.0f;
  if (hold) {
    if (!holding) { yawRef = yaw; yawInt = 0.0f; }
    float err = yawRef - yaw;
    bool strafingHh = fabsf(cmdGo[1]) >= 0.015f;
    bool movingHh = fabsf(cmdGo[0]) >= 0.015f || strafingHh;
    if (movingHh) {
      float kp = strafingHh ? 3.4f : 2.6f;
      float ki = strafingHh ? 1.6f : 1.8f;
      float mx = strafingHh ? 0.60f : 0.55f;
      yawInt = clampf(yawInt + ki * err * DT, -0.32f, 0.32f);
      float u = clampf(kp * err + yawInt - 0.14f * wzWorld, -mx, mx);
      cmdPol[2] = cmd[2] + u;
      hhDiffWz = u;
    } else {
      yawInt *= 0.90f;
      cmdPol[2] = cmd[2] + clampf(HEADING_KP * err, -HEADING_MAX, HEADING_MAX);
    }
  } else {
    yawInt = 0.0f;
  }
  holding = hold;
  for (int i = 0; i < 3; i++) *o++ = cmdPol[i] * CMD_OBS[i];
  for (int j = 0; j < 12; j++) *o++ = q(j) - q0(j) - wideOf(j);   // mang khong biet minh dang dang vai
  for (int j = 0; j < 12; j++) {
    const Joint &s = joint[j];
    *o++ = (s.measMs && ms - s.measMs <= 30 ? s.measRate : s.rate) * QD_OBS;
  }
  for (int j = 0; j < 12; j++) *o++ = action[j];
  *o++ = jumpNow ? 1.0f : 0.0f;            // chi dung khi mang co 46/48 ngo vao
  if (policy && policy->trotResidual) {
    bool mv = fabsf(cmdGo[0]) >= 0.015f || fabsf(cmdGo[1]) >= 0.015f || fabsf(cmdGo[2]) >= vmc::TURN_WZ;
    float stepAmp = DT / 0.35f;
    trotAmp = mv ? clampf(trotAmp + stepAmp, 0.0f, 1.0f) : clampf(trotAmp - stepAmp, 0.0f, 1.0f);
    if (trotAmp > 0.01f) trotPhase = fmodf(trotPhase + DT / vmc::TROT_T, 1.0f);
    float ph2 = 6.2831853f * trotPhase;
    *o++ = sinf(ph2) * trotAmp;
    *o++ = cosf(ph2) * trotAmp;
  } else {
    *o++ = 0.0f;
    *o++ = 0.0f;
  }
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
  if (state == ST_HIND) {
    if (landT >= 0.0f) {                    // dang ha chan truoc xuong: khong con theo bang nua
      if (grav[2] > -0.5f) onFall(ms, "NGA (NGOI XUONG)");
      return;
    }
    float ref[5];
    hindRef(hindT, ref);
    float pitch = atan2f(-grav[0], -grav[2]);
    if (fabsf(pitch - ref[4]) > HIND_TILT_MAX || fabsf(grav[1]) > HIND_ROLL_MAX) return onFall(ms, "NGA (2 CHAN)");
    return;
  }
  if (state != ST_RUN || !policy) return;
  if (policy->task == TASK_BIPED) {
    if (grav[0] > 0.40f || fabsf(grav[1]) > 0.85f) return onFall(ms, "NGA (BIPED)");
    if (runStartMs && ms - runStartMs >= BIPED_GRACE_MS) {
      float e = 0;
      for (int i = 0; i < 3; i++) e += (grav[i] - BIPED_G[i]) * (grav[i] - BIPED_G[i]);
      if (e > 0.80f) return onFall(ms, "NGA (BIPED)");
    }
  } else if (!policy->recover && grav[2] > -0.5f) {
    return onFall(ms, "NGA");
  }
}

// Nga: giao cho mang 4 chan co tu dung day (keyframe + PPO, expertAction) nhu robot ngoai doi, khong nha luc.
// Target giu nguyen va bi gioi han SERVO_VMAX o tick() nen servo di tiep tu tu the dang nga, khong giat.
// Mat IMU / mat servo / nong / pin yeu van la loi that: van fault() o tren.
void Robot::onFall(uint32_t ms, const char *why) {
  auto ok = [](const Policy *p) { return p && p->recover && (p->task == TASK_LOCO || p->task == TASK_JUMP); };
  const Policy *p = !autoRecover ? nullptr : ok(policy) ? policy : ok(rescue) ? rescue : nullptr;
  if (!p) return fault(why);
  bool twoLegs = state == ST_HIND || (policy && policy->task == TASK_BIPED);
  catchT = twoLegs ? 0.0f : -1.0f;
  policy = p;
  memset(action, 0, sizeof(action));        // quan sat 'action truoc' cua mang moi, giong luc reset trong sim
  for (int i = 0; i < 3; i++) cmd[i] = 0;
  cmdLatch = true;
  jumpMs = 0;
  runStartMs = ms ? ms : 1;
  yaw = yawRef = yawInt = hhDiffWz = 0;
  holding = false;
  vmcOn = false;
  vmcStill = 0;
  walkLvl.reset();
  walkVmc.reset();
  trotPhase = trotAmp = 0;
  resetAssist();
  strncpy(fallWhy, why, sizeof(fallWhy) - 1);
  falls++;
  state = ST_RUN;
}

// Mot nhip chay mang (obsNow da ghep): tu dung day / do nga / loc chong rung -> target.
void Robot::policyTick(uint32_t ms) {
  float raw[12];
  policyRun(*policy, obsNow, raw);
  bool catching = false;
  if (catchT >= 0.0f) {
    float up = -grav[2];
    catching = catchT < CATCH_TIME && up > CATCH_UP_LO && up < CATCH_UP_HI && fabsf(grav[1]) < CATCH_GY;
    catchT = catching ? catchT + DT : -1.0f;              // het do thi thoi han, toi lan nga sau
  }
  // nga: tu the mau dieu khien servo truc tiep (khong qua bo loc, bo loc nhan luon gia tri nay nhu luc train)
  bool expert = policy->recover && !catching && expertAction(raw);
  expertOn = expert;
  if (expert) memcpy(action, raw, sizeof(action));
  else filterInto(*policy, raw, action);
  // dung yen, thang, it rung du lau -> vmcTick giao cho VMC
  float tilt = sqrtf(grav[0] * grav[0] + grav[1] * grav[1]);
  float rate = sqrtf(gyro[0] * gyro[0] + gyro[1] * gyro[1]);
  bool quiet = vmcStanding(ms) && !expert && grav[2] < -0.9f && tilt < vmc::ENTER_TILT && rate < vmc::ENTER_RATE;
  vmcStill = quiet ? vmcStill + DT : 0.0f;
  bool lockShoulder = (policy->task != TASK_BIPED) && (grav[2] < SHOULDER_LOCK_GZ) &&
                      (fabsf(cmdGo[1]) < 0.02f) && (fabsf(cmdGo[2]) < 0.02f);
  float recBlend = (policy->task == TASK_BIPED) ? 0.0f : clampf((0.80f + grav[2]) / 0.35f, 0.0f, 1.0f);
  float want[12];
  if (policy->trotResidual && !expert && !catching) {
    float qRef[12];
    bool yawing = fabsf(cmdGo[2]) >= vmc::TURN_WZ;
    bool strafing = fabsf(cmdGo[1]) >= 0.015f;
    float wzRef = yawing ? cmdGo[2] : (strafing ? cmdPol[2] : 0.0f);
    vmc::trotRef(trotPhase, cmdGo[0], cmdGo[1], wzRef, trotAmp, qRef, (!yawing && !strafing) ? hhDiffWz : 0.0f);
    for (int j = 0; j < 12; j++) want[j] = qRef[j] + vmc::TROT_RES_SCALE[j % 3] * action[j];
    if (lockShoulder) for (int j = 0; j < 12; j += 3) want[j] = 0.0f;
    if (vmcEnable) {
      walkVmc.step(grav, gyro, grav[2] < -0.82f && !expert && !catching, DT);
      vmc::walkVmcApply(want, walkVmc.Dp, walkVmc.Dr, walkVmc.Dx);
    }
  } else {
    for (int j = 0; j < 12; j++) {
      float sc = ACT_SCALE_3[j % 3] + recBlend * (RECOVER_SCALE_3[j % 3] - ACT_SCALE_3[j % 3]);
      if (catching) {
        want[j] = j < 6 ? q0(j) : target[j];
        action[j] = clampf((want[j] - q0(j)) / sc, -1.0f, 1.0f);
      } else {
        want[j] = (lockShoulder && (j % 3 == 0)) ? 0.0f : (q0(j) + sc * action[j]);
      }
    }
    if (walkLevelOn()) {
      bool act = grav[2] < -0.85f && !expert && !catching && (!jumpMs || ms - jumpMs >= 1200);
      float D = walkLvl.step(grav[1], act, DT);
      if (!catching) vmc::walkLevelApply(want, D);
    }
  }
  if (!catching)
    for (int j = 0; j < 12; j++) want[j] += wideOf(j);
  for (int j = 0; j < 12; j++) {
    float t = clampf(want[j], target[j] - SERVO_VMAX * DT, target[j] + SERVO_VMAX * DT);
    target[j] = clampf(t, JOINT_LO[j % 3], JOINT_HI[j % 3]);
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
    if (rampT >= RAMP_TIME) {
      slopeEst.reset();
      state = ST_HOLD;
    }
  } else if (state == ST_HOLD) {
    float qm[12];                              // dung yen: do doc san cho 'stand2'
    for (int j = 0; j < 12; j++) qm[j] = q(j);
    slopeEst.quiet(grav, qm, DT);
  } else if (state == ST_HIND) {
    hindTick(ms);
  } else if (state == ST_RUN) {
    walkAssist(ms);
    buildObs(ms);                              // ca khi VMC giu: giu huong (yaw) van tich phan
    wide = vmc::wideStep(wide, wideEnable && upright(), DT);
    if (!vmcTick(ms)) policyTick(ms);          // VMC dang giu thi mang nghi nhip nay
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
