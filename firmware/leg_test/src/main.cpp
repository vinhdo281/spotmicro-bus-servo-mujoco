// Firmware test 1 ben chan (3 hoac 6 servo bus ZL) + MPU6500 + Man ST7789 240x240
// Hardware: WeAct STM32H523CET6
//   - Servo bus USART1 : PA9 TX (--[1k]-- tin hieu), PA10 RX (noi thang tin hieu), 115200 baud
//   - MPU6500 I2C      : PB6 SCL, PB7 SDA, AD0 GND
//   - Man ST7789 SPI1  : PA5 SCK, PA7 MOSI, PB13 CS, PB14 DC, PB15 RST, PB10 BL
//   - Nut an           : PA0 (KEY tren board), PB12 (nut ngoai tuy chon noi GND)
//
// An toan: luon nhả luc (PULK) khi khoi dong. Nhan KEY / PB12 hoac go phim bat ky luc dang chay -> cat luc ngay!
#include <Arduino.h>
#include <IWatchdog.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "config.h"
#include "estimator.h"
#include "imu.h"
#include "screen.h"
#include "servo_zl.h"
#include "state.h"

void cacheOn();   // robot/src/clock.cpp

BenchState g_bench;
extern "C" { volatile WebSnap g_web; }

static Uart servoBus(BUS_RX, BUS_TX);
static Estimator imuEst;
static bool abrtRequested = false;

static const float PER_DEG = 2000.0f / 270.0f;
static const float PER_RAD = PER_DEG * 57.2957795f;
static const int POS_TOL = 28;   // ~3.8 deg

// Kenh RAM mailbox tuy chon cho ST-Link console (giong firmware/servo_test)
struct Mailbox {
  uint32_t magic, inHead, inTail, outHead;
  char in[128], out[4096];
};
extern "C" { volatile Mailbox g_mbox; }
static const uint32_t MBOX_MAGIC = 0x5E2B0001;

static int consoleAvail() { return (g_mbox.inHead != g_mbox.inTail) || Serial.available(); }
static char consoleRead() {
  if (g_mbox.inHead != g_mbox.inTail) {
    char c = g_mbox.in[g_mbox.inTail % sizeof(g_mbox.in)];
    g_mbox.inTail = g_mbox.inTail + 1;
    return c;
  }
  return (char)Serial.read();
}
static void mboxPut(char c) {
  g_mbox.out[g_mbox.outHead % sizeof(g_mbox.out)] = c;
  g_mbox.outHead = g_mbox.outHead + 1;
}

static void copyStrVol(volatile char *dst, size_t dstN, const char *src) {
  size_t i = 0;
  for (; src && src[i] && i < dstN - 1; i++) dst[i] = src[i];
  for (; i < dstN; i++) dst[i] = 0;
}

static void syncWebSnap() {
  g_web.uptimeMs = millis();
  g_web.mode = (uint32_t)g_bench.mode;
  g_web.page = (uint32_t)g_bench.page;
  g_web.count = (uint32_t)g_bench.count;
  g_web.imuOk = g_bench.imu.ok ? 1 : 0;
  g_web.calDone = g_bench.imu.calDone ? 1 : 0;
  g_web.imuHz = g_bench.imu.hz;
  g_web.ax0 = g_bench.imu.axis[0];
  g_web.ax1 = g_bench.imu.axis[1];
  g_web.ax2 = g_bench.imu.axis[2];
  g_web.volt = g_bench.volt;
  g_web.ampDeg = g_bench.ampDeg;
  g_web.freqHz = g_bench.freqHz;
  g_web.rollDeg = g_bench.imu.rollDeg;
  g_web.pitchDeg = g_bench.imu.pitchDeg;
  g_web.kfRollDeg = g_bench.imu.kfRollDeg;
  g_web.kfPitchDeg = g_bench.imu.kfPitchDeg;
  g_web.yawRateDps = g_bench.imu.yawRateDps;
  g_web.accelG = g_bench.imu.accelG;
  for (int k = 0; k < 3; k++) {
    g_web.acc[k] = g_bench.imu.acc[k];
    g_web.gyro[k] = g_bench.imu.gyro[k];
    g_web.grav[k] = g_bench.imu.grav[k];
  }
  copyStrVol(g_web.sideLabel, sizeof(g_web.sideLabel), g_bench.sideLabel);
  bool noteOn = g_bench.note[0] && (g_bench.noteUntilMs == 0 || millis() < g_bench.noteUntilMs);
  copyStrVol(g_web.note, sizeof(g_web.note), noteOn ? g_bench.note : "");
  for (int i = 0; i < MAX_SLOTS; i++) {
    const JointSlot &src = g_bench.s[i];
    volatile WebJoint &dst = g_web.j[i];
    dst.id = src.id;
    dst.legIdx = src.legIdx;
    dst.role = src.role;
    dst.dir = src.dir;
    dst.zero = src.zero;
    dst.active = src.active ? 1 : 0;
    dst.pos = src.pos;
    dst.target = src.target;
    dst.torque = src.torque;
    dst.tempC = src.tempC;
    dst.volt = src.volt;
    dst.seenMs = src.seenMs;
    dst.ok = src.ok;
    dst.fail = src.fail;
    dst.latUs = src.latUs;
  }
}

static void setWebBusy(const char *label) {
  copyStrVol(g_web.busy, sizeof(g_web.busy), label);
}

static void say(const char *fmt, ...) {
  char b[200];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof(b), fmt, ap);
  va_end(ap);
  Serial.println(b);
  for (const char *p = b; *p; p++) mboxPut(*p);
  mboxPut('\n');
}

static void setNote(const char *msg, uint32_t ms = 3500) {
  snprintf(g_bench.note, sizeof(g_bench.note), "%s", msg);
  g_bench.noteUntilMs = ms ? millis() + ms : 0;
  say("[NOTE] %s", msg);
}

static float toDegAbs(int p) { return (p - servo::POS_MIN) / PER_DEG; }
static float toDegRel(const JointSlot &s, int p) { return s.dir * (p - (int)s.zero) / PER_DEG; }

// Clamp theo ca phan cung servo (500..2500) lan gioi han co khi cua khop (config.h)
static int clampTarget(const JointSlot &s, float qRad) {
  if (s.role >= 0 && s.role <= 2) {
    float lo = s.role == 0 ? -0.85f : cfg::JOINT_LO[s.role];
    float hi = s.role == 0 ? 0.85f : cfg::JOINT_HI[s.role];
    if (qRad < lo) qRad = lo;
    if (qRad > hi) qRad = hi;
  }
  int cnt = (int)lroundf((float)s.zero + s.dir * qRad * PER_RAD);
  return constrain(cnt, servo::POS_MIN, servo::POS_MAX);
}

// ---------- Quan ly danh sach servo ----------
static JointSlot *findSlot(int id) {
  for (int i = 0; i < g_bench.count; i++)
    if (g_bench.s[i].id == id) return &g_bench.s[i];
  return nullptr;
}

static void inferSpotMicroRole(JointSlot &s) {
  if (s.id >= 1 && s.id <= 12) {
    int leg = (s.id - 1) / 3;       // 0=FL, 1=FR, 2=RL, 3=RR
    s.role = (s.id - 1) % 3;        // 0=Vai, 1=Hong, 2=Goi
    s.legIdx = (leg < 2) ? 0 : 1;   // 0=Truoc, 1=Sau
  }
}

static JointSlot *ensureSlot(int id) {
  if (JointSlot *p = findSlot(id)) return p;
  if (g_bench.count >= MAX_SLOTS) return nullptr;
  JointSlot &s = g_bench.s[g_bench.count++];
  s = JointSlot();
  s.id = (int16_t)id;
  inferSpotMicroRole(s);
  return &s;
}

static void clearSelection() {
  for (int i = 0; i < g_bench.count; i++) g_bench.s[i].active = false;
}

static void selectAuto() {
  clearSelection();
  bool hasL = false, hasR = false, hasF = false, hasB = false;
  for (int i = 0; i < g_bench.count; i++) {
    int id = g_bench.s[i].id;
    if (id >= 1 && id <= 3) { hasL = true; hasF = true; }
    else if (id >= 4 && id <= 6) { hasR = true; hasF = true; }
    else if (id >= 7 && id <= 9) { hasL = true; hasB = true; }
    else if (id >= 10 && id <= 12) { hasR = true; hasB = true; }
  }
  int chosen = 0;
  for (int i = 0; i < g_bench.count && chosen < 6; i++) {
    g_bench.s[i].active = true;
    chosen++;
  }
  if (hasL && !hasR) snprintf(g_bench.sideLabel, sizeof(g_bench.sideLabel), hasB && hasF ? "BEN TRAI" : "1 CHAN TRAI");
  else if (hasR && !hasL) snprintf(g_bench.sideLabel, sizeof(g_bench.sideLabel), hasB && hasF ? "BEN PHAI" : "1 CHAN PHAI");
  else if (chosen == 3) snprintf(g_bench.sideLabel, sizeof(g_bench.sideLabel), "1 CHAN (3)");
  else snprintf(g_bench.sideLabel, sizeof(g_bench.sideLabel), "%d SERVO", chosen);
}

static bool selectCustom(const int *ids, int n, bool twoLegs, const char *label) {
  clearSelection();
  int matched = 0;
  for (int k = 0; k < n; k++) {
    JointSlot *s = findSlot(ids[k]);
    if (!s) s = ensureSlot(ids[k]);
    if (!s) continue;
    s->active = true;
    s->role = k % 3;
    s->legIdx = twoLegs ? (k / 3) : 0;
    matched++;
  }
  snprintf(g_bench.sideLabel, sizeof(g_bench.sideLabel), "%s", label);
  return matched > 0;
}

static int getActive(JointSlot **out, int maxN) {
  int n = 0;
  for (int i = 0; i < g_bench.count && n < maxN; i++)
    if (g_bench.s[i].active) out[n++] = &g_bench.s[i];
  if (n == 0) {
    for (int i = 0; i < g_bench.count && n < maxN; i++) out[n++] = &g_bench.s[i];
  }
  return n;
}

// ---------- Giao tiep Servo Bus ----------
static void flushBusRx() { while (servoBus.available()) servoBus.read(); }

static void busCmd(int id, const char *op) {
  char c[20];
  servo::cmd(c, sizeof(c), id, op);
  servoBus.print(c);
  servoBus.flush();
}

static const char *busQuery(const char *cmd, uint32_t timeoutMs, bool *echoed = nullptr) {
  static char buf[128];
  flushBusRx();
  servoBus.print(cmd);
  servoBus.flush();
  size_t n = 0, len = strlen(cmd);
  uint32_t t0 = millis(), lastB = micros();
  buf[0] = 0;
  while (millis() - t0 < timeoutMs && n < sizeof(buf) - 1) {
    if (servoBus.available()) {
      char ch = (char)servoBus.read();
      buf[n++] = ch ? ch : '?';
      buf[n] = 0;
      lastB = micros();
    } else if (n && micros() - lastB > 2000) {
      char *e = strstr(buf, cmd);
      if (strchr(e ? e + len : buf, '!')) break;
    }
  }
  char *e = strstr(buf, cmd);
  if (echoed) *echoed = (e != nullptr);
  if (e) memmove(e, e + len, strlen(e + len) + 1);
  return buf;
}

static int readServoPos(int id, uint32_t timeoutUs) {
  char c[20], buf[64];
  servo::cmd(c, sizeof(c), id, "PRAD");
  flushBusRx();
  servoBus.print(c);
  size_t n = 0;
  int found = -1;
  uint32_t t0 = micros();
  while (micros() - t0 < timeoutUs && n < sizeof(buf) - 1) {
    if (!servoBus.available()) continue;
    char ch = (char)servoBus.read();
    buf[n++] = ch ? ch : '?';
    buf[n] = 0;
    int pos = -1;
    if (ch == '!' && servo::parsePos(buf, id, pos)) { found = pos; break; }
  }
  if (JointSlot *s = findSlot(id)) {
    if (found >= 0) {
      s->pos = (int16_t)found;
      s->seenMs = millis();
      s->ok++;
      s->latUs = micros() - t0;
      uint32_t h = g_web.head;
      volatile WebSample &ws = g_web.ring[h % WEB_RING];
      ws.ms = s->seenMs;
      ws.id = id;
      ws.pos = found;
      ws.target = s->target;
      g_web.head = h + 1;
    } else {
      s->fail++;
    }
  }
  return found;
}

static int readServoPosRetry(int id) {
  for (int i = 0; i < 3; i++) {
    int p = readServoPos(id, 25000);
    if (p >= 0) return p;
    delay(6);
  }
  return -1;
}

static void readServoTempVolt(JointSlot &s) {
  s.rtvMs = millis();
  char c[20];
  servo::cmd(c, sizeof(c), s.id, "PRTV");
  const char *r = busQuery(c, 28);
  float t = -1.0f, v = -1.0f;
  if (servo::parseTempVolt(r, s.id, t, v)) {
    s.tempF = t;                                // PRTV tra ve thang F (~65..95 khi nguoi)
    s.tempC = (t - 32.0f) * (5.0f / 9.0f);
    s.volt = v;
    g_bench.volt = v;
    s.seenMs = millis();
  }
}

static void sendMoves(JointSlot **slots, const int *targets, int count, int ms) {
  char buf[256];
  int n = 0;
  for (int i = 0; i < count; i++) {
    int tgt = constrain(targets[i], servo::POS_MIN, servo::POS_MAX);
    slots[i]->target = (int16_t)tgt;
    n += servo::move(buf + n, sizeof(buf) - n, slots[i]->id, tgt, ms);
  }
  servoBus.write((const uint8_t *)buf, n);
  servoBus.flush();
}

static void releaseAll() {
  for (int id = 0; id <= 20; id++) {
    busCmd(id, "PDST");
    delay(2);
    busCmd(id, "PULK");
    delay(2);
  }
  for (int i = 0; i < g_bench.count; i++) {
    busCmd(g_bench.s[i].id, "PDST");
    busCmd(g_bench.s[i].id, "PULK");
    g_bench.s[i].torque = 0;
    g_bench.s[i].target = -1;
  }
  flushBusRx();
  g_bench.mode = TM_IDLE;
  abrtRequested = false;
}

// ---------- IMU 200 Hz ----------
static void remapVec(const float in[3], float out[3]) {
  for (int i = 0; i < 3; i++) {
    int a = g_bench.imu.axis[i];
    out[i] = a > 0 ? in[a - 1] : -in[-a - 1];
  }
}

static void calibrateGyro() {
  float sum[3] = {0}, sq[3] = {0}, g[3], a[3];
  int n = 0, fail = 0;
  g_bench.imu.calDone = false;
  for (int k = 0; k < 3; k++) g_bench.imu.gyroBias[k] = 0;
  for (int i = 0; i < 350 && fail < 10; i++) {
    IWatchdog.reload();
    if (imuRead(g, a)) {
      for (int k = 0; k < 3; k++) { sum[k] += g[k]; sq[k] += g[k] * g[k]; }
      n++;
      fail = 0;
    } else if (++fail == 5) {
      imuBegin();
    }
    delay(4);
  }
  if (n < 250) { setNote("GYRO: loi doc IMU"); return; }
  for (int k = 0; k < 3; k++) {
    float mean = sum[k] / n;
    if (sq[k] / n - mean * mean > 0.0016f) {
      setNote("BI RUNG! Giu yen & go imucal");
      return;
    }
    g_bench.imu.gyroBias[k] = mean;
  }
  imuEst = Estimator();
  g_bench.imu.calDone = true;
}

static void pollImu() {
  static uint32_t lastUs = 0, secMs = 0, retryMs = 0;
  static int cnt = 0, fail = 0;
  if (!g_bench.imu.ok) {
    if (millis() - retryMs < 1000) return;
    retryMs = millis();
    g_bench.imu.ok = imuBegin();
    if (g_bench.imu.ok) calibrateGyro();
    return;
  }
  uint32_t now = micros();
  if (now - lastUs < 5000) return;   // 200 Hz
  float dt = lastUs ? (now - lastUs) * 1e-6f : 0.005f;
  if (dt > 0.05f) dt = 0.05f;
  lastUs = now;

  float gRaw[3], aRaw[3], gBody[3], aBody[3];
  if (!imuRead(gRaw, aRaw)) {
    if (++fail >= 5) { g_bench.imu.ok = false; fail = 0; setNote("MAT KET NOI MPU!"); }
    return;
  }
  fail = 0;
  for (int k = 0; k < 3; k++) gRaw[k] -= g_bench.imu.gyroBias[k];
  remapVec(gRaw, gBody);
  remapVec(aRaw, aBody);

  imuEst.update(gBody, aBody, dt);
  for (int k = 0; k < 3; k++) {
    g_bench.imu.gyro[k] = gBody[k];
    g_bench.imu.acc[k] = aBody[k];
  }
  float r = imuEst.roll[F_COMP], p = imuEst.pitch[F_COMP];
  g_bench.imu.rollDeg = r * 57.2957795f;
  g_bench.imu.pitchDeg = p * 57.2957795f;
  g_bench.imu.kfRollDeg = imuEst.roll[F_KF] * 57.2957795f;
  g_bench.imu.kfPitchDeg = imuEst.pitch[F_KF] * 57.2957795f;
  g_bench.imu.yawRateDps = gBody[2] * 57.2957795f;
  g_bench.imu.accelG = sqrtf(aBody[0] * aBody[0] + aBody[1] * aBody[1] + aBody[2] * aBody[2]) / 9.81f;
  // Vector trong luc xap xi theo truc than (dung thang = 0 0 -1)
  g_bench.imu.grav[0] = sinf(p);
  g_bench.imu.grav[1] = -sinf(r) * cosf(p);
  g_bench.imu.grav[2] = -cosf(r) * cosf(p);

  g_bench.imu.reads++;
  cnt++;
  if (millis() - secMs >= 1000) {
    g_bench.imu.hz = cnt;
    cnt = 0;
    secMs = millis();
  }
}

// ---------- An toan & Phim dung ----------
static bool hardwareStopDown() {
  return digitalRead(BTN_KEY) == LOW || digitalRead(BTN_STOP) == LOW;
}

static bool stopRequested() {
  if (hardwareStopDown()) abrtRequested = true;
  while (consoleAvail()) {
    char c = consoleRead();
    if (c != '\r' && c != '\n') abrtRequested = true;
  }
  return abrtRequested;
}

static void printWebStat();
static void serviceWebSerial() {
  static uint32_t lastMs = 0;
  if (Serial && millis() - lastMs >= 120) {
    lastMs = millis();
    printWebStat();
  }
}

static void backgroundIdleStep(uint32_t msNow);
static bool serviceDelay(uint32_t ms) {
  uint32_t t0 = millis();
  do {
    IWatchdog.reload();
    if (stopRequested()) return false;
    pollImu();
    syncWebSnap();
    serviceWebSerial();
    screenStep();
    if (millis() - t0 > 30) backgroundIdleStep(millis());
  } while (millis() - t0 < ms);
  return true;
}

// Bat luc an toan: doc pos thuc te truoc khi PULR de khong giat servo
static bool engageGroup(JointSlot **slots, int count, int *startPos) {
  if (count == 0) {
    say("Chua chon/thay servo nao. Chay 'scan' hoac cam nguon servo.");
    return false;
  }
  for (int i = 0; i < count; i++) {
    int p = readServoPosRetry(slots[i]->id);
    if (p < 0) {
      say("LOI: ID %d khong doc duoc PRAD -> HUY (khong quay).", slots[i]->id);
      return false;
    }
    startPos[i] = p;
    readServoTempVolt(*slots[i]);
    if (slots[i]->tempC >= 70.0f) {
      say("CANH BAO: ID %d qua nhiet %.0fF (%.0fC) -> HUY.", slots[i]->id, slots[i]->tempF, slots[i]->tempC);
      return false;
    }
    say("  ID %d: pos=%d (%.1f deg abs | %+.1f deg tu zero), %.0fF (%.1fC), %.2fV",
        slots[i]->id, p, toDegAbs(p), toDegRel(*slots[i], p), slots[i]->tempF, slots[i]->tempC, slots[i]->volt);
  }
  for (int i = 0; i < count; i++) {
    busCmd(slots[i]->id, "PULR");
    slots[i]->torque = 1;
    delay(8);
  }
  sendMoves(slots, startPos, count, 350);
  if (!serviceDelay(420)) {
    releaseAll();
    say("Da dung theo yeu cau, da nha luc.");
    return false;
  }
  return true;
}

// ---------- Cac che do Test ----------
static void cmdScan(int maxId) {
  say("Dang quet servo ID 0..%d...", maxId);
  int found = 0;
  bool anyEcho = false;
  for (int id = 0; id <= maxId; id++) {
    IWatchdog.reload();
    char q[20];
    servo::cmd(q, sizeof(q), id, "PRAD");
    bool ec = false;
    const char *r = busQuery(q, 18, &ec);
    anyEcho |= ec;
    int pos = -1;
    if (servo::parsePos(r, id, pos)) {
      JointSlot *s = ensureSlot(id);
      if (s) {
        s->pos = (int16_t)pos;
        s->seenMs = millis();
        s->ok++;
        readServoTempVolt(*s);
        say("  ID %2d (%s): pos=%4d (%.1f deg | rel %+.1f)  %.0fF (%.0fC)  %.2fV",
            id, s->role == 0 ? "VAI" : s->role == 1 ? "HONG" : s->role == 2 ? "GOI" : "?",
            pos, toDegAbs(pos), toDegRel(*s, pos), s->tempF, s->tempC, s->volt);
      }
      found++;
    }
  }
  if (found) selectAuto();
  say("Ket qua scan: %d servo. Active group: %s", found, g_bench.sideLabel);
  if (!found) {
    say(anyEcho ? "Nghe duoc tieng vong nhung servo im -> kiem tra nguon 6-8.4V & GND chung."
                : "Khong nghe tieng vong -> kiem tra PA9/PA10/1k ohm.");
  }
}

static bool moveAndVerify(JointSlot *s, int tgt, int ms) {
  int t = tgt;
  sendMoves(&s, &t, 1, ms);
  if (!serviceDelay((uint32_t)ms + 260)) return false;
  int p = readServoPosRetry(s->id);
  bool ok = p >= 0 && abs(p - tgt) <= POS_TOL;
  if (p < 0) say("  ID %d -> %d: MAT PHAN HOI", s->id, tgt);
  else say("  ID %d: tgt=%d doc=%d (lech %+d cnts) %s", s->id, tgt, p, p - tgt, ok ? "OK" : "<-- LECH");
  return ok;
}

static void cmdCheck() {
  JointSlot *slots[6];
  int start[6];
  int n = getActive(slots, 6);
  abrtRequested = false;
  g_bench.mode = TM_SWEEP;
  say("== CHECK TUNG KHOP (%d servo: %s, +/-%.0f deg) ==", n, g_bench.sideLabel, g_bench.ampDeg);
  if (!engageGroup(slots, n, start)) return;

  bool allOk = true;
  for (int i = 0; i < n && !abrtRequested; i++) {
    JointSlot *s = slots[i];
    // Vai test nhe hon (toi da +/-12 deg) de tranh cham khung
    float dDeg = (s->role == 0 && g_bench.ampDeg > 12.0f) ? 12.0f : g_bench.ampDeg;
    int delta = (int)lroundf(dDeg * PER_DEG);
    int lo = constrain(start[i] - delta, servo::POS_MIN, servo::POS_MAX);
    int hi = constrain(start[i] + delta, servo::POS_MIN, servo::POS_MAX);
    say("Khop %d (ID %d):", i + 1, s->id);
    allOk &= moveAndVerify(s, lo, 700);
    allOk &= moveAndVerify(s, hi, 850);
    allOk &= moveAndVerify(s, start[i], 700);
  }
  releaseAll();
  say(abrtRequested ? "== DA DUNG & NHA LUC ==" : (allOk ? "== CHECK DAT 100%% (da nha luc) ==" : "== CO LOI LECH / MAT KET NOI =="));
}

static void cmdGait() {
  JointSlot *slots[6];
  int start[6];
  int n = getActive(slots, 6);
  abrtRequested = false;
  g_bench.mode = TM_GAIT;
  say("== CHAY THU DANG TROT 1 BEN (%d servo, %.2f Hz, amp %.0f deg, vai khoa 0 deg) ==",
      n, g_bench.freqHz, g_bench.ampDeg);
  say("   Nhan KEY/PB12 hoac go phim bat ky de dung ngay (tu tat sau 10s)...");
  if (!engageGroup(slots, n, start)) return;

  float ampRad = g_bench.ampDeg * 0.01745329f;
  float kneeRad = fminf(ampRad * 1.45f, 0.70f);
  int tgt[6];
  uint32_t nextTick = micros();
  for (int step = 0; step < 500 && !stopRequested(); step++) {
    IWatchdog.reload();
    float t = step * 0.02f;
    float fade = fminf(1.0f, t / 0.4f);
    if (step >= 475) fade = fminf(fade, (500 - step) / 25.0f);
    float phBase = 2.0f * (float)M_PI * g_bench.freqHz * t;

    for (int i = 0; i < n; i++) {
      // Chan Sau (legIdx==1) nguoc pha 180 deg voi chan Truoc (legIdx==0)
      float ph = phBase + (slots[i]->legIdx == 1 ? (float)M_PI : 0.0f);
      float s = sinf(ph), lift = fmaxf(0.0f, s);
      float q = 0.0f;
      if (slots[i]->role == 0) q = 0.0f;                                // Khoa vai o goc 90 deg (0 rad)
      else if (slots[i]->role == 1) q = -ampRad * s * fade;             // Hong: -hip dua chan ra truoc khi nhac len
      else if (slots[i]->role == 2) q = (-0.04f - kneeRad * lift) * fade; // Goi: -knee gap nang ban chan
      else q = ampRad * s * fade;                                       // Servo chua map role -> sin nhe
      tgt[i] = clampTarget(*slots[i], q);
    }
    sendMoves(slots, tgt, n, 20);
    // Doc luan phien 1 servo moi 20ms giong robot.cpp
    int pIdx = step % n;
    if (step % 25 == 24) readServoTempVolt(*slots[pIdx]);
    else readServoPos(slots[pIdx]->id, 10000);

    pollImu();
    syncWebSnap();
    serviceWebSerial();
    screenStep();
    if (slots[pIdx]->tempC >= 70.0f) { setNote("QUA NHIET -> NGAT LUC!"); break; }

    nextTick += 20000;
    while ((int32_t)(micros() - nextTick) < 0) {
      IWatchdog.reload();
      if (stopRequested()) break;
      pollImu();
      screenStep();
    }
    if ((int32_t)(micros() - nextTick) > 8000) nextTick = micros();
  }
  releaseAll();
  say("Ket thuc GAIT, da nha luc.");
}

static void cmdTilt() {
  JointSlot *slots[6];
  int start[6];
  int n = getActive(slots, 6);
  if (!g_bench.imu.ok) return say("LOI: Chua co MPU6500 (kiem tra PB6=SCL, PB7=SDA).");
  abrtRequested = false;
  g_bench.mode = TM_TILT;
  say("== TEST MPU <-> CHAN (Nghieng board/robot de xem chan bu goc, 30s hoac nhan KEY de tat) ==");
  if (!engageGroup(slots, n, start)) return;

  float qFilt[6] = {0};
  for (int i = 0; i < n; i++) qFilt[i] = slots[i]->dir * (start[i] - (int)slots[i]->zero) / PER_RAD;
  float rLP = g_bench.imu.rollDeg, pLP = g_bench.imu.pitchDeg;
  int tgt[6];
  uint32_t nextTick = micros();
  for (int step = 0; step < 1500 && !stopRequested(); step++) {
    IWatchdog.reload();
    pollImu();
    // Loc thong thap + deadband lien tuc (khong giat bac 0 <-> 1.5 deg)
    rLP += 0.14f * (g_bench.imu.rollDeg - rLP);
    pLP += 0.14f * (g_bench.imu.pitchDeg - pLP);
    float rEff = copysignf(fmaxf(0.0f, fabsf(rLP) - 1.2f), rLP);
    float pEff = copysignf(fmaxf(0.0f, fabsf(pLP) - 1.2f), pLP);
    float pRad = constrain(pEff, -20.0f, 20.0f) * 0.01745329f;
    float rRad = constrain(rEff, -20.0f, 20.0f) * 0.01745329f;

    for (int i = 0; i < n; i++) {
      float qGoal = 0.0f;
      if (slots[i]->role == 0) qGoal = constrain(rRad * 0.65f, -0.25f, 0.25f);
      else if (slots[i]->role == 1) qGoal = constrain(pRad * 0.80f, -0.28f, 0.28f);
      else if (slots[i]->role == 2) qGoal = constrain(-0.12f - fabsf(pRad) * 0.50f, -0.45f, 0.15f);
      else qGoal = constrain(pRad * 0.70f, -0.25f, 0.25f);
      qFilt[i] += 0.15f * (qGoal - qFilt[i]);
      tgt[i] = clampTarget(*slots[i], qFilt[i]);
    }
    sendMoves(slots, tgt, n, 20);
    int pIdx = step % n;
    readServoPos(slots[pIdx]->id, 10000);
    syncWebSnap();
    serviceWebSerial();
    screenStep();
    if (step % 25 == 0) {
      say("  MPU R=%+5.1f P=%+5.1f | g=(%+.2f,%+.2f,%+.2f) | ID%d tgt=%d",
          rLP, pLP, g_bench.imu.grav[0], g_bench.imu.grav[1], g_bench.imu.grav[2], slots[0]->id, tgt[0]);
    }
    nextTick += 20000;
    while ((int32_t)(micros() - nextTick) < 0) {
      IWatchdog.reload();
      if (stopRequested()) break;
      pollImu();
      screenStep();
    }
    if ((int32_t)(micros() - nextTick) > 8000) nextTick = micros();
  }
  releaseAll();
  say("Ket thuc TILT, da nha luc.");
}

static void cmdGoto(int id, float degAbs, int moveMs) {
  JointSlot *s = ensureSlot(id);
  if (!s) return;
  if (s->tempC >= 70.0f) return say("QUA NHIET ID %d (%.0fF) -> HUY.", id, s->tempF);
  degAbs = constrain(degAbs, 0.0f, 270.0f);
  moveMs = constrain(moveMs, 20, 4000);
  if (s->torque != 1) {
    busCmd(id, "PULR");
    s->torque = 1;
    delay(2);
  }
  int tgt = constrain(servo::POS_MIN + (int)lroundf(degAbs * PER_DEG), servo::POS_MIN, servo::POS_MAX);
  sendMoves(&s, &tgt, 1, moveMs);
  readServoPos(id, 10000);
}

static void cmdCheckOne(int id) {
  JointSlot *s = ensureSlot(id);
  if (!s) return;
  int start = 0;
  abrtRequested = false;
  g_bench.mode = TM_SWEEP;
  say("== CHECK 1 SERVO ID %d (+/-%.0f deg) ==", id, g_bench.ampDeg);
  if (!engageGroup(&s, 1, &start)) return;
  int delta = (int)lroundf(g_bench.ampDeg * PER_DEG);
  bool ok = true;
  ok &= moveAndVerify(s, constrain(start - delta, servo::POS_MIN, servo::POS_MAX), 750);
  ok &= moveAndVerify(s, constrain(start + delta, servo::POS_MIN, servo::POS_MAX), 900);
  ok &= moveAndVerify(s, start, 750);
  releaseAll();
  say(abrtRequested ? "== DA DUNG & NHA LUC ==" : (ok ? "== CHECK ID %d OK ==" : "== CHECK ID %d CO LECH =="), id);
}

static void cmdSweepFull(int id) {
  JointSlot *s = ensureSlot(id);
  if (!s) return;
  int start = 0;
  abrtRequested = false;
  g_bench.mode = TM_SWEEP;
  say("== QUET FULL 10..260 DEG ID %d (CHI DUNG KHI THAO ROI!) ==", id);
  if (!engageGroup(&s, 1, &start)) return;
  auto cnt = [](float d) { return servo::POS_MIN + (int)lroundf(d * PER_DEG); };
  bool ok = true;
  ok &= moveAndVerify(s, cnt(10.0f), 1600);
  ok &= moveAndVerify(s, cnt(260.0f), 2400);
  ok &= moveAndVerify(s, cnt(135.0f), 1600);
  releaseAll();
  say(ok ? "== QUET FULL 270 OK (da nha luc) ==" : "== QUET FULL CO LECH / CHAM GIOI HAN ==");
}

static void cmdInfo(int id) {
  const char *ops[] = {"PRAD", "PMOD", "PVER", "PRTV", "PSTB"};
  say("== INFO SERVO ID %d ==", id);
  for (const char *op : ops) {
    char q[20];
    servo::cmd(q, sizeof(q), id, op);
    say("  %s -> '%s'", op, busQuery(q, 55));
  }
}

static void cmdPmod(int id, int mode) {
  if (mode < 1 || mode > 8) return say("PMOD chi nhan 1..8 (1/2=goc 270/180, 7/8=360 motor)");
  char q[24];
  snprintf(q, sizeof(q), "#%03dPMOD%d!", id, mode);
  say("Gui %s -> '%s'", q, busQuery(q, 150));
  delay(80);
  servo::cmd(q, sizeof(q), id, "PMOD");
  say("Doc lai PMOD -> '%s'", busQuery(q, 60));
}

static void cmdSpin360(int id, int pwm, int ms) {
  JointSlot *s = ensureSlot(id);
  if (!s) return;
  pwm = constrain(pwm, servo::POS_MIN, servo::POS_MAX);
  ms = constrain(ms, 150, 6000);
  abrtRequested = false;
  g_bench.mode = TM_JOG;
  say("== TEST QUAY 360 ID %d: pwm=%d trong %d ms (nhan KEY/Esc de dung!) ==", id, pwm, ms);
  busCmd(id, "PULR");
  s->torque = 1;
  s->target = (int16_t)pwm;
  delay(5);
  char b[32];
  int n = servo::move(b, sizeof(b), id, pwm, 0);
  servoBus.write((const uint8_t *)b, n);
  servoBus.flush();

  uint32_t t0 = millis();
  int firstPos = readServoPos(id, 15000), lastPos = firstPos;
  while ((int32_t)(millis() - t0) < ms && !stopRequested()) {
    IWatchdog.reload();
    int p = readServoPos(id, 12000);
    if (p >= 0) lastPos = p;
    pollImu();
    syncWebSnap();
    serviceWebSerial();
    screenStep();
    delay(25);
  }
  n = servo::move(b, sizeof(b), id, 1500, 0);   // Dung quay motor 360
  servoBus.write((const uint8_t *)b, n);
  servoBus.flush();
  delay(20);
  releaseAll();
  say("Xong SPIN 360 ID %d (pos %d -> %d). Neu khong quay/bi mac: xem 'info %d' hoac thu 'pmod %d 7'.",
      id, firstPos, lastPos, id, id);
}

static void cmdMode270(int id) {
  char b[32];
  int n = servo::move(b, sizeof(b), id, 1500, 0);
  servoBus.write((const uint8_t *)b, n);
  servoBus.flush();
  delay(20);
  cmdPmod(id, 1);
  releaseAll();
  say("Da dua ID %d ve che do goc 270 (PMOD1) & nha luc.", id);
}

static void cmdJog(int id, float deg) {
  if (fabsf(deg) > 25.0f) return say("An toan: jog trong [-25, +25] deg.");
  JointSlot *s = ensureSlot(id);
  if (!s) return;
  int p0 = readServoPosRetry(id);
  if (p0 < 0) return say("ID %d khong phan hoi.", id);
  abrtRequested = false;
  g_bench.mode = TM_JOG;
  busCmd(id, "PULR");
  s->torque = 1;
  int tgt = constrain(p0 + (int)lroundf(s->dir * deg * PER_DEG), servo::POS_MIN, servo::POS_MAX);
  sendMoves(&s, &tgt, 1, 600);
  serviceDelay(900);
  int p1 = readServoPosRetry(id);
  say("JOG ID %d %+.1f deg: %d -> %d (doc=%d). Neu nguoc chieu URDF: 'dir %d %d'",
      id, deg, p0, tgt, p1, id, -s->dir);
  releaseAll();
}

static void cmdHome() {
  JointSlot *slots[6];
  int start[6], tgt[6];
  int n = getActive(slots, 6);
  abrtRequested = false;
  g_bench.mode = TM_HOME;
  if (!engageGroup(slots, n, start)) return;
  for (int i = 0; i < n; i++) tgt[i] = constrain((int)slots[i]->zero, servo::POS_MIN, servo::POS_MAX);
  sendMoves(slots, tgt, n, 1000);
  serviceDelay(1300);
  for (int i = 0; i < n; i++) {
    int p = readServoPosRetry(slots[i]->id);
    say("  ID %d -> zero %u (doc %d)", slots[i]->id, slots[i]->zero, p);
  }
  releaseAll();
  say("Da dua ve zero va nha luc.");
}

// ---------- Background idle polling ----------
static void backgroundIdleStep(uint32_t msNow) {
  static uint32_t lastPollMs = 0, lastScanMs = 0;
  static int pollIdx = 0, scanId = 0;
  if (g_bench.mode != TM_IDLE) return;

  if (g_bench.count > 0 && msNow - lastPollMs >= 45) {
    lastPollMs = msNow;
    JointSlot &s = g_bench.s[pollIdx++ % g_bench.count];
    if (msNow - s.rtvMs >= 1000) {
      readServoTempVolt(s);
      if (s.torque == 1 && s.tempC >= 70.0f) { releaseAll(); setNote("QUA NHIET -> NHA LUC!"); }
    } else readServoPos(s.id, 12000);
  }
  // Tu dong phat hien servo ID 0..20 khi ranh
  if (g_bench.count < MAX_SLOTS && msNow - lastScanMs >= (g_bench.count ? 350u : 70u)) {
    lastScanMs = msNow;
    int id = scanId;
    scanId = (scanId + 1) % 21;
    if (!findSlot(id)) {
      char q[20];
      servo::cmd(q, sizeof(q), id, "PRAD");
      int p = -1;
      if (servo::parsePos(busQuery(q, 14), id, p)) {
        JointSlot *ns = ensureSlot(id);
        if (ns) {
          ns->pos = (int16_t)p;
          ns->seenMs = millis();
          ns->ok++;
          readServoTempVolt(*ns);
          selectAuto();
        }
      }
    }
  }
}

// ---------- Serial Command Parser ----------
static void printHelp() {
  say("=== TEST 1 BEN CHAN + MPU6500 + ST7789 ===");
  say("  scan [max]          : quet ID servo (mac dinh 0..20)");
  say("  side L | side R     : chon 1 ben 6 servo (L=1..3,7..9 | R=4..6,10..12)");
  say("  side v1 h1 g1 v2 h2 g2 : nhap tay 6 ID cho 1 ben");
  say("  leg FL|FR|RL|RR | leg v h g : chon 1 chan 3 servo");
  say("  check               : test lan luot tung khop (+/-amp deg), xong nha luc");
  say("  gait                : chay dang di trot 50Hz (vai khoa 0, truoc/sau doi pha)");
  say("  tilt                : nghieng MPU6500 -> chan tu bu goc (kiem tra truc & chieu)");
  say("  jog <id> <deg>      : nhich 1 khop [-25..+25] de kiem tra chieu quay");
  say("  goto <id> <deg> [ms]: quay 1 servo toi goc tuyet doi 0..270 (giu luc)");
  say("  checkone <id>       : test +/-amp tren 1 servo | sweepfull <id>: 10..260 deg");
  say("  info <id>           : doc PRAD/PMOD/PVER/PRTV | pmod <id> <1..8>");
  say("  spin <id> <pwm> [ms]: test 360 (500..2500, 1500=dung) | mode270 <id>");
  say("  dir <id> <1|-1>     : dao chieu khop");
  say("  zero | home         : lay pos hien tai lam 0 deg / dua ve 0 deg");
  say("  amp <deg> | freq <Hz>: chinh bien do (5..40) va tan so gait (0.5..3.0)");
  say("  mpu | imucal        : xem so lieu MPU / calib lai gyro (giu yen robot)");
  say("  imumap +x +y +z     : doi truc MPU sang truc robot (g=(0,0,-1), chui mui: gx+)");
  say("  setid <cu> <moi>    : doi ID servo (chi cam 1 servo)");
  say("  page | bridge | release");
}

static void printWebStat() {
  syncWebSnap();
  Serial.printf("@@{\"up\":%lu,\"mode\":%d,\"page\":%d,\"side\":\"%s\",\"volt\":%.2f,\"amp\":%.1f,\"freq\":%.2f,"
                "\"imu\":[%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,[%.2f,%.2f,%.2f],[%.2f,%.2f,%.2f],[%.2f,%.2f,%.2f],[%d,%d,%d]],\"j\":[",
                (unsigned long)millis(), (int)g_bench.mode, (int)g_bench.page, g_bench.sideLabel, g_bench.volt,
                g_bench.ampDeg, g_bench.freqHz, g_bench.imu.ok ? 1 : 0, g_bench.imu.calDone ? 1 : 0, g_bench.imu.hz,
                g_bench.imu.rollDeg, g_bench.imu.pitchDeg, g_bench.imu.kfRollDeg, g_bench.imu.kfPitchDeg,
                g_bench.imu.yawRateDps, g_bench.imu.accelG,
                g_bench.imu.acc[0], g_bench.imu.acc[1], g_bench.imu.acc[2],
                g_bench.imu.gyro[0], g_bench.imu.gyro[1], g_bench.imu.gyro[2],
                g_bench.imu.grav[0], g_bench.imu.grav[1], g_bench.imu.grav[2],
                g_bench.imu.axis[0], g_bench.imu.axis[1], g_bench.imu.axis[2]);
  for (int i = 0; i < g_bench.count; i++) {
    const JointSlot &s = g_bench.s[i];
    Serial.printf("%s[%d,%d,%d,%d,%u,%d,%d,%d,%d,%.1f,%.2f,%lu,%lu]", i ? "," : "",
                  s.id, s.legIdx, s.role, s.dir, s.zero, s.active ? 1 : 0, s.pos, s.target, s.torque,
                  s.tempC, s.volt, (unsigned long)s.ok, (unsigned long)s.fail);
  }
  Serial.println("]}");
}

static void handleCommand(char *line) {
  char *argv[8] = {0};
  int argc = 0;
  for (char *t = strtok(line, " \t\r\n"); t && argc < 8; t = strtok(nullptr, " \t\r\n")) argv[argc++] = t;
  if (!argc) return;
  const char *c = argv[0];

  if (!strcmp(c, "help") || !strcmp(c, "?")) printHelp();
  else if (!strcmp(c, "scan")) cmdScan(argc > 1 ? constrain(atoi(argv[1]), 0, 254) : 20);
  else if (!strcmp(c, "side") && argc == 2) {
    if (!strcasecmp(argv[1], "L")) { int ids[6] = {1, 2, 3, 7, 8, 9}; selectCustom(ids, 6, true, "BEN TRAI"); }
    else if (!strcasecmp(argv[1], "R")) { int ids[6] = {4, 5, 6, 10, 11, 12}; selectCustom(ids, 6, true, "BEN PHAI"); }
    else say("Dung: side L | side R | side v1 h1 g1 v2 h2 g2");
    say("Active: %s", g_bench.sideLabel);
  } else if (!strcmp(c, "side") && argc == 7) {
    int ids[6];
    for (int i = 0; i < 6; i++) ids[i] = atoi(argv[i + 1]);
    selectCustom(ids, 6, true, "1 BEN (6)");
    say("Active 6 servo: %d %d %d | %d %d %d", ids[0], ids[1], ids[2], ids[3], ids[4], ids[5]);
  } else if (!strcmp(c, "leg") && argc == 2) {
    int base = !strcasecmp(argv[1], "FL") ? 1 : !strcasecmp(argv[1], "FR") ? 4 :
               !strcasecmp(argv[1], "RL") ? 7 : !strcasecmp(argv[1], "RR") ? 10 : -1;
    if (base < 0) return say("Dung: leg FL|FR|RL|RR | leg v h g");
    int ids[3] = {base, base + 1, base + 2};
    selectCustom(ids, 3, false, argv[1]);
    say("Active 1 chan %s: %d %d %d", argv[1], ids[0], ids[1], ids[2]);
  } else if (!strcmp(c, "leg") && argc == 4) {
    int ids[3] = {atoi(argv[1]), atoi(argv[2]), atoi(argv[3])};
    selectCustom(ids, 3, false, "1 CHAN (3)");
    say("Active 1 chan: %d %d %d", ids[0], ids[1], ids[2]);
  } else if (!strcmp(c, "check")) cmdCheck();
  else if (!strcmp(c, "gait")) cmdGait();
  else if (!strcmp(c, "tilt")) cmdTilt();
  else if (!strcmp(c, "home")) cmdHome();
  else if (!strcmp(c, "release")) { releaseAll(); say("Da nha luc."); }
  else if (!strcmp(c, "jog") && argc >= 3) cmdJog(atoi(argv[1]), atof(argv[2]));
  else if (!strcmp(c, "goto") && argc >= 3) cmdGoto(atoi(argv[1]), atof(argv[2]), argc >= 4 ? atoi(argv[3]) : 120);
  else if (!strcmp(c, "checkone") && argc >= 2) cmdCheckOne(atoi(argv[1]));
  else if (!strcmp(c, "sweepfull") && argc >= 2) cmdSweepFull(atoi(argv[1]));
  else if (!strcmp(c, "info") && argc >= 2) cmdInfo(atoi(argv[1]));
  else if (!strcmp(c, "pmod") && argc >= 3) cmdPmod(atoi(argv[1]), atoi(argv[2]));
  else if (!strcmp(c, "spin") && argc >= 3) cmdSpin360(atoi(argv[1]), atoi(argv[2]), argc >= 4 ? atoi(argv[3]) : 2000);
  else if (!strcmp(c, "mode270") && argc >= 2) cmdMode270(atoi(argv[1]));
  else if (!strcmp(c, "raw") && argc >= 2) say("raw -> '%s'", busQuery(argv[1], 120));
  else if (!strcmp(c, "dir") && argc >= 3) {
    if (JointSlot *s = ensureSlot(atoi(argv[1]))) {
      s->dir = atoi(argv[2]) < 0 ? -1 : 1;
      say("ID %d dir = %+d", s->id, s->dir);
    }
  } else if (!strcmp(c, "zero")) {
    JointSlot *slots[6];
    int n = getActive(slots, 6);
    for (int i = 0; i < n; i++) {
      int p = readServoPosRetry(slots[i]->id);
      if (p >= 0) slots[i]->zero = (uint16_t)p;
      say("  ID %d zero = %d", slots[i]->id, slots[i]->zero);
    }
    setNote("DA LAY MOC 0!");
  } else if (!strcmp(c, "amp") && argc >= 2) {
    g_bench.ampDeg = constrain(atof(argv[1]), 5.0f, 40.0f);
    say("amp = %.1f deg", g_bench.ampDeg);
  } else if (!strcmp(c, "freq") && argc >= 2) {
    g_bench.freqHz = constrain(atof(argv[1]), 0.5f, 3.0f);
    say("freq = %.2f Hz", g_bench.freqHz);
  } else if (!strcmp(c, "mpu")) {
    say("IMU ok=%d | hz=%d | R=%+.2f deg | P=%+.2f deg | Gz=%+.1f deg/s",
        g_bench.imu.ok, g_bench.imu.hz, g_bench.imu.rollDeg, g_bench.imu.pitchDeg, g_bench.imu.yawRateDps);
    say("  grav=(%+.2f %+.2f %+.2f)  acc=(%+.2f %+.2f %+.2f)  map=(%+d %+d %+d)",
        g_bench.imu.grav[0], g_bench.imu.grav[1], g_bench.imu.grav[2],
        g_bench.imu.acc[0], g_bench.imu.acc[1], g_bench.imu.acc[2],
        g_bench.imu.axis[0], g_bench.imu.axis[1], g_bench.imu.axis[2]);
  } else if (!strcmp(c, "imucal")) {
    say("Giu yen robot ~1.5s...");
    calibrateGyro();
    say(g_bench.imu.calDone ? "Calib gyro XONG." : "Calib gyro THAT BAI.");
  } else if (!strcmp(c, "imumap") && argc == 4) {
    int8_t m[3];
    for (int i = 0; i < 3; i++) {
      const char *p = argv[i + 1];
      int sg = (*p == '-') ? -1 : 1;
      if (*p == '+' || *p == '-') p++;
      if (*p < 'x' || *p > 'z') return say("Vi du: imumap +x +y +z");
      m[i] = (int8_t)(sg * (*p - 'x' + 1));
    }
    memcpy(g_bench.imu.axis, m, 3);
    imuEst = Estimator();
    say("imumap = %+d %+d %+d", m[0], m[1], m[2]);
  } else if (!strcmp(c, "setid") && argc >= 3) {
    int a = atoi(argv[1]), b = atoi(argv[2]);
    if (a < 0 || a > 254 || b < 0 || b > 254) return say("ID 0..254");
    char q[24];
    servo::setId(q, sizeof(q), a, b);
    say("Gui %s -> '%s' (chi cam 1 servo khi doi ID!)", q, busQuery(q, 250));
  } else if (!strcmp(c, "page")) {
    g_bench.page = (Page)((g_bench.page + 1) % PG_COUNT);
  } else if (!strcmp(c, "webstat")) {
    printWebStat();
    return;
  } else if (!strcmp(c, "bridge")) {
    g_bench.mode = TM_BRIDGE;
    say("BRIDGE USB <-> ServoBus (nhan KEY de thoat).");
  } else {
    say("Khong hieu '%s'. Go 'help' de xem lenh.", c);
  }
}

static void pollButtons() {
  static bool stopWas = false, keyStable = false, keyRaw = false, longDone = false;
  static uint32_t changedMs = 0, pressedMs = 0;
  uint32_t ms = millis();

  bool stopNow = digitalRead(BTN_STOP) == LOW;
  if (stopNow && !stopWas) releaseAll();
  stopWas = stopNow;

  bool keyNow = digitalRead(BTN_KEY) == LOW;
  if (keyNow != keyRaw) { keyRaw = keyNow; changedMs = ms; }
  if (keyNow != keyStable && ms - changedMs > 30) {
    keyStable = keyNow;
    if (keyStable) {
      pressedMs = ms;
      longDone = false;
      if (g_bench.mode != TM_IDLE) {
        releaseAll();
        longDone = true;
      }
    } else if (!longDone) {
      g_bench.page = (Page)((g_bench.page + 1) % PG_COUNT);
    }
  }
  if (keyStable && !longDone && g_bench.mode == TM_IDLE && ms - pressedMs > 1200) {
    longDone = true;
    cmdCheck();
  }
}

void setup() {
  Serial.begin(115200);
  cacheOn();   // Bat buoc sau Serial.begin(), xem clock.cpp
  pinMode(BTN_KEY, INPUT_PULLUP);
  pinMode(BTN_STOP, INPUT_PULLUP);

  servoBus.begin(115200);
  releaseAll();

  screenBegin();
  screenBootMsg("TEST 1 BEN CHAN", "GIU YEN: CALIB MPU...");
  delay(350);

  g_bench.imu.ok = imuBegin();
  if (g_bench.imu.ok) calibrateGyro();
  else setNote("KHONG THAY MPU6500");

  cmdScan(14);
  syncWebSnap();
  g_web.size = sizeof(WebSnap);
  g_web.magic = WEB_MAGIC;
  g_mbox.magic = MBOX_MAGIC;
  IWatchdog.begin(2000000);   // 2s watchdog: treo -> reset -> nha luc
}

void loop() {
  IWatchdog.reload();
  g_bench.upSec = millis() / 1000;

  static bool greeted = false;
  if (!greeted && Serial) {
    delay(150);
    printHelp();
    greeted = true;
  }

  pollImu();
  pollButtons();

  if (g_bench.mode == TM_BRIDGE) {
    while (Serial.available()) servoBus.write(Serial.read());
    while (servoBus.available()) Serial.write(servoBus.read());
    syncWebSnap();
    screenStep();
    return;
  }

  backgroundIdleStep(millis());
  syncWebSnap();
  screenStep();

  static char line[96];
  static size_t n = 0;
  while (consoleAvail()) {
    char ch = consoleRead();
    if (ch == '\n' || ch == '\r') {
      line[n] = 0;
      if (n) {
        if (strcmp(line, "webstat") == 0) {
          handleCommand(line);
        } else {
          setWebBusy(line);
          handleCommand(line);
          setWebBusy("");
          syncWebSnap();
          say(">");
        }
      }
      n = 0;
    } else if (n < sizeof(line) - 1) {
      line[n++] = ch;
    }
  }
}
