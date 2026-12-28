// Firmware robot cho: 50 Hz doc IMU + servo -> mang PPO -> servo, man ST7789, nut va lenh USB.
// An toan: bat nguon la nha luc; chi chuyen dong khi nguoi dung yeu cau.
#include <Arduino.h>
#include <SPI.h>
#include <EEPROM.h>
#include <IWatchdog.h>
#include <utility/stm32_eeprom.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7789.h>
#include <stdarg.h>
#include "robot.h"
#include "calib.h"
#include "servo_zl.h"
#include "bus.h"
#include "imu.h"
#include "telemetry.h"
#include "demo.h"
#include "ui.h"
#include "monitor.h"

static_assert(TFT_CS <= 127 && TFT_DC <= 127 && TFT_RST <= 127,
              "TFT_CS/DC/RST phai la chan khong co analog, vi du PB12..PB15");
static Adafruit_ST7789 tft(&SPI, TFT_CS, TFT_DC, TFT_RST);
static GFXcanvas16 *canvas;

static Robot robot;
static Calib cal;
static Telemetry tel;
static UiState ui;
static Style style = STYLE_CARDS;
// UART2 (PA2 TX / PA3 RX) ket noi khong day qua ESP32 Wi-Fi Bridge (muc 3.3 V)
static Uart wifiBus(WIFI_RX, WIFI_TX);
static bool replyToWifi = false;

static const uint32_t TICK_US = 20000;
static uint32_t nextTickUs = 0, inferUs = 0, noteUntil = 0;
static bool imuOk = false, demoMode = false, bridge = false;
static float gyroBias[3] = {0, 0, 0};

extern "C" { volatile Monitor g_mon; }
static bool loadSim = false, snapRequest = false;
static uint32_t snapSince = 0;
// gia tri dinh trong cua so 1 giay
static struct { uint32_t tickMin = 0xFFFFFFFF, tickMax, work, loop, chunk, frames; } win;
static inline void peak(uint32_t &m, uint32_t v) { if (v > m) m = v; }
static int policyIndex = 0, overruns = 0, hz = 0;
void cacheOn();   // clock.cpp

// ---------- thong bao ----------
static void say(const char *fmt, ...) {
  char b[192];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof(b), fmt, ap);
  va_end(ap);
  Serial.println(b);
  if (replyToWifi) {
    wifiBus.print("@R ");
    wifiBus.println(b);
  }
}

static void sendTelemetryJson(Stream &out, const char *prefix) {
  static const char *const ST_STR[] = {"IDLE", "RAMP", "HOLD", "RUN", "FAULT", "HIND"};
  const float *g = robot.grav;
  float roll = atan2f(-g[1], -g[2]) * 57.2958f;
  float pitch = atan2f(-g[0], sqrtf(g[1] * g[1] + g[2] * g[2])) * 57.2958f;
  int seen = 0;
  for (int j = 0; j < 12; j++) seen += (robot.joint[j].seen && !robot.joint[j].lost) ? 1 : 0;
  char buf[512];
  int n = snprintf(buf, sizeof(buf),
      "%s{\"st\":\"%s\",\"v\":%.2f,\"p\":%.1f,\"r\":%.1f,\"hz\":%d,\"sv\":%d,\"imu\":%d,\"vmc\":%d,\"slp\":%d,\"rec\":%d,\"rg\":%u,\"z0\":%d,\"c\":[",
      prefix, robot.state < 6 ? ST_STR[robot.state] : "?", robot.volt, pitch, roll, hz, seen,
      imuOk ? 1 : 0, robot.vmcEnable ? 1 : 0, robot.slopeEnable ? 1 : 0, robot.autoRecover ? 1 : 0,
      cal.rangeDeg, cal.zeroed);
  for (int j = 0; j < 12; j++) n += snprintf(buf + n, sizeof(buf) - n, "%s%d", j ? "," : "", lastCounts[j]);
  n += snprintf(buf + n, sizeof(buf) - n, "],\"z\":[");
  for (int j = 0; j < 12; j++) n += snprintf(buf + n, sizeof(buf) - n, "%s%u", j ? "," : "", cal.zero[j]);
  n += snprintf(buf + n, sizeof(buf) - n, "],\"sg\":[");
  for (int j = 0; j < 12; j++) n += snprintf(buf + n, sizeof(buf) - n, "%s%d", j ? "," : "", (int)cal.sign[j]);
  n += snprintf(buf + n, sizeof(buf) - n, "],\"id\":[");
  for (int j = 0; j < 12; j++) n += snprintf(buf + n, sizeof(buf) - n, "%s%u", j ? "," : "", (unsigned)cal.id[j]);
  n += snprintf(buf + n, sizeof(buf) - n, "],\"q\":[");
  for (int j = 0; j < 12; j++) n += snprintf(buf + n, sizeof(buf) - n, "%s%.1f", j ? "," : "", robot.q(j) * 57.2958f);
  n += snprintf(buf + n, sizeof(buf) - n, "],\"msg\":\"%s\"}\n", robot.state == ST_FAULT ? robot.reason : tel.note);
  out.write((const uint8_t *)buf, n);
}
static void note(const char *msg, uint32_t ms = 3000) {
  snprintf(tel.note, sizeof(tel.note), "%s", msg);
  noteUntil = millis() + ms;
  say("%s", msg);
}

// ---------- hieu chinh ----------
static void loadCalib() {
  EEPROM.get(16, cal);
  if (cal.magic != CALIB_MAGIC) calibDefault(cal);
}
static void saveCalib() {
  // EEPROM.put xoa lai ca sector cho tung byte; ghi qua bo dem thi chi xoa mot lan
  eeprom_buffer_fill();
  const uint8_t *p = (const uint8_t *)&cal;
  for (size_t i = 0; i < sizeof(cal); i++) eeprom_buffered_write_byte(16 + i, p[i]);
  IWatchdog.reload();
  eeprom_buffer_flush();
  say("da luu");
}

// ---------- IMU ----------
static void calibrateGyro() {
  float sum[3] = {0}, sq[3] = {0}, g[3], a[3];
  int n = 0, fail = 0;
  for (int i = 0; i < 400 && fail < 10; i++) {   // moi lan doc loi mat toi 100 ms: khong doi het 400 lan
    IWatchdog.reload();
    if (imuRead(g, a)) {
      for (int k = 0; k < 3; k++) { sum[k] += g[k]; sq[k] += g[k] * g[k]; }
      n++;
      fail = 0;
    } else if (++fail == 5) {
      imuBegin();                                 // giai phong bus va cau hinh lai
    }
    delay(4);
  }
  if (n < 300) { note("GYRO: loi doc IMU"); return; }
  for (int k = 0; k < 3; k++) {
    float mean = sum[k] / n;
    if (sq[k] / n - mean * mean > 0.0016f) { note("GYRO: GIU YEN, go gyro"); return; }   // > 2 do/s
    gyroBias[k] = mean;
  }
}
static void readImu() {
  static uint32_t lastUs = 0;
  uint32_t now = micros();
  if (now - lastUs < 5000) return;                       // 200 Hz
  float dt = lastUs ? (now - lastUs) * 1e-6f : 0.005f;
  lastUs = now;
  float g[3], a[3], gb[3], ab[3];
  uint32_t t0 = micros();
  if (!imuRead(g, a)) return;
  g_mon.imuReadUs = micros() - t0;
  for (int k = 0; k < 3; k++) g[k] -= gyroBias[k];
  imuRemap(cal, g, gb);
  imuRemap(cal, a, ab);
  robot.imu(gb, ab, dt < 0.05f ? dt : 0.05f, millis());
}

// ---------- lenh nguoi dung ----------
static void nextStyle() {
  style = (Style)((style + 1) % STYLE_COUNT);
  if (!robot.torqueOn()) EEPROM.update(0, style);   // khong ghi flash khi dang co luc
}
static void report(const char *what, const char *why) {
  if (why) note(why);
  else { say("%s: ok", what); tel.note[0] = 0; }
}
static void doStand() {
  if (!cal.zeroed) return note("CHUA ZERO SERVO");
  report("stand", robot.stand(millis()));
}
static void doRun() { report("run", robot.run(millis())); }
static void sayStandSlope() {        // do doc san do luc dung yen 4 chan (slope.h)
  const slope::Estimator &e = robot.slopeEstimate();
  if (!e.ready()) return say("bu doc san: %s | chua do du luc dung yen 4 chan (0.6 s)", robot.slopeEnable ? "bat" : "tat");
  float up = e.rise() * 57.2958f, side = e.side() * 57.2958f;
  say("bu doc san: %s | san luc dung yen: truoc cao %+.1f do, trai cao %+.1f do | dang bu %+.1f do%s",
      robot.slopeEnable ? "bat" : "tat", up, side, robot.slopeUsed() * 57.2958f,
      fabsf(up) > 4 || fabsf(side) > 4 ? "  !! doc qua 4 do: dung 2 chan de nga" : "");
}
static void doStandHind() {
  const char *why = robot.standHind(millis());
  report("stand2", why);
  if (!why) sayStandSlope();
}
static void doSitHind() { report("sit2", robot.sitHind()); }
static void doStop() {
  robot.stop();
  tel.note[0] = 0;
  busRelease(cal);                   // cat luc ngay, khong doi nhip
}

static const char *const JOINT_NAME[3] = {"vai", "hong", "goi"};
static const char *const LEG_NAME[4] = {"FL", "FR", "RL", "RR"};
static bool jointArg(const char *s, int &j) {
  char *end;
  long v = strtol(s, &end, 10);
  if (end == s || v < 0 || v > 11) { say("khop 0..11 (FL,FR,RL,RR x vai,hong,goi)"); return false; }
  j = (int)v;
  return true;
}
static bool needIdle() {
  if (robot.state == ST_IDLE) return true;
  say("chi dung khi IDLE (go 'stop')");
  return false;
}

static void help() {
  say("chay   : stand | run | stop | v vx vy wz | jump | policy walk|biped");
  say("2 chan : stand2 (sau khi stand, can de chan sau) | sit2 (tu dung buoc, ha nguoi, chan truoc do) | slope 1|0 (bu doc san)");
  say("nga    : autorec 1|0 (1: tu dung day bang mang 4 chan, 0: nha luc + FAULT) | stand khi dang chay: ve tu the dung");
  say("dung   : vmc 1|0 (1: dung yen 4 chan thi giu than phang roll/pitch, ke ca tren doc / khi bi day)");
  say("di     : wide 1|0 (dang vai 0.15 rad, kho lat ngang hon) | kick 1|0 (go ket chan khi bat dau di tren doc)");
  say("xem    : status | imu | show | bench | ui");
  say("servo  : scan | setid CU MOI | raw <lenh> | bridge | setbaud N | baud N | release");
  say("chinh  : map KHOP ID | dir KHOP 1|-1 | jog KHOP DO | goto KHOP DO | home0 | mount90 | mid1500 | zero [KHOP] | setzero KHOP COUNTS | range 270 | imumap +x +y +z | save | json");
}

// so servo (theo bang ID) tra loi o toc do hien tai
static int answering() {
  int ok = 0;
  for (int j = 0; j < 12; j++) {
    char q[16], reply[64];
    int pos;
    servo::cmd(q, sizeof(q), cal.id[j], "PRAD");
    IWatchdog.reload();
    if (busQuery(q, reply, sizeof(reply), 20) && servo::parsePos(reply, cal.id[j], pos)) ok++;
  }
  return ok;
}

// Doi toc do ca 12 servo roi doi STM32. Khong ai tra loi o toc do moi thi quay ve toc do cu.
static void setBaud(long baud) {
  int code = servo::baudCode(baud);
  if (!code) return say("chi co 9600 19200 38400 57600 115200 128000 256000 1000000");
  long old = cal.baud;
  int before = answering();
  if (!before) return say("chua servo nao tra loi o %ld; kiem tra day va 'baud' truoc", old);
  for (int j = 0; j < 12; j++) {
    char q[16], reply[64];
    snprintf(q, sizeof(q), "#%03dPBD%d!", cal.id[j], code);
    IWatchdog.reload();
    busQuery(q, reply, sizeof(reply), 100);
  }
  busBegin(baud);
  delay(200);
  int after = answering();
  if (after) {
    cal.baud = baud;
    say("%d/%d servo tra loi o %ld. Go 'save' de luu.", after, before, baud);
    if (after < before) say("thieu servo: thu cat nguon servo roi 'scan', hoac 'baud %ld' de tim con con lai", old);
  } else {
    busBegin(old);
    say("khong servo nao tra loi o %ld, STM32 ve %ld. Thu cat nguon servo roi 'baud %ld' + 'scan'.", baud, old, baud);
  }
}

static void command(char *line) {
  char *argv[5] = {0};
  int argc = 0;
  if (strncmp(line, "raw ", 4) == 0) {
    if (!needIdle()) return;
    char reply[96];
    busQuery(line + 4, reply, sizeof(reply), 100);
    say("-> %s", reply);
    return;
  }
  for (char *t = strtok(line, " \r\n"); t && argc < 5; t = strtok(nullptr, " \r\n")) argv[argc++] = t;
  if (!argc) return;
  const char *c = argv[0];
  auto is = [&](const char *name, int need) { return strcmp(c, name) == 0 && argc > need; };

  if (is("help", 0)) help();
  else if (is("stand", 0)) doStand();
  else if (is("run", 0)) doRun();
  else if (is("stop", 0)) doStop();
  else if (is("stand2", 0)) doStandHind();
  else if (is("sit2", 0)) doSitHind();
  else if (is("v", 3)) robot.command(atof(argv[1]), atof(argv[2]), atof(argv[3]), millis());
  else if (is("autorec", 1)) {
    robot.autoRecover = atoi(argv[1]) != 0;
    say("nga -> %s", !robot.autoRecover ? "nha luc + FAULT"
                     : robot.rescue ? "tu dung day" : "nha luc + FAULT (khong co mang 4 chan biet tu dung day)");
  }
  else if (is("vmc", 1)) {
    robot.vmcEnable = atoi(argv[1]) != 0;
    say("dung yen 4 chan: %s", robot.vmcEnable ? "VMC giu than phang" : "chi dung mang");
  }
  else if (is("wide", 1)) {
    robot.wideEnable = atoi(argv[1]) != 0;
    say("dang vai khi di / dung 4 chan: %s", robot.wideEnable ? "bat" : "tat");
  }
  else if (is("kick", 1)) {
    robot.kickEnable = atoi(argv[1]) != 0;
    say("go ket chan: %s", robot.kickEnable ? "bat" : "tat");
  }
  else if (is("slope", 1)) {
    robot.slopeEnable = atoi(argv[1]) != 0;
    say("bu doc san khi dung 2 chan: %s", robot.slopeEnable ? "bat" : "tat");
  }
  else if (is("jump", 0)) {
    if (robot.policy && robot.policy->task == TASK_JUMP) robot.jump(millis());
    else say("mang hien tai khong biet nhay");
  } else if (is("policy", 1)) {
    for (int i = 0; i < N_POLICIES; i++)
      if (!strcmp(POLICIES[i]->name, argv[1])) {
        if (!needIdle()) return;
        robot.usePolicy(POLICIES[i]);
        policyIndex = i;
        say("dung mang %s", argv[1]);
        return;
      }
    say("khong co mang %s", argv[1]);
  } else if (is("ui", 0)) {
    nextStyle();
  } else if (is("status", 0)) {
    say("state %d  %s | mang %s | volt %.2f | hz %d | infer %lu us | doc %d servo/nhip | timeout %lu",
        robot.state, robot.reason, robot.policy ? robot.policy->name : "(chua co)", robot.volt, hz,
        (unsigned long)inferUs, busStats.readsLastTick, (unsigned long)busStats.timeouts);
    say("nga: %u lan (gan nhat: %s) | tu dung day: %s", (unsigned)robot.falls, robot.falls ? robot.fallWhy : "-",
        robot.autoRecover && robot.rescue ? robot.rescue->name : "tat");
    const float *dz = robot.vmcDz();
    say("VMC: %s%s | chan FL FR RL RR %+.0f %+.0f %+.0f %+.0f mm", robot.vmcEnable ? "bat" : "tat",
        robot.vmcActive() ? " (dang giu)" : "", dz[0] * 1000, dz[1] * 1000, dz[2] * 1000, dz[3] * 1000);
    say("dang vai: %s, dang %.2f rad | go ket chan: %s, %u lan", robot.wideEnable ? "bat" : "tat", robot.wideNow(),
        robot.kickEnable ? "bat" : "tat", (unsigned)robot.kicks());
    if (robot.walkLevelOn()) say("giu roll khi di: chan trai rut / phai dai %+.0f mm", robot.walkLevelD() * 1000);
    if (robot.state == ST_HOLD || robot.state == ST_HIND) sayStandSlope();
    for (int j = 0; j < 12; j++)
      say("  %2d %s-%-4s id %2d  so %4d  goc %+7.1f  %s", j, LEG_NAME[j / 3], JOINT_NAME[j % 3], cal.id[j], lastCounts[j],
          robot.q(j) * 57.2958f, robot.joint[j].lost ? "MAT" : "");
  } else if (is("imu", 0)) {
    say("g = %+.2f %+.2f %+.2f   (dung thang phai la 0 0 -1; chui mui: x tang; nghieng phai: y giam)",
        robot.grav[0], robot.grav[1], robot.grav[2]);
    say("gyro = %+.2f %+.2f %+.2f rad/s", robot.gyro[0], robot.gyro[1], robot.gyro[2]);
  } else if (is("show", 0)) {
    say("baud %lu  range %u  zeroed %d  imumap %+d %+d %+d", (unsigned long)cal.baud, cal.rangeDeg, cal.zeroed,
        cal.imuAxis[0], cal.imuAxis[1], cal.imuAxis[2]);
    for (int j = 0; j < 12; j++) say("  %2d id %2d dir %+d zero %u", j, cal.id[j], cal.sign[j], cal.zero[j]);
  } else if (is("bench", 0)) {
    say("mang: %lu us / 20000 | mot lan doc servo: %lu us | doc %d servo/nhip | bo khung lenh %lu | tre nhip %d",
        (unsigned long)inferUs, (unsigned long)busStats.lastReadUs, busStats.readsLastTick,
        (unsigned long)busStats.skipped, overruns);
    if (robot.state == ST_IDLE)      // tu kiem tra mat vai chuc ms, khong lam khi dang co luc
      for (int i = 0; i < N_POLICIES; i++) say("tu kiem tra %s: %.4f", POLICIES[i]->name, policySelfTest(*POLICIES[i]));
  } else if (is("release", 0)) doStop();
  else if (is("scan", 0)) {
    if (!needIdle()) return;
    int found = 0;
    for (int id = 0; id <= 30; id++) {
      char q[16], reply[64];
      servo::cmd(q, sizeof(q), id, "PRAD");
      int pos;
      IWatchdog.reload();
      if (busQuery(q, reply, sizeof(reply), 15) && servo::parsePos(reply, id, pos)) { say("  id %d: %s", id, reply); found++; }
    }
    say("tim thay %d servo", found);
  } else if (is("setid", 2)) {
    if (!needIdle()) return;
    int a = atoi(argv[1]), b = atoi(argv[2]);
    if (a < 0 || a > 254 || b < 0 || b > 254) return say("id 0..254");
    char q[24], reply[64];
    servo::setId(q, sizeof(q), a, b);
    busQuery(q, reply, sizeof(reply), 300);
    say("gui %s -> '%s'. CHI CAM MOT SERVO khi doi id; go 'scan' de kiem tra.", q, reply);
  } else if (is("bridge", 0)) {
    if (!needIdle()) return;
    bridge = true;
    say("CAU NOI USB <-> bus servo. Nhan KEY hoac rut dien de thoat.");
  } else if (is("setbaud", 1)) {
    if (needIdle()) setBaud(atol(argv[1]));
  } else if (is("baud", 1)) {
    if (!needIdle()) return;
    long b = atol(argv[1]);
    if (b < 9600 || b > 2000000) return say("baud 9600..2000000");
    cal.baud = b;
    busBegin(cal.baud);
    say("STM32 dung %ld. Servo phai duoc doi cung toc do (bang app/lenh cua hang). 'save' de luu.", b);
  } else if (is("map", 2)) {
    int j;
    if (needIdle() && jointArg(argv[1], j)) { cal.id[j] = atoi(argv[2]); lastCounts[j] = -1; robot.joint[j].seen = false; }
  } else if (is("dir", 2)) {
    int j;
    if (needIdle() && jointArg(argv[1], j)) cal.sign[j] = atoi(argv[2]) < 0 ? -1 : 1;
  } else if (is("range", 1)) {
    int r = atoi(argv[1]);
    if (needIdle() && r >= 90 && r <= 360) cal.rangeDeg = r;
  } else if (is("jog", 2)) {
    int j;
    if (!needIdle() || !jointArg(argv[1], j)) return;
    float deg = atof(argv[2]);
    if (lastCounts[j] < 0 || fabsf(deg) > 15) return say("chua doc duoc servo, hoac goc > 15 do");
    char buf[48];
    int n = servo::cmd(buf, sizeof(buf), cal.id[j], "PULR");
    n += servo::move(buf + n, sizeof(buf) - n, cal.id[j],
                     lastCounts[j] + (int)(cal.sign[j] * deg / 57.2958f * countsPerRad(cal)), 800);
    busSend(buf, n);
    say("%s-%s %+.0f do. DUNG CHIEU neu ban chan di %s. Sai thi: dir %d %d", LEG_NAME[j / 3], JOINT_NAME[j % 3], deg,
        (deg > 0) == (j % 3 == 0) ? (j % 3 == 0 ? "sang TRAI robot" : "ra TRUOC")
                                  : (j % 3 == 0 ? "sang PHAI robot" : "ra SAU"),
        j, -cal.sign[j]);
    say("go 'release' de nha luc");
  } else if (is("goto", 2)) {
    int j;
    if (!needIdle() || !jointArg(argv[1], j)) return;
    float deg = atof(argv[2]);
    float rad = vmc::clampf(deg * 0.0174532925f, cfg::JOINT_LO[j % 3], cfg::JOINT_HI[j % 3]);
    int cnt = vmc::clampf((float)toCounts(cal, j, rad), (float)servo::POS_MIN, (float)servo::POS_MAX);
    char buf[48];
    int n = servo::cmd(buf, sizeof(buf), cal.id[j], "PULR");
    n += servo::move(buf + n, sizeof(buf) - n, cal.id[j], cnt, 600);
    busSend(buf, n);
    say("khop %d (%s-%s) -> %+.1f do (xung %d)", j, LEG_NAME[j / 3], JOINT_NAME[j % 3], rad * 57.2958f, cnt);
  } else if (is("home0", 0) || is("mount90", 0) || is("mid1500", 0)) {
    if (!needIdle()) return;
    static const float M90[3] = {0.0f, -44.34f * 0.0174532925f, -2.48f * 0.0174532925f};
    busSendAll(cal, "PULR");
    char buf[280];
    int n = 0;
    for (int j = 0; j < 12; j++) {
      int cnt = !strcmp(c, "mid1500") ? 1500 : toCounts(cal, j, !strcmp(c, "mount90") ? M90[j % 3] : 0.0f);
      cnt = (int)vmc::clampf((float)cnt, (float)servo::POS_MIN, (float)servo::POS_MAX);
      n += servo::move(buf + n, sizeof(buf) - n, cal.id[j], cnt, 1000);
    }
    busSend(buf, n);
    say(!strcmp(c, "mount90") ? "da dua 12 khop ve goc lap 90 do (vai 0, hong -44.34, goi -2.48)"
        : !strcmp(c, "mid1500") ? "da dua 12 servo ve tam co khi xung 1500"
        : "da dua 12 khop ve goc 0 dung chuan");
  } else if (is("zero", 1)) {
    int j;
    if (!needIdle() || !jointArg(argv[1], j)) return;
    if (lastCounts[j] < 0 || robot.joint[j].lost) return say("khop %d chua doc duoc", j);
    cal.zero[j] = (uint16_t)lastCounts[j];
    cal.zeroed = 1;
    say("da lay moc 0 khop %d = %u. 'save' de luu.", j, cal.zero[j]);
  } else if (is("zero", 0)) {
    if (!needIdle()) return;
    for (int j = 0; j < 12; j++)
      if (lastCounts[j] < 0 || robot.joint[j].lost) return say("khop %d chua doc duoc", j);
    for (int j = 0; j < 12; j++) cal.zero[j] = lastCounts[j];
    cal.zeroed = 1;
    say("da lay moc 0 cho 12 khop. 'save' de luu.");
  } else if (is("json", 0)) {
    sendTelemetryJson(replyToWifi ? (Stream &)wifiBus : (Stream &)Serial, replyToWifi ? "@T" : "");
  } else if (is("setzero", 2)) {          // dat tay moc 0 cua 1 khop (so xung 500..2500, tu firmware/leg_calib)
    int j;
    int counts = atoi(argv[2]);
    if (!needIdle() || !jointArg(argv[1], j)) return;
    if (counts < servo::POS_MIN || counts > servo::POS_MAX) return say("COUNTS %d..%d", servo::POS_MIN, servo::POS_MAX);
    cal.zero[j] = (uint16_t)counts;
    cal.zeroed = 1;
    say("khop %d (%s-%s) zero = %d. 'save' de luu.", j, LEG_NAME[j / 3], JOINT_NAME[j % 3], counts);
  } else if (is("imumap", 3)) {
    int8_t m[3];
    for (int i = 0; i < 3; i++) {
      const char *s = argv[i + 1];
      int sg = *s == '-' ? -1 : 1;
      if (*s == '+' || *s == '-') s++;
      if (*s < 'x' || *s > 'z') return say("vd: imumap +x +y +z");
      m[i] = sg * (*s - 'x' + 1);
    }
    memcpy(cal.imuAxis, m, sizeof(m));
  } else if (is("save", 0)) {
    if (needIdle()) saveCalib();
  } else if (is("demo", 0)) {
    if (!needIdle()) return;
    demoMode = !demoMode;
    tel = Telemetry();
  } else say("? '%s' (go help)", c);
}

static void pollUsb() {
  if (bridge) {
    while (Serial.available()) servoBus.write(Serial.read());
    while (servoBus.available()) Serial.write(servoBus.read());
    return;
  }
  static char line[96];
  static size_t n = 0;
  replyToWifi = false;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') {
      line[n] = 0;
      if (n) command(line);
      n = 0;
    } else if (n < sizeof(line) - 1) {
      line[n++] = ch;
    }
  }
}

// Doc lenh tu ESP32 Wi-Fi (USART2 PA2/PA3) va day telemetry JSON 10 Hz len ESP32
static void pollWifi() {
  static char wline[96];
  static size_t wn = 0;
  replyToWifi = true;
  while (wifiBus.available()) {
    char ch = wifiBus.read();
    if (ch == '\n' || ch == '\r') {
      wline[wn] = 0;
      if (wn) command(wline);
      wn = 0;
    } else if (wn < sizeof(wline) - 1) {
      wline[wn++] = ch;
    }
  }
  replyToWifi = false;
  static uint32_t lastPushMs = 0;
  uint32_t ms = millis();
  if (ms - lastPushMs >= 100) {
    lastPushMs = ms;
    sendTelemetryJson(wifiBus, "@T");
  }
}

// ---------- nut ----------
static void pollButtons() {
  // PB12: vua nhan la nha luc (ke ca servo dang jog), giu thi khong cho bat lai
  static bool stopWas = false;
  bool stopNow = digitalRead(BTN_STOP) == LOW;
  if (stopNow && (!stopWas || robot.torqueOn())) doStop();
  stopWas = stopNow;

  static bool stable = false, raw = false, longDone = false;
  static uint32_t changed = 0, pressed = 0;
  bool now = digitalRead(BTN_KEY) == LOW;
  uint32_t ms = millis();
  if (now != raw) { raw = now; changed = ms; }
  if (raw != stable && ms - changed > 30) {
    stable = raw;
    if (stable) { pressed = ms; longDone = false; }
    else if (!longDone) {
      if (bridge) { bridge = false; say("thoat cau noi"); }
      else nextStyle();
    }
  }
  if (stable && !longDone && ms - pressed > 1200 && !bridge) {
    longDone = true;
    if (robot.state == ST_IDLE) doStand();
    else if (robot.state == ST_HOLD) doRun();
    else if (robot.state == ST_HIND) doSitHind();   // ngoi xuong, khong cat luc (cat la nga)
    else doStop();                 // dang chay / dang dung day / dang loi
  }
}

// ---------- man hinh ----------
static void fillTelemetry() {
  uint32_t ms = millis();
  if (noteUntil && ms > noteUntil) { noteUntil = 0; tel.note[0] = 0; }
  static uint16_t fallsSeen = 0;
  if (robot.falls != fallsSeen) {               // nga -> da tu chuyen sang mang 4 chan tu dung day (khong nha luc)
    fallsSeen = robot.falls;
    char m[32];
    snprintf(m, sizeof(m), "%s>TU DUNG DAY", robot.fallWhy);
    note(m, 4000);
    say("nga lan %u: tu dung day bang mang %s. Gui lenh 0 (x) roi moi lai tiep; 'stand' de ve tu the dung",
        (unsigned)robot.falls, robot.policy ? robot.policy->name : "?");
  }
  static bool vmcSeen = false;
  if (robot.vmcActive() != vmcSeen) {           // dung yen -> VMC giu than phang; co lenh / bi xo -> mang
    vmcSeen = robot.vmcActive();
    if (vmcSeen) note("VMC GIU THANG", 1500);
    say("%s", vmcSeen ? "dung yen: VMC giu than phang" : "VMC -> mang di bo");
  }
  if (robot.state == ST_FAULT) snprintf(tel.note, sizeof(tel.note), "%s", robot.reason);
  Mode m = M_IDLE;
  if (robot.state == ST_RAMP || robot.state == ST_HOLD) m = M_STAND;
  else if (robot.state == ST_HIND) m = M_BIPED;
  else if (robot.state == ST_FAULT) m = M_FAULT;
  else if (robot.state == ST_RUN) {
    if (robot.policy->task == TASK_BIPED) m = M_BIPED;
    else if (robot.jumping(ms)) m = M_JUMP;
    else if (robot.policy->recover && robot.grav[2] > -0.5f) m = M_RECOVER;
    else m = M_WALK;
  }
  tel.mode = m;
  tel.volt = robot.volt;
  const float *g = robot.grav;
  tel.roll = atan2f(-g[1], -g[2]) * 57.2958f;
  tel.pitch = atan2f(-g[0], sqrtf(g[1] * g[1] + g[2] * g[2])) * 57.2958f;
  tel.yawRate = robot.gyro[2] * 57.2958f;
  tel.vx = robot.cmd[0];
  tel.vy = robot.cmd[1];
  tel.wz = robot.cmd[2];
  tel.hz = hz;
  tel.imu = imuOk;
  bool bus = true;
  for (int j = 0; j < 12; j++) {
    const Joint &s = robot.joint[j];
    Servo &o = tel.servo[j];
    o.angle = robot.q(j) * 57.2958f;
    o.temp = s.temp;
    o.load = -1;                              // servo khong bao tai
    o.state = s.lost ? SV_LOST : s.seen ? SV_OK : SV_UNKNOWN;
    bus &= s.seen && !s.lost;
  }
  tel.bus = bus;
  tel.ppo = robot.policy != nullptr;
  tel.upSec = ms / 1000;
}

// Ve vao canvas roi day tung dai 8 dong, xen giua cac nhip dieu khien.
static void display() {
  static int row = TFT_H;
  static uint32_t lastFrame = 0, pageSince = 0, frameAcc = 0;
  if (g_mon.snapState == 1) {                   // web dang doc canvas: giu nguyen
    if (millis() - snapSince > 3000) g_mon.snapState = 0;
    return;
  }
  if (row < TFT_H) {
    uint32_t c0 = micros();
    uint8_t *p = (uint8_t *)canvas->getBuffer() + (size_t)row * TFT_W * 2;
    int h = TFT_H - row < 8 ? TFT_H - row : 8;
    tft.startWrite();
    tft.setAddrWindow(0, row, TFT_W, h);
    SPI.transfer(p, (size_t)TFT_W * h * 2);
    tft.endWrite();
    row += h;
    uint32_t d = micros() - c0;
    frameAcc += d;
    peak(win.chunk, d);
    if (row >= TFT_H) { g_mon.frameUs = frameAcc; win.frames++; }
    return;
  }
  uint32_t ms = millis();
  if (ms - lastFrame < 200 && !snapRequest) return;
  lastFrame = ms;
  if (demoMode) demoStep(tel, ms / 1000.0f);
  else fillTelemetry();
  static Mode lastMode = M_BOOT;
  if (tel.mode != lastMode) { lastMode = tel.mode; uiAddLog(ui, tel, MODE_NAME[tel.mode]); }
  uiAddSample(ui, tel);
  if (ms - pageSince > 4000) { pageSince = ms; ui.page = (ui.page + 1) % PAGE_COUNT; }
  ui.demo = demoMode;
  ui.ms = ms;
  uint32_t r0 = micros();
  uiDraw(*canvas, tel, ui, style);
  g_mon.renderUs = micros() - r0;
  if (snapRequest) {                            // giu khung nay cho web doc, chua day ra man
    snapRequest = false;
    snapSince = ms;
    g_mon.snapState = 1;
    return;
  }
  canvas->byteSwap();
  frameAcc = 0;
  row = 0;
}

// ---------- nhip dieu khien ----------
static void controlTick() {
  static uint32_t count = 0, secStart = 0;
  uint32_t ms = millis();
  uint32_t t0 = micros();
  static uint32_t lastT0 = 0;
  if (lastT0) {
    uint32_t dt = t0 - lastT0;
    if (dt < win.tickMin) win.tickMin = dt;
    peak(win.tickMax, dt);
  }
  lastT0 = t0;
  robot.tick(ms);
  if (robot.state == ST_RUN) inferUs = micros() - t0;
  else if (loadSim && N_POLICIES) {             // tai gia lap: chay mang nhu luc dang di, KHONG gui lenh
    float act[12];
    uint32_t i0 = micros();
    policyRun(*POLICIES[0], POLICIES[0]->testIn, act);
    inferUs = micros() - i0;
  }
  busTick(robot, cal, t0);
  peak(win.work, micros() - t0);

  count++;
  if (ms - secStart >= 1000) {
    hz = count;
    count = 0;
    secStart = ms;
    g_mon.tickHz = hz;
    g_mon.tickMinUs = win.tickMin == 0xFFFFFFFF ? 0 : win.tickMin;
    g_mon.tickMaxUs = win.tickMax;
    g_mon.workMaxUs = win.work;
    g_mon.loopMaxUs = win.loop;
    g_mon.chunkMaxUs = win.chunk;
    g_mon.fps = win.frames;
    win = {0xFFFFFFFF, 0, 0, 0, 0, 0};
  }
}

// Do mot lan: thoi gian ve tung kieu, day ca khung, va chay mang.
static void bench() {
  g_mon.snapState = 0;
  for (int s = 0; s < STYLE_COUNT; s++) {
    IWatchdog.reload();
    uint32_t t0 = micros();
    uiDraw(*canvas, tel, ui, (Style)s);
    g_mon.benchRender[s] = micros() - t0;
  }
  canvas->byteSwap();
  uint8_t *p = (uint8_t *)canvas->getBuffer();
  uint32_t t0 = micros();
  for (int row = 0; row < TFT_H; row += 8) {
    tft.startWrite();
    tft.setAddrWindow(0, row, TFT_W, TFT_H - row < 8 ? TFT_H - row : 8);
    SPI.transfer(p + (size_t)row * TFT_W * 2, (size_t)TFT_W * (TFT_H - row < 8 ? TFT_H - row : 8) * 2);
    tft.endWrite();
    IWatchdog.reload();
  }
  g_mon.benchPushUs = micros() - t0;
  if (N_POLICIES) {
    const Policy &pol = *POLICIES[0];
    float act[12];
    uint32_t lo = 0xFFFFFFFF, hi = 0, sum = 0, params = 0;
    for (int i = 0; i < 50; i++) {
      IWatchdog.reload();
      uint32_t i0 = micros();
      policyRun(pol, pol.testIn + (i % pol.nTest) * pol.nIn, act);
      uint32_t d = micros() - i0;
      sum += d;
      if (d < lo) lo = d;
      if (d > hi) hi = d;
    }
    for (int l = 0; l < pol.nLayers; l++) params += (uint32_t)pol.layers[l].in * pol.layers[l].out + pol.layers[l].out;
    inferUs = sum / 50;
    g_mon.inferMinUs = lo;
    g_mon.inferMaxUs = hi;
    g_mon.params = params;
    g_mon.selfTestErr = policySelfTest(pol);
    IWatchdog.reload();
  }
  g_mon.benchRuns++;
}

static void updateMonitor() {
  static uint32_t last = 0, cmdDone = 0;
  if (g_mon.cmdSeq != cmdDone) {
    cmdDone = g_mon.cmdSeq;
    switch (g_mon.cmd) {
      case MC_STYLE: nextStyle(); break;
      case MC_STOP: doStop(); break;
      case MC_DEMO: if (robot.state == ST_IDLE) { demoMode = !demoMode; tel = Telemetry(); } break;
      case MC_LOAD: loadSim = !loadSim; break;
      case MC_BENCH: if (robot.state == ST_IDLE) bench(); break;
      case MC_SNAP: snapRequest = true; break;
      case MC_RESUME: g_mon.snapState = 0; break;
    }
  }
  if (millis() - last < 100) return;
  last = millis();
  g_mon.uptimeMs = last;
  g_mon.state = robot.state;
  g_mon.style = style;
  g_mon.imuOk = imuOk;
  uint32_t seen = 0;
  for (const Joint &j : robot.joint) seen += j.seen && !j.lost;
  g_mon.servoSeen = seen;
  g_mon.demo = demoMode;
  g_mon.load = loadSim;
  for (int i = 0; i < 3; i++) { g_mon.grav[i] = robot.grav[i]; g_mon.gyro[i] = robot.gyro[i]; }
  g_mon.volt = robot.volt;
  g_mon.overruns = overruns;
  g_mon.inferUs = inferUs;
  g_mon.busReads = busStats.reads;
  g_mon.busTimeouts = busStats.timeouts;
  g_mon.keyDown = digitalRead(BTN_KEY) == LOW;
  g_mon.stopDown = digitalRead(BTN_STOP) == LOW;
  g_mon.seq++;
}

void setup() {
  g_mon.resetFlags = RCC->RSR;
  RCC->RSR |= RCC_RSR_RMVF;
  Serial.begin(115200);
  wifiBus.begin(WIFI_BAUD);
  cacheOn();                          // phai sau Serial.begin(), xem clock.cpp
  pinMode(BTN_KEY, INPUT_PULLUP);
  pinMode(BTN_STOP, INPUT_PULLUP);
  loadCalib();
  busBegin(cal.baud);
  busSendAll(cal, "PULK");            // bat nguon / reset: luon nha luc

  uint8_t saved = EEPROM.read(0);
  style = saved < STYLE_COUNT ? (Style)saved : STYLE_CARDS;
  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);
  SPI.setSCLK(TFT_SCK);
  SPI.setMOSI(TFT_MOSI);
  SPI.setMISO(TFT_MISO);
  tft.init(TFT_W, TFT_H, TFT_CS < 0 ? SPI_MODE3 : SPI_MODE0);
  tft.setSPISpeed(24000000);
  tft.setRotation(TFT_ROT);
  tft.fillScreen(0);
  tft.setTextSize(2);
  tft.print("GIU YEN ROBOT\nCALIB GYRO...");
  canvas = new GFXcanvas16(TFT_W, TFT_H);
  if (!canvas || !canvas->getBuffer()) { tft.print("HET RAM"); while (true) delay(1000); }

  delay(500);
  imuOk = imuBegin();
  if (imuOk) calibrateGyro();
  else note("KHONG THAY MPU6500");

#ifdef BENCH_POLICY
  loadSim = true;          // mang trong ban 'bench' chi de do thoi gian: khong bao gio duoc dung de dieu khien
  note("BAN DO: KHONG CO MANG", 5000);
  for (int i = 0; i < 0; i++) {
#else
  // chi dung mang qua duoc bai tu kiem tra
  for (int i = 0; i < N_POLICIES; i++) {
#endif
    float e = policySelfTest(*POLICIES[i]);
    say("mang %s: sai so tu kiem tra %.4f", POLICIES[i]->name, e);
    if (e < 0.08f && !robot.policy) robot.usePolicy(POLICIES[i]);
    else if (!(e < 0.08f)) note("MANG SAI SO LON");
    // mang 4 chan biet tu dung day: nga khi dang dung 2 chan thi chuyen sang mang nay thay vi nha luc
    Task t = POLICIES[i]->task;
    if (e < 0.08f && !robot.rescue && POLICIES[i]->recover && (t == TASK_LOCO || t == TASK_JUMP)) robot.rescue = POLICIES[i];
  }
  if (!N_POLICIES) say("chua co mang PPO: chi 'stand', khong 'run' duoc");
  bench();
  g_mon.cpuHz = SystemCoreClock;
  g_mon.fbAddr = (uint32_t)canvas->getBuffer();
  g_mon.size = sizeof(Monitor);
  g_mon.magic = MON_MAGIC;
  // bat o cuoi setup: trong setup chua servo nao co luc, con do IMU / do toc do co the lau hon 1 s
  IWatchdog.begin(1000000);           // treo > 1 s -> reset -> nha luc
  nextTickUs = micros() + TICK_US;
}

void loop() {
  IWatchdog.reload();
  uint32_t now = micros();
  static uint32_t lastLoop = 0;
  if (lastLoop) peak(win.loop, now - lastLoop);
  lastLoop = now;
  updateMonitor();
  if ((int32_t)(now - nextTickUs) >= 0) {
    if ((int32_t)(now - nextTickUs) > 5000) {
      overruns++;
      static uint32_t window = 0;
      static int recent = 0;
      if (millis() - window > 1000) { window = millis(); recent = 0; }
      if (++recent > 10 && robot.torqueOn()) robot.fault("VONG LAP TRE");
      nextTickUs = now;
    }
    nextTickUs += TICK_US;
    controlTick();
  }
  if (imuOk) readImu();
  if (!bridge) busPoll(robot, cal, nextTickUs);
  pollUsb();
  pollWifi();
  pollButtons();
  display();

  // chi cam moi man hinh (khong IMU, khong servo): chay so gia lap de thu giao dien
  static bool checked = false;
  if (!checked && millis() > 6000) {
    checked = true;
    bool any = imuOk;
    for (const Joint &s : robot.joint) any |= s.seen;
    if (!any) { demoMode = true; tel = Telemetry(); }
  }
}
