// Test servo bus ZL noi thang vao WeAct STM32H523 (khong can ZLink). Cung chan va cung ham
// dong goi / phan tich (robot/src/core/servo_zl.cpp) voi firmware robot.
//
// Lenh: qua ST-Link bang tools/console.py, hoac qua USB-C bang 'pio device monitor'.
// Di qua ZLink thi noi PA9->RX, PA10->TX, G->GND, khong can dien tro. Noi thang thi nhu duoi:
//
//   PA9  (TX) --[1k]--+-- tin hieu servo      G cua STM32 = GND servo = (-) nguon servo
//   PA10 (RX) --------+                       V+ servo = (+) nguon servo, KHONG lay tu STM32
//
// Khong gi tu quay khi khoi dong. Nhan KEY (hoac nut PB12) = nha luc.
// Dang quay ma go phim bat ky roi Enter cung dung. Go 'help' de xem lenh.
#include <Arduino.h>
#include <math.h>
#include "servo_zl.h"
#include "screen.h"
#include "stat.h"

void cacheOn();   // robot/src/clock.cpp

static Uart servoBus(PA_10_ALT1, PA_9_ALT1);   // (RX, TX) = USART1, giong firmware robot

static const int TOL = 25;                       // sai lech cho phep, ~3.4 do
static const float PER_DEG = 2000.0f / 270.0f;   // servo 270 do: 500..2500
static float ampDeg = 30;
static bool stopped = false, heardEcho = false;

// Kenh lenh qua ST-Link, khong can cap USB cua board: tools/console.py ghi / doc thang vao RAM.
struct Mailbox {
  uint32_t magic;
  uint32_t inHead, inTail, outHead;     // bo dem vong, con tro chi tang
  char in[128];
  char out[4096];
};
extern "C" { volatile Mailbox g_mbox; }
static const uint32_t MBOX_MAGIC = 0x5E2B0001;

static struct {                          // nhan lenh tu ST-Link hoac USB
  int available() { return g_mbox.inHead != g_mbox.inTail || Serial.available(); }
  char read() {
    if (g_mbox.inHead == g_mbox.inTail) return Serial.read();
    char c = g_mbox.in[g_mbox.inTail % sizeof(g_mbox.in)];
    g_mbox.inTail = g_mbox.inTail + 1;
    return c;
  }
} console;
static void mboxPut(char c) {
  g_mbox.out[g_mbox.outHead % sizeof(g_mbox.out)] = c;
  g_mbox.outHead = g_mbox.outHead + 1;
}

// So lieu cho web va man hinh, bo cuc o stat.h
extern "C" { volatile Stat g_stat; }
static const uint32_t STAT_MAGIC = 0x5E2B5747;

static void copyText(volatile char *dst, size_t n, const char *src) {
  size_t i = 0;
  for (; *src && i < n - 1; src++) if (*src >= 32 && *src < 127) dst[i++] = *src;
  dst[i] = 0;
}
static volatile ServoStat *statFind(int id) {
  for (uint32_t i = 0; i < g_stat.count; i++)
    if (g_stat.s[i].id == id) return &g_stat.s[i];
  return nullptr;
}
static void setTorque(int id, int v) {
  if (volatile ServoStat *s = statFind(id)) s->torque = v;
}
static void notePos(int id, int pos, uint32_t us) {
  volatile ServoStat *s = statFind(id);
  if (!s) return;
  if (pos < 0) { s->fail = s->fail + 1; return; }
  s->pos = pos;
  s->seenMs = millis();
  s->ok = s->ok + 1;
  s->latUs = us;
  volatile Sample &r = g_stat.ring[g_stat.head % RING];
  r.ms = millis();
  r.id = id;
  r.pos = pos;
  r.target = s->target;
  g_stat.head = g_stat.head + 1;
}

static float toDeg(int pos) { return (pos - servo::POS_MIN) / PER_DEG; }
static int clampPos(int p) { return constrain(p, servo::POS_MIN, servo::POS_MAX); }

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
// in nguyen van cau tra loi, byte la thi in dang \xNN
static const char *visible(const char *s) {
  static char out[200];
  size_t n = 0;
  for (; *s && n < sizeof(out) - 5; s++) {
    if (*s >= 32 && *s < 127) out[n++] = *s;
    else n += snprintf(out + n, 5, "\\x%02X", (uint8_t)*s);
  }
  out[n] = 0;
  return out;
}

static bool buttonDown() { return digitalRead(PA0) == LOW || digitalRead(PB12) == LOW; }
static bool stopRequested() {
  if (buttonDown()) stopped = true;
  while (console.available()) {
    char c = console.read();
    if (c != '\r' && c != '\n') stopped = true;
  }
  return stopped;
}
static void monitorStep();
static bool pauseMs(uint32_t ms) {
  uint32_t t0 = millis();
  do {
    if (stopRequested()) return false;
    monitorStep();
    screenStep();
  } while (millis() - t0 < ms);
  return true;
}

static void flushRx() { while (servoBus.available()) servoBus.read(); }
static void send(int id, const char *op) {
  char c[20];
  servo::cmd(c, sizeof(c), id, op);
  servoBus.print(c);
  servoBus.flush();
}

// Gui lenh, tra ve cau tra loi. RX chung day voi TX nen nghe lai ca lenh vua gui: cat bo.
static const char *query(const char *cmd, uint32_t timeoutMs) {
  static char buf[128];
  flushRx();
  servoBus.print(cmd);
  servoBus.flush();
  size_t n = 0, len = strlen(cmd);
  uint32_t t0 = millis(), lastByte = micros();
  buf[0] = 0;
  while (millis() - t0 < timeoutMs && n < sizeof(buf) - 1) {
    if (servoBus.available()) {
      char c = servoBus.read();
      buf[n++] = c ? c : '?';
      buf[n] = 0;
      lastByte = micros();
    } else if (n && micros() - lastByte > 2000) {
      char *e = strstr(buf, cmd);
      if (strchr(e ? e + len : buf, '!')) break;   // da co khung tra loi ngoai tieng vong
    }
  }
  char *e = strstr(buf, cmd);
  heardEcho = e != nullptr;
  if (e) memmove(e, e + len, strlen(e + len) + 1);
  return buf;
}
static const char *ask(int id, const char *op, uint32_t timeoutMs = 50) {
  char c[20];
  servo::cmd(c, sizeof(c), id, op);
  return query(c, timeoutMs);
}

// Doc vi tri, tra ve ngay khi du khung. -1 = khong doc duoc.
static int readPos(int id, uint32_t timeoutUs) {
  char c[20], buf[64];
  servo::cmd(c, sizeof(c), id, "PRAD");
  flushRx();
  servoBus.print(c);
  size_t n = 0;
  int found = -1;
  uint32_t t0 = micros();
  while (micros() - t0 < timeoutUs && n < sizeof(buf) - 1) {
    if (!servoBus.available()) continue;
    char ch = servoBus.read();
    buf[n++] = ch ? ch : '?';
    buf[n] = 0;
    int pos;
    if (ch == '!' && servo::parsePos(buf, id, pos)) { found = pos; break; }   // tu bo qua tieng vong
  }
  notePos(id, found, micros() - t0);
  return found;
}
static int readPosRetry(int id) {
  for (int i = 0; i < 3; i++) {
    int p = readPos(id, 30000);
    if (p >= 0) return p;
    delay(10);
  }
  return -1;
}

static void pollRtv(volatile ServoStat &s) {
  s.rtvMs = millis();
  const char *r = ask(s.id, "PRTV", 30);
  const char *t = strchr(r, 'T'), *v = strchr(r, 'V');
  if (!t || !v || !strchr(r, '!')) { s.fail = s.fail + 1; return; }
  copyText(s.rtv, sizeof(s.rtv), r);
  s.tRaw = atoi(t + 1);
  s.vRaw = atoi(v + 1);
}
// Them servo vao bang va doc cac thong so it doi. Chi dung lenh DOC.
static void statAdd(int id) {
  if (statFind(id) || g_stat.count >= MAXS) return;
  volatile ServoStat &s = g_stat.s[g_stat.count];
  s.id = id;
  s.pos = s.target = s.tRaw = s.vRaw = s.torque = -1;
  s.seenMs = s.rtvMs = s.ok = s.fail = s.latUs = 0;
  s.mode[0] = s.ver[0] = s.rtv[0] = s.stb[0] = 0;
  g_stat.count = g_stat.count + 1;
  copyText(s.mode, sizeof(s.mode), ask(id, "PMOD", 40));
  copyText(s.ver, sizeof(s.ver), ask(id, "PVER", 60));
  copyText(s.stb, sizeof(s.stb), ask(id, "PSTB", 40));
  pollRtv(s);
  readPos(id, 20000);
}
// Goi khi bus ranh: doc vi tri xoay vong, moi giay doc PRTV mot lan.
static void monitorStep() {
  static uint32_t last = 0, idx = 0;
  g_stat.uptimeMs = millis();
  if (!g_stat.count || millis() - last < 40) return;
  last = millis();
  volatile ServoStat &s = g_stat.s[idx++ % g_stat.count];
  if (millis() - s.rtvMs >= 1000) pollRtv(s);
  else readPos(s.id, 15000);
}

// Khi ranh: thu mot ID 0..30 chua co trong bang, de man hinh tu hien servo (ke ca cam sau).
// Chi gui lenh doc.
static void discoverStep() {
  static uint32_t last = 0;
  static int next = 0;
  if (g_stat.busy[0] || g_stat.count >= MAXS || millis() - last < (g_stat.count ? 500u : 60u)) return;
  last = millis();
  int id = next;
  next = (next + 1) % 31;
  if (!statFind(id) && readPos(id, 15000) >= 0) statAdd(id);
}

// braces = false: cac khung noi tiep nhau, dung kieu firmware robot. true: boc trong {}.
static void sendMove(const int *ids, const int *pos, int count, int ms, bool braces) {
  char b[96];
  int n = 0;
  if (braces) b[n++] = '{';
  for (int i = 0; i < count; i++) n += servo::move(b + n, sizeof(b) - n, ids[i], pos[i], ms);
  if (braces) b[n++] = '}';
  for (int i = 0; i < count; i++)
    if (volatile ServoStat *s = statFind(ids[i])) s->target = pos[i];
  servoBus.write((const uint8_t *)b, n);
  servoBus.flush();
}

static bool moveCheck(const int *ids, const int *tgt, int count, bool braces = false) {
  if (stopRequested()) return false;
  sendMove(ids, tgt, count, 1000, braces);
  if (!pauseMs(1300)) return false;
  bool ok = true;
  for (int i = 0; i < count; i++) {
    int p = readPosRetry(ids[i]);
    bool good = p >= 0 && abs(p - tgt[i]) <= TOL;
    if (p < 0) say("  ID %d: muc tieu %.1f do, KHONG DOC DUOC", ids[i], toDeg(tgt[i]));
    else say("  ID %d: muc tieu %.1f do, doc %.1f do (%d) %s", ids[i], toDeg(tgt[i]), toDeg(p), p, good ? "OK" : "<-- LECH");
    ok &= good;
  }
  return ok;
}

static void release(const int *ids, int count) {
  for (int i = 0; i < count; i++) {
    send(ids[i], "PDST");
    delay(5);
    send(ids[i], "PULK");
    setTorque(ids[i], 0);
    delay(5);
  }
}
static void releaseAll() {
  for (int id = 0; id <= 30; id++) release(&id, 1);
  for (uint32_t i = 0; i < g_stat.count; i++) {      // ID ngoai 0..30 da thay
    int id = g_stat.s[i].id;
    if (id > 30) release(&id, 1);
  }
  flushRx();
  say("Da nha luc (ID 0..30).");
}

// doc vi tri hien tai va bat luc; khong doc duoc con nao thi khong quay
static bool engage(const int *ids, int count, int *start) {
  for (int i = 0; i < count; i++) {
    start[i] = readPosRetry(ids[i]);
    if (start[i] < 0) {
      say("ID %d: khong doc duoc vi tri -> khong quay. Chay 'scan'.", ids[i]);
      return false;
    }
    say("ID %d dang o %.1f do", ids[i], toDeg(start[i]));
  }
  for (int i = 0; i < count; i++) statAdd(ids[i]);
  if (stopRequested()) return false;
  for (int i = 0; i < count; i++) { send(ids[i], "PULR"); setTorque(ids[i], 1); delay(20); }
  // phong khi PULR keo servo ve muc tieu cu: ra lenh giu ngay vi tri vua doc
  sendMove(ids, start, count, 500, false);
  if (!pauseMs(600)) {                 // bam dung trong luc nay thi phai nha luc
    release(ids, count);
    say("Da dung, da nha luc.");
    return false;
  }
  return true;
}

static void cmdTest(const int *ids, int count) {
  int start[2], lo[2], hi[2];
  if (!engage(ids, count, start)) return;
  int amp = (int)lroundf(ampDeg * PER_DEG);
  for (int i = 0; i < count; i++) { lo[i] = clampPos(start[i] - amp); hi[i] = clampPos(start[i] + amp); }

  bool single = true, bare = true, braces = true;
  say("-- tung servo, +-%.0f do --", ampDeg);
  for (int i = 0; i < count; i++) {
    single &= moveCheck(&ids[i], &lo[i], 1);
    single &= moveCheck(&ids[i], &hi[i], 1);
    single &= moveCheck(&ids[i], &start[i], 1);
  }
  if (count == 2) {
    int a[2] = {lo[0], hi[1]}, b[2] = {hi[0], lo[1]};
    say("-- cung luc, khung noi tiep (kieu firmware robot) --");
    bare &= moveCheck(ids, a, 2);
    bare &= moveCheck(ids, b, 2);
    bare &= moveCheck(ids, start, 2);
    say("-- cung luc, boc trong {} --");
    braces &= moveCheck(ids, a, 2, true);
    braces &= moveCheck(ids, b, 2, true);
    braces &= moveCheck(ids, start, 2, true);
    for (int i = 0; i < count; i++) moveCheck(&ids[i], &start[i], 1);
  }
  release(ids, count);
  if (stopped) return say("Da dung theo yeu cau, da nha luc.");
  say("== KET QUA (da nha luc) ==");
  say("  tung servo         : %s", single ? "OK" : "LOI");
  if (count == 2) {
    say("  gop khung noi tiep : %s", bare ? "OK" : "LOI");
    say("  gop trong {}       : %s", braces ? "OK" : "LOI");
  }
}

// Giong nhip firmware robot: moi 20 ms gui muc tieu moi (T=20), roi doc vi tri mot con.
static void cmdStream(const int *ids, int count) {
  int start[2], tgt[2];
  if (!engage(ids, count, start)) return;
  int reads = 0, total = 0, maxErr = 0, late = 0;
  uint32_t sumUs = 0, next = micros();
  for (int k = 0; k < 300 && !stopRequested(); k++) {   // 6 s, song sin +-10 do 0.5 Hz
    float s = sinf(2 * PI * 0.5f * k * 0.02f);
    for (int i = 0; i < count; i++) tgt[i] = clampPos(start[i] + (int)lroundf(10 * PER_DEG * s));
    sendMove(ids, tgt, count, 20, false);
    int j = k % count;
    uint32_t r0 = micros();
    volatile ServoStat *st = statFind(ids[j]);
    bool rtvTick = st && k % 25 >= 23;               // moi 0.5 s danh mot nhip doc nhiet / ap
    int p = -1;
    if (rtvTick) pollRtv(*st);
    else p = readPos(ids[j], 12000);
    if (!rtvTick) total++;
    if (p >= 0) {
      reads++;
      sumUs += micros() - r0;
      maxErr = max(maxErr, abs(tgt[j] - p));
    }
    if (!rtvTick && k % 10 < count) {
      if (p >= 0) say("t=%4d ms  ID %d  muc tieu %d  doc %d", k * 20, ids[j], tgt[j], p);
      else say("t=%4d ms  ID %d  muc tieu %d  doc --", k * 20, ids[j], tgt[j]);
    }
    next += 20000;
    if ((int32_t)(micros() - next) > 0) { late++; next = micros(); }
    for (int32_t left; (left = (int32_t)(next - micros())) > 0;) screenStep(left);
  }
  if (!stopped) {
    sendMove(ids, start, count, 500, false);
    pauseMs(800);
  }
  release(ids, count);
  say("== doc duoc %d/%d lan, moi lan %lu us, lech lon nhat %d (%.1f do), tre nhip %d. Da nha luc.",
      reads, total, reads ? sumUs / reads : 0UL, maxErr, maxErr / PER_DEG, late);
}

static void cmdScan(int last) {
  int found = 0;
  bool echo = false;
  say("Quet ID 0..%d ...", last);
  g_stat.count = 0;
  for (int id = 0; id <= last; id++) {
    screenStep();
    const char *r = ask(id, "PRAD", 20);
    echo |= heardEcho;
    if (!r[0]) continue;
    int pos;
    if (servo::parsePos(r, id, pos)) {
      say("  ID %d: %s  (%.1f do)", id, r, toDeg(pos));
      statAdd(id);
    } else say("  ID %d: tra loi nat '%s' (hai servo trung ID?)", id, visible(r));
    found++;
  }
  say("Thay %d ID.", found);
  if (found) return;
  if (echo) say("RX nghe duoc tieng vong nhung servo im: kiem tra nguon servo, day tin hieu, GND chung.");
  else say("Khong nghe ca tieng vong: kiem tra PA10, dien tro, day tin hieu co cham GND khong (qua ZLink thi binh thuong).");
}

static void cmdSetId(int from, int to) {
  if (!ask(from, "PRAD")[0]) return say("ID %d khong tra loi.", from);
  char c[24];
  servo::setId(c, sizeof(c), from, to);
  say("gui %s -> '%s'", c, visible(query(c, 300)));
  delay(200);
  int p = readPosRetry(to);
  say(p >= 0 ? "ID %d tra loi: OK" : "ID %d KHONG tra loi: LOI", to);
  if (p < 0) return;
  g_stat.count = 0;                    // doc lai bang tu dau
  statAdd(to);
}

static void cmdBridge() {
  if (!Serial) return say("bridge can cap USB-C cua board.");
  say("CAU NOI USB <-> servo. Tat monitor roi chay test_zl_servo.py --port /dev/ttyACM0. Nhan KEY de thoat.");
  Serial.flush();
  flushRx();
  while (!buttonDown()) {
    while (Serial.available()) servoBus.write(Serial.read());
    while (servoBus.available()) Serial.write(servoBus.read());
  }
  releaseAll();
  while (buttonDown()) {}
}

static void help() {
  say("scan [ID_max]      quet ID (khong quay)");
  say("info ID            doc vi tri, phien ban, nhiet/ap, che do");
  say("setid CU MOI       doi ID (chi MOT servo mang ID cu)");
  say("test ID [ID2]      quay +-amp quanh vi tri hien tai (amp = %.0f do)", ampDeg);
  say("stream ID [ID2]    gui muc tieu 50 Hz nhu firmware robot, +-10 do");
  say("move ID DO         quay 1 servo toi goc 0..270 (giu luc)");
  say("amp DO             doi bien do cua test (1..135)");
  say("release            nha luc");
  say("bridge             cau noi USB <-> servo cho script tren may tinh");
}

static bool validId(int id) { return id >= 0 && id <= 254; }

static void command(char *line) {
  char *c = strtok(line, " ");
  if (!c) return;
  char *s1 = strtok(nullptr, " "), *s2 = strtok(nullptr, " ");
  int a = s1 ? atoi(s1) : -1, b = s2 ? atoi(s2) : -1;
  int ids[2] = {a, b}, count = s2 ? 2 : 1;
  bool idsOk = s1 && validId(a) && (!s2 || (validId(b) && b != a));
  stopped = false;

  if (!strcmp(c, "scan")) cmdScan(s1 ? constrain(a, 0, 254) : 30);
  else if (!strcmp(c, "info") && idsOk) {
    const char *ops[] = {"PRAD", "PVER", "PRTV", "PMOD", "PSTB"};
    for (const char *op : ops) say("  %s -> '%s'", op, visible(ask(a, op)));
  } else if (!strcmp(c, "setid") && idsOk && s2) cmdSetId(a, b);
  else if (!strcmp(c, "test") && idsOk) cmdTest(ids, count);
  else if (!strcmp(c, "stream") && idsOk) cmdStream(ids, count);
  else if (!strcmp(c, "move") && s2 && validId(a)) {
    float deg = atof(s2);
    if (deg < 0 || deg > 270) return say("goc 0..270");
    int start, tgt = clampPos(servo::POS_MIN + (int)lroundf(deg * PER_DEG));
    if (engage(&a, 1, &start)) moveCheck(&a, &tgt, 1);
    if (stopped) release(&a, 1);
  } else if (!strcmp(c, "amp") && s1 && atof(s1) >= 1 && atof(s1) <= 135) {
    ampDeg = atof(s1);
    say("amp = %.0f do", ampDeg);
  } else if (!strcmp(c, "release")) releaseAll();
  else if (!strcmp(c, "bridge")) cmdBridge();
  else help();
}

void setup() {
  Serial.begin(115200);
  cacheOn();                          // phai sau Serial.begin(), xem robot/src/clock.cpp
  pinMode(PA0, INPUT_PULLUP);
  pinMode(PB12, INPUT_PULLUP);
  servoBus.begin(115200);
  screenBegin();
  g_mbox.magic = MBOX_MAGIC;
  g_stat.size = sizeof(Stat);
  g_stat.magic = STAT_MAGIC;
  say("== Test servo bus STM32H523 (PA9 TX, PA10 RX) ==");
  help();
}

void loop() {
  static bool greeted = false, wasDown = false;
  static uint32_t usbCheck = 0;
  if (!greeted && millis() - usbCheck > 500) {
    usbCheck = millis();
    if (Serial) {                     // operator bool cua core tu delay(10): khong hoi moi vong
      delay(300);
      say("== Test servo bus STM32H523 ==");
      help();
      greeted = true;
    }
  }
  bool down = buttonDown();
  if (down && !wasDown) releaseAll();
  wasDown = down;
  monitorStep();
  discoverStep();
  screenStep();

  static char line[64];
  static size_t n = 0;
  while (console.available()) {
    char ch = console.read();
    if (ch == '\n' || ch == '\r') {
      line[n] = 0;
      if (n) {
        copyText(g_stat.busy, sizeof(g_stat.busy), line);
        command(line);
        g_stat.busy[0] = 0;
        say(">");                             // ">" = xong lenh, console.py dua vao day
      }
      n = 0;
    } else if (n < sizeof(line) - 1) {
      line[n++] = ch;
    }
  }
}
