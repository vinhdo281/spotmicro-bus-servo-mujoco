// Hieu chinh moc 0 cho 1 CHAN SAU TRAI: 3 servo bus ZL, ID 1 = vai, 2 = hong (dui), 3 = goi (tu vai xuong ban chan).
// WeAct STM32H523: bus servo USART1 PA9 (TX qua 1k) / PA10 (RX), 115200; nut KEY PA0 / PB12 = nha luc ngay.
//
// Quy trinh (ke chan len gia, khong cham dat):
//   1. free                 nha luc, dung tay dat chan vao DUNG TU THE CHUAN (xem duoi). 'live' de xem so xung khi dat.
//   2. jog 1 10 / jog 2 10 / jog 3 10   thu chieu quay tung khop; sai chieu thi 'dir J -1'.
//   3. free, dat lai tu the chuan, roi 'zero'  (doc 10 lan lay trung binh, luu cho ca 3 servo).
//   4. home                 chan tu ve moc 0 de nhin lai; q 0 0 0 la tuong duong.
//   5. show                 in san cac dong de dan vao firmware/robot (map/dir/setzero), roi 'save' o do.
//
// TU THE CHUAN (giong firmware/robot/README.md, muc 4): chan thang dung khi nhin tu truoc; dui ngua ra SAU 44 do so voi
// phuong dung; cang chan chia ra TRUOC 43 do; goi gap khoang 92 do; ban chan nam ngay duoi khop hong.
#include <Arduino.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "servo_zl.h"

void cacheOn();   // robot/src/clock.cpp

static Uart servoBus(BUS_RX, BUS_TX);

static const int N = 3;
static const char *const NAME[N] = {"vai", "hong", "goi"};
static const float PER_DEG = 2000.0f / 270.0f;   // xung / do (500..2500 ung 270 do)

struct Joint {
  int id;
  int sign;        // +1 / -1: chieu cua goc khop duong so voi chieu tang xung
  int zero;        // xung tai goc khop = 0
  int pos;         // xung doc gan nhat, -1 = chua doc
};
static Joint J[N] = {{1, 1, 1500, -1}, {2, 1, 1500, -1}, {3, 1, 1500, -1}};
static bool liveOn = false;
// Gioi han goc cua tung khop [do, tinh tu moc 0]: lenh vuot gioi han bi cat ve gioi han. Goi: khong qua -40 do. Doi bang 'limit J LO HI'.
static bool ENG[N] = {false, false, false};      // khop dang co luc (do 'jog/go/nudge' bat)
static float TGT[N] = {0, 0, 0};                 // goc muc tieu gan nhat cua khop dang co luc [do]
static float LIM_LO[N] = {-135.0f, -135.0f, -40.0f};
static float LIM_HI[N] = {135.0f, 135.0f, 135.0f};
static bool webOn = false;    // 'web': day dong '@P p1 p2 p3 z1 z2 z3 d1 d2 d3' 6 lan/giay cho trang web (tools/web_calib.py)

static void say(const char *fmt, ...) {
  char b[200];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof(b), fmt, ap);
  va_end(ap);
  Serial.println(b);
}

static void flushBus() { while (servoBus.available()) servoBus.read(); }

static void busCmd(int id, const char *op) {
  char c[20];
  servo::cmd(c, sizeof(c), id, op);
  servoBus.print(c);
  servoBus.flush();
}

static int readPosOnce(int id) {
  char c[20], buf[64];
  servo::cmd(c, sizeof(c), id, "PRAD");
  flushBus();
  servoBus.print(c);
  size_t n = 0;
  uint32_t t0 = micros();
  while (micros() - t0 < 25000 && n < sizeof(buf) - 1) {
    if (!servoBus.available()) continue;
    char ch = (char)servoBus.read();
    buf[n++] = ch ? ch : '?';
    buf[n] = 0;
    int pos;
    if (ch == '!' && servo::parsePos(buf, id, pos)) return pos;
  }
  return -1;
}

static int readPos(int id) {
  for (int i = 0; i < 3; i++) {
    int p = readPosOnce(id);
    if (p >= 0) return p;
    delay(5);
  }
  return -1;
}

static void releaseAll(int mask = 7) {
  for (int i = 0; i < N; i++) {
    if (!(mask & (1 << i))) continue;
    busCmd(J[i].id, "PDST");
    delay(2);
    busCmd(J[i].id, "PULK");
    delay(2);
    ENG[i] = false;
  }
}

static float degFromZero(const Joint &j, int p) { return j.sign * (p - j.zero) / PER_DEG; }
static int countsFor(const Joint &j, float deg) {
  return constrain((int)lroundf(j.zero + j.sign * deg * PER_DEG), servo::POS_MIN, servo::POS_MAX);
}

// Dua cac khop trong mask toi goc (do, tinh tu moc 0) trong ms; khop ngoai mask khong bi dong den (dang nha thi van nha).
// Doc vi tri thuc truoc de khong giat, roi bat luc.
static bool moveTo(const float degIn[N], int ms, int mask = 7) {
  int cur[N];
  float deg[N];
  for (int i = 0; i < N; i++) {
    deg[i] = constrain(degIn[i], LIM_LO[i], LIM_HI[i]);
    if ((mask & (1 << i)) && deg[i] != degIn[i])
      say("GIOI HAN khop %d (%s): %+.1f do bi cat ve %+.1f do (gioi han %+.0f..%+.0f)", i + 1, NAME[i], degIn[i], deg[i], LIM_LO[i], LIM_HI[i]);
  }
  for (int i = 0; i < N; i++) {
    if (!(mask & (1 << i))) continue;
    cur[i] = readPos(J[i].id);
    if (cur[i] < 0) { say("LOI: servo ID %d khong tra loi -> HUY", J[i].id); return false; }
  }
  for (int i = 0; i < N; i++) {      // servo quay 270 do (500..2500 xung): bao loi thay vi cat im lang
    if (!(mask & (1 << i))) continue;
    float raw = J[i].zero + J[i].sign * deg[i] * PER_DEG;
    if (raw < servo::POS_MIN || raw > servo::POS_MAX) {
      say("LOI: khop %d toi %+.1f do vuot hanh trinh servo (xung %d, cho phep 500..2500) -> HUY", i + 1, deg[i], (int)raw);
      return false;
    }
  }
  char buf[160];
  int len = 0;
  for (int i = 0; i < N; i++)
    if (mask & (1 << i)) { busCmd(J[i].id, "PULR"); delay(4); }
  for (int i = 0; i < N; i++)
    if (mask & (1 << i)) len += servo::move(buf + len, sizeof(buf) - len, J[i].id, cur[i], 300);
  servoBus.write((const uint8_t *)buf, len);
  servoBus.flush();
  delay(320);
  len = 0;
  for (int i = 0; i < N; i++)
    if (mask & (1 << i)) len += servo::move(buf + len, sizeof(buf) - len, J[i].id, countsFor(J[i], deg[i]), ms);
  servoBus.write((const uint8_t *)buf, len);
  servoBus.flush();
  for (int i = 0; i < N; i++)
    if (mask & (1 << i)) { ENG[i] = true; TGT[i] = deg[i]; }
  return true;
}

static void printPos(bool header) {
  char b[160];
  int n = 0;
  for (int i = 0; i < N; i++) {
    J[i].pos = readPos(J[i].id);
    if (J[i].pos < 0) n += snprintf(b + n, sizeof(b) - n, "  %s(ID%d) ---- ", NAME[i], J[i].id);
    else n += snprintf(b + n, sizeof(b) - n, "  %s(ID%d) %4d xung %+6.1f do ", NAME[i], J[i].id, J[i].pos, degFromZero(J[i], J[i].pos));
  }
  if (header) say("zero: %d %d %d  dir: %+d %+d %+d", J[0].zero, J[1].zero, J[2].zero, J[0].sign, J[1].sign, J[2].sign);
  say("%s", b);
}

static void help() {
  say("== Hieu chinh moc 0 chan SAU TRAI (servo ID 1 vai, 2 hong, 3 goi) ==");
  say("nudge J DO  : che do jog, nhich nhanh (<=10 do); zero J DEG: vi tri hien tai LA DEG do (vd goc so voi phuong ngang)");
  say("TUNG SERVO  : them so khop J (1 vai, 2 hong, 3 goi) vao free / zero / home: free 2, zero 2, home 2, go 2 DO");
  say("free        : nha luc de dat chan bang tay          live : in vi tri 5 lan/giay (go phim bat ky de dung)");
  say("scan | pos  : kiem tra 3 servo / doc vi tri 1 lan     jog J DO : nhich khop J (1..3) them DO do (<=45)");
  say("dir J 1|-1  : dao chieu khop J                       zero : lay vi tri hien tai lam goc 0 (khong J = ca 3 khop)");
  say("limit J LO HI: gioi han goc khop J (mac dinh goi: -40..135, khong qua -40 do)\n  set J XUNG  : nhap tay xung goc 0 cua khop J          home : chan ve goc 0     q A B C : toi goc A B C (do)");
  say("show        : in cac dong dan vao firmware/robot       KEY/PB12 hoac phim bat ky khi chay: nha luc");
}

static void cmdShow() {
  say("--- Dan vao Serial Monitor cua firmware/robot (chan RL = khop 6 7 8, ID 7 8 9) roi 'save' ---");
  for (int i = 0; i < N; i++) say("map %d %d", 6 + i, 7 + i);
  for (int i = 0; i < N; i++) say("dir %d %d", 6 + i, J[i].sign);
  for (int i = 0; i < N; i++) say("setzero %d %d", 6 + i, J[i].zero);
  say("save");
}

static void jogHint(int i, float deg) {
  static const char *const PLUS[N] = {"vai: DUONG = chan sang TRAI robot", "hong: DUONG = dui quay ra SAU (chan da ve sau)",
                                      "goi: DUONG = ban chan ha xuong (duoi cang chan); am = nhac ban chan len"};
  say("%s", PLUS[i]);
  say("Dang nhich %+.0f do. Neu chan di NGUOC mo ta tren: dir %d %d", deg, i + 1, -J[i].sign);
}

static void handle(char *line) {
  char *argv[6];
  int argc = 0;
  for (char *p = strtok(line, " \t\r\n"); p && argc < 6; p = strtok(nullptr, " \t\r\n")) argv[argc++] = p;
  if (!argc) return;
  const char *c = argv[0];
  auto jointArg = [&](const char *s) {
    int j = atoi(s);
    if (j < 1 || j > N) { say("khop 1..3 (1 vai, 2 hong, 3 goi)"); return -1; }
    return j - 1;
  };

  if (!strcmp(c, "help")) help();
  else if (!strcmp(c, "scan") || !strcmp(c, "pos")) printPos(true);
  else if (!strcmp(c, "free")) {
    liveOn = false;
    int i = argc >= 2 ? jointArg(argv[1]) : -2;
    if (i == -1) return;
    releaseAll(i >= 0 ? 1 << i : 7);
    if (i >= 0) say("DA NHA LUC khop %d (%s). Dat tay vao tu the chuan roi 'zero %d'.", i + 1, NAME[i], i + 1);
    else say("DA NHA LUC. Dat chan vao tu the chuan roi 'zero'. Go 'live' de xem so.");
  }
  else if (!strcmp(c, "limit") && argc >= 4) {
    int i = jointArg(argv[1]);
    float lo = atof(argv[2]), hi = atof(argv[3]);
    if (i >= 0 && lo < hi && lo >= -135.0f && hi <= 135.0f) { LIM_LO[i] = lo; LIM_HI[i] = hi; say("khop %d (%s) gioi han %+.0f..%+.0f do", i + 1, NAME[i], lo, hi); }
    else if (i >= 0) say("limit J LO HI: -135 <= LO < HI <= 135");
  } else if (!strcmp(c, "web")) { webOn = !webOn; say(webOn ? "web BAT" : "web TAT"); }
  else if (!strcmp(c, "live")) { liveOn = !liveOn; say(liveOn ? "live BAT (phim bat ky de dung)" : "live TAT"); }
  else if (!strcmp(c, "dir") && argc >= 3) {
    int i = jointArg(argv[1]);
    if (i >= 0) { J[i].sign = atoi(argv[2]) < 0 ? -1 : 1; say("khop %d (%s) dir = %+d", i + 1, NAME[i], J[i].sign); }
  } else if (!strcmp(c, "set") && argc >= 3) {
    int i = jointArg(argv[1]);
    int v = atoi(argv[2]);
    if (i >= 0 && v >= servo::POS_MIN && v <= servo::POS_MAX) { J[i].zero = v; say("khop %d (%s) zero = %d", i + 1, NAME[i], v); }
    else if (i >= 0) say("XUNG %d..%d", servo::POS_MIN, servo::POS_MAX);
  } else if (!strcmp(c, "zero")) {
    int one = argc >= 2 ? jointArg(argv[1]) : -2;     // -2: ca 3 khop, -1: sai so khop
    if (one == -1) return;
    float atDeg = (one >= 0 && argc >= 3) ? atof(argv[2]) : 0.0f;   // 'zero J DEG': vi tri hien tai LA DEG do (vd goc so voi phuong ngang)
    int mask = one >= 0 ? 1 << one : 7;
    long sum[N] = {0, 0, 0};
    int cnt[N] = {0, 0, 0};
    for (int k = 0; k < 10; k++) {
      for (int i = 0; i < N; i++) {
        if (!(mask & (1 << i))) continue;
        int p = readPosOnce(J[i].id);
        if (p >= 0) { sum[i] += p; cnt[i]++; }
      }
      delay(15);
    }
    for (int i = 0; i < N; i++)
      if ((mask & (1 << i)) && cnt[i] < 6) { say("LOI: servo ID %d chi doc duoc %d/10 lan -> HUY, khong doi zero nao", J[i].id, cnt[i]); return; }
    for (int i = 0; i < N; i++)
      if (mask & (1 << i)) {
        float z = (float)sum[i] / cnt[i] - J[i].sign * atDeg * PER_DEG;
        if (z < servo::POS_MIN || z > servo::POS_MAX) { say("LOI: moc 0 = %d xung ngoai 500..2500 -> HUY", (int)z); return; }
        J[i].zero = (int)lroundf(z);
        ENG[i] = false;
      }
    if (one >= 0 && atDeg != 0.0f) say("DA DAT: vi tri hien tai cua khop %d (%s) = %+.1f do -> moc 0 = %d xung.", one + 1, NAME[one], atDeg, J[one].zero);
    else if (one >= 0) say("DA LAY MOC 0 khop %d (%s) = %d xung. Khop khac giu nguyen.", one + 1, NAME[one], J[one].zero);
    else say("DA LAY MOC 0: vai %d, hong %d, goi %d (xung). Go 'show' de lay dong dan sang firmware/robot.", J[0].zero, J[1].zero, J[2].zero);
  } else if (!strcmp(c, "jog") && argc >= 3) {
    int i = jointArg(argv[1]);
    float deg = atof(argv[2]);
    if (i < 0) return;
    if (fabsf(deg) > 45.0f) return say("toi da 45 do moi lan");
    int p = readPos(J[i].id);
    if (p < 0) return say("servo ID %d khong tra loi", J[i].id);
    float tgt[N] = {0, 0, 0};
    tgt[i] = degFromZero(J[i], p) + deg;
    if (moveTo(tgt, 800, 1 << i)) { jogHint(i, deg); say("Go 'free %d' de nha luc khop nay.", i + 1); }   // chi khop i bi dong den
  } else if (!strcmp(c, "nudge") && argc >= 3) {          // che do jog: nhich nhanh, khong doc lai vi tri neu khop dang co luc
    int i = jointArg(argv[1]);
    float d = atof(argv[2]);
    if (i < 0) return;
    if (fabsf(d) > 10.0f) return say("nudge toi da 10 do");
    float tgt[N] = {0, 0, 0};
    if (!ENG[i]) {
      int p = readPos(J[i].id);
      if (p < 0) return say("servo ID %d khong tra loi", J[i].id);
      tgt[i] = degFromZero(J[i], p) + d;
      moveTo(tgt, 300, 1 << i);
    } else {
      float want = TGT[i] + d;
      tgt[i] = constrain(want, LIM_LO[i], LIM_HI[i]);
      float raw = J[i].zero + J[i].sign * tgt[i] * PER_DEG;
      if (raw < servo::POS_MIN || raw > servo::POS_MAX) return say("LOI: khop %d cham hanh trinh servo", i + 1);
      char b[24];
      servoBus.write((const uint8_t *)b, servo::move(b, sizeof(b), J[i].id, countsFor(J[i], tgt[i]), 150));
      servoBus.flush();
      TGT[i] = tgt[i];
      if (tgt[i] != want) say("GIOI HAN khop %d: %+.1f do", i + 1, tgt[i]);
    }
  } else if (!strcmp(c, "go") && argc >= 3) {
    int i = jointArg(argv[1]);
    float deg = atof(argv[2]);
    if (i < 0) return;
    if (fabsf(deg) > 135.0f) return say("toi da +-135 do (servo quay 270 do)");
    float tgt[N] = {0, 0, 0};
    tgt[i] = deg;
    if (moveTo(tgt, 1000, 1 << i)) say("Khop %d (%s) di toi %+.0f do. 'free %d' de nha luc.", i + 1, NAME[i], deg, i + 1);
  } else if (!strcmp(c, "home") || !strcmp(c, "q")) {
    float tgt[N] = {0, 0, 0};
    int mask = 7;
    if (!strcmp(c, "home") && argc >= 2) {
      int i = jointArg(argv[1]);
      if (i < 0) return;
      mask = 1 << i;
    }
    if (!strcmp(c, "q")) {
      if (argc < 4) return say("q A B C (do, tinh tu goc 0)");
      for (int i = 0; i < N; i++) tgt[i] = atof(argv[i + 1]);
      for (int i = 0; i < N; i++)
        if (fabsf(tgt[i]) > 135.0f) return say("moi goc toi da +-135 do");
    }
    if (moveTo(tgt, 1200, mask)) say("Dang ve %+.0f %+.0f %+.0f do. 'free' de nha luc.", tgt[0], tgt[1], tgt[2]);
  } else if (!strcmp(c, "show") || !strcmp(c, "save")) cmdShow();
  else say("? '%s' (go help)", c);
}

void setup() {
  Serial.begin(115200);
  cacheOn();   // sau Serial.begin(), xem clock.cpp
  pinMode(BTN_KEY, INPUT_PULLUP);
  pinMode(BTN_STOP, INPUT_PULLUP);
  servoBus.begin(115200);
  releaseAll();    // luon nha luc khi khoi dong
}

void loop() {
  static bool greeted = false;
  static char line[96];
  static int n = 0;
  static uint32_t lastLive = 0, lastWeb = 0;

  if (!greeted && Serial) {
    delay(150);
    help();
    greeted = true;
  }
  if (!digitalRead(BTN_KEY) || !digitalRead(BTN_STOP)) {
    liveOn = false;
    releaseAll();
    say("NUT: da nha luc.");
    delay(300);
  }
  if (webOn && millis() - lastWeb > 160) {
    lastWeb = millis();
    int p[N];
    for (int i = 0; i < N; i++) p[i] = readPos(J[i].id);
    say("@P %d %d %d %d %d %d %d %d %d", p[0], p[1], p[2], J[0].zero, J[1].zero, J[2].zero, J[0].sign, J[1].sign, J[2].sign);
  }
  if (liveOn && millis() - lastLive > 200) {
    lastLive = millis();
    printPos(false);
  }
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (liveOn) { liveOn = false; say("live TAT"); n = 0; continue; }
    if (ch == '\n' || ch == '\r') {
      line[n] = 0;
      n = 0;
      handle(line);
    } else if (n < (int)sizeof(line) - 1) line[n++] = ch;
  }
}
