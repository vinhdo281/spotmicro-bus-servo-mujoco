#include "ui.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define RGB(c) ((uint16_t)((((c) >> 8) & 0xF800) | (((c) >> 5) & 0x07E0) | (((c) >> 3) & 0x001F)))

static const uint16_t GOOD = RGB(0x3ddc68), WARN = RGB(0xffa530), ERR = RGB(0xff4d4d), MUTED = RGB(0x8a94a6),
                      TXT = RGB(0xe8ecf2), ACC = RGB(0x40c4ff), BLACK = 0, WHITE = 0xFFFF,
                      CARD = RGB(0x1a212b), LINE = RGB(0x3a4656), DIM = RGB(0x2a3442), BODY = RGB(0x1d2530);

static const char *const LEG[4] = {"FL", "FR", "RL", "RR"};
static const char *const JOINT[3] = {"VAI", "HONG", "GOI"};
static const char JOINT1[3] = {'V', 'H', 'G'};

// ---------- tien ich ----------
static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static int iround(float v) { return (int)lroundf(v); }

static int textW(const char *s, int size) { return (int)strlen(s) * 6 * size - size; }
static void text(Adafruit_GFX &g, int x, int y, uint16_t c, int size, const char *s) {
  g.setTextSize(size);
  g.setTextColor(c);
  g.setCursor(x, y);
  g.print(s);
}
static void ctext(Adafruit_GFX &g, int cx, int y, uint16_t c, int size, const char *s) {
  text(g, cx - textW(s, size) / 2, y, c, size, s);
}
static void rtext(Adafruit_GFX &g, int rx, int y, uint16_t c, int size, const char *s) {
  text(g, rx - textW(s, size), y, c, size, s);
}
static void thick(Adafruit_GFX &g, int x0, int y0, int x1, int y1, uint16_t c) {
  static const int8_t o[5][2] = {{0, 0}, {1, 0}, {0, 1}, {-1, 0}, {0, -1}};
  for (auto &d : o) g.drawLine(x0 + d[0], y0 + d[1], x1 + d[0], y1 + d[1], c);
}

struct Str { char s[32]; operator const char *() const { return s; } };

// so co dau, khong bao gio in "-0"
static Str sgn(float v, int d) {
  Str r;
  if (fabsf(v) < 0.5f * powf(10, -d)) v = 0;
  snprintf(r.s, sizeof(r.s), "%+.*f", d, v);
  return r;
}
static Str voltStr(float v, int d) {
  Str r;
  if (v > 0) snprintf(r.s, sizeof(r.s), "%.*fV", d, v);
  else snprintf(r.s, sizeof(r.s), "--V");
  return r;
}
static Str numStr(float v, const char *suffix) {   // v < 0 = chua co
  Str r;
  if (v < 0) snprintf(r.s, sizeof(r.s), "--%s", suffix);
  else snprintf(r.s, sizeof(r.s), "%.0f%s", v, suffix);
  return r;
}
static Str upStr(uint32_t s) {
  Str r;
  snprintf(r.s, sizeof(r.s), "%02u:%02u", (unsigned)(s / 60 % 100), (unsigned)(s % 60));
  return r;
}

static int pct(float v) { return v > 0 ? iround(clampf((v - 6.4f) / 2.0f * 100, 0, 100)) : 0; }
static uint16_t voltCol(float v) { return v <= 0 ? MUTED : v < 6.8f ? ERR : v < 7.2f ? WARN : GOOD; }
static uint16_t servoCol(const Servo &s) {
  if (s.state == SV_UNKNOWN) return MUTED;
  if (s.state == SV_LOST || s.temp >= 65) return ERR;
  return s.temp >= 55 ? WARN : GOOD;
}
static uint16_t tiltCol(float v) { return fabsf(v) > 25 ? ERR : fabsf(v) > 10 ? WARN : TXT; }
static uint16_t modeCol(Mode m) {
  switch (m) {
    case M_WALK: return GOOD;
    case M_CALIB: return RGB(0xffe14d);
    case M_RECOVER: return WARN;
    case M_FAULT: return ERR;
    default: return ACC;
  }
}
static bool blink(const UiState &u) { return (u.ms / 330) % 2 == 0; }

// nhiet cao nhat trong cac servo dang song; -1 neu chua co
static float maxTemp(const Telemetry &t) {
  float m = -1;
  for (const Servo &s : t.servo)
    if (s.state == SV_OK && s.temp > m) m = s.temp;
  return m;
}
static uint16_t tempCol(float v) { return v < 0 ? MUTED : v >= 65 ? ERR : v >= 55 ? WARN : GOOD; }

static bool alertMsg(const Telemetry &t, const UiState &u, char *m, size_t n, uint16_t &c) {
  c = ERR;
  if (u.stale) { snprintf(m, n, "MAT DU LIEU"); return true; }
  if (t.note[0]) { if (t.mode != M_FAULT) c = WARN; snprintf(m, n, "%s", t.note); return true; }
  for (int i = 0; i < 12; i++)
    if (t.servo[i].state == SV_LOST) { snprintf(m, n, "MAT SERVO %s-%s", LEG[i / 3], JOINT[i % 3]); return true; }
  if (t.mode == M_RECOVER) { c = WARN; snprintf(m, n, "NGA! DANG DUNG DAY"); return true; }
  for (int i = 0; i < 12; i++)
    if (t.servo[i].state == SV_OK && t.servo[i].temp >= 65) {
      snprintf(m, n, "NONG %s-%s %.0fC", LEG[i / 3], JOINT[i % 3], t.servo[i].temp);
      return true;
    }
  if (t.volt > 0 && t.volt < 6.8f) { snprintf(m, n, "PIN YEU - SAC NGAY"); return true; }
  if (t.mode == M_FAULT) { snprintf(m, n, "LOI HE THONG"); return true; }
  return false;
}
static bool banner(Adafruit_GFX &g, const Telemetry &t, const UiState &u, int y) {
  char m[32];
  uint16_t c;
  if (!alertMsg(t, u, m, sizeof(m), c)) return false;
  bool on = blink(u);
  int size = strlen(m) > 19 ? 1 : 2;
  g.fillRoundRect(2, y, g.width() - 4, 24, 4, on ? c : RGB(0x3a1010));
  ctext(g, g.width() / 2, y + (size == 2 ? 5 : 8), on ? BLACK : WHITE, size, m);
  return true;
}
static void demoTag(Adafruit_GFX &g, const UiState &u, int x, int y) {
  if (!u.demo) return;
  g.fillRect(x, y, 27, 11, BLACK);
  text(g, x + 2, y + 2, WHITE, 1, "DEMO");
}

static void spark(Adafruit_GFX &g, const UiState &u, int x, int y, int w, int h, float Sample::*key,
                  float lo, float hi, uint16_t col) {
  auto X = [&](int k) { return x + iround((w - 1) * (float)(k + HIST_LEN - u.histN) / (HIST_LEN - 1)); };
  auto Y = [&](float v) { return y + h - 1 - iround((h - 1) * clampf((v - lo) / (hi - lo), 0, 1)); };
  for (int i = 1; i < u.histN; i++)
    g.drawLine(X(i - 1), Y(u.hist[i - 1].*key), X(i), Y(u.hist[i].*key), col);
}

// ---------- A: the so lieu ----------
static void drawCards(Adafruit_GFX &g, const Telemetry &t, const UiState &u) {
  char b[48];
  g.fillScreen(RGB(0x0f1419));
  g.fillRect(0, 0, 240, 28, modeCol(t.mode));
  text(g, 8, 7, BLACK, 2, MODE_NAME[t.mode]);
  snprintf(b, sizeof(b), "%dHz", t.hz);
  rtext(g, 232, 6, BLACK, 1, b);
  rtext(g, 232, 16, BLACK, 1, upStr(t.upSec));
  demoTag(g, u, 140, 9);

  g.fillRoundRect(4, 32, 114, 48, 5, CARD);
  text(g, 10, 37, MUTED, 1, "PIN 2S");
  snprintf(b, sizeof(b), "%d%%", pct(t.volt));
  rtext(g, 112, 37, voltCol(t.volt), 1, b);
  text(g, 10, 49, voltCol(t.volt), 2, voltStr(t.volt, 2));
  g.drawRect(10, 69, 102, 7, LINE);
  g.fillRect(11, 70, pct(t.volt), 5, voltCol(t.volt));

  g.fillRoundRect(122, 32, 114, 48, 5, CARD);
  text(g, 128, 42, MUTED, 1, "ROLL");
  rtext(g, 230, 38, tiltCol(t.roll), 2, sgn(t.roll, 1));
  text(g, 128, 63, MUTED, 1, "PITCH");
  rtext(g, 230, 59, tiltCol(t.pitch), 2, sgn(t.pitch, 1));

  g.fillRoundRect(4, 84, 232, 134, 5, CARD);
  text(g, 10, 90, MUTED, 1, "SERVO C");
  for (int c = 0; c < 4; c++) ctext(g, 66 + c * 48, 90, ACC, 1, LEG[c]);
  for (int j = 0; j < 3; j++) {
    int y = 103 + j * 38;
    text(g, 10, y + 8, MUTED, 1, JOINT[j]);
    for (int c = 0; c < 4; c++) {
      const Servo &s = t.servo[c * 3 + j];
      uint16_t col = servoCol(s);
      bool bad = col == ERR || col == WARN;
      int x = 44 + c * 48;
      g.fillRoundRect(x, y, 44, 34, 4, col == ERR ? RGB(0x4a1518) : col == WARN ? RGB(0x4a3210) : RGB(0x232c38));
      ctext(g, x + 22, y + 6, bad ? col : TXT, 2, s.state == SV_OK ? (const char *)numStr(s.temp, "") : "--");
      g.fillRect(x + 4, y + 26, 36, 3, RGB(0x0b0f14));
      if (s.state == SV_OK && s.load >= 0)
        g.fillRect(x + 4, y + 26, iround(36 * clampf(s.load, 0, 100) / 100), 3, s.load > 75 ? ERR : col);
    }
  }

  if (!banner(g, t, u, 214)) {
    g.fillRoundRect(4, 222, 232, 16, 4, CARD);
    snprintf(b, sizeof(b), "vx%s vy%s wz%s", sgn(t.vx, 2).s, sgn(t.vy, 2).s, sgn(t.wz, 1).s);
    text(g, 9, 226, TXT, 1, b);
    const bool link[3] = {t.imu, t.bus, t.ppo};
    const char *const n[3] = {"I", "B", "N"};
    for (int i = 0; i < 3; i++) {
      g.fillCircle(192 + i * 16, 229, 6, link[i] ? GOOD : ERR);
      text(g, 190 + i * 16, 226, BLACK, 1, n[i]);
    }
  }
  if (g.height() > 240) {
    g.fillRoundRect(4, 242, 232, 74, 5, CARD);
    text(g, 10, 247, GOOD, 1, "PIN");
    text(g, 40, 247, WARN, 1, "NHIET MAX");
    rtext(g, 230, 247, WARN, 1, numStr(maxTemp(t), "C"));
    spark(g, u, 10, 258, 220, 52, &Sample::volt, 6.4f, 8.4f, GOOD);
    spark(g, u, 10, 258, 220, 52, &Sample::temp, 30, 80, WARN);
  }
}

// ---------- B: cho nhin tu tren ----------
static void drawTopView(Adafruit_GFX &g, const Telemetry &t, const UiState &u) {
  char b[48];
  g.fillScreen(BLACK);
  int extra = g.height() - 240;
  g.fillRoundRect(4, 3, 96, 20, 10, modeCol(t.mode));
  ctext(g, 52, 6, BLACK, 2, MODE_NAME[t.mode]);
  rtext(g, 206, 6, voltCol(t.volt), 2, voltStr(t.volt, 1));
  g.drawRect(212, 5, 22, 14, MUTED);
  g.fillRect(234, 9, 2, 6, MUTED);
  g.fillRect(214, 7, 18 * pct(t.volt) / 100, 10, voltCol(t.volt));
  demoTag(g, u, 110, 8);

  int oy = 28 + extra / 8;
  g.fillRoundRect(92, oy + 22, 56, 128, 12, BODY);
  g.fillRoundRect(104, oy + 4, 32, 22, 8, RGB(0x2b3646));
  g.fillCircle(112, oy + 12, 2, ACC);
  g.fillCircle(128, oy + 12, 2, ACC);

  int cx = 120, cy = oy + 86;
  g.drawCircle(cx, cy, 22, LINE);
  g.drawCircle(cx, cy, 8, LINE);
  g.drawFastHLine(cx - 22, cy, 45, DIM);
  g.drawFastVLine(cx, cy - 22, 45, DIM);
  float tilt = fmaxf(fabsf(t.roll), fabsf(t.pitch));
  g.fillCircle(iround(cx + clampf(t.roll * 1.2f, -18, 18)), iround(cy + clampf(t.pitch * 1.2f, -18, 18)), 5,
               tilt > 25 ? ERR : tilt > 10 ? WARN : GOOD);
  snprintf(b, sizeof(b), "R%s", sgn(t.roll, 0).s);
  ctext(g, cx, oy + 114, TXT, 1, b);
  snprintf(b, sizeof(b), "P%s", sgn(t.pitch, 0).s);
  ctext(g, cx, oy + 126, TXT, 1, b);

  for (int i = 0; i < 4; i++) {
    bool left = i % 2 == 0, front = i < 2;
    int d = left ? -1 : 1;
    const Servo *s = &t.servo[i * 3];
    int sx = 120 + d * 30, sy = oy + (front ? 40 : 132);
    int swing = s[1].state == SV_OK ? iround(clampf((s[1].angle - 42) * 0.7f, -16, 16)) : 0;
    int kx = sx + d * 18, ky = sy + (int)(swing * 0.4f), fx = kx + d * 14, fy = ky + 14 + (int)(swing * 0.3f);
    thick(g, sx, sy, kx, ky, servoCol(s[1]));
    thick(g, kx, ky, fx, fy, servoCol(s[2]));
    g.fillCircle(sx, sy, 6, servoCol(s[0]));
    g.fillCircle(kx, ky, 5, servoCol(s[1]));
    g.fillCircle(fx, fy, 4, servoCol(s[2]));
    int x = left ? 3 : 185, y = oy + (front ? 6 : 98);
    text(g, x, y, ACC, 2, LEG[i]);
    for (int j = 0; j < 3; j++) {
      int yy = y + 20 + j * 10;
      char jn[2] = {JOINT1[j], 0};
      text(g, x, yy, MUTED, 1, jn);
      if (s[j].state == SV_LOST) snprintf(b, sizeof(b), "MAT!");
      else snprintf(b, sizeof(b), "%sC %s%%", numStr(s[j].temp, "").s, numStr(s[j].load, "").s);
      uint16_t col = servoCol(s[j]);
      text(g, x + 10, yy, col == GOOD ? TXT : col, 1, b);
    }
  }

  if (extra > 0) {
    text(g, 8, oy + 162, MUTED, 1, "LOG");
    for (int i = 0; i < u.logN && i < 4; i++) text(g, 8, oy + 174 + i * 11, i ? MUTED : TXT, 1, u.log[i]);
  }
  if (!banner(g, t, u, g.height() - 27)) {
    int y = g.height() - 30;
    g.drawFastHLine(0, y, 240, DIM);
    snprintf(b, sizeof(b), "TIEN %s m/s", sgn(t.vx, 2).s);
    text(g, 6, y + 7, TXT, 1, b);
    snprintf(b, sizeof(b), "XOAY %s rad/s", sgn(t.wz, 2).s);
    text(g, 6, y + 19, TXT, 1, b);
    snprintf(b, sizeof(b), "%dHz  %s", t.hz, upStr(t.upSec).s);
    rtext(g, 234, y + 7, MUTED, 1, b);
    text(g, 162, y + 19, t.imu ? GOOD : ERR, 1, "IMU");
    text(g, 186, y + 19, t.bus ? GOOD : ERR, 1, "BUS");
    text(g, 210, y + 19, t.ppo ? GOOD : ERR, 1, "PPO");
  }
}

// ---------- C: HUD chan troi nhan tao ----------
static void drawHud(Adafruit_GFX &g, const Telemetry &t, const UiState &u) {
  char b[48];
  int hh = g.height() - 72, cx = 120, cy = hh / 2 + 8;
  float r = -t.roll * (float)M_PI / 180, co = cosf(r), si = sinf(r), off = t.pitch * 2.2f;
  g.fillRect(0, 0, 240, hh, RGB(0x1565c0));
  for (int x = 0; x < 240; x++) {
    float y0 = 0, y1 = hh;
    if (fabsf(co) > 0.02f) {
      float yl = cy + (off + (x - cx) * si) / co;
      if (co > 0) y0 = clampf(yl, 0, hh);
      else y1 = clampf(yl, 0, hh);
    } else if ((x - cx) * (-si) < off) {
      y1 = 0;
    }
    int a = iround(y0), z = iround(y1);
    if (z > a) g.drawFastVLine(x, a, z - a, RGB(0x6d4420));
    if (a > 0 && a < hh) g.drawFastVLine(x, a - 1, 2, WHITE);
  }
  const uint16_t tick = RGB(0xd8e2f0);
  for (int d : {-20, -10, 10, 20}) {
    float k = off - d * 2.2f, ox = cx - k * si, oy = cy + k * co;
    int w = (d == 20 || d == -20) ? 34 : 20;
    if (oy > 34 && oy < hh - 8 && ox > -60 && ox < 300) {
      g.drawLine(iround(ox - co * w), iround(oy - si * w), iround(ox + co * w), iround(oy + si * w), tick);
      snprintf(b, sizeof(b), "%d", d < 0 ? -d : d);
      text(g, iround(ox + co * (w + 4)), iround(oy + si * (w + 4)) - 3, tick, 1, b);
    }
  }
  const uint16_t mark = RGB(0xffe14d);
  g.fillRect(cx - 52, cy - 1, 30, 3, mark);
  g.fillRect(cx + 22, cy - 1, 30, 3, mark);
  g.fillCircle(cx, cy, 3, mark);

  g.fillRect(0, 0, 90, 26, BLACK);
  text(g, 4, 6, modeCol(t.mode), 2, MODE_NAME[t.mode]);
  g.fillRect(156, 0, 84, 26, BLACK);
  rtext(g, 236, 6, voltCol(t.volt), 2, voltStr(t.volt, 2));
  demoTag(g, u, 110, 4);
  g.fillRect(0, hh - 20, 66, 20, BLACK);
  snprintf(b, sizeof(b), "R%s", sgn(t.roll, 0).s);
  text(g, 4, hh - 17, TXT, 2, b);
  g.fillRect(174, hh - 20, 66, 20, BLACK);
  snprintf(b, sizeof(b), "P%s", sgn(t.pitch, 0).s);
  rtext(g, 236, hh - 17, TXT, 2, b);
  banner(g, t, u, 32);

  g.fillRect(0, hh, 240, 72, BLACK);
  for (int i = 0; i < 12; i++) {
    const Servo &s = t.servo[i];
    const int H = 38;
    int x = 6 + i * 15 + (i / 3) * 6;
    g.fillRect(x, hh + 4, 11, H, BODY);
    int k = 0;
    if (s.state == SV_OK) k = iround(H * clampf((s.temp - 20) / 60, 0, 1));
    if (s.state == SV_OK && k < 2) k = 2;
    if (s.state == SV_LOST && blink(u)) k = H;
    if (k > 0) g.fillRect(x, hh + 4 + H - k, 11, k, servoCol(s));
  }
  for (int i = 0; i < 4; i++) ctext(g, 27 + i * 51, hh + 45, MUTED, 1, LEG[i]);
  snprintf(b, sizeof(b), "vx%s wz%s", sgn(t.vx, 2).s, sgn(t.wz, 1).s);
  text(g, 6, hh + 60, TXT, 1, b);
  float m = maxTemp(t);
  snprintf(b, sizeof(b), "MAX %s %dHz", numStr(m, "C").s, t.hz);
  rtext(g, 234, hh + 60, tempCol(m) == GOOD ? MUTED : tempCol(m), 1, b);
}

// ---------- D: nhieu trang, chu to ----------
static void drawPages(Adafruit_GFX &g, const Telemetry &t, const UiState &u) {
  char b[48];
  const char *const title[PAGE_COUNT] = {"TONG QUAN", "12 SERVO", "IMU"};
  bool tall = g.height() > 240;
  int page = u.page % PAGE_COUNT;
  g.fillScreen(BLACK);
  text(g, 6, 5, ACC, 2, title[page]);
  for (int i = 0; i < PAGE_COUNT; i++) {
    if (i == page) g.fillCircle(202 + i * 14, 12, 4, ACC);
    else g.drawCircle(202 + i * 14, 12, 4, MUTED);
  }
  demoTag(g, u, 160, 7);
  g.drawFastHLine(0, 24, 240, DIM);

  if (page == 0) {
    ctext(g, 120, 36, modeCol(t.mode), 4, MODE_NAME[t.mode]);
    ctext(g, 120, 80, voltCol(t.volt), 6, voltStr(t.volt, 2));
    g.drawRect(20, 134, 200, 12, LINE);
    g.fillRect(22, 136, 196 * pct(t.volt) / 100, 8, voltCol(t.volt));
    float m = maxTemp(t);
    int on = 0;
    for (const Servo &s : t.servo) on += s.state == SV_OK;
    text(g, 8, 156, MUTED, 2, "NHIET MAX");
    rtext(g, 232, 156, tempCol(m), 2, numStr(m, " C"));
    text(g, 8, 178, MUTED, 2, "SERVO");
    snprintf(b, sizeof(b), "%d/12", on);
    rtext(g, 232, 178, on == 12 ? GOOD : ERR, 2, b);
    text(g, 8, 200, MUTED, 2, "VONG LAP");
    snprintf(b, sizeof(b), "%d Hz", t.hz);
    rtext(g, 232, 200, t.hz > 0 ? GOOD : MUTED, 2, b);
    if (tall)
      for (int i = 0; i < u.logN; i++) text(g, 8, 228 + i * 11, i ? MUTED : TXT, 1, u.log[i]);
  } else if (page == 1) {
    int rh = tall ? 21 : 16, y0 = tall ? 44 : 28;
    if (tall) text(g, 6, 30, MUTED, 1, "SERVO        GOC  NHIET  TAI");
    for (int i = 0; i < 12; i++) {
      const Servo &s = t.servo[i];
      int y = y0 + i * rh;
      if ((i / 3) % 2) g.fillRect(0, y - 1, 240, rh, RGB(0x10161e));
      uint16_t c = servoCol(s);
      snprintf(b, sizeof(b), "%s-%c", LEG[i / 3], JOINT1[i % 3]);
      text(g, 4, y, c == GOOD ? ACC : c, 2, b);
      if (s.state == SV_LOST) { text(g, 70, y, blink(u) ? ERR : RGB(0x5a1c1c), 2, "MAT KET NOI"); continue; }
      if (s.state == SV_UNKNOWN) { text(g, 70, y, MUTED, 2, "--"); continue; }
      rtext(g, 112, y, TXT, 2, sgn(s.angle, 0));
      rtext(g, 166, y, c == GOOD ? TXT : c, 2, numStr(s.temp, "C"));
      rtext(g, 232, y, s.load > 75 ? ERR : TXT, 2, numStr(s.load, "%"));
    }
  } else {
    int h = tall ? 90 : 64;
    float Sample::*const key[2] = {&Sample::roll, &Sample::pitch};
    for (int k = 0; k < 2; k++) {
      int y = 30 + k * (h + 24);
      uint16_t col = k ? WARN : GOOD;
      text(g, 6, y, MUTED, 2, k ? "PITCH" : "ROLL");
      rtext(g, 234, y, col, 2, sgn(k ? t.pitch : t.roll, 1));
      g.drawRect(4, y + 20, 232, h, DIM);
      for (int x = 8; x < 232; x += 8) g.drawPixel(x, y + 20 + h / 2, MUTED);
      float range = 15;
      for (int i = 0; i < u.histN; i++)
        if (fabsf(u.hist[i].*key[k]) > 30) range = 100;
      spark(g, u, 6, y + 22, 228, h - 4, key[k], -range, range, col);
    }
    snprintf(b, sizeof(b), "yaw %s d/s   vx %s", sgn(t.yawRate, 0).s, sgn(t.vx, 2).s);
    text(g, 6, 30 + 2 * h + 52, TXT, 1, b);
  }
  // trang 12 servo tren man 240: dat banner len tieu de de khong che hang cuoi
  banner(g, t, u, (page == 1 && !tall) ? 0 : g.height() - 26);
}

// ---------- giao dien chung ----------
void uiAddSample(UiState &u, const Telemetry &t) {
  if (u.histN == HIST_LEN) {
    memmove(u.hist, u.hist + 1, (HIST_LEN - 1) * sizeof(Sample));
    u.histN--;
  }
  u.hist[u.histN++] = {t.roll, t.pitch, t.volt, maxTemp(t)};
}

void uiAddLog(UiState &u, const Telemetry &t, const char *msg) {
  memmove(u.log[1], u.log[0], sizeof(u.log[0]) * 5);
  snprintf(u.log[0], sizeof(u.log[0]), "%s %s", upStr(t.upSec).s, msg);
  if (u.logN < 6) u.logN++;
}

void uiDraw(Adafruit_GFX &g, const Telemetry &t, const UiState &u, Style style) {
  g.setTextWrap(false);
  switch (style) {
    case STYLE_TOPVIEW: drawTopView(g, t, u); break;
    case STYLE_HUD: drawHud(g, t, u); break;
    case STYLE_PAGES: drawPages(g, t, u); break;
    default: drawCards(g, t, u); break;
  }
}
