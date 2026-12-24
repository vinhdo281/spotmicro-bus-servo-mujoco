#include <Arduino.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7789.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include "screen.h"
#include "state.h"

static_assert(TFT_CS <= 127 && TFT_DC <= 127 && TFT_RST <= 127,
              "TFT_CS/DC/RST phai la chan khong co analog (vd PB13..PB15)");

static Adafruit_ST7789 tft(&SPI, TFT_CS, TFT_DC, TFT_RST);
static GFXcanvas16 *canvas = nullptr;

static const uint16_t BLACK = 0x0000;
static const uint16_t WHITE = 0xFFFF;
static const uint16_t BG    = 0x0842;   // Xam xanh dam
static const uint16_t CARD  = 0x18E4;   // Nen the
static const uint16_t LINE  = 0x39E7;
static const uint16_t MUTED = 0x8C71;
static const uint16_t ACC   = 0x3EDF;   // Xanh duong sang
static const uint16_t GOOD  = 0x3EE8;   // Xanh la
static const uint16_t WARN  = 0xFD20;   // Cam
static const uint16_t ERR   = 0xF986;   // Do
static const uint16_t SKY   = 0x132F;
static const uint16_t EARTH = 0x6224;

static const float PER_DEG = 2000.0f / 270.0f;

static float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
static bool online(const JointSlot &s) { return s.seenMs && (millis() - s.seenMs < 1500); }
static float toDegAbs(int counts) { return (counts - 500) / PER_DEG; }
static float toDegRel(const JointSlot &s, int counts) {
  return s.dir * (counts - (int)s.zero) / PER_DEG;
}

static void txt(int x, int y, int size, uint16_t col, const char *fmt, ...) {
  char b[56];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof(b), fmt, ap);
  va_end(ap);
  canvas->setTextSize(size);
  canvas->setTextColor(col);
  canvas->setCursor(x, y);
  canvas->print(b);
}

static void rtxt(int rx, int y, int size, uint16_t col, const char *fmt, ...) {
  char b[56];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof(b), fmt, ap);
  va_end(ap);
  int w = (int)strlen(b) * 6 * size - size;
  canvas->setTextSize(size);
  canvas->setTextColor(col);
  canvas->setCursor(rx - w, y);
  canvas->print(b);
}

static const char *modeName(TestMode m) {
  switch (m) {
    case TM_IDLE:   return "RANH";
    case TM_SWEEP:  return "CHECK";
    case TM_GAIT:   return "BUOC";
    case TM_TILT:   return "CAN MPU";
    case TM_JOG:    return "JOG";
    case TM_HOME:   return "VE 0";
    case TM_BRIDGE: return "BRIDGE";
    case TM_FAULT:  return "LOI";
  }
  return "?";
}

static uint16_t modeColor(TestMode m) {
  switch (m) {
    case TM_IDLE:   return ACC;
    case TM_GAIT:   return GOOD;
    case TM_TILT:   return GOOD;
    case TM_SWEEP:
    case TM_JOG:
    case TM_HOME:   return WARN;
    case TM_BRIDGE: return MUTED;
    case TM_FAULT:  return ERR;
  }
  return ACC;
}

static void drawHorizon(int x0, int y0, int w, int h, float rollDeg, float pitchDeg, bool showTicks) {
  int cx = x0 + w / 2, cy = y0 + h / 2;
  float r = -rollDeg * 0.01745329f;
  float co = cosf(r), si = sinf(r);
  float off = pitchDeg * (showTicks ? 1.8f : 0.8f);
  for (int dx = 0; dx < w; dx++) {
    int x = x0 + dx;
    float yTop = y0, yBot = y0 + h;
    if (fabsf(co) > 0.03f) {
      float yl = cy + (off + (x - cx) * si) / co;
      float ySkyEnd = clampf(yl, yTop, yBot);
      int ys = (int)lroundf(ySkyEnd);
      if (co > 0) {
        if (ys > y0) canvas->drawFastVLine(x, y0, ys - y0, SKY);
        if (y0 + h > ys) canvas->drawFastVLine(x, ys, y0 + h - ys, EARTH);
      } else {
        if (ys > y0) canvas->drawFastVLine(x, y0, ys - y0, EARTH);
        if (y0 + h > ys) canvas->drawFastVLine(x, ys, y0 + h - ys, SKY);
      }
      if (ys > y0 && ys < y0 + h - 1) canvas->drawFastVLine(x, ys, 2, WHITE);
    } else {
      bool groundTop = ((x - cx) * (-si) < off);
      canvas->drawFastVLine(x, y0, h, groundTop ? EARTH : SKY);
    }
  }
  if (showTicks) {
    for (int d = -20; d <= 20; d += 10) {
      if (d == 0) continue;
      float k = off - d * 1.8f;
      int ox = (int)lroundf(cx - k * si), oy = (int)lroundf(cy + k * co);
      int hw = (abs(d) == 20) ? 26 : 16;
      if (oy > y0 + 10 && oy < y0 + h - 10) {
        canvas->drawLine((int)(ox - co * hw), (int)(oy - si * hw),
                         (int)(ox + co * hw), (int)(oy + si * hw), WHITE);
      }
    }
  }
  canvas->fillRect(cx - 18, cy - 1, 12, 3, WARN);
  canvas->fillRect(cx + 6, cy - 1, 12, 3, WARN);
  canvas->fillCircle(cx, cy, 2, WARN);
  canvas->drawRect(x0, y0, w, h, LINE);
}

static void drawHeader() {
  canvas->fillRect(0, 0, 240, 22, modeColor(g_bench.mode));
  txt(5, 4, 2, BLACK, "%s", modeName(g_bench.mode));
  txt(88, 7, 1, BLACK, "%s", g_bench.sideLabel);
  if (g_bench.volt > 0) rtxt(235, 4, 2, BLACK, "%.1fV", g_bench.volt);
  else rtxt(235, 7, 1, BLACK, "%us", (unsigned)g_bench.upSec);
}

static const char *roleShort(int r) { return r == 0 ? "V" : r == 1 ? "H" : r == 2 ? "G" : "?"; }

static void drawJointCell(const JointSlot &s, int x, int y, int w, int h) {
  bool on = online(s);
  uint16_t border = !on ? ERR : s.torque == 1 ? WARN : s.active ? ACC : LINE;
  canvas->fillRoundRect(x, y, w, h, 4, CARD);
  canvas->drawRoundRect(x, y, w, h, 4, border);

  if (s.legIdx >= 0 && s.role >= 0) {
    txt(x + 4, y + 3, 1, ACC, "%s-%s #%d", s.legIdx == 0 ? "T" : "S", roleShort(s.role), s.id);
  } else {
    txt(x + 4, y + 3, 1, ACC, "ID %d", s.id);
  }
  rtxt(x + w - 4, y + 3, 1, on ? GOOD : ERR, on ? "OK" : "MAT");

  if (s.pos >= 0) {
    float degRel = toDegRel(s, s.pos);
    txt(x + 4, y + 14, 2, on ? WHITE : MUTED, "%+.0f", degRel);
    uint16_t tCol = s.tempC >= 65.0f ? ERR : s.tempC >= 55.0f ? WARN : MUTED;
    if (s.tempF >= 0) rtxt(x + w - 4, y + 18, 1, tCol, "%.0fF", s.tempF);
    else rtxt(x + w - 4, y + 18, 1, MUTED, "--F");
  } else {
    txt(x + 4, y + 14, 2, MUTED, "--");
  }

  // Thanh vi tri 0..270
  int bx = x + 4, bw = w - 8, by = y + h - 8;
  canvas->fillRect(bx, by, bw, 4, BLACK);
  if (s.pos >= 0) {
    int px = constrain((s.pos - 500) * bw / 2000, 0, bw);
    canvas->fillRect(bx, by, px, 4, ACC);
  }
  int zx = constrain(((int)s.zero - 500) * (bw - 2) / 2000, 0, bw - 2);
  canvas->fillRect(bx + zx, by - 1, 2, 6, MUTED);
  if (s.target >= 0) {
    int tx = constrain((s.target - 500) * (bw - 2) / 2000, 0, bw - 2);
    canvas->fillRect(bx + tx, by - 1, 2, 6, WARN);
  }
}

static void drawPageBench() {
  // Khung MPU phia tren (y: 25..78)
  canvas->fillRoundRect(4, 25, 232, 52, 4, CARD);
  if (g_bench.imu.ok) {
    drawHorizon(8, 29, 64, 44, g_bench.imu.rollDeg, g_bench.imu.pitchDeg, false);
    uint16_t rc = fabsf(g_bench.imu.rollDeg) > 25 ? ERR : fabsf(g_bench.imu.rollDeg) > 10 ? WARN : WHITE;
    uint16_t pc = fabsf(g_bench.imu.pitchDeg) > 25 ? ERR : fabsf(g_bench.imu.pitchDeg) > 10 ? WARN : WHITE;
    txt(78, 30, 2, rc, "R%+5.1f", g_bench.imu.rollDeg);
    txt(162, 30, 2, pc, "P%+5.1f", g_bench.imu.pitchDeg);
    txt(78, 52, 1, MUTED, "Gz %+5.1fd/s  |a| %.2fg", g_bench.imu.yawRateDps, g_bench.imu.accelG);
    txt(78, 64, 1, g_bench.imu.calDone ? GOOD : WARN,
        "IMU %dHz %s", g_bench.imu.hz, g_bench.imu.calDone ? "CAL OK" : "CHUA CAL");
  } else {
    txt(12, 34, 2, ERR, "LOI MPU6500");
    txt(12, 56, 1, MUTED, "Kiem tra PB6=SCL PB7=SDA AD0=GND");
  }

  // Luoi servo phia duoi (y: 81..218)
  if (g_bench.count == 0) {
    canvas->fillRoundRect(4, 82, 232, 134, 4, CARD);
    txt(16, 98, 2, WARN, "CHUA THAY SERVO");
    txt(16, 126, 1, WHITE, "Dang quet ID 0..20 tren PA9/PA10...");
    txt(16, 144, 1, MUTED, "- Kiem tra nguon 6-8.4V & GND chung");
    txt(16, 160, 1, MUTED, "- PA9--[1k]--+--Tin hieu | PA10--+");
    txt(16, 176, 1, MUTED, "- Serial USB 115200: go 'scan' / 'help'");
  } else {
    int showIdx[6];
    int nShow = 0;
    for (int i = 0; i < g_bench.count && nShow < 6; i++)
      if (g_bench.s[i].active) showIdx[nShow++] = i;
    if (nShow == 0) {
      for (int i = 0; i < g_bench.count && nShow < 6; i++) showIdx[nShow++] = i;
    }
    int cols = (nShow <= 3) ? nShow : 3;
    if (cols < 1) cols = 1;
    int rows = (nShow + cols - 1) / cols;
    int gap = 4;
    int cw = (232 - (cols - 1) * gap) / cols;
    int ch = (134 - (rows - 1) * gap) / rows;
    if (ch > 66 && rows == 1) ch = 66;
    for (int k = 0; k < nShow; k++) {
      int r = k / cols, c = k % cols;
      drawJointCell(g_bench.s[showIdx[k]], 4 + c * (cw + gap), 82 + r * (ch + gap), cw, ch);
    }
  }

  // Dong trang thai cuoi man (y: 221..238)
  bool hasNote = g_bench.note[0] && (g_bench.noteUntilMs == 0 || millis() < g_bench.noteUntilMs);
  if (g_bench.mode != TM_IDLE && g_bench.mode != TM_BRIDGE) {
    canvas->fillRoundRect(4, 220, 232, 18, 3, ERR);
    txt(16, 225, 1, WHITE, "NHAN KEY (PA0) HOAC PB12 DE NHA LUC");
  } else if (hasNote) {
    canvas->fillRoundRect(4, 220, 232, 18, 3, WARN);
    txt(10, 225, 1, BLACK, "%s", g_bench.note);
  } else {
    canvas->fillRoundRect(4, 220, 232, 18, 3, CARD);
    txt(8, 225, 1, MUTED, "KEY: doi trang | Giu KEY: check | PB12: tat");
  }
}

static void drawPageMpu() {
  drawHorizon(4, 26, 232, 114, g_bench.imu.rollDeg, g_bench.imu.pitchDeg, true);
  txt(10, 32, 2, WHITE, "R %+5.1f", g_bench.imu.rollDeg);
  rtxt(230, 32, 2, WHITE, "P %+5.1f", g_bench.imu.pitchDeg);
  txt(10, 124, 1, WHITE, "KF: R%+5.1f P%+5.1f", g_bench.imu.kfRollDeg, g_bench.imu.kfPitchDeg);
  rtxt(230, 124, 1, g_bench.imu.ok ? GOOD : ERR, "%s %dHz", g_bench.imu.ok ? "OK" : "ERR", g_bench.imu.hz);

  canvas->fillRoundRect(4, 144, 232, 92, 4, CARD);
  txt(10, 150, 1, ACC, "ACC  (m/s2): %+6.2f %+6.2f %+6.2f", g_bench.imu.acc[0], g_bench.imu.acc[1], g_bench.imu.acc[2]);
  txt(10, 165, 1, ACC, "GYRO (d/s) : %+6.1f %+6.1f %+6.1f",
      g_bench.imu.gyro[0] * 57.2958f, g_bench.imu.gyro[1] * 57.2958f, g_bench.imu.gyro[2] * 57.2958f);
  txt(10, 180, 1, WHITE, "GRAV (than): %+5.2f  %+5.2f  %+5.2f",
      g_bench.imu.grav[0], g_bench.imu.grav[1], g_bench.imu.grav[2]);
  txt(10, 195, 1, MUTED, "Chuan thang: g=(0, 0, -1), Chui mui: gx+");
  txt(10, 210, 1, WARN, "Axis map: %+d %+d %+d  (doi: 'imumap')",
      g_bench.imu.axis[0], g_bench.imu.axis[1], g_bench.imu.axis[2]);
}

static void drawPageBus() {
  canvas->fillRoundRect(4, 26, 232, 210, 4, CARD);
  txt(10, 32, 1, ACC, "ID   KHOI   GOC(0)   RAW   T(F)/V    OK");
  canvas->drawFastHLine(8, 43, 224, LINE);
  int shown = g_bench.count < 11 ? g_bench.count : 11;
  for (int i = 0; i < shown; i++) {
    const JointSlot &s = g_bench.s[i];
    int y = 48 + i * 17;
    bool on = online(s);
    uint16_t col = !on ? ERR : s.active ? WHITE : MUTED;
    char tag[8];
    if (s.legIdx >= 0 && s.role >= 0) snprintf(tag, sizeof(tag), "%s%s", s.legIdx == 0 ? "T" : "S", roleShort(s.role));
    else snprintf(tag, sizeof(tag), "--");
    txt(10, y, 1, s.active ? ACC : col, "%2d%c  %-3s", s.id, s.active ? '*' : ' ', tag);
    if (s.pos >= 0) {
      txt(68, y, 1, col, "%+6.1f  %4d %3.0fF/%.1f %lu",
          toDegRel(s, s.pos), s.pos, s.tempF >= 0 ? s.tempF : 0.0f, s.volt > 0 ? s.volt : 0.0f,
          (unsigned long)s.ok);
    } else {
      txt(68, y, 1, ERR, "MAT KET NOI        fail %lu", (unsigned long)s.fail);
    }
  }
  if (g_bench.count == 0) txt(16, 110, 2, WARN, "Chua thay ID nao");
}

static void render() {
  canvas->fillScreen(BG);
  drawHeader();
  if (g_bench.page == PG_BENCH) drawPageBench();
  else if (g_bench.page == PG_MPU) drawPageMpu();
  else drawPageBus();
}

void screenBegin() {
  pinMode(TFT_BL, OUTPUT);
  digitalWrite(TFT_BL, HIGH);
  SPI.setSCLK(TFT_SCK);
  SPI.setMOSI(TFT_MOSI);
  SPI.setMISO(TFT_MISO);
  tft.init(TFT_W, TFT_H, TFT_CS < 0 ? SPI_MODE3 : SPI_MODE0);
  tft.setSPISpeed(24000000);
  tft.setRotation(TFT_ROT);
  tft.fillScreen(BLACK);
  canvas = new GFXcanvas16(TFT_W, TFT_H);
}

void screenBootMsg(const char *line1, const char *line2) {
  tft.fillScreen(BLACK);
  tft.setTextSize(2);
  tft.setTextColor(WHITE);
  tft.setCursor(12, 84);
  tft.println(line1);
  tft.setTextColor(ACC);
  tft.setCursor(12, 114);
  tft.println(line2);
}

void screenStep() {
  static int row = TFT_H;
  static uint32_t lastFrameMs = 0;
  if (!canvas || !canvas->getBuffer()) return;
  if (row < TFT_H) {
    uint8_t *p = (uint8_t *)canvas->getBuffer() + (size_t)row * TFT_W * 2;
    int h = TFT_H - row < 8 ? TFT_H - row : 8;
    tft.startWrite();
    tft.setAddrWindow(0, row, TFT_W, h);
    SPI.transfer(p, (size_t)TFT_W * h * 2);
    tft.endWrite();
    row += h;
    return;
  }
  uint32_t ms = millis();
  if (ms - lastFrameMs < 180) return;
  lastFrameMs = ms;
  render();
  canvas->byteSwap();
  row = 0;
}
