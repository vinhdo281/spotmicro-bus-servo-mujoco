// Man ST7789 240x240: hien g_stat. 1-2 servo: the lon; 3-12 servo: bang.
// Ve vao canvas roi day tung dai 8 dong, xen giua cac lan doc / gui servo.
#include <Arduino.h>
#include <SPI.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7789.h>
#include "screen.h"
#include "stat.h"

static_assert(TFT_CS <= 127 && TFT_DC <= 127 && TFT_RST <= 127, "TFT_CS/DC/RST phai la chan khong co analog");
static Adafruit_ST7789 tft(&SPI, TFT_CS, TFT_DC, TFT_RST);
static GFXcanvas16 *canvas;
// doc qua ST-Link de kiem tra man ma khong can nhin: dat g_snap = 1, doi = 2, doc g_canvas, dat lai 0
extern "C" { volatile uint32_t g_frames, g_renderUs = 15000, g_snap, g_canvas; }

static const uint16_t WHITE = 0xFFFF, GRAY = 0x8410, DARK = 0x2945, GREEN = 0x07E0, RED = 0xF800,
                      YELLOW = 0xFFE0, BLUE = 0x34DF, ORANGE = 0xFB20;
static const float PER_DEG = 2000.0f / 270.0f;
static float deg(int pos) { return (pos - 500) / PER_DEG; }
// So T cua PRTV: coi la do F (so 64..90 ma servo so mat), CHUA kiem chung voi tai lieu.
static int tempC(int raw) { return (int)lroundf((raw - 32) * 5 / 9.0f); }
static bool online(const volatile ServoStat &s) { return s.seenMs && millis() - s.seenMs < 1500; }

static void text(int x, int y, int size, uint16_t color, const char *fmt, ...) {
  char b[48];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(b, sizeof(b), fmt, ap);
  va_end(ap);
  canvas->setTextSize(size);
  canvas->setTextColor(color);
  canvas->setCursor(x, y);
  canvas->print(b);
}

static void card(const volatile ServoStat &s, int y) {
  bool on = online(s);
  text(4, y, 2, WHITE, "ID %d", (int)s.id);
  text(100, y, 2, on ? GREEN : RED, on ? "OK" : "MAT");
  text(160, y, 2, s.torque == 1 ? YELLOW : GRAY, s.torque == 1 ? "CO LUC" : s.torque == 0 ? "NHA" : "--");
  if (s.pos >= 0) text(4, y + 20, 4, on ? WHITE : GRAY, "%.1f%c", deg(s.pos), 247);
  else text(4, y + 20, 4, GRAY, "--");
  text(172, y + 20, 1, ORANGE, "DICH");
  if (s.target >= 0) {
    text(172, y + 30, 2, ORANGE, "%.1f", deg(s.target));
    if (s.pos >= 0) text(172, y + 48, 1, GRAY, "lech %+.1f", deg(s.target) - deg(s.pos));
  } else text(172, y + 30, 2, GRAY, "--");
  // thanh goc 0..270: xanh = dang doc, vach cam = dich
  canvas->fillRect(4, y + 60, 232, 6, DARK);
  if (s.pos >= 0) canvas->fillRect(4, y + 60, constrain((s.pos - 500) * 232 / 2000, 0, 232), 6, BLUE);
  if (s.target >= 0) canvas->fillRect(4 + constrain((s.target - 500) * 230 / 2000, 0, 230), y + 58, 2, 10, ORANGE);
  // nhiet do quy tu do F; V la so tho cua PRTV
  if (s.tRaw >= 0) text(4, y + 72, 2, tempC(s.tRaw) >= 60 ? ORANGE : WHITE, "%dF=%d%cC", (int)s.tRaw, tempC(s.tRaw), 247);
  if (s.vRaw >= 0) text(150, y + 72, 2, WHITE, "V %d", (int)s.vRaw);
  text(4, y + 92, 1, GRAY, "doc %lu  loi %lu  %.1f ms", (unsigned long)s.ok, (unsigned long)s.fail, s.latUs / 1000.0f);
}

static void table(int n) {
  text(4, 24, 1, GRAY, "ID   GOC       DICH      C       V");
  for (int i = 0; i < n; i++) {
    const volatile ServoStat &s = g_stat.s[i];
    int y = 36 + i * 17;
    uint16_t c = online(s) ? WHITE : RED;
    text(4, y, 2, c, "%d", (int)s.id);
    if (s.pos >= 0) text(34, y, 2, c, "%5.1f", deg(s.pos));
    if (s.target >= 0) text(104, y, 2, ORANGE, "%3.0f", deg(s.target));
    if (s.tRaw >= 0) text(160, y, 2, tempC(s.tRaw) >= 60 ? ORANGE : c, "%d", tempC(s.tRaw));
    if (s.vRaw >= 0) text(208, y, 2, c, "%d", (int)s.vRaw);
  }
}

static void render() {
  int n = g_stat.count;
  canvas->fillScreen(0);
  text(4, 4, 2, BLUE, "SERVO %d", n);
  if (g_stat.busy[0]) text(100, 8, 1, YELLOW, "CHAY: %.17s", (const char *)g_stat.busy);
  else text(188, 4, 2, GREEN, "RANH");
  canvas->drawFastHLine(0, 22, 240, DARK);
  if (n == 0) {
    text(4, 60, 2, WHITE, "Chua thay servo");
    text(4, 90, 1, GRAY, "Dang tu tim ID 0..30 ...");
    text(4, 104, 1, GRAY, "Kiem tra nguon servo va day TX/RX");
  } else if (n <= 2) {
    for (int i = 0; i < n; i++) card(g_stat.s[i], 28 + i * 107);
    if (n == 2) canvas->drawFastHLine(0, 131, 240, DARK);
    else text(4, 224, 1, GRAY, "Nut KEY: nha luc");
  } else {
    table(n);
  }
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
  tft.fillScreen(0);
  canvas = new GFXcanvas16(TFT_W, TFT_H);
  if (canvas) g_canvas = (uint32_t)canvas->getBuffer();
}

void screenStep(uint32_t budgetUs) {
  static int row = TFT_H;
  static uint32_t lastFrame = 0;
  if (!canvas || !canvas->getBuffer()) return;
  static uint32_t snapAt = 0;
  if (g_snap == 2) {                        // khung dang duoc doc: giu nguyen, toi da 3 s
    if (millis() - snapAt > 3000) g_snap = 0;
    return;
  }
  if (row < TFT_H) {
    if (budgetUs < 2000) return;
    int h = TFT_H - row < 8 ? TFT_H - row : 8;
    tft.startWrite();
    tft.setAddrWindow(0, row, TFT_W, h);
    SPI.transfer((uint8_t *)canvas->getBuffer() + (size_t)row * TFT_W * 2, (size_t)TFT_W * h * 2);
    tft.endWrite();
    row += h;
    if (row >= TFT_H) g_frames = g_frames + 1;
    return;
  }
  if (millis() - lastFrame < 200 || budgetUs < g_renderUs + 1000) return;
  lastFrame = millis();
  uint32_t t0 = micros();
  render();
  if (g_snap == 1) {
    g_snap = 2;
    snapAt = millis();
    return;
  }
  canvas->byteSwap();
  g_renderUs = micros() - t0;
  row = 0;
}
