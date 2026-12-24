// Man hinh giam sat DogRobot.
//   Nhan ngan : doi kieu giao dien A -> B -> C -> D (nho lai sau khi tat nguon)
//   Nhan giu  : o kieu D thi sang trang ke tiep
// Chua co du lieu that -> chay so gia lap (co nhan DEMO).
#include <Arduino.h>
#include <SPI.h>
#include <EEPROM.h>
#include <Adafruit_GFX.h>
#include <Adafruit_ST7789.h>
#include "telemetry.h"
#include "protocol.h"
#include "demo.h"
#include "ui.h"

// Thu vien nhan so chan kieu int8_t. Cac chan analog (PA0..PA7, PB0, PB1...) co ma so > 127
// se bi cat cut ma khong bao loi, nen chan CS/DC/RST khong duoc dung chung.
static_assert(TFT_CS <= 127 && TFT_DC <= 127 && TFT_RST <= 127,
              "TFT_CS/DC/RST phai la chan khong co analog, vi du PB12..PB15");
static Adafruit_ST7789 tft(&SPI, TFT_CS, TFT_DC, TFT_RST);
static GFXcanvas16 *canvas;   // ve vao RAM roi day ca khung -> khong nhay
static Telemetry tel;
static UiState ui;
static Style style = STYLE_CARDS;
static uint32_t lastData = 0, pageSince = 0, pageHold = 4000;

struct LineReader {
  Stream &in;
  char buf[120];
  size_t n = 0;
  bool overflow = false;
  LineReader(Stream &s) : in(s) {}
  void poll() {
    while (in.available()) {
      char c = in.read();
      if (c != '\n') {
        if (n < sizeof(buf) - 1) buf[n++] = c;
        else overflow = true;
        continue;
      }
      buf[n] = '\0';
      if (!overflow) handle(buf);
      n = 0;
      overflow = false;
    }
  }
  static void handle(const char *line) {
    Telemetry next = ui.demo ? Telemetry() : tel;   // du lieu that dau tien: xoa sach so demo
    if (!parseLine(line, next)) return;
    if (ui.demo) {
      ui.demo = false;
      ui.histN = 0;
      ui.logN = 0;
    }
    tel = next;
    if (line[1] == 'T') lastData = millis();
  }
};
static LineReader usb(Serial);

static void onPress(bool longPress) {
  if (!longPress) {
    style = (Style)((style + 1) % STYLE_COUNT);
    EEPROM.update(0, style);      // chi ghi khi gia tri thay doi
    ui.page = 0;
  } else if (style == STYLE_PAGES) {
    ui.page = (ui.page + 1) % PAGE_COUNT;
    pageHold = 30000;            // chon tay thi giu trang 30 s
  }
  pageSince = millis();
}

static void pollButton() {
  static bool stable = false, raw = false, longDone = false;
  static uint32_t changed = 0, pressed = 0;
  bool now = digitalRead(BTN_KEY) == LOW || digitalRead(BTN_EXT) == LOW;
  uint32_t ms = millis();
  if (now != raw) { raw = now; changed = ms; }
  if (raw != stable && ms - changed > 30) {
    stable = raw;
    if (stable) { pressed = ms; longDone = false; }
    else if (!longDone) onPress(false);
  }
  if (stable && !longDone && ms - pressed > 700) { longDone = true; onPress(true); }
}

// Day ca khung hinh mot lan (nhanh hon nhieu so voi gui tung pixel).
// Noi dung canvas bi ghi de sau khi gui; khung sau ve lai toan bo.
static void pushFrame() {
  canvas->byteSwap();               // man can byte cao truoc
  uint8_t *p = (uint8_t *)canvas->getBuffer();
  size_t left = (size_t)TFT_W * TFT_H * 2;
  tft.startWrite();
  tft.setAddrWindow(0, 0, TFT_W, TFT_H);
  while (left) {
    size_t n = left > 4096 ? 4096 : left;
    SPI.transfer(p, n);
    p += n;
    left -= n;
  }
  tft.endWrite();
}

void setup() {
  Serial.begin(115200);             // USB CDC
  pinMode(BTN_KEY, INPUT_PULLUP);
  pinMode(BTN_EXT, INPUT_PULLUP);
  uint8_t saved = EEPROM.read(0);   // flash trong = 0xFF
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

  canvas = new GFXcanvas16(TFT_W, TFT_H);
  if (!canvas || !canvas->getBuffer()) {
    Serial.println("Khong du RAM cho khung hinh");
    tft.print("HET RAM");
    while (true) delay(1000);
  }
  Serial.printf("Monitor %dx%d san sang\n", TFT_W, TFT_H);
}

void loop() {
  usb.poll();
  pollButton();

  static uint32_t lastFrame = 0, lastSample = 0;
  uint32_t ms = millis();
  if (ms - lastFrame < 100) return;
  lastFrame = ms;

  if (ui.demo) {
    const char *ev = demoStep(tel, ms / 1000.0f);
    if (ev) uiAddLog(ui, tel, ev);
  } else {
    bool stale = lastData == 0 || ms - lastData > 1500;
    tel.upSec = ms / 1000;
    if (stale != ui.stale) uiAddLog(ui, tel, stale ? "MAT DU LIEU" : "CO DU LIEU");
    ui.stale = stale;
    static Mode lastMode = M_BOOT;
    if (tel.mode != lastMode) { lastMode = tel.mode; uiAddLog(ui, tel, MODE_NAME[tel.mode]); }
  }
  if (ms - lastSample >= 250) { lastSample = ms; uiAddSample(ui, tel); }
  if (ms - pageSince > pageHold) {
    pageSince = ms;
    pageHold = 4000;
    ui.page = (ui.page + 1) % PAGE_COUNT;
  }

  ui.ms = ms;
  uiDraw(*canvas, tel, ui, style);
  pushFrame();
}
