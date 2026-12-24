#include "bus.h"
#include "servo_zl.h"

Uart servoBus(BUS_RX, BUS_TX);   // PinName (co ALT1 = chon USART1, khong phai LPUART1)
BusStats busStats;
int lastCounts[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};

static uint32_t baudRate = 115200, busyUntil = 0, sentUs = 0, deadline = 0;
static bool waiting = false, tempQuery = false, wasTorque = false;
static uint32_t moveDelayUs = 0, lastGoodMs = 0;
static int releaseRepeat = 0;
static int current = 0, tempNext = 0, sinceTemp = 0, readsThisTick = 0;
static uint8_t misses[12] = {0};
static char rx[64];
static size_t rxn = 0;

static uint32_t txUs(int bytes) { return (uint32_t)((uint64_t)bytes * 10000000ULL / baudRate); }

void busBegin(uint32_t baud) {
  baudRate = baud;
  servoBus.end();
  servoBus.begin(baud);
  waiting = false;
}

void busSend(const char *s, int n) {
  uint32_t now = micros();
  uint32_t start = (int32_t)(busyUntil - now) > 0 ? busyUntil : now;
  servoBus.write((const uint8_t *)s, n);
  busyUntil = start + txUs(n) + 150;
  waiting = false;                          // lenh moi huy viec cho tra loi
}

bool busIdle() { return !waiting && (int32_t)(micros() - busyUntil) >= 0; }

void busSendAll(const Calib &c, const char *op) {
  char buf[160];
  int n = 0;
  for (int j = 0; j < 12; j++) n += servo::cmd(buf + n, sizeof(buf) - n, c.id[j], op);
  busSend(buf, n);
}

static void busMoves(const Calib &c, const float *q) {
  char buf[256];
  int n = 0;
  for (int j = 0; j < 12; j++)
    n += servo::move(buf + n, sizeof(buf) - n, c.id[j], toCounts(c, j, q[j]), 20);
  busSend(buf, n);
}

static void missed(Robot &r) {
  if (tempQuery) return;
  busStats.timeouts++;
  if (misses[current] < 255) misses[current]++;
  if (misses[current] >= 4) r.jointLost(current, true);
}

// nhan cau tra loi dang cho (neu co)
static void takeReply(Robot &r, const Calib &c) {
  if (waiting) {
    while (servoBus.available() && rxn < sizeof(rx) - 1) rx[rxn++] = servoBus.read();
    rx[rxn] = 0;
    float temp, volt;
    int pos;
    if (tempQuery) {
      if (servo::parseTempVolt(rx, c.id[current], temp, volt)) {
        r.joint[current].temp = temp;
        r.volt = volt;
        waiting = false;
        lastGoodMs = millis();
        return;
      }
    } else if (servo::parsePos(rx, c.id[current], pos)) {
      waiting = false;
      misses[current] = 0;
      lastCounts[current] = pos;
      r.jointRead(current, toRad(c, current, pos), millis());
      busStats.reads++;
      busStats.lastReadUs = micros() - sentUs;
      readsThisTick++;
      lastGoodMs = millis();
      return;
    }
    if ((int32_t)(micros() - deadline) >= 0) {
      waiting = false;
      missed(r);
    }
  }
}

void busRelease(const Calib &c) {
  busSendAll(c, "PULK");
  releaseRepeat = 3;                  // gui lai vai nhip phong khi dung do voi cau tra loi
}

void busTick(Robot &r, const Calib &c, uint32_t tickStartUs) {
  // cau tra loi den trong luc mang dang chay van nam trong bo dem RX: nhan truoc khi gui lenh moi
  uint32_t t0 = micros();
  while (waiting && micros() - t0 < 1200) takeReply(r, c);
  if (waiting && r.torqueOn()) {                  // IDLE khong gui lenh nen cu cho tiep
    waiting = false;
    if (micros() - sentUs > 3500) missed(r);     // cho du lau roi moi tinh la mat
  }
  busStats.readsLastTick = readsThisTick;
  readsThisTick = 0;

  bool torque = r.torqueOn();
  if (torque && !wasTorque) { busSendAll(c, "PULR"); lastGoodMs = millis(); }
  if (!torque && wasTorque) releaseRepeat = 3;
  wasTorque = torque;
  if (torque && millis() - lastGoodMs > 500) {   // bus im lang: cac bao ve servo/pin khong con tac dung
    r.fault("BUS CHAM: KHONG DOC DUOC");
    torque = wasTorque = false;
    releaseRepeat = 3;
  }
  moveDelayUs = micros() - tickStartUs;
  // Mang chay lau + bus cham: khong con khe nao de doc. Bo mot khung lenh (servo giu target cu them
  // 20 ms) de co cho doc; cac bao ve mat servo / nhiet / pin can so doc that.
  static bool skippedLast = false;
  bool skip = torque && !skippedLast && millis() - lastGoodMs > 60;
  skippedLast = skip;
  if (skip) busStats.skipped++;
  else if (torque) busMoves(c, r.target);
  else if (releaseRepeat > 0) { releaseRepeat--; busSendAll(c, "PULK"); }
}

void busPoll(Robot &r, const Calib &c, uint32_t nextTickUs) {
  if (waiting) { takeReply(r, c); return; }
  if ((int32_t)(micros() - busyUntil) < 0) return;
  // con du thoi gian truoc nhip sau khong? (khi co luc, lenh di chuyen phai di dung gio)
  // chan tren 3.5 ms: mot lan doc bi cham (man hinh...) khong duoc lam ngung doc vinh vien
  uint32_t need = busStats.lastReadUs + 200 < 3500 ? busStats.lastReadUs + 200 : 3500;
  // lenh cua nhip sau chi duoc gui sau khi mang chay xong (moveDelayUs), nen cua so keo dai tung do
  if (r.torqueOn() && (int32_t)(nextTickUs + moveDelayUs - micros()) < (int32_t)need) return;

  while (servoBus.available()) servoBus.read();   // bo tieng vong va rac
  rxn = 0;
  tempQuery = ++sinceTemp >= 25;
  char buf[16];
  int n;
  if (tempQuery) {
    sinceTemp = 0;
    current = tempNext;
    tempNext = (tempNext + 1) % 12;
    n = servo::cmd(buf, sizeof(buf), c.id[current], "PRTV");
  } else {
    static int nextPos = 0;
    current = nextPos;
    nextPos = (nextPos + 1) % 12;
    n = servo::cmd(buf, sizeof(buf), c.id[current], "PRAD");
  }
  servoBus.write((const uint8_t *)buf, n);
  sentUs = micros();
  busyUntil = sentUs + txUs(n);
  // IDLE cho rong rai de doc duoc ca servo tra loi cham (va do duoc do tre bang bench)
  deadline = busyUntil + txUs(16) + (r.torqueOn() ? 2500 : 12000);
  waiting = true;
}

bool busQuery(const char *cmd, char *reply, size_t n, uint32_t timeoutMs) {
  while (!busIdle()) if (waiting && (int32_t)(micros() - deadline) >= 0) waiting = false;
  while (servoBus.available()) servoBus.read();
  int len = strlen(cmd);
  servoBus.write((const uint8_t *)cmd, len);
  size_t got = 0;
  uint32_t t0 = millis();
  while (millis() - t0 < timeoutMs && got < n - 1)
    while (servoBus.available() && got < n - 1) reply[got++] = servoBus.read();
  reply[got] = 0;
  busyUntil = micros();
  // bo phan tieng vong cua chinh lenh vua gui
  if (strncmp(reply, cmd, len) == 0) memmove(reply, reply + len, got - len + 1);
  return reply[0] != 0;
}
