// Gia lap bus servo theo thoi gian that:  g++ -DBUS_TX=0 -DBUS_RX=0 -Itools/fake -Isrc -Isrc/core tools/test_bus.cpp src/bus.cpp src/core/{robot,policy,servo_zl}.cpp
#include <assert.h>
#include <stdio.h>
#include "bus.h"
#include "servo_zl.h"

uint32_t g_us = 1000;
static uint32_t replyDelayUs = 500;
static int deadId = -1;
static std::string rxq;
static uint32_t txFree = 0;
struct Pending { uint32_t at; char c; };
static std::deque<Pending> incoming;

void Uart::write(const uint8_t *b, size_t n) {
  uint32_t byteUs = 10000000u / baud;
  if ((int32_t)(txFree - g_us) < 0) txFree = g_us;
  std::string s((const char *)b, n);
  txFree += byteUs * n;
  size_t h = s.find("PRAD");
  if (h == std::string::npos) h = s.find("PRTV");
  if (h != std::string::npos) {
    int id = atoi(s.substr(h - 3, 3).c_str());
    if (id == deadId) return;
    char reply[32];
    snprintf(reply, sizeof(reply), s[h + 2] == 'A' ? "#%03dP1500!" : "#%03dT40V7.8!", id);
    uint32_t t = txFree + replyDelayUs;
    for (const char *p = reply; *p; p++) incoming.push_back({t += byteUs, *p});
  }
}
int Uart::available() {
  while (!incoming.empty() && (int32_t)(g_us - incoming.front().at) >= 0) { rxq += incoming.front().c; incoming.pop_front(); }
  return rxq.size();
}
int Uart::read() { if (!available()) return -1; char c = rxq[0]; rxq.erase(0, 1); return c; }

struct Result { float readsPerTick; State state; const char *reason; bool lost; float volt; uint32_t skipped; };
static Result run(uint32_t baud, uint32_t inferUs, uint32_t delayUs, int dead) {
  replyDelayUs = delayUs; deadId = -1; incoming.clear(); rxq.clear();
  static Robot r;
  r = Robot();
  Calib c; calibDefault(c);
  busBegin(baud);
  float g[3] = {0, 0, 0}, a[3] = {0, 0, 9.81f};
  uint32_t next = g_us + 20000, total = 0;
  int ticks = 0;
  auto loopUntil = [&](int n, bool count) {
    for (int k = 0; k < n;) {
      if ((int32_t)(g_us - next) >= 0) {
        uint32_t t0 = g_us;
        next += 20000;
        r.imu(g, a, 0.02f, millis());
        r.tick(millis());
        if (r.torqueOn()) g_us += inferUs;                  // mang chay, chan vong lap
        busTick(r, c, t0);
        if (count) total += busStats.readsLastTick, ticks++;
        k++;
      }
      busPoll(r, c, next);
      g_us += 50;
    }
  };
  loopUntil(40, false);                                     // IDLE: doc du 12 servo
  assert(!r.stand(millis()));
  loopUntil(20, false);
  deadId = dead;
  busStats.skipped = 0;
  loopUntil(150, true);
  bool lost = dead > 0 && r.joint[dead - 1].lost;
  return {(float)total / ticks, r.state, r.reason, lost, r.volt, busStats.skipped};
}

int main() {
  for (uint32_t baud : {115200u, 1000000u})
    for (uint32_t inf : {0u, 2500u, 6000u}) {
      Result x = run(baud, inf, 500, -1);
      printf("baud %7u  mang %4u us : %.2f servo/nhip, bo %u/150 khung, state %d %s, volt %.1f\n", baud, inf, x.readsPerTick, x.skipped, x.state, x.reason, x.volt);
      assert(x.state != ST_FAULT && x.readsPerTick >= 0.9f && x.volt > 7);
      x = run(baud, inf, 500, 6);
      assert(x.state == ST_FAULT);                          // mot servo chet phai bi phat hien
    }
  Result x = run(115200, 2500, 8000, -1);                   // servo tra loi qua cham
  printf("servo tra loi sau 8 ms : %s\n", x.reason);
  assert(x.state == ST_FAULT);                              // dung day duoc, roi cat luc vi khong doc kip
  puts("BUS_OK");
}
