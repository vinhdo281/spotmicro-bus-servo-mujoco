#pragma once
// So lieu servo: main.cpp ghi, man hinh (screen.cpp) va web (tools/web.py, doc thang tu RAM) dung.
#include <stdint.h>

static const int MAXS = 12, RING = 256;
struct ServoStat {
  int32_t id, pos, target, tRaw, vRaw, torque;   // -1 = chua biet; torque la theo lenh da gui
  uint32_t seenMs, rtvMs, ok, fail, latUs;
  char mode[16], ver[40], rtv[24], stb[16];      // cau tra loi tho cua servo
};
struct Sample { uint32_t ms; int32_t id, pos, target; };
struct Stat {
  uint32_t magic, size, uptimeMs, count, head;
  char busy[32];
  ServoStat s[MAXS];
  Sample ring[RING];
};
static_assert(sizeof(ServoStat) == 140 && sizeof(Stat) == 52 + 12 * 140 + 256 * 16, "tools/web.py phu thuoc bo cuc nay");
extern "C" volatile Stat g_stat;
