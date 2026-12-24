#pragma once
// Khoi so lieu trong RAM de tools/web_monitor.py doc qua ST-Link (SWD), khong can dung chip.
// Chi dung uint32_t / float. Doi thu tu truong thi phai doi FIELDS trong web_monitor.py
// (web kiem tra truong size de phat hien lech).
#include <stdint.h>

constexpr uint32_t MON_MAGIC = 0x444F474D;   // "DOGM"

struct Monitor {
  uint32_t magic, size, seq;
  uint32_t cpuHz, uptimeMs, resetFlags;
  uint32_t state, style, imuOk, servoSeen, demo, load;
  float grav[3], gyro[3], volt;
  // do trong 1 giay gan nhat (us)
  uint32_t tickHz, tickMinUs, tickMaxUs, workMaxUs, loopMaxUs, overruns;
  uint32_t imuReadUs, renderUs, frameUs, chunkMaxUs, fps;
  uint32_t inferUs, inferMinUs, inferMaxUs, params;
  float selfTestErr;
  uint32_t benchRuns, benchRender[4], benchPushUs;
  uint32_t busReads, busTimeouts, keyDown, stopDown;
  uint32_t fbAddr, snapState;       // anh man hinh: 1 = canvas dang giu nguyen de doc
  uint32_t cmdSeq, cmd;             // web ghi vao
};

enum MonCmd : uint32_t { MC_STYLE = 1, MC_STOP, MC_DEMO, MC_LOAD, MC_BENCH, MC_SNAP, MC_RESUME };
