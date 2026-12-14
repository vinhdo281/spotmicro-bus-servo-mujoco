#include "protocol.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Doc dung n so cach nhau boi dau phay, khong thua khong thieu.
static bool numbers(const char *p, float *out, int n) {
  for (int i = 0; i < n; i++) {
    if (*p++ != ',') return false;
    char *end;
    out[i] = strtof(p, &end);
    if (end == p || !isfinite(out[i])) return false;
    p = end;
  }
  return *p == '\0' || *p == '\r';
}

bool parseLine(const char *line, Telemetry &t) {
  float v[11];
  if (strncmp(line, "$T,", 3) == 0) {
    const char *name = line + 3;
    for (int m = 0; m < M_COUNT; m++) {
      size_t n = strlen(MODE_NAME[m]);
      if (strncmp(name, MODE_NAME[m], n) != 0 || name[n] != ',') continue;
      if (!numbers(name + n, v, 11)) return false;
      t.mode = (Mode)m;
      t.volt = v[0]; t.roll = v[1]; t.pitch = v[2]; t.yawRate = v[3];
      t.vx = v[4]; t.vy = v[5]; t.wz = v[6]; t.hz = (int)v[7];
      t.imu = v[8] != 0; t.bus = v[9] != 0; t.ppo = v[10] != 0;
      return true;
    }
    return false;
  }
  if (strncmp(line, "$S", 2) == 0) {
    if (!numbers(line + 2, v, 5)) return false;
    if (v[0] < 0 || v[0] > 11) return false;
    Servo &s = t.servo[(int)v[0]];
    s.angle = v[1]; s.temp = v[2]; s.load = v[3];
    s.state = v[4] != 0 ? SV_OK : SV_LOST;
    return true;
  }
  return false;
}
