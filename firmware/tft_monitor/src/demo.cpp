#include "demo.h"
#include <math.h>

const char *demoStep(Telemetry &t, float sec) {
  // moi 9 giay: di bo -> pin yeu -> di bo -> servo nong -> di bo -> nga -> di bo -> mat servo
  static const char *const NAME[8] = {"WALK ok", "PIN YEU", "WALK ok", "SERVO NONG",
                                      "WALK ok", "NGA -> RECOVER", "WALK ok", "MAT SERVO"};
  static int last = -1;
  int phase = (int)(sec / 9) % 8;
  float in = fmodf(sec, 9);
  bool fallen = phase == 5 && in < 5.5f;
  t.mode = fallen ? M_RECOVER : phase == 7 ? M_FAULT : M_WALK;
  bool walk = t.mode == M_WALK;
  if (t.volt <= 0) t.volt = 7.85f;
  t.volt += ((phase == 1 ? 6.55f : 7.85f) - t.volt) * 0.12f;
  t.vx = walk ? 0.25f + 0.12f * sinf(sec * 0.5f) : 0;
  t.vy = walk ? 0.06f * sinf(sec * 0.31f) : 0;
  t.wz = walk ? 0.35f * sinf(sec * 0.23f) : 0;
  t.yawRate = t.wz * 57.3f;
  if (fallen) {
    float k = fmaxf(0, 1 - in / 5);
    t.roll = 95 * k + sinf(sec * 9) * 6 * k;
    t.pitch = -28 * k + cosf(sec * 7) * 8 * k;
  } else {
    float a = walk ? 1.0f : 0.1f;
    t.roll += (3.5f * sinf(sec * 5.1f) * a - t.roll) * 0.5f;
    t.pitch += (2.5f * sinf(sec * 4.3f) * a + 2 - t.pitch) * 0.5f;
  }
  t.hz = 50;
  t.imu = t.bus = t.ppo = true;
  t.upSec = (uint32_t)sec;
  for (int i = 0; i < 12; i++) {
    Servo &s = t.servo[i];
    int leg = i / 3, j = i % 3;
    float gait = walk ? sinf(sec * 6 + ((leg == 0 || leg == 3) ? 0 : (float)M_PI)) : 0;
    const float base[3] = {0, 42, -84}, amp[3] = {5, 14, 18}, walkLoad[3] = {22, 36, 48}, idleLoad[3] = {8, 18, 26};
    s.state = (phase == 7 && i == 8) ? SV_LOST : SV_OK;
    s.angle = base[j] + gait * amp[j];
    bool hot = phase == 3 && i == 2;
    float temp = hot ? 74 : 38 + j * 4 + (leg > 1 ? 3 : 0);
    if (s.temp < 0) s.temp = 38 + j * 4;
    s.temp += (temp - s.temp) * (hot ? 0.09f : 0.04f);
    float load = hot ? 88 : fallen ? 70 : walk ? walkLoad[j] + 14 * fabsf(gait) : idleLoad[j];
    if (s.load < 0) s.load = load;
    s.load += (load - s.load) * 0.3f;
  }
  if (phase == last) return nullptr;
  last = phase;
  return NAME[phase];
}
