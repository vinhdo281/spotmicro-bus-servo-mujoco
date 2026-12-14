// Kiem tra may trang thai an toan tren may tinh:  g++ -I../src/core test_core.cpp ../src/core/{robot,policy,servo_zl}.cpp
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "calib.h"
#include "robot.h"
#include "servo_zl.h"

static uint32_t ms = 1000;
static void sense(Robot &r, float gx = 0, float gz = -1) {
  float gyr[3] = {0, 0, 0}, acc[3] = {-9.81f * gx, 0, -9.81f * gz};
  r.imu(gyr, acc, 0.005f, ms);
}
static void run(Robot &r, int n, float gx = 0, float gz = -1) {
  for (int i = 0; i < n; i++) { ms += 20; sense(r, gx, gz); r.tick(ms); }
}
static Robot ready() {
  Robot r;
  sense(r);
  for (int j = 0; j < 12; j++) r.jointRead(j, 0.1f, ms);
  return r;
}

int main() {
  // giao thuc + quy doi
  char b[32];
  servo::move(b, sizeof(b), 3, 9999, 20);
  assert(!strcmp(b, "#003P2500T0020!"));
  int pos = 0;
  assert(servo::parsePos("#003P1500!", 3, pos) && pos == 1500);
  assert(!servo::parsePos("#003PRAD!", 3, pos));                     // tieng vong
  assert(servo::parsePos("#003PRAD!#003P0612!", 3, pos) && pos == 612);
  assert(!servo::parsePos("#003P1500T0020!", 3, pos));
  assert(!servo::parsePos("#004P1500!", 3, pos) && !servo::parsePos("#003P15", 3, pos));
  float temp = 0, volt = 0;
  assert(servo::parseTempVolt("#003PRTV!#003T45V7.9!", 3, temp, volt) && temp == 45 && fabsf(volt - 7.9f) < 1e-3f);
  assert(!servo::parseTempVolt("#003PRTV!", 3, temp, volt));
  Calib c;
  calibDefault(c);
  c.sign[2] = -1; c.zero[2] = 1400;
  for (float q = -1; q <= 1; q += 0.13f) assert(fabsf(toRad(c, 2, toCounts(c, 2, q)) - q) < 0.002f);

  // chua doc du servo / khong IMU -> khong cho dung day
  { Robot r; assert(r.stand(ms)); sense(r); assert(r.stand(ms)); assert(!r.torqueOn()); }
  // dung day muot ve q0 roi giu
  {
    Robot r = ready();
    assert(!r.stand(ms) && r.torqueOn());
    float prev = r.target[0];
    for (int i = 0; i < 200; i++) { run(r, 1); assert(fabsf(r.target[0] - prev) < cfg::SERVO_VMAX * cfg::DT); prev = r.target[0]; }
    assert(r.state == ST_HOLD && fabsf(r.target[0]) < 1e-4f);
    assert(r.run(ms) && !strcmp(r.run(ms), "chua co mang PPO"));
    r.stop();
    assert(!r.torqueOn());
  }
  // cac ly do cat luc
  { Robot r = ready(); r.stand(ms); r.jointLost(5, true); run(r, 1); assert(r.state == ST_FAULT && !r.torqueOn()); }
  { Robot r = ready(); r.stand(ms); r.joint[1].temp = 75; run(r, 1); assert(r.state == ST_FAULT); }
  { Robot r = ready(); r.stand(ms); r.volt = 6.1f; run(r, 50); assert(r.state != ST_FAULT); run(r, 60); assert(r.state == ST_FAULT); }
  { Robot r = ready(); r.stand(ms); ms += 500; r.tick(ms); assert(r.state == ST_FAULT && !strcmp(r.reason, "MAT IMU")); }
  // loi thi khong cho lam gi cho toi khi 'stop'
  { Robot r = ready(); r.fault("X"); assert(r.stand(ms)); r.stop(); sense(r); assert(!r.stand(ms)); }
  // lenh: cat ve dai train, mat lenh 0.5 s thi ve 0
  { Robot r = ready(); r.command(9, -9, NAN, ms); assert(r.cmd[0] == 0.5f && r.cmd[1] == -0.2f && r.cmd[2] == 0);
    run(r, 30); assert(r.cmd[0] == 0); }
  // loc tu the: nghieng 30 do chui mui thi gx -> +0.5
  { Robot r; for (int i = 0; i < 100; i++) { ms += 5; sense(r, 0.5f, -0.866f); } assert(fabsf(r.grav[0] - 0.5f) < 0.01f); }
  puts("CORE_OK");
}
