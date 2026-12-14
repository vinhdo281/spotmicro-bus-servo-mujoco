// Cau noi C de sim_test.py goi dung code dieu khien cua firmware.
#include <math.h>
#include "robot.h"
#include "calib.h"

static Robot R;
static Calib C;

extern "C" {
void sim_init(const float *q) {
  calibDefault(C);
  R = Robot();
  R.usePolicy(N_POLICIES ? POLICIES[0] : nullptr);
  for (int j = 0; j < 12; j++) R.jointRead(j, q[j], 1);
}
void sim_imu(const float *gyr, const float *acc, float dt, unsigned ms) { R.imu(gyr, acc, dt, ms); }
void sim_joint(int j, float q, unsigned ms) {      // qua luong tu hoa so servo nhu that
  R.jointRead(j, toRad(C, j, toCounts(C, j, q)), ms);
}
void sim_tick(unsigned ms) { R.tick(ms); }
void sim_target(float *out) {
  for (int j = 0; j < 12; j++) out[j] = toRad(C, j, toCounts(C, j, R.target[j]));
}
const char *sim_stand(unsigned ms) { return R.stand(ms); }
const char *sim_run(unsigned ms) { return R.run(ms); }
void sim_cmd(float x, float y, float w, unsigned ms) { R.command(x, y, w, ms); }
void sim_jump(unsigned ms) { R.jump(ms); }
int sim_state() { return R.state; }
const char *sim_reason() { return R.reason; }
void sim_obs(float *out) { for (int i = 0; i < 46; i++) out[i] = R.obsNow[i]; }
void sim_policy(const float *obs, float *act) { policyRun(*POLICIES[0], obs, act); }
float sim_selftest() { return N_POLICIES ? policySelfTest(*POLICIES[0]) : -1; }
}
