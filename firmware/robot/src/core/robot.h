#pragma once
// Bo dieu khien: loc tu the, uoc luong khop, ghep quan sat, chay mang, may trang thai an toan.
// C++ thuan (khong phu thuoc Arduino) de chay thu duoc trong MuJoCo.
#include <stdint.h>
#include "config.h"
#include "policy.h"
#include "vmc.h"
#include "slope.h"

enum State : uint8_t { ST_IDLE, ST_RAMP, ST_HOLD, ST_RUN, ST_FAULT, ST_HIND };   // ST_HIND: dung 2 chan sau theo bang

struct Joint {
  float model = 0;      // vi tri du doan theo lenh
  float corr = 0;       // sai lech do duoc (vi tri that - du doan)
  float rate = 0;       // van toc du doan
  float meas = 0, measRate = 0;
  uint32_t measMs = 0;
  bool seen = false, lost = false;
  float temp = -1;
};

class Robot {
 public:
  State state = ST_IDLE;
  const Policy *policy = nullptr;
  float grav[3] = {0, 0, -1}, gyro[3] = {0, 0, 0};
  float cmd[3] = {0, 0, 0};       // lenh nguoi dung (khoa vai / giu huong dung lenh nay)
  float cmdPol[3] = {0, 0, 0};    // lenh da hieu chinh dua vao mang (cfg::CAL_*), cap nhat moi nhip
  float action[12] = {0};
  float target[12] = {0};
  float volt = 0;                 // <= 0: khong do duoc
  Joint joint[12];
  char reason[24] = "";
  float obsNow[48] = {0};
  float obsHind[48] = {0};        // quan sat cua mang di 2 chan (TASK_HIND)
  // Nga (dang dung 2 chan, mang biped, hoac mang 4 chan khong biet tu dung day): chuyen sang mang 4 chan co tu dung
  // day thay vi nha luc. main.cpp dat 'rescue' = mang recover da qua tu kiem tra. Khong co thi khoa loi nhu cu.
  const Policy *rescue = nullptr;
  bool autoRecover = true;        // false: nga thi nha luc + khoa loi (thu tren gia / day treo)
  uint16_t falls = 0;             // so lan nga da tu chuyen sang tu dung day
  char fallWhy[24] = "";          // ly do lan nga gan nhat
  // Dung yen 4 chan (mang di bo, lenh 0): sau vmc::ENTER_STILL_S giao cho bo giu than phang (vmc.h), co lenh / bi xo
  // manh thi tra lai mang. false: luon dung mang.
  bool vmcEnable = true;
  bool vmcActive() const { return vmcOn; }
  const float *vmcDz() const { return vmcCtl.dz; }   // do doi chieu dai 4 chan [m]
  bool walkLevelOn() const { return policy && policy->walkLevel; }
  float walkLevelD() const { return walkLvl.D; }     // khi di: chan trai rut D, chan phai dai D [m]
  // Bo sung quanh mang di bo 4 chan (vmc.h): mac dinh wide=false de khoa vai 90 do khi di thang/dung yen
  bool wideEnable = false, kickEnable = true;
  float wideNow() const { return wide; }             // goc dang vai dang ap dung [rad]
  bool kicking() const { return kick.kickT > 0; }
  uint16_t kicks() const { return kick.count; }
  // Dung 2 chan: bang bu theo do doc san, do luc dung yen 4 chan (slope.h). false: bang san phang
  bool slopeEnable = true;
  const slope::Estimator &slopeEstimate() const { return slopeEst; }
  float slopeUsed() const { return state == ST_HIND && slopeEnable ? slopeEst.pitch(hindT) : 0.0f; }   // [rad]

  // cam bien (he than: x toi, y trai, z len)
  void imu(const float gyr[3], const float acc[3], float dt, uint32_t ms);
  void jointRead(int j, float q, uint32_t ms);
  void jointLost(int j, bool lost) { joint[j].lost = lost; }

  // nguoi dung: tra ve nullptr neu duoc, nguoc lai la ly do tu choi
  const char *stand(uint32_t ms);           // tu IDLE; dang chay 4 chan thi ve tu the dung (giu luc) de 'stand2' lai
  const char *run(uint32_t ms);
  const char *standHind(uint32_t ms);       // tu 'stand' 4 chan -> dung 2 chan sau (can de, cfg::REAR_SOLES)
  const char *sitHind();                    // ngoi lai ve 4 chan: dung buoc -> ha nguoi -> chan truoc do -> ST_HOLD
  float hindTime() const { return hindT; }
  const Policy *hindPolicy() const;          // nullptr: chi dung theo bang
  void stop();                              // nha luc, ve IDLE
  void fault(const char *why);              // nha luc, khoa lai
  void command(float vx, float vy, float wz, uint32_t ms);
  void jump(uint32_t ms) { if (state == ST_RUN) jumpMs = ms ? ms : 1; }
  bool usePolicy(const Policy *p);          // chi khi IDLE
  void policyCmd(const float user[3], float out[3]) const;   // hieu chinh lenh nguoi dung -> lenh cho mang

  void tick(uint32_t ms);                   // goi dung 50 Hz
  bool torqueOn() const { return state == ST_RAMP || state == ST_HOLD || state == ST_RUN || state == ST_HIND; }
  bool jumping(uint32_t ms) const { return jumpMs && ms - jumpMs < (uint32_t)(cfg::JUMP_WIN * 1000); }
  float q(int j) const { return joint[j].model + joint[j].corr; }
  float q0(int j) const { return policy ? policy->q0[j] : 0.0f; }

 private:
  uint32_t imuMs = 0, cmdMs = 0, jumpMs = 0, lowVoltMs = 0, runStartMs = 0;
  bool gravInit = false;
  float rampFrom[12] = {0};
  float rampT = 0;
  float hindT = 0;              // vi tri tren bang dung 2 chan [s]
  bool sitAsked = false;        // da xin ngoi: dung buoc, cho em
  bool sitDown = false;         // dang phat nguoc bang
  float sitStill = 0, sitWait = 0;
  float landT = -1;             // >= 0: chan truoc dang do / dang ve 4 chan [s]
  slope::Estimator slopeEst;
  float hindUp = 0;             // da dung thang bao lau [s]
  float hindCmd[3] = {0};       // lenh da loc
  float gait = 0;               // pha nhip buoc [rad]
  float hindYaw = 0, hindYawRef = 0, hindWf = 0, hindWi = 0;   // giu huong + bam toc do xoay yaw PI 2 chan
  float hindEpf = 0, hindWpf = 0, hindWrf = 0, hindIr = 0;     // bo on dinh 2 chan + Capture-Point
  void hindTick(uint32_t ms);
  void landTick(uint32_t ms);
  void buildObs(uint32_t ms);
  void policyTick(uint32_t ms);
  bool expertAction(float *out);   // dang nga: ghi tu the mau (tu dung day) vao out, tra ve true
  float yaw = 0, yawRef = 0, yawInt = 0, hhDiffWz = 0;  // giu huong PID chong tran tich phan + lai vi sai khoa vai 90 do
  bool holding = false;
  bool cmdLatch = false;        // vua nga: bo qua lenh di cho toi khi nguoi dung gui lenh 0 (nhu tay ga RC)
  float catchT = -1;            // >= 0: vua nga tu 2 chan, dang do bang chan truoc, chua cho keyframe [s]
  vmc::StandVmc vmcCtl;
  vmc::WalkLevel walkLvl;       // giu than phang theo roll khi di (chi voi mang co walkLevel)
  vmc::WalkVmc walkVmc;         // VMC 2 truc Pitch + Roll khi di (mang trotResidual walk_natural_v2)
  float trotPhase = 0, trotAmp = 0;
  vmc::FeetWatch feetWatch;     // do cao 4 ban chan lenh trong 0.5 s gan nhat
  vmc::StallKick kick;
  float wide = 0;               // goc dang vai dang nam trong target [rad]; mang va VMC lam viec voi target tru phan nay
  float cmdGo[3] = {0};         // lenh nguoi dung sau khi go ket (thuong = cmd)
  float tgtBase[12] = {0};      // target nhip truoc tru goc dang vai
  bool expertOn = false;        // nhip truoc: keyframe tu dung day dang dieu khien
  bool walkTask() const { return policy && (policy->task == TASK_LOCO || policy->task == TASK_JUMP); }
  float wideOf(int j) const { return j % 3 == 0 ? wide * vmc::WIDE_SIGN[j / 3] : 0.0f; }
  void walkAssist(uint32_t ms); // dau moi nhip ST_RUN: tgtBase, cmdGo
  bool upright() const { return walkTask() && grav[2] < -0.85f && catchT < 0.0f && !expertOn; }
  void resetAssist();
  bool vmcOn = false;           // VMC dang giu servo (mang tam nghi)
  float vmcStill = 0;           // da dung yen bao lau [s]
  bool vmcTick(uint32_t ms);    // true: VMC da dat target nhip nay
  bool vmcStanding(uint32_t ms) const;   // mang di bo, lenh 0, khong nhay / khong dang do nga
  const char *preflight(uint32_t ms) const;
  void checkSafety(uint32_t ms);
  void onFall(uint32_t ms, const char *why);   // nga: tu dung day bang mang 4 chan, khong co thi fault(why)
};
