#pragma once
#include <stdint.h>

// Mang actor cua PPO: Linear+ELU ... Linear, ngo ra cat ve [-1, 1].
// Trong so int8 theo tung hang (scale rieng), bias float.
struct Dense {
  uint16_t in, out;
  const int8_t *w;          // out x in
  const float *scale;       // out
  const float *bias;        // out
};

enum Task : uint8_t { TASK_LOCO = 0, TASK_JUMP = 1, TASK_BIPED = 2, TASK_HIND = 3 };

struct Policy {
  const char *name;
  Task task;
  bool recover;             // train voi --recover: khong cat dien khi nga
  uint16_t nIn;             // 45, hoac 46 neu co co nhay
  uint8_t nLayers;
  const Dense *layers;
  const float *q0;          // 12 goc tu the chuan
  uint8_t nTest;            // mau kiem tra do torch tinh ra
  const float *testIn;      // nTest x nIn
  const float *testOut;     // nTest x 12
  // Loc chong rung luc train (deploy.json "act_filter"): a_f += actAlpha * (a - a_f), quan sat 'action truoc' = a_f.
  // 0 hoac >= 1: khong loc (mang train khong co bo loc).
  float actAlpha;
  // train cung lop giu than phang theo roll khi di (deploy.json "walk_level"): cong vmc::WalkLevel sau mang.
  bool walkLevel;
  // mang di 4 chan kieu trot-residual 48 ngo vao (walk_natural_v2: vmc::trotRef + residual + WalkVmc 2 truc).
  bool trotResidual;
};

constexpr int MAX_WIDTH = 256;
extern const Policy *const POLICIES[];
extern const int N_POLICIES;

void policyRun(const Policy &p, const float *obs, float *act12);
float policySelfTest(const Policy &p);   // sai so lon nhat so voi torch
