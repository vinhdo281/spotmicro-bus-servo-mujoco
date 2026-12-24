#include "policy.h"
#include <math.h>

// include truc tiep (khong qua macro) de PlatformIO thay file doi ma build lai
#ifdef POLICY_HEADER
#include POLICY_HEADER
#else
#include "../policy_data.h"
#endif

void policyRun(const Policy &p, const float *obs, float *act12) {
  static float buf[2][MAX_WIDTH];
  const float *in = obs;
  for (int l = 0; l < p.nLayers; l++) {
    const Dense &d = p.layers[l];
    float *out = buf[l & 1];
    const int8_t *w = d.w;
    bool last = l == p.nLayers - 1;
    for (int o = 0; o < d.out; o++, w += d.in) {
      float acc = 0;
      int i = 0;
      for (; i + 4 <= d.in; i += 4)
        acc += w[i] * in[i] + w[i + 1] * in[i + 1] + w[i + 2] * in[i + 2] + w[i + 3] * in[i + 3];
      for (; i < d.in; i++) acc += w[i] * in[i];
      float v = acc * d.scale[o] + d.bias[o];
      if (!last) v = v > 0 ? v : expf(v) - 1.0f;            // ELU
      else v = v > 1 ? 1 : (v < -1 ? -1 : v);
      out[o] = v;
    }
    in = out;
  }
  for (int i = 0; i < 12; i++) act12[i] = in[i];
}

float policySelfTest(const Policy &p) {
  float worst = 0, act[12];
  for (int t = 0; t < p.nTest; t++) {
    policyRun(p, p.testIn + t * p.nIn, act);
    for (int i = 0; i < 12; i++) {
      float e = fabsf(act[i] - p.testOut[t * 12 + i]);
      if (!(e <= worst)) worst = e;                         // NaN cung tinh la sai
    }
  }
  return worst;
}
