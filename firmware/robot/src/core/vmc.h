#pragma once
// Giu than phang khi dung yen 4 chan (kieu VMC: lo xo + giam chan ao theo roll / pitch). Ban C++ cua isaac_rl/vmc.py,
// PHAI giu giong file do (MuJoCo: scratchpad vmc_test.py / sim_panel.py da thu tren doc 10 do, day 5..20 N).
// Vai khoa, moi chan la chuoi phang hong / goi trong mat phang doc (x toi, z len). Ban chan dung yen o cho luc bat dau,
// chi doi do cao duoi than: phia bi chui xuong duoi chan dai ra, phia doi dien rut lai -> dung tren doc than van phang,
// bi day thi chong lai thay vi nghieng theo. Bi xo manh / nghieng qua thi tra lai mang di bo (no biet buoc) - Robot::tick.
//
// Moi 20 ms, chan i co canh tay don (X_i, Y_i) trong he than, g = trong luc (he than, g_z ~ -1), w = con quay [rad/s]:
//   e_i  = -(g_x X_i + g_y Y_i)            do doi chieu dai chan de than phang [m]
//   de_i = -(dg_x X_i + dg_y Y_i)          toc do cua no, dg = -w x g
//   I_i += KI e_i dt                       tich phan: giu do lech khi dung tren doc
//   dz_i = I_i + KP e_i + KD de_i - tb     tru trung binh: do cao than khong doi
// diem dat chan (x0_i, z0_i + dz_i) so voi truc hong -> IK 2 khau -> goc hong / goi.
#include <math.h>
#include <stdint.h>

namespace vmc {

// ---- hinh hoc chan, sim/spotmicro_esp32.urdf ----
constexpr float L1X = -0.07759f, L1Z = -0.07940f;   // truc hong -> truc goi (x, z), q = 0
constexpr float L2X = 0.08351f, L2Z = -0.08900f;    // truc goi -> tam qua cau ban chan
constexpr float HIP_X[4] = {0.10306f, 0.10296f, -0.10294f, -0.10279f};   // truc hong trong he than (FL FR RL RR)
constexpr float HIP_Z[4] = {-0.00363f, -0.00383f, -0.00363f, -0.00363f};
constexpr float FOOT_Y[4] = {0.09975f, -0.10010f, 0.09975f, -0.09995f};

// ---- bo dieu khien (dong bo voi isaac_rl/vmc.py) ----
constexpr float KP = 0.35f;          // phan bu tuc thoi (che do em)
constexpr float KI = 3.2f;           // 1/s
constexpr float KD = 0.035f;         // s, giam chan tu con quay (che do em)
constexpr float KP_BOOST = 0.75f;    // tang do cung khi bi xo manh / nghieng lon
constexpr float KD_BOOST = 0.085f;   // tang giam chan khi bi xo manh
constexpr float GRAV_TAU = 0.07f;    // s, loc thong thap trong luc (che do em)
constexpr float GYRO_TAU = 0.045f;   // s, loc con quay (che do em)
constexpr float GRAV_FAST = 0.015f;  // s, nhanh phan xa nhanh khi bi day
constexpr float GYRO_FAST = 0.012f;  // s, nhanh phan xa gyro
constexpr float Z_MAX = 0.048f;      // m, du bu doc kep 10+10 do va chong day 25 N
constexpr float DX_KP = -0.15f;      // m / g_x: bu mo-men doc khi bi day nguoc
constexpr float DX_KD = -0.035f;     // m*s
constexpr float DX_MAX = 0.032f;     // m
constexpr float REACH_MAX = 0.212f;  // m, chong duoi thang goi gay rung
constexpr float KNEE_LO = -1.10f, KNEE_HI = 1.50f;
constexpr float HIP_LO = -2.20f, HIP_HI = 2.20f;
// giao / nhan voi mang di bo
constexpr float ENTER_STILL_S = 0.35f;  // s lenh 0 + dung thang truoc khi VMC nhan
constexpr float ENTER_TILT = 0.30f;     // |g_xy| (~17.5 do) toi da de nhan (doc 10 do: mang dung nghieng toi ~14 do)
constexpr float ENTER_RATE = 1.5f;      // rad/s roll/pitch toi da de nhan (tren doc mang van nhun buoc)
constexpr float FEET_SPREAD = 0.012f;   // m, chi nhan khi 4 chan lenh deu cham dat (do cao chenh duoi muc nay)
constexpr float EXIT_TILT = 0.42f;      // |g_xy| (~25 do): qua xa, tra lai mang (no buoc duoc)
constexpr float EXIT_RATE = 2.0f;       // rad/s: bi xo manh, tra lai mang
constexpr float TURN_WZ = 0.05f;        // rad/s: nguong mo khop vai khi xoay yaw

// ---- quy dao trot mem (dung cung mang walk_natural_v2, khop 100% isaac_rl/vmc.py) ----
constexpr float TROT_T = 0.62f;
constexpr float TROT_DUTY = 0.56f;
constexpr float TROT_LIFT = 0.045f;
constexpr float TROT_LIFT_LAT = 0.034f;
constexpr float TROT_X_OFF = -0.016f;
constexpr float TROT_RES_SCALE[3] = {0.20f, 0.32f, 0.36f};

// ---- VMC 2 truc Pitch + Roll KHI DI (WalkVmc, dung cho walk_natural_v2 tren doc) ----
constexpr float WV_TAU = 0.14f, WV_KI = 2.4f, WV_KP = 0.18f, WV_KD = 0.015f;
constexpr float WV_ZMAX = 0.032f, WV_DEAD = 0.020f, WV_DX_K = 0.05f;

inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

// quay quanh truc khop +Y trong (x, z): x' = x cos + z sin, z' = -x sin + z cos
inline void rot(float x, float z, float th, float &xo, float &zo) {
  float c = cosf(th), s = sinf(th);
  xo = x * c + z * s;
  zo = -x * s + z * c;
}

// tam ban chan (x, z) so voi truc hong
inline void fk(float qh, float qk, float &x, float &z) {
  float bx, bz;
  rot(L2X, L2Z, qk, bx, bz);
  rot(L1X + bx, L1Z + bz, qh, x, z);
}

// goc hong / goi dat ban chan tai (x, z) so voi truc hong (nhanh goi gap ra sau nhu q = 0)
inline void ik(float x, float z, float &qh, float &qk) {
  const float A = sqrtf(L1X * L1X + L1Z * L1Z), B = sqrtf(L2X * L2X + L2Z * L2Z);
  const float D0 = atan2f(L1Z, L1X) - atan2f(L2Z, L2X);
  float k = clampf((x * x + z * z - A * A - B * B) / (2.0f * A * B), -1.0f, 1.0f);
  qk = -acosf(k) - D0;
  float bx, bz;
  rot(L2X, L2Z, qk, bx, bz);
  qh = atan2f(L1Z + bz, L1X + bx) - atan2f(z, x);
  qh = atan2f(sinf(qh), cosf(qh));
}

// ---- giu than phang theo roll KHI DI (WalkLevel) - giong WalkLevel / walk_level_targets trong vmc.py ----
// Vong ngoai cham dat sau mang di bo: mot do lech D chung, chan trai rut D, chan phai dai D (D < 0 nguoc lai), tich phan
// tu goc roll -> di ngang doc than van phang. Mang phai duoc train cung lop nay (Policy::walkLevel).
constexpr float WL_TAU = 0.15f;      // s, loc g_y (dang di than lac 2.6 Hz)
constexpr float WL_KI = 2.0f;        // 1/s
constexpr float WL_KP = 0.10f;       // phan bu tuc thoi
constexpr float WL_ZMAX = 0.025f;    // m, |D| toi da (doc 10 do can 17.6 mm)
constexpr float WL_LEAK = 0.20f;     // s, D ve 0 khi nga / dang tu dung day / nhay

// cong do lech D vao 12 goc lenh (vai giu nguyen). Cong hieu cua hai loi giai IK nen D = 0 thi khong doi gi.
inline void walkLevelApply(float tgt[12], float D) {
  if (D == 0.0f) return;
  for (int i = 0; i < 4; i++) {
    float x, z, h0, k0, h1, k1;
    fk(tgt[3 * i + 1], tgt[3 * i + 2], x, z);
    ik(x, z, h0, k0);
    ik(x, z + D * FOOT_Y[i] * 10.0f, h1, k1);
    tgt[3 * i + 1] += atan2f(sinf(h1 - h0), cosf(h1 - h0));
    tgt[3 * i + 2] += k1 - k0;
  }
}

// do lech D co san trong lenh dung yen (VMC tra lai mang): lop khi di bat dau tu day, chan khong giat
inline float walkLevelOf(const float tgt[12]) {
  float s = 0;
  for (int i = 0; i < 4; i++) {
    float x, z;
    fk(tgt[3 * i + 1], tgt[3 * i + 2], x, z);
    s += (i % 2 ? -0.25f : 0.25f) * (z + HIP_Z[i]);
  }
  return clampf(s, -WL_ZMAX, WL_ZMAX);
}

struct WalkLevel {
  float gyf = 0, integ = 0, D = 0;
  void reset(float d = 0, float gy = 0) { gyf = gy; integ = D = d; }
  // active: dung thang, khong dang tu dung day, khong nhay
  float step(float gy, bool active, float dt) {
    gyf += dt / (WL_TAU + dt) * (gy - gyf);
    if (active) {
      float e = -gyf * 0.1f;
      integ = clampf(integ + WL_KI * e * dt, -WL_ZMAX, WL_ZMAX);
      D = clampf(integ + WL_KP * e, -WL_ZMAX, WL_ZMAX);
    } else {
      float k = 1.0f - dt / WL_LEAK;
      integ *= k;
      D *= k;
    }
    return D;
  }
};

// 4 chan lenh (target 12 khop) cung do cao duoi than: khong chan nao dang nhac. D: do lech trai / phai cua WalkLevel
// dang nam trong lenh (di ngang doc), khong phai chan nhac.
inline bool feetDown(const float tgt[12], float D = 0, float slack = 0) {
  float lo = 1e9f, hi = -1e9f;
  for (int i = 0; i < 4; i++) {
    float x, z;
    fk(tgt[3 * i + 1], tgt[3 * i + 2], x, z);
    z += HIP_Z[i] - D * FOOT_Y[i] * 10.0f;
    lo = z < lo ? z : lo;
    hi = z > hi ? z : hi;
  }
  return hi - lo < FEET_SPREAD + slack;
}

// ---- bo sung quanh mang di bo (2026-12-24, khong train lai) - giong cuoi file vmc.py ----
// 1. Dang vai: cong co dinh vao khop vai (chan trai +, phai -), cong SAU mang va tru khoi quan sat nen mang khong biet.
//    MuJoCo: dang di bi day ngang chiu 16-20 -> 28 N. Tang / giam dan, chi khi dung thang va khong dang tu dung day.
// 2. Go ket chan: tren doc 10 do, bat dau di cham (<= 0.2 m/s) mang co the nhun tai cho. Co lenh di 1 s ma mot ban chan
//    lenh khong len xuong trong 0.5 s thi ra lenh 0.35 m/s trong 0.8 s.
// 3. VMC nhan sau khi dung tren doc: mang co the dung voi 4 chan cao thap khac nhau 15-20 mm (feetDown tuong la chan
//    dang nhac). Chan khong nhuc nhich 0.5 s la chan dang cham dat, cao thap the nao cung duoc.
constexpr float WIDE = 0.15f;             // rad
constexpr float WIDE_RATE = 0.6f;         // rad/s
constexpr float WIDE_SIGN[4] = {1.0f, -1.0f, 1.0f, -1.0f};   // FL FR RL RR
constexpr int WATCH_N = 25;               // so nhip 20 ms nho do cao ban chan lenh
constexpr float STILL_RANGE = 0.004f;     // m, chan lenh chi xe dich duoi muc nay trong WATCH_N nhip: khong buoc
constexpr float RELAX_SLACK = 0.012f, RELAX_T = 0.6f;   // m, s: noi dan feetDown() trong luc cho VMC nhan
constexpr float KICK_CMD = 0.05f;         // m/s, tren muc nay la co lenh di
constexpr float KICK_AFTER = 1.0f, KICK_TIME = 0.8f;    // s
constexpr float KICK_SPEED = 0.35f;       // m/s

// goc dang vai nhip sau: tien ve WIDE khi 'active', nguoc lai ve 0
inline float wideStep(float w, bool active, float dt) {
  return clampf(active ? WIDE : 0.0f, w - WIDE_RATE * dt, w + WIDE_RATE * dt);
}

// bien do len xuong cua 4 ban chan lenh (duoi than) trong WATCH_N nhip gan nhat
struct FeetWatch {
  float z[WATCH_N][4] = {{0}};
  int i = 0, n = 0;
  void reset() { i = n = 0; }
  void push(const float tgt[12]) {
    for (int k = 0; k < 4; k++) {
      float x, zf;
      fk(tgt[3 * k + 1], tgt[3 * k + 2], x, zf);
      z[i][k] = HIP_Z[k] + zf;
    }
    i = (i + 1) % WATCH_N;
    if (n < WATCH_N) n++;
  }
  // bien do nho nhat / lon nhat trong 4 chan [m]; false: chua du WATCH_N nhip
  bool ranges(float &rMin, float &rMax) const {
    if (n < WATCH_N) return false;
    rMin = 1e9f;
    rMax = 0;
    for (int k = 0; k < 4; k++) {
      float lo = z[0][k], hi = z[0][k];
      for (int t = 1; t < WATCH_N; t++) {
        lo = z[t][k] < lo ? z[t][k] : lo;
        hi = z[t][k] > hi ? z[t][k] : hi;
      }
      float r = hi - lo;
      rMin = r < rMin ? r : rMin;
      rMax = r > rMax ? r : rMax;
    }
    return true;
  }
};

struct StallKick {
  float goT = 0, kickT = 0;
  uint16_t count = 0;                     // so lan da go ket (xem 'status')
  void reset() { goT = kickT = 0; }
  // he so nhan vao lenh (vx, vy). ok: dung thang, khong dang tu dung day
  float step(float vx, float vy, const FeetWatch &w, bool ok, float dt) {
    float v = sqrtf(vx * vx + vy * vy), rMin, rMax;
    goT = v > KICK_CMD ? goT + dt : 0.0f;
    if (kickT > 0) {
      kickT -= dt;
    } else if (ok && goT > KICK_AFTER && w.ranges(rMin, rMax) && rMin < STILL_RANGE) {
      kickT = KICK_TIME;
      goT = 0;
      count++;
    }
    return kickT > 0 && v > KICK_CMD && KICK_SPEED > v ? KICK_SPEED / v : 1.0f;
  }
};

// VMC duoc nhan ngay bay gio: 4 chan deu cham dat, hoac khong chan nao nhuc nhich nua. waited: s ke tu khi du ENTER_STILL_S
inline bool vmcMayStart(const float tgt[12], float D, const FeetWatch &w, float waited) {
  if (feetDown(tgt, D, RELAX_SLACK * clampf(waited / RELAX_T, 0.0f, 1.0f))) return true;
  float rMin, rMax;
  return w.ranges(rMin, rMax) && rMax < STILL_RANGE;
}

struct WalkVmc {
  float gxf = 0, gyf = 0, wxf = 0, wyf = 0;
  float ip = 0, ir = 0, Dp = 0, Dr = 0, Dx = 0;

  void reset(float dp = 0, float dr = 0, float gx = 0, float gy = 0) {
    gxf = gx; gyf = gy; wxf = wyf = 0;
    ip = Dp = dp; ir = Dr = dr; Dx = 0;
  }

  void step(const float g[3], const float w[3], bool active, float dt) {
    float a = dt / (WV_TAU + dt), aw = dt / (0.06f + dt);
    gxf += a * (g[0] - gxf); gyf += a * (g[1] - gyf);
    wxf += aw * (w[0] - wxf); wyf += aw * (w[1] - wyf);
    if (active) {
      auto dead = [](float v, float d) { return fabsf(v) <= d ? 0.0f : v - (v > 0 ? d : -d); };
      float ep = -dead(gxf, WV_DEAD) * 0.103f;
      float er = -dead(gyf, WV_DEAD) * 0.100f;
      float dep = -wyf * 0.103f, der = wxf * 0.100f;
      ip = clampf(ip + WV_KI * ep * dt, -WV_ZMAX, WV_ZMAX);
      ir = clampf(ir + WV_KI * er * dt, -WV_ZMAX, WV_ZMAX);
      if (fabsf(gxf) < WV_DEAD) ip *= clampf(1.0f - dt / 1.5f, 0.0f, 1.0f);
      if (fabsf(gyf) < WV_DEAD) ir *= clampf(1.0f - dt / 1.5f, 0.0f, 1.0f);
      Dp = clampf(ip + WV_KP * ep + WV_KD * dep, -WV_ZMAX, WV_ZMAX);
      Dr = clampf(ir + WV_KP * er + WV_KD * der, -WV_ZMAX, WV_ZMAX);
      Dx = clampf(-WV_DX_K * (ip / 0.103f), -0.022f, 0.022f);
    } else {
      float k = clampf(1.0f - dt / WL_LEAK, 0.0f, 1.0f);
      ip *= k; ir *= k; Dp *= k; Dr *= k; Dx *= k;
    }
  }
};

inline void walkVmcApply(float tgt[12], float Dp, float Dr, float Dx) {
  if (fabsf(Dp) < 1e-6f && fabsf(Dr) < 1e-6f && fabsf(Dx) < 1e-6f) return;
  for (int i = 0; i < 4; i++) {
    float x, z, h0, k0, h1, k1;
    fk(tgt[3 * i + 1], tgt[3 * i + 2], x, z);
    float dz = clampf(Dp * (HIP_X[i] / 0.103f) + Dr * (FOOT_Y[i] / 0.100f), -0.045f, 0.045f);
    float x1 = x + Dx, z1 = z + dz;
    float r = sqrtf(x1 * x1 + z1 * z1);
    if (r > REACH_MAX) { float sc = REACH_MAX / r; x1 *= sc; z1 *= sc; }
    ik(x, z, h0, k0);
    ik(x1, z1, h1, k1);
    tgt[3 * i + 1] = clampf(tgt[3 * i + 1] + atan2f(sinf(h1 - h0), cosf(h1 - h0)), HIP_LO, HIP_HI);
    tgt[3 * i + 2] = clampf(tgt[3 * i + 2] + (k1 - k0), KNEE_LO, KNEE_HI);
  }
}

inline void trotRef(float phase, float vx, float vy, float wz, float amp, float out[12], float diffWz = 0.0f) {
  for (int j = 0; j < 12; j++) out[j] = 0.0f;
  if (amp <= 1e-4f || (fabsf(vx) < 0.015f && fabsf(vy) < 0.015f && fabsf(wz) < TURN_WZ)) return;
  float xn, zn;
  fk(0.0f, 0.0f, xn, zn);
  float sw = 1.0f - TROT_DUTY;
  float sx = 0.0f;
  if (fabsf(vx) >= 0.015f) {
    float s0 = 0.5f * vx * TROT_DUTY * TROT_T * 1.45f;
    float ms = 0.030f * clampf(fabsf(vx) / 0.12f, 0.0f, 1.0f);
    sx = (vx >= 0 ? 1.0f : -1.0f) * (fabsf(s0) > ms ? fabsf(s0) : ms);
  }
  sx = clampf(sx, -0.068f, 0.068f) * amp;
  float shYaw = fabsf(wz) >= TURN_WZ ? clampf(wz * 0.5f * TROT_DUTY * TROT_T * 1.25f, -0.24f, 0.24f) * amp : 0.0f;
  float shLat = 0.0f;
  if (fabsf(vy) >= 0.015f) {
    float s0 = 0.5f * vy * TROT_DUTY * TROT_T * 2.15f;
    float ms = 0.012f * clampf(fabsf(vy) / 0.08f, 0.0f, 1.0f);
    float sy = (vy >= 0 ? 1.0f : -1.0f) * (fabsf(s0) > ms ? fabsf(s0) : ms);
    shLat = clampf(sy / (fabsf(zn) > 0.12f ? fabsf(zn) : 0.12f), -0.22f, 0.22f) * amp;
  }
  bool pureLat = fabsf(vy) >= 0.015f && fabsf(vx) < 0.015f && fabsf(wz) < TURN_WZ;
  float lift = (pureLat ? TROT_LIFT_LAT : TROT_LIFT) * amp;
  float xOff = TROT_X_OFF * amp;
  float dsx = (fabsf(vx) >= 0.015f && fabsf(vy) < 0.015f && fabsf(wz) < TURN_WZ) ? clampf(0.026f * diffWz, -0.020f, 0.020f) * amp : 0.0f;
  for (int i = 0; i < 4; i++) {
    float p = phase - ((i == 0 || i == 3) ? 0.0f : 0.5f);
    while (p < 0.0f) p += 1.0f;
    while (p >= 1.0f) p -= 1.0f;
    float shDir = clampf((i < 2 ? 1.0f : -1.0f) * shYaw + shLat, -0.26f, 0.26f);
    float sxI = clampf(sx + ((i == 1 || i == 3) ? dsx : -dsx), -0.072f, 0.072f);
    float dx, up, shI;
    if (p < sw) {
      float s = p / sw, sm = s * s * (3.0f - 2.0f * s);
      dx = -sxI + 2.0f * sxI * sm;
      float sn = sinf(3.14159265f * s);
      up = lift * sn * sqrtf(sn > 0.0f ? sn : 0.0f);
      shI = -shDir + 2.0f * shDir * sm;
    } else {
      float s = (p - sw) / TROT_DUTY;
      dx = sxI - 2.0f * sxI * s;
      up = 0.0f;
      shI = shDir - 2.0f * shDir * s;
    }
    float cs = cosf(shI);
    float zComp = fabsf(zn) * (1.0f / (cs > 0.85f ? cs : 0.85f) - 1.0f);
    float qh, qk;
    ik(xn + dx + xOff, zn + up - zComp, qh, qk);
    out[3 * i] = shI;
    out[3 * i + 1] = clampf(qh, HIP_LO, HIP_HI);
    out[3 * i + 2] = clampf(qk, KNEE_LO, KNEE_HI);
  }
}

struct StandVmc {
  float qSh[4] = {0}, x0[4] = {0}, z0[4] = {0}, levX[4] = {0};
  float integ[4] = {0}, dz[4] = {0};
  float wf[3] = {0, 0, 0}, gf[3] = {0, 0, -1};
  float wfFast[3] = {0, 0, 0}, gfFast[3] = {0, 0, -1};
  float dxCom = 0;

  // nhan tu target servo hien tai: tach phan chenh do doc sang integ de home() khong danh nguoc lai
  void start(const float tgt[12], const float g[3]) {
    float zMean = 0;
    for (int i = 0; i < 4; i++) {
      qSh[i] = tgt[3 * i];
      fk(tgt[3 * i + 1], tgt[3 * i + 2], x0[i], z0[i]);
      levX[i] = HIP_X[i] + x0[i];
      zMean += 0.25f * z0[i];
    }
    float mi = 0;
    for (int i = 0; i < 4; i++) {
      integ[i] = clampf(z0[i] - zMean, -Z_MAX * 0.9f, Z_MAX * 0.9f);
      mi += 0.25f * integ[i];
      z0[i] = zMean;
    }
    for (int i = 0; i < 4; i++) { integ[i] -= mi; dz[i] = integ[i]; }
    for (int k = 0; k < 3; k++) { wf[k] = wfFast[k] = 0; gf[k] = gfFast[k] = g[k]; }
    dxCom = 0;
  }

  void home(float dt, float tauSh = 0.14f, float tauPos = 0.35f) {
    float xn, zn;
    fk(0.0f, 0.0f, xn, zn);
    float aSh = dt / (tauSh + dt), aPos = dt / (tauPos + dt);
    for (int i = 0; i < 4; i++) {
      qSh[i] += aSh * (0.0f - qSh[i]);
      x0[i] += aPos * (xn - x0[i]);
      z0[i] += aPos * (zn - z0[i]);
      levX[i] = HIP_X[i] + x0[i];
    }
  }

  // mot nhip -> 12 goc khop (hai che do: em khi tinh, phan xa nhanh khi bi day manh)
  void step(const float g[3], const float w[3], float dt, float out[12], bool doHome = true) {
    float aw = dt / (GYRO_TAU + dt), ag = dt / (GRAV_TAU + dt);
    float awf = dt / (GYRO_FAST + dt), agf = dt / (GRAV_FAST + dt);
    for (int k = 0; k < 3; k++) {
      wf[k] += aw * (w[k] - wf[k]);
      gf[k] += ag * (g[k] - gf[k]);
      wfFast[k] += awf * (w[k] - wfFast[k]);
      gfFast[k] += agf * (g[k] - gfFast[k]);
    }
    float tiltF = sqrtf(gfFast[0] * gfFast[0] + gfFast[1] * gfFast[1]);
    float rateF = sqrtf(wfFast[0] * wfFast[0] + wfFast[1] * wfFast[1]);
    float ut = clampf((tiltF - 0.055f) / 0.13f, 0.0f, 1.0f);
    float uw = clampf((rateF - 0.32f) / 0.95f, 0.0f, 1.0f);
    float urg = ut > uw ? ut : uw;
    if (doHome && urg < 0.25f) home(dt, 0.14f, 0.35f + 1.2f * urg);

    float gu[3], wu[3];
    for (int k = 0; k < 3; k++) {
      gu[k] = gf[k] + urg * (gfFast[k] - gf[k]);
      wu[k] = wf[k] + urg * (wfFast[k] - wf[k]);
    }
    float dgx = -(wu[1] * gu[2] - wu[2] * gu[1]);
    float dgy = -(wu[2] * gu[0] - wu[0] * gu[2]);
    float kiEff = KI * clampf(1.0f - 0.85f * urg, 0.15f, 1.0f);
    float kpEff = KP + KP_BOOST * urg, kdEff = KD + KD_BOOST * urg;
    float e[4], de[4], mi = 0;
    for (int i = 0; i < 4; i++) {
      e[i] = -(gu[0] * levX[i] + gu[1] * FOOT_Y[i]);
      de[i] = -(dgx * levX[i] + dgy * FOOT_Y[i]);
      integ[i] = clampf(integ[i] + kiEff * e[i] * dt, -Z_MAX * 0.9f, Z_MAX * 0.9f);
      mi += 0.25f * integ[i];
    }
    float d[4], md = 0;
    for (int i = 0; i < 4; i++) {
      integ[i] -= mi;
      d[i] = integ[i] + kpEff * e[i] + kdEff * de[i];
      md += 0.25f * d[i];
    }
    float dxRaw = urg * (DX_KP * gu[0] + DX_KD * dgx);
    float dxTgt = clampf(gu[0] < 0.0f ? dxRaw : 0.35f * dxRaw, -DX_MAX, DX_MAX);
    float tauX = fabsf(dxTgt) > fabsf(dxCom) ? 0.025f : 0.25f;
    dxCom += dt / (tauX + dt) * (dxTgt - dxCom);

    float liftAll = 0.0f;
    for (int i = 0; i < 4; i++) {
      dz[i] = clampf(d[i] - md, -Z_MAX, Z_MAX);
      float xf = x0[i] + dxCom;
      float r2 = REACH_MAX * REACH_MAX - xf * xf;
      float low = -sqrtf(r2 > 1e-4f ? r2 : 1e-4f);
      float need = low - (z0[i] + dz[i]);
      if (need > liftAll) liftAll = need;
    }
    for (int i = 0; i < 4; i++) {
      float zf = z0[i] + dz[i] + liftAll;
      if (zf > -0.085f) zf = -0.085f;
      dz[i] = zf - z0[i];
      float qh, qk;
      ik(x0[i] + dxCom, zf, qh, qk);
      out[3 * i] = qSh[i];
      out[3 * i + 1] = clampf(qh, HIP_LO, HIP_HI);
      out[3 * i + 2] = clampf(qk, KNEE_LO, KNEE_HI);
    }
  }
};

}  // namespace vmc
