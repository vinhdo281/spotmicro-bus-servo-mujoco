// Test bo loc tren may tinh, dung chung estimator.h voi firmware.
//   g++ -O2 -std=c++17 -Isrc tools/test_kalman.cpp -o /tmp/test_kalman
//   /tmp/test_kalman                      du lieu gia lap, biet goc that -> in sai so tung bo loc
//   /tmp/test_kalman log.csv out.csv      chay lai bo loc tren file da ghi (khong can nap board)
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include "estimator.h"

static const float D = 57.29578f, G = 9.81f, DT = 0.005f;

static int replay(const char *in, const char *out) {
  FILE *fi = fopen(in, "r"), *fo = fopen(out, "w");
  if (!fi || !fo) { fprintf(stderr, "khong mo duoc file\n"); return 1; }
  fprintf(fo, "ms,ax,ay,az,gx,gy,gz");
  for (const char *axis : {"roll", "pitch"})
    for (int f = 0; f < F_COUNT; f++) fprintf(fo, ",%s_%s", axis, FILTER_NAME[f]);
  fprintf(fo, ",bias_roll,bias_pitch\n");

  Estimator est;
  char line[512];
  double ms, last = -1;
  float a[3], w[3];
  int n = 0;
  while (fgets(line, sizeof(line), fi)) {
    // bo qua tieu de va dong hong
    if (sscanf(line, "%lf,%f,%f,%f,%f,%f,%f", &ms, a, a + 1, a + 2, w, w + 1, w + 2) != 7) continue;
    float dt = last < 0 ? DT : float((ms - last) * 1e-3);
    last = ms;
    if (dt <= 0 || dt > 0.05f) dt = DT;
    est.update(w, a, dt);
    fprintf(fo, "%.0f,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f", ms, a[0], a[1], a[2], w[0], w[1], w[2]);
    for (int f = 0; f < F_COUNT; f++) fprintf(fo, ",%.3f", est.roll[f] * D);
    for (int f = 0; f < F_COUNT; f++) fprintf(fo, ",%.3f", est.pitch[f] * D);
    fprintf(fo, ",%.3f,%.3f\n", est.biasRoll() * D, est.biasPitch() * D);
    n++;
  }
  fclose(fi);
  fclose(fo);
  printf("%d mau -> %s\n", n, out);
  return n ? 0 : 1;
}

// Quay mot truc moi lan (roll hoac pitch) de biet chinh xac goc that.
static int simulate(bool pitchAxis, float biasDps, float compLimit) {
  std::mt19937 rng(1);
  std::normal_distribution<float> gn(0, 0.5f / D), an(0, 0.3f);
  const float bias = biasDps / D;
  Estimator est;
  double sq[F_COUNT] = {0}, sqShake[F_COUNT] = {0};
  int n = 0, nShake = 0;
  for (int k = 0; k < 12000; k++) {     // 60 s
    float t = k * DT;
    float ang = 20.0f / D * sinf(2 * 3.14159265f * 0.3f * t);
    float rate = 20.0f / D * 2 * 3.14159265f * 0.3f * cosf(2 * 3.14159265f * 0.3f * t);
    bool shake = t >= 30 && t < 35;     // rung manh: gia toc ke bi nhieu boi gia toc thang
    float lin = shake ? 4.0f * sinf(2 * 3.14159265f * 3.0f * t) : 0;
    float w[3] = {gn(rng), gn(rng), gn(rng)}, a[3] = {an(rng), an(rng), an(rng)};
    w[pitchAxis ? 1 : 0] += rate + bias;
    a[2] += G * cosf(ang);
    if (pitchAxis) a[0] += -G * sinf(ang) + lin;
    else           a[1] += G * sinf(ang) + lin;
    est.update(w, a, DT);
    if (t < 10) continue;               // cho bo loc hoi tu
    for (int f = 0; f < F_COUNT; f++) {
      float e = ((pitchAxis ? est.pitch[f] : est.roll[f]) - ang) * D;
      if (t >= 30 && t < 37) sqShake[f] += e * e;
      else sq[f] += e * e;
    }
    if (t >= 30 && t < 37) nShake++; else n++;
  }
  float b = (pitchAxis ? est.biasPitch() : est.biasRoll()) * D;
  printf("\n%s: lac +-20 do, gyro lech %.1f do/s\n  loc    RMS thuong   RMS luc rung (do)\n",
         pitchAxis ? "PITCH" : "ROLL", biasDps);
  int bad = 0;
  for (int f = 0; f < F_COUNT; f++) {
    double r = sqrt(sq[f] / n), rs = sqrt(sqShake[f] / nShake);
    printf("  %-5s %8.2f %12.2f\n", FILTER_NAME[f], r, rs);
    // COMP khong uoc luong bias nen lech khoang bias * TAU
    if (!(r < (f == F_COMP ? compLimit : 1.5f))) bad++;
  }
  printf("  bias KF uoc luong: %.2f do/s\n", b);
  if (!(fabsf(b - biasDps) < 0.5f)) bad++;
  return bad;
}

int main(int argc, char **argv) {
  if (argc == 3) return replay(argv[1], argv[2]);
  if (argc != 1) { fprintf(stderr, "dung: %s [log.csv out.csv]\n", argv[0]); return 1; }
  printf("=== Da calib gyro luc khoi dong (giong robot): con lech 0.2 do/s ===");
  int bad = simulate(false, 0.2f, 0.6f) + simulate(true, 0.2f, 0.6f);
  printf("\n=== Chua calib gyro: lech 2 do/s ===");
  bad += simulate(false, 2.0f, 3.5f) + simulate(true, 2.0f, 3.5f);
  printf("\n%s\n", bad ? "FAIL" : "PASS");
  return bad ? 1 : 0;
}
