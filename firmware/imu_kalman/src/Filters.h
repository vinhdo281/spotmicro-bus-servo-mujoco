#pragma once
/*
 * Bốn bộ lọc ước lượng góc pitch, dùng chung mô hình trạng thái x = [góc, bias gyro]:
 *   x[k+1] = [góc + (u - bias)*dt ; bias]      u = tốc độ góc từ gyro (rad/s)
 *
 *   KF   : Kalman tuyến tính, đo góc từ accelerometer  z = atan2(-ax, sqrt(ay²+az²))
 *   EKF  : Kalman mở rộng, đo phi tuyến               z = -ax/|a| = sin(góc), tuyến tính hóa H = cos(góc)
 *   UKF  : Kalman unscented (5 sigma point), đo phi tuyến như EKF
 *   HINF : lọc H-vô-cùng (Simon), mô hình tuyến tính như KF, không cần giả định nhiễu Gauss
 *
 * Toàn bộ góc tính bằng radian. Không phụ thuộc thư viện Arduino nên có thể test trên PC.
 */
#include <math.h>

namespace pf {

// ---- Tham số chỉnh bộ lọc ----
const float Q_ANGLE = 1e-4f;   // rad²/s     nhiễu quá trình của góc
const float Q_BIAS  = 1e-6f;   // rad²/s³    bias gyro trôi chậm
const float R_MEAS  = 9e-4f;   // rad²       nhiễu đo accelerometer (~1.7°)
const float GAMMA_THETA = 20.0f;   // tham số θ của H∞ (0 = Kalman; quá ~50 thì mất ổn định)
const float UKF_KAPPA   = 1.0f;    // n + κ = 3 (n = 2)

// ---- Bước dự đoán tuyến tính dùng chung (KF, EKF, HINF) ----
inline void linearPredict(float x[2], float P[2][2], float u, float dt) {
  x[0] += (u - x[1]) * dt;
  float P00 = P[0][0] + dt * (-P[1][0] - P[0][1] + dt * P[1][1]) + Q_ANGLE * dt;
  float P01 = P[0][1] - dt * P[1][1];
  float P10 = P[1][0] - dt * P[1][1];
  float P11 = P[1][1] + Q_BIAS * dt;
  P[0][0] = P00; P[0][1] = P01; P[1][0] = P10; P[1][1] = P11;
}

struct Base {
  float x[2];
  float P[2][2];
  void init(float angle) {
    x[0] = angle; x[1] = 0;
    P[0][0] = 0.05f; P[0][1] = 0; P[1][0] = 0; P[1][1] = 0.001f;
  }
  float angle() const { return x[0]; }
};

// ---------------- KF ----------------
struct KF : Base {
  // zAngle: góc đo từ accelerometer (rad)
  float update(float u, float zAngle, float dt) {
    linearPredict(x, P, u, dt);
    float y = zAngle - x[0];
    float S = P[0][0] + R_MEAS;
    float K0 = P[0][0] / S, K1 = P[1][0] / S;
    x[0] += K0 * y; x[1] += K1 * y;
    P[1][1] -= K1 * P[0][1];
    P[1][0] -= K1 * P[0][0];
    P[0][1] -= K0 * P[0][1];
    P[0][0] -= K0 * P[0][0];
    return x[0];
  }
};

// ---------------- EKF ----------------
struct EKF : Base {
  // zSin: -ax/|a| = sin(pitch)
  float update(float u, float zSin, float dt) {
    linearPredict(x, P, u, dt);
    float h = sinf(x[0]);
    float c = cosf(x[0]);                    // Jacobian H = [cos(góc), 0]
    float y = zSin - h;
    float S = c * c * P[0][0] + R_MEAS;
    float K0 = P[0][0] * c / S, K1 = P[1][0] * c / S;
    x[0] += K0 * y; x[1] += K1 * y;
    P[1][1] -= K1 * c * P[0][1];
    P[1][0] -= K1 * c * P[0][0];
    P[0][1] -= K0 * c * P[0][1];
    P[0][0] -= K0 * c * P[0][0];
    return x[0];
  }
};

// ---------------- UKF ----------------
struct UKF : Base {
  static void sigmaPoints(const float x[2], const float P[2][2], float X[5][2]) {
    const float c = sqrtf(2.0f + UKF_KAPPA);
    float l00 = sqrtf(fmaxf(P[0][0], 1e-12f));
    float l10 = P[1][0] / l00;
    float l11 = sqrtf(fmaxf(P[1][1] - l10 * l10, 1e-14f));
    X[0][0] = x[0];                X[0][1] = x[1];
    X[1][0] = x[0] + c * l00;      X[1][1] = x[1] + c * l10;
    X[2][0] = x[0];                X[2][1] = x[1] + c * l11;
    X[3][0] = x[0] - c * l00;      X[3][1] = x[1] - c * l10;
    X[4][0] = x[0];                X[4][1] = x[1] - c * l11;
  }

  float update(float u, float zSin, float dt) {
    const float W0 = UKF_KAPPA / (2.0f + UKF_KAPPA);
    const float Wi = 1.0f / (2.0f * (2.0f + UKF_KAPPA));
    float W[5] = {W0, Wi, Wi, Wi, Wi};
    float X[5][2];

    // Dự đoán: đưa sigma point qua hàm chuyển trạng thái
    sigmaPoints(x, P, X);
    float m0 = 0, m1 = 0;
    for (int i = 0; i < 5; i++) {
      X[i][0] += (u - X[i][1]) * dt;
      m0 += W[i] * X[i][0]; m1 += W[i] * X[i][1];
    }
    float P00 = Q_ANGLE * dt, P01 = 0, P11 = Q_BIAS * dt;
    for (int i = 0; i < 5; i++) {
      float d0 = X[i][0] - m0, d1 = X[i][1] - m1;
      P00 += W[i] * d0 * d0; P01 += W[i] * d0 * d1; P11 += W[i] * d1 * d1;
    }
    x[0] = m0; x[1] = m1;
    P[0][0] = P00; P[0][1] = P01; P[1][0] = P01; P[1][1] = P11;

    // Cập nhật: đưa sigma point qua hàm đo phi tuyến h = sin(góc)
    sigmaPoints(x, P, X);
    float Z[5], zm = 0;
    for (int i = 0; i < 5; i++) { Z[i] = sinf(X[i][0]); zm += W[i] * Z[i]; }
    float S = R_MEAS, Pxz0 = 0, Pxz1 = 0;
    for (int i = 0; i < 5; i++) {
      float dz = Z[i] - zm;
      S += W[i] * dz * dz;
      Pxz0 += W[i] * (X[i][0] - x[0]) * dz;
      Pxz1 += W[i] * (X[i][1] - x[1]) * dz;
    }
    float K0 = Pxz0 / S, K1 = Pxz1 / S;
    float y = zSin - zm;
    x[0] += K0 * y; x[1] += K1 * y;
    P[0][0] -= K0 * K0 * S;
    P[0][1] -= K0 * K1 * S;
    P[1][0] = P[0][1];
    P[1][1] -= K1 * K1 * S;
    return x[0];
  }
};

// ---------------- H-vô-cùng ----------------
struct HINF : Base {
  float update(float u, float zAngle, float dt) {
    linearPredict(x, P, u, dt);

    // Λ = I − θP + HᵀR⁻¹H P, với H = [1 0]
    float th = GAMMA_THETA;
    float L00 = 1.0f - th * P[0][0] + P[0][0] / R_MEAS;
    float L01 = -th * P[0][1] + P[0][1] / R_MEAS;
    float L10 = -th * P[1][0];
    float L11 = 1.0f - th * P[1][1];
    float det = L00 * L11 - L01 * L10;
    if (L00 <= 0 || det < 1e-3f) {                         // θ quá lớn: quay về lọc Kalman
      th = 0;
      L00 = 1.0f + P[0][0] / R_MEAS; L01 = P[0][1] / R_MEAS;
      L10 = 0; L11 = 1.0f;
      det = L00 * L11;
    }
    float I00 =  L11 / det, I01 = -L01 / det;
    float I10 = -L10 / det, I11 =  L00 / det;

    // M = P Λ⁻¹
    float M00 = P[0][0] * I00 + P[0][1] * I10, M01 = P[0][0] * I01 + P[0][1] * I11;
    float M10 = P[1][0] * I00 + P[1][1] * I10, M11 = P[1][0] * I01 + P[1][1] * I11;

    float y = zAngle - x[0];
    x[0] += (M00 / R_MEAS) * y;
    x[1] += (M10 / R_MEAS) * y;

    float off = 0.5f * (M01 + M10);            // đối xứng hóa
    P[0][0] = M00; P[0][1] = off; P[1][0] = off; P[1][1] = M11;
    return x[0];
  }
};

}  // namespace pf
