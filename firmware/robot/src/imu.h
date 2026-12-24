#pragma once
// MPU6500 qua I2C: gyro +-500 dps, gia toc +-8 g, loc thong thap ~41 Hz.
bool imuBegin();
bool imuRead(float gyr[3], float acc[3]);   // rad/s, m/s^2, theo truc cua chip
