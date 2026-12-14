// Ban gia cua Arduino chi du cho bus.cpp khi chay tools/test_bus.cpp tren may tinh.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <deque>
#include <string>
extern uint32_t g_us;
inline uint32_t micros() { return g_us += 1; }
inline uint32_t millis() { return g_us / 1000; }
struct Uart {
  uint32_t baud = 115200;
  Uart(int, int) {}
  void begin(uint32_t b) { baud = b; }
  void end() {}
  void write(const uint8_t *b, size_t n);
  int available();
  int read();
};
