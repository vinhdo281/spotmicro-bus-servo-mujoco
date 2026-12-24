#pragma once
#include <Adafruit_GFX.h>
#include "telemetry.h"

enum Style : uint8_t { STYLE_CARDS, STYLE_TOPVIEW, STYLE_HUD, STYLE_PAGES, STYLE_COUNT };
static const int PAGE_COUNT = 3;   // so trang cua kieu D
static const int HIST_LEN = 120;

struct Sample { float roll, pitch, volt, temp; };

struct UiState {
  Sample hist[HIST_LEN];
  int histN = 0;
  char log[6][28];
  int logN = 0;
  int page = 0;
  uint32_t ms = 0;        // de nhap nhay
  bool demo = true;       // dang dung so gia lap
  bool stale = false;     // mat du lieu that
};

void uiAddSample(UiState &u, const Telemetry &t);
void uiAddLog(UiState &u, const Telemetry &t, const char *msg);
void uiDraw(Adafruit_GFX &g, const Telemetry &t, const UiState &u, Style style);
