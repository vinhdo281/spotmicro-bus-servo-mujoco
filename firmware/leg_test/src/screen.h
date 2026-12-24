#pragma once
#include <stdint.h>

void screenBegin();
void screenBootMsg(const char *line1, const char *line2);
// Cap nhat man hinh khong chan: ve khung moi (5 Hz) va day tung dai 8 dong SPI.
void screenStep();
