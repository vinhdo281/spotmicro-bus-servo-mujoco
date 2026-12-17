#pragma once
#include <stdint.h>
void screenBegin();
// Lam mot viec nho (ve khung moi, hoac day 8 dong ra man) neu kip trong budgetUs.
void screenStep(uint32_t budgetUs = 0xFFFFFFFF);
