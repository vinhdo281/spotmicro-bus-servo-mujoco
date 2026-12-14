#pragma once
// Giao thuc ASCII kieu ZL / 众灵. CHUA KIEM CHUNG voi servo that.
// Neu servo dung giao thuc khac, chi can thay file nay (va servo_zl.cpp).
#include <stdint.h>
#include <stddef.h>

namespace servo {
constexpr int POS_MIN = 500, POS_MAX = 2500;
// Them lenh di chuyen "#001P1500T0020!" vao out, tra ve so byte.
int move(char *out, size_t n, int id, int pos, int timeMs);
int cmd(char *out, size_t n, int id, const char *op);   // "#001PRAD!", op = "PRAD"
int setId(char *out, size_t n, int oldId, int newId);    // "#000PID001!"
int baudCode(long baud);                                 // ma cua lenh PBDn, 0 = khong ho tro
// Phan tich cau tra loi; bo qua tieng vong cua chinh lenh vua gui (bus 1 day).
bool parsePos(const char *s, int id, int &pos);                 // "#001P1500!"
bool parseTempVolt(const char *s, int id, float &temp, float &volt);
}
