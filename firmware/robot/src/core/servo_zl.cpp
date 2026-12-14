#include "servo_zl.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace servo {

int move(char *out, size_t n, int id, int pos, int timeMs) {
  if (pos < POS_MIN) pos = POS_MIN;
  if (pos > POS_MAX) pos = POS_MAX;
  return snprintf(out, n, "#%03dP%04dT%04d!", id, pos, timeMs);
}
int cmd(char *out, size_t n, int id, const char *op) { return snprintf(out, n, "#%03d%s!", id, op); }
int setId(char *out, size_t n, int oldId, int newId) { return snprintf(out, n, "#%03dPID%03d!", oldId, newId); }

// Bang ma lay tu bai huong dan tren dien dan (bbs.scumaker.org/t/topic/517), chua kiem chung tren servo that.
int baudCode(long baud) {
  static const long B[8] = {9600, 19200, 38400, 57600, 115200, 128000, 256000, 1000000};
  for (int i = 0; i < 8; i++)
    if (B[i] == baud) return i + 1;
  return 0;
}

// con tro ngay sau "#<id>" cua khung dau tien khop id
static const char *frame(const char *s, int id) {
  char head[8];
  snprintf(head, sizeof(head), "#%03d", id);
  const char *p = strstr(s, head);
  return p ? p + 4 : nullptr;
}

bool parsePos(const char *s, int id, int &pos) {
  for (const char *p = frame(s, id); p; p = frame(p, id)) {
    if (p[0] != 'P') continue;
    char *end;
    long v = strtol(p + 1, &end, 10);
    if (end == p + 5 && *end == '!' && v >= 0 && v <= 3000) {   // dung 4 chu so roi '!'
      pos = (int)v;
      return true;
    }
  }
  return false;
}

// Dinh dang tra loi PRTV chua co tai lieu chac chan: lay so sau chu 'T' (nhiet) va 'V' (dien ap).
bool parseTempVolt(const char *s, int id, float &temp, float &volt) {
  for (const char *p = frame(s, id); p; p = frame(p, id)) {
    if (strncmp(p, "PRTV", 4) == 0) continue;                    // tieng vong
    const char *end = strchr(p, '!');
    const char *t = strchr(p, 'T'), *v = strchr(p, 'V');
    if (!end || !t || !v || t > end || v > end) continue;
    float a = strtof(t + 1, nullptr), b = strtof(v + 1, nullptr);
    if (b > 100) b /= 1000;                                      // tinh theo mV
    else if (b > 20) b /= 10;
    if (a < 0 || a > 150 || b < 3 || b > 20) continue;
    temp = a;
    volt = b;
    return true;
  }
  return false;
}
}
