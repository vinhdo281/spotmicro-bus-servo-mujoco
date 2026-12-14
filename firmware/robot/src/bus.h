#pragma once
// Bus servo ban song cong, khong chan: gui lenh di chuyen, roi doc lan luot tung servo
// trong thoi gian con lai cua nhip. Bus cang nhanh thi doc duoc cang nhieu servo moi nhip.
#include <Arduino.h>
#include "calib.h"
#include "robot.h"

extern Uart servoBus;          // USART1

struct BusStats { uint32_t reads = 0, timeouts = 0, lastReadUs = 2500; int readsLastTick = 0; uint32_t skipped = 0; };
extern BusStats busStats;
extern int lastCounts[12];          // so servo doc gan nhat, -1 = chua doc

void busBegin(uint32_t baud);
void busSend(const char *s, int n);           // gui tho, danh dau bus ban den khi gui xong
void busSendAll(const Calib &c, const char *op);   // vd "PULK" / "PULR" cho 12 servo
bool busIdle();
// Goi moi nhip ngay SAU robot.tick: nhan not cau tra loi dang den, roi gui lenh (co luc) hoac nha luc.
void busTick(Robot &r, const Calib &c, uint32_t tickStartUs);
void busPoll(Robot &r, const Calib &c, uint32_t nextTickUs);   // goi lien tuc: doc lan luot tung servo
void busRelease(const Calib &c);                              // nha luc ngay
bool busQuery(const char *cmd, char *reply, size_t n, uint32_t timeoutMs);   // chan, chi dung khi IDLE
