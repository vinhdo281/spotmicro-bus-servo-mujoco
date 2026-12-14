#pragma once
#include "telemetry.h"

// Doc 1 dong (khong gom '\n'). Tra ve true neu dong hop le va da cap nhat t.
//   $T,MODE,volt,roll,pitch,yawRate,vx,vy,wz,hz,imu,bus,ppo
//   $S,index(0..11),angle,temp,load,online          (temp/load = -1 neu khong co)
bool parseLine(const char *line, Telemetry &t);
