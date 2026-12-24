# Màn giám sát ST7789 cho DogRobot

WeAct STM32H523CET6 + TFT ST7789 240x240, 4 kiểu giao diện đổi bằng nút.

## Nối dây

Xem hình [wiring.svg](wiring.svg).

| Màn ST7789 | STM32H523 |
|---|---|
| GND | G |
| VCC | 3V3 |
| SCL / SCK | PA5 |
| SDA / MOSI | PA7 |
| RES / RST | PB15 |
| DC | PB14 |
| CS | PB13 |
| BLK / BL | PB10 |

- Module 7 chân (không có CS): bỏ dây CS, đặt `-D TFT_CS=-1` trong `platformio.ini`.
- Màn 240x320: đặt `-D TFT_H=320`.
- Nút ngoài (tuỳ chọn): một chân vào PB12, chân kia vào GND. Nút KEY (PA0) trên board cũng dùng được.
- CS, DC, RST không dùng được chân analog (PA0..PA7, PB0, PB1): thư viện sẽ nhận sai số chân.

## Nạp

Lệnh nạp **ghi đè firmware đang có** trên STM32.

```bash
cd firmware/tft_monitor
~/.platformio/penv/bin/pio run -t upload          # ST-Link
~/.platformio/penv/bin/pio run -e dfu -t upload   # USB-C: giữ BOOT0, nhấn NRST, thả BOOT0
```

## Nút ấn

- Nhấn ngắn: đổi kiểu A → B → C → D (nhớ lại sau khi tắt nguồn).
- Nhấn giữ (~0,7 s) ở kiểu D: sang trang kế tiếp. Kiểu D cũng tự đổi trang mỗi 4 s.

## Dữ liệu

Khi chưa nhận dữ liệu, màn chạy số giả lập và hiện nhãn **DEMO**. Nhận được dòng hợp lệ đầu tiên
qua USB thì chuyển sang số thật; mất dòng `$T` quá 1,5 s sẽ báo `MAT DU LIEU`.

```
$T,MODE,volt,roll,pitch,yawRate,vx,vy,wz,hz,imu,bus,ppo
$S,index,angle,temp,load,online
```

- `MODE`: BOOT, CALIB, STAND, WALK, RECOVER, JUMP, BIPED, FAULT, IDLE
- `index` 0..11: FL, FR, RL, RR × (vai, hông, gối)
- `temp`, `load` = -1 nếu không có

Thử từ máy tính (cần `pyserial`):

```bash
python3 tools/send_test.py /dev/ttyACM0
```

## Ghép vào firmware điều khiển

Phần vẽ (`src/ui.cpp`) chỉ cần một struct `Telemetry` (`src/telemetry.h`): điền số từ IMU và servo
vào đó rồi gọi `uiDraw`. Mỗi lần đẩy khung hình chặn CPU vài chục ms, nên đừng gọi nó trong vòng
điều khiển 50 Hz; cần chuyển sang DMA trước khi ghép.
