# Sơ đồ nối dây FULL — SpotMicro (STM32H523 + ESP32 Wi-Fi + 12 Bus Servo + MPU6500 + ST7789)

Xem hình sơ đồ trực quan tại [WIRING_FULL.svg](WIRING_FULL.svg).

---

## 1. Kiến trúc tổng thể
- **WeAct STM32H523CET6 (240 MHz):** chạy toàn bộ điều khiển thời gian thực **50 Hz** (đọc IMU 200 Hz, đọc/gửi 12 servo bus, mạng PPO 4 chân đa hướng `walk_natural_v2` + mạng 2 chân `facet12_smooth_s11` + VMC 2 trục + bảo vệ quá nhiệt/sụt áp/ngã).
- **ESP32 DevKit:** chỉ làm nhiệm vụ **phát Wi-Fi** (`SpotMicro-Robot` / pass `12345678`, IP `http://192.168.4.1`), chạy **Web điều khiển + Calib Servo không dây**, và truyền lệnh / nhận telemetry JSON 10 Hz với STM32 qua **UART2**.

---

## 2. Hệ thống nguồn (tách 2 nhánh — nối chung 1 điểm GND)
| Thành phần | Nguồn cấp | Ghi chú bắt buộc |
|---|---|---|
| **Pin chính** | LiPo 2S **7.4 V** (đầy 8.4 V), xả ≥ 25C, 2200–5000 mAh | Gắn công tắc tổng + cầu chì **20 A**, dây nguồn ≥ 16 AWG |
| **12 Servo bus 20 kg (ZLink V+)** | Trực tiếp từ **Pin 2S (7.4–8.4 V)** | Gắn thêm tụ lọc **2200 µF / 16 V** gần mạch chia nguồn servo; chia 2 nhánh (Trái 6 con, Phải 6 con) để giảm sụt áp |
| **Mạch hạ áp BEC 5 V (≥ 3 A)** | IN: Pin 2S (7.4–8.4 V) → OUT: **5.0 V** | Dùng loại MP1584 / LM2596 / UBEC 5V 3A–5A |
| **WeAct STM32H523** | Chân **`5V`** ← OUT BEC 5 V | Board tự hạ xuống 3.3 V cho chip, IMU, màn hình |
| **ESP32 DevKit** | Chân **`5V / VIN`** ← OUT BEC 5 V | **Không** lấy từ chân `3V3` của STM32 vì Wi-Fi ăn dòng xung 300–500 mA |
| **GND chung (Star Ground)** | Nối chung tất cả `GND`: Pin, BEC, ZLink, STM32, ESP32, MPU6500, ST7789, E-Stop | Thiếu GND chung sẽ lỗi UART & servo không nhận lệnh |

---

## 3. Bảng chân nối dây chi tiết trên STM32H523CET6

### A. STM32H523 ↔ ESP32 Wi-Fi Bridge (UART2 — logic 3.3 V trực tiếp)
| STM32H523 | ESP32 DevKit | Chức năng |
|---|---|---|
| **`PA2` (`USART2_TX`)** | **`GPIO16` (`RX2`)** | STM32 gửi telemetry JSON 10 Hz & phản hồi lệnh lên ESP32 |
| **`PA3` (`USART2_RX`)** | **`GPIO17` (`TX2`)** | ESP32 gửi lệnh điều khiển `v vx vy wz` / `stand` / `calib` xuống STM32 |
| **`G` (`GND`)** | **`GND`** | Mass chung tín hiệu |

### B. STM32H523 ↔ Mạch chuyển bus servo ZLink & 12 Servo ZL (USART1 — 3.3 V)
| STM32H523 | Mạch ZLink | Ghi chú |
|---|---|---|
| **`PA9` (`USART1_TX`)** | **`RX`** | Truyền gói lệnh `#001P1500T0020!` |
| **`PA10` (`USART1_RX`)** | **`TX`** | Đọc góc thực `PRAD` & điện áp/nhiệt độ `PRTV` |
| **`G` (`GND`)** | **`GND`** | Mass chung bus |

**Thứ tự ID 12 servo (đấu nối tiếp thành 2 nhánh từ mạch ZLink):**
| Chân | Vai (`j%3=0`) | Hông (`j%3=1`) | Gối (`j%3=2`) | Nhánh dây đề xuất |
|---|---|---|---|---|
| **Trước trái (FL)** | `j=0` → **ID 1** | `j=1` → **ID 2** | `j=2` → **ID 3** | Nhánh Trái |
| **Trước phải (FR)** | `j=3` → **ID 4** | `j=4` → **ID 5** | `j=5` → **ID 6** | Nhánh Phải |
| **Sau trái (RL)** | `j=6` → **ID 7** | `j=7` → **ID 8** | `j=8` → **ID 9** | Nhánh Trái |
| **Sau phải (RR)** | `j=9` → **ID 10** | `j=10` → **ID 11** | `j=11` → **ID 12** | Nhánh Phải |

### C. STM32H523 ↔ IMU MPU6500 (I2C1 — 3.3 V)
| STM32H523 | MPU6500 | Ghi chú |
|---|---|---|
| **`3V3`** | **`VCC`** | Chỉ cấp 3.3 V |
| **`G` (`GND`)** | **`GND`** và **`AD0`** | Nối `AD0` xuống `GND` để cố định địa chỉ I2C `0x68` |
| **`PB6` (`I2C1_SCL`)** | **`SCL`** | Xung nhịp I2C 400 kHz |
| **`PB7` (`I2C1_SDA`)** | **`SDA`** | Dữ liệu I2C |

*Vị trí lắp IMU:* gắn phẳng ngay tâm thân robot; kiểm tra bằng lệnh `imu` phải ra `g = 0 0 -1` khi đứng thẳng (nếu gắn xoay hướng thì dùng `imumap +y -x +z` rồi `save`).

### D. STM32H523 ↔ Màn hình TFT ST7789 240×240 (SPI1 — 3.3 V)
| STM32H523 | ST7789 |
|---|---|
| **`3V3`** | `VCC` (tuyệt đối không cấp 5V) |
| **`G`** | `GND` |
| **`PA5`** | `SCL / SCK` |
| **`PA7`** | `SDA / MOSI` |
| **`PB15`** | `RES / RST` |
| **`PB14`** | `DC` |
| **`PB13`** | `CS` |
| **`PB10`** | `BLK / BL` (đèn nền) |

### E. Nút nhấn & Cổng nạp
| STM32H523 | Thiết bị | Chức năng |
|---|---|---|
| **`PB12` ↔ `G`** | Nút ấn ngoài (**E-Stop**) | Nhấn = ngắt lực cả 12 servo ngay lập tức |
| **`PA0`** | Nút `KEY` có sẵn trên WeAct | Nhấn ngắn: đổi giao diện màn; giữ 1.2 s: IDLE → Stand → Run → Stop |
| **`SWDIO / SWCLK / 3V3 / G`** | ST-Link V2 | Nạp & debug firmware STM32H523 |

---

## 4. Quy trình lắp servo & Calib góc 0 nhanh (không cần thước đo góc)
1. Đặt ID từng servo từ `1..12` (cắm **từng con một** vào ZLink, vào tab **Calib Servo & Góc 0** trên Web hoặc Serial gửi `scan` → `setid 0 X`).
2. Kê khung robot lên giá đỡ (4 chân treo không chạm đất). Kết nối Wi-Fi **`SpotMicro-Robot`** (pass `12345678`) → mở **`http://192.168.4.1`** → tab **Calib Servo & Góc 0**.
3. Bấm **"Góc lắp 90° (`mount90`)"** trước khi vặn ốc cần servo (khi `zero = 1500`):
   - **Vai (ID 1, 4, 7, 10):** đứng ở `0°` (`xung 1500`) → lắp cụm vai **thẳng đứng vuông góc 90°** nhìn từ trước.
   - **Hông (ID 2, 5, 8, 11):** xoay tới **`−44.34°`** (`xung 1500 ∓ 328`) → lắp đùi **thẳng đứng vuông góc 90°** hướng xuống đất. *(Bắt buộc `q=0` nằm sát `1500` vì hông dùng tới `±128.9° / ±135°` khi tự lật dậy!)*
   - **Gối (ID 3, 6, 9, 12):** xoay tới **`−2.48°`** (`xung 1500 ∓ 18`) → lắp cẳng chân **vuông góc 90° (chữ L)** với đùi.
4. Vặn ốc cố định tất cả cần servo → bấm **"Về góc 0 (`home0`)"**:
   - Đùi sẽ tự ngả ra sau `44.34°`, cẳng chân chĩa ra trước `43.18°` (góc trong gối `92.5°`), bàn chân nằm ngay dưới khớp hông.
5. Kiểm tra chiều từng khớp bằng nút `+5°` (sai chiều thì bấm đảo **`+1 / -1`**), tinh chỉnh từng `±1°` nếu hơi lệch, sau đó bấm **"Đặt 12 khớp làm 0 (`zero`)"** → **"Lưu Flash STM32 (`save`)"**.
