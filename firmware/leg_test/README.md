# Firmware Test 1 Bên Chân + MPU6500 + Màn ST7789 (STM32H523)

Project PlatformIO gọn nhẹ tại `firmware/leg_test` để kiểm tra **cùng lúc** 1 bên chân (3 hoặc 6 servo bus ZL), **MPU6500**, và **màn hình TFT ST7789 240x240** trước khi lắp đủ 12 servo chạy RL.

## 1. Sơ đồ nối dây (khớp với `firmware/robot` và `firmware/tft_monitor`)

| Thiết bị | Chân STM32H523 | Ghi chú |
|---|---|---|
| **ST7789 240x240** | `PA5`=SCK, `PA7`=MOSI, `PA6`=MISO, `PB13`=CS, `PB14`=DC, `PB15`=RST, `PB10`=BL | Nguồn `3V3` & `G` |
| **MPU6500 / MPU6050** | `PB6`=SCL, `PB7`=SDA, `AD0`=`G` | Nguồn `3V3` & `G` |
| **Bus Servo (ZLink)** | `PA9`→`RX`, `PA10`→`TX`, `G`=`G` | `115200 baud` |
| **Bus Servo (Nối thẳng 1kΩ)** | `PA9`—`[1kΩ]`—`+`—`S`, `PA10`—`+`—`S` | Cấp nguồn riêng `6.0–8.4V` cho servo, chung `GND` |
| **Nút ngắt lực** | `PA0` (`KEY` có sẵn), `PB12` (nút ngoài xuống `GND`) | Nhấn lúc đang chạy = **nhả lực ngay** |

## 2. Biên dịch & Nạp code

**Qua ST-Link (`pyocd` — đã cấu hình sẵn):**
```powershell
C:\Users\ADMIN\.platformio\penv\Scripts\pio.exe run -d firmware\leg_test -e stlink -t upload
```

**Hoặc qua USB-C (DFU — giữ `BOOT0`, bấm `NRST`, thả `BOOT0`):**
```powershell
C:\Users\ADMIN\.platformio\penv\Scripts\pio.exe run -d firmware\leg_test -e dfu -t upload
C:\Users\ADMIN\.platformio\penv\Scripts\pio.exe device monitor -d firmware\leg_test
```

## 3. Mở trang Web Test 1 bên chân + MPU6500 + ST7789

Chạy server web kết nối thẳng qua **ST-Link** (không cần cắm dây USB-C thứ hai):
```powershell
C:\Users\ADMIN\.platformio\penv\Scripts\python.exe firmware\leg_test\tools\web_test.py --open
```
Hoặc kết nối qua **USB-C Serial** (thay `auto` bằng `COMx` nếu cần):
```powershell
C:\Users\ADMIN\.platformio\penv\Scripts\python.exe firmware\leg_test\tools\web_test.py --serial auto --open
```
*(Lưu ý: Tắt trang web trước khi chạy `pio run -t upload` vì chỉ một chương trình giữ ST-Link tại một thời điểm).*

## 4. Quy trình test 1 bên chân đề xuất (an toàn trên giá đỡ)

1. Bật nguồn STM32 trước, bật nguồn servo sau (mặc định khi boot **luôn nhả lực**).
2. Nhìn màn hình ST7789:
   - Trang 0 (`CHÂN & MPU`): kiểm tra **Roll / Pitch / Horizon** phản ứng mượt khi nghiêng mạch; kiểm tra số servo tự quét thấy bên dưới.
   - Bấm ngắn nút **`KEY (PA0)`** để chuyển qua **Trang 1 (`MPU Horizon lớn`)** hoặc **Trang 2 (`Bảng BUS`)**.
3. Mở Serial Monitor (`115200` baud) gõ lệnh:
   - `scan` — kiểm tra tất cả ID đang cắm, góc hiện tại, nhiệt độ, điện áp pin.
   - `leg FL` (hoặc `leg FR` / `leg 1 2 3`) nếu mới cắm **1 chân 3 servo**; hoặc `side L` / `side R` nếu cắm **cả 1 bên 6 servo**.
   - `jog <id> 10` — nhích nhẹ từng khớp `±10°` để chắc chắn đúng chiều URDF (`-goi` nhấc bàn chân lên, `-hong` đưa chân ra trước, sai thì `dir <id> -1`).
   - Đặt chân về dáng đứng thẳng tự nhiên, gõ `zero` để lấy mốc `0°`.
   - `check` (hoặc **nhấn giữ nút `KEY > 1.2s`**) — test lần lượt từng khớp quanh vị trí hiện tại rồi tự nhả lực.
   - `gait` — chạy thử bước đi trot 50 Hz (**khóa vai ở 0°**, chân trước/sau cùng bên bước ngược pha 180°). Bấm `KEY` bất kỳ lúc nào để dừng ngay!
   - `tilt` — nghiêng cảm biến MPU xem các khớp bù góc nghiêng (kiểm tra đồng bộ **MPU → STM32 → Servo → ST7789**).
