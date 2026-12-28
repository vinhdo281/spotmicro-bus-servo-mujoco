# ESP32 Wi-Fi Bridge & Web Control cho SpotMicro

Firmware chạy trên **ESP32 (DevKit V1 / WROOM-32)** làm bộ phát Wi-Fi + máy chủ Web điều khiển không dây + cầu nối UART2 sang **STM32H523**.

## Nạp firmware
```powershell
C:\Users\Administrator\.platformio\penv\Scripts\pio.exe run -d "E:\Dog Robot\firmware\esp32_wifi" -t upload
```

## Kết nối dây (logic 3.3 V trực tiếp, không cần mạch chuyển mức)
| ESP32 | STM32H523 (WeAct) | Ghi chú |
|---|---|---|
| `GPIO16 (RX2)` | `PA2 (USART2_TX)` | Telemetry JSON 10 Hz + phản hồi lệnh từ STM32 |
| `GPIO17 (TX2)` | `PA3 (USART2_RX)` | Lệnh điều khiển + calib từ Web xuống STM32 |
| `GND` | `G (GND)` | Bắt buộc nối chung GND |
| `5V / VIN` | Từ mạch hạ áp BEC 5V riêng | **Không** lấy từ chân 3V3 của STM32 |

## Sử dụng
1. Cấp nguồn robot → điện thoại hoặc máy tính kết nối Wi-Fi **`SpotMicro-Robot`** (mật khẩu **`12345678`**).
2. Mở trình duyệt vào **`http://192.168.4.1`**:
   - **Tab Điều khiển:** Đứng 4 chân, Chạy 4 chân, Đứng/Ngồi 2 chân, cần lái, nút đi ngang trái/phải, kịch bản tự động trái↔phải, bật/tắt VMC, dừng khẩn cấp.
   - **Tab Calib Servo & Góc 0:** Đưa 12 khớp tới **Góc lắp 90°** (`vai 0°`, `hông -44.34°`, `gối -2.48°`), về **Góc 0**, nhích `±1°/±5°`, đổi chiều, đặt làm 0 và lưu vào Flash STM32.
3. Hoặc từ máy tính đang mở `sim_panel.py`, chuyển sang tab **Calib Servo & Góc 0** → chọn đối tượng **Robot thật qua ESP32 Wi-Fi** (`http://192.168.4.1`) để calib đồng bộ trực tiếp.
