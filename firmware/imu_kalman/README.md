# Test bộ lọc Kalman cho MPU6500

So sánh 5 cách ước lượng góc roll/pitch trên cùng một dữ liệu IMU. Firmware này **không** đụng tới servo.

| Tên | Là gì |
|---|---|
| COMP | lọc bù đang chạy trên robot (`robot/src/core/robot.cpp`), dùng làm mốc so sánh |
| KF | Kalman tuyến tính, trạng thái [góc, bias gyro] |
| EKF | Kalman mở rộng |
| UKF | Kalman unscented |
| HINF | lọc H vô cùng |

Bốn bộ lọc sau nằm trong `src/Filters.h` (chép từ `~/Filter`). Tham số chỉnh ở đầu file: `Q_ANGLE`, `Q_BIAS`, `R_MEAS`.

`R_MEAS` là phương sai trên **mỗi mẫu**, giá trị hiện tại chỉnh ở 50 Hz; ở đây lấy mẫu 200 Hz nên bộ lọc tin gia tốc kế
hơn. Trong test giả lập, đổi thành `36e-4f` (×4) làm sai số lúc rung của KF giảm từ 3,5° xuống 2,0°.

## Test không cần board

```bash
cd firmware/imu_kalman
g++ -O2 -std=c++17 -Isrc tools/test_kalman.cpp -o /tmp/test_kalman && /tmp/test_kalman
```

Dữ liệu giả lập: lắc ±20°, có 5 giây rung mạnh (4 m/s²), gyro lệch 0,2°/s (đã calib, giống robot) và 2°/s
(chưa calib). In sai số RMS của từng bộ lọc.

## Test trên board

Nối MPU6500 như firmware robot: VCC 3V3, GND, SCL = PB6, SDA = PB7, AD0 = GND. Cắm thêm cáp USB-C để nhận dữ liệu.

**Nạp firmware này sẽ ghi đè firmware robot.** Muốn chạy lại robot thì nạp lại từ `firmware/robot`.

```bash
~/.platformio/penv/bin/pio run -t upload          # ST-Link
python3 tools/log_plot.py --record 20             # ghi 20 s và vẽ (cần pyserial, matplotlib)
```

Lúc bắt đầu ghi, giữ board yên để calib gyro (khoảng 2 giây). Sau khi thấy `Dang ghi`: để yên 3 giây, nghiêng từ từ, rồi lắc mạnh, rồi để yên lại.

## Chỉnh bộ lọc trên dữ liệu đã ghi

Sửa `src/Filters.h`, sau đó chạy lại trên file cũ, không cần nạp board:

```bash
python3 tools/log_plot.py logs/imu_....csv --replay
```

## Giới hạn

- Roll và pitch lọc riêng, và coi tốc độ góc trục x/y của gyro là đạo hàm của roll/pitch. Chỉ đúng khi nghiêng nhỏ;
  gần ±90° (robot ngã, tự đứng dậy) các bộ lọc này sai. COMP lọc cả vector trọng lực nên không bị.
- Trục đang là trục của chip, chưa đổi sang trục thân robot (`imumap`).
