# Firmware robot chó (STM32H523)

Đọc IMU và 12 servo, chạy mạng PPO ở 50 Hz, hiện trạng thái lên màn ST7789.

**Đã kiểm tra:** build cho STM32H523; code điều khiển chạy vòng kín trong MuJoCo với model `a1`, `a2` cũ.
**Chưa kiểm tra:** chưa nạp lên board, chưa thử với servo, IMU, màn thật. Servo là 众灵 dòng ZP, bản 20 kg; lệnh lấy từ nguồn không chính thức, chưa thử trên servo thật.

## Khi train xong

`rl/runs/` không được đưa lên git, nên `git pull` không mang model về. **Chép tay** file
`E:\Dog Robot\rl\runs\b1\model.pt` (và `d2` nếu cần) từ máy train sang `rl/runs/b1/model.pt` trên máy này, rồi:

```bash
python3 -m venv ~/dogrobot-venv && ~/dogrobot-venv/bin/pip install torch numpy mujoco   # làm một lần
cd firmware/robot
P=~/dogrobot-venv/bin/python
$P tools/sim_test.py ../../rl/runs/b1/model.pt --latency 1 --noise   # thử code firmware trong mô phỏng
$P tools/export_policy.py --walk ../../rl/runs/b1/model.pt           # thêm --biped ../../rl/runs/d2/model.pt nếu cần
~/.platformio/penv/bin/pio run -t upload
```

- `b1` (46 ngõ vào) gồm đi, tự đứng dậy và nhảy. Dùng `c1` thì thêm `--recover`.
- `export_policy.py` chỉ cần `torch` và `numpy`. `sim_test.py` cần thêm `g++` (chạy trên Linux).
- Firmware tự kiểm tra mạng lúc khởi động; sai số lớn thì không dùng mạng đó.

## Nối dây

| Thiết bị | STM32H523 |
|---|---|
| Màn ST7789 | như [../tft_monitor/wiring.svg](../tft_monitor/wiring.svg) |
| MPU6500: VCC / GND / SCL / SDA / AD0 | 3V3 / G / PB6 / PB7 / G |
| ZLink: RX | PA9 (TX) |
| ZLink: TX | PA10 (RX) |
| ZLink: GND | G |
| Nút tắt khẩn | PB12 và G |

Servo lấy nguồn từ pin, **không** lấy từ STM32. Nối chung GND. Chân tín hiệu chỉ 3,3 V.

## Nút

| Nút | Thao tác |
|---|---|
| PB12 | nhấn là nhả lực cả 12 servo ngay |
| KEY ngắn | đổi giao diện màn |
| KEY giữ 1,2 s | IDLE → đứng dậy → chạy mạng → tắt; đang lỗi thì xoá lỗi |

Nên lắp nút PB12 trước khi cho robot có lực: KEY phải giữ 1,2 s mới tắt.

## Hiệu chỉnh lần đầu (bắt buộc, làm một lần)

Mở `pio device monitor` rồi gõ lệnh (`help` để xem hết). **Kê robot lên giá, chân không chạm đất.**

1. **ID servo** (1..12): cắm **một** servo, `scan`, rồi `setid 0 1`. Lặp cho từng servo.
   Thứ tự: FL vai, hông, gối (1,2,3), FR (4,5,6), RL (7,8,9), RR (10,11,12).
2. **IMU**: `imu`. Đứng thẳng phải ra `0 0 -1`; chúi mũi thì số đầu tăng; nghiêng phải thì số thứ hai giảm.
   Sai thì đổi `imumap`, ví dụ `imumap +y -x +z`.
3. **Chiều quay**: `jog 0 10`, `release`, làm cho cả 12 khớp (0..11). Máy in chiều đúng và lệnh `dir` cần gõ nếu sai.
4. **Mốc 0**: `release`, đặt chân đúng tư thế chuẩn, `zero`.
   Tư thế chuẩn: chân thẳng đứng khi nhìn từ trước; đùi ngả ra **sau** 44° so với phương đứng;
   cẳng chân chĩa ra **trước** 43°; gối gập khoảng 92°; bàn chân nằm ngay dưới khớp hông.
5. `save`.

6. **Tăng tốc bus** (nên làm sau khi mọi thứ chạy ở 115200): `setbaud 1000000`, rồi `save`.
   Bảng mã baud lấy từ diễn đàn, chưa kiểm chứng. Dây dài nối 12 servo có thể không chịu được 1 Mbps: nếu `status` báo
   nhiều timeout thì `setbaud 115200`.
7. **Nhiệt độ và điện áp**: gõ `raw #001PRTV!`. Màn phải hiện được điện áp; nếu hiện `--V` thì gửi dòng trả lời để sửa bộ đọc.

`range` mặc định 270 (độ ứng với xung 500..2500). Kiểm tra theo thông số servo của bạn.

## Chạy

Trên giá: `stand`, xem chân có về đúng tư thế chuẩn không, `run`, rồi `bench`.
Đặt xuống đất và lái bằng bàn phím:

```bash
python3 tools/teleop.py /dev/ttyACM0     # t đứng dậy, r chạy, w/s a/d z/c, SPACE tắt
```

Mất lệnh quá 0,5 s thì robot đứng tại chỗ. Firmware tự nhả lực khi: mất IMU, mất servo, servo ≥ 70 °C,
pin < 6,4 V, ngã (mạng không có tự đứng dậy), vòng lặp bị trễ liên tục.

## Đo đáp ứng board qua web (chỉ cần ST-Link)
```bash
pio run -e bench -t upload                          # bản đo: có tải mạng PPO, không bao giờ điều khiển servo
~/pyocd-venv/bin/python tools/web_monitor.py        # mở http://127.0.0.1:8765
```
Web đọc biến `g_mon` trong RAM khi chip đang chạy. Nạp `stlink` thì chạy với `--env stlink`. Công cụ pyocd khác gắn vào robot đang chạy phải thêm
`-O resume_on_disconnect=false`: mặc định của pyocd làm chip bị watchdog reset lúc ngắt kết nối (chân mất lực).
**Tắt web monitor trước khi nạp** (hai bên cùng giữ ST-Link). Không rút dây giữa lúc nạp: flash ghi dở sẽ gây
NMI (lỗi ECC), nạp tiếp báo `flash uninit timed out`; khi đó `pyocd erase -t stm32h523cetx --mass` rồi nạp lại.

Số đo ngày 2026-12-14 (WeAct H523, 240 MHz, mạng đo thử 112k tham số, đã cắm MPU6500 (đọc 0,4 ms), chưa cắm servo): 50 Hz, chu kỳ
18,5–22,2 ms, việc mỗi nhịp 6,4 ms, mạng 5,2 ms, vẽ một khung 5–7,5 ms, đẩy SPI cả khung 73 ms (chia dải 2,5 ms), 5 fps.

## Tốc độ bus servo

Ở 115200, gửi lệnh cho 12 servo mất khoảng 15,6 ms trong nhịp 20 ms. Số servo đọc lại được mỗi nhịp
(thường 0 đến 1) tuỳ tốc độ baud và thời gian servo trả lời; phần còn lại được ước lượng.
**Gõ `bench` để xem số thật.** Nếu đang có lực mà 0,5 s không đọc được servo nào, firmware nhả lực
và báo `BUS CHAM`, vì khi đó không còn phát hiện được mất servo, quá nhiệt hay pin yếu.
Cách xử lý: `setbaud 1000000` rồi `save`.

Nếu mạng chạy lâu quá, không còn khe để đọc, firmware thỉnh thoảng bỏ một khung lệnh để lấy chỗ đọc
(`bench` hiện số khung đã bỏ; nhiều thì nên tăng baud).

Trong mô phỏng, mạng cũ vẫn đi được kể cả khi không đọc servo nào, nhưng servo mô phỏng ngoan hơn servo thật.

## Chưa làm / còn giả định

- Định dạng trả lời nhiệt độ và điện áp (`PRTV`) chưa có tài liệu. Nếu màn hiện `--V` thì **bảo vệ pin không hoạt động**.
- Servo không báo tải.
- Mạng biped không có bước chuyển từ đứng 4 chân: phải giữ robot đứng thẳng bằng tay rồi mới `run`.
- `tools/sim_test.py` cần `g++`.
