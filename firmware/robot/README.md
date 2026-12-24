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
pin < 6,4 V, vòng lặp bị trễ liên tục.

**Ngã thì tự đứng dậy, không nhả lực**, kể cả khi đang đứng 2 chân sau (`stand2`/`sit2`) hay chạy mạng biped:
firmware chuyển ngay sang mạng 4 chân có tự đứng dậy (`walk`, keyframe + PPO), lệnh đi về 0. Màn hiện
`NGA (2 CHAN)>TU DUNG DAY`, chế độ `RECOVER`; `status` đếm số lần ngã.
- Ngã từ 2 chân mà đang chúi về trước: trước khi chạy keyframe, chân trước duỗi về tư thế đứng để đỡ thân, chân sau
  giữ nguyên (thường 0,1–0,2 s, tối đa 1 s). Keyframe làm cho robot 4 chân nằm nghiêng / ngửa; áp ngay lên robot còn
  đứng 2 chân thì chân sau đạp, hất robot lật ngửa (MuJoCo: đẩy trước 10 N → lưng chạm đất, 4,4 s mới dậy).
- Lệnh đi bị khoá cho tới khi gửi lệnh 0 (teleop: `x`), để robot vừa đứng dậy không chạy tiếp theo lệnh cũ.
- Đứng 2 chân lại mà không nhả lực: `x`, `t` (đang chạy 4 chân thì `stand` đưa về tư thế đứng), rồi `h`.
- `autorec 0`: ngã thì nhả lực và báo lỗi như cũ (khi thử trên giá / dây treo). Không có mạng 4 chân nào biết
  tự đứng dậy qua được bài tự kiểm tra thì cũng nhả lực như cũ.

**Đi và đứng 4 chân** (mạng `walk` = `isaac_rl/runs/walk_terrain_v4/model_9700.pt`, đã thử trong MuJoCo, chưa thử trên robot):

| Lệnh USB | Mặc định | Tác dụng |
|---|---|---|
| `vmc 1\|0` | bật | đứng yên khoảng 1 s thì giữ thân phẳng (roll, pitch), kể cả khi vừa dừng trên dốc |
| `wide 1\|0` | bật | dang 4 vai thêm 0,15 rad khi đi và đứng, khó bị đẩy lật ngang hơn; đi ngang và xoay chậm hơn một chút |
| `kick 1\|0` | bật | bắt đầu đi trên dốc mà chân nhún tại chỗ thì tăng lệnh lên 0,35 m/s trong 0,8 s |

- `status` hiện góc dang vai và số lần đã gỡ kẹt. Muốn so sánh thì tắt từng cái một.
- Luật điều khiển nằm ở `src/core/vmc.h`, phải giữ giống `isaac_rl/vmc.py`.

**Đứng, đi 2 chân sau và ngồi xuống** (mạng `hind` = `isaac_rl/runs/facet12_smooth_s11/model_7700.pt`, đã thử trong MuJoCo,
chưa thử trên robot). Chỉ dùng được khi bàn chân sau đã vát và build với `-DHAS_REAR_SOLES`; không có cờ này `stand2` bị từ chối.

| Lệnh USB | Tác dụng |
|---|---|
| `stand2` | đứng dậy từ tư thế `stand`. Cần đứng yên 0,6 s trước đó để đo độ dốc sàn; in ra độ dốc đo được |
| `sit2` | dừng bước, đứng êm 1 s, hạ người (mạng vẫn giữ thăng bằng), duỗi chân trước đỡ rồi về 4 chân, 4–6 s |
| `slope 1\|0` | mặc định bật: chỉnh tư thế đứng dậy theo độ dốc sàn |

- Dốc tối đa khoảng 3°. Tắt bù dốc thì dốc ±3° lần nào cũng ngã; có bù thì đứng dậy được khoảng 7–9 trên 10 lần. 5° thì không
  tin cậy, `stand2` cảnh báo khi đo được trên 4°.
- Xoay tại chỗ: để lệnh khoảng 0,2 rad/s. Mức 0,4 cho tốc độ xoay thật khoảng 1 rad/s và hay ngã.
- Ngồi xuống mà ngã, hoặc ngồi bệt không về được 4 chân, thì robot tự đứng dậy như mọi lần ngã khác.
- Hằng số nằm trong `src/core/stand_ref.h`, xuất từ `isaac_rl/biped_ref.py`; công thức bù dốc ở `src/core/slope.h`.

**Góc nghiêng từ IMU** (`Robot::imu`): gia tốc được trộn thẳng, không chuẩn hoá và không bỏ mẫu lệch xa 1 g. Cách cũ làm góc lệch
trung bình 3° (lúc xấu tới 10°) khi robot đang bước. Cảm biến đặt ở ±8 g để không bị bão hoà.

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
