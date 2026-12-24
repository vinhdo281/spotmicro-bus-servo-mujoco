# Hiệu chỉnh mốc 0 chân sau trái (servo ID 1 vai, 2 hông, 3 gối)

Chỉ cần bo WeAct STM32H523 + bus servo (PA9/PA10, như `firmware/leg_test`). Không cần IMU, màn hình.

```powershell
C:\Users\ADMIN\.platformio\penv\Scripts\pio.exe run -d firmware\leg_calib -e stlink -t upload
C:\Users\ADMIN\.platformio\penv\Scripts\pio.exe device monitor -d firmware\leg_calib
```

Quy trình (kê chân lên giá): `free` → đặt tay chân vào tư thế chuẩn (`live` để xem số) → `jog 1 10`, `jog 2 10`, `jog 3 10`
kiểm tra chiều (sai thì `dir J -1`) → `free`, đặt lại tư thế chuẩn → `zero` → `home` để kiểm tra → `show`.

Tư thế chuẩn: chân thẳng đứng khi nhìn từ trước; đùi ngả ra **sau** 44° so với phương đứng; cẳng chân chĩa ra **trước** 43°;
gối gập khoảng 92°; bàn chân ngay dưới khớp hông.

`show` in sẵn các dòng `map/dir/setzero` (chân RL = khớp 6 7 8, ID 7 8 9) để dán vào Serial Monitor của `firmware/robot` rồi `save`.
Lệnh `setzero KHOP XUNG` mới thêm vào `firmware/robot/src/main.cpp` (đã biên dịch, chưa nạp).

## Trang web (qua USB-C Serial)

Nạp lại firmware `leg_calib` (có lệnh `web` mới), đóng Serial Monitor, rồi:
```powershell
C:\Users\ADMIN\.platformio\penv\Scripts\python.exe firmware\leg_calib\tools\web_calib.py --open
```
Trang `http://127.0.0.1:8769/` hiện góc/xung từng khớp theo thời gian thực, nút nhích ±1°/±5°, đảo chiều, lấy mốc 0, về mốc 0,
nhập góc, nhả lực, và nút lấy sẵn các dòng dán sang firmware/robot. Thêm `--serial COM5` nếu không tự tìm thấy cổng.

## Chế độ từng servo

Thêm số khớp (1 vai, 2 hông, 3 gối) vào lệnh để chỉ động tới đúng servo đó, servo khác giữ nguyên (đang nhả thì vẫn nhả):
`free 2` nhả lực khớp 2, `zero 2` lấy mốc 0 khớp 2, `home 2` về mốc 0, `go 2 -10` tới −10°, `jog 2 5` nhích 5°, `set 2 1480` nhập xung mốc 0.
Không có số khớp thì áp dụng cho cả 3. Trên trang web, mỗi thẻ servo có đủ các nút này và mô tả tư thế chuẩn riêng của khớp đó.
