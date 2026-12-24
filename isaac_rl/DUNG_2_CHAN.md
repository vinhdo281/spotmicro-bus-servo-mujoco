# Đứng và đi bằng 2 chân sau

## 1. Vì sao cần đế

Đứng trên 2 bàn chân tròn (tiếp xúc điểm) vượt quá sức servo 20 kg·cm: mô hình LQR cho thấy chỉ lệch 0,6° đã cần
10–100 N·m, trong khi servo có 1,96 N·m. Thêm đế phẳng ngắn thì đứng được mà không cần cảm biến hay mạng.

## 2. Đế cần in (2 cái, cho 2 bàn chân SAU)

| Thông số | Giá trị |
|---|---|
| Dài (theo hướng tiến) | 70 mm, chia đều 35 mm trước và 35 mm sau tâm quả cầu bàn chân |
| Rộng | 30 mm |
| Mặt đáy | phẳng, thấp hơn tâm quả cầu bàn chân 16 mm (bằng đáy quả cầu hiện tại) |
| Góc lắp | mặt đáy hợp với đường thẳng *trục gối → tâm bàn chân* một góc **64°** (nhìn ngang) |
| Chiều nghiêng | ở tư thế 4 chân, gót (phía đuôi) thấp hơn mũi: đế nghiêng 17°, chỉ gót chạm đất |
| Vật liệu đáy | dán cao su hoặc TPU để bám (mô phỏng dùng hệ số ma sát 1,0 ± 40 %) |

Cỡ đã thử trong MuJoCo (đứng dậy + giữ, ngẫu nhiên mức 1,0): ±3 cm đạt 94 %, ±3,5 cm đạt 100 %, ±4 cm đạt 100 %.
Đế ±2 cm trở xuống không đứng được. Gắn đế vẫn đi 4 chân được và vẫn tự đứng dậy sau ngã 90°/180° (đã thử).

## 3. Chạy thử trên máy tính

Chạy từ thư mục gốc của dự án, bằng `D:\isaac_env\Scripts\python.exe`:

```powershell
# bảng số liệu đứng dậy / bị đẩy / ngồi xuống (không dùng mạng)
python isaac_rl\stand_soles.py --sole 0.035 0.035
# xem đứng dậy rồi ngồi xuống
python isaac_rl\stand_soles.py --view --sole 0.035 0.035
# đi 2 chân bằng mạng (phím mũi tên để đi/xoay, Backspace để làm lại)
python isaac_rl\eval_biped_sole.py isaac_rl\runs\walk2leg_sole\model_best.pt --view
# hoặc viewer có bảng Roll/Pitch/Yaw
python isaac_rl\live_viewer.py --task biped_walk --sole --watch_dir isaac_rl\runs\walk2leg_sole\model_best.pt
```

### Mạng đi 2 chân đã chọn: `isaac_rl\runs\walk2leg_sole\model_best.pt`

Đo trong MuJoCo (nhiễu mức 1,0), lái ngẫu nhiên 30 s có lực đẩy: không ngã 48/48 (cả INT8).

| Lệnh | Đạt được |
|---|---|
| tiến 0,10 / 0,15 m/s | 0,11 / 0,16 m/s |
| lùi 0,06 m/s | 0,044 m/s |
| xoay ±0,4 rad/s | +0,39 / −0,45 rad/s |
| lắc ngang | dưới 2° |

Giới hạn lệnh: tiến lùi −0,08…0,15 m/s, xoay ±0,5 rad/s, không đi ngang (không có khớp xoay hông).

Lưu ý: bản train lâu hơn (`walk2leg_sole_v4`) lắc 5–9°, đừng dùng.

## 4. Train lại

```powershell
python isaac_rl\build_usd.py --sole
python isaac_rl\train.py --task biped_walk --sole --mirror_coef 0.5 --headless --out isaac_rl\runs\<tên mới>
```

## 5. Trên robot (STM32H523)

1. Gắn đế, rồi build với cờ `-DHAS_REAR_SOLES` (thêm vào `build_flags` trong `firmware\robot\platformio.ini`).
   Không có cờ này lệnh `stand2` bị từ chối, để tránh ngã từ 30 cm khi chưa gắn đế.
2. `stand` (đứng 4 chân) → `stand2` (đứng 2 chân, khoảng 7 giây) → `v vx 0 wz` (đi/xoay) → `sit2` (ngồi xuống).
   Giữ nút KEY khi đang đứng 2 chân cũng là `sit2`. Nút STOP vẫn cắt lực ngay (robot sẽ đổ).
3. `firmware\robot\src\policy_data.h` đã được xuất sẵn với mạng walk bạn đã duyệt và mạng đi 2 chân (flash 364/512 KB). Xuất lại:
   `python firmware\robot\tools\export_policy.py --walk isaac_rl\runs\walk\model.pt --recover --hind isaac_rl\runs\walk2leg_sole\model_best.pt`
   Không có mạng `hind` thì `stand2` chỉ đứng theo bảng, không đi.
4. Nếu đổi quỹ đạo trong `isaac_rl\biped_ref.py`: chạy `python firmware\robot\tools\export_stand_ref.py`.
5. Walk 4 chân trên firmware nay cũng có tự đứng dậy theo tư thế mẫu (`recover_keys.h`) và giữ hướng như viewer.

### Lần thử đầu trên robot thật

- Treo robot hoặc đỡ bằng tay, chạy `stand2` trên sàn phẳng, cứng.
- Theo dõi nhiệt servo gối: khi đứng 2 chân mỗi gối giữ khoảng 0,6 N·m (30 % lực tối đa). Không để đứng lâu khi chưa đo nhiệt.
- Bảng đã cộng sẵn phần bù võng servo tính từ mô phỏng (kp = 22). Servo thật cứng hoặc mềm hơn thì thân sẽ lệch so với
  bảng; lệch quá 29° firmware tự cắt lực.
- Code C++ mới biên dịch được bằng PlatformIO nhưng chưa chạy trên máy tính hay robot (PC không có compiler để chạy
  `test_core.cpp` / `sim_test.py`).
