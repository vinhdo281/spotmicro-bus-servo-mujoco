# Kết quả đêm 18/12

Mọi số liệu dưới đây là **mô phỏng MuJoCo**. Chưa thử gì trên robot thật.

## Nên dùng gì

| Việc | Đề xuất | Trạng thái |
|---|---|---|
| Đi 4 chân, robot hiện tại (chân bi) | `runs/walk_nosole_v2/model.pt` + hiệu chỉnh `nosole_v2` | **Đã đổi firmware sang bản này** (18/12 sáng, đã biên dịch, chưa chạy robot thật) |
| Nhảy | chuỗi nhảy lập trình `jump_script.py` | Có trong viewer (`--jump_script`), chưa đưa vào firmware |
| Đứng và đi 2 chân sau (cần đế) | xem `DUNG_2_CHAN.md` | Đã đưa vào firmware (`stand2`, `sit2`) |
| Đi 4 chân khi đã gắn đế | `runs/walk_sole_v1/model.pt`, `--calib off` | Ứng viên |

## Walk mới so với walk đã duyệt (không đế)

| Lệnh | Walk đã duyệt + `mujoco` | `walk_nosole_v2` + `nosole_v2` |
|---|---|---|
| Tiến 0.15 / 0.30 m/s | 0.152 / 0.302 | 0.150 / 0.294 |
| Lùi 0.15 / 0.30 m/s | 0.150 / 0.301 | 0.151 / 0.300 |
| Xoay 0.6 rad/s | 1.11 (nghiêng 7.1°) | 0.73 (nghiêng 0.8°) |
| Ngang 0.12 m/s | 0.112 (nghiêng 1.6°) | 0.140 (nghiêng 1.1°) |
| Nghiêng khi đứng | 2.4° | 0.7° |
| Ngã nghiêng / lật ngửa, tự dậy | 4/4, 4/4 | 4/4, 4/4 |
| Lái ngẫu nhiên 30 s có xô đẩy | 0 ngã | 0 ngã (cả bản INT8) |

Nguyên nhân: walk cũ train khi Isaac bị giới hạn tốc độ quay thân (30 độ/s) do đặt sai đơn vị, nên
phải bù bằng bảng hiệu chỉnh. Walk mới train tiếp 1000 vòng trên physics đã sửa.

Hạn chế của walk mới: xoay tại chỗ không chậm hơn được khoảng 0.35 rad/s (trái) và 0.55 rad/s (phải).

## Nhảy

Policy nhảy cũ chỉ nhún (thân nâng 2.2 cm, chân không rời sàn) vì góc đích bị giới hạn 6 rad/s.
Chuỗi mới đổi thẳng góc đích để servo chạy hết tốc độ: cả robot rời sàn 0.05–0.06 s, thân nâng 4 cm,
240/240 lần không ngã (có sai số mô hình, trễ servo 10–40 ms). Đây là mức nhỏ, do servo 20 kg·cm.

**Trên robot thật:** nhảy làm bánh răng servo chịu va đập khi tiếp đất. Thử trên thảm, ít lần.

## Lệnh xem

```powershell
# walk mới + nhảy mới (phím J)
D:\isaac_env\Scripts\python.exe isaac_rl\live_viewer.py --watch_dir isaac_rl\runs\walk_nosole_v2\model.pt --calib nosole_v2 --jump_script

# walk đã duyệt, để so sánh
D:\isaac_env\Scripts\python.exe isaac_rl\live_viewer.py

# đứng và đi 2 chân sau (mũi tên để lái)
D:\isaac_env\Scripts\python.exe isaac_rl\live_viewer.py --task biped_walk --sole --watch_dir isaac_rl\runs\walk2leg_sole\model_best.pt
```

## Cách đã đổi firmware sang walk mới (đã làm xong, ghi lại để tham khảo)

1. Export:

```powershell
D:\isaac_env\Scripts\python.exe firmware\robot\tools\export_policy.py --walk isaac_rl\runs\walk_nosole_v2\model.pt --recover --hind isaac_rl\runs\walk2leg_sole\model_best.pt
```

2. Thay bảng hiệu chỉnh trong `firmware/robot/src/core/config.h` (bảng cũ chỉ đúng cho walk cũ):

```cpp
constexpr CmdCal CAL_VX_POS = {8, {0.03f, 0.085f, 0.145f, 0.202f, 0.247f, 0.294f, 0.323f, 0.371f},
                                  {0.075f, 0.10f, 0.15f, 0.20f, 0.25f, 0.30f, 0.35f, 0.42f}};
constexpr CmdCal CAL_VX_NEG = {8, {0.03f, 0.044f, 0.150f, 0.185f, 0.278f, 0.324f, 0.356f, 0.390f},
                                  {0.097f, 0.10f, 0.11f, 0.13f, 0.20f, 0.25f, 0.30f, 0.35f}};
constexpr CmdCal CAL_VY_POS = {6, {0.031f, 0.088f, 0.129f, 0.151f, 0.194f, 0.230f},
                                  {0.05f, 0.08f, 0.10f, 0.12f, 0.15f, 0.20f}};
constexpr CmdCal CAL_VY_NEG = {6, {0.037f, 0.073f, 0.089f, 0.106f, 0.136f, 0.205f},
                                  {0.05f, 0.08f, 0.10f, 0.12f, 0.15f, 0.20f}};
constexpr CmdCal CAL_WZ_POS = {7, {0.03f, 0.32f, 0.388f, 0.616f, 0.831f, 1.001f, 1.219f},
                                  {0.18f, 0.18f, 0.20f, 0.30f, 0.40f, 0.60f, 0.80f}};
constexpr CmdCal CAL_WZ_NEG = {6, {0.03f, 0.527f, 0.561f, 0.632f, 0.833f, 0.993f},
                                  {0.28f, 0.28f, 0.30f, 0.40f, 0.60f, 0.80f}};
constexpr float CAL_VX_FF_STRAFE = 0.03f;
constexpr float CAL_VX_FF_TURN = 0.06f;
```

## Chưa làm được

- Firmware mới chỉ biên dịch được cho STM32 (flash 364/512 KB). Test C++ trên máy tính (`test_core.cpp`,
  `sim_test.py`) chưa chạy vì máy không có trình biên dịch C++ cho PC.
- Chuỗi nhảy mới chưa port sang firmware.
