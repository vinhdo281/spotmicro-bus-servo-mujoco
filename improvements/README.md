# SpotMicro — Tổng Hợp Toàn Bộ Cải Tiến (v7 Champion, Đế TPU Thực Tế, ROS 2 Jazzy & STM32H523)

Thư mục này gom gọn toàn bộ các sản phẩm, báo cáo R&D, đồ thị Before/After, mô hình CAD đế chân triển khai thực tế, policy vô địch (`walk_natural_v7`) và sơ đồ nối dây phần cứng được nâng cấp cho dự án SpotMicro Quadruped.

> **Báo cáo R&D đầy đủ (kèm 6 hình ảnh, bảng định lượng 22 kịch bản 4 chân + 15 kịch bản 2 chân & Đánh giá tính phát triển 3 tầng):**
> ➡️ **[Đọc báo cáo chi tiết (`report/REPORT_VI.md`)](./report/REPORT_VI.md)**

---

## Cấu trúc thư mục `improvements/`

| Thư mục / Tệp | Nội dung chính |
|---|---|
| [`report/REPORT_VI.md`](./report/REPORT_VI.md) | Báo cáo R&D tiếng Việt đầy đủ kèm phân tích SOTA 2024–2026 & lộ trình phát triển 3 tầng |
| [`report/fig1_foot_before_after.png`](./report/fig1_foot_before_after.png) .. `fig6_action_showcase.png` | 6 đồ thị & ảnh render 3D MuJoCo độ phân giải cao so sánh Before → Ablation → After |
| [`report/benchmark_results.json`](./report/benchmark_results.json) & [`run_full_benchmark_and_plots.py`](./report/run_full_benchmark_and_plots.py) | Dữ liệu thô 110+ kịch bản mô phỏng, quét lực đẩy 4–20 N, quét độ trễ UART 0–60 ms & script tái tạo đồ thị |
| [`report/train_log_v5.jsonl`](./report/train_log_v5.jsonl), `v6`, `v7` | Log huấn luyện thực tế trên GPU GTX 1650 (1024 envs MuJoCo Warp song song) |
| [`cad_tpu_foot/Rear_Foot_Deploy_TPU_12_12_p5.stl`](./cad_tpu_foot/Rear_Foot_Deploy_TPU_12_12_p5.stl) | File STL bọc đế chân sau **TPU 95A** (24 gân gai, đế phẳng `Ø37.95 mm` nghiêng `12°`, **in không cần support**) |
| [`cad_tpu_foot/build_deploy_rear_foot.py`](./cad_tpu_foot/build_deploy_rear_foot.py) | Script dựng hình học tham số đế chân TPU & cắt bỏ phần chân tròn cũ trên cẳng chân sau |
| [`champion_policy/walk_natural_v7_champion.pt`](./champion_policy/walk_natural_v7_champion.pt) | Policy 4 chân **Stage-5 Champion** huấn luyện trực tiếp trên lưới đế TPU thật + Asymmetric Critic 68→48 + DR động cơ DC |
| [`champion_policy/walk_policy.npz`](./champion_policy/walk_policy.npz) | Trọng số xuất dạng pure-NumPy chạy độc lập cho **ROS 2 Jazzy** (không cần PyTorch) |
| [`wiring_and_calib/SO_DO_NOI_DAY_FULL.md`](./wiring_and_calib/SO_DO_NOI_DAY_FULL.md) & [`WIRING_FULL.svg`](./wiring_and_calib/WIRING_FULL.svg) | Sơ đồ đấu nối toàn hệ thống STM32H523 + ESP32 Wi-Fi + 12 Servo Bus + IMU + màn TFT + nguồn pin |

---

## Hình ảnh tóm tắt Before → After

### 1. Nâng cấp đế chân sau sản phẩm thực tế (thay khối cầu xám cũ)
![Before vs After Rear Foot CAD](./report/fig1_foot_before_after.png)

### 2. So sánh định lượng 5 phiên bản trên 20 kịch bản chuẩn & địa hình 3D
![Quantitative Before vs After Metrics](./report/fig3_before_after_metrics.png)

### 3. Trình diễn 3D MuJoCo với đế chân TPU đen triển khai thực tế
![3D Action Showcase](./report/fig6_action_showcase.png)

---

## Danh sách các tệp hệ thống đã đồng bộ trong Repo chính

Toàn bộ cải tiến đã được tích hợp đồng nhất vào mã nguồn gốc để chạy ngay sau khi `git clone`:

- **Huấn luyện & Mô phỏng (`isaac_rl/`):**
  - [`train_natural_walk.py`](../isaac_rl/train_natural_walk.py): Trainer GPU MuJoCo Warp tích hợp **Asymmetric Critic (68→48)**, địa hình sắc **1 cm**, lưới đế TPU thật **`facet_12_12_p5` (`condim=4`)**, random hóa KP/KD/mô-men DC, trễ UART **0–40 ms** và chống duỗi gối sau.
  - [`vmc.py`](../isaac_rl/vmc.py), [`sim_panel.py`](../isaac_rl/sim_panel.py), [`sim_panel.html`](../isaac_rl/sim_panel.html), [`balance_opt.py`](../isaac_rl/balance_opt.py), [`biped_ref.py`](../isaac_rl/biped_ref.py): Bổ sung **Anti-Windup PID `HeadingHold` + lái vi sai khóa vai 90° (`diff_wz`)**, hiệu chỉnh `WalkVmc (WV_DX_K=0.05)`, hiển thị đế TPU đen thực tế, **tab Calib Servo 12 khớp** (góc lắp chuẩn 90° không cần thước đo góc) và mặc định nạp **`walk_natural_v7/model_champion.pt`**.
- **Môi trường ROS 2 Jazzy Native Windows (`ros2_ws/`):**
  - [`ros2_ws/src/spotmicro_ros2/`](../ros2_ws/src/spotmicro_ros2/) & [`ros2_ws/run_ros2.ps1`](../ros2_ws/run_ros2.ps1): Gói ROS 2 hoàn chỉnh (`sim_node.py`, `hardware_bridge_node.py`, `teleop_node.py`, `np_policy.py`, `spotmicro.urdf` với đế TPU đen mới, launch files + cấu hình RViz2).
- **Firmware Nhúng (`firmware/`):**
  - [`firmware/robot/`](../firmware/robot/): Firmware **STM32H523** đồng bộ 100% `PID HeadingHold + diff_wz + WalkVmc`, nhúng sẵn cả 2 mạng INT8 (`walk v7` 115 KB sai số `0.0099` + `hind s11` 115 KB) — đã build PASS (`RAM 8.5%`, `Flash 73.6%`).
  - [`firmware/esp32_wifi/`](../firmware/esp32_wifi/): Firmware **ESP32** phát Wi-Fi AP điều khiển & calib không dây qua Web/ROS 2 bridge.

---

## Lệnh chạy nhanh

```powershell
# 1. Mở MuJoCo 3D Viewer + Web Monitor (mặc định v7 Champion + địa hình 3D + đế TPU thực tế)
C:\Users\Administrator\miniconda3\envs\mujoco\python.exe "isaac_rl\sim_panel.py" --terrain_map

# 2. Mở ROS 2 Jazzy + RViz2 + MuJoCo (Windows native)
powershell -ExecutionPolicy Bypass -File "ros2_ws\run_ros2.ps1" sim

# 3. Biên dịch Firmware STM32H523
pio run -d "firmware\robot"
```
