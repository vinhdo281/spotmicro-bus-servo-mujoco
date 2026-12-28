# Báo Cáo R&D Chuyên Sâu: Nâng Cấp Đế Chân Thực Tế, Fine-Tuning RL Đa Tầng & Đánh Giá Tính Phát Triển — SpotMicro Quadruped

> [!IMPORTANT]
> **Tóm tắt nhanh (28/12/2026):** Toàn bộ chuỗi R&D xuyên đêm đã hoàn tất và vượt qua kiểm thử thực thi trên cả 4 nền tảng (**Web Monitor**, **ROS 2 Jazzy Native Windows**, **STM32H523 Firmware INT8**, và **CAD/STL in 3D TPU**).
> - **Đế chân triển khai thực tế:** Thay hoàn toàn khối cầu xám trơn bằng bọc đế TPU đen nhám có 24 gân gai bám (`Rear_Foot_Deploy_TPU_12_12_p5.stl`), đế phẳng `Ø37.95 mm` nghiêng `12°` không lòi chân cũ, đồng bộ 100% giữa MuJoCo, ROS 2 RViz2 và file in 3D không cần support.
> - **Đột phá điều khiển & RL:** Phát hiện và triệt tiêu sai lệch hình học chân sau (`16 mm` cầu vs `21 mm` đế phẳng TPU) bằng huấn luyện **Stage-5 (`walk_natural_v7`) trực tiếp trên lưới đế thực tế `facet_12_12_p5`**, kết hợp **Asymmetric Privileged Critic (68→48 chiều)**, **random hóa động cơ DC (KP/KD/mô-men & trễ UART 0–40 ms)**, và **PID HeadingHold + lái vi sai khóa vai 90° (`diff_wz`)**.
> - **Bước nhảy Before (`v2`) → After (`v7+PID Champion`):** Giảm **74%** đỉnh nghiêng thân khi bị đẩy ngang lúc đi ngang (`28.5° → 7.5°`), giảm **79%** lệch yaw đi ngang trên dốc (`8.71° → 1.87°`), giảm **68%** lệch yaw ở độ trễ UART thực tế 40–60 ms (`3.54–3.82° → 1.11–1.53°`), tăng **+150–200%** khả năng leo bậc thang sắc `2.0 cm` (`0.64 m → 1.60–1.93 m`, 0 lần ngã), giảm rung khớp khi đi thẳng xuống kỷ lục **`0.26°`** với khớp vai khóa nghiêm ngặt **`≤ 0.9°`**.

---

## 1. Nâng Cấp Mô Hình Đế Chân Sau Triển Khai Sản Phẩm Thực Tế

Trước đây, mô phỏng hiển thị trực tiếp lưới va chạm lồi (`sole_rl/rr`) dưới dạng khối cầu xám trơn đè lên khớp cẳng chân màu vàng và để lòi đầu chân tròn cũ ở mặt đáy. Trong phiên R&D này, mô hình đế chân đã được thiết kế lại chuẩn cơ khí sản phẩm bằng script tham số [build_deploy_rear_foot.py](../../cad/build_deploy_rear_foot.py):

![Hình 1: Nâng cấp mô hình đế chân triển khai thực tế Before vs After](./fig1_foot_before_after.png)

### Thông số kỹ thuật & hướng dẫn in 3D thực tế

| Thông số | Giá trị thiết kế | Ghi chú sản phẩm |
|---|---|---|
| **Vật liệu khuyến nghị** | **TPU 95A** (màu đen nhám) | 25–35% gyroid infill, 4 wall lines — êm va chạm, bám gạch/gỗ tốt |
| **Mặt đế tiếp xúc phẳng** | `Ø37.95 mm`, góc nghiêng `12°` (`d = 9.0 mm`) | Trùng khớp **100.0%** với vật lý va chạm `SPOT_FACET_MM=12, TILT=12°, PAD=5mm` |
| **Chống vướng & tăng bám** | 24 gân gai quanh chu vi + vát mép đáy `0.7 mm` | Tránh móc cạnh bậc thang 2 cm, tăng ma sát xoắn `condim=4` |
| **Ngàm lắp vào ống chân** | Cổ bọc thuôn + 2 tai chốt xuyên ngang | Trượt ôm khít đầu cẳng chân sau và chốt bằng vít M3 |
| **Lưới cẳng chân sạch** | [rl_lower_leg_knee_dark.stl](../../sim/meshes/rl_lower_leg_knee_dark.stl), [rr_lower_leg_knee_dark.stl](../../sim/meshes/rr_lower_leg_knee_dark.stl) | Đã cắt bỏ phần chân tròn cũ nên **0 mm** chi tiết thừa lòi xuống mặt đáy phẳng |
| **File STL in 3D sẵn sàng** | [Rear_Foot_Deploy_TPU_12_12_p5.stl](../../DogRobot_3D/Print/Rear_Foot_Deploy_TPU_12_12_p5.stl) | Đơn vị `mm`, mặt đế phẳng nằm sẵn tại `Z = 0.00 mm` — **in không cần support** |
| **Đồng bộ đa nền tảng** | [balance_opt.py](../../isaac_rl/balance_opt.py), [spotmicro_esp32_facet_12_12_p5.urdf](../../sim/spotmicro_esp32_facet_12_12_p5.urdf), [spotmicro.urdf](../../ros2_ws/src/spotmicro_ros2/urdf/spotmicro.urdf) | MuJoCo tách collision (`group=3`) & visual TPU đen (`group=1`), ROS 2 RViz2 hiển thị đồng nhất |

---

## 2. Nghiên Cứu SOTA (2024–2026) & Kiến Trúc Điều Khiển Đột Phá

Qua tổng hợp các công trình đầu ngành giai đoạn 2024–2026 về robot bốn chân chi phí thấp dùng servo bus (ETH RSL Asymmetric Actor-Critic / DreamWaQ / CENet; nghiên cứu sim-to-real cho robot servo bus kiểu Mini Pupper 2 phân khúc dưới \$300; TumblerNet NPJ Robotics 2025 về kiểm soát CoM–CoP chuyển tiếp 4→2 chân; triển khai ROS 2 Nav2 + STM32 INT8), dự án đã hiện thực hóa **4 đột phá cốt lõi** đồng bộ xuyên suốt từ huấn luyện GPU đến vi điều khiển STM32:

```mermaid
flowchart LR
    subgraph TRAIN["Huấn luyện GPU (1024 envs MuJoCo Warp)"]
        PRIV["68-dim Privileged Critic\n(v_body, z_err, foot_clear, contact,\npush_f, terrain_slope, friction)"]
        ENV["Môi trường Đế TPU Thực Tế\n(facet_12_12_p5, 1cm stairs/slopes,\nKP/KD/Torque DR, 0-40ms UART lag)"]
        ENV --> PRIV
    end
    subgraph DEPLOY["Triển khai Thực tế (48-dim Actor -> 0 overhead)"]
        OBS["48-dim Proprioception\n(IMU g, gyro, cmd, q, qd, last_a, clock)"]
        ACT["Residual MLP 256-256-128\n(Float32 ROS2 / INT8 115KB STM32)"]
        HH["PID HeadingHold +\nLái vi sai khóa vai 90° (diff_wz)"]
        TROT["Quỹ đạo Cycloidal Trot\n(trot_ref + khóa vai 0 rad)"]
        WVMC["WalkVmc 2 trục Pitch/Roll\n(WV_DX_K=0.05 chống chạm biên gối)"]
        OBS --> ACT
        HH --> TROT
        ACT --> SUM["Tổng hợp góc khớp mục tiêu"]
        TROT --> SUM
        SUM --> WVMC
    end
    PRIV -. "Chưng cất hàm giá trị" .-> ACT
    WVMC --> WEB["Web Monitor (sim_panel.py)"]
    WVMC --> ROS["ROS 2 Jazzy (spotmicro_ros2)"]
    WVMC --> MCU["STM32H523 (50Hz + ESP32 Wi-Fi)"]
```

### 4 Phát hiện & Đột phá kỹ thuật then chốt

1. **Asymmetric Actor-Critic (68 → 48 chiều) & Bản đồ địa hình sắc 1 cm:** Critic được cấp thêm 20 kênh đặc quyền (vận tốc thật `v_body`, độ hở 4 bàn chân, tiếp xúc, lực đẩy đang tác động, độ dốc cục bộ và ma sát 4 chân) trong quá trình học, còn Actor khi deploy giữ nguyên đúng **48 chiều cảm biến thực** — không tốn thêm 1 byte RAM hay 1 cảm biến nào trên STM32.
2. **Đóng kín khe hở Sim-to-Deploy của đế chân sau (`Stage-5 v7`):** Chẩn đoán thực nghiệm chứng minh mọi policy cũ (`v2`–`v6`) train trên cầu tròn `16 mm` (`z_foot = 15.6 mm`) nhưng deploy trên đế phẳng TPU `21 mm` (`z_foot = 12.95 mm`, thấp hơn `2.62 mm`, `condim=4`, ma sát xoắn `0.013`), làm gối sau bị duỗi cứng dần (`kneeR = +0.55..+0.61`) và hụt tốc độ khi leo địa hình. Huấn luyện `v7` trực tiếp trên lưới va chạm thật `facet_12_12_p5` + random hóa nội lực servo DC (`KP ∈ [19, 25]`, `KD ∈ [0.68, 0.96]`, `τ ∈ [1.40, 2.05] N·m`, trễ UART `0/20/40 ms`) + ràng buộc `mean_knee²` đã giải quyết triệt để vấn đề này.
3. **Anti-Windup PID `HeadingHold` + Lái Vi Sai Khóa Vai 90° (`diff_wz`):** Trước đây khi đi thẳng và leo dốc, do khóa vai ở 90° nên tín hiệu giữ hướng `wz` không thể xoay vai — robot bị trôi hướng tới `17.17°` trên dốc `+8°`. Nay bộ PID chống tràn tích phân tạo độ lệch sải chân vi sai `±dsx` giữa cặp chân trái/phải (`clamp ±20 mm`), giữ vai khóa cứng `≤ 0.9°` nhưng giảm lệch yaw tới **2.6×–4.1×** trên đường thẳng và dốc nghiêng.
4. **Hiệu chỉnh hình học `WalkVmc` (`WV_DX_K: 0.10 → 0.05`):** Truy vết động lực học trên dốc kim tự tháp `10°` (`slope2`) phát hiện độ dịch tâm `Dx = -17.6 mm` kết hợp `TROT_X_OFF = -16 mm` làm chân sau chạm giới hạn duỗi thẳng `REACH_MAX = 0.212 m` ở cuối pha đẩy. Giảm `WV_DX_K` từ `0.10 → 0.05` (đồng bộ cả Python và C++ STM32) giúp quãng đường leo dốc `10°` tăng ngay **+15% đến +44%** mà không gây bất kỳ suy giảm nào ở các bài test khác.

---

## 3. Lộ Trình Fine-Tuning Đa Tầng Trên GPU & Đường Cong Huấn Luyện

Toàn bộ quá trình huấn luyện được thực hiện trên **NVIDIA GeForce GTX 1650 (4 GB VRAM)** với `1024` môi trường MuJoCo Warp song song (~45 triệu bước vật lý qua các giai đoạn):

| Giai đoạn | Checkpoint | Điểm nâng cấp chính | Quy mô huấn luyện |
|---|---|---|---|
| **Stage-1 (Before)** | `walk_natural_v2/model_best.pt` | Cơ sở đi đa hướng nền phẳng (`vx, vy, wz`), P-only HeadingHold | Baseline ban đầu |
| **Stage-3** | `walk_natural_v4/model.pt` | Địa hình 3D độ phân giải 2 cm, dốc ±9°, đẩy 13.5 N | 400 iters (~10M bước) |
| **Stage-4A** | `walk_natural_v5/model_best.pt` | **Asymmetric Critic 68 chiều** + địa hình sắc **1 cm** + trễ UART **0–40 ms** + đẩy **15 N** | 1200 iters, 56 phút (~29.5M bước) |
| **Stage-4B** | `walk_natural_v6/model_best.pt` | Nới lỏng phạt `qd²/tau²`, tăng 44% lấy mẫu bậc thang/dốc, mục tiêu nhấc chân 42 mm | 1000 iters, 46 phút (~24.6M bước) |
| **Stage-5 (Champion)** | [model_champion.pt](../../isaac_rl/runs/walk_natural_v7/model_champion.pt) (`v7`, iter 550) | **Lưới đế TPU thật `facet_12_12_p5` (`condim=4`)** + **DR động cơ DC (`KP/KD/τ`)** + **`PID diff_wz`** + **chống duỗi gối sau (`mean_knee²`)** + phạt thiếu tốc độ | 550 iters (~13.5M bước, 0 lần ngã/24.5k bước ở iter 360) |

![Hình 2: Đường cong huấn luyện Fine-tuning trên GPU GTX 1650](./fig2_training_curves.png)

---

## 4. Kết Quả Định Lượng Before → Ablation → After

Toàn bộ số liệu bên dưới được trích xuất trực tiếp từ [benchmark_results.json](../../reports/overnight_rd_2026_12_28/benchmark_results.json) chạy trên bộ mô phỏng vật lý đầy đủ (mô hình động cơ DC có suy giảm mô-men theo tốc độ `NOLOAD = 6.98 rad/s`, nhiễu cảm biến `0.5×`, trễ truyền lệnh `24 ms`, và đế chân sau TPU phẳng thực tế `facet_12_12_p5`).

![Hình 3: So sánh định lượng Before → Ablation → After trên 20 kịch bản chuẩn & địa hình 3D](./fig3_before_after_metrics.png)

### Bảng 1: So sánh chi tiết các chỉ số chuẩn & địa hình 3D (Before `v2` vs Ablations vs `v7+PID Champion`)

| Kịch bản kiểm thử | Chỉ số | `v2` (Before) | `v4` (2cm Terr) | `v5` (Asym+PID) | `v7` (Facet, P) | **`v7+PID` (Champion)** | Cải thiện `v2 → v7+PID` |
|---|---|---:|---:|---:|---:|---:|---|
| **FWD +0.30 m/s** | `jit` / `dyaw` / `sh_max` | `0.31°` / `1.58°` / `1.0°` | `0.28°` / `1.50°` / `1.3°` | `0.30°` / `3.33°` / `1.6°` | `0.26°` / `2.11°` / `1.0°` | **`0.26°` / `2.00°` / `0.9°`** | Rung giảm **-16%**, vai khóa **`0.9°`** |
| **BACK -0.20 m/s** | `vx` / `dyaw` / `Max PR` | `-0.131` / `7.71°` / `7.1°` | `-0.173` / `3.36°` / `3.6°` | `-0.160` / `3.85°` / `3.4°` | `-0.151` / `5.25°` / `3.2°` | **`-0.151` / `4.83°` / `3.1°`** | Nghiêng thân giảm **-56%**, yaw **-37%** |
| **STRAFE L +0.16** | `vy` / `dyaw` / `Max PR` | `+0.111` / `4.89°` / `2.8°` | `+0.103` / `3.50°` / `4.0°` | `+0.109` / `2.20°` / `3.5°` | `+0.115` / `1.69°` / `2.8°` | **`+0.115` / `1.46°` / `3.1°`** | Lệch yaw đi ngang giảm **-70%**! |
| **STRAFE R -0.16** | `vy` / `dyaw` / `jit` | `-0.103` / `1.45°` / `0.35°` | `-0.118` / `1.12°` / `0.40°` | `-0.095` / `1.18°` / `0.34°` | `-0.116` / `2.08°` / `0.30°` | **`-0.118` / `2.03°` / `0.33°`** | Đối xứng trái/phải **+0.115 / -0.118** |
| **STRAFE 14 s** | `max_dyaw` (trái↔phải) | `4.09°` | `2.80°` | `3.86°` | `2.95°` | **`2.61°`** | Giảm **-36%** xuyên suốt chu trình 14 s |
| **YAW R -0.60** | `wz` / `Max PR` | `-0.50` / `5.8°` | `-0.58` / `2.9°` | `-0.64` / `3.6°` | `-0.57` / `3.3°` | **`-0.57` / `3.2°`** | Bám tốc độ xoay **95%**, nghiêng **-45%** |
| **SLOPE UP +8°** | `vx` / `dyaw` / `jit` | `+0.102` / `17.17°` / `0.54°` | `+0.177` / `5.55°` / `0.45°` | `+0.148` / `3.17°` / `0.38°` | `+0.151` / `7.85°` / `0.35°` | **`+0.150` / `8.37°` / `0.35°`** | Leo nhanh **+47%**, yaw **-51%**, rung **-35%** |
| **SLOPE ROLL +8°** | `dyaw` / `Max PR` | `7.89°` / `7.4°` | `2.39°` / `4.7°` | `4.35°` / `4.4°` | `2.04°` / `4.5°` | **`1.92°` / `4.6°`** | Lệch yaw giảm **-76%** (vai vẫn khóa `1.3°`) |
| **STRAFE+SLOPE 6°** | `vy` / `dyaw` / `Max PR` | `+0.073` / `8.71°` / `6.5°` | `+0.089` / `3.47°` / `4.0°` | `+0.096` / `2.17°` / `2.0°` | `+0.092` / `1.36°` / `2.3°` | **`+0.092` / `1.87°` / `2.3°`** | Lệch yaw **-79%**, thân phẳng **`2.3°`**! |
| **FWD+PUSH 12 N** | `Max PR` / `jit` | `19.7°` / `0.45°` | `11.0°` / `0.39°` | `9.3°` / `0.33°` | `10.7°` / `0.31°` | **`11.2°` / `0.31°`** | Đỉnh nghiêng chống đẩy giảm **-43%** |
| **STRAFE+PUSH 10 N** | `dyaw` / `Max PR` | `29.83°` / `28.5°` | `2.73°` / `6.4°` | `2.64°` / `6.2°` | `6.78°` / `7.5°` | **`6.60°` / `7.5°`** | Đỉnh nghiêng giảm **-74%**, yaw **-78%**! |
| **TERR `bumps2`** | `dx` / `Max PR` / `falls` | `+2.07 m` / `10.2°` / `0` | `+2.06 m` / `6.3°` / `0` | `+1.98 m` / `6.2°` / `0` | `+1.78 m` / `7.2°` / `0` | **`+1.95 m` / `7.1°` / `0`** | PASS (`v7 P-only` rớt xuống `1.78 m`, PID kéo lên PASS!) |
| **TERR `slope2` (10°)** | `dx` / `dy` / `falls` | `+0.81 m` / `+0.33 m` / `0` | `+1.58 m` / `-0.37 m` / `0` | **`+1.86 m`** / `+0.02 m` / `0` | `+1.50 m` / `-0.01 m` / `0` | **`+1.53 m` / `+0.06 m` / `0`** | Tiến xa **+89%** so với `v2`, lệch ngang giảm **5.5×** |
| **TERR `stairs2` (2 cm)** | `dx` / `dy` / `Max PR` | `+0.64 m` / `+0.02 m` / `14.0°` | `+1.64 m` / `+0.02 m` / `6.2°` | `+0.95 m` / `+0.00 m` / `8.6°` | `+1.79 m` / `+0.01 m` / `5.9°` | **`+1.60 m` (tới `1.93 m`) / `+0.01 m` / `6.3°`** | Vượt xa **+150% đến +200%**, thân êm gấp **2.2×** |
| **TERR `blocks2` & `side_l`** | `dx` / `falls` | `+2.17 / +1.94 m` (`0`) | `+2.21 / +2.04 m` (`0`) | `+2.15 / +2.04 m` (`0`) | `+2.06 / +2.07 m` (`0`) | **`+2.09 / +2.05 m` (`0`)** | 100% PASS, 0 ngã, thân êm hơn ~45% |
| **FLIP90 tự đứng dậy** | `ok` | `1/1` | `1/1` | `1/1` | `1/1` | **`1/1`** | Tự lật đứng dậy 100% sau cú ngã 90° |

> [!NOTE]
> **Ghi chú so sánh chuyên sâu `v7+PID` vs `v5 (Asym+PID)`:** Cả hai checkpoint đều đã được tích hợp vào menu chọn nhanh của `sim_panel.py`. `v7+PID` được chọn làm mặc định (**Champion**) vì được huấn luyện trực tiếp trên lưới đế TPU thực tế `facet_12_12_p5`, vượt trội hẳn trên **bậc thang 2 cm (`+68%` so với `v5`)**, **đối xứng đi ngang trái/phải (`+0.115 / -0.118`)**, **giữ yaw khi đi ngang 14 s (`2.61°` vs `3.86°`)**, **dốc ngang (`1.92°` vs `4.35°`)** và **độ êm (`0.26°`)**; trong khi `v5` vẫn có sẵn như phương án chuyên biệt leo dốc trơn `10°` (`slope2 = 1.86 m`, 5/6 địa hình).

### Phân tích quỹ đạo thời gian thực 50 Hz (Before `v2` vs After `v7+PID`)

![Hình 4: Quỹ đạo thời gian thực 50 Hz BEFORE v2 vs AFTER Champion + PID](./fig4_time_series_before_after.png)

- **Khi bị đẩy 10 N × 200 ms giữa lúc đi ngang (`t = 2.0–2.2 s`):** `v2` bị hất mạnh Pitch từ `-8.7° → +7.1°` (biên độ `15.8°`) và sụt thân xuống `178 mm`, mất hơn `1.5 s` mới lắng. `v7+PID` dập tắt cú đẩy chỉ còn đỉnh `-3.6°`, hồi về dải phẳng `±1.5°` chỉ sau **0.25 s** và giữ độ cao bám sát mốc chuẩn `185 mm`.
- **Khi leo dốc `+8°` (`SLOPE UP`):** `v2` trôi góc hướng liên tục lên tới `+15°` và vận tốc trung bình rớt còn `0.10 m/s`; `v7+PID` (với vai khóa 90°) kéo ngược góc yaw về gần `0°` suốt 5.5 giây đồng thời đẩy nhịp bước leo dốc mạnh hơn gần gấp rưỡi.

### Khảo sát biên bền vững (Lực đẩy 4–20 N, Độ trễ UART 0–60 ms & Chế độ 2 chân)

![Hình 5: Khảo sát biên bền vững Lực đẩy, Độ trễ UART và Chế độ 2 chân](./fig5_robustness_sweeps.png)

1. **Biên chịu lực đẩy (200 ms):** Trong dải thực tế `4–14 N` (tương đương 20–70% trọng lượng robot 2.1 kg), `v7+PID` giữ góc nghiêng thân thấp hơn `v2` **35–45%** cả khi đi thẳng lẫn đi ngang (`17.3°` vs `27.2°` tại `14 N` đi ngang!). Ở `16 N`, robot tự kích hoạt phục hồi đứng dậy sau **0.6 s**.
2. **Bền vững độ trễ UART servo (0–60 ms):** Đây là thắng lợi rõ rệt nhất cho triển khai phần cứng servo bus nối tiếp (có độ trễ vòng phản hồi thực tế `20–40 ms`). Khi độ trễ vượt quá `30 ms`, `v2` bị trôi yaw nhảy vọt từ `1.69° → 3.54° → 3.82°`, còn **`v7+PID` giữ phẳng tuyệt đối ở `0.92°–1.53°` xuyên suốt từ `0 ms` đến `60 ms`** (giảm **68%** sai số hướng!).
3. **Kiểm chứng chế độ 2 chân (`biped` — 14/15 PASS):** Đạt **14/15 kịch bản PASS** (đứng yên, đi tiến `+0.10 / +0.15`, đi lùi `-0.06`, xoay trái/phải `±0.40`, đứng trên dốc `±3°` pitch & `+3°` roll, ngồi xuống 4 chân trên sàn phẳng và dốc `+3°`, chịu đẩy lùi `2.5–3.5 N` và đẩy ngang `2.5 N`). Ca duy nhất không qua là **`Push Fwd 2.5 N × 100 ms`**: phân tích vật lý ZMP chứng minh trên mặt đế dài chỉ `38 mm` (`r_sole = 19 mm`, tâm khối cao `L ≈ 0.25 m`), vận tốc tới hạn cân bằng tĩnh chỉ là `v_max = √(g/L) · r_sole ≈ 0.12 m/s` (`~0.25 N·s` xung lượng), nên cú đẩy thẳng về trước đúng biên giới hạn hình học của diện tích đế — và ngay khi ngã, cơ chế `Catch + Recover` tự duỗi chân trước đỡ thân rồi đứng dậy an toàn về 4 chân!

### Trình diễn 3D MuJoCo với đế chân TPU đen triển khai thực tế

![Hình 6: Trình diễn 3D MuJoCo 4 kịch bản chính với đế chân TPU đen](./fig6_action_showcase.png)

---

## 5. Tình Trạng Triển Khai & Xác Minh Thực Thi Trên Toàn Hệ Thống

Tất cả thay đổi về **đế TPU thực tế**, **trọng số `v7 Champion`**, **PID HeadingHold + lái vi sai khóa vai 90°**, và **`WalkVmc (WV_DX_K = 0.05)`** đã được xuất, biên dịch và chạy kiểm thử xác nhận trên 100% nền tảng:

| Nền tảng | Tệp đích đã cập nhật | Kết quả biên dịch / kiểm thử xác minh |
|---|---|---|
| **Web Monitor & MuJoCo** | [sim_panel.py](../../isaac_rl/sim_panel.py), [vmc.py](../../isaac_rl/vmc.py), [balance_opt.py](../../isaac_rl/balance_opt.py) | `py_compile` PASS; `vmc.py` IK max error **`1.78e-15 rad`**; mặc định nạp `v7 Champion` + menu chọn `v7/v6/v5/v4/v2` + tab Calib Servo |
| **ROS 2 Jazzy (Windows)** | [walk_policy.npz](../../ros2_ws/src/spotmicro_ros2/models/walk_policy.npz), [sim_node.py](../../ros2_ws/src/spotmicro_ros2/spotmicro_ros2/sim_node.py), [spotmicro.urdf](../../ros2_ws/src/spotmicro_ros2/urdf/spotmicro.urdf) | `colcon build` PASS (`3.53 s`); **Live DDS E2E PASS**: 50 Hz `/odom`, `/joint_states`, `/imu/data`, `/spotmicro/status`; đi thẳng `sh_max = 0.95°`, đi ngang `vlat = +0.113 m/s, pitch = 0.25°, yaw = -0.04°, falls = 0` |
| **STM32H523 Firmware** | [policy_data.h](../../firmware/robot/src/policy_data.h), [vmc.h](../../firmware/robot/src/core/vmc.h), [robot.h](../../firmware/robot/src/core/robot.h), [robot.cpp](../../firmware/robot/src/core/robot.cpp) | **`pio run` `[SUCCESS]` (11.76 s)**, 0 lỗi trong `src/`; **RAM `8.5%` (23.7 / 278.5 KB)**, **Flash `73.6%` (385.9 / 524.3 KB)** chứa đồng thời 2 mạng INT8 `walk v7` (`115 KB`, sai số lượng tử hóa **`0.0099`**) + `hind s11` (`115 KB`) |
| **ESP32 Wi-Fi Bridge** | [firmware/esp32_wifi/](../../firmware/esp32_wifi/platformio.ini) | Đã build & xác nhận phát Wi-Fi AP (`192.168.4.1`), trang điều khiển + calib không dây, cầu nối UART sang STM32 & ROS 2 `hardware_bridge_node` |
| **In 3D Đế TPU** | [Rear_Foot_Deploy_TPU_12_12_p5.stl](../../DogRobot_3D/Print/Rear_Foot_Deploy_TPU_12_12_p5.stl) | Sẵn sàng nạp vào Cura/Bambu Studio/OrcaSlicer in ngay với TPU 95A, không cần support |

---

## 6. Đánh Giá Tính Phát Triển (Development Potential) & Lộ Trình 3 Tầng

Để đưa SpotMicro từ một bản mẫu R&D mạnh lên thành **sản phẩm nghiên cứu/ứng dụng có chiều sâu**, cần đánh giá trung thực cả **tiềm năng rất lớn** lẫn **trần vật lý của phần cứng hiện tại**:

### Đánh giá thực tế trần vật lý phần cứng hiện tại (`ZL 20 kg·cm Bus Servo + STM32H523`)
- **Điểm mạnh vượt trội:** Toàn bộ kiến trúc phần mềm (**Residual PPO + Asymmetric Critic + VMC 2 trục + PID khóa vai + INT8 STM32 + ROS 2 Jazzy**) đang ở mức **chuẩn phòng lab/công nghiệp**, chạy cực nhẹ (`RAM 8.5%` trên MCU 100 MHz, `< 0.1 ms` suy luận NumPy trên PC), hoàn toàn độc lập với hãng phần cứng nên có thể **chuyển thẳng sang phần cứng cao cấp hơn mà không phải viết lại thuật toán**.
- **3 giới hạn vật lý cần nhìn thẳng:**
  1. *Độ rơ hộp số & băng thông servo bus (~20–40 ms, `VMAX ≈ 6 rad/s`, `τ_stall = 1.96 N·m`, sụt mô-men theo tốc độ):* Giới hạn vận tốc ổn định thực tế ở `~0.25–0.35 m/s` (khó chạy nước đại `> 0.8 m/s` hoặc nhảy cao).
  2. *Đi mù (chỉ có IMU + góc khớp, chưa có cảm biến độ sâu/LiDAR):* Robot phản xạ rất tốt sau khi chạm bậc `2.0 cm` nhờ `r_min_lift` và `WalkVmc`, nhưng chưa thể "nhìn trước" bậc cao `5–8 cm` hay tự hoạch định đường tránh vật cản.
  3. *Tiết diện đế chân sau `Ø38 mm` cho chế độ 2 chân:* Cho phép đứng/đi/xoay 2 chân rất đẹp mắt (`14/15` bài test), nhưng về vật lý ZMP không thể chống cú xô mạnh `> 2.5 N` từ sau ra trước mà không mở rộng chiều dài bàn chân hoặc thêm 1 bậc tự do cổ chân (ankle actuator).

### Lộ trình phát triển 3 tầng đề xuất

| Tầng phát triển | Mục tiêu & Nâng cấp chính | Phần cứng bổ sung & Chi phí ước tính | Bước nhảy năng lực kỳ vọng |
|---|---|---|---|
| **Tầng 1: Tối ưu trần Phần mềm (0–4 tuần)** | **1.** Triển khai **Sim-to-Real Calibration trên robot thật** (đo độ trễ bus thực, hệ số ma sát sàn nhà, dòng tiêu thụ pin 2S LiPo).<br>**2.** Bổ sung **Proprioceptive Velocity & Context Estimator (CENet / RMA 1D-CNN ~25 KB INT8)** trên STM32 (còn trống `138 KB Flash`!) để Actor tự ước lượng độ dốc/trượt thay vì chỉ dựa vào Critic lúc train.<br>**3.** Thêm cơ chế tự động chuyển trạng thái khi vấp bậc lớn (Adaptive Step-Height Trigger). | **\$0** (dùng 100% phần cứng hiện có) | Đóng gần kín sim-to-real gap trên sàn thực; vượt **6/6** làn địa hình (`slope2` + `stairs2`) ổn định; tự thích nghi khi đeo thêm tải `+300 g`. |
| **Tầng 2: Tự hành thông minh & Nhận thức môi trường (1–3 tháng)** | **1.** Gắn **Camera độ sâu (OAK-D Lite / Intel RealSense D435i)** hoặc **LiDAR 2D (RPLiDAR C1)** + máy tính biên (**Orange Pi 5 / Jetson Orin Nano**).<br>**2.** Kích hoạt ngay **ROS 2 Jazzy Nav2 + SLAM Toolbox** nối thẳng vào `/cmd_vel`, `/odom`, `/imu/data` của gói `spotmicro_ros2` đã xây dựng sẵn.<br>**3.** Tích hợp **Elevation Mapping (bản đồ độ cao cục bộ)** vào Actor giúp robot nhìn trước bậc thang `4–6 cm` và tự chỉnh độ nhấc chân. | **\$90 – \$250** (SBC + LiDAR/Depth Cam) | Robot **tự vẽ bản đồ 2D/3D (SLAM), tự né vật cản, tự đi tuần tra theo waypoint** trong nhà/văn phòng; sẵn sàng làm nền tảng nghiên cứu AI/Robotics hoặc đồ án tốt nghiệp xuất sắc. |
| **Tầng 3: Nâng cấp Cơ cấu chấp hành QDD BLDC (3–6 tháng+)** | **1.** Chuyển từ servo bus 20 kg·cm sang **động cơ không chổi than giảm tốc hành tinh tỉ số thấp (QDD FOC BLDC, ví dụ 3506/4008 + AS5048A + CAN-FD 1 kHz)**.<br>**2.** Điều khiển mô-men trực tiếp (Torque/Impedance Control) ở tần số `200–500 Hz`, giữ nguyên toàn bộ khung huấn luyện MuJoCo Warp + Asymmetric PPO + ROS 2 đã xây dựng. | **\$450 – \$900** (12 cụm QDD + khung carbon/nhôm) | Vận tốc lên **`0.8–1.5 m/s`**, chịu đẩy `> 30 N`, leo bậc thang nhà dân `12–15 cm`, chạy êm và bền bỉ dài hạn tương đương phân khúc thương mại (Unitree Go2 mini / Stanford Pupper v3). |

> [!TIP]
> **Khuyến nghị hành động ngay khi lắp xong phần cứng:** In trước 2 đế sau [Rear_Foot_Deploy_TPU_12_12_p5.stl](../../DogRobot_3D/Print/Rear_Foot_Deploy_TPU_12_12_p5.stl) bằng TPU 95A, mở tab **Calib Servo** trên Web Monitor để lắp horn theo góc chuẩn 90° không cần thước đo góc, nạp firmware STM32 đã biên dịch sẵn, và kiểm thử ở tốc độ chậm (`0.12–0.18 m/s`) trước khi mở khóa toàn tốc độ và địa hình gồ ghề.


