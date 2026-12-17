# RL SpotMicro (GPU, mujoco_warp) — tóm tắt

Python: `C:\Users\Administrator\miniconda3\envs\mujoco\python.exe` (gọi là PY). Chạy trong thư mục `rl/`. Đóng SolidWorks/Chrome để dành VRAM (GTX 1650 4 GB).

## Model và kỹ năng
| Kỹ năng | Cách làm | File |
|---|---|---|
| Đứng, đi tiến/lùi/trái/phải, xoay | PPO (256-256-128) | `runs/walk_handoff_stand/model.pt` (có randomize ma sát, nhiễu, trễ) · `runs/walk_basic` (không randomize, bám lệnh tốt hơn) |
| Tự đứng dậy khi ngã | Kịch bản mở-loop tìm bằng CEM: lật (nằm yên trên lưng) → đứng dậy (3 tư thế khóa) → giao policy đi | `recover_motion_back.npy`, `standup_motion.npy`, `recover.py` |
| Nhảy | Kịch bản mở-loop tìm bằng CEM (crouch → duỗi), PPO không học được | `jump_motion_v6.npy` |
| Đứng 2 chân sau | PPO (policy riêng) | `runs/biped_stand_best/model.pt` |

## Lệnh
```
PY train.py --task loco  --load runs/walk_basic/model.pt --out runs/walk_handoff_stand --converge 0.01   # train đến khi chỉ số nhiệm vụ hội tụ
PY train.py --task biped --cmd_scale 0 --out runs/biped_stand_v1 --converge 0.01 --win 150
PY evaluate.py loco runs/walk_handoff_stand/model.pt skip      # đánh giá GPU (bám lệnh)
PY play.py runs/walk_handoff_stand/model.pt --sweep            # xem trong MuJoCo CPU (viewer)
PY play.py runs/biped_stand_best/model.pt --task biped --headless 20 --noise --latency 1
RECOVER_LIB=recover_motion_back.npy PY recover.py runs/walk_handoff_stand/model.pt --trials 60   # kiểm tra tự đứng dậy từ ngã ngẫu nhiên
PY export_onnx.py runs/walk_handoff_stand/model.pt policy.onnx  # ONNX + INT8 (~110 KB, H523 flash <= 512 KB)
PY standup_cem.py 40; PY collect_handoff.py 6000 12    # tìm lại chuỗi đứng dậy / dữ liệu
```

## Kết quả đo trong mô phỏng (chưa thử trên robot thật)
- Đi (a4, không nhiễu): tiến 0.30/0.30, lùi −0.37/−0.30, xoay −0.43/−0.6 nhưng **sang trái ≈ 0**, xoay + yếu (0.18/0.6). Không ngã khi đi với nhiễu IMU + trễ 1 bước.
- Tự đứng dậy: 60/60 tư thế ngã ngẫu nhiên (thả, nằm yên 1.5 s) đứng lại được, cả khi có nhiễu IMU; lật mất trung vị ~2.8 s.
- Nhảy kịch bản: bay 143 ms, thân lên ~0.234 m (đứng 0.185 → +~5 cm), 30/30 lần với ma sát 0.5–1.5×, tiếp đất thẳng. Giới hạn là mô-men 1.962 N·m (servo nhanh hơn không cao hơn).
- 2 chân sau (d2): đứng 20 s không đổ (cả khi có nhiễu + trễ), nhưng **đi yếu** (lệnh 0.1 → 0.056 m/s) và hơi xoay (~0.1–0.15 rad/s).

## Lưu ý
- Sim: servo `kp=22, kv=0.8, ±1.962 N·m`, giới hạn tốc độ lệnh 6 rad/s (giả định), `act_scale=0.25`, policy 50 Hz.
- Hội tụ đo theo **chỉ số nhiệm vụ** (bám lệnh / tỉ lệ thẳng đứng), không theo reward tổng (reward tổng có phần hằng số lớn nên phẳng sớm).
- PPO không tự học được lật/đứng dậy/nhảy (thử nhiều lần, thất bại), nên dùng chuyển động tìm bằng CEM; trên MCU là máy trạng thái phát chuỗi tư thế.
- Kỹ năng phụ thuộc mô hình sim hiện tại (khối lượng `base_link` chưa cập nhật cho deck mới).

## Đi tự nhiên (g2) — thay a4 khi cần bước mượt
`--task gait`: obs 47 = 45 + đồng hồ pha [sin, cos]; tần số bước = 1.6 + 2.0·|v_lệnh| Hz; thưởng trot chéo (fl+rr / fr+rl, duty 0.6),
nhấc chân khi swing, phạt trượt chân, phạt giật (da, jerk, qd). `act_scale` = 0.4 (lưu trong model.pt).
    python train.py --task gait --act_scale 0.4 --load runs/trot_fixedfreq/model.pt --converge 0.01 --min_iters 600 --out runs/trot_speedfreq   (g1: act_scale 0.25, tần số cố định 1.7)
    python gait_eval.py runs/trot_speedfreq/model.pt gait        # bảng so sánh độ mượt / đồng bộ trot / tần số bước (so với a4: python gait_eval.py runs/walk_handoff_stand/model.pt loco)
    python view.py gait runs/trot_speedfreq/model.pt --sweep      # xem trong viewer
MCU: cộng pha mỗi bước 50 Hz: phase += (1.6 + 2*hypot(vx, vy, 0.5*yaw))*0.02 (mod 1), đưa sin/cos vào obs; target = q0 + 0.4*a.

## Cập nhật: g5 (đi 4 chân cân bằng + đối xứng) và bật 2 chân trước lên -> 2 chân sau
- `g5` (= g2 + thưởng đối xứng trái/phải, 4 chân chịu tải đều, thân không nghiêng, đứng yên thì không bước): `python view.py gait runs/trot_stillstand/model.pt --sweep`.
  GPU: tiến 0.27, lùi −0.30, trái 0.15, phải −0.12, xoay +0.56/−0.64 (lệnh 0.3/−0.3/0.15/−0.15/±0.6); đứng yên 0% chân nhấc; roll 0.8° (g2: 2.7°). CPU + nhiễu + trễ: tiến 0.30, lùi −0.27, trái 0.15, phải −0.11, xoay 0.47.
- Bật 2 chân trước lên: `rearup_cem.py` (CEM, 5 tư thế khóa) -> `rearup_motion.npy`; giao cho policy biped khi thân dựng (gerr<0.1, z>0.3, chân trước cao >0.08, |ω|<1.5), sau ~1.2 s.
  `python rearup_test.py runs/biped_stand_best/model.pt --jump --noise --trials 10` : nhảy rồi bật chân trước lên rồi đứng 2 chân sau (10/10 đứng vững 8 s, có nhiễu + ma sát ngẫu nhiên). Xem: `python view.py rearup runs/biped_stand_best/model.pt --jump --cmd 0.1 0 0`.
- Đi 2 chân sau vẫn yếu (d2 ~0.05 m/s ở lệnh 0.1–0.15). `BipedGaitEnv` (`--task bgait`, runs/biped_gait_h1,h2,h3) thêm nhịp bước luân phiên + đối xứng nhưng chỉ đứng vững, chưa bước thật: không dùng, d2 vẫn là bản tốt nhất.
- Lưu ý: `train.py` có `--reset_std` (model cũ có thể kẹt std ở mức kẹp 0.8); tiêu chí hội tụ dùng |gain| (đồ thị đang giảm thì chưa tính là hội tụ).

## g6 — ưu tiên đối xứng + cân bằng roll/pitch + giữ hướng (khuyên dùng)
`python view.py gait runs/trot_roll_pitch/model.pt --sweep`  (g6 = g5 + W_SYM 2.0, W_BAL 1.0, W_ROLL 1.0, W_PITCH 1.0, W_YAW 0.8, phạt tốc độ roll/pitch)
GPU: roll 0.5–0.7° (g5 0.8–1.0), pitch 0.8–1.0° (g5 1.3–3.0), đứng yên 0% chân nhấc; tiến 0.23, lùi −0.29, trái 0.10, phải −0.10, xoay +0.59/−0.33. CPU+nhiễu+trễ: tiến 0.28, lùi −0.25, trái 0.11, phải −0.09, xoay 0.48.
Đánh đổi đã thử (đều từ g6): g7/g8/g9 siết thêm tốc độ yaw = 0 (khi không ra lệnh xoay) thì hết lệch hướng nhưng tốc độ TIẾN rơi 0.05–0.14 (cmd 0.3) -> không dùng. g8: yaw≈0, lùi 0.31, trái 0.16, phải −0.08, tiến 0.14.

## g13 — đi đối xứng gương, giữ hướng (khuyên dùng thay g6)
`python view.py gait runs/trot_mirror_ok/model.pt --sweep`
Điểm mới (so với g6): loss đối xứng gương trong PPO (`--sym 1.0`, `ppo.make_mirror`: hoán chân trái/phải, đảo dấu vai/vy/yaw/g_y/gyro, pha +0.5; đã kiểm chứng với env thật, sai số 3e-8)
và mọi thưởng ổn định (đối xứng, cân tải, roll, pitch, giữ hướng) chỉ được tính đủ khi robot VẪN bám tốc độ lệnh (`tm = 0.15+0.85*trk`), nếu không policy chọn đi chậm cho ổn định (g7–g12 sụp tốc độ tiến).
GPU: tiến 0.24, lùi −0.31, trái 0.09, phải −0.10, xoay +0.47/−0.44; yaw lệch ≈0 (−0.00…−0.03 rad/s); biên độ trái/phải 0.94–0.98, tải trái/phải 0.93–0.99, roll 0.5–1.2°, pitch 0.5–1.7°.
CPU+nhiễu+trễ 1 bước (20 s): tiến 0.25, lùi −0.36, trái 0.07, phải −0.08, xoay +0.45, yaw lệch ≈0.
Còn yếu: đi ngang (0.07–0.10 so với lệnh 0.15); đứng yên (lệnh 0) vẫn bước tại chỗ ~34% thời gian (g6 thì 0%); g14 (30% lệnh đứng yên) thử sửa nhưng làm đi kém -> bỏ.

## g16 — train 4 giờ, ngẫu nhiên hoá mạnh (`--rand 1.8`) — KHUYÊN DÙNG
`python view.py gait runs/trot_rand1.8_4h/model.pt --sweep`   (9166 vòng, tiếp từ g13; các bản lưu mỗi 500 vòng: runs/trot_rand1.8_4h/model_<vòng>.pt)
`--rand` (spot_env.SpotEnv): ma sát 0.15–2.5x, đẩy ±5.4 N (xác suất x1.8), nhiễu x1.8, lệch gốc khớp x1.8, trễ 0/1/2 bước, hệ số lệnh servo ±10%,
khối lượng thân −24..+32%, kp ±20% / kv ±24%, giảm chấn khớp −40..+80% (theo từng world, mujoco_warp batched model).
GPU, rand 1.8: tiến 0.29, lùi −0.24, trái 0.14, phải −0.15, xoay +0.60/−0.58, yaw lệch ≈0, biên độ trái/phải 0.89–0.99, tải 0.95–1.0, roll 0.7–1.5°, pitch 0.8–1.8°, đứng yên 0% nhấc chân.
CPU + nhiễu IMU + trễ 1 bước: tiến 0.276, lùi −0.285, trái 0.130, phải −0.149, xoay 0.587; trễ 2 bước: 0.267 / −0.278 / 0.117 / −0.137 / 0.566. Sống 20 s cả 12 lần.
(g13 ở rand 1.8: tiến 0.23, lùi −0.26, trái/phải 0.09, đứng yên bước tại chỗ 33%.)

## g18 — thêm 5 giờ nữa ở ngẫu nhiên hoá `--rand 2.6` (g17: 1 h 50 ở rand 2.0 trước đó) — KHUYÊN DÙNG
`python view.py gait runs/walk_best_rand2.6/model.pt --sweep`   (11020 vòng ở giai đoạn này, bản lưu mỗi 1000 vòng: runs/walk_best_rand2.6/model_<vòng>.pt)
GPU, rand 1.8: tiến 0.31, lùi −0.29, trái 0.13, phải −0.13, xoay +0.65/−0.64, yaw lệch ≈0, roll 0.6–1.8°, pitch 0.7–1.3°, đứng yên 0% nhấc chân.
CPU + nhiễu IMU + trễ 2 bước (20 s, sống hết): tiến 0.315, lùi −0.302, trái 0.133, phải −0.129, xoay 0.657.
Kết quả 5 h thêm cho các trường hợp còn lại (PPO): nhảy j3 = +12 mm (không cải thiện so với j2), tự đứng dậy a6 = 0% (không cải thiện); chuyển động kịch bản CEM (jump_motion_v6, recover_motion_back + standup_motion) vẫn là bản dùng được.
Đi 2 chân sau (h4): lần chạy đầu lỗi (thiếu _yaw trong BipedGaitEnv), đã sửa và chạy lại.
- Tên các run đã đổi theo chức năng: xem runs/NAMES.md (bảng cũ -> mới). Bản đi tốt nhất: runs/walk_best_rand2.6; đứng/đi 2 chân sau: runs/biped_stand_best.

## Mô hình va chạm mới: mọi khâu nằm trên mặt phẳng (sim/spotmicro_esp32_mujoco.xml)
Trước đây chỉ có hộp/capsule thô + cầu bàn chân va chạm với sàn, nên mesh các khâu chui xuống sàn: 7–9 mm khi đi (cẳng chân), 2.6–4 cm khi ngã/nhảy (thân, đùi).
Nay `sim/add_mesh_collision.py` thêm ~500 cầu nhỏ (R=2.5 mm) đặt trên các đỉnh bao lồi của mesh từng khâu (sai số điểm thấp nhất ≤1 mm theo mọi hướng), chỉ va chạm với SÀN
(cầu contype=2/conaffinity=0, sàn conaffinity=3), và làm cứng tiếp xúc (solref 0.004, solimp 0.97/0.995) để không lún khi va chạm. Bản cũ: `sim/spotmicro_esp32_mujoco_old_before_meshcol.xml`.
Điểm thấp nhất của mesh bất kỳ khâu nào so với sàn: đi/đứng/ngã nằm yên/nhảy ≈ −0.4…−1.2 mm (trước: −7…−42 mm); riêng lúc ngã ngửa va mạnh khi bật chân trước lên: −3 mm.
Hệ quả: env GPU cần nhiều slot tiếp xúc hơn (naconmax x48, njmax 200), tốc độ vẫn ~43k sps.
Kiểm lại trên mô hình mới: đi (walk_best_rand2.6) giữ nguyên (tiến 0.31, lùi −0.31, trái 0.14, phải −0.13, xoay ±0.65); nhảy kịch bản 30/30, bay 199 ms; bật chân trước lên + biped_stand_best 10/10;
tự đứng dậy: chuyển động lật cũ hỏng (17%) -> tìm lại bằng CEM (flip_rest.py, seed 12): `recover_motion_back.npy` (bản cũ: recover_motion_back_oldmodel.npy) -> 60/60 (cả khi có nhiễu IMU), lật trung vị ~6 s (trước 2.8 s).

## Điều khiển bằng bàn phím (teleop.py)
`python teleop.py` (tuỳ chọn `--walk <model.pt>`, `--selftest` chạy kiểm tra không cần cửa sổ).
↑↓ tiến/lùi · ←→ xoay · A/D đi ngang · J nhảy · T thả ngã ngẫu nhiên (tự lật + đứng dậy) · R tự lật · P đẩy · U bật 2 chân trước -> đứng 2 chân (↑↓ ←→ lúc này điều khiển 2 chân) · H đặt lại · V nhiễu+trễ · G hiện hình va chạm · C camera bám · +/- tốc độ · Q/Esc thoát. Chuột: xoay/zoom.
