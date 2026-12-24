# Chân sau vát một cạnh phẳng (thay cho đế)

Mục tiêu: bỏ đế gắn thêm, chỉ vát một mặt phẳng vào lớp nhựa móng chân (Foot_Tip) của 2 chân sau để
đứng bằng 2 chân sau. Số liệu là mô phỏng, chưa thử trên robot thật. Bản vát này **chưa** được cắt trong
SolidWorks.

## Thông số thiết kế đề xuất

- Mặt phẳng vát có pháp tuyến nghiêng **10° so với trục -z của ống chân dưới**, nghiêng về phía trước
  (mũi chân hướng ra trước khi chân thẳng đứng).
- Độ sâu vát tính từ điểm thấp nhất của lớp nhựa theo hướng pháp tuyến đó:

| Độ sâu | Chiều dài mặt phẳng (đo trên lưới 3D thật của ống chân) | Bề rộng |
|---|---|---|
| 4 mm | 22 mm | 24 mm |
| 6 mm | 28 mm | 28 mm |
| 8 mm | 30 mm | 28 mm |
| 10 mm | 35 mm | 28 mm |
| 12 mm | 34 mm | 28 mm |
| 14 mm | 37 mm | 28 mm |

- Mô phỏng dùng vát 8 mm, mặt phẳng dài khoảng 28 mm (hình cầu bán kính 16 mm). Trên mô hình thật là khoảng 30 mm.
- Vát sâu hơn thì mặt phẳng dài hơn, đứng dễ hơn, nhưng tâm chân thấp đi.
  Vì thế **nên vát 10 mm** nếu muốn tăng độ ổn định. Chưa thử 10 mm trong train.

## Kết quả mô phỏng

- Đi 4 chân bằng `walk_nosole_v2` với chân vát 8 mm / 10°: không ngã, nghiêng ≤ 1.4°, tự dậy 4/4.
  Tốc độ thấp hơn khoảng 15–20% (0.15 → 0.124, 0.30 → 0.240), ngang vượt (0.189 cho lệnh 0.12).
  Cần chỉnh lại bảng hiệu chỉnh nếu dùng.
- Nhảy (chuỗi lập trình): vẫn nhảy được (0.05–0.06 s, nâng 4.5 cm).
- Đứng 2 chân sau: **khó hơn đế rất nhiều**. Biên tĩnh của mặt phẳng 28 mm chỉ ±14 mm (khoảng 4° pitch
  ở độ cao tâm khối 0.2 m).
  - Chuỗi tham chiếu mở vòng (không phản hồi) ngã ở khoảng 3.1 s trong mọi mức ngẫu nhiên.
    Đế 7 cm thì chạy mở vòng được.
  - Policy RL có phản hồi (`runs/facet_stand_v1` 600 vòng, `facet_stand_v2` thêm 900 vòng): bám tham chiếu tới
    khoảng 5.5 s rồi ngã ngửa ở pha nâng thân cuối (pitch 20° lên 49°). Đánh giá MuJoCo, đứng dậy và giữ được:

| Policy | Không ngẫu nhiên | Ngẫu nhiên x0.5 | Ngẫu nhiên x1.0 |
|---|---|---|---|
| v1 `model.pt` | 0/8 | 0/40 | 0/40 |
| v2 `model_1200.pt` (tốt nhất) | 6/6 | 8/24 | 2/24 |
| v2 `model_1100.pt` | 0/6 | 6/24 | 3/24 |

  **Kết luận: vát 8 mm (mặt phẳng ~28 mm) chưa đủ tin cậy**, chỉ khoảng 10% ở mức ngẫu nhiên đầy đủ.
  Chưa dùng được cho firmware. Cách rẻ nhất để thử tiếp: vát sâu 10–12 mm (mặt phẳng dài hơn khoảng 25%),
  hoặc chấp nhận gắn đế 7 cm (đứng mở vòng 100%).

## File liên quan

- `facet_geom.py`, `facet_ref.py` (bảng tham chiếu `facet_ref_8_10.npz`), `make_facet_urdf.py`, `build_usd.py --facet 8 10`
- `train.py --facet 8 10`, `eval_biped_sole.py --facet 8 10`, `live_viewer.py --facet 8 10`
- Mô hình: `sim/spotmicro_esp32_facet_8_10.urdf`, `sim/usd_facet_8_10/`

## Ràng buộc: chỉ cắt phần cao su đế (yêu cầu 18/12)

Lớp cao su (vòng có gai) dày khoảng 7,3 mm ở đáy (từ đáy gai xuống mặt đáy ổ lắp của ống chân, theo pháp tuyến 10°).
Cắt tối đa 7 mm thì chỉ bỏ cao su, không đụng nhựa ống chân. Mặt phẳng khi đó dài khoảng 28 mm, rộng 28 mm,
tương đương bản 8 mm đã train (cắt 8 mm đã ăn thêm khoảng 0,5 mm vào ổ). Không thể vát dài hơn mà vẫn giữ nguyên phần nhựa.
Con số 7,3 mm đo trên lưới 3D gộp (cao su và ổ nhựa cùng một lưới), cần kiểm tra lại trong SolidWorks.

## Phương án 3: thêm 5 mm cao su dày hơn rồi cắt phẳng (18/12, chọn)

Tăng bán kính chân sau thêm 5 mm (bán kính mô phỏng 16 → 21 mm), rồi cắt 13 mm tính từ đáy mới. Mặt phẳng vẫn ở đúng độ cao
cũ (cách tâm chân 8 mm, nên chiều cao thân không đổi) nhưng **dài 38,8 mm** thay vì 27,7 mm (biên tĩnh khoảng ±19 mm thay vì ±14 mm).
Góc nghiêng 10° như cũ.

Kết quả MuJoCo, policy đứng dậy từ ngồi và giữ 12 s, có xô đẩy:

| Policy | Ngẫu nhiên ×1,0 | Ngẫu nhiên ×1,5 |
|---|---|---|
| `runs/facet_pad5_v1/model_2000.pt` (= `model_best.pt`) | 60/60 | 57/60 |
| `model_2100.pt` | 59/60 | 56/60 |
| `model_2200.pt` | 59/60 | 57/60 |

So với 8 mm không thêm cao su: 2/24 ở ×1,0. Chỉ thêm 11 mm mặt phẳng là đủ để chuyển từ không dùng được sang ổn định.

Lệnh tạo lại: `make_facet_urdf.py 13 10 5`, `facet_ref.py` (env `SPOT_FACET_MM=13 SPOT_FACET_TILT=10 SPOT_FACET_PAD=5`),
`build_usd.py --facet 13 10 --facet_pad 5`, `train.py --task biped_stand --facet 13 10 --facet_pad 5 ...`
(khởi động từ `facet_stand_v2/model_1200.pt`, 1200 vòng). Eval/viewer: đặt biến môi trường `SPOT_FACET_PAD=5` rồi `--facet 13 10`.

Chưa làm: đi 2 chân (biped_walk) với chân này, đi 4 chân với chân to hơn (cần kiểm tra lại bảng hiệu chỉnh), nhảy,
đưa vào firmware (`stand_ref.h` và policy chân sau), và thiết kế cắt/đắp trong SolidWorks.

## Đi 2 chân với chân thêm 5 mm cao su (đêm 18→19/12)

- Warm start từ policy đứng (`facet_walk_v2`, `v3`, 4800 vòng, ngẫu nhiên ×1,5): **đứng rất vững (12/12, nghiêng 0,1–0,8°) nhưng không bước**
  (tốc độ 0,000 với mọi lệnh): policy học bỏ qua nhịp bước.
- Train từ đầu (`runs/facet_walk_s1`, 3000 vòng, ngẫu nhiên ×1,0, `--init_std 0.3`) thì **bước được**.
  MuJoCo, 12 lần mỗi lệnh, ngẫu nhiên mức 1,0, `model_2999.pt` (= `model_best.pt`):

| Lệnh | Đứng vững | Đạt được |
|---|---|---|
| đứng | 12/12 | nghiêng 0,2° |
| tiến 0,10 m/s | 12/12 | 0,093 m/s |
| tiến 0,15 m/s | 10/12 | 0,122 m/s |
| lùi 0,06 m/s | 11/12 | −0,014 m/s (yếu) |
| xoay trái 0,4 rad/s | 12/12 | +1,47 (vượt nhiều, cần bảng hiệu chỉnh) |
| xoay phải 0,4 rad/s | 11/12 | −1,09 |

  Nghiêng khi bước khoảng 1,9°. Chưa đủ để đưa vào firmware: còn ngã 1–2/12 khi tiến nhanh/xoay, lùi yếu, xoay quá mức.
- Đang train tiếp `runs/facet_walk_s2` (3000 vòng nữa từ `s1/model_2999.pt`, ngẫu nhiên ×1,5).
- Đánh giá: `SPOT_FACET_MM=13 SPOT_FACET_TILT=10 SPOT_FACET_PAD=5 python isaac_rl/eval_biped_sole.py <model.pt> --trials 12 --workers 6`
  (chỉ chạy khi Isaac không train, vì thiếu RAM).
