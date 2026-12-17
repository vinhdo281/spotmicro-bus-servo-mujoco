#!/bin/bash
# Sau khi đổi mô hình va chạm (mọi khâu nằm trên sàn): 1) train thêm policy đi 1 h  2) train lại đi 2 chân sau 5 h
cd "E:/Dog Robot/rl"; export PYTHONIOENCODING=utf-8
PY=C:/Users/Administrator/miniconda3/envs/mujoco/python.exe; F='^Module|Warp|CUDA|Devices|"cpu"|"cuda|Kernel|\\\\\?'
echo "=== [1/2] DI 1h tren mo hinh moi (walk_newmodel, tu walk_best_rand2.6, rand 2.6) $(date +%T)"
$PY train.py --task gait --envs 2048 --iters 100000 --hours 1 --snap 500 --rand 2.6 --act_scale 0.4 --init_std 0.1 --ent 0.0005 --reset_std --sym 1.0 --load runs/walk_best_rand2.6/model.pt --out runs/walk_newmodel > logs/walk_newmodel.log 2>&1
RAND=1.8 $PY gait_eval.py runs/walk_newmodel/model.pt gait 2>&1 | grep -vE "$F"
for c in "0.3 0 0" "-0.3 0 0" "0 0.15 0" "0 -0.15 0" "0 0 0.6" "0 0 0"; do echo "CPU nhieu+tre2 cmd $c: $($PY play.py runs/walk_newmodel/model.pt --task gait --cmd $c --noise --latency 2 --headless 20 2>&1 | tail -1)"; done
echo "=== [2/2] DI 2 CHAN SAU 5h (biped_gait_5h, tu biped_gait_h3, rand 1.3) $(date +%T)"
$PY train.py --task bgait --envs 2048 --iters 100000 --hours 5 --snap 1000 --rand 1.3 --handoff 0.4 --init_std 0.25 --ent 0.0005 --reset_std --load runs/biped_gait_h3/model.pt --out runs/biped_gait_5h > logs/biped_gait_5h.log 2>&1
$PY bgait_eval.py runs/biped_gait_5h/model.pt 2>&1 | grep -vE "$F"
echo "=== ALL DONE $(date +%T)"
