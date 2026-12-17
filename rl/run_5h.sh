#!/bin/bash
# Train thêm 5 giờ cho từng trường hợp (lần lượt trên GPU): đi, đi 2 chân sau, nhảy, tự đứng dậy
cd "E:/Dog Robot/rl"; export PYTHONIOENCODING=utf-8
PY=C:/Users/Administrator/miniconda3/envs/mujoco/python.exe; F='^Module|Warp|CUDA|Devices|"cpu"|"cuda|Kernel|\\\\\?'
echo "=== [1/4] DI (g18, tu g17, rand 2.6) $(date +%T)"
$PY train.py --task gait --envs 2048 --iters 100000 --hours 5 --snap 1000 --rand 2.6 --act_scale 0.4 --init_std 0.1 --ent 0.0005 --reset_std --sym 1.0 --load runs/trot_rand2.0/model.pt --out runs/walk_best_rand2.6 > logs/g18.log 2>&1
RAND=1.8 $PY gait_eval.py runs/walk_best_rand2.6/model.pt gait 2>&1 | grep -vE "$F"
echo "=== [2/4] DI 2 CHAN SAU (h4, tu h3, rand 2.0) $(date +%T)"
$PY train.py --task bgait --envs 2048 --iters 100000 --hours 5 --snap 1000 --rand 2.0 --handoff 0.4 --init_std 0.25 --ent 0.0005 --reset_std --load runs/biped_gait_h3/model.pt --out runs/h4 > logs/h4.log 2>&1
$PY bgait_eval.py runs/h4/model.pt 2>&1 | grep -vE "$F"
echo "=== [3/4] NHAY (j3, tu j2, servo 6 rad/s, rand 1.8) $(date +%T)"
$PY train.py --task jump --envs 2048 --iters 100000 --hours 5 --snap 1000 --rand 1.8 --servo_vmax 6 --init_std 0.3 --reset_std --load runs/jump_ppo_servo15/model.pt --out runs/jump_ppo_5h > logs/j3.log 2>&1
VMAX=6 $PY evaluate.py jump runs/jump_ppo_5h/model.pt 2>&1 | grep -vE "$F"
echo "=== [4/4] TU DUNG DAY tu tu the vua lat (a6, tu a5, rand 1.8) $(date +%T)"
$PY train.py --task loco --envs 2048 --iters 100000 --hours 5 --snap 1000 --rand 1.8 --recover 0.3 --handoff 0.5 --init_std 0.3 --reset_std --load runs/standup_ppo_handoff/model.pt --out runs/standup_ppo_5h > logs/a6.log 2>&1
$PY evaluate.py handoff runs/standup_ppo_5h/model.pt 2>&1 | grep -vE "$F"
echo "=== ALL DONE $(date +%T)"
