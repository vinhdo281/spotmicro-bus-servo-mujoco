#!/bin/bash
# Train toàn bộ, mỗi giai đoạn dừng khi reward hội tụ. Log: logs/<stage>.log ; model: runs/<stage>/model.pt
cd "E:/Dog Robot/rl"; export PYTHONIOENCODING=utf-8; mkdir -p logs
PY=C:/Users/Administrator/miniconda3/envs/mujoco/python.exe
run() { name=$1; shift; echo "=== $name: $* ($(date +%T))"; $PY train.py --out runs/$name --converge 0.01 "$@" > logs/$name.log 2>&1 || { echo "FAILED $name"; exit 1; }; tail -1 logs/$name.log; }
run a2 --task loco --load runs/walk_basic/model.pt --iters 3000 --min_iters 300
run c1 --task loco --recover 0.5 --episode 12 --load runs/walk_basic_earlystop/model.pt --iters 4000 --min_iters 400
run b1 --task jump --recover 0.15 --load runs/walk_recover_ppo/model.pt --iters 4000 --min_iters 400
run d1 --task biped --cmd_scale 0 --iters 4000 --min_iters 500 --win 150
run d2 --task biped --cmd_scale 1 --load runs/biped_stand_v1/model.pt --iters 4000 --min_iters 400
echo "=== ALL DONE $(date +%T)"
