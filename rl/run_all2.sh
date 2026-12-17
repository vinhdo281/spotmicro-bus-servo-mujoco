#!/bin/bash
# Vòng 2: hội tụ theo chỉ số nhiệm vụ (không phải reward tổng)
cd "E:/Dog Robot/rl"; export PYTHONIOENCODING=utf-8; mkdir -p logs
PY=C:/Users/Administrator/miniconda3/envs/mujoco/python.exe
run() { name=$1; shift; echo "=== $name: $* ($(date +%T))"; $PY train.py --out runs/$name --converge 0.01 "$@" > logs/$name.log 2>&1 || { echo "FAILED $name"; exit 1; }; tail -1 logs/$name.log; }
run r1 --task loco --recover 1.0 --cmd_scale 0 --episode 8 --init_std 0.8 --iters 3000 --min_iters 600
run a3 --task loco --load runs/walk_basic/model.pt --iters 3000 --min_iters 600
run d3 --task biped --cmd_scale 1 --load runs/biped_stand_best/model.pt --ent 0.001 --iters 3000 --min_iters 600
run j2 --task jump --recover 0.0 --servo_vmax 15 --iters 2000 --min_iters 400
echo "=== ALL DONE $(date +%T)"
