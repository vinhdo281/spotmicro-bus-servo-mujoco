#!/bin/bash
# chờ walk_lockshoulder xong rồi train đứng 2 chân với vai bị khóa
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8
PY=/c/Users/Administrator/miniconda3/envs/mujoco/python.exe
while [ ! -f runs/walk_lockshoulder/CONVERGED ]; do sleep 60; done
$PY train.py --task biped --envs 2048 --iters 100000 --hours 1 --snap 500 --cmd_scale 0 --lock_sh --init_std 0.2 --reset_std --load runs/biped_stand_best/model.pt --out runs/biped_stand_lockshoulder > logs/biped_lock.log 2>&1
echo "=== BIPED LOCK DONE $(date +%H:%M:%S)" >> logs/biped_lock.log
