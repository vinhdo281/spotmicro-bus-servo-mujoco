#!/bin/bash
# Vòng 3: sau khi vòng 2 xong -> train policy đi/đứng với điểm xuất phát 'vừa lật xong' (handoff)
cd "E:/Dog Robot/rl"; export PYTHONIOENCODING=utf-8
PY=C:/Users/Administrator/miniconda3/envs/mujoco/python.exe
until grep -qE "ALL DONE|FAILED" run_all2.log; do sleep 20; done
until [ -f handoff_states.npz ] && grep -q "z TB" collect.log; do sleep 10; done
echo "=== a4 handoff ($(date +%T))"
$PY train.py --task loco --handoff 0.4 --load runs/walk_retrain/model.pt --out runs/walk_handoff_stand --converge 0.01 --iters 3000 --min_iters 600 > logs/a4.log 2>&1 || { echo FAILED a4; exit 1; }
tail -1 logs/a4.log; echo "=== ALL DONE 3 $(date +%T)"
