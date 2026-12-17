cd "E:/Dog Robot/rl"; export PYTHONIOENCODING=utf-8; PY=C:/Users/Administrator/miniconda3/envs/mujoco/python.exe; F='^Module|Warp|CUDA|Devices|"cpu"|"cuda|Kernel|\\\\\?'
echo "##### a3 loco"; $PY evaluate.py loco runs/walk_retrain/model.pt skip 2>&1 | grep -vE "$F"
echo "##### a4 loco"; $PY evaluate.py loco runs/walk_handoff_stand/model.pt skip 2>&1 | grep -vE "$F"
echo "##### a3 handoff"; $PY evaluate.py handoff runs/walk_retrain/model.pt 2>&1 | grep -vE "$F"
echo "##### a4 handoff"; $PY evaluate.py handoff runs/walk_handoff_stand/model.pt 2>&1 | grep -vE "$F"
echo "##### d3 biped"; $PY evaluate.py biped runs/biped_stand_v3/model.pt 2>&1 | grep -vE "$F"
echo "##### j2 jump (servo 15 rad/s)"; VMAX=15 $PY evaluate.py jump runs/jump_ppo_servo15/model.pt 2>&1 | grep -vE "$F"
echo "##### EVAL DONE"
