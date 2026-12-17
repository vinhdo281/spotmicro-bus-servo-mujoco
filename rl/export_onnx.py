"""python export_onnx.py runs/walk_basic/model.pt policy.onnx  -> ONNX FP32 + .npz int8 (weights) + ước lượng flash"""
import sys, numpy as np, torch
from ppo import ActorCritic
ck = torch.load(sys.argv[1], map_location="cpu"); ac = ActorCritic(45, 12, tuple(ck["hidden"])); ac.load_state_dict(ck["model"]); ac.eval()
net = torch.nn.Sequential(ac.actor, torch.nn.Hardtanh(-1, 1))
torch.onnx.export(net, torch.zeros(1, 45), sys.argv[2], input_names=["obs"], output_names=["action"], opset_version=17, dynamo=False)
n = sum(p.numel() for p in ac.actor.parameters())
print(f"actor params = {n:,} -> INT8 ~ {n/1024:.0f} KB, FP16 ~ {2*n/1024:.0f} KB (H523 flash ≤ 512 KB)")
q = {}
for i, l in enumerate([x for x in ac.actor if isinstance(x, torch.nn.Linear)]):
    W = l.weight.detach().numpy(); s = np.abs(W).max(1, keepdims=True) / 127   # per-output-channel
    q[f"W{i}"] = np.round(W / s).astype(np.int8); q[f"s{i}"] = s.astype(np.float32); q[f"b{i}"] = l.bias.detach().numpy()
np.savez(sys.argv[2].replace(".onnx", "_int8.npz"), **q); print("saved", sys.argv[2], "and _int8.npz")
