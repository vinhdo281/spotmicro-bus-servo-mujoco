import time, torch, sys
from spot_env import SpotEnv
e = SpotEnv(int(sys.argv[1]) if len(sys.argv)>1 else 1024)
print("h0", e.h0, "obs", e.obs().shape)
# hold default pose with zero action: should stand; measure fall rate
r_tot=0; falls=0
t=time.time()
for i in range(200):
    o,r,d,_ = e.step(torch.zeros(e.n,12,device="cuda"))
    r_tot+=r.mean().item(); falls+=d.sum().item()
torch.cuda.synchronize()
print("200 steps", time.time()-t, "s; mean rew", r_tot/200, "dones", falls, "z", e.qpos[:,2].mean().item(), e.qpos[:,2].min().item())
print("foot z", e.gx[:, e.foot_ids, 2].mean(0))
