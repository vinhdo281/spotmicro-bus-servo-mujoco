"""(bản giới hạn vai ±SHL rad; argv: seed N iters SHL) CEM tìm chuyển động lật từ trạng thái NẰM YÊN trên lưng (sau khi rơi và nằm 1.5 s). argv: seed tuck(R|L|N) iters"""
import mujoco, numpy as np, math, sys, time
m=mujoco.MjModel.from_xml_path("E:/Dog Robot/sim/spotmicro_esp32_mujoco.xml"); d=mujoco.MjData(m)
lo,hi=m.jnt_range[1:,0],m.jnt_range[1:,1]; dt=0.02; VMAX=6.0; seed=int(sys.argv[1]); tuckmode=sys.argv[2]; iters=int(sys.argv[3]); SHL=float(sys.argv[4]); SH=[0,3,6,9]; rng=np.random.default_rng(seed)
# trạng thái nằm yên
mujoco.mj_resetDataKeyframe(m,d,0); d.qpos[3:7]=[0,1,0,0]; d.qpos[2]=0.2; d.qvel[:]=0; mujoco.mj_forward(m,d); tg=np.zeros(12)
for _ in range(75):
    d.ctrl[:]=tg
    for _ in range(10): mujoco.mj_step(m,d)
REST=(d.qpos.copy(), d.qvel.copy()); print("trạng thái nằm yên: z=%.3f g_body="%d.qpos[2], np.round(d.xmat[1].reshape(3,3).T@np.array([0,0,-1.]),2), flush=True)
def score(p,T=7.0):
    amp,ph,off,f=p[:12],p[12:24],p[24:36],p[36]
    mujoco.mj_resetDataKeyframe(m,d,0); d.qpos[:]=REST[0]; d.qvel[:]=REST[1]; mujoco.mj_forward(m,d)
    tgt=np.zeros(12); best=-1; ok=0.0
    for k in range(int(T/dt)):
        t=k*dt; want=np.clip(off+amp*np.sin(2*math.pi*f*t+ph),lo,hi); want[SH]=np.clip(want[SH],-SHL,SHL)
        tgt=np.clip(want,tgt-VMAX*dt,tgt+VMAX*dt); d.ctrl[:]=tgt
        for _ in range(10): mujoco.mj_step(m,d)
        up=-(d.xmat[1].reshape(3,3).T@np.array([0,0,-1.]))[2]; best=max(best,up)
        if up>0.9 and np.linalg.norm(d.qvel[3:6])<1.5 and d.ncon>=3: ok=1.0
    return best+0.5*up+ok
if tuckmode=="N":
    mu=np.concatenate([np.full(12,0.8),np.zeros(12),np.zeros(12),[1.5]]); sd=np.concatenate([np.full(12,0.5),np.full(12,2.5),np.full(12,0.6),[0.8]])
else:
    tuck=[0,1,2,6,7,8] if tuckmode=="R" else [3,4,5,9,10,11]; swing=[i for i in range(12) if i not in tuck]
    amp=np.zeros(12); amp[swing]=1.0; off=np.zeros(12); off[[tuck[1],tuck[4]]]=1.2; off[[tuck[2],tuck[5]]]=1.4
    sda=np.full(12,0.05); sda[swing]=0.5; sdo=np.full(12,0.2); sdo[swing]=0.6
    mu=np.concatenate([amp,np.zeros(12),off,[1.5]]); sd=np.concatenate([sda,np.full(12,2.5),sdo,[0.8]])
N=64; ne=10; best_all=-9; t0=time.time()
for it in range(iters):
    P=mu+sd*rng.standard_normal((N,37)); P[:,36]=np.clip(P[:,36],0.3,4); P[:,:12]=np.abs(P[:,:12])
    S=np.array([score(p) for p in P]); el=P[np.argsort(-S)[:ne]]; mu=el.mean(0); sd=el.std(0)*0.9+0.03
    if S.max()>=best_all: best_all=S.max(); np.save(f"rest_sh{SHL:g}_{seed}.npy", P[np.argmax(S)])
    print(f"iter {it:2d} best {S.max():.2f} (>=2.4 = thẳng, quay chậm, chạm đất) | {time.time()-t0:.0f}s",flush=True)
