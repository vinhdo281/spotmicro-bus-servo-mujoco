import torch, torch.nn as nn

class ActorCritic(nn.Module):
    def __init__(self, n_obs, n_act, hidden=(256, 256, 128), init_std=0.5):
        super().__init__()
        def mlp(out):
            L, i = [], n_obs
            for h in hidden: L += [nn.Linear(i, h), nn.ELU()]; i = h
            L.append(nn.Linear(i, out)); return nn.Sequential(*L)
        self.actor, self.critic = mlp(n_act), mlp(1)
        self.log_std = nn.Parameter(torch.full((n_act,), float(torch.log(torch.tensor(init_std)))))
    def dist(self, o): return torch.distributions.Normal(self.actor(o), self.log_std.clamp(-4.0, -0.22).exp())   # std <= 0.8
    def value(self, o): return self.critic(o).squeeze(-1)

def make_mirror(n_obs, dev):
    """Gương trái<->phải (qua mặt phẳng XZ): hoán fl<->fr, rl<->rr; vai (shoulder) đảo dấu; g_y, vy, yaw, gyro_x, gyro_z đảo dấu; pha +0.5.
    obs: g(0:3) gyro(3:6) cmd(6:9) q(9:21) qd(21:33) last_a(33:45) [phase sin,cos (45:47)]"""
    import torch
    leg = lambda base: [base + 3 * {0: 1, 1: 0, 2: 3, 3: 2}[l] + j for l in range(4) for j in range(3)]       # vị trí nguồn cho mỗi đích
    idx = list(range(n_obs)); sgn = torch.ones(n_obs)
    for b in (9, 21, 33):
        idx[b:b + 12] = leg(b)
        for l in range(4): sgn[b + 3 * l] = -1                                                                 # shoulder
    sgn[1] = -1; sgn[3] = -1; sgn[5] = -1; sgn[7] = -1; sgn[8] = -1
    if n_obs >= 47: sgn[45] = -1; sgn[46] = -1
    aidx = leg(0); asgn = torch.ones(12)
    for l in range(4): asgn[3 * l] = -1
    t = lambda x: torch.tensor(x, device=dev)
    return t(idx), sgn.to(dev), t(aidx), asgn.to(dev)

class PPO:
    def __init__(self, ac, lr=1e-3, clip=0.2, ent=0.005, epochs=5, mbs=4, gamma=0.99, lam=0.95, kl_target=0.01):
        self.ac, self.clip, self.ent, self.epochs, self.mbs = ac, clip, ent, epochs, mbs
        self.gamma, self.lam, self.kl_t, self.lr = gamma, lam, kl_target, lr
        self.opt = torch.optim.Adam(ac.parameters(), lr=lr)
        self.mirror, self.sym = None, 0.0

    @torch.no_grad()
    def gae(self, rew, val, done, last_val, tmo_boot):
        T = rew.shape[0]; adv = torch.zeros_like(rew); last = 0
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val[t + 1]
            nd = 1.0 - done[t].float()
            delta = rew[t] + self.gamma * (nv * nd + tmo_boot[t]) - val[t]
            last = delta + self.gamma * self.lam * nd * last
            adv[t] = last
        return adv, adv + val

    def update(self, obs, act, logp, adv, ret, val):
        T, N = obs.shape[:2]
        B = T * N; obs, act, logp, adv, ret, val = [x.reshape(B, *x.shape[2:]) for x in (obs, act, logp, adv, ret, val)]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        stats = dict(pl=0., vl=0., kl=0.)
        for _ in range(self.epochs):
            perm = torch.randperm(B, device=obs.device)
            for mb in perm.chunk(self.mbs):
                d = self.ac.dist(obs[mb]); nl = d.log_prob(act[mb]).sum(-1)
                ratio = (nl - logp[mb]).exp()
                pl = -torch.min(ratio * adv[mb], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[mb]).mean()
                v = self.ac.value(obs[mb])
                vl = 0.5 * (ret[mb] - v).pow(2).mean()
                loss = pl + vl - self.ent * d.entropy().sum(-1).mean()
                if self.mirror is not None and self.sym > 0:                 # chính sách phải đối xứng gương: pi(M obs) = M pi(obs)
                    oi, os_, ai, as_ = self.mirror
                    mu = self.ac.actor(obs[mb]); mu_m = self.ac.actor(obs[mb][:, oi] * os_)
                    loss = loss + self.sym * (mu - mu_m[:, ai] * as_).pow(2).mean()
                self.opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), 1.0); self.opt.step()
                with torch.no_grad():
                    kl = (logp[mb] - nl).mean()           # approx KL(old||new)
                stats["pl"] += pl.item(); stats["vl"] += vl.item(); stats["kl"] += kl.item()
            # adaptive lr from KL
            k = stats["kl"] / (self.mbs * (_ + 1))
            if k > 2 * self.kl_t: self.lr = max(1e-5, self.lr / 1.5)
            elif k < 0.5 * self.kl_t and k > 0: self.lr = min(1e-3, self.lr * 1.5)
            for g in self.opt.param_groups: g["lr"] = self.lr
        n = self.epochs * self.mbs
        return {k: v / n for k, v in stats.items()}
