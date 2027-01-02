"""The world model. An eye turns a picture into 96 numbers, a forecaster turns these numbers and one push into the numbers of the next picture (a small JEPA).
A read-out says from the numbers where the object is. The forecaster also says how sure it is."""
import os, sys, time, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, sim as E
RUN = os.environ["RUN"]; DZ, H, P_ = 96, 384, .09; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 1)))
def random_push(r, at, R, goal, tower):
    """Towards the goal, or anywhere."""
    d = goal - at; a = np.arctan2(d[1], d[0]) + (.25 * r.normal() if r.random() < .7 else r.uniform(-np.pi, np.pi)); side = .5 * R * np.clip(r.normal(), -2, 2); v = np.exp(r.uniform(np.log(.07), np.log(.4))); far = np.linalg.norm(d) * r.uniform(.3, 1.35) + .02; w = np.array([np.cos(a), np.sin(a)]); n = np.array([-w[1], w[0]]); return np.array([*(at - w * (R + .026) + n * side), a, v, far, .03 if (tower and r.random() < .8) else 0.])
def record(a):
    """One old site: n jobs of random kinds with random pushes."""
    seed, i, n = a; r = np.random.default_rng([seed, i]); site = E.new_site(r); X = []
    for _ in range(n):
        j = int(r.integers(E.NJ)); job = E.new_job(r, j, site, E.new_product(r, j)); T = E.Table(job, r); I, p = T.look(), T.where(); R = E.radius(job["obj"]["kind"], job["obj"]["size"]); row = np.r_[job["obj"]["kind"], job["obj"]["size"][:2], R, j, job["goal"]]
        for _ in range(2):
            u = random_push(r, p[:2] + r.normal(0, .003, 2), R, job["goal"], j == 3); q = T.push(u); J = T.look(); X.append((I, J, p, q, u, row)); I, p = J, q
            if np.abs(q[:2]).max() > E.HALF or q[3] < .5: break
    return X
class Eye(nn.Module):
    def __init__(s, c=(24, 48, 64, 64)):
        super().__init__(); L, i = [], 5
        for o in c: L += [nn.Conv2d(i, o, 4, 2, 1), nn.GroupNorm(8, o), nn.SiLU()]; i = o
        s.c = nn.Sequential(*L); s.o = nn.Sequential(nn.Flatten(), nn.Linear(i * 16, 256), nn.SiLU(), nn.Linear(256, DZ)); g = torch.linspace(-1, 1, 64); s.register_buffer("xy", torch.stack(torch.meshgrid(g, g, indexing="ij"))[None])
    def forward(s, x):
        x = x.permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.autocast("cpu", torch.bfloat16): y = s.c(torch.cat([x, s.xy.expand(len(x), -1, -1, -1)], 1))
        return s.o(y.float())
def reader(): return nn.Sequential(nn.Linear(DZ, 128), nn.SiLU(), nn.Linear(128, 6))       # place (2), height, stands, size (2)
class Fore(nn.Module):
    """Numbers now + push -> numbers after the push, and how far off the place may be (log of mm in each direction)."""
    def __init__(s): super().__init__(); s.i = nn.Sequential(nn.Linear(DZ + 13, H), nn.LayerNorm(H), nn.SiLU()); s.b = nn.ModuleList([nn.Sequential(nn.Linear(H, H), nn.LayerNorm(H), nn.SiLU(), nn.Linear(H, H)) for _ in range(3)]); s.o = nn.Linear(H, DZ + 1 + 3)
    def forward(s, z, u, o):
        rel = (u[:, :2] - o[:, :2] * P_) / .03; c, n = u[:, 2].cos(), u[:, 2].sin(); along, across = -(rel[:, 0] * c + rel[:, 1] * n), -rel[:, 0] * n + rel[:, 1] * c; far = u[:, 4] / P_
        x = s.i(torch.cat([z, torch.stack([rel[:, 0], rel[:, 1], c, n, along, across, torch.log(u[:, 3] / .15), far, far * c, far * n, u[:, 5] / .03, o[:, 0], o[:, 1]], -1)], -1))
        for b in s.b: x = x + b(x)
        y = s.o(x); return z + y[:, :DZ], y[:, DZ], y[:, DZ + 1:]
def target(P, S): return np.concatenate([P[..., :2] / P_, np.clip(P[..., 2:3], -.05, .1) / .05, P[..., 3:4], S], -1).astype(np.float32)
def train(seed, D, n, B=128, tag=""):
    torch.manual_seed(seed); g = np.random.default_rng(seed); e, f, r, k = Eye(), Fore(), reader(), nn.Linear(DZ, 8); t = copy.deepcopy(e); ps = [*e.parameters(), *f.parameters(), *r.parameters(), *k.parameters()]; o = torch.optim.AdamW(ps, 1.5e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + np.cos(np.pi * min(1, i / n))))); I, J, P, Q, U, S = D; sz = S[:, 1:3] / .03; Y0, Y1 = torch.tensor(target(P, sz)), torch.tensor(target(Q, sz)); U = torch.tensor(U.astype(np.float32)); K = torch.tensor(S[:, 0].astype(int)); M = len(I); val = np.arange(M - 2000, M); hub = F.smooth_l1_loss; T0 = time.time()
    dim = lambda x: (x.float() * (1 + .1 * (torch.rand(len(x), 1, 1, 1) - .5))).clamp(0, 255)
    for it in range(n):
        i = g.choice(M - 2000, B, replace=False); i.sort(); a, b = torch.from_numpy(I[i]), torch.from_numpy(J[i]); z = e(dim(torch.cat([a, b]))); z0, z1 = z[:B], z[B:]
        with torch.no_grad(): t1 = t(b)
        o0 = r(z0); q, s, c = f(z0, U[i], o0.detach()); oq = r(q); y0, y1 = Y0[i], Y1[i]; on = (y1[:, 2] > -.5).float(); d2 = ((oq[:, :2] - y1[:, :2]) ** 2).sum(1); s = s.clamp(-5, 2)
        nll = (2 * s + d2 / (2 * torch.exp(2 * s))) * on
        zc = z - z.mean(0); v = F.relu(1 - (zc.var(0) + 1e-4).sqrt()).mean(); cv = zc.T @ zc / (len(z) - 1); cv = (cv - torch.diag(torch.diag(cv))).pow(2).sum() / DZ
        loss = hub(q, t1) + v + .04 * cv + 5 * hub(o0[:, :2], y0[:, :2], beta=.05) + 5 * hub(r(z1)[:, :2], y1[:, :2], beta=.05) + F.mse_loss(o0[:, 2:], y0[:, 2:]) + 5 * (hub(oq[:, :2], y1[:, :2], beta=.05, reduction="none").sum(1) * on).mean() + F.mse_loss(oq[:, 2:], y1[:, 2:]) + .05 * nll.mean() + .3 * F.cross_entropy(k(z0), K[i])
        o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ps, 1.); o.step(); sch.step(); m = .99 + .009 * it / n
        with torch.no_grad():
            for x, y in zip(t.parameters(), e.parameters()): x.lerp_(y, 1 - m)
        if it % 1000 == 999 or it == n - 1:
            with torch.no_grad(): z0 = torch.cat([e(torch.from_numpy(I[val[b:b + 500]])) for b in range(0, 2000, 500)]); o0 = r(z0); q, s, c = f(z0, U[val], o0); oq = r(q); on = Q[val, 2] > -.02; see = 1000 * np.linalg.norm(o0[:, :2].numpy() * P_ - P[val, :2], axis=1); off = 1000 * np.linalg.norm(oq[:, :2].numpy() * P_ - Q[val, :2], axis=1)[on]; say = 1000 * P_ * np.exp(s.numpy())[on] * 1.25
            print(it + 1, f"loss {loss.item():.3f} place now {np.median(see):.1f}/{see.mean():.1f} mm, after the push {np.median(off):.1f}/{off.mean():.1f} mm, says {say.mean():.1f}, agree {np.corrcoef(say, off)[0, 1]:.2f}, {time.time() - T0:.0f}s", flush=True)
    torch.save(dict(eye=e.state_dict(), fore=f.state_dict(), read=r.state_dict()), f"{RUN}/wm{tag}_s{seed}.pt")
def load(seed, tag=""): d = torch.load(f"{RUN}/wm{tag}_s{seed}.pt"); e, f, r = Eye(), Fore(), reader(); e.load_state_dict(d["eye"]); f.load_state_dict(d["fore"]); r.load_state_dict(d["read"]); return e.eval(), f.eval(), r.eval()
if __name__ == "__main__":
    if sys.argv[1] == "data":
        from concurrent.futures import ProcessPoolExecutor as Pool
        with Pool(4) as p: X = [x for y in p.map(record, [(1, i, 40) for i in range(int(sys.argv[2]))], chunksize=4) for x in y]
        for k, n in enumerate("IJPQUS"): np.save(f"{RUN}/d_{n}.npy", np.array([x[k] for x in X], np.uint8 if k < 2 else np.float64))
        print(len(X))
    if sys.argv[1] == "train": train(int(sys.argv[2]), [np.load(f"{RUN}/d_{n}.npy", mmap_mode="r" if n in "IJ" else None) for n in "IJPQUS"], int(sys.argv[3]), tag=sys.argv[4] if len(sys.argv) > 4 else "")
