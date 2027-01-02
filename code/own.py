"""A robot program that never uses the world model. It learned from the same old recordings: which push brought the object from here to there? It has its own eye."""
import sys, os, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, sim as E
from model import Eye, RUN, P_, DZ
class Own(nn.Module):
    def __init__(s): super().__init__(); s.e = Eye(); s.at = nn.Sequential(nn.Linear(DZ, 64), nn.SiLU(), nn.Linear(64, 3)); s.a = nn.Sequential(nn.Linear(DZ + 7, 256), nn.LayerNorm(256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 5))
    def forward(s, I, goal):
        z = s.e(I); o = s.at(z); d = goal / P_ - o[:, :2].detach(); L = d.norm(dim=1, keepdim=True) + 1e-4; return o, s.a(torch.cat([z, goal / P_, d, L, d / L], 1))
def asked(at, R, goal, u):
    """A push, written from the object's point of view: angle against the straight way, side, speed, how far."""
    d = goal - at; L = np.linalg.norm(d, axis=1); a = np.arctan2(d[:, 1], d[:, 0]); da = u[:, 2] - a; rel = u[:, :2] - at; side = -rel[:, 0] * np.sin(u[:, 2]) + rel[:, 1] * np.cos(u[:, 2]); return np.stack([np.sin(da), np.cos(da), side / R, np.log(u[:, 3] / .15), (u[:, 4] - .02 - L) / .03], 1)
def decide(m, I, goal, tower):
    with torch.no_grad(): o, a = m(torch.from_numpy(I[None]), torch.tensor(goal[None], dtype=torch.float32))
    o, a = o[0].numpy(), a[0].numpy(); at, R = o[:2] * P_, float(np.clip(o[2] * .03, .010, .055)); d = goal - at; L = np.linalg.norm(d); ang = np.arctan2(d[1], d[0]) + np.arctan2(a[0], a[1]); w = np.array([np.cos(ang), np.sin(ang)]); n = np.array([-w[1], w[0]]); return at, np.array([*(at - w * (R + .026) + n * np.clip(a[2], -1, 1) * R), ang, float(np.clip(.15 * np.exp(a[3]), .07, .4)), float(np.clip(L + .02 + .03 * a[4], .01, .27)), .03 if tower else 0.])
def train(seed, n, B=128):
    I, P, Q, U, S = [np.load(f"{RUN}/d_{k}.npy", mmap_mode="r" if k == "I" else None) for k in "IPQUS"]; R = S[:, 3]; move = np.linalg.norm(Q[:, :2] - P[:, :2], axis=1); Y = asked(P[:, :2], R, Q[:, :2], U); use = np.flatnonzero((move > .01) & (Q[:, 2] > -.02) & (Q[:, 3] > .8) & (Y[:, 1] > .3) & (np.abs(Y[:, 4]) < 3)); torch.manual_seed(seed); g = np.random.default_rng(seed); m = Own(); o = torch.optim.AdamW(m.parameters(), 1.5e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.LambdaLR(o, lambda i: min(1, (i + 1) / 200) * (.02 + .98 * .5 * (1 + np.cos(np.pi * min(1, i / n))))); val, tr = use[-2000:], use[:-2000]; T0 = time.time(); ty = torch.tensor(Y.astype(np.float32)); tp = torch.tensor(np.c_[P[:, :2] / P_, R / .03].astype(np.float32)); tq = torch.tensor(Q[:, :2].astype(np.float32)); print(len(use), "usable", flush=True)
    for it in range(n):
        i = np.sort(g.choice(tr, B)); x = torch.from_numpy(np.array(I[i])); x = (x.float() * (1 + .1 * (torch.rand(B, 1, 1, 1) - .5))).clamp(0, 255); a, b = m(x, tq[i]); l = 5 * F.smooth_l1_loss(a[:, :2], tp[i, :2], beta=.05) + F.mse_loss(a[:, 2], tp[i, 2]) + F.smooth_l1_loss(b, ty[i], beta=.3)
        o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sch.step()
        if it % 1000 == 999:
            with torch.no_grad(): a, b = m(torch.from_numpy(np.array(I[val])), tq[val])
            print(it + 1, f"place {1000 * P_ * (a[:, :2] - tp[val, :2]).norm(dim=1).median():.1f} mm, push", (b - ty[val]).abs().mean(0).numpy().round(2), "guess", (ty[val] - ty[val].mean(0)).abs().mean(0).numpy().round(2), f"{time.time() - T0:.0f}s", flush=True)
    torch.save(m.state_dict(), f"{RUN}/own_s{seed}.pt")
def load(seed):
    """Also gives the old pictures' middle and spread in the program's eye, to say how new a picture looks."""
    m = Own(); m.load_state_dict(torch.load(f"{RUN}/own_s{seed}.pt")); q = np.load(f"{RUN}/own_s{seed}_old.npz"); m.mid, m.inv = q["mid"], q["inv"]; return m.eval()
def new(m, I):
    """1: as new as an old picture usually is."""
    with torch.no_grad(): d = m.e(torch.from_numpy(I[None]))[0].numpy() - m.mid
    return float(np.sqrt(d @ m.inv @ d / DZ))
def old(seed):
    m = Own(); m.load_state_dict(torch.load(f"{RUN}/own_s{seed}.pt")); I = np.load(f"{RUN}/d_I.npy", mmap_mode="r")
    with torch.no_grad(): z = torch.cat([m.eval().e(torch.from_numpy(np.array(I[i:i + 500]))) for i in range(0, 20000, 500)]).numpy()
    c = np.cov(z.T); np.savez(f"{RUN}/own_s{seed}_old.npz", mid=z.mean(0), inv=np.linalg.inv(c + .01 * np.trace(c) / DZ * np.eye(DZ)))
if __name__ == "__main__": train(int(sys.argv[1]), int(sys.argv[2])); old(int(sys.argv[1]))
