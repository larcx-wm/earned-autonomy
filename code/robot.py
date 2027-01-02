"""Two robots that do the same jobs. Both look, push, and look again, up to four times.
plan   imagines 96 pushes with the world model and does the best one
own    follows its own program, which never uses the world model. The world model only watches and says before each push what will happen"""
import os, sys, numpy as np, torch, sim as E, own as O; from model import *
ROBOTS = ["plan", "own"]; K = 96; _m = {}
def options(r, o, goal, tower, n=K):
    """Pushes to choose from: around the straight way to the goal, and some around the side."""
    at = o[:2]; R = float(np.clip(max(o[4], o[5]) * .03, .010, .055)) * 1.05; d = goal - at; L = np.linalg.norm(d); a = np.arctan2(d[1], d[0]) + np.where(r.random(n) < .7, .22 * r.normal(size=n), r.uniform(-1.6, 1.6, n)); side = .45 * R * np.clip(r.normal(size=n), -2, 2); v = np.exp(r.uniform(np.log(.07), np.log(.35), n)); far = np.clip(L * r.uniform(.35, 1.3, n), .012, .25) + .02; w = np.stack([np.cos(a), np.sin(a)], 1); m = np.stack([-w[:, 1], w[:, 0]], 1); return np.column_stack([at - w * (R + .026) + m * side[:, None], a, v, far, np.full(n, .03 if tower else 0.)])
def work(key, site, prod, j, seed, who):
    """One job. Returns for each push: where the model said the object would end, how unsure it was, whether it would stand, what it read from the next picture, how far the next picture's numbers were from the imagined ones, where the object really was (for the person who watches, the robot never sees it), and where a one-line formula had said it would end: the object moves as far as the paddle pushes it."""
    if seed not in _m: _m[seed] = load(seed), O.load(seed)
    (e, f, rd), mine = _m[seed]; r = np.random.default_rng(key); T = E.Table(E.new_job(r, j, site, prod), r); goal = T.job["goal"]; X = []
    with torch.no_grad():
        I = T.look(); z = e(torch.from_numpy(I[None])); read = lambda z: (lambda o: np.r_[o[:2] * P_, o[2:]])(rd(z)[0].numpy()); o = read(z); new = O.new(mine, I)
        for k in range(E.PUSHES):
            at = o[:2]
            if who == "own": at, u1 = O.decide(mine, I, goal, j == 3)
            if k and np.linalg.norm(at - goal) < .008: break
            U = u1[None] if who == "own" else options(r, o, goal, j == 3); u = torch.tensor(U, dtype=torch.float32); q, s, c = f(z.expand(len(U), -1), u, rd(z).expand(len(U), -1)); y = rd(q).numpy(); sd = np.exp(s.numpy()) * P_; score = np.sqrt(((y[:, :2] * P_ - goal) ** 2).sum(1) + 2 * sd ** 2) + .05 * np.clip(.9 - y[:, 3], 0, 1) + .1 * np.clip(-y[:, 2] * .05, 0, 1); i = int(np.argmin(score)); line = at + np.array([np.cos(U[i, 2]), np.sin(U[i, 2])]) * max(0., U[i, 4] - .02); real = T.push(U[i]); I = T.look(); z = e(torch.from_numpy(I[None])); o = read(z); X.append([*(y[i, :2] * P_), sd[i], y[i, 3], *o[:4], float((z - q[i:i + 1]).pow(2).mean()), *real[:4], *line])
            if real[2] < -.02 or real[3] < .5: break
    return np.array(X), goal, E.good(real, goal), new
def keep(X, goal, ok, new):
    """What the records are made from. Everything but ok, fell and true is what the robot saw with its own camera. fell: something really fell or toppled (the robot is told, and stops). miss: how far from the goal the object was at the end, mm. For each push: how far (and in which direction) the object was from where the model had said, how unsure the model was, how far the picture's numbers were from the imagined ones, whether the model had said that the object would stand, how far from the goal it had said the object would end, and how far the object was from where the formula had said. true: how far from the goal the object really was at the end, if the person measures it. far: how far from the goal the camera saw the object after each push. lx, ly: in which direction the object was off from where the formula had said. lplan: how far from the goal the formula had said the object would end."""
    pad = lambda v: np.r_[v, np.full(E.PUSHES - len(v), np.nan)]; d, l = 1000 * (X[:, 4:6] - X[:, :2]), 1000 * (X[:, 4:6] - X[:, 13:15]); return np.r_[ok, len(X), 1000 * np.linalg.norm(X[-1, 4:6] - goal), X[-1, 11] < -.02 or X[-1, 12] < .5, new, pad(np.linalg.norm(d, axis=1)), pad(1000 * X[:, 2]), pad(100 * X[:, 8]), pad(d[:, 0]), pad(d[:, 1]), pad(X[:, 3]), pad(1000 * np.linalg.norm(X[:, :2] - goal, axis=1)), pad(np.linalg.norm(l, axis=1)), 1000 * np.linalg.norm(X[-1, 9:11] - goal), pad(1000 * np.linalg.norm(X[:, 4:6] - goal, axis=1)), pad(l[:, 0]), pad(l[:, 1]), pad(1000 * np.linalg.norm(X[:, 13:15] - goal, axis=1))].astype(np.float32)
def site_of(tag, S):
    """A quarter of the sites is like the old ones, a quarter only looks more different, a quarter only acts more different, and a quarter does both."""
    r = np.random.default_rng([tag, S, 10 ** 6]); look, act = ((1., 1.), (2.5, 1.), (1., 2.5), (2.5, 2.5))[S // 3 % 4]; site = E.new_site(r, look, act); return site, [E.new_product(r, j, act) for j in range(E.NJ)], S % 3 + 1
def visit(a):
    """All jobs of one site, by both robots. change: from job number `since` on, the site is a different one."""
    tag, S, M, since = a; f = f"{os.environ['RUN']}/{tag}_{S}.npy"
    if os.path.exists(f): return
    torch.set_num_threads(1); site, prods, seed = site_of(tag, S); after = E.change(np.random.default_rng([tag, S, 10 ** 6 + 1]), site, prods, S // 12 % len(E.CHANGES)) if since else None; X = np.array([[[keep(*work([tag, S, j, i], *((site, prods[j]) if not since or i < since else (after[0], after[1][j])), j, seed, who)) for i in range(M)] for j in range(E.NJ)] for who in ROBOTS]); np.save(f + ".part.npy", X); os.replace(f + ".part.npy", f)
def make(tag, N, M, since=0):
    """tag: the number that all random numbers of a set start from."""
    from concurrent.futures import ProcessPoolExecutor as Pool
    with Pool(int(os.environ.get("JOBS", 4))) as p: [print(tag, i, flush=True) for i, _ in enumerate(p.map(visit, [(tag, S, M, since) for S in range(N)])) if i % 20 == 19]
def read(tag, N): return unpack(np.array([np.load(f"{os.environ['RUN']}/{tag}_{S}.npy") for S in range(N)]))
def unpack(X):
    """robot, site, kind of job, job number (and push)"""
    X = np.moveaxis(X, 1, 0); return {**{k: X[..., i] for i, k in enumerate(("ok", "used", "miss", "fell", "new"))}, **{k: X[..., 5 + 4 * i:9 + 4 * i] for i, k in enumerate(("err", "sd", "code", "ex", "ey", "stand", "plan", "line"))}, "true": X[..., 37], "far": X[..., 38:42], "lx": X[..., 42:46], "ly": X[..., 46:50], "lplan": X[..., 50:54]}
if __name__ == "__main__": make(*map(int, sys.argv[1:]))
