"""Real scoops. A tray of ground is a place, a kind of scoop is a task. After n watched scoops: may the arm go on alone here?
real.py practice     on trays 1 to 20, whose results were known before the plan was frozen"""
import os, sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, warnings; warnings.filterwarnings("ignore")
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier as Trees
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
RUN = os.environ["RUN"]; GOOD, KINDS = 10., ["shallow, soft", "shallow, stiff", "deep, soft", "deep, stiff"]; lg = lambda v: np.log1p(np.maximum(v, 0) / 5)
class Guess(nn.Module):
    """The model: depth picture and planned scoop -> how much comes up, and how unsure that is."""
    def __init__(s): super().__init__(); L, i = [], 1; [L.extend([nn.Conv2d(a, b, 4, 2, 1), nn.GroupNorm(8, b), nn.SiLU()]) for a, b in ((1, 24), (24, 48), (48, 64))]; s.c = nn.Sequential(*L, nn.Flatten(), nn.Dropout(.2), nn.Linear(64 * 36, 64), nn.SiLU()); s.o = nn.Sequential(nn.Linear(68, 64), nn.SiLU(), nn.Dropout(.2), nn.Linear(64, 2))
    def forward(s, p, a): return s.o(torch.cat([s.c(p[:, None]), a], 1))
def load():
    D = dict(np.load(f"{RUN}/scoop.npz")); D["kind"] = 2 * (D["depth"] > .0525) + (D["stiff"] > .5); D["p"] = torch.tensor(np.clip(D["pic"], -50, 50) / 20); D["a"] = torch.tensor(np.stack([(D["depth"] - .053) / .015, D["stiff"] * 2 - 1, np.cos(D["yaw"]), np.sin(D["yaw"])], 1).astype(np.float32)); return D
def model(D, use, seed, steps=1200, B=64):
    """Learned from the scoops `use`. What it predicts is log(1 + volume / 5)."""
    torch.manual_seed(seed); g = np.random.default_rng(seed); m = Guess(); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.03); sch = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps); y = torch.tensor(lg(D["volume"]).astype(np.float32))
    for _ in range(steps):
        i = g.choice(use, B); p = D["p"][i]; p = p.flip(1) if g.random() < .5 else p; q = m(p, D["a"][i]); s = q[:, 1].clamp(-3, 3); l = (s + (q[:, 0] - y[i]) ** 2 / (2 * torch.exp(2 * s))).mean(); o.zero_grad(); l.backward(); o.step(); sch.step()
    return m.eval()
def apart(D):
    """Which trays may be used to learn for a tray: all but itself and those with the same materials (side by side or mixed)."""
    M = {t: {str(x).rstrip("s") for x in D["material"][D["tray"] == t][0] if x} for t in np.unique(D["tray"])}; return {t: [u for u in M if M[u] != M[t]] for t in M}
def foretell(a):
    """What a model says about every scoop in tray t. It learned only from trays with other materials or another mix of them."""
    t, trays = a; torch.set_num_threads(1); f = f"{RUN}/scoop_{'all' if len(trays) > 20 else 'old'}_{t}.npy"
    if os.path.exists(f): return np.load(f)
    D = load(); old = [u for u in apart(D)[t] if u in trays]; use = np.flatnonzero(np.isin(D["tray"], old)); i = np.flatnonzero(D["tray"] == t)
    Q = np.array([model(D, use, 100 * int(t) + s)(D["p"][i], D["a"][i]).detach().numpy() for s in range(3)])
    m = Q[..., 0].mean(0); sd = np.sqrt((np.exp(2 * np.clip(Q[..., 1], -3, 3))).mean(0) + Q[..., 0].var(0)); np.save(f, np.stack([m, sd], 1)); return np.stack([m, sd], 1)
def cells(D, P, trays, n, orders=20):
    """For each tray, order, kind: what the records say after the first n scoops, and how the later ones went."""
    F, Y, N = {k: [] for k in ("count", "ruler", "pred", "today")}, [], []; y = lg(D["volume"]); ok = D["volume"] >= GOOD
    for t in trays:
        i = np.flatnonzero(D["tray"] == t); m, s = P[t][:, 0], P[t][:, 1]; z = (lg(GOOD) - m) / s; fine = 1 / (1 + np.exp(1.7 * z)); g = np.random.default_rng([7, int(t), n])
        for _ in range(orders):
            row = {k: [] for k in F}; yy, nn_ = [], []
            for k in range(4):
                j = np.flatnonzero(D["kind"][i] == k); j = j[g.permutation(len(j))]; a, b = j[:n], j[n:]; v, e = y[i][a], y[i][a] - m[a]; row["count"].append([(~ok[i][a]).sum(), (~ok[i][a]).any()]); row["ruler"].append([v.mean(), v.std(), v.min()]); row["pred"].append([np.abs(e).mean(), e.mean(), np.abs(e).max(), (np.abs(e) < .7).mean(), np.abs(e / s[a]).mean(), m[a].mean(), fine[a].mean(), ((fine[a] > .5) == ok[i][a]).mean()]); row["today"].append([m[b].mean(), fine[b].mean()]); yy.append((~ok[i][b]).sum()); nn_.append(len(b))
            for k in F: F[k].append(row[k])
            Y.append(yy); N.append(nn_)
    F = {k: np.array(v, float) for k, v in F.items()}; F.update({k + "@": (F[k].sum(1, keepdims=True) - F[k]) / 3 for k in ("count", "ruler", "pred")}); F["kind"] = np.broadcast_to(np.eye(4), (len(Y), 4, 4)); return F, np.array(Y), np.array(N), np.repeat(trays, orders)
WAYS = {"counting": ["count", "count@", "kind"], "the simple record": ["count", "ruler", "count@", "ruler@", "kind"], "the prediction record": ["pred", "pred@", "kind"], "everything": ["count", "ruler", "pred", "count@", "ruler@", "pred@", "kind"], "everything and today's forecast": ["count", "ruler", "pred", "today", "count@", "ruler@", "pred@", "kind"], "only the kind of scoop": ["kind"]}
def chances(D, P, trays, n):
    """Each way learns what its record is worth from the other trays."""
    F, Y, N, T = cells(D, P, trays, n); far = apart(D); out = {w: np.zeros(Y.shape) for w in WAYS}
    for w, v in WAYS.items():
        X = np.concatenate([F[k] for k in v], -1)
        for t in trays:
            tr = np.isin(T, far[t]); te = T == t; A = X[tr].reshape(-1, X.shape[-1]); b, n_ = Y[tr].ravel(), N[tr].ravel(); q = np.r_[b / n_, 1 - b / n_]; k = q > 0; AA, yy = np.r_[A, A][k], np.r_[np.ones(len(A)), np.zeros(len(A))][k]; out[w][te] = make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=500)).fit(AA, yy, logisticregression__sample_weight=q[k]).predict_proba(X[te].reshape(-1, X.shape[-1]))[:, 1].reshape(-1, 4)
    return out, Y, N, T
def study(trays, Ks=(3, 5, 10), old=None):
    """trays: the ones that are judged. old: all trays that a model or a way may learn from, but never from the tray in question or one with the same materials."""
    from concurrent.futures import ProcessPoolExecutor as Pool
    old = old or trays; D = load(); D = {k: v[np.isin(D["tray"], old)] for k, v in D.items()}
    with Pool(4) as p: P = dict(zip(old, p.map(foretell, [(t, old) for t in old])))
    D_ = np.isin(D["tray"], trays); y = lg(D["volume"][D_]); good = D["volume"][D_] >= GOOD; m = np.concatenate([P[t][:, 0] for t in trays]); R = {"the model": {"agrees with what came up, r": float(np.corrcoef(m, y)[0, 1]), "right about good or not": float(((m > lg(GOOD)) == good).mean()), "always saying the more common": float(max(good.mean(), 1 - good.mean()))}}; print(R["the model"]); g = np.random.default_rng(0); W = g.multinomial(len(trays), np.full(len(trays), 1 / len(trays)), 10000) / len(trays)
    for n in (3, 5, 10):
        p, Y, N, T = chances(D, P, old, n); fr = Y / N
        for K in Ks:
            c = {"always watch": np.ones(Y.shape), "never watch": K * fr, **{w: np.where(x < 1 / K, K * fr, 1) for w, x in p.items()}}; c = {w: np.array([v[T == t].mean() for t in trays]) for w, v in c.items()}; R[f"n={n}, K={K}"] = {w: {"cost": [v.mean(), *np.percentile(W @ v, [2.5, 97.5])], **{f"against {u}": [(v - c[u]).mean(), *np.percentile(W @ (v - c[u]), [2.5, 97.5])] for u in ("counting", "the simple record")}} for w, v in c.items()}
    return R
def show(R):
    for k, v in R.items():
        if k[0] == "n": print(k); [print(f"   {w:34s} {x['cost'][0]:.3f} | " + " | ".join("{} {:+.3f} [{:+.3f}, {:+.3f}]".format(u, *x[u]) for u in x if u != "cost")) for w, x in v.items()]
if __name__ == "__main__":
    import round as R_
    if sys.argv[1] == "practice": R = study(list(range(1, 21))); show(R); json.dump(R, open(f"{R_.OUT}/practice/real.json", "w"), indent=1)
    if sys.argv[1] == "test":
        R_.guard("real", ("scoops", R_.sha(f"{RUN}/scoop.npz"))); R = study(list(range(21, 68)), old=list(range(1, 68))); show(R); json.dump(R, open(f"{R_.OUT}/real.json", "w"), indent=1)
