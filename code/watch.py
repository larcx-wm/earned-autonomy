"""One night a site changes. Nobody watches any more. Which record notices first, at the same number of false alarms?"""
import numpy as np, sim as E
from rules import lg
from sklearn.linear_model import LogisticRegression
BASE, SINCE, M = 30, 50, 90                # jobs of each cell that tell what is normal there, job number of the change, jobs of each cell
def signals(D):
    """For each job, what the robot can see without a person, the same things as in round 1. Most of it against what was normal in this cell."""
    z = lambda v: np.clip((v - v[..., :BASE].mean(-1, keepdims=True)) / (v[..., :BASE].std(-1, keepdims=True) + .15), -3, 6); last = lambda k: np.take_along_axis(D[k], (D["used"] - 1).astype(int)[..., None], 4)[..., 0]; seen = (D["miss"] <= 20) & (D["fell"] == 0); mean, most = (lambda k: np.nanmean(lg(D[k]), -1)), (lambda k: np.nanmax(lg(D[k]), -1))
    in20 = D["far"] < 20; first = np.where(in20.any(4), in20.argmax(4) + 1, 5); side = lambda k: np.nanmean(D[k], -1); off = lambda *ks: z(lg(np.hypot(*(side(k) - side(k)[..., :BASE].mean(-1, keepdims=True) for k in ks))))
    return {"self": np.stack([(~seen).astype(float)], -1),
            "ruler": np.stack([(~seen).astype(float), z(lg(D["miss"])), z(D["used"]), np.clip(z(D["new"]), -3, 6), z(lg(D["far"][..., 0])), z(in20[..., 0].astype(float)), z(first.astype(float)), ((first <= 4) & (D["miss"] > 20)).astype(float)], -1),
            "line": np.stack([z(mean("line")), z(most("line")), z(lg(last("line"))), off("lx", "ly"), ((last("lplan") < 20) == seen).astype(float)], -1),
            "pred": np.stack([z(mean("err")), z(most("err")), z(mean("code")), z(np.nanmean(lg(D["err"] / D["sd"] * 10), -1)), z(lg(last("err"))), off("ex", "ey"), np.abs(last("stand") - (1 - D["fell"])), (((last("plan") < 20) & (last("stand") > .5)) == seen).astype(float)], -1)}
SETS = {"does the robot see the object at the goal?": ["self"], "the simple record": ["ruler"], "the prediction record": ["pred"], "everything": ["ruler", "pred"], "the simple record and the formula": ["ruler", "line"]}
def streams(D, tag):
    """Each robot at each site: the jobs of all cells where it may work alone (at least 27 of the first 30 jobs good), in random order. First those before the change, then those after it."""
    ok = D["ok"]; may = ok[..., :BASE].sum(-1) >= .9 * BASE; out = []
    for r in range(ok.shape[0]):
        for S in range(ok.shape[1]):
            js = np.flatnonzero(may[r, S])
            if not len(js): continue
            g = np.random.default_rng([tag, S, r, 5]); a = [(j, i) for j in js for i in range(BASE, SINCE)]; b = [(j, i) for j in js for i in range(SINCE, M)]; a, b = [a[k] for k in g.permutation(len(a))], [b[k] for k in g.permutation(len(b))]; o = np.array(a + b); before = ok[r, S, js, :SINCE].mean(); after = ok[r, S, js, SINCE:].mean(); out.append(dict(robot=r, site=S, change=S // 12 % len(E.CHANGES), jobs=o, cut=len(a), bad=1 - ok[r, S][o[:, 0], o[:, 1]], drop=before - after))
    return out
def scores(D, st, model=None):
    """One number for each job: how much it looks like a job after a harmful change. model: learned on practice."""
    G = signals(D); X = {k: np.concatenate([G[x] for x in v], -1) for k, v in SETS.items()}; take = lambda x, s: x[s["robot"], s["site"]][s["jobs"][:, 0], s["jobs"][:, 1]]
    if model is None:
        model = {}
        for k, x in X.items(): A = np.concatenate([take(x, s)[:s["cut"]] for s in st]); B = np.concatenate([take(x, s)[s["cut"]:] for s in st if s["drop"] >= .1]); model[k] = LogisticRegression(C=.1, class_weight="balanced").fit(np.r_[A, B], np.r_[np.zeros(len(A)), np.ones(len(B))])
    return [{k: model[k].decision_function(take(x, s)) for k, x in X.items()} for s in st], model
def alarm(s, k, h):
    """Adds up how strange the jobs look, minus k each time, never below zero. The first job at which the sum passes h (length: never)."""
    c = 0.
    for i, x in enumerate(s):
        c = max(0., c + x - k)
        if c > h: return i
    return len(s)
def quiet(st, sc, name): return [(x[name][:s["cut"]] if s["change"] else x[name]) for s, x in zip(st, sc)]                   # the jobs without a change
def rate(calm, k, h): t = [alarm(c, k, h) for c in calm]; return sum(a < len(c) for a, c in zip(t, calm)) / sum(min(a + 1, len(c)) for a, c in zip(t, calm))
def height(calm, k, every=500):
    """The lowest h with at most one false alarm in `every` quiet jobs."""
    lo, hi = 0., 400.
    for _ in range(18): h = (lo + hi) / 2; lo, hi = (h, hi) if rate(calm, k, h) > 1 / every else (lo, h)
    return hi
def tune(st, sc):
    """For each record: the k with the fewest unwatched failures after harmful changes, and its h."""
    best = {}
    for name in sc[0]:
        b = (1e9, 0, 0); calm = quiet(st, sc, name)
        for k in np.arange(-1., 3.1, .25): h = height(calm, k); m = np.mean([missed(s, x[name], k, h) for s, x in zip(st, sc) if s["drop"] >= .1 and s["change"]]); b = min(b, (m, k, h))
        best[name] = b[1:]
    return best
def missed(s, x, k, h): a = alarm(x[s["cut"]:], k, h); return s["bad"][s["cut"]:][:a + 1].sum()
