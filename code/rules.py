"""After n watched jobs in a cell: may the robot work alone there? Each way reads its own record, and learned on practice sites what that record is worth."""
import os, multiprocessing, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier as Trees
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
LOOKS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 60]; M = 100                                 # after how many watched jobs a way may decide; jobs in each cell
lg = lambda x: np.log(np.maximum(x, .3))
over = lambda x, v: np.where(np.isnan(x), np.nan, x > v)                                    # larger than v? For the pushes that were made
def records(D, n, others=None):
    """From the first n jobs of every cell. Each record is an array: robot, site, kind of job, numbers. others: how many watched jobs the other kinds of job at the site have (none given: also n)."""
    if others is not None: F, G = records(D, max(n, 1)), records(D, others); return {k: G[k] if k[-1] == "@" or k == "kind" else F[k] * (n > 0) for k in F}
    C = D["ok"].shape[:3]; cut = lambda k: D[k][:, :, :, :n]; flat = lambda a: a.reshape(*C, -1); mean, most, F = (lambda x: np.nanmean(x, 3)), (lambda x: np.nanmax(x, 3)), {}
    bad = (1 - cut("ok")).sum(3); F["count"] = np.stack([bad, bad > 0, mean(cut("fell"))], -1)                                                                                                                  # the person who watches: how many jobs failed, and how many of them because something fell
    m = cut("miss"); F["miss"] = np.stack([mean(lg(m)), np.std(lg(m), 3), most(lg(m)), mean(m > 12), mean(cut("used")), mean(cut("fell"))], -1)                                             # the robot's camera: how far from the goal, how many pushes it took
    if "true" in D: m = cut("true"); F["ruler"] = np.stack([mean(lg(m)), np.std(lg(m), 3), most(lg(m)), mean(m > 12), mean(m > 16)], -1)                                                       # the person measures how far from the goal
    f = cut("far"); in20 = f < 20; first = np.where(in20.any(4), in20.argmax(4) + 1, 5); F["path"] = np.stack([mean(lg(f[..., 0])), mean(in20[..., 0]), mean(first), mean((first <= 4) & (cut("miss") > 20))], -1)      # the camera after each push: how far after the first push, how many pushes until it was there, whether it was there and then pushed away again
    F["new"] = np.stack([mean(cut("new")), most(cut("new"))], -1)                                                                                                                                # how new the pictures look
    e, z, c, s = flat(cut("err")), flat(cut("err") / cut("sd")), flat(cut("code")), flat(cut("sd")); last = np.take_along_axis(cut("err"), (cut("used") - 1).astype(int)[..., None], 4)[..., 0]; side = np.hypot(mean(flat(cut("ex"))), mean(flat(cut("ey")))); wrong = np.abs(np.take_along_axis(cut("stand"), (cut("used") - 1).astype(int)[..., None], 4)[..., 0] - (1 - cut("fell")))
    F["pred"] = np.stack([mean(lg(e)), np.nanstd(lg(e), 3), most(lg(e)), mean(over(e, 10)), mean(over(e, 20)), mean(lg(10 * z)), mean(over(z, 2)), mean(lg(c)), most(lg(c)), mean(lg(s)), mean(lg(last)), most(lg(last)), mean(last > 12), mean(last > 20), lg(side), mean(wrong), most(wrong), mean(lg(flat(cut("plan"))))], -1)      # the world model: how far off its predictions were, in mm, against its own doubt and in its own numbers, for all pushes and for the last one; whether they were off in one direction; whether it had foreseen falls; how far from the goal it expected the object
    at_end = lambda k: np.take_along_axis(cut(k), (cut("used") - 1).astype(int)[..., None], 4)[..., 0]; said, good = (at_end("plan") < 20) & (at_end("stand") > .5), cut("ok") > 0; F["hit"] = np.stack([mean(said == good), mean(said & ~good), mean(said)], -1)      # the model said "done after this push" or "not done": did it come true?
    q = flat(cut("line")); last = np.take_along_axis(cut("line"), (cut("used") - 1).astype(int)[..., None], 4)[..., 0]; F["line"] = np.stack([mean(lg(q)), np.nanstd(lg(q), 3), most(lg(q)), mean(over(q, 10)), mean(over(q, 20)), mean(lg(last)), most(lg(last)), mean(last > 12), mean(last > 20), lg(np.hypot(mean(flat(cut("lx"))), mean(flat(cut("ly"))))), mean(lg(flat(cut("lplan")))), mean((at_end("lplan") < 20) == good), mean((at_end("lplan") < 20) & ~good), mean(at_end("lplan") < 20)], -1)      # the same for the one-line formula (it has no doubt and foresees no falls)
    F["kind"] = np.broadcast_to(np.eye(C[2]), (*C, C[2]))
    for k in ("count", "miss", "path", "new", "pred", "hit", "line", "ruler"): F[k + "@"] = np.round(np.stack([np.delete(F[k], j, 2).mean(2) for j in range(C[2])], 2).astype(float), 6)                                                                                 # the same record from the other kinds of job at this site
    return F
both = lambda *k: [*k, *(x + "@" for x in k), "kind"]
SEEN, MODEL = ("count", "miss", "path", "new"), ("pred", "hit")
WAYS = {"counting": both("count"), "the simple record": both(*SEEN), "the prediction record": both(*MODEL), "counting and the formula": both("count", "line"), "everything": both(*SEEN, *MODEL), "the simple record and the formula": both(*SEEN, "line"), "the simple record and a ruler": both(*SEEN, "ruler"), "the simple record, the formula and a ruler": both(*SEEN, "line", "ruler"), "everything and a ruler": both(*SEEN, "ruler", *MODEL), "the predictions without the person's yes or no": both("pred"), "the record of a formula": both("line"), "only the kind of job": ["kind"]}
def learn(X, bad, n_later, seed=0):
    """X: one row for each cell. bad: how many of its later jobs failed. Two learners, averaged."""
    w = np.r_[bad, n_later - bad] / n_later; k = w > 0; A, Y = np.r_[X, X][k], np.r_[np.ones(len(X)), np.zeros(len(X))][k]; a = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=500)).fit(A, Y, logisticregression__sample_weight=w[k]); b = Trees(max_iter=300, learning_rate=.05, max_leaf_nodes=10, min_samples_leaf=40, l2_regularization=10., random_state=seed).fit(A, Y, sample_weight=w[k]); lo = lambda p: np.log(p / (1 - p)); return lambda X: 1 / (1 + np.exp(-(.3 * lo(np.clip(a.predict_proba(X)[:, 1], 1e-5, 1 - 1e-5)) + .7 * lo(np.clip(b.predict_proba(X)[:, 1], 1e-5, 1 - 1e-5)))))
def table(F, way): return np.nan_to_num(np.concatenate([F[k] for k in WAYS[way]], -1))
_now = {}
def chances(P, T=None, folds=5, looks=LOOKS, ways=WAYS, others=None):
    """The chance that a later job fails, as each way sees it after each look. P: practice sites. T: test sites (none: every practice site is judged by what was learned on the others). Each robot learns apart."""
    _now.update(P=P, T=T, folds=folds, ways=ways, others=others)
    with multiprocessing.get_context("fork").Pool(int(os.environ.get("JOBS", 4))) as p: parts = p.map(look, looks, chunksize=1)
    return {w: np.array([x[w] for x in parts]) for w in ways}
def look(n):
    """The same after n watched jobs."""
    P, T, folds, others = (_now[k] for k in ("P", "T", "folds", "others")); F = records(P, n, others); G = F if T is None else records(T, n, others); bad = (1 - P["ok"][:, :, :, n:]).sum(3); N = bad.shape[1]; out = {}
    for w in _now["ways"]:
        X, Z = table(F, w), table(G, w); out[w] = np.zeros(G["kind"].shape[:3])
        for r in range(len(X)):
            for f in range(folds if T is None else 1):
                te = np.arange(N) % folds == f if T is None else np.ones(Z.shape[1], bool); tr = ~te if T is None else np.ones(N, bool); g = learn(X[r][tr].reshape(-1, X.shape[-1]), bad[r][tr].ravel(), M - n); out[w][r][te] = g(Z[r][te].reshape(-1, Z.shape[-1])).reshape(te.sum(), -1)
    return out
def let_go(p, K, c, looks=LOOKS):
    """The first look at which the chance of failure is small enough. M: never. K: what one failure costs, in watched jobs."""
    ok = p < c / K; return np.where(ok.any(0), np.array(looks)[ok.argmax(0)], M)
BACK = {10: 5, 30: 2, 100: 1}                                                                 # after so many unwatched failures in a cell the person comes back and watches the rest. Set on practice, for each cost of a failure
def cost(go, ok, K, back=None):
    """What the first 100 jobs of each cell cost: 1 for each watched job, K for each failure nobody watched. back: after so many unwatched failures the person comes back for good (none given: BACK. M: never)."""
    gone = away(go, ok, back or BACK[K]); return (~gone).sum(-1) + K * ((1 - ok) * gone).sum(-1)
def away(go, ok, back):
    """Which jobs nobody watches: those after the person left, until they come back."""
    alone = np.arange(M) >= go[..., None]; bad = (1 - ok) * alone; return alone & (np.cumsum(bad, -1) - bad < back)
def perfect(ok, K):
    """Somebody who knows each cell's failure rate, as far as 99 other jobs of the cell can tell. Only for the table."""
    bad = 1 - ok; rate = (bad.sum(-1, keepdims=True) - bad) / (M - 1); return 100 * np.where(rate < 1 / K, K * bad, 1).mean(-1)
CS = [.1, .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.15, 1.3, 1.5, 1.8, 2.2]
def tune(P, ok, K, looks=LOOKS, back=None): return {w: CS[int(np.argmin([cost(let_go(p, K, c, looks), ok, K, back).mean() for c in CS]))] for w, p in P.items()}
def clean(ok, N):
    """A fixed rule: alone after N good jobs in a row from the start of the watching or later."""
    run = np.zeros(ok.shape[:-1], int); go = np.full(ok.shape[:-1], M)
    for i in range(M): run = np.where(ok[..., i] > 0, run + 1, 0); go = np.where((run >= N) & (go == M), i + 1, go)
    return go
def start(ok, n):
    """A simpler one: alone after n good jobs if not one of the first n failed, else watched for good."""
    return np.where(ok[..., :n].all(-1), n, M)
