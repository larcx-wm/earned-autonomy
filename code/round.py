"""round.py make <set>      the robots do all the jobs of a set (P, PC: practice, 1: round 1 and 2a, 2: round 2b)
round.py practice        what practice says about round 1 and 2a      round.py practice2   about round 2b
round.py open <set>      once, after the freeze and when the set is complete
round.py verdict         the plan's rule"""
import os, sys, glob, json, hashlib, subprocess, time, numpy as np, robot, rules as Q, watch as W, sim as E
RUN, HERE = os.environ["RUN"], os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "..", "results")
SET = {"P": (11, 180, Q.M, 0), "PC": (12, 168, W.M, W.SINCE), "1": (21, 480, Q.M, 0), "2": (22, 336, W.M, W.SINCE)}              # first random number, sites, jobs in each cell, change at
KS, MAIN, IDEA, BEST, WORTH = (10, 30, 100), 30, "the prediction record", "the simple record", .5; START = {"all": (None, Q.LOOKS), "new": (40, [0, *Q.LOOKS])}


# ---------- round 1 and 2a ----------
def boot(x, n=10000, seed=0): w = np.random.default_rng(seed).multinomial(len(x), np.full(len(x), 1 / len(x)), n) / len(x); return w @ x                        # x: one row for each site. Draws the sites again
iv = lambda m, b: [float(m), *map(float, np.percentile(b, [2.5, 97.5]))]
def fixed(ok, P_ok, K, back=None):
    """The ways that learn nothing but one number."""
    Ns = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 60]; N = Ns[int(np.argmin([Q.cost(Q.clean(P_ok, n), P_ok, K, back).mean() for n in Ns]))]; S = Ns[int(np.argmin([Q.cost(Q.start(P_ok, n), P_ok, K, back).mean() for n in Ns]))]; return {"always watch": np.full(ok.shape[:3], Q.M), "never watch": np.zeros(ok.shape[:3], int), "good jobs in a row": Q.clean(ok, N), "20 good jobs in a row": Q.clean(ok, 20), "a clean start": Q.start(ok, S)}, [N, S]
def judge(ok, go, K, cut=slice(None), kinds=slice(None), back=None):
    """ok: robot, site, kind, job. go: for each way, when it lets go. Waste: what a way costs more than somebody who knows each cell."""
    ok, go = ok[cut][:, :, kinds], {w: g[cut][:, :, kinds] for w, g in go.items()}; c = {w: Q.cost(g, ok, K, back).mean((0, 2)) for w, g in go.items()}; X = np.column_stack([Q.perfect(ok, K).mean((0, 2)), *c.values()]); B, m, k = boot(X), X.mean(0), {w: i + 1 for i, w in enumerate(c)}; waste = lambda w, Z: Z[..., k[w]] - Z[..., 0]; R = {"perfect knowledge": float(m[0])}
    for w, g in go.items():
        gone = Q.away(g, ok, back or Q.BACK[K]); R[w] = {"cost": iv(m[k[w]], B[:, k[w]]), "waste": iv(waste(w, m), waste(w, B)), "cells let alone, %": float(100 * (g < Q.M).mean()), "watched jobs until the robot is let alone": float(g.mean()), "watched jobs, with those after the person came back": float((~gone).sum(-1).mean()), "failures in 100 jobs that nobody watched": float(100 * ((1 - ok) * gone).sum() / max(1, gone.sum())), **{f"jobs against {v}": iv(m[k[w]] - m[k[v]], B[:, k[w]] - B[:, k[v]]) for v in go if v != w and v in ("counting", "counting and the formula", BEST, IDEA, "the simple record and the formula", "the simple record, the formula and a ruler")}}
    return R
def answers(D, p, P, pP, looks):
    """All scores. D, p: the sites that are judged, and the chances each way sees. P, pP: practice, where each way's one threshold is set."""
    R = {}; n = np.arange(D["ok"].shape[1])
    for K in KS:
        c = Q.tune(pP, P["ok"], K, looks); f, N = fixed(D["ok"], P["ok"], K); go = {**f, **{w: Q.let_go(x, K, c[w], looks) for w, x in p.items()}}; R[f"K={K}"] = {"both robots": judge(D["ok"], go, K), "threshold": c, "good jobs in a row": N}
        cb = Q.tune(pP, P["ok"], K, looks, Q.M); R[f"K={K}, permission for good"] = {"both robots": judge(D["ok"], {**fixed(D["ok"], P["ok"], K, Q.M)[0], **{w: Q.let_go(x, K, cb[w], looks) for w, x in p.items()}}, K, back=Q.M), "threshold": cb, "good jobs in a row": fixed(D["ok"], P["ok"], K, Q.M)[1]}
        if K == MAIN: R[f"K={K}"].update({**{f"robot {who}": judge(D["ok"], go, K, slice(i, i + 1)) for i, who in enumerate(robot.ROBOTS)}, **{f"world model {s + 1}": judge(D["ok"], go, K, (slice(None), n % 3 == s)) for s in range(3)}, **{g: judge(D["ok"], go, K, (slice(None), n // 3 % 4 == i)) for i, g in enumerate(("sites like the old ones", "sites that look different", "sites that act different", "sites that do both"))}, **{f"without {k}": judge(D["ok"], go, K, kinds=[j for j in range(E.NJ) if j != i]) for i, k in enumerate(E.JOBS)}})
    return R
def show(R, K, part="both robots"):
    print(f"\nK = {K}, {part}, perfect {R[f'K={K}'][part]['perfect knowledge']:.1f}, row of {R[f'K={K}']['good jobs in a row']}")
    for w, x in R[f"K={K}"][part].items():
        if w != "perfect knowledge": print(f"{w:34s} cost {x['cost'][0]:5.1f} waste {x['waste'][0]:5.1f} alone {x['cells let alone, %']:.0f}%, watched {x['watched jobs, with those after the person came back']:.0f}, fails {x['failures in 100 jobs that nobody watched']:.2f} |", " | ".join("{} {:+.2f} [{:+.2f}, {:+.2f}]".format(v[13:], *x[v]) for v in x if v.startswith("jobs against")), R[f"K={K}"]["threshold"].get(w, ""), flush=True)


# ---------- round 2b ----------
def noticed(D, tag, model=None, kh=None):
    """Unwatched failures between the change and the alarm, for each record."""
    st = W.streams(D, tag); sc, model = W.scores(D, st, model); kh = kh or W.tune(st, sc); names = list(W.SETS); n = D["ok"].shape[1]; bad = [s for s in range(len(st)) if st[s]["drop"] >= .1 and st[s]["change"]]; R = {"robots at sites": len(st), "harmful changes": len(bad), "k and h": {w: list(map(float, v)) for w, v in kh.items()}}
    level = {w: (kh[w][0], W.height(W.quiet(st, sc, w), kh[w][0])) for w in names}                                                          # the same k, with the h that gives every record the same false alarms on these very sites
    def table(kh):
        X = np.zeros((n, 1 + len(names)))
        for i in bad: X[st[i]["site"], 0] += 1; X[st[i]["site"], 1:] += [W.missed(st[i], sc[i][w], *kh[w]) for w in names]
        B, m = boot(X), X.mean(0); f = lambda Z, i: Z[..., i + 1] / Z[..., 0]; return {w: {"unwatched failures until the alarm": iv(f(m, i), f(B, i)), **{f"against {names[u]}, %": iv(100 * (f(m, i) / f(m, u) - 1), 100 * (f(B, i) / f(B, u) - 1)) for u in range(len(names)) if u != i}} for i, w in enumerate(names)}
    R.update(table(kh)); R["at the same false alarms on these sites"] = table(level)
    for w in names:
        late = [W.alarm(sc[j][w][st[j]["cut"]:], *kh[w]) for j in bad]; end = lambda j: len(st[j]["bad"]) - st[j]["cut"]; R[w].update({"jobs until the alarm, middle": float(np.median(late)), "never noticed, %": float(100 * np.mean([l >= end(j) for l, j in zip(late, bad)])), "false alarms in 1,000 quiet jobs": 1000 * W.rate(W.quiet(st, sc, w), *kh[w]),
            "by change": {c: [float(np.mean([W.missed(st[j], sc[j][w], *kh[w]) for j in js])), len(js)] for q, c in enumerate(E.CHANGES) if (js := [j for j in bad if st[j]["change"] == q])}, "alarms after a harmless change, %": {c: [float(100 * np.mean([W.alarm(sc[j][w][st[j]["cut"]:], *kh[w]) < end(j) for j in js])), len(js)] for q, c in enumerate(E.CHANGES) if (js := [j for j, s in enumerate(st) if s["change"] == q and s["drop"] < .03])}})
    R["never call, unwatched failures"] = float(np.mean([st[j]["bad"][st[j]["cut"]:].sum() for j in bad])); return R, model, kh


# ---------- opening once ----------
mark = lambda: sha(*files("P"), os.path.join(HERE, "rules.py"), os.path.join(HERE, "robot.py"))
sha = lambda *fs: hashlib.sha256(b"".join(open(f, "rb").read() for f in fs)).hexdigest()[:16]
git = lambda *a: subprocess.run(["git", *a], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
files = lambda q: [f"{RUN}/{SET[q][0]}_{S}.npy" for S in range(SET[q][1])]
def guard(q, *more):
    """Only once, only with the frozen plan and committed code, and only when everything is there."""
    if "\nFrozen: 20" not in open(os.path.join(HERE, "..", "PLAN.md")).read() or git("status", "--porcelain", "--", ".", "../PLAN.md"): sys.exit("the plan isn't frozen, or something isn't committed")
    f = f"{OUT}/opened_{q}.txt"
    now = ", ".join(f"{k} {v}" for k, v in (*more, ("all code", sha(*sorted(glob.glob(f"{HERE}/*.py")))))); done = f"{OUT}/{ {'1': 'round1', '2': 'round2b', 'real': 'real'}[q] }.json"
    if os.path.exists(f):
        if os.path.exists(done) or now not in open(f).read(): sys.exit(f"{q} was opened before")
        return                                                                                # the run died before it wrote a result: the same files and the same code may run again
    open(f, "w").write(f"{time.strftime('%d %B %Y, %H:%M UTC', time.gmtime())}, code {git('rev-parse', '--short', 'HEAD')}, " + now + "\n"); git("add", f); git("commit", "-q", "-m", f"Open '{q}', once", "-m", os.environ.get("COMMIT_FOOTER", ""), "--", f)
def load(q): return robot.read(SET[q][0], SET[q][1])
def put_raw(D, name):
    """Every job, for the repo: one file for each robot, rounded to three or four digits. err and line are left out, because they follow from ex, ey and lx, ly."""
    for r, who in enumerate(robot.ROBOTS): np.savez_compressed(f"{OUT}/{name}_raw_{who}.npz", **{k: v[r].astype(np.uint8 if k in ("ok", "used", "fell") else np.float16) for k, v in D.items() if k not in ("err", "line")})
def get_raw(name):
    """The jobs as they are in the repo, for anybody who wants to check the scores without the simulation."""
    A = [np.load(f"{OUT}/{name}_raw_{who}.npz") for who in robot.ROBOTS]; D = {k: np.stack([a[k] for a in A]).astype(np.float32) for k in A[0].files}; return {**D, "err": np.hypot(D["ex"], D["ey"]), "line": np.hypot(D["lx"], D["ly"])}


def rule(R, K, part="both robots"):
    """The plan's rule for one case. R: round 1 or 2a. Differences in watched jobs for 100 jobs, minus is good."""
    less = lambda x: x[2] < 0; X = lambda way, against: R[K][part][way][f"jobs against {against}"]; q, f, g, a, b = X("everything", BEST), X("everything", "the simple record and the formula"), X("everything and a ruler", "the simple record, the formula and a ruler"), X(IDEA, "counting"), X(IDEA, "counting and the formula"); adds, model, alone, ruled_out = less(q) and q[0] <= -WORTH, less(f) and less(g), less(a) and less(b), q[1] > -WORTH or f[1] > -WORTH
    return {"answer": "holds" if adds and model and alone else "only as an extra" if adds and model else "fails" if ruled_out else "can't tell", "everything against the simple record": q, "everything against the simple record and the formula": f, "the same, both with a ruler": g, "the prediction record against counting": a, "the prediction record against counting and the formula": b}
def verdict():
    """The plan's rule, word for word."""
    r1, r2, real = (json.load(open(f"{OUT}/{n}.json")) for n in ("round1", "round2b", "real")); less = lambda x: x[2] < 0; main, rare = rule(r1["all"], f"K={MAIN}"), rule(r1["all"], "K=100, permission for good"); level = r2["at the same false alarms on these sites"]
    (a, b), (c, d) = [[x["everything"][f"against {v}, %"] for v in (BEST, "the simple record and the formula")] for x in (r2, level)]; yes = lambda a, b: less(a) and a[0] <= -10 and less(b); alarm = {"answer": "yes" if yes(a, b) and yes(c, d) else "no" if a[1] > -10 or b[0] >= 0 else "can't tell", "everything against the simple record, %": a, "everything against the simple record and the formula, %": b, "the same two at the same false alarms": [c, d]}
    x, y = real["n=5, K=5"][IDEA]["against counting"], real["n=5, K=5"]["everything"][f"against {BEST}"]; scoops = {"answer": "support it" if less(y) and y[0] <= -.01 else "contradict it" if x[1] > 0 and not less(y) else "no clear difference", "the prediction record against counting": x, "everything against the simple record": y}
    some = rare["answer"] in ("holds", "only as an extra") or alarm["answer"] == "yes"; word = "holds" if main["answer"] == "holds" and scoops["answer"] != "contradict it" else "fails" if main["answer"] == "fails" and not some else "mixed"
    beside = {"a new kind of job": rule(r1["new"], f"K={MAIN}")["answer"], **{f"a failure costs {K}": rule(r1["all"], f"K={K}")["answer"] for K in KS if K != MAIN}, **{f"a failure costs {K}, permission for good": rule(r1["all"], f"K={K}, permission for good")["answer"] for K in KS if K != 100}, **{p: rule(r1["all"], f"K={MAIN}", p)["answer"] for p in r1["all"][f"K={MAIN}"] if p.startswith(("robot ", "without "))}}
    return {"verdict": word, "A. the usual case": main, "B. expensive failures that nobody notices": rare, "C. as an alarm after a change": alarm, "real scoops": scoops, "the same rule elsewhere": beside}
def same_number(D, p, P, pP, K=MAIN, ns=(1, 3, 5, 10, 20, 40, 60)):
    """Every way has to decide after exactly n watched jobs, for good. What the later jobs then cost, for 100 of them, against the other ways. Only reported."""
    R = {}
    for n in ns:
        i = Q.LOOKS.index(n); f, F = [(1 - x["ok"][..., n:]).mean(-1) for x in (P, D)]; c = {w: min(Q.CS, key=lambda c: np.where(pP[w][i] < c / K, K * f, 1).mean()) for w in p}; C = {w: 100 * np.where(p[w][i] < c[w] / K, K * F, 1).mean((0, 2)) for w in p}; C["always watch"] = np.full(F.shape[1], 100.); k = list(C); X = np.column_stack([C[w] for w in k]); B = boot(X); R[f"n={n}"] = {w: {"cost": iv(X[:, a].mean(), B[:, a]), **{f"jobs against {v}": iv(X[:, a].mean() - X[:, k.index(v)].mean(), B[:, a] - B[:, k.index(v)]) for v in ("counting", "counting and the formula", BEST, "the simple record and the formula") if v != w}} for a, w in enumerate(k)}
    return R
if __name__ == "__main__":
    what, q = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""; put = lambda R, n: json.dump(R, open(f"{OUT}/{n}.json", "w"), indent=1)
    if what == "make": robot.make(*SET[q])
    if what == "practice":
        P = load("P"); os.makedirs(f"{OUT}/practice", exist_ok=True); R = {}
        for name, (others, looks) in START.items():
            p = Q.chances(P, others=others, looks=looks); np.savez(f"{RUN}/practice_{name}.npz", **p, made_from=mark()); R[name] = answers(P, p, P, p, looks); R[name].update({"after the same number of watched jobs": same_number(P, p, P, p)} if name == "all" else {}); print("\n##", name); [show(R[name], K) for K in KS]; [show(R[name], MAIN, f"robot {w}") for w in robot.ROBOTS]
        put(R, "practice/round1")
    if what == "practice2":
        D = load("PC"); R = noticed(D, SET["PC"][0])[0]; put(R, "practice/round2b"); print(json.dumps(R, indent=1))
    if what == "open" and q == "1":
        P = load("P"); pP = {n: dict(np.load(f"{RUN}/practice_{n}.npz")) for n in START}
        for n, x in pP.items():
            if str(x.pop("made_from", "")) != mark() or set(x) != set(Q.WAYS): sys.exit(f"practice_{n}.npz is not from these practice sites and this code: run practice again")
        guard("1", ("practice", sha(*files("P"))), ("test", sha(*files("1"))), ("chances from practice", sha(*(f"{RUN}/practice_{n}.npz" for n in START)))); T = load("1"); R = {}
        for name, (others, looks) in START.items(): p = Q.chances(P, T, others=others, looks=looks); R[name] = answers(T, p, P, pP[name], looks); R[name].update({"after the same number of watched jobs": same_number(T, p, P, pP[name])} if name == "all" else {}); np.savez_compressed(f"{OUT}/round1_{name}_raw.npz", **{w: v.astype(np.float32) for w, v in p.items()}); print("\n##", name); [show(R[name], K) for K in KS]
        put(R, "round1"); put_raw(T, "round1")
    if what == "open" and q == "2":
        P = load("PC"); R, model, kh = noticed(P, SET["PC"][0]); guard("2", ("practice", sha(*files("PC"))), ("test", sha(*files("2")))); T = load("2"); R = noticed(T, SET["2"][0], model, kh)[0]; put(R, "round2b"); put_raw(T, "round2b"); print(json.dumps(R, indent=1))
    if what == "verdict": R = verdict(); put(R, "verdict"); print(json.dumps(R, indent=1))
