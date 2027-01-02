"""Many sites, each with its own table, camera, hand and products. A robot pushes an object to a goal in up to four pushes.
A site is a place. A job kind is a task. One site and one job kind together are a cell, and a cell has one product."""
import functools, numpy as np, mujoco
mujoco.set_mju_user_warning(lambda m: None)
JOBS = ["flat", "tall", "ball", "tower", "wall", "ice", "second", "edge"]; NJ = len(JOBS)
DT, HALF, RP, GOAL, PAD, PUSHES = .004, .16, .006, .020, .018, 4
SHAPES = ["box", "disc", "bar", "tee", "can", "cup", "ball", "tower"]
f = lambda v: " ".join("%.6g" % x for x in np.atleast_1d(v))


# ---------- what a site is like ----------
def new_site(r, look=1., act=1.):
    """look: how far a site may look different (camera, light, table). act: how far things may move differently (slippery, sloping, a worn or bent hand)."""
    n = lambda s, wide: float(np.clip(r.normal(), -2.2, 2.2) * s * wide); L, A = (lambda s: n(s, look)), (lambda s: n(s, act))
    return dict(mu=np.exp(A(.45)), slope=np.array([A(.006), A(.006)]), cam=np.array([L(.005), L(.005), L(.006)]), turn=L(.02), light=float(np.clip(.45 + L(.12), .12, .85)), table=np.clip(np.array([.72, .68, .60]) + [L(.1), L(.1), L(.1)], .2, .95), hand=np.array([A(.002), A(.002)]), reach=1 + A(.04), grip=float(np.clip(.3 * np.exp(A(.35)), .1, .8)), act=act)
def new_product(r, j, act=1.):
    """The product of a cell: shape, size, colour, weight, how slippery."""
    w = r.uniform; k = {"tall": lambda: r.choice([4, 5]), "ball": lambda: 6, "tower": lambda: 7}.get(JOBS[j], lambda: r.choice([0, 1, 2, 3]) if JOBS[j] != "second" else r.choice([0, 1, 4]))(); k = int(k)
    s = {0: lambda: [w(.018, .032), w(.018, .032), .015], 1: lambda: [w(.018, .032), .015, 0], 2: lambda: [w(.012, .018), w(.036, .054), .015], 3: lambda: [w(.012, .016), w(.028, .042), .015], 4: lambda: [w(.014, .020), w(.032, .050), 0], 5: lambda: [w(.020, .028), w(.028, .040), 0], 6: lambda: [w(.014, .021), 0, 0], 7: lambda: [w(.012, .016), w(.012, .016), w(.042, .056)]}[k]()
    return dict(kind=k, size=np.array(s), rgb=w(.25, 1, 3), mu=float(.35 * np.exp(.3 * act * np.clip(r.normal(), -2.2, 2.2))), dens=float(np.exp(.35 * act * np.clip(r.normal(), -2.2, 2.2))), load=np.clip(.35 * r.normal(size=3), -.9, .9), roll=float(.0012 * np.exp(.45 * r.normal())))
def parts(k, s):
    if k in (0, 2, 7): return [("box", s, (0, 0, 0))], s[2]
    if k == 3: return [("box", s, (0, -.412 * s[1], 0)), ("box", (s[1] * .7, s[0], s[2]), (0, .588 * s[1], 0))], s[2]
    if k == 6: return [("sphere", s[:1], (0, 0, 0))], s[0]
    return [("cylinder", (s[0], s[1]), (0, 0, 0))], s[1]
def radius(k, s): return {0: max(s[0], s[1]), 1: s[0], 2: s[1], 3: s[1] * 1.2, 4: s[0], 5: s[0], 6: s[0], 7: max(s[0], s[1])}[k]
def new_job(r, j, site, prod):
    """One job in a cell: where the object lies, where it must go, and what nobody sees (it changes a little from job to job)."""
    name = JOBS[j]; lim = .085
    while True:
        a, b = r.uniform(-lim, lim, 2), r.uniform(-.10, .10, 2)
        if name == "edge": b[r.integers(2)] = r.choice([-1, 1]) * r.uniform(.118, .135)
        if .05 < np.linalg.norm(a - b) < .14: break
    o = dict(prod, size=prod["size"] * r.normal(1, .02, 3), mu=float(np.clip(prod["mu"] * site["mu"] * np.exp(.12 * r.normal()), .08, 1.2)), dens=prod["dens"] * float(np.exp(.08 * r.normal())), load=np.clip(prod["load"] + .1 * r.normal(size=3), -.9, .9))
    s = dict(job=j, site=site, obj=o, at=a, goal=b, yaw=float(r.uniform(-np.pi, np.pi)), light=float(np.clip(site["light"] + r.normal() * .03, .1, .9))); d = b - a; L = np.linalg.norm(d); w = d / L; n = np.array([-w[1], w[0]]); R = radius(o["kind"], o["size"])
    if name == "wall": s["wall"] = np.r_[a + w * (R + L * r.uniform(.45, .8)) + n * r.uniform(-.035, .035), np.arctan2(w[1], w[0]) + r.normal() * .5, .006, r.uniform(.014, .026)]
    if name == "second": q = new_product(r, 6); q["rgb"] = np.full(3, .08); q["mu"] *= site["mu"]; s["second"] = dict(obj=q, at=a + w * (R + radius(q["kind"], q["size"]) + L * r.uniform(.15, .6)) + n * r.uniform(-.03, .03), yaw=float(r.uniform(-np.pi, np.pi)))
    if name == "ice": s["ice"] = np.r_[np.clip(a + w * L * r.uniform(.4, .8), -.10, .10), r.uniform(.025, .045, 2)]
    return s

CHANGES = ["nothing", "slippery floor", "sticky floor", "camera bumped", "hand bent", "other light", "other products"]
def change(r, site, prods, c):
    """What happens to a site one night. How strong it is differs, and some changes are too small to matter."""
    q, name, k, a = dict(site), CHANGES[c], r.uniform(.4, 1.2), r.uniform(-np.pi, np.pi); d = np.array([np.cos(a), np.sin(a)])
    if name == "slippery floor": q["mu"] = site["mu"] * max(.1, 1 - .85 * k)
    if name == "sticky floor": q["mu"] = site["mu"] * (1 + 6 * k)
    if name == "camera bumped": q["cam"], q["turn"] = site["cam"] + np.r_[d * .03 * k, 0], site["turn"] + .1 * k * r.choice([-1, 1])
    if name == "hand bent": q["hand"], q["reach"] = site["hand"] + d * .018 * k, site["reach"] * (1 - .3 * k)
    if name == "other light": q["light"], q["table"] = float(np.clip(site["light"] + .55 * k * r.choice([-1, 1]), .05, 1.)), np.clip(site["table"] + .4 * k * r.choice([-1, 1], 3), .05, 1.)
    return q, [new_product(r, j, 1 + k) for j in range(NJ)] if name == "other products" else prods

# ---------- the physics ----------
def body(name, o, at, yaw):
    g, z = parts(o["kind"], o["size"]); rgb = f([*o["rgb"], 1]); ball = o["kind"] == 6; fr = f'friction="{o["mu"]:.5g} .003 {o["roll"] if ball else .0002:.5g}" condim="{6 if ball else 4}"'; lx, ly = o["load"][:2] * (o["size"][:2] if o["kind"] in (0, 2, 3, 7) else o["size"][:1] * .7); vol = sum({"box": lambda: 8 * np.prod(q), "cylinder": lambda: 2 * np.pi * q[0] ** 2 * q[1], "sphere": lambda: 4 / 3 * np.pi * q[0] ** 3}[t]() for t, q, _ in g); d = 250 * o["dens"]
    return f'<body name="{name}" pos="{f([*at, z + .0003])}" quat="{np.cos(yaw / 2):.6g} 0 0 {np.sin(yaw / 2):.6g}"><freejoint/>' + "".join(f'<geom type="{t}" size="{f(q)}" pos="{f(p)}" density="{d:.6g}" rgba="{rgb}" {fr}/>' for t, q, p in g) + ("" if ball else f'<geom type="sphere" size=".004" pos="{lx:.6g} {ly:.6g} {o["load"][2] * z * .8:.6g}" mass="{d * vol:.6g}" contype="0" conaffinity="0" rgba="0 0 0 0"/>') + '</body>'
def table(s):
    c = f"{f(s['site']['table'])} 1"; H = HALF; tile = lambda x0, x1, y0, y1, rgba, extra: f'<geom type="box" size="{(x1 - x0) / 2:.6g} {(y1 - y0) / 2:.6g} .02" pos="{(x0 + x1) / 2:.6g} {(y0 + y1) / 2:.6g} -.02" rgba="{rgba}" {extra}/>' if x1 - x0 > 1e-4 and y1 - y0 > 1e-4 else ""; N = 'friction=".05 .003 .0002"'
    if "ice" not in s: return tile(-H, H, -H, H, c, N)
    x, y, a, b = s["ice"]; x0, x1, y0, y1 = max(-H, x - a), min(H, x + a), max(-H, y - b), min(H, y + b); return tile(-H, x0, -H, H, c, N) + tile(x1, H, -H, H, c, N) + tile(x0, x1, -H, y0, c, N) + tile(x0, x1, y1, H, c, N) + tile(x0, x1, y0, y1, ".75 .92 1 1", 'friction=".04 .002 .0001" priority="1" condim="4"')
def xml(s):
    S = s["site"]; l = s["light"]; w = s.get("wall"); wall = "" if w is None else f'<geom type="box" size="{w[3]:.6g} {w[4]:.6g} .02" pos="{w[0]:.6g} {w[1]:.6g} .02" quat="{np.cos(w[2] / 2):.6g} 0 0 {np.sin(w[2] / 2):.6g}" rgba=".1 .15 .7 1" friction=".3 .003 .0002" condim="4"/>'; q = s.get("second"); c, t = S["cam"], S["turn"]; X = np.array([np.cos(t), np.sin(t), 0]); Y = np.array([-np.sin(t) * .988, np.cos(t) * .988, .152]); G = 9.81 * np.r_[S["slope"], -1]
    return f'''<mujoco><compiler angle="radian"/><option timestep="{DT}" gravity="{f(G)}" integrator="Euler" cone="pyramidal" iterations="30" ls_iterations="20"/><visual><global offwidth="64" offheight="64"/><headlight ambient="{l:.3g} {l:.3g} {l:.3g}" diffuse=".5 .5 .5" specular="0 0 0"/><quality shadowsize="0"/></visual>
<worldbody><light pos=".2 .1 1" dir="-.2 -.1 -1" diffuse=".3 .3 .3" castshadow="false"/><camera name="top" pos="{c[0]:.5g} {-.075 + c[1]:.5g} {.49 + c[2]:.5g}" xyaxes="{f(X)} {f(Y)}" fovy="42"/>
{table(s)}{wall}<geom type="plane" size="2 2 .1" pos="0 0 -.4" rgba=".12 .12 .14 1"/>
<body name="hand" pos="0 0 0" gravcomp="1"><joint name="x" type="slide" axis="1 0 0" damping="8"/><joint name="y" type="slide" axis="0 1 0" damping="8"/><body name="pad"><geom type="box" pos="0 0 .034" size=".006 {PAD} .026" mass=".4" rgba=".85 .1 .1 1" friction="{S["grip"]:.4g} .003 .0002" condim="4"/></body></body>{body("obj", s["obj"], s["at"], s["yaw"])}{body("second", q["obj"], q["at"], q["yaw"]) if q else ""}</worldbody>
<actuator><position joint="x" kp="400" dampratio="1" forcerange="-6 6"/><position joint="y" kp="400" dampratio="1" forcerange="-6 6"/></actuator></mujoco>'''
class Table:
    """One job while it is being done."""
    def __init__(s, job, r):
        s.job, s.r = job, r; s.m = mujoco.MjModel.from_xml_string(xml(job)); s.d = mujoco.MjData(s.m); m = s.m; s.b, s.pb = m.body("obj").id, m.body("pad").id; s.hg = m.body_geomadr[s.pb]; s.park(); mujoco.mj_forward(m, s.d)
        for _ in range(25): mujoco.mj_step(m, s.d)
    def park(s): s.m.geom_contype[s.hg] = s.m.geom_conaffinity[s.hg] = 0; s.d.qpos[:2] = s.d.ctrl[:2] = .7; s.d.qvel[:2] = 0
    def where(s):
        """Place, height, does it stand, how it is turned."""
        M = s.d.xmat[s.b].reshape(3, 3); ball = s.job["obj"]["kind"] == 6; return np.array([*s.d.xpos[s.b], 1. if ball else M[2, 2], 0. if ball else np.arctan2(M[1, 0], M[0, 0])])
    def look(s): mujoco.mj_forward(s.m, s.d); return _draw(s.m, s.d)
    def push(s, u):
        """u: where the paddle starts (x, y), direction, metres per second, how far, how high the paddle is."""
        x, y, ang, v, far, up = u; S, m, d, r = s.job["site"], s.m, s.d, s.r; w = np.array([np.cos(ang), np.sin(ang)]); p = np.array([x, y]) + S["hand"] + r.normal(0, .0007, 2); far = far * S["reach"]
        m.body_quat[s.pb] = [np.cos(ang / 2), 0, 0, np.sin(ang / 2)]; m.body_pos[s.pb] = [0, 0, up]; m.geom_contype[s.hg] = m.geom_conaffinity[s.hg] = 1
        for _ in range(6):
            d.qpos[:2] = d.ctrl[:2] = p; d.qvel[:2] = 0; mujoco.mj_forward(m, d)
            if not any(s.hg in (c.geom1, c.geom2) for c in d.contact[:d.ncon]): break
            p = p - w * .008; far += .008
        n = max(1, int(np.ceil(far / v / DT))); q0 = d.ctrl[:2].copy()
        for i in range(1, n + 1): d.ctrl[:2] = q0 + w * far * i / n; mujoco.mj_step(m, d)
        for _ in range(25): mujoco.mj_step(m, d)
        s.park(); ball = s.job["obj"]["kind"] == 6
        for _ in range(300 if ball else 100): mujoco.mj_step(m, d)
        return s.where()
def good(p, goal): return bool(np.linalg.norm(p[:2] - goal) < GOAL and p[2] > -.02 and p[3] > .8)
class _View: ctx = m = None
def _draw(m, d):
    V = _View; rect = mujoco.MjrRect(0, 0, 64, 64)
    if V.ctx is None: V.ctx = mujoco.GLContext(64, 64); V.ctx.make_current()
    if V.m is not m:
        if V.m is not None: V.con.free()
        V.m = m; V.scene = mujoco.MjvScene(m, maxgeom=100); V.con = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_50); mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, V.con); V.cam = mujoco.MjvCamera(); V.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED; V.cam.fixedcamid = m.camera("top").id; V.opt = mujoco.MjvOption()
    mujoco.mjv_updateScene(m, d, V.opt, None, V.cam, mujoco.mjtCatBit.mjCAT_ALL, V.scene); mujoco.mjr_render(rect, V.scene, V.con); I = np.empty((64, 64, 3), np.uint8); mujoco.mjr_readPixels(I, None, rect, V.con); return I[::-1].copy()
