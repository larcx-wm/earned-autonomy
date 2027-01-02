"""Real scoops: 6,700 by a real arm in 67 trays (UIUC Scooping Dataset, CC-BY-4.0, Zhu, Thangeda, Ornik and Hauser 2023). Reads only the numbers and the depth pictures (about 2.6 GB) and keeps a small cut-out around each scoop.
Writes $RUN/scoop.npz. Nothing is printed about how much was scooped."""
import os, io, sys, struct, time, numpy as np, urllib.request as U
from PIL import Image
URL = "https://huggingface.co/datasets/pthangeda/scooping-dataset/resolve/main/scooping_dataset/data-%05d-of-00027.arrow"; S = 48
def get(f, a, b):
    for k in range(5):
        try: return U.urlopen(U.Request(URL % f, headers={"Range": f"bytes={a}-{b}"}), timeout=300).read()
        except Exception as e:
            if getattr(e, "code", 0) == 416: return b""                                       # past the end of the file
            print("again", f, type(e).__name__, flush=True); time.sleep(5 * (k + 1))
    raise SystemExit("no answer")
i32, u32, u16, i64 = [(lambda c: lambda b, p: struct.unpack_from(c, b, p)[0])(c) for c in ("<i", "<I", "<H", "<q")]
def field(b, t, n): v = t - i32(b, t); o = 4 + 2 * n; return t + u16(b, v + o) if o < u16(b, v) and u16(b, v + o) else 0
def batches(f):
    """Where each column of each block of an arrow file lies."""
    pos = 0
    while True:
        h = get(f, pos, pos + 4095)
        if len(h) < 8 or u32(h, 0) != 0xFFFFFFFF or not u32(h, 4): return
        L = u32(h, 4); h = h if L + 8 <= len(h) else h + get(f, pos + len(h), pos + 7 + L); m = h[8:8 + L]; root = u32(m, 0); kind = m[field(m, root, 1)]; hp = field(m, root, 2); hp += u32(m, hp); fb = field(m, root, 3); start = pos + 8 + L
        if kind == 3: n = i64(m, field(m, hp, 0)); bp = field(m, hp, 2); bp += u32(m, bp); yield start, n, [(i64(m, bp + 4 + 16 * i), i64(m, bp + 12 + 16 * i)) for i in range(u32(m, bp))]
        pos = start + (i64(m, fb) if fb else 0)
def cut(png, lo, hi, x, y, yaw):
    """A square of 160 x 160 picture points around the scoop, turned so that the scoop always goes the same way, in mm against its middle."""
    d = np.asarray(Image.open(io.BytesIO(png))).astype(np.float32) / 65535 * (hi - lo) + lo; g = (np.arange(S) - S / 2 + .5) * 160 / S; a, b = np.meshgrid(g, g); c, s = np.cos(yaw), np.sin(yaw); u, v = (x + a * c - b * s), (y + a * s + b * c); u, v = np.clip(u, 0, d.shape[1] - 1.001), np.clip(v, 0, d.shape[0] - 1.001); i, j = v.astype(int), u.astype(int); p, q = v - i, u - j; z = d[i, j] * (1 - p) * (1 - q) + d[i + 1, j] * p * (1 - q) + d[i, j + 1] * (1 - p) * q + d[i + 1, j + 1] * p * q; return (1000 * (z - np.median(z))).astype(np.float32), d.shape
if __name__ == "__main__":
    rows, pics, t = [], [], time.time(); OUT = f"{os.environ['RUN']}/scoop.npz"
    for f in map(int, sys.argv[1:]) if sys.argv[1:] else range(27):
        for start, n, b in batches(f):
            A = get(f, start, start + b[19][0] - 1); mid = b[25][0]; Z = get(f, start + mid, start + b[-1][0] + b[-1][1] - 1); raw = lambda i: A[b[i][0]:sum(b[i])] if b[i][0] < b[19][0] else Z[b[i][0] - mid:sum(b[i]) - mid]; num = lambda i, t: np.frombuffer(raw(i), t)[:n]
            def text(i): o, d = np.frombuffer(raw(i), "<i4")[:n + 1], raw(i + 1); return [d[o[k]:o[k + 1]] for k in range(n)]
            tray, idx, kind, m1, m2, m3 = num(1, "<i4"), num(15, "<i4"), text(3), text(6), text(9), text(12); png = text(25); N = [num(i, "<f4") for i in range(34, 49, 2)]
            for k in range(n): p, size = cut(png[k], N[0][k], N[1][k], N[2][k], N[3][k], N[4][k]); pics.append(p); rows.append((tray[k], idx[k], kind[k].decode(), m1[k].decode(), m2[k].decode(), m3[k].decode(), *[float(x[k]) for x in N]))
        print(f, len(rows), size, f"{time.time() - t:.0f}s", flush=True)
    c = list(zip(*rows)); new = dict(tray=np.array(c[0]), number=np.array(c[1]), mix=np.array(c[2]), material=np.array(list(zip(c[3], c[4], c[5]))), x=np.array(c[8]), y=np.array(c[9]), yaw=np.array(c[10]), depth=np.array(c[11]), stiff=np.array(c[12]), volume=np.array(c[13]) * 1e6, pic=np.array(pics))
    if sys.argv[1:] and os.path.exists(OUT): new = {k: np.concatenate([v, new[k]]) for k, v in np.load(OUT).items()}              # only some files: add them to what is there
    o = np.lexsort((new["number"], new["tray"])); new = {k: v[o] for k, v in new.items()}; print(len(o), "scoops,", len(np.unique(new["tray"] * 1000 + new["number"])), "different,", len(np.unique(new["tray"])), "trays"); np.savez(OUT, **new)
