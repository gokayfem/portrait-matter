"""Partition a 3D cast into rigid cells. Duplicate cut boundaries and build return faces."""

import numpy as np
from scipy.spatial import cKDTree
import gzip, pathlib, os

os.chdir(pathlib.Path(__file__).resolve().parents[1] / "_cache")
m = np.load("model.npz")
p, n, t, g = [m[k] for k in ["p", "n", "t", "g"]]
a = np.fromfile("ambient", "f").reshape(-1, 8)
ao = 0.69 * a[:, 0] + 0.31 * a[:, 1]


# Rotate from shader rest frame into camera basis (X right, Y up).
def camera(q):
    q = q.copy()
    for i, j, d in [(0, 2, 14.91), (1, 2, -4.78), (0, 1, -2.596)]:
        r = np.deg2rad(d)
        q[:, [i, j]] = q[:, [i, j]] @ np.array(
            [[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]]
        )
    q[:, 1] *= -1
    return q


p = camera(p)
n = camera(n)
# Off-axis pinhole camera, principal point relative to world axis.
p[:, :2] += p[:, 2:] * np.array([1084.35, -3244.34]) / 23111.11
p[:, 0] -= 8.48
p[:, 1] += 42.0
t = t[:, ::-1].astype(int)
print(p.min(0), p.max(0))
# Jittered three-dimensional Voronoi sites. The same rest partition is used
# for all brittle materials so changing strength only changes crack propagation.
rng = np.random.default_rng(927)
sites = np.mgrid[-11:12, -14:10, -10:6].reshape(3, -1).T
sites = (sites + rng.uniform(-0.46, 0.46, sites.shape)) * 23
tree = cKDTree(sites)
_, owner = tree.query(p)
groom = np.zeros(len(p))
groom[g == 0] = np.clip(np.load("strands.npy") * 0.26, 0, 1)
data = np.column_stack((p, n, ao, groom))
group = owner[t]
multi = np.any(group != group[:, 0, None], axis=1)
tri0 = t[~multi]
t = t[multi]
group = group[multi]


# Bisect edges in the equidistant plane. Split triangles shared by three grains
# at a common junction. Make paired returns on each side of the cut.
def cross(a, b):
    mid = (sites[owner[a]] + sites[owner[b]]) * 0.5
    direction = sites[owner[b]] - sites[owner[a]]
    top = ((mid - p[a]) * direction).sum(1)
    u = (top / ((p[b] - p[a]) * direction).sum(1)).clip(0.035, 0.965)
    return data[a] + (data[b] - data[a]) * u[:, None]


tris = [data[tri0]]
ids = [owner[tri0[:, 0]]]
walls = []
wid = []


def emit(s, a, b, c):
    tris.append(np.stack((a, b, c), axis=1))
    ids.append(s)


def wall(s, a, b):
    walls.append(np.stack((a, b), axis=1))
    wid.append(s)


for k in range(3):
    i, j, h = np.roll(t, k, axis=1).T
    unique = (owner[i] != owner[j]) & (owner[i] != owner[h])
    i, j, h = i[unique], j[unique], h[unique]
    one = owner[j] == owner[h]
    ab, ac = cross(i, j), cross(i, h)
    s = owner[i]
    emit(s[one], data[i[one]], ab[one], ac[one])
    wall(s[one], ab[one], ac[one])
    emit(owner[j[one]], data[j[one]], data[h[one]], ab[one])
    emit(owner[j[one]], ab[one], data[h[one]], ac[one])
    wall(owner[j[one]], ac[one], ab[one])
    q = ~one
    mid = (data[i[q]] + data[j[q]] + data[h[q]]) / 3
    emit(s[q], data[i[q]], ab[q], mid)
    emit(s[q], data[i[q]], mid, ac[q])
    wall(s[q], ab[q], mid)
    wall(s[q], mid, ac[q])
tri = np.concatenate(tris)
ids = np.concatenate(ids)
faces = len(ids)
wall = np.concatenate(walls)
wid = np.concatenate(wid)


# Duplicate only vertices spanning a fracture. Wall extrusion is done in the
# vertex shader for exposed cells to avoid coincident surfaces at rest.
def pack(ar, id):
    f = ar.reshape(-1, 8)
    out = np.zeros((len(f), 12), "u1")
    out[:, :6].view("<i2")[:] = np.rint(f[:, :3] * 80)
    out[:, 6:9].view("i1")[:] = np.rint(f[:, 3:6] * 127).clip(-127, 127)
    out[:, 9] = np.rint(f[:, 6] * 255).clip(0, 255)
    out[:, 10:12].view("<u2")[:, 0] = np.repeat(id, ar.shape[1]) | (
        np.rint(f[:, 7] * 15).astype(int) << 10
    )
    return out


cell, ii = np.unique(ids, return_inverse=True)
ix = np.searchsorted(cell, wid)
buf = np.vstack([pack(tri, ii), pack(wall, ix)])
u, inv = np.unique(buf.view("V12").ravel(), return_inverse=True)
verts = u.view("u1").reshape(-1, 12)
order = np.argsort(verts[:, 10:].copy().view("<u2").ravel(), kind="stable")
verts = verts[order]
inv = np.argsort(order)[inv]
# Centroids of the actual clipped surface elements, for collision and spin.
assert len(cell) < 1024
idx = verts[:, 10:].copy().view("<u2").ravel() & 1023
center = np.stack(
    [
        np.bincount(idx, weights=x) / np.bincount(idx)
        for x in (verts[:, :6].copy().view("<i2") / 80).T
    ],
    1,
)
print(len(center), "shards", len(verts), "vertices", faces, "faces", len(wid), "walls")
with gzip.open("../assets/cast.bin", "wb", compresslevel=7) as out:
    out.write(np.array([len(verts), faces, len(wid), len(center)], "<u4").tobytes())
    out.write(center.astype("<f4").tobytes())
    out.write(verts.tobytes())
    out.write(inv.astype("<u4").tobytes())
