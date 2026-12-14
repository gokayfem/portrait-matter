"""Build the interactive cast directly from sampled shader surfaces in millimetres."""

import os, subprocess, pathlib
import numpy as np
import meshoptimizer as mo

os.chdir(pathlib.Path(__file__).resolve().parents[1] / "_cache")
V = np.memmap("surface", "f", mode="r").reshape(-1, 8)
grid = {
    i: V[v : v + (w + 1) * (h + 1)].reshape(h + 1, w + 1, 8)
    for i, w, h, v in np.loadtxt("grids", dtype=int)
}
pos = []
norm = []
faces = []
groups = []


def unit(n):
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)


def part(i, p, n, f, count):
    p = np.ascontiguousarray(p.reshape(-1, 3), "f")
    n = unit(n.reshape(-1, 3))
    t = np.ascontiguousarray(f.ravel(), np.uint32)
    if len(t) > 3 * count:
        dest = np.empty_like(t)
        size = mo.simplify(dest, t, p, target_index_count=count * 3, target_error=0.008)
        t = dest[:size]
    k, inv = np.unique(t, return_inverse=True)
    if i == 0:
        np.save("strands", np.load("relief.npy").ravel()[k])
    q = p[k]
    nn = n[k]
    ff = inv.reshape(-1, 3)
    z = np.cross(q[ff[:, 1]] - q[ff[:, 0]], q[ff[:, 2]] - q[ff[:, 0]])
    if np.sum((z * nn[ff[:, 0]]).sum(1) > 0) < len(z) * 0.5:
        ff = ff[:, ::-1]
    faces.append(ff + sum(map(len, pos)))
    pos.append(q)
    norm.append(nn)
    groups.append(np.full(len(k), i))
    print("chart", i, len(k), len(ff))


for i, x in grid.items():
    if 10 <= i <= 16:
        continue
    h, w, _ = x.shape
    k = np.arange(h * w).reshape(h, w)[:-1, :-1].ravel()[:, None]
    t = (k + np.array([0, 1, w, w, 1, w + 1])).reshape(-1, 3)
    p = x[:, :, :3]
    n = x[:, :, 4:6].view(np.float16)[:, :, :3].astype("f")
    if i == 0:
        from fuse import fuse

        p, n, relief = fuse(grid)
        np.save("relief", relief)
    if i in (1, 4, 5, 8, 21, 23, 25, 27, 29, 30, 31, 35):
        n = -n
    part(
        i,
        p,
        n,
        t,
        178000
        if i == 0
        else 4100
        if i < 5
        else 4900
        if i < 9
        else 2050
        if i < 31
        else 580,
    )
p = np.vstack(pos)
n = np.vstack(norm)
t = np.vstack(faces).astype("I")
g = np.concatenate(groups)
np.savez("model", p=p, n=n, t=t, g=g)
a = np.zeros((len(p), 8), "f")
a[:, :3] = p
a[:, 4:6].view(np.float16)[:, :3] = n
with open("packed", "wb") as fp:
    a.tofile(fp)
    t.tofile(fp)
subprocess.run(
    ["./export", "bake"],
    input=f"{len(p)} {len(t)}\nambient {len(p)} 1 1 6 0 " + "0 " * 12 + "\n",
    text=True,
    check=True,
)
