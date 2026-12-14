"""Cast individual whiskers and hair locks into continuous relief in the scalp chart."""

from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter as blur
import numpy as np


def fuse(grid):
    X = grid[0]
    h, w = X.shape[:2]
    p = X[:, :, :3].copy()
    n = X[:, :, 4:6].view("f2")[..., :3].astype("f")
    tree = cKDTree(p.reshape(-1, 3))
    shell = np.zeros((h, w), "f")
    for ids, scale, depth, margin in [
        ([10], 3.2, 1.0, 0.26),
        ([11, 12], 3.25, 0.82, 0.079),
        ([13, 14], 2.4, 0.62, 0.064),
        ([15], 1.8, 0.71, 0.076),
    ]:
        path = "splat" + str(ids[0]) + ".npz"
        from pathlib import Path

        if not Path(path).exists():
            dens = np.zeros((h, w), "f")
            lift = np.zeros_like(dens)
            for i in ids:
                x = grid[i]
                q = (x[::2, :, :3] + x[1::2, :, :3]) * 0.5
                r = np.linalg.norm(x[::2, :, :3] - x[1::2, :, :3], axis=-1) * 0.5
                d = np.diff(q, axis=1)
                v = np.linalg.norm(d, axis=-1)
                idx = r[:, :-1] > 0.007
                s = q[:, :-1][idx]
                v = v[idx]
                d = d[idx]
                r = r[:, :-1][idx]
                rep = 2 if i == 10 else 1
                for t in (np.arange(rep) + 0.5) / rep:
                    P = s + t * d
                    _, j = tree.query(P, workers=8)
                    H = (
                        ((P - p.reshape(-1, 3)[j]) * n.reshape(-1, 3)[j])
                        .sum(1)
                        .clip(-1, 18)
                    )
                    weight = r * v / rep
                    np.add.at(dens.ravel(), j, weight)
                    np.add.at(lift.ravel(), j, weight * H)
            np.savez(path, d=dens, l=lift)
        cache = np.load(path)
        dens = cache["d"]
        lift = cache["l"]
        dens = blur(dens, (scale, scale))
        lift = blur(lift, (scale, scale))
        weight = 1.0 - np.exp(-dens / margin)
        print(
            ids,
            "splat",
            np.round(np.percentile(dens[dens > 0.001], [30, 60, 85, 99]), 3),
        )
        offset = (1.0 + lift / (dens + 0.008)) * weight * depth
        if ids[0] == 10:
            offset = blur(offset, 1.35)
            offset += weight * 1.75
            offset[:38] = (
                offset[:38] * np.linspace(0, 1, 38)[:, None]
                + 6.15 * (1.0 - np.linspace(0, 1, 38))[:, None]
            )
            offset[-1] = 0
            offset *= 1.23
        elif ids[0] == 11:
            offset = blur(offset * 1.18 + weight * 1.28, (2.0, 1.7))
        elif ids[0] == 13:
            offset = offset * 1.26 + weight * 1.17
        elif ids[0] == 15:
            offset = offset * 2.38
        shell += offset
    low = blur(n, (3.5, 3.5, 0))
    low /= np.maximum(np.linalg.norm(low, axis=2, keepdims=True), 0.01)
    # Join the polar cap without a hole or a normal singularity.
    edge = np.minimum(np.arange(w), np.arange(w)[::-1])
    seam = np.clip(edge / 28.0, 0.0, 1.0)[None, :]
    shell = shell * seam + (1.0 - seam) * np.mean(shell[:, [0, -1]], axis=1)[:, None]
    low[:12] = np.array([0, -1, 0]) * (1 - np.arange(12)[:, None, None] / 12.0) + low[
        :12
    ] * (np.arange(12)[:, None, None] / 12.0)
    # Blend the crest through a common polar tangent and lose excess under-jaw buildup.
    shell *= 1.0 - 0.74 * np.clip((np.arange(h)[:, None] - 489.0) / 45.0, 0, 1)
    shell[:38] = (
        shell[:38] * np.linspace(0, 1, 38)[:, None]
        + 10.5 * (1.0 - np.linspace(0, 1, 38))[:, None]
    )
    shell[38:168] = 0.52 * shell[38:168] + 0.48 * blur(shell, (3.1, 5.1))[38:168]
    shell[400:] = blur(shell, (4.8, 4.4))[400:]
    shell[350:400] = blur(shell, (1.9, 3.2))[350:400]
    p += low * shell[:, :, None]
    p = blur(p, (0.76, 0.73, 0))

    p[:38, :, 1] = blur(p[:, :, 1], (4.0, 6.0))[:38]
    # Use a single continuous pole. Taper the crest through a convex dome.
    rad = p[:, :, 0] ** 2 + (p[:, :, 2] + 90.0) ** 2
    fade = np.clip((p[:, :, 1] + 89.0) / (-16.0), 0.0, 1) * np.clip(
        (3200.0 - rad) / 2150.0, 0, 1
    )
    p[:, :, 1] = p[:, :, 1] * (1.0 - fade) + (-116.7 + rad * 0.0046) * fade
    p[:, 0, :] = p[:, -1, :] = (p[:, 0] + p[:, -1]) * 0.5
    p[0, :, :] = p[0].mean(0)
    g = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
    g = g / np.maximum(np.linalg.norm(g, axis=2, keepdims=True), 0.0001)
    g = blur(g, (1.24, 1.25, 0))
    g[:5] = [0, -1, 0]
    return p, g, shell
