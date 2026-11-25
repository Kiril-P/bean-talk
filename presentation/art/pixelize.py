"""Clean sliced sprite atlases into consistent pixel art.

For each frame of an atlas made by slice_sprites.py:
  1. strip the old outline (dark, grey pixels on the silhouette edge, up to 2 rings)
  2. snap every colour to the master palette (Resurrect 64, nearest in CIELAB)
  3. remove noise: lone pixels that differ only slightly from all neighbours
  4. merge rare colours into a near, common one (keeps each sprite to few colours)
  5. draw one clean 1-px outline in the palette's darkest colour

Usage: python3 pixelize.py ATLAS_PREFIX [ATLAS_PREFIX ...]
(reads PREFIX_atlas.png + PREFIX.json, rewrites PREFIX_atlas.png in place)
"""
import json
import sys

import numpy as np
from PIL import Image

# Resurrect 64 by Kerrie Lake, https://lospec.com/palette-list/resurrect-64
R64 = ["2e222f", "3e3546", "625565", "966c6c", "ab947a", "694f62", "7f708a", "9babb2", "c7dcd0", "ffffff",
       "6e2727", "b33831", "ea4f36", "f57d4a", "ae2334", "e83b3b", "fb6b1d", "f79617", "f9c22b", "7a3045",
       "9e4539", "cd683d", "e6904e", "fbb954", "4c3e24", "676633", "a2a947", "d5e04b", "fbff86", "165a4c",
       "239063", "1ebc73", "91db69", "cddf6c", "313638", "374e4a", "547e64", "92a984", "b2ba90", "0b5e65",
       "0b8a8f", "0eaf9b", "30e1b9", "8ff8e2", "323353", "484a77", "4d65b4", "4d9be6", "8fd3ff", "45293f",
       "6b3e75", "905ea9", "a884f3", "eaaded", "753c54", "a24b6f", "cf657f", "ed8099", "831c5d", "c32454",
       "f04f78", "f68181", "fca790", "fdcbb0"]
PAL = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in R64], float)
OUTLINE = PAL[0]


def to_lab(rgb):
    c = rgb / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


PAL_LAB = to_lab(PAL)


def neighbours4(mask):
    p = np.pad(mask, 1)
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def clean(sprite):
    rgb = sprite[..., :3].astype(float)
    a = sprite[..., 3] > 0
    # 1. strip old outline rings
    for _ in range(3):
        lum = rgb @ np.array([0.3, 0.59, 0.11])
        sat = rgb.max(-1) - rgb.min(-1)
        edge = a & neighbours4(~a)
        strip = edge & (lum < 95) & (sat < 24)
        if not strip.any():
            break
        a = a & ~strip
    # 2. snap to palette
    lab = to_lab(rgb)
    d = ((lab[..., None, :] - PAL_LAB[None, None]) ** 2).sum(-1)
    idx = d.argmin(-1)
    idx[~a] = -1
    # 3. remove noise: a pixel unlike all 8 neighbours but close in lightness to their majority
    H, W = idx.shape
    for y in range(H):
        for x in range(W):
            if idx[y, x] < 0:
                continue
            nb = [idx[j, i] for j in range(max(0, y - 1), min(H, y + 2)) for i in range(max(0, x - 1), min(W, x + 2))
                  if (j, i) != (y, x) and idx[j, i] >= 0]
            if len(nb) < 5 or idx[y, x] in nb:
                continue
            maj = max(set(nb), key=nb.count)
            if abs(PAL_LAB[idx[y, x], 0] - PAL_LAB[maj, 0]) < 18:
                idx[y, x] = maj
    # 4. merge rare colours (1-2 px) into the nearest common colour if close
    vals, counts = np.unique(idx[idx >= 0], return_counts=True)
    common = [v for v, c in zip(vals, counts) if c > 2]
    for v, c in zip(vals, counts):
        if c <= 2 and common:
            dist = [np.linalg.norm(PAL_LAB[v] - PAL_LAB[k]) for k in common]
            k = int(np.argmin(dist))
            if dist[k] < 20:
                idx[idx == v] = common[k]
    # 5. remove 1-px spurs on the silhouette (they turn into outline spikes)
    for _ in range(2):
        a = idx >= 0
        p = np.pad(a, 1)
        n = p[:-2, 1:-1].astype(int) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
        idx[a & (n <= 1)] = -1
    # 6. one clean outline
    a = idx >= 0
    out = np.zeros((H + 2, W + 2, 4), np.uint8)
    inner = np.zeros((H + 2, W + 2), bool)
    inner[1:-1, 1:-1] = a
    out[1:-1, 1:-1][a, :3] = PAL[idx[a]].astype(np.uint8)
    out[1:-1, 1:-1][a, 3] = 255
    ring = neighbours4(inner) & ~inner
    out[ring, :3] = OUTLINE.astype(np.uint8)
    out[ring, 3] = 255
    return out


def process(prefix):
    atlas = np.array(Image.open(prefix + "_atlas.png").convert("RGBA"))
    meta = json.load(open(prefix + ".json"))
    frames = []
    for f in meta["frames"]:
        spr = atlas[f["y"]:f["y"] + f["h"], f["x"]:f["x"] + f["w"]]
        # trim the outline the slicer added (1 px border) before cleaning
        frames.append((f, clean(spr)))
    pad = 2
    rows = sorted(set(f["row"] for f, _ in frames))
    width = max(sum(s.shape[1] + pad for f, s in frames if f["row"] == r) for r in rows) + pad
    height = sum(max(s.shape[0] for f, s in frames if f["row"] == r) + pad for r in rows) + pad
    out = np.zeros((height, width, 4), np.uint8)
    newmeta, y = [], pad
    for r in rows:
        x, rh = pad, 0
        for f, s in [(f, s) for f, s in frames if f["row"] == r]:
            out[y:y + s.shape[0], x:x + s.shape[1]] = s
            newmeta.append(dict(row=r, col=f["col"], x=x, y=y, w=s.shape[1], h=s.shape[0]))
            x += s.shape[1] + pad
            rh = max(rh, s.shape[0])
        y += rh + pad
    Image.fromarray(out).save(prefix + "_atlas.png")
    meta["frames"] = newmeta
    meta["palette"] = "resurrect-64"
    json.dump(meta, open(prefix + ".json", "w"), indent=1)
    used = np.unique(out[out[..., 3] > 0][:, :3], axis=0)
    print(prefix.split("/")[-1], "frames", len(newmeta), "colours", len(used))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        process(p)
