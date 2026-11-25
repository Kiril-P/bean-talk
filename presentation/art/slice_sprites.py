"""Cut generated pixel-art sheets (magenta background) into clean native-res sprites.

Usage: python3 slice_sprites.py SHEET.png OUT_PREFIX [--px N]
Writes OUT_PREFIX_sheet.png (a packed atlas of native-resolution frames) and
OUT_PREFIX.json (frame boxes, grouped into rows top to bottom).
"""
import json
import sys
from collections import Counter

import numpy as np
from PIL import Image


def key_magenta(a):
    r, g, b = a[..., 0].astype(int), a[..., 1].astype(int), a[..., 2].astype(int)
    # magenta-ish: high red and blue, low green
    return (r > 150) & (b > 150) & (g < 110) & (abs(r - b) < 90)


def estimate_px(a, mask):
    """Estimate the size of one art pixel from horizontal run lengths."""
    runs = Counter()
    rgb = a[..., :3].astype(int)
    for y in range(0, a.shape[0], 3):
        row, m = rgb[y], mask[y]
        start = 0
        for x in range(1, a.shape[1]):
            if np.abs(row[x] - row[x - 1]).sum() > 40 or m[x] != m[x - 1]:
                if not m[start]:
                    L = x - start
                    if 2 <= L <= 40:
                        runs[L] += 1
                start = x
    if not runs:
        return 1
    # the smallest frequent run length is the pixel size
    common = [L for L, c in runs.most_common(12)]
    return max(1, min(common))


OUTLINE = (27, 27, 36, 255)


def downscale(crop, bgmask, px):
    """Block-vote downscale: keep a pixel if most of its block is art; dark
    detail (eyes, outline) wins when it fills a good part of the block."""
    h, w = crop.shape[:2]
    H, W = max(1, round(h / px)), max(1, round(w / px))
    out = np.zeros((H, W, 4), np.uint8)
    rgb = crop[..., :3].astype(int)
    lum = rgb @ np.array([0.3, 0.59, 0.11])
    # fringe: purple-ish pixels next to the key colour count as background
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    fringe = (r > 110) & (b > 110) & (g < r - 50) & (g < b - 50)
    bgm = bgmask | fringe
    for j in range(H):
        for i in range(W):
            y0, y1 = int(j * h / H), int((j + 1) * h / H)
            x0, x1 = int(i * w / W), int((i + 1) * w / W)
            blk = ~bgm[y0:y1, x0:x1]
            if blk.mean() < 0.5:
                continue
            cols = rgb[y0:y1, x0:x1][blk]
            l = lum[y0:y1, x0:x1][blk]
            dark = l < 70
            if dark.mean() > 0.3:
                out[j, i, :3] = np.median(cols[dark], axis=0)
            else:
                out[j, i, :3] = np.median(cols[~dark], axis=0)
            out[j, i, 3] = 255
    # clean 1-px outline around the silhouette
    a = out[..., 3] > 0
    pad = np.pad(a, 1)
    edge = np.zeros_like(pad)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        edge |= np.roll(np.roll(pad, dy, 0), dx, 1)
    edge = edge & ~pad
    res = np.zeros((H + 2, W + 2, 4), np.uint8)
    res[1:-1, 1:-1] = out
    res[edge] = OUTLINE
    return res


def bands(present, gap):
    """Runs of True in a 1-D mask, merging gaps shorter than `gap`."""
    out, start, last = [], None, None
    for i, v in enumerate(present):
        if v:
            if start is None:
                start = i
            elif i - last > gap:
                out.append((start, last + 1))
                start = i
            last = i
    if start is not None:
        out.append((start, last + 1))
    return out


def main():
    path, prefix = sys.argv[1], sys.argv[2]
    px = int(sys.argv[sys.argv.index("--px") + 1]) if "--px" in sys.argv else None
    a = np.array(Image.open(path).convert("RGBA"))
    bg = key_magenta(a)
    fg = ~bg
    rows = []
    GAP = int(sys.argv[sys.argv.index('--gap') + 1]) if '--gap' in sys.argv else 6
    for (y0, y1) in bands(fg.any(axis=1), gap=GAP):
        cols = bands(fg[y0:y1].any(axis=0), gap=GAP)
        row = []
        for (x0, x1) in cols:
            sub = fg[y0:y1, x0:x1]
            ys = np.where(sub.any(axis=1))[0]
            if sub.sum() < 200:
                continue
            row.append((y0 + ys[0], y0 + ys[-1] + 1, x0, x1))
        if row:
            rows.append(row)
    if px is None:
        px = estimate_px(a, bg)
    frames = []
    for ri, row in enumerate(rows):
        for ci, (y0, y1, x0, x1) in enumerate(row):
            crop = a[y0:y1, x0:x1].copy()
            m = bg[y0:y1, x0:x1]
            crop[m] = 0
            sa = downscale(crop, m, px)
            frames.append(dict(row=ri, col=ci, img=Image.fromarray(sa)))
    # pack atlas: one row per sheet row
    pad = 2
    width = max(sum(f["img"].width + pad for f in frames if f["row"] == r) for r in range(len(rows))) + pad
    height = sum(max(f["img"].height for f in frames if f["row"] == r) + pad for r in range(len(rows))) + pad
    atlas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    meta, y = [], pad
    for r in range(len(rows)):
        x, rh = pad, 0
        for f in [f for f in frames if f["row"] == r]:
            atlas.paste(f["img"], (x, y))
            meta.append(dict(row=r, col=f["col"], x=x, y=y, w=f["img"].width, h=f["img"].height))
            x += f["img"].width + pad
            rh = max(rh, f["img"].height)
        y += rh + pad
    atlas.save(prefix + "_atlas.png")
    with open(prefix + ".json", "w") as fh:
        json.dump(dict(px=px, frames=meta), fh, indent=1)
    print("px", px, "rows", [len(r) for r in rows])


if __name__ == "__main__":
    main()
