"""Render the toy prototype to frames, an mp4 and stills for the slides."""
import colorsys
import json
import math
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import toy_sim as T

S = 2                       # supersampling
CELL = 20
FW, FH = T.W * CELL, T.H * CELL   # 1920 x 1080
FRAMES_PER_TICK = 5
PRE_DAYS = 220
SHOW_DAYS = 4

INK = (21, 23, 31)
GRID = (40, 44, 60)
CREAM = (245, 240, 230)
BEAN = (233, 184, 114)
BEAN_EDGE = (150, 104, 48)
FRUIT = (242, 165, 65)
LEAF = (86, 168, 112)
LEAF_DARK = (52, 110, 74)
PRED = (232, 80, 91)
LAIR = (139, 92, 246)


def code_color(code):
    h = (int(code) / 256.0 + 0.08) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.7, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def px(v):
    return (v + 0.5) * CELL * S


def bean_shape(d, x, y, ang, fill, edge, scale=1.0):
    # a bean: two overlapping ellipses, rotated by drawing a polygon
    pts = []
    a, b = 12 * S * scale, 8.5 * S * scale
    for k in range(40):
        t = 2 * math.pi * k / 40
        r = 1 - 0.18 * max(0, math.cos(t * 2 + math.pi)) * (1 if math.sin(t) > 0 else 0)
        ex, ey = a * math.cos(t), b * math.sin(t) * r
        pts.append((x + ex * math.cos(ang) - ey * math.sin(ang), y + ex * math.sin(ang) + ey * math.cos(ang)))
    d.polygon(pts, fill=fill, outline=edge, width=max(1, int(1.5 * S)))


def tri(d, x, y, ang, fill):
    r = 19 * S
    pts = [(x + r * math.cos(ang), y + r * math.sin(ang)),
           (x + r * 0.75 * math.cos(ang + 2.5), y + r * 0.75 * math.sin(ang + 2.5)),
           (x + r * 0.35 * math.cos(ang + math.pi), y + r * 0.35 * math.sin(ang + math.pi)),
           (x + r * 0.75 * math.cos(ang - 2.5), y + r * 0.75 * math.sin(ang - 2.5))]
    d.polygon(pts, fill=fill, outline=(120, 30, 40), width=S)


def background(world):
    img = Image.new("RGB", (FW * S, FH * S), INK)
    d = ImageDraw.Draw(img)
    for gx in range(T.W):
        for gy in range(T.H):
            d.ellipse([px(gx) - 1.5 * S, px(gy) - 1.5 * S, px(gx) + 1.5 * S, px(gy) + 1.5 * S], fill=GRID)
    # City
    x, y, w, h = T.CITY
    pad = 6 * S
    d.rounded_rectangle([x * CELL * S - pad, y * CELL * S - pad, (x + w) * CELL * S + pad, (y + h) * CELL * S + pad],
                        radius=16 * S, fill=(44, 44, 46), outline=CREAM, width=4 * S)
    # Lair
    x, y, w, h = T.LAIR
    d.rounded_rectangle([x * CELL * S - pad, y * CELL * S - pad, (x + w) * CELL * S + pad, (y + h) * CELL * S + pad],
                        radius=16 * S, fill=(44, 32, 74), outline=LAIR, width=4 * S)
    for gx in range(x, x + w):
        for gy in range(y, y + h):
            d.ellipse([px(gx) - 3 * S, px(gy) - 3 * S, px(gx) + 3 * S, px(gy) + 3 * S], fill=(84, 58, 150))
    d.rounded_rectangle([x * CELL * S - pad, y * CELL * S - pad, (x + w) * CELL * S + pad, (y + h) * CELL * S + pad],
                        radius=16 * S, outline=LAIR, width=4 * S)
    return img


def draw_frame(world, base, f, events, dusk_alpha, glow_layer=True):
    img = base.copy()
    d = ImageDraw.Draw(img, "RGBA")
    t = f / FRAMES_PER_TICK
    ease = t * t * (3 - 2 * t)
    # trees
    for k, (tx, ty) in enumerate(world.trees):
        cx, cy = px(tx), px(ty)
        r = 15 * S
        d.ellipse([cx - r - 4 * S, cy - r - 4 * S, cx + r + 4 * S, cy + r + 4 * S], fill=LEAF_DARK + (90,))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=LEAF)
        for j in range(world.fruit[k]):
            a = j * 2 * math.pi / T.FRUIT + 0.6
            fx, fy = cx + 8 * S * math.cos(a), cy + 8 * S * math.sin(a)
            d.ellipse([fx - 4 * S, fy - 4 * S, fx + 4 * S, fy + 4 * S], fill=FRUIT, outline=(120, 70, 20), width=S)
    # talk pulses
    for (kind, ex, ey, m) in events:
        cx, cy = px(ex), px(ey)
        if kind == "talk":
            col = code_color(m)
            rr = (10 + 70 * ease) * S
            a = int(200 * (1 - t))
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col + (a,), width=4 * S)
        elif kind == "catch":
            rr = (8 + 30 * ease) * S
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=PRED + (int(255 * (1 - t)),), width=4 * S)
        elif kind == "deliver":
            rr = (4 + 16 * ease) * S
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=FRUIT + (int(220 * (1 - t)),), width=3 * S)
    # beans
    for b in world.beans:
        if not b["alive"]:
            continue
        x = b["px"] + (b["x"] - b["px"]) * ease
        y = b["py"] + (b["y"] - b["py"]) * ease
        ang = math.atan2(b["y"] - b["py"], b["x"] - b["px"]) if (b["x"], b["y"]) != (b["px"], b["py"]) else b["heading"]
        cx, cy = px(x), px(y)
        if world.beans_talk and b["sit"] in (T.FOOD, T.PRED):
            col = code_color(b["msg"])
            r = 17 * S
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col + (90,))
        bean_shape(d, cx, cy, ang, BEAN, BEAN_EDGE)
        if b["carry"]:
            d.ellipse([cx - 5 * S, cy - 16 * S, cx + 5 * S, cy - 6 * S], fill=FRUIT, outline=(120, 70, 20), width=S)
    # predators
    for p in world.preds:
        if not p["alive"]:
            continue
        x = p["px"] + (p["x"] - p["px"]) * ease
        y = p["py"] + (p["y"] - p["py"]) * ease
        ang = math.atan2(p["y"] - p["py"], p["x"] - p["px"]) if (p["x"], p["y"]) != (p["px"], p["py"]) else 0
        cx, cy = px(x), px(y)
        d.ellipse([cx - 26 * S, cy - 26 * S, cx + 26 * S, cy + 26 * S], fill=PRED + (45,))
        tri(d, cx, cy, ang, PRED)
        if p["carry"]:
            bean_shape(d, cx - 10 * S * math.cos(ang), cy - 10 * S * math.sin(ang), ang, (170, 130, 80), BEAN_EDGE, 0.7)
    if dusk_alpha > 0:
        ov = Image.new("RGBA", img.size, (10, 14, 40, int(dusk_alpha)))
        img = Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")
    return img.resize((FW, FH), Image.LANCZOS)


def render_video(World, out):
    os.makedirs(out, exist_ok=True)
    fdir = os.path.join(out, "frames")
    os.makedirs(fdir, exist_ok=True)
    w = World(seed=105, n_beans=60, n_preds=5, beans_talk=True)
    bits = []
    for day in range(PRE_DAYS):
        alive = [b for b in w.beans if b["alive"]]
        bits.append([float(np.mean([(int(b["genome"][T.PRED]) >> k) & 1 for b in alive])) for k in range(T.BITS)])
        if len(alive) < 4:
            w.beans = [w.new_bean(w.random_genome()) for _ in range(30)]
        for _ in range(T.TICKS_PER_DAY):
            w.step()
    alive = [b for b in w.beans if b["alive"]]
    meta = dict(trees=w.trees, city=T.CITY, lair=T.LAIR, cell=CELL, bits=bits,
                consistency_pred=T.consistency(alive, T.PRED), consistency_food=T.consistency(alive, T.FOOD),
                pred_code=[int(b["genome"][T.PRED]) for b in alive])
    with open(os.path.join(out, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    while sum(p['alive'] for p in w.preds) < 5:
        w.preds.append(w.new_pred())
    base = background(w)
    n = 0
    stats = []
    for day in range(SHOW_DAYS):
        for tick in range(T.TICKS_PER_DAY):
            w.step()
            ev = list(w.events)
            tk = w.tick if w.tick else T.TICKS_PER_DAY
            for f in range(FRAMES_PER_TICK):
                dusk = 0
                if tk > T.DUSK:
                    dusk = min(110, (tk - T.DUSK + f / FRAMES_PER_TICK) * 14)
                img = draw_frame(w, base, f + 1, ev, dusk)
                img.save(os.path.join(fdir, f"f{n:05d}.png"))
                n += 1
            stats.append(dict(n=n, day=day, tick=tk, talks=sum(1 for e in ev if e[0] == "talk"),
                              catches=sum(1 for e in ev if e[0] == "catch"),
                              beans=sum(1 for b in w.beans if b["alive"])))
    with open(os.path.join(out, "stats.json"), "w") as fh:
        json.dump(stats, fh)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", os.path.join(fdir, "f%05d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow",
                    "-movflags", "+faststart", os.path.join(out, "bean_talk_toy.mp4")], check=True)
    print("frames", n)
