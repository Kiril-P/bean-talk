"""Hand-authored pixel sprites for the animated characters (bean, predator).

Every frame is drawn as a character grid, so outlines, ramps and silhouettes are
exactly consistent between frames. Colours come from Resurrect 64.
The bean body uses four neutral tones that the game swaps for a gene ramp.

Usage: python3 handmade.py OUT_DIR   (writes bean_atlas.png/bean.json, predator_atlas.png/predator.json)
"""
import json
import os
import sys

from PIL import Image

C = {
    '.': None,
    'o': '2e222f',            # outline (darkest palette colour)
    '0': '7f708a',            # body ramp, swapped per gene: deep shadow
    '1': '9babb2',            #   shadow
    '2': 'c7dcd0',            #   mid
    '3': 'ffffff',            #   light
    'e': '2e222f',            # eyes
    'm': 'ae2334',            # open mouth
    's': '8fd3ff',            # sweat drop
    'r': 'f79617', 'R': 'cd683d', 'y': 'fbb954',  # fruit light / shade / shine
    'g': '1ebc73', 'G': '239063',                  # leaf
    'p': '45293f', 'q': '6b3e75', 'Q': '905ea9',   # predator dark / mid / light
    'k': 'cf657f',            # predator inner ear
    'Y': 'f9c22b',            # predator eye
    'w': 'c7dcd0',            # puff (not swapped: drawn from 'w' -> same as mid; poof uses neutral)
}

# ---------------------------------------------------------------- bean, 15 wide
BEAN = [
    "...ooo...ooo...",
    "..o333o.o332o..",
    ".o33333o33332o.",
    "o3333333333322o",
    "o3333333333322o",
    "o3333e333e3322o",
    "o3333e333e3322o",
    "o2333333333221o",
    "o2233333332211o",
    ".o22222222211o.",
    "..o111111111o..",
    "...ooooooooo...",
]
FEET = ["...o1o...o1o...", "...ooo...ooo..."]
FEET_TUCK = ["....oo...oo....", "..............."]
FEET_STEP_A = ["..o1o....o1o...", "..ooo....ooo..."]
FEET_STEP_B = ["...o1o....o1o..", "...ooo....ooo.."]


def drop_rows(rows, which):
    return [r for i, r in enumerate(rows) if i not in which]


def dup_row(rows, i):
    return rows[:i + 1] + [rows[i]] + rows[i + 1:]


def with_face(rows, face):
    rows = list(rows)
    for (y, x, ch) in face:
        rows[y] = rows[y][:x] + ch + rows[y][x + 1:]
    return rows


def pad_to(rows, w):
    return [r.center(w, '.') if len(r) < w else r for r in rows]


FRUIT = ["..gG..", ".oggo.", "oryrro", "orrrRo", "orrRRo", ".oooo."]

idle_a = BEAN + FEET
idle_b = ["." * 15] + drop_rows(BEAN, {4}) + FEET                 # 1-px squash (breathing)
hop_1 = ["." * 15] * 2 + drop_rows(BEAN, {4, 7}) + FEET          # anticipation squash
hop_2 = dup_row(BEAN, 4) + FEET_TUCK                               # stretch in the air
hop_3 = BEAN + FEET_STEP_A
hop_4 = ["." * 15] + drop_rows(BEAN, {4}) + FEET_STEP_B          # landing squash

carry = [r.center(15, '.') for r in FRUIT[:-1]] + BEAN + FEET
carry_b = ["." * 15] + [r.center(15, '.') for r in FRUIT[:-1]] + drop_rows(BEAN, {4}) + FEET

# scared: eyes jump up a row and go 2 wide, mouth drops open
scared_face = [(5, 5, '3'), (6, 5, '3'), (5, 9, '3'), (6, 9, '3'),
               (3, 4, 'e'), (3, 5, 'e'), (4, 4, 'e'), (4, 5, 'e'), (3, 9, 'e'), (3, 10, 'e'), (4, 9, 'e'), (4, 10, 'e'),
               (7, 7, 'm'), (8, 7, 'm')]
scared = [r + ".." for r in with_face(BEAN, scared_face) + FEET_STEP_A]
scared[0] = scared[0][:15] + ".s"
scared[1] = scared[1][:15] + "ss"
scared_b = [r + ".." for r in with_face(BEAN, scared_face) + FEET_STEP_B]
scared_b[1] = scared_b[1][:15] + ".s"
scared_b[2] = scared_b[2][:15] + "ss"

talk_a = with_face(BEAN, [(8, 7, 'm')]) + FEET
talk_b = with_face(BEAN, [(7, 7, 'm'), (8, 7, 'm'), (7, 6, 'm'), (8, 6, 'm')]) + FEET

happy_face = [(5, 5, '3'), (6, 5, '3'), (5, 9, '3'), (6, 9, '3'), (5, 4, 'e'), (5, 6, 'e'), (4, 5, 'e'),
              (5, 8, 'e'), (5, 10, 'e'), (4, 9, 'e')]
eat_a = with_face(BEAN, happy_face) + FEET
eat_b = ["." * 15] + drop_rows(with_face(BEAN, happy_face), {7}) + FEET

POOF1 = ["...ooo.ooo...", "..o333o333o..", ".o333333332o.", "o33333333322o", ".o333333322o.", "..o2223222o..",
         "...ooo.ooo..."]
POOF2 = [".ooo....ooo.", "o332o..o332o", "o322o..o322o", ".ooo.oo.ooo.", ".....o3o....", "......o....."]
POOF3 = ["o.......o", ".3.....3.", "....o....", ".3.....3.", "o.......o"]

BEAN_ROWS = [
    [idle_a, idle_b],
    [hop_1, hop_2, hop_3, hop_4],
    [carry, carry_b],
    [scared, scared_b],
    [talk_a, talk_b],
    [eat_a, eat_b],
    [idle_a, POOF1, POOF2, POOF3],
]

# ---------------------------------------------------------------- predator, 22 wide, faces right
P_BODY = [
    "...............o...o..",
    "..............oko.oko.",
    "oo............oQQQQQo.",
    "oqo...........oQQQQYQo",
    ".oqo...ooooooooQQQQQQQo",
    "..oqoooQQQQQQQQqQQQQooo",
    "...oqQQQQQQQQQQqqqQo...",
    "....oqqqqqqqqqqqqqqo...",
    ".....oppppppppppppo....",
]
LEGS = {
    'stand': ["......op.op....op.op...", "......oo.oo....oo.oo..."],
    'run1':  [".....op....op..op..op..", "....oo.....oo.oo...oo.."],
    'run2':  ["......op..op...op.op...", "......oo..oo...oo.oo..."],
    'run3':  [".......opop.....opop...", ".......oooo.....oooo..."],
    'run4':  ["....op......opop....op.", "...oo.......oooo....oo."],
}
BEAN_IN_MOUTH = [(4, 22, 'o'), (5, 22, '3'), (6, 22, 'o'), (5, 23, 'o')]


def predator(legs, bob=0, tail_up=False, carry=False):
    rows = [r.ljust(24, '.') for r in P_BODY]
    if tail_up:
        rows[2] = "o" + rows[2][1:]
        rows[3] = "oq" + rows[3][2:]
    rows = rows + [l.ljust(24, '.') for l in LEGS[legs]]
    if carry:
        for (y, x, ch) in BEAN_IN_MOUTH:
            rows[y] = rows[y][:x] + ch + rows[y][x + 1:]
    if bob:
        rows = ["." * 24] + rows[:-1] if bob > 0 else rows[1:] + ["." * 24]
    return rows


PRED_ROWS = [
    [predator('stand'), predator('stand', tail_up=True)],
    [predator('run1'), predator('run2', bob=1), predator('run3'), predator('run4', bob=1)],
    [predator('run3', bob=1), predator('run1')],
    [predator('run1', carry=True), predator('run3', bob=1, carry=True)],
]


def build(rows_of_frames, path_prefix):
    frames, pad = [], 2
    y = pad
    meta = []
    for ri, row in enumerate(rows_of_frames):
        x, rh = pad, 0
        for ci, fr in enumerate(row):
            w = max(len(r) for r in fr)
            h = len(fr)
            frames.append((x, y, fr))
            meta.append(dict(row=ri, col=ci, x=x, y=y, w=w, h=h))
            x += w + pad
            rh = max(rh, h)
        y += rh + pad
    W = max(m['x'] + m['w'] for m in meta) + pad
    img = Image.new('RGBA', (W, y), (0, 0, 0, 0))
    px = img.load()
    for (x0, y0, fr) in frames:
        for j, r in enumerate(fr):
            for i, ch in enumerate(r):
                col = C.get(ch)
                if col:
                    px[x0 + i, y0 + j] = tuple(int(col[k:k + 2], 16) for k in (0, 2, 4)) + (255,)
    img.save(path_prefix + '_atlas.png')
    json.dump(dict(px=1, palette='resurrect-64', handmade=True, frames=meta), open(path_prefix + '.json', 'w'), indent=1)
    print(os.path.basename(path_prefix), len(meta), 'frames', img.size)


if __name__ == '__main__':
    out = sys.argv[1]
    build(BEAN_ROWS, os.path.join(out, 'bean'))
    build(PRED_ROWS, os.path.join(out, 'predator'))
