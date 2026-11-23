"""Bean Talk toy prototype (presentation mock-up, not the real simulation).

A small serial Python version of the rules in docs/spec.md, used to make the
visuals for the check-in presentation. Simplifications vs the spec:
  - beans head home at dusk (last ticks of the day) so not everyone starves
  - predators catch on the same or an adjacent cell and move 4 cells, not 5
  - plain numpy RNG, not the counter-based RNG of the real build

Usage:
  python3 toy_sim.py video  OUT_DIR   # frames + mp4 + stills of a few days
  python3 toy_sim.py evolve OUT_DIR   # long headless runs, convergence data
"""
import json
import math
import os
import subprocess
import sys

import numpy as np

# ----------------------------------------------------------------- parameters
W, H = 96, 54
CITY = (W // 2 - 2, H // 2 - 2, 5, 5)          # x, y, w, h
LAIR = (W - 5, H // 2 - 2, 4, 4)
N_TREES = 22
FRUIT = 4
TICKS_PER_DAY = 30
DUSK = 22
BEAN_MOVE, PRED_MOVE = 5, 4
SIGHT, PRED_SIGHT = 7, 7
TALK_RANGE, LISTENERS = 12, 2
BITS = 8
MU = 0.01
FOOD, PRED, CARRY, NOTHING = range(4)
MIN_CODE_DIST = 2   # a bean's four codes must differ by at least this many bits (docs/decisions.md G12)


def in_rect(x, y, r):
    return r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]


def rect_center(r):
    return (r[0] + r[2] / 2 - 0.5, r[1] + r[3] / 2 - 0.5)


def step_toward(x, y, tx, ty, n):
    dx, dy = tx - x, ty - y
    d = max(abs(dx), abs(dy))
    if d == 0:
        return x, y
    k = min(1.0, n / d)
    return int(round(x + dx * k)), int(round(y + dy * k))


def clamp(x, y):
    return min(max(x, 0), W - 1), min(max(y, 0), H - 1)


def hamming(a, b):
    return bin(int(a) ^ int(b)).count("1")


def genome_ok(g):
    return all(hamming(g[i], g[j]) >= MIN_CODE_DIST for i in range(4) for j in range(i + 1, 4))


class World:
    def __init__(self, seed, n_beans=50, n_preds=5, beans_talk=True, ranking="random"):
        self.rng = np.random.default_rng(seed)
        self.beans_talk = beans_talk
        self.ranking = ranking
        rng = self.rng
        self.trees = []
        while len(self.trees) < N_TREES:
            x, y = int(rng.integers(2, W - 2)), int(rng.integers(2, H - 2))
            cx, cy = rect_center(CITY)
            if abs(x - cx) < 9 and abs(y - cy) < 7:
                continue
            if x > W - 12:
                continue
            if any(abs(x - a) + abs(y - b) < 6 for a, b in self.trees):
                continue
            self.trees.append((x, y))
        self.fruit = [FRUIT] * N_TREES
        self.beans = [self.new_bean(self.random_genome()) for _ in range(n_beans)]
        self.preds = [self.new_pred() for _ in range(n_preds)]
        self.store = 0
        self.lair_store = 0
        self.day = 0
        self.tick = 0
        self.events = []      # per-tick visual events
        self.next_id = 0

    def random_genome(self):
        while True:
            g = self.rng.integers(0, 2 ** BITS, 4)
            if genome_ok(g):
                return g

    def mutate(self, parent):
        for _ in range(50):          # redraw mutations that would make two codes too similar
            g = parent.copy()
            for s in range(4):
                for bit in range(BITS):
                    if self.rng.random() < MU:
                        g[s] ^= (1 << bit)
            if genome_ok(g):
                return g
        return parent.copy()

    def spawn_in(self, r):
        return (int(self.rng.integers(r[0], r[0] + r[2])), int(self.rng.integers(r[1], r[1] + r[3])))

    def new_bean(self, genome):
        x, y = self.spawn_in(CITY)
        ang = self.rng.uniform(0, 2 * math.pi)
        return dict(x=x, y=y, px=x, py=y, carry=0, alive=True, genome=np.array(genome),
                    msg=0, sit=NOTHING, heading=ang, brought=0, age=0, flee_from=None)

    def new_pred(self):
        x, y = self.spawn_in(LAIR)
        return dict(x=x, y=y, px=x, py=y, carry=0, alive=True,
                    patrol=int(self.rng.integers(0, N_TREES)), phase=self.rng.uniform(0, 6.28))

    # ------------------------------------------------------------------ tick
    def step(self):
        rng = self.rng
        beans = [b for b in self.beans if b["alive"]]
        preds = [p for p in self.preds if p["alive"]]
        snap_b = [(b["x"], b["y"], b["msg"], b["sit"]) for b in beans]
        snap_p = [(p["x"], p["y"]) for p in preds]
        self.events = []
        dusk = self.tick >= DUSK
        cx, cy = rect_center(CITY)

        # 1-2. decide from the frozen snapshot
        moves_b = []
        for i, b in enumerate(beans):
            x, y = b["x"], b["y"]
            inside = in_rect(x, y, CITY)
            seen_p = [(px, py) for px, py in snap_p
                      if max(abs(px - x), abs(py - y)) <= SIGHT]
            seen_t = [(tx, ty) for k, (tx, ty) in enumerate(self.trees)
                      if self.fruit[k] > 0 and max(abs(tx - x), abs(ty - y)) <= SIGHT]
            target, sit, mode = None, NOTHING, "wander"
            if seen_p and not inside:
                px, py = min(seen_p, key=lambda p: abs(p[0] - x) + abs(p[1] - y))
                sit = PRED
                if max(abs(cx - x), abs(cy - y)) < max(abs(px - x), abs(py - y)) + 3:
                    target, mode = (cx, cy), "home"
                else:
                    target, mode = (x + (x - px) * 3, y + (y - py) * 3), "flee"
            elif b["carry"]:
                sit, target, mode = CARRY, (cx, cy), "home"
            elif dusk:
                target, mode = (cx, cy), "home"
            elif seen_t:
                sit = FOOD
                target = min(seen_t, key=lambda t: abs(t[0] - x) + abs(t[1] - y))
                mode = "tree"
            else:
                heard = self.listen(i, snap_b) if self.beans_talk else []
                for (sx, sy, m) in heard:
                    meaning = int(np.argmin([hamming(m, c) for c in b["genome"]]))
                    if meaning == FOOD:
                        target, mode = (sx, sy), "approach"
                        break
                    if meaning == PRED:
                        target, mode = (x + (x - sx) * 3, y + (y - sy) * 3), "flee_heard"
                        break
            if target is None:
                b["heading"] += rng.normal(0, 0.5)
                if inside:
                    b["heading"] = math.atan2(y - cy, x - cx) + rng.normal(0, 0.6) if (x, y) != (cx, cy) else rng.uniform(0, 6.28)
                target = (x + math.cos(b["heading"]) * 10, y + math.sin(b["heading"]) * 10)
            nx, ny = clamp(*step_toward(x, y, target[0], target[1], BEAN_MOVE))
            if mode == "wander" and (nx, ny) == (x, y):
                b["heading"] += math.pi
            moves_b.append((nx, ny, sit, mode))

        moves_p = []
        for p in preds:
            x, y = p["x"], p["y"]
            # visible beans: outside City; shouting beans are visible from further
            vis = []
            for (bx, by, m, s) in snap_b:
                if in_rect(bx, by, CITY):
                    continue
                r = PRED_SIGHT + (3 if (self.beans_talk and s != NOTHING) else 0)
                if max(abs(bx - x), abs(by - y)) <= r:
                    vis.append((bx, by))
            if p["carry"]:
                t = rect_center(LAIR)
            elif vis:
                t = min(vis, key=lambda q: abs(q[0] - x) + abs(q[1] - y))
            else:
                p["phase"] += 0.35
                tx, ty = self.trees[p["patrol"]]
                t = (tx + 3 * math.cos(p["phase"]), ty + 3 * math.sin(p["phase"]))
            nx, ny = clamp(*step_toward(x, y, t[0], t[1], PRED_MOVE))
            k = PRED_MOVE
            while in_rect(nx, ny, CITY) and k > 0:   # City walls keep hunters out
                k -= 1
                nx, ny = clamp(*step_toward(x, y, t[0], t[1], k))
            moves_p.append((nx, ny))

        # 3. apply together
        for b, (nx, ny, sit, mode) in zip(beans, moves_b):
            b["px"], b["py"] = b["x"], b["y"]
            b["x"], b["y"] = nx, ny
            b["sit"] = sit
            b["msg"] = int(b["genome"][sit]) if self.beans_talk else 0
            if self.beans_talk and sit in (FOOD, PRED):
                self.events.append(("talk", nx, ny, b["msg"]))
            if mode == "flee_heard":
                self.events.append(("react", nx, ny, 0))
        for p, (nx, ny) in zip(preds, moves_p):
            p["px"], p["py"] = p["x"], p["y"]
            p["x"], p["y"] = nx, ny

        # 4. pickups (seeded lottery), deliveries, catches
        order = rng.permutation(len(beans))
        for k in order:
            b = beans[k]
            if b["carry"]:
                continue
            for t, (tx, ty) in enumerate(self.trees):
                if self.fruit[t] > 0 and max(abs(tx - b["x"]), abs(ty - b["y"])) <= 1:
                    self.fruit[t] -= 1
                    b["carry"] = 1
                    self.events.append(("pick", tx, ty, 0))
                    break
        for b in beans:
            if b["carry"] and in_rect(b["x"], b["y"], CITY):
                self.store += b["carry"]
                b["brought"] += b["carry"]
                b["carry"] = 0
                self.events.append(("deliver", b["x"], b["y"], 0))
        for p in rng.permutation(len(preds)):
            p = preds[p]
            if p["carry"]:
                if in_rect(p["x"], p["y"], LAIR):
                    p["carry"] = 0
                    self.lair_store += 1
                continue
            prey = [b for b in beans if b["alive"] and not in_rect(b["x"], b["y"], CITY)
                    and max(abs(b["x"] - p["x"]), abs(b["y"] - p["y"])) <= 1]
            if prey:
                v = prey[int(rng.integers(len(prey)))]
                v["alive"] = False
                p["carry"] = 1
                self.events.append(("catch", v["x"], v["y"], 0))

        self.tick += 1
        if self.tick == TICKS_PER_DAY:
            self.day_end()

    def listen(self, i, snap):
        x, y = snap[i][0], snap[i][1]
        cand = []
        for j, (sx, sy, m, s) in enumerate(snap):
            if j == i or s == NOTHING:
                continue
            d = max(abs(sx - x), abs(sy - y))
            if d <= TALK_RANGE:
                cand.append((d, self.rng.random(), sx, sy, m))
        cand.sort()
        return [(c[2], c[3], c[4]) for c in cand[:LISTENERS]]

    def day_end(self):
        rng = self.rng
        alive = [b for b in self.beans if b["alive"]]
        inside = [b for b in alive if in_rect(b["x"], b["y"], CITY)]
        ins = {id(b) for b in inside}
        for b in alive:
            if id(b) not in ins:
                b["alive"] = False          # out at night: no food
        if self.ranking == "food":
            ranked = sorted(inside, key=lambda b: (-b["brought"], rng.random()))
        else:
            ranked = [inside[k] for k in rng.permutation(len(inside))]
        food = self.store
        fed = []
        for b in ranked:
            if food >= 1:
                food -= 1
                fed.append(b)
            else:
                b["alive"] = False
        kids = []
        for b in fed:
            if food >= 1:
                food -= 1
                kids.append(self.new_bean(self.mutate(b["genome"])))
        self.beans = [b for b in self.beans if b["alive"]] + kids
        for b in self.beans:
            b["brought"] = 0
            b["age"] += 1
        self.store = 0                      # leftovers spoil
        # predators: same rules with the Lair store
        pa = [p for p in self.preds if p["alive"]]
        pf = self.lair_store
        order = [pa[k] for k in rng.permutation(len(pa))]
        pkids = []
        for p in order:
            if pf >= 1:
                pf -= 1
            else:
                p["alive"] = False
        for p in order:
            if p["alive"] and pf >= 1:
                pf -= 1
                pkids.append(self.new_pred())
        self.preds = [p for p in self.preds if p["alive"]] + pkids
        if not self.preds:                  # toy only: keep a minimum of hunters
            self.preds = [self.new_pred() for _ in range(2)]
        self.lair_store = 0
        self.fruit = [FRUIT] * N_TREES
        self.tick = 0
        self.day += 1


# ------------------------------------------------------------------ metrics
def consistency(beans, sit):
    codes = [int(b["genome"][sit]) for b in beans]
    if not codes:
        return float("nan")
    vals, counts = np.unique(codes, return_counts=True)
    mode = vals[np.argmax(counts)]
    return sum(hamming(c, mode) <= 1 for c in codes) / len(codes)


def evolve(out):
    os.makedirs(out, exist_ok=True)
    days = 300
    res = {}
    for label, talk in (("talk", True), ("silent", False)):
        runs = []
        for seed in range(8):
            w = World(seed=100 + seed, n_beans=60, n_preds=5, beans_talk=talk)
            hist, pop, bits = [], [], []
            for d in range(days):
                alive = [b for b in w.beans if b["alive"]]
                hist.append(consistency(alive, PRED))
                pop.append(len(alive))
                if seed == 0:
                    bits.append([float(np.mean([(int(b["genome"][PRED]) >> k) & 1 for b in alive])) if alive else 0.5
                                 for k in range(BITS)])
                if len(alive) < 4:          # toy: refound from the City
                    w.beans = [w.new_bean(w.random_genome()) for _ in range(30)]
                for _ in range(TICKS_PER_DAY):
                    w.step()
            runs.append(dict(consistency=hist, population=pop, bits=bits if seed == 0 else None))
            print(label, seed, "final consistency", round(hist[-1], 2), "pop", pop[-1], flush=True)
        res[label] = runs
    with open(os.path.join(out, "evolve.json"), "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    if sys.argv[1] == "evolve":
        evolve(sys.argv[2])
    else:
        from render import render_video
        render_video(World, sys.argv[2])
