// Bean Talk toy simulation for the check-in deck (old pre-25 Nov model; the Python original was removed).
// Same rules and simplifications; seeded RNG so a run replays the same way.
(function (global) {
  'use strict';

  const P = {
    W: 96, H: 54, TREES: 22, FRUIT: 4, TICKS: 30, DUSK: 22,
    BEAN_MOVE: 5, PRED_MOVE: 4, SIGHT: 7, PRED_SIGHT: 7,
    TALK_RANGE: 12, LISTENERS: 2, BITS: 8, MU: 0.01, MIN_CODE_DIST: 2,
  };
  P.CITY = { x: P.W / 2 - 2, y: P.H / 2 - 2, w: 5, h: 5 };
  P.LAIR = { x: P.W - 5, y: P.H / 2 - 2, w: 4, h: 4 };
  const FOOD = 0, PRED = 1, CARRY = 2, NOTHING = 3;

  function rngFrom(seed) {               // mulberry32
    let a = seed >>> 0;
    const r = () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    r.int = (lo, hi) => lo + Math.floor(r() * (hi - lo));
    r.normal = (s) => s * Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
    r.shuffle = (arr) => { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } return arr; };
    return r;
  }

  const inRect = (x, y, R) => x >= R.x && x < R.x + R.w && y >= R.y && y < R.y + R.h;
  const center = (R) => [R.x + R.w / 2 - 0.5, R.y + R.h / 2 - 0.5];
  const cheb = (ax, ay, bx, by) => Math.max(Math.abs(ax - bx), Math.abs(ay - by));
  const clamp = (x, y) => [Math.min(Math.max(x, 0), P.W - 1), Math.min(Math.max(y, 0), P.H - 1)];
  function stepToward(x, y, tx, ty, n) {
    const dx = tx - x, dy = ty - y, d = Math.max(Math.abs(dx), Math.abs(dy));
    if (d === 0) return [x, y];
    const k = Math.min(1, n / d);
    return [Math.round(x + dx * k), Math.round(y + dy * k)];
  }
  function hamming(a, b) { let v = (a ^ b) >>> 0, c = 0; while (v) { c += v & 1; v >>>= 1; } return c; }

  class World {
    constructor(seed = 105, opts = {}) {
      this.rng = rngFrom(seed);
      this.talk = opts.talk !== false;
      const r = this.rng;
      this.trees = [];
      const [cx, cy] = center(P.CITY);
      while (this.trees.length < P.TREES) {
        const x = r.int(2, P.W - 2), y = r.int(2, P.H - 2);
        if (Math.abs(x - cx) < 9 && Math.abs(y - cy) < 7) continue;
        if (x > P.W - 12) continue;
        if (this.trees.some(([a, b]) => Math.abs(x - a) + Math.abs(y - b) < 6)) continue;
        this.trees.push([x, y]);
      }
      this.fruit = this.trees.map(() => P.FRUIT);
      this.nextId = 0;
      this.beans = [];
      for (let i = 0; i < (opts.beans || 50); i++) this.beans.push(this.newBean(this.randomGenome()));
      this.preds = [];
      for (let i = 0; i < (opts.preds || 5); i++) this.preds.push(this.newPred());
      this.store = 0; this.lairStore = 0; this.day = 0; this.tick = 0;
      this.events = []; this.lastDay = null;
    }
    // a bean's four codes must differ by at least MIN_CODE_DIST bits, or it can't tell its own situations apart
    genomeOk(g) { for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) if (hamming(g[i], g[j]) < P.MIN_CODE_DIST) return false; return true; }
    randomGenome() { for (;;) { const g = [0, 1, 2, 3].map(() => this.rng.int(0, 1 << P.BITS)); if (this.genomeOk(g)) return g; } }
    mutate(parent) {
      for (let k = 0; k < 50; k++) {   // redraw mutations that would make two codes too similar
        const g = parent.map((c) => { let v = c; for (let bit = 0; bit < P.BITS; bit++) if (this.rng() < P.MU) v ^= 1 << bit; return v; });
        if (this.genomeOk(g)) return g;
      }
      return parent.slice();
    }
    spawnIn(R) { return [this.rng.int(R.x, R.x + R.w), this.rng.int(R.y, R.y + R.h)]; }
    newBean(genome) {
      const [x, y] = this.spawnIn(P.CITY);
      return { id: this.nextId++, x, y, px: x, py: y, carry: 0, alive: true, genome,
        msg: 0, sit: NOTHING, mode: 'home', heading: this.rng() * 6.283, brought: 0, heard: null, born: this.day };
    }
    newPred() {
      const [x, y] = this.spawnIn(P.LAIR);
      return { id: this.nextId++, x, y, px: x, py: y, carry: 0, alive: true,
        patrol: this.rng.int(0, P.TREES), phase: this.rng() * 6.28, target: null };
    }

    listen(i, snap) {
      const [x, y] = snap[i];
      const cand = [];
      for (let j = 0; j < snap.length; j++) {
        const s = snap[j];
        if (j === i || s[3] === NOTHING) continue;
        const d = cheb(s[0], s[1], x, y);
        if (d <= P.TALK_RANGE) cand.push([d, this.rng(), s[0], s[1], s[2], s[4]]);
      }
      cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      return cand.slice(0, P.LISTENERS).map((c) => ({ x: c[2], y: c[3], msg: c[4], from: c[5] }));
    }

    step() {
      const r = this.rng;
      const beans = this.beans.filter((b) => b.alive);
      const preds = this.preds.filter((p) => p.alive);
      const snapB = beans.map((b) => [b.x, b.y, b.msg, b.sit, b.id]);
      const snapP = preds.map((p) => [p.x, p.y]);
      this.events = [];
      const dusk = this.tick >= P.DUSK;
      const [cx, cy] = center(P.CITY);

      const movesB = beans.map((b, i) => {
        const x = b.x, y = b.y, inside = inRect(x, y, P.CITY);
        const seenP = snapP.filter(([px, py]) => cheb(px, py, x, y) <= P.SIGHT);
        const seenT = this.trees.filter(([tx, ty], k) => this.fruit[k] > 0 && cheb(tx, ty, x, y) <= P.SIGHT);
        let target = null, sit = NOTHING, mode = 'wander', heard = null;
        if (seenP.length && !inside) {
          const [px, py] = seenP.reduce((a, p) => (Math.abs(p[0] - x) + Math.abs(p[1] - y) < Math.abs(a[0] - x) + Math.abs(a[1] - y) ? p : a));
          sit = PRED;
          if (cheb(cx, cy, x, y) < cheb(px, py, x, y) + 3) { target = [cx, cy]; mode = 'home'; }
          else { target = [x + (x - px) * 3, y + (y - py) * 3]; mode = 'flee'; }
        } else if (b.carry) { sit = CARRY; target = [cx, cy]; mode = 'carry'; }
        else if (dusk) { target = [cx, cy]; mode = 'home'; }
        else if (seenT.length) {
          sit = FOOD;
          target = seenT.reduce((a, t) => (Math.abs(t[0] - x) + Math.abs(t[1] - y) < Math.abs(a[0] - x) + Math.abs(a[1] - y) ? t : a));
          mode = 'tree';
        } else if (this.talk) {
          const h = this.listen(i, snapB);
          for (const s of h) {
            let best = 0, bd = 99;
            b.genome.forEach((c, k) => { const d = hamming(s.msg, c); if (d < bd) { bd = d; best = k; } });
            if (best === FOOD) { target = [s.x, s.y]; mode = 'approach'; heard = s; break; }
            if (best === PRED) { target = [x + (x - s.x) * 3, y + (y - s.y) * 3]; mode = 'flee_heard'; heard = s; break; }
          }
        }
        if (!target) {
          b.heading += r.normal(0.5);
          if (inside) b.heading = (x !== cx || y !== cy) ? Math.atan2(y - cy, x - cx) + r.normal(0.6) : r() * 6.28;
          target = [x + Math.cos(b.heading) * 10, y + Math.sin(b.heading) * 10];
        }
        const [nx, ny] = clamp(...stepToward(x, y, target[0], target[1], P.BEAN_MOVE));
        if (mode === 'wander' && nx === x && ny === y) b.heading += Math.PI;
        return [nx, ny, sit, mode, heard];
      });

      const movesP = preds.map((p) => {
        const x = p.x, y = p.y;
        const vis = [];
        for (const [bx, by, , s] of snapB) {
          if (inRect(bx, by, P.CITY)) continue;
          const rr = P.PRED_SIGHT + (this.talk && s !== NOTHING ? 3 : 0);
          if (cheb(bx, by, x, y) <= rr) vis.push([bx, by]);
        }
        let t;
        p.target = null;
        if (p.carry) t = center(P.LAIR);
        else if (vis.length) {
          t = vis.reduce((a, q) => (Math.abs(q[0] - x) + Math.abs(q[1] - y) < Math.abs(a[0] - x) + Math.abs(a[1] - y) ? q : a));
          p.target = t;
        } else {
          p.phase += 0.35;
          const [tx, ty] = this.trees[p.patrol];
          t = [tx + 3 * Math.cos(p.phase), ty + 3 * Math.sin(p.phase)];
        }
        let [nx, ny] = clamp(...stepToward(x, y, t[0], t[1], P.PRED_MOVE));
        let k = P.PRED_MOVE;
        while (inRect(nx, ny, P.CITY) && k > 0) { k--; [nx, ny] = clamp(...stepToward(x, y, t[0], t[1], k)); }
        return [nx, ny];
      });

      beans.forEach((b, i) => {
        const [nx, ny, sit, mode, heard] = movesB[i];
        b.px = b.x; b.py = b.y; b.x = nx; b.y = ny; b.sit = sit; b.mode = mode; b.heard = heard;
        b.msg = this.talk ? b.genome[sit] : 0;
        if (this.talk && (sit === FOOD || sit === PRED)) this.events.push({ kind: 'talk', x: nx, y: ny, msg: b.msg, sit, id: b.id });
        if (heard) this.events.push({ kind: mode === 'flee_heard' ? 'warned' : 'lured', x: nx, y: ny, fx: heard.x, fy: heard.y, id: b.id });
      });
      preds.forEach((p, i) => { p.px = p.x; p.py = p.y; [p.x, p.y] = movesP[i]; });

      for (const k of r.shuffle(beans.map((_, i) => i))) {
        const b = beans[k];
        if (b.carry) continue;
        for (let t = 0; t < this.trees.length; t++) {
          const [tx, ty] = this.trees[t];
          if (this.fruit[t] > 0 && cheb(tx, ty, b.x, b.y) <= 1) {
            this.fruit[t]--; b.carry = 1; this.events.push({ kind: 'pick', x: tx, y: ty, id: b.id }); break;
          }
        }
      }
      for (const b of beans) {
        if (b.carry && inRect(b.x, b.y, P.CITY)) {
          this.store += b.carry; b.brought += b.carry; b.carry = 0;
          this.events.push({ kind: 'deliver', x: b.x, y: b.y, id: b.id });
        }
      }
      for (const pi of r.shuffle(preds.map((_, i) => i))) {
        const p = preds[pi];
        if (p.carry) { if (inRect(p.x, p.y, P.LAIR)) { p.carry = 0; this.lairStore++; } continue; }
        const prey = beans.filter((b) => b.alive && !inRect(b.x, b.y, P.CITY) && cheb(b.x, b.y, p.x, p.y) <= 1);
        if (prey.length) {
          const v = prey[r.int(0, prey.length)];
          v.alive = false; p.carry = 1;
          this.events.push({ kind: 'catch', x: v.x, y: v.y, id: v.id, by: p.id });
        }
      }
      this.tick++;
      if (this.tick === P.TICKS) this.dayEnd();
    }

    dayEnd() {
      const r = this.rng;
      const alive = this.beans.filter((b) => b.alive);
      const inside = alive.filter((b) => inRect(b.x, b.y, P.CITY));
      const outside = alive.filter((b) => !inRect(b.x, b.y, P.CITY));
      outside.forEach((b) => { b.alive = false; });
      const ranked = r.shuffle(inside.slice());
      let food = this.store;
      const fed = [], starved = [];
      for (const b of ranked) { if (food >= 1) { food--; fed.push(b); } else { b.alive = false; starved.push(b); } }
      const kids = [];
      for (const b of fed) {
        if (food >= 1) {
          food--;
          const g = this.mutate(b.genome);
          const kid = this.newBean(g); kid.parent = b.id; kids.push(kid);
        }
      }
      this.lastDay = { day: this.day, store: this.store, ranked: ranked.map((b) => b.id), fed: fed.map((b) => b.id),
        starved: starved.map((b) => b.id), outside: outside.map((b) => b.id), kids: kids.map((k) => k.parent) };
      this.beans = this.beans.filter((b) => b.alive).concat(kids);
      this.beans.forEach((b) => { b.brought = 0; });
      this.store = 0;
      const pa = r.shuffle(this.preds.filter((p) => p.alive));
      let pf = this.lairStore;
      for (const p of pa) { if (pf >= 1) pf--; else p.alive = false; }
      const pk = [];
      for (const p of pa) if (p.alive && pf >= 1) { pf--; pk.push(this.newPred()); }
      this.preds = this.preds.filter((p) => p.alive).concat(pk);
      if (!this.preds.length) this.preds = [this.newPred(), this.newPred()];
      this.lairStore = 0;
      this.fruit = this.trees.map(() => P.FRUIT);
      this.tick = 0; this.day++;
      if (this.beans.length < 4) for (let i = 0; i < 30; i++) this.beans.push(this.newBean(this.randomGenome()));
    }

    consistency(sit = PRED) {
      const codes = this.beans.filter((b) => b.alive).map((b) => b.genome[sit]);
      if (!codes.length) return 0;
      const counts = new Map(); codes.forEach((c) => counts.set(c, (counts.get(c) || 0) + 1));
      let mode = codes[0], m = 0; counts.forEach((v, k) => { if (v > m) { m = v; mode = k; } });
      return codes.filter((c) => hamming(c, mode) <= 1).length / codes.length;
    }
  }

  global.BeanSim = { World, P, FOOD, PRED, CARRY, NOTHING, inRect, center, hamming };
})(typeof window !== 'undefined' ? window : globalThis);
