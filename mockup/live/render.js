// Bean Talk "Pixel Lab" renderer.
// Rules (docs/art-style.md): one native pixel grid, Resurrect 64 colours only,
// palette swaps instead of tints, LUT remaps + ordered dither instead of alpha
// gradients, integer positions, per-animation frame timing.
(function (global) {
  'use strict';
  const { P, FOOD, PRED, center } = global.BeanSim;

  const CELL = 6;
  const NW = P.W * CELL, NH = P.H * CELL; // 576 x 324 native

  // Resurrect 64 (Kerrie Lake), https://lospec.com/palette-list/resurrect-64
  const R64 = ['2e222f', '3e3546', '625565', '966c6c', 'ab947a', '694f62', '7f708a', '9babb2', 'c7dcd0', 'ffffff',
    '6e2727', 'b33831', 'ea4f36', 'f57d4a', 'ae2334', 'e83b3b', 'fb6b1d', 'f79617', 'f9c22b', '7a3045',
    '9e4539', 'cd683d', 'e6904e', 'fbb954', '4c3e24', '676633', 'a2a947', 'd5e04b', 'fbff86', '165a4c',
    '239063', '1ebc73', '91db69', 'cddf6c', '313638', '374e4a', '547e64', '92a984', 'b2ba90', '0b5e65',
    '0b8a8f', '0eaf9b', '30e1b9', '8ff8e2', '323353', '484a77', '4d65b4', '4d9be6', '8fd3ff', '45293f',
    '6b3e75', '905ea9', 'a884f3', 'eaaded', '753c54', 'a24b6f', 'cf657f', 'ed8099', '831c5d', 'c32454',
    'f04f78', 'f68181', 'fca790', 'fdcbb0'];
  const hex = (h) => '#' + h;
  const rgbOf = (h) => [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];

  const PAL = {
    outline: '2e222f', grass: '547e64', grassLight: '92a984', grassDark: '374e4a', grassPale: 'b2ba90',
    sand: 'ab947a', sandDark: '966c6c', fruit: 'f79617', mint: '30e1b9', coral: 'e83b3b',
    flowerA: 'fbff86', flowerB: 'ed8099', lairGlowHot: 'f9c22b',
  };

  // 12 gene ramps, each [deep, shadow, mid, light], hue-shifted inside Resurrect 64
  const RAMPS = [
    ['6e2727', 'b33831', 'ea4f36', 'f57d4a'],   // red
    ['9e4539', 'cd683d', 'e6904e', 'fbb954'],   // orange
    ['cd683d', 'f79617', 'f9c22b', 'fbff86'],   // yellow
    ['676633', 'a2a947', 'd5e04b', 'fbff86'],   // lime
    ['165a4c', '239063', '1ebc73', '91db69'],   // green
    ['0b5e65', '0b8a8f', '0eaf9b', '30e1b9'],   // teal
    ['0b8a8f', '0eaf9b', '30e1b9', '8ff8e2'],   // cyan
    ['323353', '4d65b4', '4d9be6', '8fd3ff'],   // blue
    ['45293f', '6b3e75', '905ea9', 'a884f3'],   // purple
    ['6b3e75', '905ea9', 'a884f3', 'eaaded'],   // lilac
    ['753c54', 'a24b6f', 'cf657f', 'ed8099'],   // rose
    ['831c5d', 'c32454', 'f04f78', 'f68181'],   // magenta
  ];
  const NEUTRAL = ['7f708a', '9babb2', 'c7dcd0', 'ffffff'];   // bean body tones in the sprite
  const GENE = RAMPS.map((r) => hex(r[2]));
  const geneIndex = (code) => ((code * 7) ^ (code >> 3)) % RAMPS.length;

  // LUTs: remap each palette colour to a darker / night palette colour
  function nearest(rgb) {
    let best = 0, bd = 1e9;
    R64.forEach((h, i) => { const c = rgbOf(h); const d = (c[0] - rgb[0]) ** 2 * 0.3 + (c[1] - rgb[1]) ** 2 * 0.59 + (c[2] - rgb[2]) ** 2 * 0.11; if (d < bd) { bd = d; best = i; } });
    return rgbOf(R64[best]);
  }
  function makeLUT(fn) {
    const m = new Map();
    R64.forEach((h) => { const c = rgbOf(h); m.set((c[0] << 16) | (c[1] << 8) | c[2], nearest(fn(c))); });
    return m;
  }
  const LUT = {
    dim: makeLUT(([r, g, b]) => [r * 0.42, g * 0.42, b * 0.5]),
    dusk: makeLUT(([r, g, b]) => [r * 0.8, g * 0.68, b * 0.72]),
    night: makeLUT(([r, g, b]) => [r * 0.42, g * 0.5, b * 0.78]),
  };
  const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];

  function loadImage(src) {
    return new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
  }
  async function loadAtlas(name) {
    const S = global.SPRITES && global.SPRITES[name];
    if (!S) return null;
    const img = await loadImage(S.png);
    const rows = [];
    S.meta.frames.forEach((f) => { (rows[f.row] = rows[f.row] || [])[f.col] = f; });
    return { img, rows, meta: S.meta };
  }
  // exact palette swap: neutral body tones -> a gene ramp
  function swapAtlas(img, ramp) {
    const c = document.createElement('canvas'); c.width = img.width; c.height = img.height;
    const x = c.getContext('2d'); x.drawImage(img, 0, 0);
    const d = x.getImageData(0, 0, c.width, c.height);
    const map = new Map(NEUTRAL.map((h, i) => [h, rgbOf(ramp[i])]));
    for (let i = 0; i < d.data.length; i += 4) {
      if (!d.data[i + 3]) continue;
      const h = [d.data[i], d.data[i + 1], d.data[i + 2]].map((v) => v.toString(16).padStart(2, '0')).join('');
      const t = map.get(h);
      if (t) { d.data[i] = t[0]; d.data[i + 1] = t[1]; d.data[i + 2] = t[2]; }
    }
    x.putImageData(d, 0, 0);
    return c;
  }

  class Renderer {
    constructor(canvas, world) {
      this.canvas = canvas; canvas.width = NW; canvas.height = NH;
      this.ctx = canvas.getContext('2d', { willReadFrequently: true }); this.ctx.imageSmoothingEnabled = false;
      this.world = world;
      this.geneMode = true; this.focus = null; this.showHearing = false; this.dimAll = false; this.poofs = [];
    }
    async load() {
      this.bean = await loadAtlas('bean');
      this.props = await loadAtlas('props');
      this.places = await loadAtlas('places');
      this.predAtlas = await loadAtlas('predator');
      this.beanSwaps = RAMPS.map((r) => swapAtlas(this.bean.img, r));
      this.buildGround();
    }
    setWorld(w) { this.world = w; this.buildGround(); this.poofs = []; }

    // flat base + clustered tufts and flowers (no per-tile noise), sand roads with edges
    buildGround() {
      const c = document.createElement('canvas'); c.width = NW; c.height = NH;
      const x = c.getContext('2d');
      const w = this.world;
      let s = 11;
      const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
      const put = (col, px, py, ww = 1, hh = 1) => { x.fillStyle = hex(col); x.fillRect(px, py, ww, hh); };
      put(PAL.grass, 0, 0, NW, NH);
      for (let i = 0; i < 14; i++) {   // lighter patches with a checker-dithered edge
        const cx = rnd() * NW, cy = rnd() * NH, r = 6 + rnd() * 9;
        for (let py = Math.floor(cy - r); py < cy + r; py++) for (let px = Math.floor(cx - r * 1.6); px < cx + r * 1.6; px++) {
          const dd = ((px - cx) / 1.6) ** 2 + (py - cy) ** 2;
          if (dd < (r - 4) ** 2 || (dd < r * r && ((px + py) & 1) === 0)) { if (px >= 0 && py >= 0 && px < NW && py < NH) put(PAL.grassLight, px, py); }
        }
      }
      const tuft = (px, py, col) => { put(col, px, py); put(col, px + 2, py); put(col, px + 1, py + 1); };
      for (let i = 0; i < 60; i++) {   // tufts in clusters
        const cx = Math.floor(rnd() * NW), cy = Math.floor(rnd() * NH);
        for (let k = 0; k < 3 + Math.floor(rnd() * 3); k++) tuft(cx + Math.floor(rnd() * 14) - 7, cy + Math.floor(rnd() * 8) - 4, rnd() < 0.5 ? PAL.grassDark : PAL.grassPale);
      }
      for (let i = 0; i < 24; i++) {
        const fx = Math.floor(rnd() * NW), fy = Math.floor(rnd() * NH);
        put(rnd() < 0.5 ? PAL.flowerA : PAL.flowerB, fx, fy); put(PAL.grassDark, fx, fy + 1);
      }
      const [ccx, ccy] = center(P.CITY);
      const px = (v) => Math.round((v + 0.5) * CELL);
      put(PAL.sand, px(ccx) - 4, px(ccy), 8, NH);
      put(PAL.sand, 0, px(ccy) - 3, NW, 7);
      put(PAL.sandDark, px(ccx) - 5, px(ccy) + 4, 1, NH); put(PAL.sandDark, px(ccx) + 4, px(ccy) + 4, 1, NH);
      put(PAL.sandDark, 0, px(ccy) + 4, NW, 1);
      put(PAL.grassDark, 0, px(ccy) - 4, NW, 1);
      for (let i = 0; i < 90; i++) put(PAL.sandDark, Math.floor(rnd() * NW), px(ccy) - 2 + Math.floor(rnd() * 5));
      if (this.props) {
        const pr = this.props.rows[1];
        for (let i = 0; i < 18; i++) {
          const gx = Math.floor(rnd() * P.W), gy = Math.floor(rnd() * P.H);
          if (w.trees.some(([a, b]) => Math.abs(a - gx) < 4 && Math.abs(b - gy) < 4)) continue;
          if (Math.abs(gy - ccy) < 3 || Math.abs(gx - ccx) < 3) continue;
          if (gx > P.W - 12 && Math.abs(gy - P.H / 2) < 8) continue;
          const f = rnd() < 0.65 ? pr[4] : pr[3];
          x.drawImage(this.props.img, f.x, f.y, f.w, f.h, gx * CELL, gy * CELL, f.w, f.h);
        }
      }
      this.ground = c;
    }

    beanFrame(b, t) {   // per-animation timing
      const R = this.bean.rows;
      const moving = b.x !== b.px || b.y !== b.py;
      if (b.carry) return R[2][Math.floor(t * 4) % 2];
      if (b.mode === 'flee' || b.mode === 'flee_heard' || b.sit === PRED) return R[3][Math.floor(t * 8) % 2];
      if (b.sit === FOOD) return R[4][Math.floor(t * 5) % 2];
      if (moving) return R[1][Math.floor(t * 10) % 4];
      return R[0][Math.floor(t * 2) % 2];
    }
    drawSprite(img, f, cx, by, flip) {
      const x = this.ctx, dx = Math.round(cx - f.w / 2), dy = Math.round(by - f.h);
      if (flip) { x.save(); x.translate(dx * 2 + f.w, 0); x.scale(-1, 1); x.drawImage(img, f.x, f.y, f.w, f.h, dx, dy, f.w, f.h); x.restore(); }
      else x.drawImage(img, f.x, f.y, f.w, f.h, dx, dy, f.w, f.h);
    }
    shadow(cx, by, w) {
      const x = this.ctx; x.fillStyle = hex(PAL.grassDark);
      const l = Math.round(cx - w / 2);
      x.fillRect(l + 1, Math.round(by), w - 2, 1); x.fillRect(l + 2, Math.round(by) + 1, w - 4, 1);
    }
    pixelCircle(cx, cy, r, col, dither) {   // midpoint circle
      const x = this.ctx; x.fillStyle = hex(col);
      let px = r, py = 0, err = 1 - r;
      const plot = (a, b) => { if (!dither || ((a + b) & 1)) x.fillRect(cx + a, cy + b, 1, 1); };
      while (px >= py) {
        plot(px, py); plot(py, px); plot(-py, px); plot(-px, py); plot(-px, -py); plot(-py, -px); plot(py, -px); plot(px, -py);
        py++;
        if (err < 0) err += 2 * py + 1; else { px--; err += 2 * (py - px) + 1; }
      }
    }
    pixelLine(x0, y0, x1, y1, col, dash) {   // Bresenham
      const x = this.ctx; x.fillStyle = hex(col);
      x0 = Math.round(x0); y0 = Math.round(y0); x1 = Math.round(x1); y1 = Math.round(y1);
      const dx = Math.abs(x1 - x0), dy = -Math.abs(y1 - y0), sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
      let err = dx + dy, i = 0;
      for (;;) {
        if (!dash || (i % 4) < 2) x.fillRect(x0, y0, 1, 1);
        if (x0 === x1 && y0 === y1) break;
        const e2 = 2 * err; if (e2 >= dy) { err += dy; x0 += sx; } if (e2 <= dx) { err += dx; y0 += sy; } i++;
      }
    }

    draw(ease, time) {
      const x = this.ctx, w = this.world;
      const px = (v) => (v + 0.5) * CELL;
      const lerp = (a, b) => a + (b - a) * ease;
      x.drawImage(this.ground, 0, 0);

      const C = P.CITY, L = P.LAIR;
      if (this.places) {
        const cf = this.places.rows[2][0], lf = this.places.rows[2][1];
        x.drawImage(this.places.img, cf.x, cf.y, cf.w, cf.h, Math.round((C.x + C.w / 2) * CELL - cf.w / 2), Math.round((C.y + C.h / 2) * CELL - cf.h / 2) + 2, cf.w, cf.h);
        const lx = Math.round((L.x + L.w / 2) * CELL - lf.w / 2) - 4, ly = Math.round((L.y + L.h / 2) * CELL - lf.h / 2);
        x.drawImage(this.places.img, lf.x, lf.y, lf.w, lf.h, lx, ly, lf.w, lf.h);
        if (Math.floor(time * 3) % 2) { x.fillStyle = hex(PAL.lairGlowHot); x.fillRect(lx + Math.round(lf.w * 0.5) + 2, ly + lf.h - 9, 2, 2); }
      }
      const tr = this.props && this.props.rows[1];
      if (tr) w.trees.forEach(([tx, ty], k) => {
        const cx = Math.round(px(tx)), cy = Math.round(px(ty));
        this.drawSprite(this.props.img, w.fruit[k] > 0 ? tr[0] : tr[1], cx, cy + 8, false);
      });

      if (this.showHearing) {
        for (const e of w.events) if (e.kind === 'warned' || e.kind === 'lured') {
          const b = w.beans.find((q) => q.id === e.id); if (!b) continue;
          this.pixelLine(px(lerp(b.px, b.x)), px(lerp(b.py, b.y)) - 6, px(e.fx), px(e.fy) - 6, e.kind === 'warned' ? PAL.coral : PAL.mint, true);
        }
      }
      for (const e of w.events) if (e.kind === 'talk') {   // rings: 3 steps, last one dithered out
        const step = Math.min(2, Math.floor(ease * 3));
        const col = this.geneMode ? RAMPS[geneIndex(e.msg)][3] : PAL.mint;
        this.pixelCircle(Math.round(px(e.x)), Math.round(px(e.y)) - 6, [5, 9, 13][step], col, step === 2);
      }

      const ents = [];
      for (const b of w.beans) if (b.alive) ents.push({ b, y: lerp(b.py, b.y) });
      for (const p of w.preds) if (p.alive) ents.push({ p, y: lerp(p.py, p.y) });
      ents.sort((a, c) => a.y - c.y);
      for (const e of ents) {
        if (e.b) {
          const b = e.b, bx = Math.round(px(lerp(b.px, b.x))), by = Math.round(px(e.y)) + 5;
          const moving = b.x !== b.px || b.y !== b.py;
          const hop = moving ? -[0, 2, 3, 1][Math.floor((time + b.id * 0.37) * 10) % 4] : 0;
          this.shadow(bx, by - 1, 11);
          const img = this.geneMode ? this.beanSwaps[geneIndex(b.genome[PRED])] : this.bean.img;
          this.drawSprite(img, this.beanFrame(b, time + b.id * 0.37), bx, by + hop, b.x < b.px);
        } else {
          const p = e.p, cx = Math.round(px(lerp(p.px, p.x))), cy = Math.round(px(e.y)) + 5;
          this.shadow(cx, cy - 1, 18);
          const pa = this.predAtlas, run = p.x !== p.px || p.y !== p.py;
          const row = p.carry ? pa.rows[3] : run ? pa.rows[1] : pa.rows[0];
          const fps = p.target ? 12 : run ? 8 : 2;
          this.drawSprite(pa.img, row[Math.floor(time * fps) % row.length], cx, cy, p.x < p.px);
        }
      }
      for (const e of w.events) if (e.kind === 'catch') this.poofs.push({ x: Math.round(px(e.x)), y: Math.round(px(e.y)) + 5, t: time });
      this.poofs = this.poofs.filter((q) => time - q.t < 0.45);
      for (const q of this.poofs) this.drawSprite(this.bean.img, this.bean.rows[6][1 + Math.min(2, Math.floor((time - q.t) / 0.15))], q.x, q.y, false);

      // lighting: palette LUT remaps with ordered dither, never alpha overlays
      const tk = w.tick === 0 ? P.TICKS : w.tick;
      let sky = null, skyDither = false;
      if (tk > P.DUSK + 4) sky = LUT.night;
      else if (tk > P.DUSK + 1) sky = LUT.dusk;
      else if (tk > P.DUSK) { sky = LUT.dusk; skyDither = true; }
      let spot = null;
      this.focusPos = null;
      if (this.focus != null) {
        const b = w.beans.find((q) => q.id === this.focus && q.alive);
        if (b) { spot = [Math.round(px(lerp(b.px, b.x))), Math.round(px(lerp(b.py, b.y))) - 3]; this.focusPos = spot; }
      }
      if (this.spotlight === false) spot = null;    // camera zoom slides follow the bean instead of dimming
      if (this.dimAll) sky = LUT.dim, skyDither = false;
      if (sky || spot) this.remap(sky, skyDither, spot);
    }

    remap(sky, skyDither, spot) {
      const d = this.ctx.getImageData(0, 0, NW, NH), a = d.data;
      for (let y = 0, i = 0; y < NH; y++) for (let xx = 0; xx < NW; xx++, i += 4) {
        let lut = null;
        if (sky && (!skyDither || BAYER[y & 3][xx & 3] < 8)) lut = sky;
        if (spot) {
          const dd = Math.sqrt((xx - spot[0]) ** 2 + ((y - spot[1]) * 1.15) ** 2);
          if (dd > 40 || (dd > 32 && BAYER[y & 3][xx & 3] < (dd - 32) * 2)) lut = LUT.dim;
        }
        if (!lut) continue;
        const t = lut.get((a[i] << 16) | (a[i + 1] << 8) | a[i + 2]);
        if (t) { a[i] = t[0]; a[i + 1] = t[1]; a[i + 2] = t[2]; }
      }
      this.ctx.putImageData(d, 0, 0);
    }
  }

  global.BeanRender = { Renderer, GENE, RAMPS, geneIndex, CELL, NW, NH, PAL, R64, NEUTRAL, LUT };
})(window);
