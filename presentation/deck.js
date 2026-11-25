// Bean Talk deck: the redesigned model (docs/PROJECT.md), drawn over the old toy simulation in the Pixel Lab style.
// Anything only designed, not built, is stamped on the slide (ND); the background animation is the old toy (toyTag).
// Keys: → / space / click = next step or slide, ← back, N presenter view, P pause, B black screen.
// URL: #5 opens slide 5. ?presenter = speaker notes window. ?capture&slide=N = one still for the PDF.
(async function () {
  'use strict';
  const q = new URLSearchParams(location.search);
  const $ = (id) => document.getElementById(id);
  const NOTES = window.NOTES || [];
  const channel = 'BroadcastChannel' in window ? new BroadcastChannel('beantalk') : null;
  if (q.has('presenter')) return presenter();

  const { World, P, PRED, FOOD, inRect } = BeanSim;
  const { Renderer, GENE, geneIndex, CELL, NW, NH } = BeanRender;
  const stage = $('stage');
  const fit = () => { const s = Math.min(innerWidth / 1920, innerHeight / 1080); stage.style.transform = `scale(${s})`; };
  addEventListener('resize', fit); fit();
  await document.fonts.ready;

  const CAPTURE = q.has('capture');
  const TEAM = [['Ali', 0], ['Declan', 2], ['Javi', 4], ['Kiril', 7], ['Matteo', 9]];   // name, gene colour
  const SECTIONS = [['Model', 1, 6], ['Toy', 7, 8], ['HPC', 9, 11], ['Progress', 12, 13], ['Plan', 14, 15]];
  const RES = window.RESULTS || {};   // toy cluster results, job 36634 (results.js; source summary in data/)
  const TS = RES.experiments && RES.experiments.talk && RES.experiments.silent ? RES.experiments : null;   // talk vs silent, else the old laptop numbers

  const view = $('world'), vctx = view.getContext('2d');
  const R = new Renderer(document.createElement('canvas'), new World(144, { beans: 60, preds: 5 }));
  await R.load();

  // ---------------------------------------------------------------- helpers
  function makeWorld(cfg = {}) {
    const w = new World(cfg.seed ?? 144, { beans: 60, preds: 5, talk: cfg.talk !== false });
    for (let d = 0; d < (cfg.days || 0); d++) { const d0 = w.day; while (w.day === d0) w.step(); }
    // showcase scenes: top the hunters back up at the Lair so every rule is visible
    if (cfg.preds) while (w.preds.filter((p) => p.alive).length < cfg.preds) w.preds.push(w.newPred());
    for (let t = 0; t < (cfg.ticks || 0); t++) w.step();
    return w;
  }
  const TOP = 216;
  const WIN = { x: 96, y: TOP, k: 2 };
  const CAM = { x: 0, y: 0, w: NW, h: NH, k: 2, zoom: 1, snap: true };
  // window at (x,y), world pixels shown at k× ; zoom > 1 shows a 1/zoom crop that follows the focused bean
  function setWin(x, y, k, show = true, zoom = 1) {
    Object.assign(WIN, { x, y, k });
    Object.assign(CAM, { x: 0, y: 0, w: NW / zoom, h: NH / zoom, k: k * zoom, zoom, snap: true });
    $('win').classList.toggle('hidden', !show);
    $('win').style.left = x + 'px'; $('win').style.top = y + 'px';
    view.width = CAM.w; view.height = CAM.h;
    view.style.width = NW * k + 'px'; view.style.height = NH * k + 'px';
    vctx.imageSmoothingEnabled = false;
  }
  // the animation behind the slides is the old rule-based toy, not the new model: say so on every live slide
  function toyTag() {
    if (S && S.dim) return;
    const d = document.createElement('div'); d.className = 'toytag'; d.textContent = 'Animation: old toy model';
    d.style.left = (WIN.x + NW * WIN.k - 16) + 'px'; d.style.top = (WIN.y + NH * WIN.k - 16) + 'px'; d.style.transform = 'translate(-100%, -100%)';
    $('overlay').appendChild(d);
  }
  const std = (zoom = 1) => { setWin(96, TOP, 2, true, zoom); toyTag(); };
  const toScreen = (cx, cy) => [WIN.x + ((cx + 0.5) * CELL - CAM.x) * CAM.k, WIN.y + ((cy + 0.5) * CELL - CAM.y) * CAM.k];
  function setPanel(html, x = 1296, y = TOP, w = 528, h = NH * 2) {   // centred against the world window
    const p = $('panel'); p.innerHTML = html || ''; p.style.left = x + 'px'; p.style.top = y + 'px'; p.style.width = w + 'px'; p.style.height = h ? h + 'px' : 'auto';
    p.classList.toggle('hidden', !html);
  }
  function spriteEl(img, f, scale) {
    const c = document.createElement('canvas'); c.width = f.w; c.height = f.h; c.className = 'sprite';
    c.style.width = f.w * scale + 'px'; c.style.height = f.h * scale + 'px';
    const x = c.getContext('2d'); x.imageSmoothingEnabled = false; x.drawImage(img, f.x, f.y, f.w, f.h, 0, 0, f.w, f.h);
    return c;
  }
  const beanEl = (gene, row = 0, col = 0, scale = 3) => spriteEl(gene == null ? R.bean.img : R.beanSwaps[gene], R.bean.rows[row][col], scale);
  // animated sprites outside the world (team beans, progress walker): redrawn every frame
  let actors = [];
  function actor(gene, rows, scale, fps = 6, offset = 0) {
    const f0 = R.bean.rows[rows[0]][0];
    const c = document.createElement('canvas'); c.width = 24; c.height = 24; c.className = 'sprite';
    c.style.width = 24 * scale + 'px'; c.style.height = 24 * scale + 'px';
    actors.push({ c, gene, rows, fps, offset });
    return c;
  }
  function drawActors(t) {
    actors = actors.filter((a) => a.c.isConnected);
    for (const a of actors) {
      const row = a.rows[Math.floor((t + a.offset) * 0.5) % a.rows.length];
      const frames = R.bean.rows[row];
      const f = frames[Math.floor((t + a.offset) * a.fps) % frames.length];
      const x = a.c.getContext('2d'); x.imageSmoothingEnabled = false; x.clearRect(0, 0, 24, 24);
      x.drawImage(R.beanSwaps[a.gene], f.x, f.y, f.w, f.h, Math.round(12 - f.w / 2), 24 - f.h, f.w, f.h);
    }
  }
  const fill = (id, el) => { const t = $(id); if (t) { t.innerHTML = ''; t.appendChild(el); } };
  function callout(text, cx, cy, cls = '', lift = 44, step) {
    const d = document.createElement('div'); d.className = 'callout ' + cls; d.textContent = text;
    if (step != null) d.dataset.step = step;
    const [sx, sy] = toScreen(cx, cy); d.style.left = sx + 'px'; d.style.top = (sy - lift) + 'px';
    $('overlay').appendChild(d); return d;
  }
  function follow(co, text) {         // keep a speech bubble above the followed bean
    co.textContent = text;
    co.style.left = (WIN.x + (R.focusPos[0] - Math.round(CAM.x)) * CAM.k) + 'px';
    co.style.top = (WIN.y + (R.focusPos[1] - Math.round(CAM.y)) * CAM.k - 14 * CAM.k - 16) + 'px';
  }
  function overlayBox(html, pad = 32, grid = false) {
    const box = document.createElement('div');
    box.style.cssText = `position:absolute;left:${WIN.x + pad}px;top:${WIN.y + pad}px;width:${NW * WIN.k - 2 * pad}px;height:${NH * WIN.k - 2 * pad}px;` +
      (grid ? 'display:grid;grid-template-columns:1fr 1fr;gap:28px' : 'display:flex;flex-direction:column;align-items:center;justify-content:center;gap:28px');
    box.innerHTML = html; $('overlay').appendChild(box); return box;
  }
  const tab = (label, ink = false) => `<span class="tab${ink ? ' ink' : ''}">${label}</span>`;
  const bitsHTML = (code) => Array.from({ length: 8 }, (_, i) => { const on = (code >> (7 - i)) & 1; return `<div class="bit j ${on ? 'on' : ''}">${on}</div>`; }).join('');
  const aliveBeans = (w) => w.beans.filter((b) => b.alive);
  const pct = (v) => Math.round(v * 100) + '%';
  function pixelChart(c, series, span, colours) {
    const x = c.getContext('2d');
    x.fillStyle = '#3e3546'; x.fillRect(0, 0, c.width, c.height);
    x.fillStyle = '#625565'; for (let i = 0; i <= 4; i++) x.fillRect(0, 1 + Math.round(i * (c.height - 3) / 4), c.width, 1);
    series.forEach((hist, si) => {
      x.fillStyle = colours[si]; let py = null;
      hist.forEach((v, i) => { const xx = Math.round(i / span * (c.width - 1)), y = Math.round(c.height - 3 - v * (c.height - 4)); if (py != null) { const a = Math.min(py, y); x.fillRect(xx, a, 1, Math.abs(py - y) + 1); } else x.fillRect(xx, y, 1, 1); py = y; });
    });
  }

  // ---------------------------------------------------------------- slides
  // Each slide: ≤ ~6 lines of text; data-step="n" reveals an element on the n-th click.
  let world, S, idx = 0, acc = 0, paused = false, build = 0, geneOf = new Map();

  // measured on the old toy model, one core (presentation/data/bench.txt)
  const PROFILE = [['Listening: 2 closest', 42], ['Catch check', 17], ['Seeing preds, trees', 13], ['Everything else', 28]];

  // status stamps: everything that only exists on paper is marked on the slide
  const ND = (t = 'Not built yet') => `<span class="nd">${t}</span>`;
  const DN = (t = 'Done') => `<span class="dn">${t}</span>`;
  const EST = (t = 'Estimate') => `<span class="est">${t}</span>`;
  const OLD = (t = 'Old model') => `<span class="old">${t}</span>`;
  const bitsN = (n, on = []) => Array.from({ length: n }, (_, i) => `<div class="bit j ${on.includes(i) ? 'on' : ''}" style="width:26px">${on.includes(i) ? 1 : 0}</div>`).join('');

  const SLIDES = [
    { // 1 ----------------------------------------------------------------- title + question
      title: '', hud: false, world: { days: 60, ticks: 7, preds: 4 }, tps: 2.2,
      enter() {
        setWin(96, 54, 3); toyTag();
        setPanel(`<div class="card dark hl" style="padding:48px 56px 44px">
          <p class="j" style="font-size:224px;line-height:0.8">Bean Talk</p>
          <p class="t" style="margin-top:40px">Can agents learn to <b>cooperate</b> by talking?</p>
          <p class="t soft" style="margin-top:16px">One neural network per bean, as many as the cluster holds</p>
          <div id="team" style="display:flex;justify-content:space-between;margin-top:48px;padding-top:32px;border-top:4px solid var(--line)"></div></div>`, 152, 136, 940, 0);
        TEAM.forEach(([n, g], i) => { const d = document.createElement('div'); d.style.cssText = 'display:flex;flex-direction:column;align-items:center;gap:6px';
          d.appendChild(actor(g, [0, 1, 0, 4], 4, 6, i * 0.7)); d.insertAdjacentHTML('beforeend', `<p class="t soft" style="font-size:52px">${n}</p>`); $('team').appendChild(d); });
      },
    },
    { // 2 ----------------------------------------------------------------- the world
      title: 'A small world, on purpose', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2,
      enter() {
        std();
        const item = (id, name, s) => `<div style="display:flex;align-items:center;gap:24px" data-step="${s}"><div id="${id}" style="flex:none;width:104px;display:flex;justify-content:center"></div><p class="t">${name}</p></div>`;
        setPanel(`<div class="card" style="display:flex;flex-direction:column;gap:24px">${item('i1', 'City: 1 cell, safe', 0)}${item('i2', '33 trees × 5 fruit', 1)}${item('i3', 'Lairs on the edge', 2)}</div>
          <div class="card tabbed" data-step="3">${tab('Derived, not chosen')}<p class="t soft" style="line-height:1.1"><span class="j" style="font-size:72px;color:var(--white)">64</span> × 64 map<br><span class="j" style="font-size:72px;color:var(--white)">26</span> ticks a day</p></div>`);
        fill('i1', spriteEl(R.places.img, R.places.rows[2][0], 2));
        fill('i2', spriteEl(R.props.img, R.props.rows[1][0], 3));
        fill('i3', spriteEl(R.places.img, R.places.rows[2][1], 2));
        const [cx, cy] = BeanSim.center(P.CITY);
        callout('City', cx, cy - 3, '', 44, 0);
        const t = world.trees.slice().sort((a, b) => a[1] - b[1])[3];
        callout('Tree', t[0], t[1] - 2, 'fruit', 44, 1);
        callout('Lair', P.LAIR.x - 1, P.LAIR.y - 2, 'violet', 44, 2);
      },
      hudText: () => `<span>Sizes come from formulas</span>${DN('balance.py works')}`,
    },
    { // 3 ----------------------------------------------------------------- one tick
      title: 'Everyone moves at once', world: { days: 60, ticks: 8, preds: 4 }, tps: 0.45,
      ease: (a) => Math.min(1, Math.max(0, (a - 0.5) * 4)),
      enter() {
        std();
        setPanel(['Read', 'Decide', 'Apply', 'Resolve'].map((t, i) => `<div class="card step" id="st${i}"><span class="j" style="font-size:64px">${i + 1}</span>&nbsp;&nbsp;${t}</div>`).join(''));
      },
      frame() { const ph = Math.min(3, Math.floor(acc * 4)); for (let i = 0; i < 4; i++) $('st' + i).classList.toggle('on', i === ph); },
      hudText: () => `<span>Same result on 1 core or 3 nodes</span>${ND('Test not built')}`,
    },
    { // 4 ----------------------------------------------------------------- the brain
      title: 'A brain for every bean', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        overlayBox(`<div class="flow">
            <div class="card dark tabbed" data-step="0">${tab('Sees')}<p class="t" style="line-height:1.15;font-size:52px">3 trees<br>3 predators<br>3 beans<br>+ what they say</p></div>
            <span class="arrow" data-step="1">›</span>
            <div class="card dark hl tabbed" data-step="1">${tab('Network')}<p class="t" style="line-height:1.15">Its own<br>weights<br><b>+ memory</b></p></div>
            <span class="arrow" data-step="2">›</span>
            <div class="card dark tabbed" data-step="2">${tab('Does')}<p class="t" style="line-height:1.15">Go home<br>Stay<br>Go to #ID<br><b>+ says 13 bits</b></p></div></div>`, 24);
        setPanel(`<div class="card tabbed" data-step="3">${tab('Every tick')}<p class="t" style="line-height:1.1">1 action<br>1 signal<br>No fixed rules</p></div>
          <div class="card" data-step="3"><p class="t soft" style="line-height:1.1">35,546 weights<br>per bean</p></div>`);
      },
      hudText: () => `<span>Memory turns talk into <b>coordination</b></span>${ND()}`,
    },
    { // 5 ----------------------------------------------------------------- IDs and messages
      title: 'Everything has an ID', world: { days: 130, ticks: 6, preds: 4 }, tps: 2.2, hear: true,
      enter() {
        std();
        setPanel(`<div class="card tabbed">${tab('A 13-bit message')}<div class="bits">${bitsN(13, [0, 4, 8])}</div>
            <div style="display:flex;margin-top:8px"><span class="bitlbl" style="width:28px">T</span><span class="bitlbl" style="width:252px">ID</span><span class="bitlbl" style="width:112px">spare</span></div>
            <p class="t soft" style="margin-top:12px;line-height:1.1">Big enough to name<br>any tree or bean</p></div>
          <div class="card hl" data-step="1"><p class="t" style="line-height:1.1">Hear the <b>3 nearest</b>,<br>City included.<br>Meaning is learned</p></div>`);
      },
      hudText: () => `<span>“Everyone to tree 17” is <b>sayable</b></span>${ND()}`,
    },
    { // 6 ----------------------------------------------------------------- learning at night
      title: 'Learning happens at night', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        const rows = [['1', 'Feed', 'Random order; the rest starve', 'fed'], ['2', 'Train', 'Each bean, its own day, PPO', 'kid'], ['3', 'Kids', 'Extra food: exact copies', 'kid']];
        overlayBox(`<div class="card dark tabbed" style="margin:52px 0 0;width:100%">${tab('Every night in the City')}<div class="ladder" style="margin-top:8px">
          ${rows.map(([n, a, d], i) => `<div class="rung" data-step="${i}" style="height:96px"><span class="j rk" style="font-size:72px;color:var(--yellow)">${n}</span><span class="t" style="width:200px">${a}</span><span class="t soft">${d}</span></div>`).join('')}</div></div>`, 32);
        setPanel(`<div class="card tabbed" data-step="3">${tab('Reward')}<p class="t" style="line-height:1.15">+0.5 pick a fruit<br>+0.5 bring it home<br>−0.5 lose it at dusk</p></div>
          <div class="card hl tabbed" data-step="4">${tab('Teamwork')}<p class="t" style="line-height:1.1">Half mine,<br>half the colony's.<br>Talk alone earns 0</p></div>`);
      },
      hudText: () => `<span>By day networks <b>run</b>; at night they <b>learn</b></span>${ND()}`,
    },
    { // 7 ----------------------------------------------------------------- predators
      title: 'Predators never change', world: { days: 60, ticks: 9, preds: 6 }, tps: 2.2,
      enter() {
        std();
        setPanel(`<div class="card tabbed">${tab('Fixed rules')}<p class="t" style="line-height:1.15">Chase the <b>loneliest</b><br>Else circle a tree<br>Faster, same sight</p></div>
          <div class="card tabbed" data-step="1" style="--edge:var(--coral)">${tab('One catch', true)}<p class="t" style="line-height:1.1">Then eats for<br>2 ticks: the group<br>can run</p></div>`);
      },
      hudText: () => `<span>The pressure stays fixed; only <b>beans</b> learn</span>${ND()}`,
    },
    { // 8 ----------------------------------------------------------------- old toy: talking vs silent (a live race)
      title: 'Old toy: talking vs silent', tps: 60, ab: true, capDays: 110,
      enter() {
        setWin(96, TOP, 2, false);
        this.worlds = [makeWorld({ days: 0 }), makeWorld({ days: 0, talk: false })];
        this.hist = [[], []];
        this.rs = this.worlds.map((w) => { const c = document.createElement('canvas'); const r = new Renderer(c, w); Object.assign(r, { bean: R.bean, props: R.props, places: R.places, predAtlas: R.predAtlas, beanSwaps: R.beanSwaps }); r.buildGround(); return r; });
        const m = $('minis'); m.innerHTML = '';
        this.views = [0, 1].map((i) => { const d = document.createElement('div'); d.className = 'mini'; d.style.left = (96 + i * 600) + 'px'; d.style.top = TOP + 'px';
          const c = document.createElement('canvas'); c.width = 288; c.height = 324; c.style.width = '576px'; c.style.height = '648px'; d.appendChild(c); m.appendChild(d); return c; });
        ['Talking', 'Silent'].forEach((t, i) => { const d = document.createElement('div'); d.className = 'callout flat ' + (i ? 'coral' : ''); d.textContent = t; d.style.left = (96 + i * 600 + 288) + 'px'; d.style.top = (TOP + 84) + 'px'; $('overlay').appendChild(d); });
        setPanel(`<div class="row"><div class="card tabbed" style="padding:24px">${tab('Talk')}<p class="j num" id="a0" style="font-size:104px">0%</p></div>
          <div class="card tabbed" style="padding:24px;--edge:var(--coral)">${tab('Silent', true)}<p class="j num" id="a1" style="font-size:104px">0%</p></div></div>
          <div class="card"><canvas id="race" width="116" height="44" style="width:448px;height:176px;image-rendering:pixelated;display:block"></canvas></div>
          <div class="card hl tabbed" data-step="1">${tab(`${TS ? TS.talk.n : 8} runs, SciTech`)}<p class="t" style="line-height:1.1"><b>${TS ? pct(TS.talk.agree_pred.mean) : '59%'}</b> vs ${TS ? pct(TS.silent.agree_pred.mean) : '48%'} agree<br>Drift does it too</p></div>`, 1312, TOP, 512);
      },
      stepAll() {
        const d0 = this.worlds[0].day;
        this.worlds.forEach((w) => w.step());
        if (this.worlds[0].day !== d0) { this.worlds.forEach((w, i) => this.hist[i].push(w.consistency(PRED))); if ($('race')) pixelChart($('race'), this.hist, 160, ['#30e1b9', '#f68181']); }
        if (this.worlds[0].day > 160) this.enter();
      },
      drawAll(ease, t) {
        this.rs.forEach((r, i) => { r.draw(ease, t); const v = this.views[i].getContext('2d'); v.imageSmoothingEnabled = false; v.drawImage(r.canvas, 144, 0, 288, 324, 0, 0, 288, 324); });
        this.worlds.forEach((w, i) => { $('a' + i).textContent = pct(w.consistency(PRED)); });
      },
      hudText() { return `${OLD()}<span>Talking cost lives: <b>${TS ? Math.round(TS.talk.beans.mean) + ' vs ' + Math.round(TS.silent.beans.mean) : '48 vs 68'}</b> beans</span>`; },
    },
    { // 9 ----------------------------------------------------------------- first cluster runs (numbers come from results.js)
      title: 'Why we changed the question', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        const E = RES.experiments || {};
        const val = (k) => (E[k] ? E[k].intel.mean : 0);
        const rows = [['talk', 'Talking'], ['silent', 'Silent'], ['mu_low', 'Few mutations'], ['mu_high', 'Many mutations']];
        const chance = E.talk ? pct(E.talk.intel_day0) : '?';
        overlayBox(`<div class="card dark tabbed" style="margin:52px 0 0;width:100%">${tab('Old toy on SciTech: beans that understand each other')}
          <div class="ladder" style="margin-top:8px">${rows.map(([k, l], i) => `<div class="rung" data-step="${i}" style="height:96px">
            <span class="t" style="width:400px">${l}</span>
            <div class="bar" style="width:${Math.round(val(k) * 440)}px;background:${k === 'silent' ? 'var(--coral)' : 'var(--mint)'}"></div>
            <span class="j" style="font-size:80px;margin-left:auto">${pct(val(k))}</span></div>`).join('')}</div>
          <p class="t soft" style="margin-top:20px">Day 0, random codes: ${chance}</p></div>`, 32);
        setPanel(`<div class="card tabbed">${tab(`${Object.values(E).reduce((a, e) => a + e.n, 0)} runs`)}<p class="t" style="line-height:1.15">Slurm job array<br>12 at a time</p><p style="margin-top:12px">${DN()}</p></div>
          <div class="card hl tabbed" data-step="4">${tab('Lesson')}<p class="t" style="line-height:1.1">Fixed rules can't<br>use what they hear.<br><b>So: learning beans</b></p></div>`);
      },
      hudText: () => `${OLD()}<span>Last 50 of <b>300 days</b> · 12 seeds each</span>`,
    },
    { // 10 ---------------------------------------------------------------- why HPC
      title: 'Why this needs a cluster', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        const rows = [['1', '165', '26'], ['16', '2,610', '103'], ['256', '41,795', '410']];
        overlayBox(`<div class="card dark tabbed" style="margin:52px 0 0;width:100%">${tab('Same density, bigger world')}
          <div class="ladder" style="margin-top:8px"><div class="rung" style="height:72px;background:none"><span class="t soft" style="width:240px">Scale</span><span class="t soft" style="width:340px">Beans (max)</span><span class="t soft">Ticks a day</span></div>
          ${rows.map(([a, b, c], i) => `<div class="rung" data-step="${i}" style="height:96px"><span class="j" style="width:240px;font-size:80px">×${a}</span><span class="j" style="width:340px;font-size:80px;color:var(--mint)">${b}</span><span class="j" style="font-size:80px">${c}</span></div>`).join('')}</div>
          <p class="t soft" style="margin-top:16px">From balance.py ${DN('Computed')}</p></div>`, 32);
        setPanel(`<div class="card tabbed" data-step="3">${tab('Per bean, per tick')}<p class="t" style="line-height:1.1">~70,000 flops to act<br>Several × that<br>to train at night</p><p style="margin-top:12px">${EST()}</p></div>
          <div class="card tabbed" data-step="4">${tab('Runs needed')}<p class="t" style="line-height:1.1">5 experiments<br>× 30 seeds<br>+ scaling runs</p></div>`);
      },
      hudText: () => `<span>Many brains, long days, <b>many runs</b></span>`,
    },
    { // 11 ---------------------------------------------------------------- how we split the work
      title: 'How we split the work', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        const tools = [['MPI', 'Beans split by ID<br>over ranks, nodes'], ['OpenMP', 'Threads over beans:<br>sense, act, move'], ['CUDA', 'Our own kernel:<br>every brain at once'], ['LibTorch', 'Night training,<br>chunks of 32 beans']];
        overlayBox(tools.map(([n, why], i) => `<div class="card dark" data-step="${i}" style="margin:0;display:flex;flex-direction:column;justify-content:center;gap:14px;padding:24px 32px"><p class="j" style="font-size:96px;line-height:0.8;color:var(--mint)">${n}</p><p class="t">${why}</p></div>`).join(''), 32, true);
        setPanel(`<div class="card tabbed" data-step="4">${tab('Then')}<p class="t" style="line-height:1.1">Map strips with<br>halo exchange,<br>as in Practice 2</p></div>
          <div class="card tabbed" data-step="4">${tab('Baseline')}<p class="t" style="line-height:1.1">Serial C++, 1 rank,<br>1 thread: the<br>bit-for-bit reference</p></div>`);
      },
      hudText: () => `<span>Every network is separate: <b>nothing to lock</b></span>${ND('None built yet')}`,
    },
    { // 12 ---------------------------------------------------------------- the cluster
      title: 'The cluster we have', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        const nodes = [['fortran', '756 GB', '2 GPUs'], ['haskell', '406 GB', '2 GPUs'], ['julia', '515 GB', '1 GPU']];
        overlayBox(`<div class="card dark tabbed" style="margin:52px 0 0;width:100%">${tab('SciTech, from our probe job')}<div class="ladder" style="margin-top:8px">
          ${nodes.map(([n, m, g], i) => `<div class="rung" data-step="${i}" style="height:96px"><span class="t" style="width:230px">${n}</span><span class="t soft" style="width:300px;white-space:nowrap">256 cores</span><span class="t soft" style="width:180px">${m}</span><span class="t soft" style="white-space:nowrap">${g}</span></div>`).join('')}</div>
          <p class="t soft" style="margin-top:16px">AMD EPYC 9755 · RTX 6000 ${DN('Probed')}</p></div>`, 32);
        setPanel(`<div class="card tabbed" data-step="3">${tab('Ran on it')}<p class="t" style="line-height:1.1">Env probe<br>108-run toy array</p><p style="margin-top:12px">${DN()}</p></div>
          <div class="card tabbed" data-step="4" style="--edge:var(--coral)">${tab('Next on it', true)}<p class="t" style="line-height:1.1">LibTorch test job<br>Pin modules</p><p style="margin-top:12px">${ND('Not done')}</p></div>`);
      },
      hudText: () => `<span>768 cores across <b>3 nodes</b></span>`,
    },
    { // 13 ---------------------------------------------------------------- first measurements: toy profile
      title: 'First measurement: toy profile', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        const rows = PROFILE.map(([n, v], i) => `<div style="display:flex;align-items:center;gap:24px;width:100%">
            <p class="t" style="width:520px;font-size:56px;${i === 3 ? 'color:var(--grey)' : ''}">${n}</p>
            <div style="width:${Math.round(v / 42 * 360)}px;height:52px;background:${i === 3 ? 'var(--line)' : i === 0 ? 'var(--coral)' : 'var(--mint)'}"></div>
            <span class="j" style="font-size:64px;line-height:1">${v}%</span></div>`).join('');
        overlayBox(`<p class="lbl" style="align-self:flex-start">Profile: 800 beans, old toy, 1 core</p>${rows}
          <p class="t" data-step="1" style="align-self:flex-start;color:var(--yellow)">~70% is “who is near me?”</p>`);
        setPanel(`<div class="card hl tabbed" data-step="2">${tab('Fix')}<p class="t" style="line-height:1.1">Cell grid: check<br>9 cells, not<br>every bean</p><p style="margin-top:12px">${ND()}</p></div>
          <div class="card tabbed" data-step="3" style="--edge:var(--coral)">${tab('Still missing', true)}<p class="t" style="line-height:1.1">Any C++ timing,<br>speedup, scaling</p></div>`);
      },
      hudText: () => `${OLD('Old toy')}<span>Twice the beans: <b>4×</b> the work (n²)</span>`,
    },
    { // 14 ---------------------------------------------------------------- status
      title: 'Where we are today', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        overlayBox(`<div class="card dark hl tabbed" style="margin:52px 0 0">${tab('Done')}<p class="t" style="line-height:1.15">Full design + rules<br>Balance calculator<br>Configs, repo layout<br>Cluster probe<br>Old toy on SciTech</p></div>
          <div class="card dark tabbed" data-step="1" style="margin:52px 0 0;--edge:var(--coral)">${tab('Not built yet', true)}<p class="t" style="line-height:1.15">Bean network + PPO<br>Serial C++<br>OpenMP · MPI<br>CUDA kernel<br>Any experiment</p></div>`, 32, true);
        setPanel(`<div class="card tabbed" data-step="2">${tab('Design docs')}<p class="t" style="line-height:1.1">Project<br>Implementation<br>Balancing<br>What can change</p></div>
          <div class="card" data-step="2"><p class="t soft" style="line-height:1.1">Same spec for<br>all five of us</p></div>`);
      },
      hudText: () => `<span>Design is <b>done</b>; code starts now</span>`,
    },
    { // 15 ---------------------------------------------------------------- plan + who does what
      title: 'Plan to 15 December', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true,
      enter() {
        std();
        const plan = [['27 Nov', 'LibTorch test, prototype', 'All'], ['1 Dec', 'Serial C++ + training', 'Ali'], ['4 Dec', 'OpenMP + cell grid', 'Declan'], ['8 Dec', 'MPI, 1 vs 2 nodes', 'Matteo'], ['10 Dec', 'CUDA kernel', 'Kiril'], ['12 Dec', 'Experiments', 'Javi']];
        overlayBox(plan.map(([d, t, o], i) => `<div class="card dark" data-step="${Math.min(i, 5)}" style="margin:0;width:100%;display:flex;align-items:center;gap:24px;padding:4px 24px"><p class="j" style="width:170px;font-size:60px;line-height:1;color:var(--yellow)">${d}</p><p class="t" style="flex:1;font-size:56px">${t}</p><p class="t soft" style="width:150px;font-size:56px">${o}</p></div>`).join(''), 16);
        setPanel(`<div class="card tabbed" data-step="5">${tab('15 Dec')}<p class="t" style="line-height:1.1">Report, slides,<br>video, EuroHPC</p></div>
          <div class="card" data-step="5"><p class="t soft" style="line-height:1.1">None started</p><p style="margin-top:12px">${ND('Not done')}</p></div>`);
      },
      hudText: () => `<span>Each step is <b>measured</b> against the serial baseline</span>`,
    },
    { // 16 ---------------------------------------------------------------- open questions
      title: 'Still open', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true, hud: false,
      enter() {
        std();
        const qs = [['The model', 'Is a network per bean OK?'], ['The brief', 'Final requirements?'], ['LibTorch', 'Will it run on SciTech?'], ['Predators', 'Eat for 1 tick or 2?']];
        overlayBox(qs.map(([t, qq], i) => `<div class="card dark tabbed" data-step="${i}" style="margin:52px 0 0;--edge:var(--yellow)">${tab(`${i + 1} · ${t}`, true)}<p class="t" style="margin-top:4px">${qq}</p></div>`).join(''), 32, true);
        setPanel(`<div class="card hl tabbed" data-step="4">${tab('And')}<p class="t" style="line-height:1.15">Is this plan<br>enough for<br>15 December?</p></div>`);
      },
    },
    { // 17 ---------------------------------------------------------------- thanks
      title: '', world: { days: 60, ticks: 9, preds: 4 }, tps: 2.2, dim: true, hud: false,
      enter() {
        setWin(96, 54, 3);
        const box = overlayBox(`<p class="j" style="font-size:240px;line-height:0.8">Thanks!</p>
          <p class="t" style="font-size:72px;color:var(--mint)">Questions?</p>
          <div id="cast" style="display:flex;gap:56px;margin-top:24px"></div>`);
        TEAM.forEach(([n, g], i) => { const d = document.createElement('div'); d.style.cssText = 'display:flex;flex-direction:column;align-items:center;gap:8px';
          d.appendChild(actor(g, [1, 4, 5, 0], 6, 8, i * 0.4)); d.insertAdjacentHTML('beforeend', `<p class="t">${n}</p>`); $('cast').appendChild(d); });
        setPanel('');
      },
    },
  ];

  // ---------------------------------------------------------------- engine
  function enterSlide(i) {
    if (S && S.exit) S.exit();
    idx = Math.max(0, Math.min(SLIDES.length - 1, i)); S = SLIDES[idx];
    $('overlay').innerHTML = ''; $('minis').innerHTML = ''; actors = [];
    if (!S.ab) {
      world = makeWorld(Object.assign({}, S.world)); R.setWorld(world);
      R.geneMode = true; R.showHearing = !!S.hear; R.dimAll = !!S.dim; R.focus = null; R.spotlight = !S.zoom;
      geneOf = new Map(world.beans.map((b) => [b.id, b.genome[PRED]]));
    }
    $('head').classList.toggle('hidden', !S.title);
    $('hud').classList.toggle('hidden', S.hud === false);
    acc = 0;
    S.enter && S.enter();
    S.maxStep = Math.max(0, ...[...document.querySelectorAll('#stage [data-step]')].map((e) => +e.dataset.step));
    if (CAPTURE && S.capDays) for (let d = 0; d < S.capDays * 30; d++) { if (S.ab) S.stepAll(); else stepWorld(); }
    if (S.focus) pickFocus();
    build = 0; applyBuild(false);
    progress();
    typeTitle(S.title);
    if (!CAPTURE) history.replaceState(null, '', '#' + (idx + 1));
    post();
  }
  function applyBuild(animate) {
    document.querySelectorAll('#stage [data-step]').forEach((el) => {
      const pend = +el.dataset.step > build;
      if (!pend && el.classList.contains('pending') && animate) { el.classList.remove('shown'); void el.offsetWidth; el.classList.add('shown'); }
      el.classList.toggle('pending', pend);
    });
  }
  function next() { if (busy) return; if (build < S.maxStep) { build++; applyBuild(true); post(); } else go(idx + 1); }
  function prev() { if (busy) return; go(idx - 1); }

  // pixel dissolve between slides: ordered-dither cover, swap, uncover (≈ 300 ms)
  const wipe = $('wipe'), wctx = wipe.getContext('2d');
  const BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
  let busy = false;
  function dither(level) {   // level 0..16 cells covered per 4x4
    wctx.clearRect(0, 0, 240, 135); wctx.fillStyle = '#2e222f';
    for (let y = 0; y < 135; y++) for (let x = 0; x < 240; x++) if (BAYER[y & 3][x & 3] < level) wctx.fillRect(x, y, 1, 1);
  }
  function go(i) {
    const target = Math.max(0, Math.min(SLIDES.length - 1, i));
    if (target === idx || busy) return;
    if (CAPTURE) return enterSlide(target);
    busy = true;
    // timer-driven (not requestAnimationFrame) so a throttled tab can never leave it stuck
    const t0 = performance.now(), half = 150;
    let swapped = false;
    const tick = () => {
      const e = performance.now() - t0;
      if (e < half) { dither(Math.ceil(e / half * 16)); setTimeout(tick, 16); }
      else if (e < half * 2) {
        if (!swapped) { swapped = true; dither(16); enterSlide(target); }
        dither(16 - Math.ceil((e - half) / half * 16)); setTimeout(tick, 16);
      } else { wctx.clearRect(0, 0, 240, 135); busy = false; }
    };
    tick();
  }
  let titleTimer = null;
  function typeTitle(t) {   // title types in over ~320 ms (timer-driven, independent of the render loop)
    clearInterval(titleTimer);
    if (CAPTURE || !t) { $('title').textContent = t; return; }
    let n = 0; $('title').textContent = '';
    titleTimer = setInterval(() => { n += Math.max(1, Math.ceil(t.length / 12)); $('title').textContent = t.slice(0, n); if (n >= t.length) clearInterval(titleTimer); }, 27);
  }

  // section progress bar with a walking bean in the current section
  function progress() {
    const p = $('progress'); p.classList.toggle('hidden', idx === 0 || idx === SLIDES.length - 1);
    if (!p.children.length) SECTIONS.forEach(([n]) => { const s = document.createElement('div'); s.className = 'seg'; s.innerHTML = `<span>${n}</span>`; p.appendChild(s); });
    [...p.children].forEach((s, k) => {
      const [, a, b] = SECTIONS[k];
      s.classList.toggle('on', idx >= a && idx <= b); s.classList.toggle('done', idx > b);
      const w = s.querySelector('.walker'); if (w) w.remove();
      if (idx >= a && idx <= b) {
        const c = actor(7, [1], 3, 10, 0); c.classList.add('walker');
        s.appendChild(c);
      }
    });
  }

  function pickFocus() {
    const cand = aliveBeans(world).filter((b) => !inRect(b.x, b.y, P.CITY));
    const pref = cand.filter((b) => b.mode === 'tree' || b.mode === 'approach' || b.mode === 'carry');
    const pool = pref.length ? pref : cand.length ? cand : aliveBeans(world);
    const b = pool[Math.floor(pool.length / 2)]; R.focus = b ? b.id : null; CAM.snap = true;
  }
  function stepWorld() {
    const d0 = world.day;
    world.beans.forEach((b) => geneOf.set(b.id, b.genome[PRED]));
    world.step();
    if (S.onStep) S.onStep(d0);
    if (S.focus && !world.beans.some((b) => b.id === R.focus && b.alive)) pickFocus();
  }
  function updateCamera() {   // follow the focused bean, eased, clamped to the map
    if (CAM.zoom === 1 || !R.focusPos) return;
    const tx = Math.max(0, Math.min(NW - CAM.w, R.focusPos[0] - CAM.w / 2)), ty = Math.max(0, Math.min(NH - CAM.h, R.focusPos[1] - CAM.h / 2));
    if (CAM.snap) { CAM.x = tx; CAM.y = ty; CAM.snap = false; } else { CAM.x += (tx - CAM.x) * 0.12; CAM.y += (ty - CAM.y) * 0.12; }
  }
  function hud() {
    const h = $('hud'); if (S.hud === false) return;
    h.innerHTML = S.hudText ? S.hudText() : `<span>Day <b>${world.day}</b></span><span>Beans <b>${aliveBeans(world).length}</b></span><span>Predators <b>${world.preds.filter((p) => p.alive).length}</b></span>`;
  }
  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    if (!paused && !CAPTURE) acc += dt * S.tps;
    let n = 0;
    while (acc >= 1 && n < 400) { acc -= 1; if (S.ab) S.stepAll(); else stepWorld(); n++; }
    const t = now / 1000;
    const ease = S.tps > 20 ? 1 : S.ease ? S.ease(acc) : acc;
    if (S.ab) S.drawAll(ease, t);
    else {
      R.draw(ease, t); if (S.after) S.after();
      updateCamera();
      vctx.drawImage(R.canvas, Math.round(CAM.x), Math.round(CAM.y), CAM.w, CAM.h, 0, 0, CAM.w, CAM.h);
      if (S.frame) S.frame();
    }
    drawActors(t);
    hud();
    if (!CAPTURE) requestAnimationFrame(frame);
  }

  // presenter sync
  // two links to the presenter window: BroadcastChannel, plus direct postMessage to the window we opened (works from file://)
  let presenterWin = null;
  function post() {
    if (CAPTURE) return;
    const m = { idx, build, max: S.maxStep, total: SLIDES.length };
    if (channel) channel.postMessage(m);
    if (presenterWin && !presenterWin.closed) presenterWin.postMessage(m, '*');
  }
  const onCmd = (m) => { if (!m || !m.cmd) return; if (m.cmd === 'next') next(); if (m.cmd === 'prev') prev(); if (m.cmd === 'hello') post(); };
  if (channel) channel.onmessage = (e) => onCmd(e.data);
  addEventListener('message', (e) => onCmd(e.data));

  addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') next();
    if (e.key === 'ArrowLeft' || e.key === 'PageUp') prev();
    if (e.key === 'p' || e.key === 'P') paused = !paused;
    if (e.key === 'n' || e.key === 'N') { presenterWin = window.open('index.html?presenter', 'beantalk-presenter', 'width=1200,height=800'); setTimeout(post, 800); }
    if (e.key === 'b' || e.key === 'B') stage.style.visibility = stage.style.visibility === 'hidden' ? '' : 'hidden';
  });
  addEventListener('click', () => next());

  const start = CAPTURE ? +(q.get('slide') || 1) - 1 : (+(location.hash.slice(1)) || 1) - 1;
  enterSlide(start);
  if (CAPTURE) {
    for (let i = 0; i < (+(q.get('t') || S.capT || 3)); i++) { if (S.ab) S.stepAll(); else stepWorld(); }
    build = S.maxStep; applyBuild(false);
    if (S.celebrate && world.consistency(PRED) >= 0.7) S.celebrate();
    acc = idx === 2 ? 0.6 : 0.5;
    frame(performance.now());
    document.body.dataset.ready = '1';
  } else requestAnimationFrame(frame);

  // ---------------------------------------------------------------- presenter window
  function presenter() {
    document.title = 'Bean Talk · presenter';
    document.body.innerHTML = `<div style="position:fixed;inset:0;background:#2e222f;color:#fff;font-family:'VT323',monospace;display:grid;grid-template-rows:auto 1fr auto;padding:32px 40px;gap:20px">
      <div style="display:flex;justify-content:space-between;align-items:baseline;font-size:44px;color:#9babb2"><span id="pn">Waiting for the deck…</span><span><span id="pt" style="color:#30e1b9;font-size:72px">0:00</span> / 10:00 · <span id="pc"></span></span></div>
      <div style="overflow:auto"><p id="ps" style="font-size:44px;color:#f9c22b"></p><p id="ptitle" style="font-family:'Jersey 10';font-size:72px;margin:8px 0 16px"></p><p id="pnotes" style="font-family:system-ui,sans-serif;font-size:34px;line-height:1.45;color:#ffffff;max-width:1100px"></p></div>
      <div style="font-size:40px;color:#9babb2">Next: <span id="pnext" style="color:#c7dcd0"></span><br><span style="font-size:30px">→ / space next · ← back · T reset timer</span></div></div>`;
    let state = null, t0 = null;
    const show = () => {
      if (!state) return;
      const n = NOTES[state.idx] || {}, nx = NOTES[state.idx + 1];
      $('pn').textContent = `Slide ${state.idx + 1} / ${state.total}` + (state.max ? ` · click ${state.build} of ${state.max}` : '');
      $('ps').textContent = n.speaker || ''; $('ptitle').textContent = n.title || ''; $('pnotes').textContent = n.text || '';
      $('pnext').textContent = nx ? `${nx.title} (${nx.speaker})` : 'End';
    };
    const onState = (d) => { if (d && d.idx != null) { state = d; if (t0 == null && state.idx > 0) t0 = Date.now(); show(); } };
    const send = (m) => { if (channel) channel.postMessage(m); if (window.opener) window.opener.postMessage(m, '*'); };
    if (channel) channel.onmessage = (e) => onState(e.data);
    addEventListener('message', (e) => onState(e.data));
    send({ cmd: 'hello' });
    setInterval(() => {
      const s = t0 ? Math.floor((Date.now() - t0) / 1000) : 0;
      $('pt').textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`; $('pt').style.color = s > 600 ? '#f68181' : '#30e1b9';
      $('pc').textContent = new Date().toTimeString().slice(0, 5);
    }, 500);
    addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') send({ cmd: 'next' });
      if (e.key === 'ArrowLeft' || e.key === 'PageUp') send({ cmd: 'prev' });
      if (e.key === 't' || e.key === 'T') t0 = Date.now();
    });
  }
})();
