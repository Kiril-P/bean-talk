#!/usr/bin/env python3
"""Export a single day from a Bean Talk training or frozen replay trace as offline HTML."""
import argparse
import json
from pathlib import Path

from read_trajectory import records


def bits(values):
    return "".join(map(str, values))


def action(row):
    if row["action"] != 2:
        return ("Go home", "Stay")[row["action"]]
    if row["target_kind"] == -1:
        return f"Go to invalid target {row['target_id']} (stay)"
    kind = ("tree", "bean")[row["target_kind"]]
    return f"Go to {kind} {row['target_index']}"


def read_day(archive, day):
    """Stop once the requested dusk is complete, keeping just the fields this viewer shows."""
    ticks = []
    stream = records(archive)
    try:
        header = next(stream)
        for r in stream:
            if day is None and r["kind"] == "tick":
                day = r["day"]
            if r.get("day") != day:
                continue
            if r["kind"] == "tick":
                if r["tick"] != len(ticks):
                    raise ValueError(f"missing tick on day {day}")
                ticks.append(dict(trees=[[t["x"], t["y"], t["fruit"]] for t in r["trees"]],
                                  predators=[[p["x"], p["y"]] for p in r["predators"]], beans=[]))
            elif r["kind"] == "decision":
                heard = [[h["bean"], bits(h["message"])] for h in r["heard"]]
                events = [k for k in ("picked", "delivered", "caught") if r[k]]
                ticks[-1]["beans"].append(dict(id=r["bean"], pos=r["position_before"],
                                               end=r["position_after"], carrying=r["carrying"],
                                               action=action(r), sampled=bits(r["signal"]),
                                               sent=bits(r["broadcast"]), heard=heard, events=events))
            elif r["kind"] == "dusk":
                if len(ticks) != header["ticks_per_day"]:
                    raise ValueError(f"incomplete day {day}")
                return dict(day=day, seed=str(header["seed"]), width=header["width"],
                            provenance=header["provenance"], ticks=ticks)
    finally:
        stream.close()
    raise ValueError(f"no complete day {day} in {archive}")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bean Talk replay</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5ef;color:#202b23;font:16px/1.45 'DM Sans',system-ui,sans-serif}
main{width:min(980px,100%);margin:auto;padding:clamp(16px,4vw,36px)}h1,h2,p{margin:0}h1{font-size:clamp(26px,4vw,38px);letter-spacing:-.04em}
.sub,small{color:#4b5e51}header{margin-bottom:20px}.panes{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(230px,1fr);gap:20px}
canvas{display:block;width:100%;height:auto;aspect-ratio:1;border:1px solid #87978b;border-radius:8px;cursor:crosshair;background:#fcfdf9}
.legend{display:flex;flex-wrap:wrap;gap:12px;margin:9px 0 16px;font-size:13px}.legend i{font-style:normal;font-weight:700}
.city{color:#806437}.tree{color:#27673d}.bean{color:#245e95}.pred{color:#aa3e2d}
.controls{display:flex;align-items:center;gap:10px}.controls input{min-width:40px;flex:1;accent-color:#286444}.controls output{font-variant-numeric:tabular-nums;min-width:83px}
button,select{font:inherit;border:1px solid #87978b;border-radius:6px;padding:6px 10px;background:white;color:inherit}button{background:#234e39;color:#fff;min-width:68px;cursor:pointer}
aside{background:#fff;border:1px solid #ccd5cb;border-radius:8px;padding:16px;align-self:start}aside label{display:block;font-weight:700}select{width:100%;margin-top:5px}
h2{font-size:18px;margin:14px 0 6px}dl{margin:0;display:grid;grid-template-columns:auto 1fr;gap:4px 12px;font-size:14px}dt{color:#536259}dd{margin:0}code{font:14px/1.6 ui-monospace,monospace;overflow-wrap:anywhere}
ul{list-style:none;padding:0;margin:0}li{display:flex;flex-wrap:wrap;gap:8px;justify-content:space-between;font-size:14px}
.note{font-size:13px;margin:9px 0}.source{font-size:12px;overflow-wrap:anywhere;margin-top:18px}
@media(max-width:650px){.panes{grid-template-columns:1fr;gap:14px}}
</style></head>
<body><main><header><h1>Bean Talk replay</h1><p class="sub" id="heading"></p></header>
<div class="panes"><section aria-label="Colony map">
<canvas id="map" width="900" height="900" aria-label="Map of positions at the start of the selected tick. Select a bean using the list."></canvas>
<div class="legend"><span><i class="city">■</i> City</span><span><i class="tree">●</i> Tree · fruit left</span><span><i class="pred">▲</i> Predator</span><span><i class="bean">●</i> Bean</span></div>
<div class="controls"><button id="play" type="button">Play</button><input id="tick" type="range" min="0" value="0" aria-label="Tick"><output id="time" for="tick"></output></div>
<p class="note">Positions and tree stocks are shown before each move. The line shows the selected bean’s move.</p>
</section><aside><label for="actor">Follow a bean</label><select id="actor"></select>
<h2>Decision</h2><dl id="detail"></dl><h2>Messages heard</h2><ul id="inbox"></ul></aside></div>
<p id="source" class="source sub"></p></main>
<script type="application/json" id="data">DATA_JSON</script>
<script>
'use strict';
const data = JSON.parse(document.getElementById('data').textContent);
const el = (id) => document.getElementById(id);
const canvas = el('map'),
  ctx = canvas.getContext('2d'),
  slider = el('tick'),
  actor = el('actor');
const scale = canvas.width / data.width,
  coord = (n) => (n + 0.5) * scale;
let index = 0,
  selected = null,
  timer = null;
el('heading').textContent = 'Day ' + data.day + ' · Map seed ' + data.seed;
el('source').textContent = 'Trace: ' + data.provenance;
slider.max = data.ticks.length - 1;
function circle(x, y, r, fill, outline) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (outline) {
    ctx.strokeStyle = outline;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
}
function line(x1, y1, x2, y2, color, width) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}
function drawMap(frame, focus) {
  const side = canvas.width;
  ctx.clearRect(0, 0, side, side);
  for (let n = 0; n < data.width; n += 8) {
    line(n * scale, 0, n * scale, side, '#dbe3da', 1);
    line(0, n * scale, side, n * scale, '#dbe3da', 1);
  }
  const city = coord(Math.floor(data.width / 2));
  ctx.fillStyle = '#b69257';
  ctx.fillRect(city - scale * 0.65, city - scale * 0.65, 1.3 * scale, 1.3 * scale);
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  frame.trees.forEach(([x, y, stock]) => {
    circle(
      coord(x),
      coord(y),
      scale * 0.65,
      stock ? '#cfebd1' : '#efefec',
      stock ? '#57865e' : '#cbd1c8',
    );
    ctx.fillStyle = stock ? '#174b29' : '#647167';
    ctx.font = 'bold ' + Math.max(9, scale * 0.79) + 'px system-ui';
    ctx.fillText(stock, coord(x), coord(y));
  });
  frame.predators.forEach(([x, y]) => {
    const a = coord(x),
      b = coord(y),
      r = scale * 0.7;
    ctx.beginPath();
    ctx.moveTo(a, b - r);
    ctx.lineTo(a + r, b + r * 0.7);
    ctx.lineTo(a - r, b + r * 0.7);
    ctx.closePath();
    ctx.fillStyle = '#bd503c';
    ctx.fill();
  });
  const groups = new Map();
  frame.beans.forEach((bean) => {
    const key = bean.pos.join(',');
    groups.set(key, (groups.get(key) || 0) + 1);
  });
  groups.forEach((count, key) => {
    const [x, y] = key.split(',').map(Number);
    circle(coord(x), coord(y), scale * 0.3, '#286497');
    if (count > 1) {
      ctx.fillStyle = '#173e68';
      ctx.font = 'bold ' + Math.max(10, scale * 0.85) + 'px system-ui';
      ctx.textAlign = 'left';
      ctx.fillText('×' + count, coord(x) + scale * 0.42, coord(y) - scale * 0.5);
      ctx.textAlign = 'center';
    }
  });
  if (focus) {
    const [x, y] = focus.pos.map(coord),
      [nx, ny] = focus.end.map(coord);
    line(x, y, nx, ny, '#c3731c', 3);
    circle(nx, ny, scale * 0.2, '#b06010');
    circle(x, y, scale * 0.85, null, '#8e4d0b');
  }
}
function addDetail(label, value, mono = false) {
  const dt = document.createElement('dt'),
    dd = document.createElement('dd');
  dt.textContent = label;
  const v = document.createElement(mono ? 'code' : 'span');
  v.textContent = value;
  dd.append(v);
  el('detail').append(dt, dd);
}
function display() {
  const frame = data.ticks[index];
  slider.value = index;
  el('time').textContent = 'Tick ' + index + ' / ' + slider.max;
  actor.replaceChildren();
  const ids = data.ticks[0].beans.map((b) => b.id);
  if (selected === null && ids.length) selected = ids[0];
  ids.forEach((id) => actor.add(new Option('Bean ' + id, id, id === selected, id === selected)));
  const focus = frame.beans.find((b) => b.id === selected);
  el('detail').replaceChildren();
  el('inbox').replaceChildren();
  drawMap(frame, focus);
  if (!focus) {
    addDetail('Status', selected === null ? 'No beans' : 'No longer alive');
    return;
  }
  addDetail('Action', focus.action);
  addDetail('Position', focus.pos.join(', ') + ' → ' + focus.end.join(', '));
  addDetail('Carrying', focus.carrying ? 'Fruit' : 'Empty');
  if (focus.events.length) addDetail('Outcome', focus.events.join(', '));
  addDetail('Chosen message', focus.sampled, true);
  let broadcast = focus.sent;
  if (focus.events.includes('caught')) broadcast = 'Caught before broadcast';
  else if (index === data.ticks.length - 1) broadcast = 'Day ended';
  addDetail('On channel next tick', broadcast, true);
  if (!focus.heard.length) {
    const li = document.createElement('li');
    li.textContent = 'None';
    el('inbox').append(li);
  }
  focus.heard.forEach(([sender, msg]) => {
    const li = document.createElement('li'),
      v = document.createElement('code');
    v.textContent = msg;
    li.append('Bean ' + sender, v);
    el('inbox').append(li);
  });
}
function pause() {
  clearInterval(timer);
  timer = null;
  el('play').textContent = 'Play';
}
el('play').onclick = () => {
  if (timer) {
    pause();
    return;
  }
  if (index === data.ticks.length - 1) {
    index = 0;
    display();
  }
  el('play').textContent = 'Pause';
  timer = setInterval(() => {
    if (index < data.ticks.length - 1) {
      index++;
      display();
    }
    if (index === data.ticks.length - 1) pause();
  }, 500);
};
slider.oninput = () => {
  pause();
  index = Number(slider.value);
  display();
};
actor.onchange = () => {
  selected = Number(actor.value);
  display();
};
canvas.onclick = (e) => {
  const bounds = canvas.getBoundingClientRect(),
    x = ((e.clientX - bounds.left) / bounds.width) * data.width - 0.5,
    y = ((e.clientY - bounds.top) / bounds.height) * data.width - 0.5;
  let best = Infinity,
    at = [];
  data.ticks[index].beans.forEach((b) => {
    const distance = Math.hypot(x - b.pos[0], y - b.pos[1]);
    if (distance < best) {
      best = distance;
      at = [b.id];
    } else if (distance === best) at.push(b.id);
  });
  if (best <= 1.4) {
    selected = at[(at.indexOf(selected) + 1) % at.length];
    display();
  }
};
display();
</script></body></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="HTML file to create")
    parser.add_argument("--day", type=int, help="zero-based archive day (default: first recorded day)")
    args = parser.parse_args()
    if args.out.suffix.lower() not in {".htm", ".html"}:
        parser.error("--out must be an HTML filename")
    try:
        payload = read_day(args.archive, args.day)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    data = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    args.out.write_text(PAGE.replace("DATA_JSON", data), encoding="utf-8")


if __name__ == "__main__":
    main()
