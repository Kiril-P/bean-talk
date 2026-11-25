"""Balance calculator for Bean Talk configs.

Reads a config, fills every "auto" value from the balancing formulas in
docs/PROJECT.md section 4.1, runs the balance checks, and prints a table for
the same config scaled up (map area, trees and beans x k).

    python3 analysis/balance.py data/default.ini
    python3 analysis/balance.py data/default.ini data/debug.ini --scales 1 4 16 64 256

Several config files are layered in order; later files override earlier keys
(the same rule the simulation uses). Distances are Chebyshev (max(|dx|, |dy|)),
the metric the whole simulation uses (docs/IMPLEMENTATION.md section 2).

The C++ code must use the same formulas at start-up (docs/BALANCING.md).
"""

import argparse
import configparser
import math

# Chebyshev distance from the centre of a square of side 1 to a uniform random point:
# max(|x|, |y|) with |x|, |y| uniform on [0, 1/2] has mean 1/3; the corner is at 1/2.
MEAN_DIST_FROM_CENTRE = 1 / 3
MAX_DIST_FROM_CENTRE = 1 / 2


def read(paths):
    cfg = configparser.ConfigParser(inline_comment_prefixes=(";",))
    for path in paths:
        if not cfg.read(path):
            raise SystemExit(f"cannot read {path}")
    return cfg


def value(cfg, section, key):
    raw = cfg.get(section, key).strip()
    return None if raw == "auto" else float(raw)


def derive(cfg, scale=1.0):
    """Return every balanced quantity for the config, with the map area scaled by `scale`."""
    b = lambda key: value(cfg, "balance", key)
    scale = scale * value(cfg, "world", "scale")
    w = value(cfg, "world", "width") * math.sqrt(scale)
    speed = value(cfg, "beans", "max_move")
    sight = value(cfg, "beans", "sight_radius")
    fruit = value(cfg, "world", "fruit_per_tree")

    d_avg = MEAN_DIST_FROM_CENTRE * w
    d_max = MAX_DIST_FROM_CENTRE * w

    trees = value(cfg, "world", "tree_count")
    trees = trees * scale if trees is not None else round((w / (b("tree_spacing") * sight)) ** 2)

    ticks = value(cfg, "time", "ticks_per_day")
    if ticks is None:
        ticks = math.ceil(b("trips_per_day") * 2 * d_avg / speed)

    talk = value(cfg, "comm", "range")
    talk = talk if talk is not None else math.ceil(b("talk_over_sight") * sight)

    eat = value(cfg, "predators", "eat_ticks")
    eat = eat if eat is not None else math.ceil(sight / speed)

    pred_speed = value(cfg, "predators", "max_move")
    pred_speed = pred_speed if pred_speed is not None else speed + 1

    max_beans = trees * fruit
    start = value(cfg, "beans", "start_count")
    start = start * scale if start is not None else round(b("start_fraction") * max_beans)

    preds = value(cfg, "predators", "start_count")
    preds = preds * scale if preds is not None else max(1, round(trees / b("trees_per_predator")))

    if cfg.getboolean("ids", "type_bit"):
        id_bits = 1 + math.ceil(math.log2(max(trees, max_beans)))
    else:
        id_bits = math.ceil(math.log2(trees + max_beans))
    msg_bits = value(cfg, "comm", "message_bits")
    msg_bits = msg_bits if msg_bits is not None else id_bits + int(value(cfg, "ids", "extra_bits"))

    trips = ticks * speed / (2 * d_avg)
    spacing = w / math.sqrt(trees)
    halo = max(sight, talk, pred_speed)

    return dict(
        scale=scale, width=w, trees=trees, fruit=fruit, ticks=ticks, speed=speed,
        sight=sight, talk=talk, eat=eat, pred_speed=pred_speed, predators=preds,
        max_beans=max_beans, start=start, d_avg=d_avg, d_max=d_max, trips=trips,
        spacing=spacing, id_bits=id_bits, msg_bits=msg_bits,
        max_strip_ranks=int(w // halo),
    )


def checks(d):
    """(name, passed, detail) for every balance rule."""
    reach = math.ceil(2 * d["d_max"] / d["speed"])
    return [
        ("Reach: the farthest tree and back fits in a day",
         d["ticks"] >= reach, f"ticks {d['ticks']:.0f} >= {reach}"),
        ("Trips: a bean can feed itself and a kid, but food isn't trivial (2 to 4)",
         2 <= d["trips"] <= 4, f"trips per day {d['trips']:.1f}"),
        ("Sightings: trees are usually out of sight (spacing 1 to 2 sight radii)",
         d["sight"] <= d["spacing"] <= 2 * d["sight"], f"spacing {d['spacing']:.1f} vs sight {d['sight']:.0f}"),
        ("Group tension: one tree feeds about one group (3 to 6 fruit)",
         3 <= d["fruit"] <= 6, f"fruit per tree {d['fruit']:.0f}"),
        ("Warnings: talk range is longer than sight",
         d["talk"] > d["sight"], f"talk {d['talk']:.0f} vs sight {d['sight']:.0f}"),
        ("Chase: predators are faster than beans",
         d["pred_speed"] > d["speed"], f"{d['pred_speed']:.0f} vs {d['speed']:.0f}"),
        ("Escape: while a predator eats, a bean that runs at once gets out of sight",
         d["eat"] * d["speed"] >= d["sight"], f"{d['eat']:.0f} ticks x {d['speed']:.0f} = {d['eat'] * d['speed']:.0f} >= {d['sight']:.0f}"),
        ("Growth: the colony starts below its ceiling",
         d["start"] < d["max_beans"], f"start {d['start']:.0f} < ceiling {d['max_beans']:.0f}"),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="+", help="config files, later ones override earlier ones")
    ap.add_argument("--scales", type=float, nargs="+", default=[1, 16, 256])
    args = ap.parse_args()
    cfg = read(args.config)

    d = derive(cfg)
    print(f"Balance for {' + '.join(args.config)}\n")
    ok = True
    for name, passed, detail in checks(d):
        ok &= passed
        print(f"  [{'ok' if passed else 'FAIL'}] {name}: {detail}")
    print()

    cols = [("scale", "{:.0f}"), ("width", "{:.0f}"), ("trees", "{:.0f}"), ("ticks", "{:.0f}"),
            ("max_beans", "{:.0f}"), ("start", "{:.0f}"), ("predators", "{:.0f}"), ("trips", "{:.1f}"),
            ("talk", "{:.0f}"), ("eat", "{:.0f}"), ("id_bits", "{:.0f}"), ("msg_bits", "{:.0f}"),
            ("max_strip_ranks", "{:.0f}")]
    rows = [derive(cfg, s) for s in args.scales]
    widths = [max(len(c), *(len(f.format(r[c])) for r in rows)) for c, f in cols]
    print("  " + "  ".join(c.rjust(wd) for (c, _), wd in zip(cols, widths)))
    for r in rows:
        print("  " + "  ".join(f.format(r[c]).rjust(wd) for (c, f), wd in zip(cols, widths)))
    for r in rows[1:]:
        bad = [n for n, p, _ in checks(r) if not p]
        if bad:
            print(f"\n  scale {r['scale']:.0f} fails: " + "; ".join(bad))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
