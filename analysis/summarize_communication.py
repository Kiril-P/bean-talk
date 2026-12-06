"""Average paired daily outcomes within each map, then weight all available maps equally."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in sorted(args.directory.glob("map-*.csv")):
        with path.open() as source:
            reader = csv.DictReader(source)
            for row in reader:
                key = (row["team_weight"], int(row["nights"]), row["channel"], int(row["map"]))
                groups[key].append(row)
    if not groups:
        parser.error("no completed evaluations")
    summary = []
    for weight, nights in sorted({(w, n) for w, n, _, _ in groups}):
        maps = sorted({m for w, n, _, m in groups if w == weight and n == nights})
        for channel in ("none", "silence", "scramble"):
            results = []
            for m in maps:
                live = groups[weight, nights, "none", m]
                rows = groups[weight, nights, channel, m]
                if not rows or [r["trial"] for r in rows] != [r["trial"] for r in live]:
                    raise ValueError(f"unpaired map {m}")
                def per_bean(row, measure):
                    return float(row[measure]) / int(row["beans"])
                moves = sum(int(r["changed_moves"]) for r in rows)
                listeners = sum(int(r["listeners"]) for r in rows)
                results.append((
                    mean(per_bean(r, "deliveries") for r in rows),
                    mean(per_bean(r, "caught") for r in rows),
                    mean(per_bean(a, "deliveries") - per_bean(b, "deliveries") for a,b in zip(live,rows)),
                    moves, listeners))
            deltas = [r[2] for r in results]
            summary.append(dict(team_weight=weight,nights=nights,channel=channel,maps=len(maps),
                                fruit_per_bean=mean(r[0] for r in results),
                                caught_per_bean=mean(r[1] for r in results),
                                intact_minus_channel_fruit_per_bean=mean(deltas),
                                maps_favoring_intact=sum(d > 1e-10 for d in deltas),
                                maps_favoring_control=sum(d < -1e-10 for d in deltas),
                                changed_moves=sum(r[3] for r in results),
                                listeners=sum(r[4] for r in results)))
    with (args.directory / "summary.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)

if __name__ == "__main__":
    main()
