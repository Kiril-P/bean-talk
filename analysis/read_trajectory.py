#!/usr/bin/env python3
"""Stream Bean Talk training or frozen daylight traces, optionally as JSON Lines."""
import argparse
import gzip
import json
import math
import struct
from pathlib import Path


class TraceError(ValueError):
    """Truncated or structurally inconsistent trajectory."""


_METADATA = (
    "width ticks_per_day max_beans tree_count pred_start_count id_bits message_bits input_size "
    "memory_units visible_trees visible_predators heard_beans fruit_per_tree bean_sight "
    "talk_range type_bit index_bits"
).split()
_ID = struct.Struct("<iQ")
_DECISION = struct.Struct("<iQ4i6BIiid")
_TICK = struct.Struct("<iiiQ")
_TREE = struct.Struct("<4i")
_PREDATOR = struct.Struct("<7i")
_U32 = struct.Struct("<I")


class _Cursor:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def unpack(self, layout):
        values = layout.unpack_from(self.data, self.pos)
        self.pos += layout.size
        return values

    def take(self, n):
        if n < 0 or self.pos + n > len(self.data):
            raise TraceError("record exceeds frame boundary")
        start = self.pos
        self.pos += n
        return self.data[start:self.pos]

    def count(self, maximum):
        n = self.unpack(_U32)[0]
        if n > maximum:
            raise TraceError("count exceeds trace shape")
        return n

    def finish(self):
        if self.pos != len(self.data):
            raise TraceError("unexpected extra bytes in trajectory frame")


def _identity(reader):
    bean, life = reader.unpack(_ID)
    return {"bean": bean, "life": life}


def _frames(stream):
    if stream.read(8) != b"BTTRACE1":
        raise TraceError("unknown trajectory format")
    frame_header = struct.Struct("<cI")
    while True:
        head = stream.read(5)
        if not head:
            raise TraceError("trajectory ended before completion footer")
        tag, n = frame_header.unpack(head)
        if n > 2**31 - 1:
            raise TraceError("invalid trajectory frame length")
        payload = stream.read(n)
        if len(payload) != n:
            raise TraceError("truncated trajectory frame")
        yield tag, _Cursor(payload)
        if tag == b"E":
            if stream.read(1):
                raise TraceError("bytes after trajectory footer")
            return


def _tick(reader, meta, compact):
    day, tick, alive, roll_seed = reader.unpack(_TICK)
    if not (0 <= tick < meta["ticks_per_day"] and 0 <= alive <= meta["max_beans"]):
        raise TraceError("invalid tick or population")
    world = {"kind": "tick", "day": day, "tick": tick, "alive": alive, "roll_seed": roll_seed}
    if compact and tick:
        reader.take(meta["tree_count"] * _TREE.size)
    else:
        world["trees"] = [dict(zip(("x", "y", "fruit", "fruit_after"), reader.unpack(_TREE)))
                          for _ in range(meta["tree_count"])]
    if compact:
        reader.take(meta["pred_start_count"] * _PREDATOR.size)
    else:
        pred_fields = ("x", "y", "eating", "x_after", "y_after", "eating_after", "chase")
        world["predators"] = [dict(zip(pred_fields, reader.unpack(_PREDATOR)))
                              for _ in range(meta["pred_start_count"])]
    b = meta["message_bits"]
    t = meta["id_bits"]
    dim = meta["input_size"]
    m = meta["memory_units"]
    float_count = dim + m + 3 + t + b + 1
    floats = struct.Struct(f"<{float_count}f")
    decisions = {}
    for _ in range(alive):
        (bean, life, x, y, nx, ny, carrying, carrying_after, caught, picked, delivered,
         action, target_id, target_kind, target_index, reward) = reader.unpack(_DECISION)
        if bean in decisions or not 0 <= bean < meta["max_beans"]:
            raise TraceError("duplicate or invalid acting bean")
        row = dict(kind="decision", day=day, tick=tick, bean=bean, life=life,
                   picked=bool(picked), delivered=bool(delivered), caught=bool(caught),
                   position_before=(x, y), position_after=(nx, ny),
                   carrying=bool(carrying), carrying_after=bool(carrying_after), reward=reward,
                   action=action, target_id=target_id, target_kind=target_kind, target_index=target_index,
                   target_valid=target_kind >= 0,
                   terminal=bool(caught) or tick + 1 == meta["ticks_per_day"])
        bits = reader.take(3 * b)
        if max(bits, default=0) > 1 or max(carrying, carrying_after, caught, picked, delivered) > 1:
            raise TraceError("invalid bit or flag")
        v = reader.unpack(floats)
        if not math.isfinite(reward) or not all(map(math.isfinite, v)):
            raise TraceError("nonfinite reward, observation or policy output")
        if not compact:
            row["target_bits"] = [(target_id >> k) & 1 for k in reversed(range(t))]
            row["signal"] = list(bits[:b])
            row["broadcast"] = list(bits[b:2 * b])
            row["wire_before"] = list(bits[2 * b:])
            row["observation"] = v[:dim]
            offset = dim + m
            row["memory_after"] = v[dim:offset]
            row["action_prob"] = v[offset:offset + 3]
            offset += 3
            row["target_prob"] = v[offset:offset + t]
            offset += t
            row["signal_prob"] = v[offset:offset + b]
            row["value"] = v[-1]
        heard = reader.count(meta["heard_beans"])
        if compact:
            reader.take(_ID.size * heard)
        else:
            tree_end = meta["visible_trees"] * (5 + t) + meta["visible_predators"] * 5
            row["heard"] = []
            for slot in range(heard):
                sender = _identity(reader)
                bit0 = tree_end + (slot + 1) * (4 + t + b) - b
                sender["message"] = [int(bit) for bit in row["observation"][bit0:bit0 + b]]
                row["heard"].append(sender)
        decisions[bean] = row
    reader.finish()
    return world, decisions


def records(path, compact=False):
    """Yield header, tick, decision, dusk, optional night, end dictionaries, in order.

    Only one tick of decisions is buffered. Full decoding exposes numeric observations and old policy
    outputs. Compact decoding validates arrays then discards them, retaining scalar fields.
    Exhaust the iterator to verify the mandatory footer and gzip trailer.
    """
    header_layout = struct.Struct("<17iQ")
    dusk_layout = struct.Struct("<7i")
    night_layout = struct.Struct("<3i")
    dusk_reward = struct.Struct("<iQd")
    footer_layout = struct.Struct("<3Q")
    days = ticks = decisions = 0
    with gzip.open(path, "rb") as stream:
        frames = _frames(stream)
        tag, reader = next(frames)
        if tag != b"H":
            raise TraceError("missing header")
        values = reader.unpack(header_layout)
        meta = dict(zip(_METADATA, values[:-1]), kind="header", version=1, seed=values[-1])
        meta["provenance"] = bytes(reader.take(len(reader.data) - reader.pos)).decode()
        if (min(meta[name] for name in _METADATA) < 0 or not meta["ticks_per_day"] or
                meta["input_size"] != (meta["visible_trees"] * (5 + meta["id_bits"]) +
                                       meta["visible_predators"] * 5 +
                                       meta["heard_beans"] * (4 + meta["id_bits"] + meta["message_bits"]) + 3)):
            raise TraceError("invalid shape in trace header")
        yield meta
        pending = night = None
        for tag, reader in frames:
            if pending is not None and tag in (b"T", b"E"):
                if pending[0]["tick"] == meta["ticks_per_day"] - 1:
                    raise TraceError("final rewards missing")
                yield pending[0]
                yield from pending[1].values()
                pending = None
            if night is not None and tag != b"B":
                yield night
                night = None
            if tag == b"T":
                pending = _tick(reader, meta, compact)
                ticks += 1
                decisions += pending[0]["alive"]
            elif tag == b"W":
                day, tick, count = reader.unpack(night_layout)
                if pending is None or (day, tick) != (pending[0]["day"], pending[0]["tick"]):
                    raise TraceError("wire override for wrong tick")
                for _ in range(count):
                    bean = reader.unpack(_U32)[0]
                    bits = reader.take(meta["message_bits"])
                    row = pending[1][bean]
                    if max(bits, default=0) > 1:
                        raise TraceError("invalid wire override bits")
                    if not compact:
                        row["broadcast"] = list(bits)
            elif tag == b"D":
                day, beans_start, caught, picked, delivered, lost, survivors = reader.unpack(dusk_layout)
                if pending is None or (day, meta["ticks_per_day"] - 1) != (pending[0]["day"], pending[0]["tick"]):
                    raise TraceError("dusk does not follow the final tick")
                living = {b for b, row in pending[1].items() if not row["caught"]}
                if len(living) != survivors:
                    raise TraceError("dusk population mismatch")
                for _ in range(survivors):
                    bean, life, reward = reader.unpack(dusk_reward)
                    row = pending[1][bean]
                    if row["life"] != life or bean not in living or not math.isfinite(reward):
                        raise TraceError("dusk identity mismatch")
                    row["reward"] = reward
                    living.remove(bean)
                yield pending[0]
                yield from pending[1].values()
                pending = None
                days += 1
                yield dict(kind="dusk", day=day, beans_start=beans_start, caught=caught,
                           fruit_picked=picked, fruit_delivered=delivered,
                           fruit_lost_day_end=lost, survivors=survivors)
            elif tag == b"N":
                day, n, fed = reader.unpack(night_layout)
                if not 0 <= fed <= n <= meta["max_beans"]:
                    raise TraceError("invalid feeding order")
                ranked = [_identity(reader) for _ in range(n)]
                night = dict(kind="night", day=day, fed=ranked[:fed], starved=ranked[fed:], births=[])
            elif tag == b"B":
                day = reader.unpack(_U32)[0]
                if night is None or day != night["day"]:
                    raise TraceError("birth without night")
                parent, child = _identity(reader), _identity(reader)
                night["births"].append(dict(child, parent=parent["bean"], parent_life=parent["life"]))
            elif tag == b"E":
                if reader.unpack(footer_layout) != (days, ticks, decisions):
                    raise TraceError("trajectory footer counts disagree")
                reader.finish()
                # Force decompression through CRC, ISIZE, EOF before yielding completion.
                if next(frames, None) is not None:
                    raise TraceError("extra trajectory frame")
                yield dict(kind="end", days=days, ticks=ticks, decisions=decisions)
                return
            else:
                raise TraceError(f"unknown frame {tag!r}")
            reader.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--compact", action="store_true", help="omit neural arrays and geometry")
    parser.add_argument("--summary", action="store_true", help="only print header, dusk and final counts")
    args = parser.parse_args()
    for row in records(args.archive, compact=args.compact or args.summary):
        if not args.summary or row["kind"] in {"header", "dusk", "end"}:
            print(json.dumps(row, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
