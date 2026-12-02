"""Muting an already silent colony must leave every observed outcome unchanged."""
import csv
import io
import subprocess
import sys

command = [sys.argv[1], "7", "2", "1", "instinct.steps=2", "comm.beans_talk=false"]
output = subprocess.check_output(command, text=True)
rows = list(csv.DictReader(io.StringIO(output)))
if len(rows) != 2 * 2 * 2 * 3:
    raise AssertionError("expected two weights, two checkpoints, two rolls and three channels")
metrics = ("beans", "deliveries", "caught", "changed_moves", "listeners")
observations = {}
for row in rows:
    key = (row["team_weight"] if row["nights"] != "0" else "shared", row["nights"], row["trial"])
    outcome = tuple(row[k] for k in metrics)
    if observations.setdefault(key, outcome) != outcome or int(row["changed_moves"]) != 0:
        raise AssertionError(f"silent replay mismatch: {row}")
