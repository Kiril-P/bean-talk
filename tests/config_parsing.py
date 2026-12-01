"""The C++ config reader must read INI files the way Python's configparser does in
analysis/balance.py (PR #4 review), and run.json must be valid JSON whatever the values.

    python3 tests/config_parsing.py build/bean_talk     (from the repo root)
"""

import configparser
import glob
import json
import os
import subprocess
import sys
import tempfile

failures = 0


def check(ok, what):
    global failures
    print(f"[{'ok' if ok else 'FAIL'}] {what}")
    failures += not ok


def cpp_print(binary, files, sets=()):
    args = [binary]
    for f in files:
        args += ["--config", f]
    for s in sets:
        args += ["--set", s]
    return subprocess.run(args + ["--print-config"], capture_output=True, text=True)


def cpp_values(stdout):
    out = {}
    for line in stdout.splitlines():
        key, _, value = line.partition(" = ")
        out[key] = value
    return out


def py_read(files):
    cfg = configparser.ConfigParser(inline_comment_prefixes=(";",))
    for f in files:
        cfg.read(f)
    return cfg


def main():
    binary = sys.argv[1]
    with tempfile.TemporaryDirectory() as tmp:
        def overlay(name, text):
            path = os.path.join(tmp, name)
            with open(path, "w") as f:
                f.write(text)
            return path

        # Same values as configparser: keys are case-insensitive, ';' only starts an
        # inline comment after whitespace, ':' works as a separator, full-line ';' comments.
        ok = overlay("ok.ini",
                     "; a full-line comment\n[run]\nDays = 5\nname = run;b ; trailing comment\n"
                     "[ppo]\nclip: 0.25\n")
        files = ["data/default.ini", ok]
        r = cpp_print(binary, files)
        check(r.returncode == 0, "overlay with configparser syntax is accepted")
        got, py = cpp_values(r.stdout), py_read(files)
        for section, key in (("run", "days"), ("run", "name"), ("ppo", "clip")):
            check(got.get(f"{section}.{key}") == py.get(section, key),
                  f"{section}.{key}: C++ {got.get(f'{section}.{key}')!r} == configparser {py.get(section, key)!r}")

        bad_fruit = overlay("bad_fruit.ini", "[world]\nfruit_distribution = random\n")
        r = cpp_print(binary, ["data/default.ini", bad_fruit])
        check(r.returncode != 0 and "world.fruit_distribution" in r.stderr,
              "unknown fruit distribution rejected")

        with open("data/default.ini") as fp:
            old_base = overlay("old_default.ini", "".join(
                line for line in fp if not line.startswith("fruit_distribution =")))
        check(cpp_print(binary, [old_base]).returncode == 0,
              "standalone configs predating fruit_distribution still load")

        # Both reject a key or section repeated within one file.
        for name, text in (("dup_key.ini", "[run]\ndays = 5\nDAYS = 6\n"),
                           ("dup_section.ini", "[run]\ndays = 5\n[run]\nseed = 2\n")):
            path = overlay(name, text)
            try:
                py_read(["data/default.ini", path])
                py_rejects = False
            except configparser.Error:
                py_rejects = True
            cpp_rejects = cpp_print(binary, ["data/default.ini", path]).returncode != 0
            check(py_rejects and cpp_rejects, f"{name}: rejected by configparser and C++")

        # run.json stays valid JSON for values strtod would take but JSON wouldn't.
        out = os.path.join(tmp, "runs")
        r = subprocess.run([binary, "--config", "data/default.ini", "--set", "run.days=0",
                            "--set", "instinct.days=0", "--set", "run.name=007", "--set", "ppo.clip=.2",
                            "--set", "ppo.adam_eps=1.e-8", "--out", out],
                           capture_output=True, text=True)
        check(r.returncode == 0, "zero-day run with odd number spellings starts")
        (folder,) = glob.glob(os.path.join(out, "*"))
        try:
            with open(os.path.join(folder, "run.json")) as f:
                data = json.load(f)
            check(data["config"]["ppo.clip"] == ".2" and data["config"]["run.name"] == "007",
                  "run.json loads; non-JSON number spellings are kept as strings")
        except ValueError as e:
            check(False, f"run.json is not valid JSON: {e}")

    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
