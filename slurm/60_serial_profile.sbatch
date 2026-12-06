#!/bin/bash
#SBATCH --job-name=bt-serial-profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --partition=cpu
#SBATCH --output=results/runs/%x-%j.out
#
# The serial baseline and per-phase profile (report section 6): the default world (scale 1,
# 50 beans, 6 predators, 26 ticks a day) with the full 1,000-step instinct and 20 days, on one
# hardware thread, with the binary of slurm/04_build_mpi.sbatch. Prints the instinct time, each
# phase's share of the 20 days and the night cost per fed bean.
# From the repo root:  sbatch slurm/60_serial_profile.sbatch

set -eu
source env/modules.sh
export ATEN_CPU_CAPABILITY=default OMP_NUM_THREADS=1

echo "host $(hostname), job ${SLURM_JOB_ID:-local}, commit $(git rev-parse --short HEAD)"
/usr/bin/time -v srun -n 1 -c 1 build-mpi/bean_talk --config data/default.ini \
    --set run.days=20 --set output.comm_log_every=0 --set run.name=serial-profile 2>&1 \
    | grep -E "bean_talk|Elapsed|Maximum resident"
python3 - "results/runs/serial-profile-s1-$(git rev-parse --short HEAD)-${SLURM_JOB_ID:-local}" <<'EOF'
import csv, json, sys
d = sys.argv[1]
secs = {}
for r in csv.DictReader(open(d + "/timings.csv")):
    secs[r["phase"]] = secs.get(r["phase"], 0.0) + float(r["seconds"])
days = list(csv.DictReader(open(d + "/days.csv")))
fed = sum(int(r["fed"]) for r in days)
total = sum(secs.values())
print("instinct %.1f s" % json.load(open(d + "/run.json"))["instinct"]["seconds"])
print("20 days: %.1f s" % total)
for p, s in sorted(secs.items(), key=lambda x: -x[1]):
    print("%-10s %8.2f s %6.1f%%" % (p, s, 100 * s / total))
print("fed beans over the run %d, night training %.1f ms per fed bean" % (fed, 1e3 * secs.get("train", 0) / max(fed, 1)))
EOF
