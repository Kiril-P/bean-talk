#!/bin/bash
set -euo pipefail
umask 077
: "${STUDY_ROOT:?}" "${LIBTORCH:?}"
test -d "$LIBTORCH" && test -d "$STUDY_ROOT" && test -z "$(git status --porcelain)"
STUDY_REV=$(git rev-parse HEAD)
export STUDY_REV STUDY_ROOT LIBTORCH
mkdir -p results/runs
mkdir "$STUDY_ROOT/submission"
receipt="$STUDY_ROOT/submission/jobs.tsv"
submit() {
    local label=$1 jobid
    shift
    jobid=$(sbatch --parsable --export=ALL "$@") || return 1
    jobid=${jobid%%;*}
    [[ "$jobid" =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$label" "$jobid" >> "$receipt"
    printf '%s\n' "$jobid"
}
gate=$(submit checks --hold slurm/41_long_gate.sbatch)
maps=$(submit map_pairs --dependency="afterok:$gate" --kill-on-invalid-dep=yes --array=0-3 slurm/42_long_maps.sbatch)
submit report --dependency="afterok:$maps" --kill-on-invalid-dep=yes slurm/43_long_summary.sbatch >/dev/null
printf '%s\n' "$STUDY_REV" > "$STUDY_ROOT/submission/revision.txt"
scontrol release "$gate"
cat "$receipt"
