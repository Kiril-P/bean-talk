#!/bin/bash
# Call once from a clean dedicated cluster checkout, with an empty STUDY_ROOT.
set -euo pipefail
: "${STUDY_ROOT:?}" "${LIBTORCH:?}"
test -d "$LIBTORCH" && test -d "$STUDY_ROOT" && test -z "$(git status --porcelain)"
export STUDY_REV="$(git rev-parse HEAD)" STUDY_ROOT LIBTORCH
mkdir -p results/runs
mkdir "$STUDY_ROOT/submission"
record="$STUDY_ROOT/submission/jobs.tsv"
submit() {
    local name="$1" id
    shift
    id=$(sbatch --parsable --export=ALL "$@")
    id=${id%%;*}
    [[ "$id" =~ ^[0-9]+$ ]]
    printf '%s\t%s\n' "$name" "$id" >> "$record"
    printf '%s\n' "$id"
}
# Submit the complete dependency graph before permitting the first job to start.
gate=$(submit gate --hold slurm/38_natural_gate.sbatch)
pilot=$(submit pilot --kill-on-invalid-dep=yes --dependency="afterok:$gate" --job-name=bt-natural-pilot --ntasks=2 --mem=24G --time=08:00:00 slurm/39_natural_maps.sbatch pilot)
full=$(submit full --kill-on-invalid-dep=yes --dependency="afterok:$pilot" --job-name=bt-natural-full --array=0-3 --ntasks=1 --mem=12G --time=36:00:00 slurm/39_natural_maps.sbatch full)
summary=$(submit summary --kill-on-invalid-dep=yes --dependency="afterok:$full" slurm/40_natural_summary.sbatch)
printf '%s\n' "$STUDY_REV" > "$STUDY_ROOT/submission/revision.txt"
scontrol release "$gate"
cat "$record"
