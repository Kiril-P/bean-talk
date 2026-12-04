#!/bin/bash
# T2 Determinism (docs/IMPLEMENTATION.md section 20.1), T3 Sensing and the many-maps layer.
# Runs the debug world for 10 days (3 predators, so catches and chases happen; 200 imitation
# steps, so the colony lives, trains every night and has children whose owner rank can
# differ from the parent's) on
#   1 rank x 1 thread, 1 x 4, 2 x 2, 4 x 1, and grid sensing on 4 x 1 and 2 x 2,
# and checks that days.csv and the final weights hash are bit-identical. Then runs two maps
# in one MPI job (parallel.maps = 2) and checks each against its own one-rank run.
# Needs an MPI build and an allocation with at least 4 tasks:
#   bash tests/t2_determinism.sh build/bean_talk
set -eu
BIN=${1:-build/bean_talk}
LAUNCH=${LAUNCH:-mpirun}
OUT=$(mktemp -d)
ARGS=(--config data/default.ini --config data/debug.ini --set instinct.steps=200
      --set balance.trees_per_predator=12 --set output.comm_log_every=0 --out "$OUT")

run() {  # name ranks threads [extra --set ...]
    local name=$1 ranks=$2 threads=$3
    shift 3
    OMP_NUM_THREADS=$threads $LAUNCH -np "$ranks" --bind-to none "$BIN" "${ARGS[@]}" \
        --set run.name="$name" "$@" > /dev/null
}
dir() { ls -d "$OUT"/"$1"-s"$2"-*; }

run a 1 1
run b 1 4
run c 2 2
run d 4 1
run e 4 1 --set parallel.sensing=grid
run f 2 2 --set parallel.sensing=grid
run m 2 1 --set parallel.maps=2
run s2 1 1 --set run.seed=2

fail=0
check() {  # label dirA dirB
    if cmp -s "$2/days.csv" "$3/days.csv" && cmp -s "$2/final_weights_hash.txt" "$3/final_weights_hash.txt"; then
        echo "same:      $1"
    else
        echo "DIFFERENT: $1"
        fail=1
    fi
}
A=$(dir a 1)
echo "reference: $(cat "$A/final_weights_hash.txt"), $(($(wc -l < "$A/days.csv") - 1)) days," \
     "$(awk -F, 'NR > 1 { b += $9; c += $3 } END { print b " births, " c " caught" }' "$A/days.csv")"
check "T2a 1 rank x 4 threads" "$A" "$(dir b 1)"
check "T2c 2 ranks x 2 threads" "$A" "$(dir c 1)"
check "T2d 4 ranks x 1 thread" "$A" "$(dir d 1)"
check "T3 grid, 4 ranks x 1 thread" "$A" "$(dir e 1)"
check "T3 grid, 2 ranks x 2 threads" "$A" "$(dir f 1)"
check "maps: map 0 of 2 == seed 1 alone" "$A" "$(dir m 1)"
check "maps: map 1 of 2 == seed 2 alone" "$(dir s2 2)" "$(dir m 2)"
rm -rf "$OUT"
exit $fail
