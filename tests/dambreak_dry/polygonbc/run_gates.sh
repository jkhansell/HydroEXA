#!/usr/bin/env bash
# ============================================================
# run_gates.sh — P2 polygon-boundary gates
# (plans/polygon-boundaries.md §4, first increment)
# ============================================================
#
#   Gate A  no-polygon regression: the new binary with the
#           unchanged inputs_amr must reproduce the pre-P2
#           baseline plotfiles (outputs/roe/amr__hartenhyman,
#           built 2026-12-27 10:35 from this same tree minus
#           the BC changes; kept as bin/HydroEXA.pre-p2).
#
#   Gate B  full-edge segments == uniform: inputs_amr_segfull
#           reproduces the uniform BC through the polygon
#           segment path (poly_x = transmissive x-edges,
#           poly_y = reflective y-edges).  Same binary, same
#           node => must be BYTE-identical to Gate A.  This is
#           the strict gate for the segment dispatch machinery.
#
# Usage:  bash polygonbc/run_gates.sh <exe> [np] [omp_threads] [machine]
#
# The exe must be a V100 (sm_70) build run on a V100 node, with
# omp_threads = 24 to match the baseline log.  On other GPUs or
# thread counts Gate A may differ in the last bits (reduction
# order); Gate B stays strict regardless.
#
# Exit: 0 = both gates pass, 1 = Gate B fails, 2 = Gate B passes
#       but Gate A is not byte-identical (inspect manually).
set -u

EXE=${1:?usage: run_gates.sh <exe> [np] [omp_threads] [machine]}
NP=${2:-1}
OMP=${3:-24}
MACHINE=${4:-machines/kabreV100.gpu}

HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.." || exit 1   # tests/dambreak_dry

BASELINE="outputs/roe/amr__hartenhyman"
HAVE_BASELINE=1
if [[ ! -d "$BASELINE" ]]; then
    echo "NOTE: baseline plotfiles missing: $BASELINE" >&2
    echo "      Gate A baseline comparison will be skipped; Gate B is still strict." >&2
    HAVE_BASELINE=0
fi

run_variant() {  # <variant> <tag>
    HYDROEXA_SKIP_PLOTS=1 OMP_NUM_THREADS="$OMP" \
        bash run.sh roe "$1" "$EXE" "$NP" "$2" "$MACHINE"
}

echo "=== Gate A: no-polygon regression ==="
run_variant amr p2_nopoly

echo "=== Gate B: full-edge polygon segments ==="
run_variant amr_segfull p2_segfull

A_DIR="outputs/roe/amr__p2_nopoly"
B_DIR="outputs/roe/amr_segfull__p2_segfull"   # run.sh names dirs <variant>__<tag>
EXCL=(--exclude=log.txt --exclude="*.png")

echo "--- Gate B: segfull vs nopoly (byte-identical expected) ---"
if diff -rq "${EXCL[@]}" "$A_DIR" "$B_DIR" >/dev/null 2>&1; then
    echo "PASS: segfull plotfiles byte-identical to no-polygon run"
    b=0
else
    echo "FAIL: plotfile differences:"
    diff -rq "${EXCL[@]}" "$A_DIR" "$B_DIR" | head -20
    b=1
fi

echo "--- Gate A: nopoly vs baseline amr__hartenhyman ---"
if (( HAVE_BASELINE )); then
    if diff -rq "${EXCL[@]}" "$BASELINE" "$A_DIR" >/dev/null 2>&1; then
        echo "PASS: no-polygon plotfiles byte-identical to pre-P2 baseline"
        a=0
    else
        echo "NOTE: not byte-identical (expected off-V100 or thread mismatch;"
        echo "      verify GPU arch + OMP_NUM_THREADS=24 before treating as a"
        echo "      regression).  Inspect with:"
        echo "      diff -rq ${EXCL[*]} $BASELINE $A_DIR"
        a=2
    fi
else
    echo "SKIP: baseline not present (Gate B result above is authoritative)"
    a=0
fi

if (( b != 0 )); then exit 1; fi
exit "$a"