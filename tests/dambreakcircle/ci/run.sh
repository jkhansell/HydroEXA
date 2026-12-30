#!/bin/bash
# ============================================================
# CI test entrypoint — circular dam break (HydroEXA only)
# ============================================================
# Runs the HydroEXA CI test through ./hydroexa/run.sh (one GPU by default).
# The serghei comparison is deliberately not part of the CI test; it is run
# by the workflows under ../scaling/ and ../memory/.
#
# Usage:
#   bash run.sh [case] [np] [tag] [N]
#     case  single_level_4096 | amr_4096      (default single_level_4096)
#     np    MPI ranks                         (default 1 -> one GPU)
#     tag   run label                         (default ci_<timestamp>)
#     N     optional target grid resolution   (passed to hydroexa/run.sh)
#
# Environment:
#   MACHINE  HydroEXA profile under <repo>/machines (e.g. kabreV100.gpu)
#   EXE      HydroEXA binary (absolute or relative to repo)
#   OMP_NUM_THREADS, REPO as in hydroexa/run.sh
# ============================================================
set -euo pipefail

CASE=${1:-single_level_4096}
NP=${2:-1}
TAG=${3:-ci_$(date +%Y%m%d_%H%M%S)}
N=${4:-}

HERE=$(cd "$(dirname "$0")" && pwd)
ARGS=("${CASE}" "${NP}" "${TAG}")
if [ -n "${N}" ]; then
    ARGS+=("${N}")
fi

exec bash "${HERE}/hydroexa/run.sh" "${ARGS[@]}"
