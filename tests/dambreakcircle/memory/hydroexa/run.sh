#!/bin/bash
# ============================================================
# HydroEXA runner — circular dam break (CI test and shared workflows)
# ============================================================
# Generates the terrain input if it is missing, rewrites io.plot_file (and,
# when a target grid N is given, the whole grid definition) into a per-run
# output folder, and launches the solver once (one GPU by default).
#
# Machine-agnostic: no machine name is baked in. Set MACHINE to source
# <repo>/machines/<MACHINE> (module purge/load, compilers, MPI), or leave it
# unset to use the current environment (CI containers, pre-loaded modules).
#
# Usage:
#   bash run.sh [case] [np] [tag] [N]
#     case  single_level_4096 | amr_4096      (default single_level_4096)
#     np    MPI ranks                        (default 1 -> one GPU / GCD)
#     tag   run label                        (default: timestamp)
#     N     target HDF5 grid resolution (e.g. 1024, 4096, 5120, 6144).
#           When given, the config file inputs_<case> is used as a TEMPLATE
#           and the run's grid is resolved for N:
#             - inputs/CircularDambreak_<N>.h5 is generated if missing
#               (make_test_h5.py --nx N --blocking-factor BF --terrain-ref-lev RL)
#             - io.input_file   <- inputs/CircularDambreak_<N>.h5
#             - L0 = N / 2**amr.terrain_ref_lev
#             - amr.blocking_factor <- largest power of two that divides L0
#               and is <= the template's blocking_factor (AMReX rejects
#               non-power-of-two blocking factors)
#             - amr.max_grid_size <- L0 (one box across the level-0 domain)
#             - HydroEXA.h_grad_thresh / umag_grad_thresh are scaled by
#               N / N_template, because the thresholds are |grad h| values and
#               the gradient of a fixed front scales as 1/dx ~ N.
#           Omit N to run the config exactly as written (only io.plot_file
#           is rewritten).
#
# Environment:
#   MACHINE  machine profile under <repo>/machines (default: none)
#   REPO     repository root (default: derived from this script)
#   EXE      HydroEXA binary (default: the single install/*/bin/HydroEXA)
#   OMP_NUM_THREADS  (default 1)
#
# Artifacts (all inside this directory):
#   inputs/CircularDambreak_<N>.h5 generated terrain input (reused across runs)
#   outputs/<case>__<tag>/inputs   exact resolved input that was run
#   outputs/<case>__<tag>/plt*     plotfiles
#   outputs/<case>__<tag>/log.txt  full stdout
# ============================================================
set -u

CASE=${1:-single_level_4096}
NP=${2:-1}
TAG=${3:-$(date +%Y%m%d_%H%M%S)}
N_ARG=${4:-}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../../../.." && pwd)}

if [ -n "${MACHINE:-}" ]; then
    PROFILE="${REPO}/machines/${MACHINE}"
    [ -f "${PROFILE}" ] || { echo "run.sh: machine profile not found: ${PROFILE}" >&2; exit 1; }
    # shellcheck disable=SC1090
    . "${PROFILE}" || exit 1
fi

if [ -z "${EXE:-}" ]; then
    mapfile -t _candidates < <(ls -d "${REPO}/install"/*/bin/HydroEXA 2>/dev/null)
    if [ "${#_candidates[@]}" -ne 1 ]; then
        echo "run.sh: cannot pick a single HydroEXA binary under ${REPO}/install/; set EXE" >&2
        printf '  %s\n' "${_candidates[@]}" >&2
        exit 1
    fi
    EXE=${_candidates[0]}
fi
# binaries may be given absolute or relative to the repository root
case "${EXE}" in
    /*) ;;
    *)  EXE="${REPO}/${EXE}" ;;
esac
[ -x "${EXE}" ] || { echo "run.sh: executable not found: ${EXE}" >&2; exit 1; }

cd "${HERE}" || exit 1

CFG="inputs_${CASE}"
[ -f "${CFG}" ] || { echo "run.sh: input config not found: ${CFG}" >&2; exit 1; }

# Grid settings the input file was written for: level 0 = HDF5 / 2**ref_lev and
# level 0 must be a multiple of blocking_factor.
BF=$(sed -n 's/^amr\.blocking_factor[[:space:]]*=[[:space:]]*\([0-9]\{1,\}\).*/\1/p' "${CFG}" | head -n1)
RL=$(sed -n 's/^amr\.terrain_ref_lev[[:space:]]*=[[:space:]]*\([0-9]\{1,\}\).*/\1/p' "${CFG}" | head -n1)
H5_CFG=$(sed -n 's/^io\.input_file[[:space:]]*=[[:space:]]*"\{0,1\}\([^"]*\)"\{0,1\}.*/\1/p' "${CFG}" | head -n1)
[ -n "${BF}" ] && [ -n "${RL}" ] && [ -n "${H5_CFG}" ] || {
    echo "run.sh: cannot read amr.blocking_factor / amr.terrain_ref_lev / io.input_file from ${CFG}" >&2
    exit 1; }

H5_BASE=${H5_CFG##*/}
BASE_N=${H5_BASE#CircularDambreak_}
BASE_N=${BASE_N%.h5}
case "${BASE_N}" in ''|*[!0-9]*) BASE_N='' ;; esac

if [ -n "${N_ARG}" ]; then
    case "${N_ARG}" in
        *[!0-9]*) echo "run.sh: N must be a positive integer, got '${N_ARG}'" >&2; exit 1 ;;
    esac
    N=${N_ARG}
    [ "${N}" -gt 0 ] || { echo "run.sh: N must be positive, got '${N}'" >&2; exit 1; }
    [ -n "${BASE_N}" ] || {
        echo "run.sh: N requires the template io.input_file to be CircularDambreak_<N>.h5 (got '${H5_CFG}')" >&2
        exit 1; }

    POW2=$((1 << RL))
    [ $((N % POW2)) -eq 0 ] || {
        echo "run.sh: N=${N} is not divisible by 2**amr.terrain_ref_lev=${POW2} (L0 must be an integer)" >&2
        exit 1; }
    L0=$((N / POW2))

    # AMReX requires a power-of-two blocking factor that divides L0.
    BF_EFF=${BF}
    while [ "${BF_EFF}" -gt 0 ] && [ $((L0 % BF_EFF)) -ne 0 ]; do
        BF_EFF=$((BF_EFF / 2))
    done
    [ "${BF_EFF}" -gt 0 ] || {
        echo "run.sh: no power-of-two blocking factor divides L0=${L0}" >&2
        exit 1; }
    [ "${BF_EFF}" -eq "${BF}" ] || \
        echo "=== grid: blocking_factor ${BF} -> ${BF_EFF} (largest power of two dividing L0=${L0})"

    MGS=${L0}
    H5="inputs/CircularDambreak_${N}.h5"
    SCALE=$(awk -v a="${N}" -v b="${BASE_N}" 'BEGIN { printf "%.12g", a / b }')
else
    N=${BASE_N}
    BF_EFF=${BF}
    MGS=''
    H5=${H5_CFG}
    SCALE=''
fi

mkdir -p inputs || exit 1
if [ ! -f "${H5}" ]; then
    echo "=== input: generating ${H5} (nx=${N}, blocking_factor=${BF_EFF}, terrain_ref_lev=${RL})"
    if command -v uv >/dev/null 2>&1; then PY=(uv run python3); else PY=(python3); fi
    "${PY[@]}" make_test_h5.py -o "${H5}" --nx "${N}" \
        --blocking-factor "${BF_EFF}" --terrain-ref-lev "${RL}" || exit 1
else
    echo "=== input: using existing ${H5}"
fi

RUNDIR="outputs/${CASE}__${TAG}"
mkdir -p "${RUNDIR}" || exit 1
if [ -z "${N_ARG}" ]; then
    sed -e "s#^io.plot_file.*#io.plot_file = \"${RUNDIR}/plt\"#" "${CFG}" > "${RUNDIR}/inputs" || exit 1
else
    awk -v plot="${RUNDIR}/plt" -v h5="${H5}" -v bf="${BF_EFF}" \
        -v mgs="${MGS}" -v sc="${SCALE}" '
        /^io\.plot_file/          { print "io.plot_file = \"" plot "\""; next }
        /^io\.input_file/         { print "io.input_file = " h5; next }
        /^amr\.blocking_factor/   { print "amr.blocking_factor = " bf; next }
        /^amr\.max_grid_size/     { print "amr.max_grid_size = " mgs; next }
        /^HydroEXA\.(h|umag)_grad_thresh/ {
            out = $1 "      =";
            for (i = 3; i <= NF; i++) out = out " " sprintf("%.6g", $i * sc);
            print out; next
        }
        { print }
    ' "${CFG}" > "${RUNDIR}/inputs" || exit 1
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
echo "=== dambreakcircle/hydroexa ${CASE} tag=${TAG} np=${NP}"
if [ -n "${N_ARG}" ]; then
    echo "=== grid:      N=${N} L0=${L0} blocking_factor=${BF_EFF} max_grid_size=${MGS} thresh_scale=${SCALE}"
fi
echo "=== exe:       ${EXE}"
echo "=== artifacts: ${RUNDIR}/"

# Select the MPI launcher: mpirun where available (Kabre), otherwise srun on
# Slurm-only systems such as Frontier.
if command -v mpirun >/dev/null 2>&1; then
    MPI_LAUNCH=(mpirun -np "${NP}")
elif command -v srun >/dev/null 2>&1; then
    MPI_LAUNCH=(srun -n "${NP}")
else
    echo "$(basename "$0"): no MPI launcher found (need mpirun or srun)" >&2
    exit 1
fi

"${MPI_LAUNCH[@]}" "${EXE}" "${RUNDIR}/inputs" 2>&1 | tee "${RUNDIR}/log.txt"
STATUS=${PIPESTATUS[0]}
echo "hydroexa/${CASE} exit status: ${STATUS}"
exit "${STATUS}"
