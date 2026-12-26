#!/bin/bash
# ============================================================
# serghei runner — circular dam break reference (shared by scaling/memory)
# ============================================================
# Generates the NetCDF input if it is missing and runs serghei once
# (one GPU / one thread by default) on the same grid as HydroEXA.
#
# Machine-agnostic: no machine name is baked in. Set MACHINE to source
# <repo>/tests/refcodes/serghei/machines/<MACHINE>, or leave it unset to use
# the current environment.
#
# Usage:
#   bash run.sh [grid] [np] [threads] [tag]
#     grid     NetCDF resolution               (default 4096)
#     np       MPI ranks                       (default 1 -> one GPU)
#     threads  serghei thread argument         (default 1)
#     tag      run label                       (default: timestamp)
#
# Environment:
#   MACHINE  serghei profile under tests/refcodes/serghei/machines (default: none)
#   REPO     repository root (default: derived from this script)
#   EXE      serghei binary (default: tests/refcodes/serghei/install_gpu/bin/serghei)
#   BLOCKING_FACTOR, TERRAIN_REF_LEV  grid tailoring (default 32 / 2)
#
# Artifacts (all inside this directory):
#   inputs/<grid>/input.nc       NetCDF input (generated once)
#   outputs/<grid>__<tag>/       output.nc, domainTimeSeries.out,
#                                log.out (serghei's timer breakdown),
#                                stdout.out (captured stdout)
# ============================================================
set -u

CASE=${1:-4096}
NP=${2:-1}
THREADS=${3:-1}
TAG=${4:-$(date +%Y%m%d_%H%M%S)}

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../../../.." && pwd)}

# A batch shell is non-interactive, so Lmod may not be initialised yet.
if ! type module >/dev/null 2>&1; then
    for _init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh \
                 /usr/share/lmod/lmod/init/bash /usr/share/Modules/init/bash; do
        if [ -r "${_init}" ]; then
            # shellcheck disable=SC1090
            . "${_init}"
            break
        fi
    done
fi

if [ -n "${MACHINE:-}" ]; then
    PROFILE="${REPO}/tests/refcodes/serghei/machines/${MACHINE}"
    if [ ! -f "${PROFILE}" ]; then
        echo "run.sh: serghei profile not found: ${PROFILE}" >&2
        echo "available serghei profiles under ${REPO}/tests/refcodes/serghei/machines:" >&2
        ( cd "${REPO}/tests/refcodes/serghei/machines" 2>/dev/null && ls -1 ) >&2
        echo "note: serghei profiles are not the HydroEXA ones (Kabré uses MACHINE=kabre.gpu)" >&2
        exit 1
    fi
    # shellcheck disable=SC1090
    . "${PROFILE}" || exit 1
fi

command -v mpirun >/dev/null 2>&1 || {
    echo "run.sh: mpirun not found; set MACHINE=<profile> (e.g. MACHINE=kabre.gpu)" >&2
    exit 1
}

EXE=${EXE:-${REPO}/tests/refcodes/serghei/install_gpu/bin/serghei}
# binaries may be given absolute or relative to the repository root
case "${EXE}" in
    /*) ;;
    *)  EXE="${REPO}/${EXE}" ;;
esac
[ -x "${EXE}" ] || { echo "run.sh: serghei not found: ${EXE}" >&2; exit 1; }

BLOCKING_FACTOR=${BLOCKING_FACTOR:-32}
TERRAIN_REF_LEV=${TERRAIN_REF_LEV:-2}

cd "${HERE}" || exit 1

INDIR="inputs/${CASE}"
OUTDIR="outputs/${CASE}__${TAG}"
mkdir -p "${INDIR}" outputs || exit 1

if [ ! -f "${INDIR}/input.nc" ]; then
    echo "=== input: generating ${INDIR}/input.nc"
    if command -v uv >/dev/null 2>&1; then PY=(uv run python3); else PY=(python3); fi
    "${PY[@]}" make_test_nc.py -o "${INDIR}/input.nc" --nx "${CASE}" \
        --blocking-factor "${BLOCKING_FACTOR}" \
        --terrain-ref-lev "${TERRAIN_REF_LEV}" || exit 1
else
    echo "=== input: using existing ${INDIR}/input.nc"
fi
cp parameters.input sw.input "${INDIR}/" || exit 1

# serghei refuses to run if the output directory already exists
rm -rf "${OUTDIR}"

echo "=== dambreakcircle/serghei ${CASE} tag=${TAG} np=${NP} threads=${THREADS}"
echo "=== exe:       ${EXE}"
echo "=== input:     ${INDIR}/"
echo "=== artifacts: ${OUTDIR}/"

LOG=$(mktemp) || exit 1
mpirun -np "${NP}" "${EXE}" "${INDIR}/" "${OUTDIR}/" "${THREADS}" >"${LOG}" 2>&1
STATUS=$?
# serghei writes its own log.out (SERGHEI TIMERS / load balance) into OUTDIR,
# so the captured stdout must land in a different file or it would clobber it.
mkdir -p "${OUTDIR}"
mv "${LOG}" "${OUTDIR}/stdout.out"
grep -E 'SIMULATION FINISHED|Time elapsed|ERROR' "${OUTDIR}/stdout.out" | tail -n 5
echo "serghei/${CASE} exit status: ${STATUS}"
exit "${STATUS}"
