#!/bin/bash
# =============================================================================
# Peak GPU memory vs grid side N for HydroEXA (AMR) and serghei (uniform)
# =============================================================================
# Run on an allocated V100 node (never on the login node).  For each N this
# samples `nvidia-smi` memory.used and records the peak, plus HydroEXA's own
# arena high-water mark.
#
#   bash memory_sweep.sh hydroexa 256 512 1024 ...
#   bash memory_sweep.sh serghei 256 512 1024 ...
#   bash memory_sweep.sh both 256 512 1024 ...
#
# HydroEXA runs the full t=50 s AMR case (the refined region and the peak
# memory both grow with time).  AMREX_THE_ARENA_INIT_SIZE=0 disables AMReX's
# default 3/4-GPU-memory arena preallocation so nvidia-smi shows the real
# footprint (otherwise every run shows the fixed ~24.4 GB reservation).
#
# serghei runs initialisation only (simLength=0).  Its GPU peak is reached
# during init: verified identical (2362 MiB) for the full 50 s run and the
# init-only run at N=4096.
#
# Environment:
#   HYDRO_MACHINE (default kabreV100.gpu)
#   SERG_MACHINE  (default kabre.gpu)
#   HYDRO_EXE     (relative to repo root, default the kabreV100 double build)
#   SERG_EXE      (absolute, default tests/refcodes/serghei/install_gpu/bin/serghei)
#   RESULT_CSV    (default memory_sweep.csv next to this script)
# =============================================================================
set -u

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=${REPO:-$(cd "${HERE}/../../.." && pwd)}

HYDRO_MACHINE=${HYDRO_MACHINE:-kabreV100.gpu}
SERG_MACHINE=${SERG_MACHINE:-kabre.gpu}
HYDRO_EXE=${HYDRO_EXE:-install/kabreV100-gpu-double/bin/HydroEXA}
SERG_EXE=${SERG_EXE:-${REPO}/tests/refcodes/serghei/install_gpu/bin/serghei}
RESULT_CSV=${RESULT_CSV:-${HERE}/memory_sweep.csv}

TEMPLATE_CASE=amr_4096_bf128
HYDRO_CFG="inputs_${TEMPLATE_CASE}"
SERG_PROFILE="${REPO}/tests/refcodes/serghei/machines/${SERG_MACHINE}"

mkdir -p "${HERE}/memory_sweep_logs"
if [ ! -f "${RESULT_CSV}" ]; then
    echo "code,N,status,peak_gpu_MiB,arena_used_MiB,total_time_s,steps,regrids,note" >> "${RESULT_CSV}"
fi

# Run a command while sampling nvidia-smi memory.used every 50 ms.
run_measured() {
    local memfile=$1 outfile=$2
    shift 2
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
        -lms 50 > "${memfile}" 2>&1 </dev/null &
    local sp=$!
    sleep 0.1
    "$@" > "${outfile}" 2>&1
    MEASURE_RC=$?
    kill -9 "${sp}" 2>/dev/null
    local p
    for p in $(pgrep -x nvidia-smi 2>/dev/null); do kill -9 "${p}" 2>/dev/null; done
    wait "${sp}" 2>/dev/null
    MEASURE_PEAK=$(sort -n "${memfile}" 2>/dev/null | tail -1)
    [ -n "${MEASURE_PEAK}" ] || MEASURE_PEAK=0
}

run_hydroexa() {
    local N=$1
    local tag="mem_${N}"
    local rundir="${HERE}/hydroexa/outputs/${TEMPLATE_CASE}__${tag}"
    local outlog="${HERE}/memory_sweep_logs/hydroexa_${N}.out"
    local memfile="${HERE}/memory_sweep_logs/hydroexa_${N}.mem"
    mkdir -p "${HERE}/memory_sweep_logs"

    rm -rf "${rundir}"
    echo "=== [hydroexa N=${N}] $(date +%H:%M:%S)"
    run_measured "${memfile}" "${outlog}" \
        timeout 3000 env AMREX_THE_ARENA_INIT_SIZE=0 \
        MACHINE="${HYDRO_MACHINE}" EXE="${HYDRO_EXE}" \
        bash "${HERE}/hydroexa/run.sh" "${TEMPLATE_CASE}" 1 "${tag}" "${N}"
    rm -f "${memfile}"

    local log="${rundir}/log.txt"
    local total='' arena='' steps='' regrids='' status='FAIL'
    if [ "${MEASURE_RC}" -eq 0 ] && [ -f "${log}" ]; then status=OK; fi
    if [ -f "${log}" ]; then
        total=$(sed -n 's/^Total Time:[[:space:]]*//p' "${log}" | head -1)
        arena=$(sed -n 's/.*Arena] max space (MB) used.*\[\([0-9]*\) .*/\1/p' "${log}" | head -1)
        steps=$(grep -o '[0-9][0-9]* coarse steps' "${log}" | head -1 | awk '{print $1}')
        regrids=$(grep -c 'distribution map on level' "${log}" 2>/dev/null || true)
    fi
    echo "hydroexa,${N},${status},${MEASURE_PEAK},${arena},${total},${steps},${regrids},arena_init_size=0" >> "${RESULT_CSV}"
    echo "    -> rc=${MEASURE_RC} peak=${MEASURE_PEAK} MiB arena=${arena:-?} total=${total:-?} s"
}

run_serghei() {
    local N=$1
    local L0=$((N / 4))
    local bf=128
    while [ "${bf}" -gt 0 ] && [ $((L0 % bf)) -ne 0 ]; do bf=$((bf / 2)); done
    if [ "${bf}" -le 0 ]; then
        echo "serghei N=${N}: no power-of-two blocking factor for L0=${L0}" >&2
        return 1
    fi

    cd "${HERE}/serghei" || return 1
    local indir="inputs/${N}"
    local nc="${indir}/input.nc"
    local generated=0
    if [ ! -f "${nc}" ]; then
        mkdir -p "${indir}"
        echo "=== [serghei N=${N}] generating input (bf=${bf}, ref_lev=2) $(date +%H:%M:%S)"
        if command -v uv >/dev/null 2>&1; then PY=(uv run python3); else PY=(python3); fi
        "${PY[@]}" make_test_nc.py -o "${nc}" --nx "${N}" \
            --blocking-factor "${bf}" --terrain-ref-lev 2 > \
            "${HERE}/memory_sweep_logs/serghei_${N}_gen.out" 2>&1 || {
                echo "serghei N=${N}: input generation failed" >&2
                rm -rf "${indir}"
                return 1
            }
        generated=1
    fi

    local in="${HERE}/memory_sweep_logs/serghei_in_${N}_$$"
    local out="${HERE}/memory_sweep_logs/serghei_out_${N}_$$"
    local outlog="${HERE}/memory_sweep_logs/serghei_${N}.out"
    local memfile="${HERE}/memory_sweep_logs/serghei_${N}.mem"
    rm -rf "${in}" "${out}"
    mkdir -p "${in}"
    ln -s "${HERE}/serghei/${nc}" "${in}/input.nc"
    cp sw.input "${in}/"
    # simLength=0: initialisation only (peak memory is reached at init)
    sed -e 's/^simLength:.*/simLength: 0/' "${HERE}/serghei/parameters.input" > "${in}/parameters.input"

    echo "=== [serghei N=${N}] running init-only $(date +%H:%M:%S)"
    run_measured "${memfile}" "${outlog}" \
        timeout 600 bash -c '
            if ! type module >/dev/null 2>&1; then
                for _init in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh \
                             /usr/share/lmod/lmod/init/bash /usr/share/Modules/init/bash; do
                    if [ -r "${_init}" ]; then . "${_init}"; break; fi
                done
            fi
            . "$1" || exit 1
            shift
            exec mpirun -np 1 "$1" "$2" "$3" 1
        ' _ "${SERG_PROFILE}" "${SERG_EXE}" "${in}/" "${out}/"
    rm -f "${memfile}"
    rm -rf "${in}" "${out}"
    if [ "${generated}" -eq 1 ]; then rm -rf "${indir}"; fi
    cd "${HERE}" || return 1

    local status='FAIL'
    if [ "${MEASURE_RC}" -eq 0 ] && grep -q 'SIMULATION FINISHED' "${outlog}"; then status=OK; fi
    local elapsed=''
    elapsed=$(sed -r 's/\x1b\[[0-9;]*m//g' "${outlog}" | sed -n 's/.*Time elapsed:[[:space:]]*//p' | tail -1)
    echo "serghei,${N},${status},${MEASURE_PEAK},,,${elapsed},,init_only_simLength0" >> "${RESULT_CSV}"
    echo "    -> rc=${MEASURE_RC} peak=${MEASURE_PEAK} MiB elapsed=${elapsed:-?} s"
}

CODE=${1:?usage: memory_sweep.sh <hydroexa|serghei|both> <N> [N...]}
shift
for N in "$@"; do
    case "${CODE}" in
        hydroexa) run_hydroexa "${N}" ;;
        serghei)  run_serghei "${N}" ;;
        both)
            run_hydroexa "${N}"
            run_serghei "${N}"
            ;;
        *) echo "unknown code: ${CODE}" >&2; exit 1 ;;
    esac
done
