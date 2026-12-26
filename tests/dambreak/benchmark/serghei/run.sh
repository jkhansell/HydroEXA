#!/bin/bash
# ============================================================
# run.sh — serghei dambreak benchmark runner
# ============================================================
# Usage:
#   bash run.sh [np] [serghei_exe]
#
#   np          MPI ranks (default 1)
#   serghei_exe path to the serghei binary (default: find in PATH)
#
# This runs the rectangular dam-break benchmark that mirrors the
# HydroEXA dambreak test case (SWASHES benchmark).
#
# Prerequisites:
#   1. Generate the NetCDF input file:
#      python3 make_test_nc.py [-o dambreak.nc]
#   2. The serghei binary must be built with SERGHEI_INPUT_NETCDF
# ============================================================

set -u

NP=${1:-1}
SERGHEI_EXE=${2:-$(which serghei 2>/dev/null || echo "serghei")}

cd "$(dirname "$0")" || exit 1

# Check if input file exists
if [ ! -f "dambreak.nc" ]; then
    echo "ERROR: dambreak.nc not found. Run:"
    echo "  python3 make_test_nc.py"
    exit 1
fi

# Check if serghei binary exists
if [ ! -x "${SERGHEI_EXE}" ]; then
    echo "ERROR: serghei binary not found at: ${SERGHEI_EXE}"
    echo "Build serghei with: bash configure.sh && cd build_gpu && make -j"
    exit 1
fi

echo "=== serghei dambreak benchmark ==="
echo "=== np=${NP} exe=${SERGHEI_EXE}"
echo "=== input: dambreak.nc"

# Run serghei with the input directory
mpirun -np "${NP}" "${SERGHEI_EXE}" input 2>&1 | tee log.txt

STATUS=${PIPESTATUS[0]}
echo "=== exit status: ${STATUS}"

exit "${STATUS}"
