#!/bin/bash
# =============================================================================
# Submit the HydroEXA circular dam-break memory-variation sweep.
#
#   ./juberun.sh kabre-v100              # submit all grid N points
#   ./juberun.sh kabre-v100 --debug      # parse/substitute only, no sbatch
#
# The machine tag selects the platform block in jobsubs.yaml (partition,
# machine profile, binary, GPUs). See ./README.md.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

TAG=${1:?usage: juberun.sh <machine-tag> [extra jube run options]}
shift

# JUBE's --debug is a global option and must precede the "run" subcommand.
if [ "${1:-}" = "--debug" ]; then
    shift
    exec uv run jube --debug run jobsubs.yaml -t "$TAG" -e "$@"
fi

exec uv run jube run jobsubs.yaml -t "$TAG" -e "$@"
