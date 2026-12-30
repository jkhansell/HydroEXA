#!/bin/bash
# =============================================================================
# Submit the circular dam break sweep for one machine.
#
#   ./juberun.sh kabre-v100              # submit all cases x configs
#   ./juberun.sh kabre-v100 --debug      # parse/substitute only, no sbatch
#
# The machine tag selects the platform block in jobsubs.yaml (partition,
# machine profile, binary, GPUs/CPUs per node). See ./README.md.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

TAG=${1:?usage: juberun.sh <machine-tag> [extra jube run options]}
shift

exec uv run jube run jobsubs.yaml -t "$TAG" -e "$@"
