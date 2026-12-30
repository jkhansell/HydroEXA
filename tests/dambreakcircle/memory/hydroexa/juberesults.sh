#!/bin/bash
# =============================================================================
# Build the HydroEXA memory-variation table once the jobs have finished.
#
#   ./juberesults.sh                  # analyse runs/ and write the CSV
#   ./juberesults.sh --id 1           # only benchmark id 1
#
# Wait until "squeue -u $USER" is empty: the analyser reads log.txt,
# memory.txt and status.txt copied back into each JUBE work directory.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

exec uv run jube result runs -a "$@"
