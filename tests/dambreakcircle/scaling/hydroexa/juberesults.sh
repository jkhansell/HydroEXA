#!/bin/bash
# =============================================================================
# Build the result table once the submitted jobs have finished.
#
#   ./juberesults.sh                     # analyse runs/ and write the CSV
#   ./juberesults.sh --id 1              # only benchmark id 1
#
# Wait until "squeue -u $USER" is empty: the analyser reads the solver logs and
# the status marker that each job copies back into its JUBE work directory.
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

exec uv run jube result runs -a "$@"
