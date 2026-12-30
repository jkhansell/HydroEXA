#!/bin/bash
# =============================================================================
# Build the serghei result table once the submitted job has finished.
#
#   ./juberesults.sh                  # analyse runs/ and write the CSV
#   ./juberesults.sh --id 1           # only benchmark id 1
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

exec uv run jube result runs -a "$@"
