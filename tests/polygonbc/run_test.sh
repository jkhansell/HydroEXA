#!/usr/bin/env bash
# Compile & run the PolygonBC.H / SegmentBC.H geometry unit tests.
# PolygonBC.H uses amrex::Vector, so the tests need AMReX's base headers.
# Uses a real configured AMReX_Config.H when AMREX_CFG_DIR is set; otherwise
# writes a minimal host-only config under TMPDIR so the header-only geometry
# tests also run standalone.  Honours $CXX so cluster profiles (e.g. through
# ./scripts/with-machine frontier.cpu -- bash tests/polygonbc/run_test.sh)
# work.
set -euo pipefail
cd "$(dirname "$0")"

AMREX_BASE="${AMREX_BASE:-../../tpl/amrex/Src/Base}"
CXX_BIN="${CXX:-g++}"
BIN_DIR="${BIN_DIR:-/tmp/polygonbc_tests}"
mkdir -p "$BIN_DIR"

# Prefer a real configured AMReX tree when AMREX_CFG_DIR points at one
# (the directory containing the generated AMReX_Config.H), e.g. after the
# HydroEXA superbuild has configured AMReX.  Otherwise fall back to a minimal
# host-only config so the header-only geometry tests also run standalone.
if [ -n "${AMREX_CFG_DIR:-}" ] && [ -f "${AMREX_CFG_DIR}/AMReX_Config.H" ]; then
    cfg_inc=(-I"${AMREX_CFG_DIR}")
else
    cfg_dir="${TMPDIR:-/tmp}/polygonbc_amrex_config"
    mkdir -p "$cfg_dir"
    cat > "$cfg_dir/AMReX_Config.H" <<'EOF'
#ifndef AMREX_CONFIG_H_
#define AMREX_CONFIG_H_
#define AMREX_SPACEDIM 2
#define BL_SPACEDIM 2
#define BL_NO_FORT
#endif
EOF
    cfg_inc=(-I"$cfg_dir")
fi

cxxflags=(-std=c++20 -O2 -Wall -Wextra -Werror
          "${cfg_inc[@]}" -isystem "$AMREX_BASE" -I../../include)

for t in test_polygonbc test_segmentbc; do
    "$CXX_BIN" "${cxxflags[@]}" -o "$BIN_DIR/$t" "$t.cpp"
    "$BIN_DIR/$t"
done

# test_gate_polys needs the polygon files from dambreak_dry/polygonbc/
"$CXX_BIN" "${cxxflags[@]}" -o "$BIN_DIR/test_gate_polys" "test_gate_polys.cpp"
POLY_DIR="$(cd ../dambreak_dry/polygonbc && pwd)"
"$BIN_DIR/test_gate_polys" "$POLY_DIR"