# HydroEXA dambreak — serghei benchmark

This directory contains the serghei benchmark configuration for the rectangular
dam-break test case, mirroring the HydroEXA dambreak battery under
`tests/dambreak/solvers/`.

## Test Case

Rectangular dam-break (SWASHES benchmark):
- **Domain**: 10m × 0.5m (x × y)
- **Dam location**: x = 5.0m
- **Upstream water depth**: hl = 0.005m
- **Downstream water depth**: hr = 0.001m
- **Level-0 resolution**: 256 × 16 cells
- **Terrain**: flat (z = 0)
- **Terrain refinement**: 1x (single-level, matches HydroEXA AMR level-0)
- **Simulation time**: 30s
- **CFL**: 0.5

## Files

| File | Description |
|------|-------------|
| `make_test_nc.py` | Python script to generate the NetCDF input file |
| `dambreak.nc` | NetCDF input file (generated) |
| `parameters.input` | Serghei simulation parameters |
| `sw.input` | Shallow water specific parameters |
| `run.sh` | Runner script |
| `README.md` | This file |

## Usage

### 1. Generate the NetCDF input file

```bash
python3 make_test_nc.py -o dambreak.nc
```

Custom parameters:
```bash
python3 make_test_nc.py --hl 0.005 --hr 0.001 --x0 5.0 --L 10.0 --width 0.5 \
    --nx 256 --ny 16 --terrain-ref-lev 1 -o dambreak.nc
```

### 2. Run with serghei

```bash
bash run.sh [np] [serghei_exe]
```

Examples:
```bash
bash run.sh 1                          # 1 rank, find serghei in PATH
bash run.sh 4                          # 4 ranks
bash run.sh 4 /path/to/serghei         # 4 ranks, specific binary
```

## NetCDF Format

The generated `dambreak.nc` follows the serghei NetCDF input convention:

**Dimensions:**
- `t` (size 1) — time (static initial condition)
- `y` (size = ny × 2^terrain_ref_lev) — y cells
- `x` (size = nx × 2^terrain_ref_lev) — x cells

**Variables:**
| Variable | Dimensions | Type | Description |
|----------|-----------|------|-------------|
| `t` | (t) | double | Simulation time |
| `x` | (x) | double | X cell-center coordinates (m) |
| `y` | (y) | double | Y cell-center coordinates (m) |
| `z` | (y, x) | double | Bathymetry / ground elevation (m) |
| `h` | (y, x) | double | Water depth (m) |
| `u` | (y, x) | double | X-velocity (m/s) |
| `v` | (y, x) | double | Y-velocity (m/s) |

All field variables have `_FillValue = NaN`.

## Comparison with HydroEXA

| Parameter | HydroEXA | Serghei |
|-----------|----------|---------|
| Max time | `HydroEXA.max_time = 30` | `simLength = 30.0` |
| CFL | `HydroEXA.cfl = 0.5` | `cfl = 0.5` |
| Solver | `Roe` | Default (Roe-type) |
| BC (X) | `lo_bc=1 0, hi_bc=1 0` (transmissive) | `BCtype=PERIODIC` |
| BC (Y) | Reflective | Periodic (via BCtype) |
| Input | HDF5 (`RectangularDambreak.h5`) | NetCDF (`dambreak.nc`) |
| Output | HDF5 plotfiles | NetCDF plotfiles |
| Friction | None | `friction=none` |

Note: Boundary conditions differ slightly (HydroEXA uses transmissive X + reflective Y,
serghei uses periodic via `BCtype=PERIODIC`). For a pure flux comparison, periodic BCs
eliminate boundary effects entirely.
