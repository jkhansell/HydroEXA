# Circular Dam Break — CI test

HydroEXA-only CI check for the circular dam break. It runs one GPU per test
through `hydroexa/run.sh`, generates the HDF5 terrain input if needed (into
this directory's own `hydroexa/inputs/` cache), and writes the plotfiles and
solver log to `hydroexa/outputs/<case>__<tag>/`.

The serghei comparison is not part of CI; see `../scaling/` and `../memory/`
for the two-code workflows.

## Test Case

- **Domain**: 1024 m × 1024 m (square)
- **Grid**: 4096×4096 cells at the finest level (dx = 0.25 m)
- **Dam**: circular column, radius = 256 m, centred at (512 m, 512 m)
- **Initial conditions**: inside dam h = 1.0 m; outside h = 0.5 m; hu = hv = 0
- **Bathymetry**: flat, z = 0.0 m
- **Boundary conditions**: reflective walls on all four sides
- **Simulation time**: t = 0 → 50 s
- **CFL**: 0.5

## Layout

```
tests/dambreakcircle/ci/
├── README.md
├── run.sh                      # CI entrypoint -> hydroexa/run.sh
├── run_tests.slurm             # example SLURM wrapper
└── hydroexa/                   # standalone HydroEXA CI assets
    ├── run.sh                  # input generation + solve (1 GPU)
    ├── make_test_h5.py         # HDF5 terrain generator
    ├── inputs_single_level_4096
    ├── inputs_amr_4096         # 3 levels, L0 1024 -> L2 4096
    ├── inputs_amr_4096_bf128
    ├── inputs_amr_5120, inputs_amr_6144
    ├── inputs/                 # generated CircularDambreak_<N>.h5 (cache)
    ├── outputs/                # <case>__<tag>/: plt*, log.txt, inputs
    └── plot_amrex_output.py · visualize.py · …  # analysis tools
```

The runner is machine-agnostic: no machine name is baked in. Set `MACHINE` to
source the matching profile under `<repo>/machines/`, or leave it unset to run
in the current environment.

## Running (CI)

```bash
cd tests/dambreakcircle/ci

# HydroEXA single-level CI case, 1 GPU
MACHINE=kabreV100.gpu bash run.sh

# HydroEXA AMR case
MACHINE=kabreV100.gpu bash run.sh amr_4096

# Scale the AMR case to another grid side N (4th arg):
# regenerates CircularDambreak_<N>.h5 if needed and rewrites the inputs
# (blocking factor, max_grid_size, scaled grad thresholds)
MACHINE=kabreV100.gpu bash run.sh amr_4096 1 mytag 5120
```

For SLURM:

```bash
cd tests/dambreakcircle/ci
MACHINE=kabreV100.gpu \
EXE=install/kabreV100-gpu-double/bin/HydroEXA \
CASE=amr_4096 \
    sbatch run_tests.slurm
```

The runner generates its input on the fly when missing, rewrites the I/O path
into a per-run folder (`hydroexa/outputs/<case>__<tag>/`) and launches through
MPI as `mpirun -np <ranks>`. The optional 4th argument `N` runs the
`inputs_<case>` template at another grid side: `amr.blocking_factor` is
reduced to the largest power of two dividing `L0 = N / 2**terrain_ref_lev`,
`amr.max_grid_size = L0`, and `h/umag_grad_thresh` are scaled by
`N / N_template`.

Artifacts: `hydroexa/outputs/<case>__<tag>/` containing `plt*`, `log.txt` and
the exact resolved `inputs`.

Environment overrides: `REPO`, `EXE`, `OMP_NUM_THREADS` (default 1). The
runner only autodetects `install/*/bin/HydroEXA` when exactly one install
exists; with several (e.g. Kabré) pass `EXE`, absolute or relative to `REPO`.

## AMR configuration (`amr_4096`)

- **max_level**: 2 (3 levels: 0, 1, 2)
- **ref_ratio**: 2× between levels
- **terrain_ref_lev**: 2 (terrain loaded at level 2, interpolated up)
- **Level 0**: 1024×1024 (dx = 1.0 m)
- **Level 1**: 2048×2048 (dx = 0.5 m)
- **Level 2**: 4096×4096 (dx = 0.25 m) — terrain reference
- **blocking_factor**: 32, **max_grid_size**: 2048

Tagging thresholds refine only the wavefront, not the whole dam region
(`h_grad_thresh = 0.3 0.8 1.2`, `umag_grad_thresh = 0.3 0.8 1.2`).

## Analysis

- `hydroexa/plot_amrex_output.py` — plot HydroEXA plotfiles
- `hydroexa/visualize.py` — interactive visualization
- `hydroexa/audit.py` — DEM hole detection
