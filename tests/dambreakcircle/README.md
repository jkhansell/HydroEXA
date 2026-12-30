# Circular Dam Break Benchmark

Umbrella directory for the circular dam-break suites: the regular CI check,
the strong-scaling JUBE workflows and the GPU peak-memory JUBE workflows.
Each campaign is self-contained: it owns its local runner/generator copies,
input templates, generated `inputs/` cache, `outputs/` and result tables.

```
tests/dambreakcircle/
├── ci/           # CI test — HydroEXA only, 1 GPU, no serghei comparison
│   ├── hydroexa/ # standalone HydroEXA runner, generator, configs, inputs/, outputs/
│   ├── run.sh
│   ├── run_tests.slurm
│   └── README.md
├── scaling/      # JUBE strong-scaling workflows
│   ├── hydroexa/ # self-contained workflow + runner/generator/configs/inputs/outputs
│   ├── serghei/  # self-contained workflow + generator/configs/inputs/outputs
│   └── README.md
└── memory/       # JUBE GPU peak-memory workflows
    ├── hydroexa/ # self-contained workflow + runner/generator/configs/inputs/outputs
    ├── serghei/  # self-contained workflow + generator/configs/inputs/outputs
    ├── memory_sweep.sh
    └── README.md
```

| folder | purpose | docs |
|---|---|---|
| `ci/` | HydroEXA-only CI test on a single GPU | [`ci/README.md`](ci/README.md) |
| `scaling/` | CPU / GPU / full-node strong-scaling sweeps for both codes | [`scaling/README.md`](scaling/README.md) |
| `memory/` | Peak GPU memory versus grid resolution for both codes | [`memory/README.md`](memory/README.md) |

The workflow scripts still reference repository-level build artifacts and
machine profiles (`machines/`, `tests/refcodes/serghei/machines/`, installed
binaries, and `uv`), but no campaign depends on another campaign's files.

## Quick start

```bash
# CI (HydroEXA only, one GPU)
cd ci
MACHINE=kabreV100.gpu bash run.sh amr_4096 1

# Strong scaling (JUBE, one exclusive job per parameter point)
cd ../scaling/hydroexa && ./juberun.sh kabre-v100 && ./juberesults.sh
cd ../serghei        && ./juberun.sh kabre-v100 && ./juberesults.sh

# GPU peak memory (JUBE, one exclusive job per grid N)
cd ../../memory/hydroexa && ./juberun.sh kabre-v100 && ./juberesults.sh
cd ../serghei            && ./juberun.sh kabre-v100 && ./juberesults.sh
```

The JUBE workflows select machines with a tag (`kabre-v100`, `kabre-l40s`,
`frontier`, `aurora`, `local`). Each writes generated inputs into its own
`inputs/` cache and solver outputs into its own `outputs/` directory.

The serghei comparison is intentionally not part of `ci/`; it is exercised by
the scaling and memory campaigns.

## Test case

- **Domain**: 1024 m × 1024 m
- **Grid**: 4096×4096 cells at the finest level (dx = 0.25 m)
- **Dam**: circular column, radius = 256 m, centred at (512 m, 512 m)
- **Initial conditions**: inside dam h = 1.0 m; outside h = 0.5 m; hu = hv = 0
- **Bathymetry**: flat, z = 0.0 m
- **Boundary conditions**: reflective walls on all four sides
- **Simulation time**: t = 0 → 50 s
- **CFL**: 0.5

See `ci/README.md`, `scaling/README.md` and `memory/README.md` for the
parameters, result columns and machine tags of each workflow.
