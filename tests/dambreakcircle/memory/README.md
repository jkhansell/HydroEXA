# Circular dam break — GPU memory variation

JUBE workflows for the peak GPU-memory campaign of the circular dam break,
matching the CI test case in `../ci/`. The strong-scaling study lives in
`../scaling/`.

```
memory/
├── hydroexa/     # self-contained HydroEXA AMR sweep (peak memory + arena)
├── serghei/      # self-contained serghei uniform sweep (peak memory at init)
└── memory_sweep.sh  # legacy manual sequential sweep helper
```

Each workflow owns its local runner/generator copies, input configs, generated
`inputs/` cache and `outputs/` directory:

| workflow | data directory | outputs |
|---|---|---|
| `hydroexa/` | `hydroexa/` | `hydroexa/outputs/` |
| `serghei/` | `serghei/` | `serghei/outputs/` |

## Quick start on Kabré V100

```bash
cd hydroexa
./juberun.sh kabre-v100            # submit one exclusive job per grid N
# after `squeue -u $USER` is empty:
./juberesults.sh

cd ../serghei
./juberun.sh kabre-v100
# after `squeue -u $USER` is empty:
./juberesults.sh
```

The default `grid` list in each `jobsubs.yaml` is

```
256 512 1024 2048 3072 4096 5120 6144 8192 10240 12288 14336 14848 15360 15872 16384
```

Edit that one parameter to narrow or extend the sweep; grid sizes that are
multiples of 512 keep `blocking_factor = 128` at `terrain_ref_lev = 2`.
Machine selection is a JUBE tag (`kabre-v100`, `kabre-l40s`, `frontier`,
`aurora`, `local`), as in the strong-scaling workflows; see the per-code
READMEs.

## What each job measures

Every parameter point submits one self-contained SLURM job with
`#SBATCH --exclusive`, one node, and one MPI rank (one GPU). While the solver
runs, the job samples

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits
```

every 50 ms and records the maximum in `memory.txt` as `peak_gpu_mib`.

* **HydroEXA** runs the full `t = 0 → 50 s` AMR case with
  `AMREX_THE_ARENA_INIT_SIZE=0`. Disabling AMReX's default three-quarter-GPU
  arena preallocation makes `nvidia-smi` show the actual footprint rather than
  the fixed ~24.4 GB reservation on a V100; the job also parses the solver
  log's `[The Arena] max space (MB) used` high-water mark into
  `arena_used_mb`.
* **serghei** runs initialisation only (`simLength = 0`). Its peak GPU memory
  is reached during initialisation (verified identical to the full 50 s run at
  `N = 4096`), while `Time elapsed` in the job log is the init/IO time. This
  keeps the high-`N` sweep feasible and makes the memory measurement cheap.

The serghei workflow generates the NetCDF input into a per-job temporary
directory and removes it (and serghei's temporary output directory) on exit;
an already cached `serghei/inputs/<N>/input.nc` is reused read-only via
symlink. HydroEXA's HDF5 input is small and is generated once into
`hydroexa/inputs/CircularDambreak_<N>.h5`.

## Requirements before submitting

* solver binaries named by `exe` for the selected tag (HydroEXA GPU build and
  the serghei GPU build);
* `uv` on the submitting machine (JUBE itself is the workspace dependency);
* for serghei high `N`, enough shared disk space in the JUBE work directory for
  the temporary NetCDF input and output (cleaned on exit).
