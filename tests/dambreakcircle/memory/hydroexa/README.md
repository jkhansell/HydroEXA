# HydroEXA — GPU memory variation

JUBE workflow for the HydroEXA side of the circular dam-break memory campaign.
It runs the `amr_4096_bf128` case for each requested grid `N` using the local
`./run.sh` (which generates the HDF5 input in this directory's `inputs/` if
needed, resolves the grid-dependent blocking factor and thresholds, and runs
the full `t = 0 → 50 s` AMR simulation).

Each job:

1. requests one exclusive GPU node (`#SBATCH --exclusive`, 1 rank, 1 GPU);
2. sets `AMREX_THE_ARENA_INIT_SIZE=0` so AMReX does not preallocate the usual
   3/4 of GPU memory (otherwise `nvidia-smi` always reports ~24.4 GB on a V100
   and hides the real footprint);
3. samples `nvidia-smi --query-gpu=memory.used` every 50 ms while the solver
   runs and records the peak in `memory.txt` (`peak_gpu_mib`);
4. parses the solver log's `[The Arena] max space (MB) used` line into
   `arena_used_mb` and counts `distribution map on level` regrid lines;
5. copies `log.txt`, `memory.txt` and `status.txt` back to the JUBE work
   directory for `juberesults.sh`.

## Sweep

Edit `grid` in `jobsubs.yaml`; the default is

```
256 512 1024 2048 3072 4096 5120 6144 8192 10240 12288 14336 14848 15360 15872 16384
```

Grids divisible by `512` preserve `blocking_factor = 128` at
`terrain_ref_lev = 2` (`L0 = N / 4`). Use multiples of 512 when extending the
sweep; the runner reduces the blocking factor automatically for odd sizes.

## Selecting the machine

| tag | partition | machine profile | binary (`exe`) |
|---|---|---|---|
| `kabre-v100` | `nukwa-v100` | `kabreV100.gpu` | `install/kabreV100-gpu-double/bin/HydroEXA` |
| `kabre-l40s` | `nukwa-l40s` | `kabreL40S.gpu` | `install/kabreL40S-gpu-double/bin/HydroEXA` |
| `frontier` | `batch` | `frontier.gpu` | `install/frontier-gpu-double/bin/HydroEXA` |
| `aurora` | `prod` | `aurora.gpu` | `install/aurora-gpu-double/bin/HydroEXA` |
| `local` | – | `local.gpu` | `install/local-gpu-double/bin/HydroEXA` |

## Result columns

`jobid`, `case`, `grid`, `np`, `nodes`, `partition`, `machine`,
`peak_gpu_mib`, `arena_used_mb`, `total_time`, `sim_end_time`, `nsteps`,
`regrids`, `log_mpi_procs`, `log_omp_threads`, `gpus_visible`, `initial_mass`,
`status`.

`peak_gpu_mib` is the externally observed `nvidia-smi` peak; `arena_used_mb` is
AMReX's internal arena high-water mark. A job that runs out of GPU memory may
be killed by SLURM without writing status/memory files; its row will be
incomplete and its missing `status` distinguishes it from a clean failure.

## Notes

* `walltime` defaults to `02:00:00`; high-`N` full simulations can take
  several minutes to ~15 minutes at `N ~ 16384`.
* The HDF5 inputs are small and remain in `inputs/` for reuse; solver outputs
  go to `outputs/<case>__jube_mem_<N>_<jobid>/`.
* `jube-debug.log` and `runs/` are local JUBE working artifacts and can be
  ignored/cleaned.
