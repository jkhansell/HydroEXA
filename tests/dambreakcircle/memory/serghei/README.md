# serghei — GPU memory variation

JUBE workflow for the serghei side of the circular dam-break memory campaign.
It runs serghei on the same uniform grid resolution `N` as HydroEXA, using the
local input generator and configs in this directory.

Each job:

1. requests one exclusive GPU node (`#SBATCH --exclusive`, 1 MPI rank = 1 GPU,
   1 thread);
2. reuses local `inputs/<N>/input.nc` if it exists, or
   generates it in a per-job temporary directory with `make_test_nc.py`
   (blocking factor reduced automatically to the largest power of two dividing
   `N / 2**terrain_ref_lev`);
3. writes `parameters.input` with `simLength: 0`: serghei's peak GPU memory is
   reached during initialisation, verified identical to the full 50 s run at
   `N = 4096`, so the memory measurement is the same but much cheaper;
4. samples `nvidia-smi --query-gpu=memory.used` every 50 ms and writes the peak
   to `memory.txt` (`peak_gpu_mib`);
5. strips ANSI codes from serghei's stdout to `log.txt`, copies serghei's own
   timer panel to `serghei_log.out`, writes `status.txt`, and removes the
   temporary input/output directories.

## Sweep

Edit `grid` in `jobsubs.yaml`; the default is

```
256 512 1024 2048 3072 4096 5120 6144 8192 10240 12288 14336 14848 15360 15872 16384
```

Grids divisible by `512` preserve `blocking_factor = 128` at
`terrain_ref_lev = 2` (`L0 = N / 4`); other multiples of 4 get the largest
power-of-two divisor automatically.

## Selecting the machine

| tag | partition | serghei profile | binary (`exe`) |
|---|---|---|---|
| `kabre-v100` | `nukwa-v100` | `kabre.gpu` | `tests/refcodes/serghei/install_gpu/bin/serghei` |
| `kabre-l40s` | `nukwa-l40s` | `kabre.gpu` | `tests/refcodes/serghei/install_gpu/bin/serghei` |
| `frontier` | `batch` | `frontier.gpu` | `tests/refcodes/serghei/install_gpu/bin/serghei` |
| `aurora` | `prod` | `aurora.gpu` | `tests/refcodes/serghei/install_gpu/bin/serghei` |
| `local` | – | current environment | `tests/refcodes/serghei/install_gpu/bin/serghei` |

## Result columns

`jobid`, `grid`, `np`, `threads`, `blocking_factor`, `bf_eff`, `nodes`, `partition`,
`machine`, `peak_gpu_mib`, `total_time` (`Time elapsed` for init + IO),
`init_time` (`Initialisation time`), `ncells` (total physical computational
cells), `status`.

`blocking_factor` is the template value in `jobsubs.yaml`; `bf_eff` is the
effective power-of-two blocking factor used for this grid (the largest
power of two dividing `L0 = N / 2**terrain_ref_lev`, capped at the template
value).

A job that runs out of device memory may be killed without writing
status/memory files; its row will be incomplete and its missing `status`
distinguishes it from a clean failure.

## Notes

* `walltime` defaults to `02:00:00`; high-`N` input generation can take a few
  minutes per point and output files are large (they are deleted afterwards).
* Cold NetCDF generation is not included in `total_time`; `total_time` is
  serghei's own reported elapsed time from the solver.
* `jube-debug.log` and `runs/` are local JUBE working artifacts and can be
  ignored/cleaned.
