# JUBE workflow — circular dam break

JUBE driver for the two high-resolution cases in this directory
(`tests/dambreakcircle/scaling/hydroexa/`):

| case | input | grid | AMR |
|---|---|---|---|
| `single_level_4096` | `inputs_single_level_4096` | 4096×4096 | no |
| `amr_4096` | `inputs_amr_4096` | L0 1024 → L2 4096 | 3 levels |

This is the scaling study, kept out of the CI test directory in `../../ci/`.
The local copies of `inputs_<case>` and `make_test_h5.py` live in this
directory, and every run writes to
`tests/dambreakcircle/scaling/hydroexa/outputs/<case>__jube_<jobid>/`. Each parameter
point submits one **self-contained** job script, which resolves `inputs_<case>`,
generates the HDF5 terrain if it is missing, rewrites `io.plot_file` into the
run directory and launches the solver. No shell runner is involved.

## The sweep

| `run` | build | ranks |
|---|---|---|
| `cpu` | CPU preset (`HYDROEXA_GPU_BACKEND=NONE`) | one rank per core, full CPU node |
| `gpu` | GPU preset | 1 rank (one GPU / GCD) |
| `gpu-node` | GPU preset | one rank per GPU / GCD, full GPU node |

The two cases × three configurations give six jobs. `gpus_per_node` is a
per-machine setting (4 on Kabré, 8 on Frontier, 12 on Aurora, …), so
"full node" always means the whole card.

## Usage

```bash
# submit the whole sweep on Kabré V100
./juberun.sh kabre-v100

# parse/substitute the workflow without submitting anything
./juberun.sh kabre-v100 --debug

# when "squeue -u $USER" is empty, build the CSV
./juberesults.sh
```

`juberesults.sh` runs `jube result runs -a`, which reads the solver log and the
`success`/`failed` marker each job copies back into its JUBE work directory and
writes `runs/<id>/result/result.dat` (CSV text — the `.dat` suffix is JUBE's).

Equivalent direct invocation (the wrappers only `cd` here and call this):

```bash
uv run jube run jobsubs.yaml -t kabre-v100      # -e stops on a failed sbatch
uv run jube result runs -a
```

## Selecting the machine

The machine is chosen with a JUBE tag (`-t`), which activates one block of
`platform_set` in `jobsubs.yaml`:

| tag | partition (GPU) | machine profiles | GPUs/node |
|---|---|---|---|
| `kabre-v100` | `nukwa-v100` | `kabreV100.gpu` / `kabreKURA.cpu` | 4 |
| `kabre-l40s` | `nukwa-l40s` | `kabreL40S.gpu` / `kabreKURA.cpu` | 4 |
| `frontier` | `batch` | `frontier.gpu` / `frontier.cpu` | 8 |
| `aurora` | `prod` | *`aurora.*` — profile still to be added* | 12 |
| `local` | – | `local.gpu` / `local.cpu` | 1 |

Per tag the block sets: `repo`, `machine_gpu`/`machine_cpu` (profiles from
`../../../machines/`), `exe_gpu`/`exe_cpu` (absolute, or relative to `repo`),
`partition_gpu`/`partition_cpu`, `gpus_per_node`, `cores_per_node`,
`cpus_per_node`, `account`, `gres`, `submit_cmd`. The job always launches
through MPI as `mpirun -np <ranks>`; there is no launcher option.

To add a machine, add one description under `tags:` and one block of
tag-filtered parameters under `platform_set`. Nothing else needs to change.

The CPU configuration uses the `kabreKURA.cpu` profile on Kabré and runs on the
`kura` partition; it needs a CPU build, e.g.

```bash
./scripts/with-machine kabreKURA.cpu -- cmake --preset kabreKURA-cpu-double
```

## What the job script does

`run_DamBreak.slurm.in` is rendered per parameter point into
`runs/<id>/<id>_submit/work/run_DamBreak.slurm`, then submitted with `sbatch`
(or executed with `bash` for the `local` tag). Inside the job:

1. sources `machines/<machine>` (module purge/load, `mpirun` on `PATH`);
2. resolves `tests/dambreakcircle/scaling/hydroexa/inputs_<case>` and reads
   `amr.blocking_factor`, `amr.terrain_ref_lev`, `io.input_file`;
3. generates `inputs/CircularDambreak_<grid>.h5` **only if it is missing**, writing to
   a unique temporary name and renaming it into place, so jobs of a sweep that
   start together cannot corrupt the shared file;
4. writes the resolved input to
   `outputs/<case>__jube_<jobid>/inputs` with `io.plot_file`
   pointing into that directory, then runs
   `mpirun -np ${NP} ${EXE} …/inputs` and tees the log there;
5. copies `log.txt` and writes `status.txt` (`success` / `failed`) into the JUBE
   work directory for the analyser.

## What has to exist before submitting

* the solver binary named by `exe_gpu` / `exe_cpu` for the selected tag;
* `uv` on the submitting machine (JUBE itself is the workspace dependency, so
  `uv run jube` works from anywhere in the checkout).

## Result columns

`jobid`, `case`, `run`, `np`, `nodes`, `partition`, `machine`, `total_time`
(HydroEXA `Total Time`, seconds), `sim_end_time`, `nsteps`, `log_mpi_procs`,
`log_omp_threads`, `gpus_visible`, `initial_mass`, `status`.

If a job is still queued/running when the results are built, its row is
incomplete (no `log.txt` yet) but `status` is empty rather than `failed` —
rerun `./juberesults.sh` after it finishes.

## Notes

* `walltime` defaults to `04:00:00`; edit `job_set` for longer CPU runs.
* Output folders are tagged with the SLURM job id, so repeated sweeps do not
  overwrite each other.
* `jube-debug.log` in this directory (and `runs/`) is produced by `--debug` runs
  and can be ignored.
