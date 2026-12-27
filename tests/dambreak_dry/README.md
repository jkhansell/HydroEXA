# dambreak_dry — Dry-bed dam-break battery (Ritter/SWASHES)

Self-contained end-to-end test directory for the **dry-bed rectangular dam
break** (`h_L = 0.005`, `h_R = 0`, dam at `x0 = 5`, domain `10 × 1.25`,
benchmark time `T = 6 s`).  It exercises the same full solver path as the wet
battery (HDF5 input → AMR mesh → fluxes → plotfiles), with the downstream bed
dry so the wet/dry update/correction path is active.

## Analytical benchmark (SWASHES, dry bed)

Reference: the Ritter exact solution for a dam break over a flat, frictionless
bed with zero downstream depth (SWASHES `Physics/1/dambreak_sd`, dry case).
For `t > 0`:

```
x_A(t) = x0 - t sqrt(g h_L)          (rarefaction tail)
x_B(t) = x0 + 2 t sqrt(g h_L)        (wetting front)

h(t,x) = h_L                                      x <= x_A
       = (4/(9g)) [sqrt(g h_L) - (x-x0)/(2t)]^2   x_A < x < x_B
       = 0                                        x >= x_B

u(t,x) = 0                                        x <= x_A
       = (2/3) [(x-x0)/t + sqrt(g h_L)]           x_A < x < x_B
       = 0                                        x >= x_B
```

At `t = 0` the solution is the sharp initial dam (`h_L` for `x <= x0`, dry to
the right, `u = 0`).  There is **no shock and no intermediate plateau** — the
diagnostic region is the rarefaction fan `[x_A, x_B]`, and the front position
`x_B` replaces the wet shock-position metric.

`analytical.py` dispatches on `hr <= 0` to
`dambreak_on_dry_no_friction_analytical`; the wet branch
(`dambreak_on_wet_no_friction_analytical`) is kept for the wet battery.  The
same 6-panel figure layout as the wet case is produced, with the error zoom
panel covering the rarefaction fan → front.

## Directory layout

```
dambreak_dry/
├── README.md                    ← this file
├── make_test_h5.py              ← generates RectangularDambreakDry.h5
├── analytical.py                ← SWASHES wet + dry analytical solutions
├── analyze.py                   ← readers + dry/wet metric dispatch
├── analysis.py                  ← one-shot metrics + 6-panel figure
├── plot.py                      ← 6-panel renderer (wet/dry adapting labels)
├── plot_output.py               ← frame/GIF renderer
├── metrics_table.py             ← CSV scoreboard
├── run.sh                       ← runner; defaults analysis `--hr 0.0`
├── outputs/                     ← run artifacts (not committed)
│   └── roe/
├── solvers/roe/
│   ├── inputs_single_level      ← max_level=0, 512×64 (dx0), max_time=6, hr=0
│   ├── inputs_single_level_fine ← max_level=0, 1024×128 (dx0/2), same config
│   ├── inputs_amr               ← max_level=1 two-level AMR on 512×64 L0
│   └── README.md
```

Generated HDF5 inputs and `outputs/` are gitignored.  Regenerate the input
locally with:

```bash
cd tests/dambreak_dry
uv run python make_test_h5.py --hl 0.005 --hr 0.0 --x0 5 --L 10 \
    -o RectangularDambreakDry.h5
# 2x finer uniform mesh for the convergence check (Level-0 1024 x 128)
uv run python make_test_h5.py --hl 0.005 --hr 0.0 --x0 5 --L 10 \
    --nx 1024 --ny 128 -o RectangularDambreakDryFine.h5
```

## Running

From `tests/dambreak_dry/` (compute node / allocated job):

```bash
bash run.sh roe single_level ../../install/<target>/bin/HydroEXA 1 <tag> kabreV100.gpu
bash run.sh roe single_level_fine ../../install/<target>/bin/HydroEXA 1 <tag> kabreV100.gpu
```

`run.sh` writes artifacts to `outputs/roe/<variant>__<tag>/` (`plt*`,
`log.txt`, `analysis_t<time>.png`) and invokes `analysis.py --hr 0.0`, which
selects the dry Ritter analytical solution and dry labels/band automatically.
The same analysis can be run manually:

```bash
uv run python analysis.py outputs/roe/single_level__<tag>/plt00006 --hr 0.0
```

## Acceptance checks

1. **No abort**, exit status 0, simulation reaches `t = 6 s`.
2. **Non-negativity** — `h >= 0` everywhere (wet/dry clamp).
3. **Conservation** — `[Conservation]` `dMass` at roundoff while the front
   stays inside the domain (here `x_B(6) ≈ 7.66 m < 10 m`), no NODATA terrain.
4. **Analytical agreement** — depth/momentum profiles and the wetting front
   position are overlaid/scored against the dry Ritter solution on the same
   6-panel figure used by the wet dam-break battery.
