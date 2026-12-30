# roe — dry-bed dam break (Ritter)

Classic Roe solver (`HydroEXA.model = "Roe"`) on the dry-bed rectangular dam
break (`h_L = 0.005`, `h_R = 0`, `x0 = 5`, `L = 10`, `T = 6 s`).

## Variants

| file | config | purpose |
|---|---|---|
| `inputs_single_level` | `max_level=0`, 512×64 (`dx0`), `max_time=6`, `io.plot_freq=1` | clean 1D dry rarefaction/wetting front without AMR coupling; reads `RectangularDambreakDry.h5` |
| `inputs_single_level_fine` | `max_level=0`, 1024×128 (`dx0/2`), same config | 2× finer uniform convergence check; reads `RectangularDambreakDryFine.h5` |
| `inputs_amr` | `max_level=1`, 512×64 L0 with `dx0/2` refinement, `regrid_int=5`, `n_error_buf=4`, reflux/subcycle | two-level AMR dry run; compare composite accuracy and the x≈5 sonic-point kink against uniform coarse/fine; reads `RectangularDambreakDry.h5` |

Run from `tests/dambreak_dry/`:

```bash
bash run.sh roe single_level ../../install/<target>/bin/HydroEXA 1 <tag> kabreV100.gpu
bash run.sh roe single_level_fine ../../install/<target>/bin/HydroEXA 1 <tag> kabreV100.gpu
bash run.sh roe amr ../../install/<target>/bin/HydroEXA 1 <tag> kabreV100.gpu
```

Artifacts land in `outputs/roe/single_level__<tag>/` (plotfiles, `log.txt`,
and 6-panel `analysis_t*.png` figures with the dry analytical overlay).

## Validation focus

- Exit 0 and `h >= 0` everywhere under the wet/dry treatment.
- Mass conservation (`[Conservation]` dMass) while the front is inside the
  domain (`x_B(6) = x0 + 2*6*sqrt(g*h_L) ≈ 7.66 m < 10 m`).
- Agreement of the depth/momentum profiles and front position with the
  SWASHES dry Ritter solution (SWASHES `Physics/1/dambreak_sd`, dry case).
