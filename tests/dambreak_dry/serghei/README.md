# serghei — dry-bed dambreak cross-check

SERGHEI runs of the **same dry-bed Ritter dam break** as HydroEXA's
`tests/dambreak_dry`, to answer one question: does SERGHEI show the same
localized kink at `x = 5` that HydroEXA's `amr__hartenhyman` analysis plots
show at the rarefaction fan's sonic point?

## Why this comparison is meaningful

- Both codes use a **Roe** flux for the shallow water equations
  (`src/Solvers.h::roe` in SERGHEI, `include/solvers/kernels/Roe.H` in
  HydroEXA).
- Their entropy treatments **differ**: HydroEXA applies the Harten–Hyman
  fix; SERGHEI applies a different (linear-blend) correction to
  `lambda(0)`/`lambda(2)` when the left/right states straddle a sonic point.
- In the Ritter fan, `lambda_1 = u - c = (x - x0)/t`, so the sonic point
  `lambda_1 = 0` sits **exactly at `x = x0 = 5`** — the kink location.
  If SERGHEI (different entropy fix, same Roe family) shows no kink, the
  feature is HydroEXA's fix, not generic first-order behaviour.

## Setup (matches HydroEXA exactly)

| quantity | value | HydroEXA counterpart |
|---|---|---|
| domain | 10 × 1.25 m | `RectangularDambreakDry.h5` |
| `h_L` / `h_R` | 0.005 / 0.0 m | same |
| dam | `x0 = 5`, cell centre < x0 → wet | same mask convention |
| bed | flat, `z = 0`, no friction | same |
| CFL | 0.5 | same |
| BCs | TRANSMISSIVE (global) | transmissive-x / wall-y; y-uniform solution makes the y BC irrelevant |
| grids | 1024×128 (dx = HydroEXA AMR level-1 cell), 512×64 (level-0 cell) | `amr__hartenhyman` |
| times | `simLength = outFreq` = 3.0043 / 6.0033 s | exact plotfile times of `amr__hartenhyman` |

## Usage (on a compute node, under the machine allocation)

```bash
cd tests/dambreak_dry/serghei
MACHINE=kabre.gpu bash run_case.sh 1024 3.0043
MACHINE=kabre.gpu bash run_case.sh 1024 6.0033
MACHINE=kabre.gpu bash run_case.sh 512  3.0043
MACHINE=kabre.gpu bash run_case.sh 512  6.0033
```

Each run takes seconds (≤ ~300 explicit steps on ≤ 131k cells).
Artifacts: `inputs/nx<N>__t<T>/` (input + parameters + sw) and
`outputs/nx<N>__t<T>/output.nc` (`t, x, y, h, u, v`; one time slice).

`make_test_nc.py` follows the proven schema of
`tests/dambreakcircle/memory/serghei/make_test_nc.py` (same variable names,
units, cell-centred coordinates); `run_case.sh` follows that directory's
`run.sh` (Lmod init, MACHINE profile, output-dir hygiene).

## Results

See `RESULTS.md` (filled in after the nukwa runs + plotting).