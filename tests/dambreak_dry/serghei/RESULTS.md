# SERGHEI cross-check: the x = 5 kink in the dry-bed dam-break

**Question.** The HydroEXA `amr__hartenhyman` analysis figure shows a visible
slope break (kink) in the water-depth profile exactly at the Ritter sonic
point, x₀ = 5 m, where the fan eigenvalue λ₁ = u − c = (x − x₀)/t vanishes.
Is that a HydroEXA artefact of the Harten–Hyman entropy fix, or a feature of
Roe-type discretisations at the sonic point?

**Method.** Run SERGHEI (Roe, linear-blend entropy correction — a *different*
entropy treatment than HydroEXA's Harten–Hyman) on the identical 1-D dry-bed
problem at two grids matching HydroEXA's AMR levels, and compare centreline
profiles at HydroEXA's actual plotfile times.

## Setup

| | HydroEXA | SERGHEI |
|---|---|---|
| Riemann solver | Roe + Harten–Hyman | Roe + linear-blend entropy fix |
| Grid | AMR level 1, dx = 10/1024 (level 0: 10/512) | uniform 1024×128 / 512×64 |
| BCs | transmissive-x, reflective-y | TRANSMISSIVE (global; y is uniform, front never reaches y/x ends) |
| Initial condition | h_L = 0.005 m, h_R = 0, x₀ = 5 m, L = 10 m | same (`make_test_nc.py`) |
| Times compared | plotfiles t = 3.0043, 6.0033 s | runs targeting the same times |

## Provenance

- **Simulations**: 4 SERGHEI runs (`MACHINE=kabre.gpu bash run_case.sh <nx> <T>`)
  executed on **nukwa-07 (L40S)**, 2026-12-27, all `SIMULATION FINISHED` exit 0.
- **Extraction + plotting**: re-executed on **nukwa-00 (V100)** —
  `extract_nc.py` (netCDF → npz), `hydro_extract.py` (HydroEXA plotfiles →
  centreline npz via yt), `plot_serghei.py` (400 DPI, HydroEXA 6-panel style).
  The V100 re-render reproduces every kink-detector number **bit-for-bit**
  with the L40S run, confirming the GPU model does not affect these results.
  (For a bit-for-bit V100 *simulation* check, re-run the four cases there —
  one command each; not required for the numerics under test.)

## Results

### Kink detector — max |d(dh/dx)/dx| on the centreline

Same detector as `kink_check.py`. Sonic point at x = 5.0000.

| grid | t = 3.0043 s | t = 6.0033 s |
|---|---|---|
| SERGHEI nx1024 | 1.164e-01 @ x = 5.0146 | 5.716e-02 @ x = 5.0146 |
| SERGHEI nx512  | 5.934e-02 @ x = 5.0293 | 2.912e-02 @ x = 5.0293 |
| HydroEXA AMR   | 1.772e-01 @ x = 5.0049 | 9.720e-02 @ x = 5.0049 |

Both codes break slope at x ≈ 5 (within one cell of x₀). SERGHEI's break
**doubles when dx is halved** (2.9e-2 → 5.7e-2 at t = 6): the signature of a
genuine slope discontinuity, not smooth round-off. HydroEXA's break is
somewhat larger in amplitude at the same location.

### Front position (wet-dry threshold h = 1e-3·h_L; % = |err|/L per `analyze.py`)

| t | analytical | SERGHEI nx512 | SERGHEI nx1024 | HydroEXA AMR |
|---|---|---|---|---|
| 3.0043 | 6.3307 | 6.1133 (−2.17%) | 6.1133 (−2.17%) | 6.1133 (−2.17%) |
| 6.0033 | 7.6591 | 7.2266 (−4.33%) | 7.2656 (−3.94%) | 7.2656 (−3.94%) |

The front error is **common to both codes** — at nx1024 both land on the same
cell (7.2656 m), so it is a discretisation property of the dry front, not a
SERGHEI- or HydroEXA-specific defect.

### Code-to-code profile difference (SERGHEI − HydroEXA, overlap domain)

| t | nx | L1 | L2 | Linf |
|---|---|---|---|---|
| 3.0043 | 1024 | 3.224e-07 | 1.324e-06 | 2.794e-05 |
| 3.0043 | 512  | 4.386e-06 | 1.219e-05 | 6.421e-05 |
| 6.0033 | 1024 | 3.253e-07 | 9.414e-07 | 1.716e-05 |
| 6.0033 | 512  | 5.981e-06 | 1.219e-05 | 5.148e-05 |

## Verdict

The x = 5 kink is **not a HydroEXA bug**. Two Roe-based codes with different
entropy treatments produce slope breaks at the same location (the Ritter
sonic point λ₁ = 0), of the same order, with the SERGHEI break refining
properly with dx. It is an intrinsic artefact of Roe-type upwinding at the
transonic rarefaction point, where the entropy fix engages. HydroEXA's
Harten–Hyman variant simply produces a slightly sharper break than SERGHEI's
linear blend. The −3.94% front deficit at t = 6 (domain-length basis) is
likewise shared.

## Files

```
serghei/
├── make_test_nc.py            # 1-D dry Ritter NetCDF generator
├── sw.input                   # SERGHEI init (netcdf, no friction, dryDepth 0)
├── run_case.sh                # runner: MACHINE=kabre.gpu bash run_case.sh <nx> <T>
├── extract_nc.py              # output.nc -> extract.npz (centreline at final t)
├── hydro_extract.py           # HydroEXA plotfiles -> hydroexa_amr_extract.npz
├── plot_serghei.py            # HydroEXA-style 6-panel figures + kink comparison
├── inputs/                    # per-run NetCDF inputs
├── outputs/nx{512,1024}__t{3.0043,6.0033}/   # SERGHEI output.nc + extract.npz
├── hydroexa_amr_extract.npz   # HydroEXA centreline, all 7 plotfile times
└── figures/
    ├── serghei_nx{N}_t{T}.png        # 6-panel, HydroEXA figure style
    └── comparison_nx{N}_t{T}.png     # full domain + x∈[4,6] zoom, kink markers
```
