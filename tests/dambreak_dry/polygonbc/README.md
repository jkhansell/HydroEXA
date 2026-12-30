# polygonbc/ — P2 polygon-boundary end-to-end gates

Gate artifacts for the polygon segment boundary conditions
(`plans/polygon-boundaries.md` §4, first increment).

| File | Role |
|------|------|
| `poly_x.txt` | Vertical bar clipping the west/east edges only (kind 1 = transmissive, = uniform x BC). |
| `poly_y.txt` | Horizontal bar clipping the south/north edges only (kind 0 = reflective, = uniform y BC). |
| `../solvers/roe/inputs_amr_segfull` | `inputs_amr` + both polygons; the uniform BC reproduced through the segment path. |
| `run_gates.sh` | Runs Gate A (no-polygon regression vs `outputs/roe/amr__hartenhyman`) and Gate B (segfull ≡ nopoly, byte-identical). |

The two bars are strictly inside in the tangential direction, so no edge
is claimed twice and every face ghost row is covered by exactly one
polygon; corner ghost cells (outside in two directions) keep the uniform
`FilccCell` fallback by design.

Run (V100 node, sm_70 build):

```bash
cd tests/dambreak_dry
bash polygonbc/run_gates.sh ../../install/kabreV100-gpu-double/bin/HydroEXA
```

Gate B is the strict gate (same binary, same node ⇒ byte-identical).
Gate A is strict only on the same GPU arch and `OMP_NUM_THREADS=24`
(the baseline's configuration); elsewhere treat its diff as
informational until the numbers are compared field-by-field.

Fixed-depth segments (kind 2) are not exercised here — their gate is
the SERGHEI `HZ_T_INLET` cross-check in `../serghei/`.

**Result 2026-12-27 (nukwa-00, V100, np=1, OMP_NUM_THREADS=24):** Gate A
`amr__p2_nopoly` byte-identical to the pre-P2 baseline `amr__hartenhyman`;
Gate B `amr_segfull__p2_segfull` byte-identical to `amr__p2_nopoly`
(`[PolygonBC] 4 segment(s) from 2 polygon(s)`, dMass=0%, 233 steps).
Geometry of the polygon files also validated by
`tests/polygonbc/test_gate_polys.cpp`.