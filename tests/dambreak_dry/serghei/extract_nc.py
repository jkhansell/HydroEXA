#!/usr/bin/env python3
"""Extract SERGHEI dry-dambreak output.nc into npz for HydroEXA-style plotting.

For each outputs/nx<N>__t<T>/output.nc, save:
  x, y          cell-centred coordinates
  t             output time
  h2d, u2d, v2d full fields (float32) for the 2-D panel
  xc, hc, huc   centreline (row nearest y = width/2): x, h, h*u

Usage (on nukwa, inside a netCDF4-capable env):
  python3 extract_nc.py [serghei_dir]
"""
import glob
import os
import sys

import numpy as np
import netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__))
serghei_dir = sys.argv[1] if len(sys.argv) > 1 else HERE

for outdir in sorted(glob.glob(os.path.join(serghei_dir, "outputs", "nx*"))):
    path = os.path.join(outdir, "output.nc")
    if not os.path.isfile(path):
        continue
    with nc.Dataset(path) as ds:
        x = np.asarray(ds.variables["x"][:], dtype=np.float64)
        y = np.asarray(ds.variables["y"][:], dtype=np.float64)
        t = np.asarray(ds.variables["t"][:], dtype=np.float64)
        h = np.asarray(ds.variables["h"][:], dtype=np.float64)
        u = np.asarray(ds.variables["u"][:], dtype=np.float64)
        v = np.asarray(ds.variables["v"][:], dtype=np.float64)

    # t is stored as an unlimited dim; keep only defined slices
    t = t[np.isfinite(t)]
    nt = t.size
    h = h[:nt]
    u = u[:nt]
    v = v[:nt]

    # centreline at the FINAL time: row nearest y = domain mid (solution is
    # y-uniform). Stored 1-D (nx,) so downstream np.gradient(h, x) is valid.
    ic = int(np.argmin(np.abs(y - 0.5 * y[-1])))
    out = os.path.join(outdir, "extract.npz")
    np.savez_compressed(
        out,
        x=x, y=y, t=t,
        h2d=h.astype(np.float32), u2d=u.astype(np.float32),
        v2d=v.astype(np.float32),
        xc=x, hc=h[-1, ic, :], huc=(h * u)[-1, ic, :],
        ic=np.int32(ic),
    )
    print(f"{outdir}: t={t} nt={nt} ny={y.size} nx={x.size} "
          f"h range [{h.min():.6f}, {h.max():.6f}] -> {out}")
print("DONE")