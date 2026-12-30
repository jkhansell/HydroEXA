#!/usr/bin/env python3
"""Extract HydroEXA amr__hartenhyman centreline profiles (composite, all
levels) at every plotfile time, to npz, for the SERGHEI comparison plots.

Uses the same readers as kink_check.py: plot_output.find_variable +
composite_profile at the domain mid-height y = 0.625 m.

Run on a node with yt available (nukwa, uv ephemeral env):
  uv run --no-project --with yt --with numpy python3 hydro_extract.py
"""
import glob
import os
import sys

import numpy as np

TEST = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(TEST, "outputs", "roe", "amr__hartenhyman")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "hydroexa_amr_extract.npz")
sys.path.insert(0, TEST)

import yt  # noqa: E402
from plot_output import find_variable, composite_profile  # noqa: E402

RY = 0.625  # domain mid-height (10 x 1.25 m domain)

plt_dirs = sorted(d for d in glob.glob(os.path.join(RUN, "plt[0-9]*"))
                  if ".old." not in d)

xs, hs, hus, levs, ts = [], [], [], [], []
for p in plt_dirs:
    hdr = open(os.path.join(p, "Header")).read().splitlines()
    t = float(hdr[8])
    ds = yt.load(p)
    fh = find_variable(ds, "h")
    x, h, lev = composite_profile(ds, fh, RY)
    xs.append(np.asarray(x, dtype=np.float64))
    hs.append(np.asarray(h, dtype=np.float64))
    fhu = find_variable(ds, "hu")
    if fhu is None:
        hus.append(np.full_like(h, np.nan))
    else:
        _, hu, _ = composite_profile(ds, fhu, RY)
        hus.append(np.asarray(hu, dtype=np.float64))
    levs.append(np.asarray(lev, dtype=np.int32))
    ts.append(t)
    print(f"{os.path.basename(p)}: t={t:.4f} n={x.size}")

# Flat concatenation with per-time counts (avoids object arrays / pickle).
xs_f = np.concatenate(xs)
hs_f = np.concatenate(hs)
hus_f = np.concatenate(hus)
lv_f = np.concatenate(levs)
cnt = np.array([a.size for a in xs], dtype=np.int64)
np.savez_compressed(OUT, t=np.array(ts), cnt=cnt, x=xs_f, h=hs_f, hu=hus_f,
                    lev=lv_f)
print(f"saved {OUT}: {len(ts)} times, total n={xs_f.size}")
print("DONE")