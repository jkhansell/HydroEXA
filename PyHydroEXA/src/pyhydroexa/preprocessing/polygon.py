"""Polygon → NODATA mask rasterisation (plans/polygon-boundaries.md P1, option B).

Burns a polygon into the mask component (terrain comp 1, NODATA = -9999) of a
HydroEXA terrain HDF5, so interior coasts / land masses go through the existing
NODATA machinery (pruning, one-sided fluxes, wet/dry mask) with no solver
changes.

The coverage semantics mirror ``include/boundaries/PolygonBC.H``
(``coverageFraction``: nsub×nsub midpoint samples, thresholded at ``thresh``)
so the Python tool and the C++ geometry core agree; the unit test
``tests/polygonbc/test_polygonbc.cpp`` pins the C++ side.

Public API:
    read_polygon()          — parse a vertex file (n, then n lines of "x y")
    coverage_fraction()     — sub-sampled coverage of one cell (numpy scalars)
    polygon_nodata_mask()   — bool mask over the grid, True = inside polygon
    apply_polygon_to_hdf5() — write a copy of the input file with the mask burned

CLI:
    python -m pyhydroexa.preprocessing.polygon INPUT OUTPUT --polygon POLY
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np
from matplotlib.path import Path

NODATA = -9999.0


def read_polygon(path: str) -> np.ndarray:
    """Parse a vertex file: first token = vertex count, then "x y" pairs.

    ``#`` comments and blank lines are allowed.
    """
    tokens: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.split("#", 1)[0]
            tokens.extend(line.split())
    if not tokens:
        raise ValueError(f"empty polygon file: {path}")
    n = int(tokens[0])
    vals = np.array([float(t) for t in tokens[1 : 1 + 2 * n]], dtype=np.float64)
    if vals.size != 2 * n:
        raise ValueError(f"{path}: expected {n} vertices, got {vals.size // 2}")
    return vals.reshape(n, 2)


def coverage_fraction(
    poly: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    nsub: int = 8,
) -> float:
    """Sub-sampled fraction of one cell covered by ``poly`` (mirrors C++)."""
    offs = (np.arange(nsub) + 0.5) / nsub
    xs = x0 + (x1 - x0) * offs
    ys = y0 + (y1 - y0) * offs
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    inside = Path(poly).contains_points(pts)
    return float(np.count_nonzero(inside) / inside.size)


def polygon_nodata_mask(
    poly: np.ndarray,
    x_ll: float,
    y_ll: float,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    thresh: float = 0.5,
    nsub: int = 8,
) -> np.ndarray:
    """Bool mask (ny, nx): True where the polygon covers the cell > ``thresh``.

    Cells fully outside the polygon bounding box short-circuit to False, so
    cost scales with the polygon footprint, not the domain.
    """
    mask = np.zeros((ny, nx), dtype=bool)
    pmin = poly.min(axis=0)
    pmax = poly.max(axis=0)

    cx = x_ll + (np.arange(nx) + 0.5) * dx
    cy = y_ll + (np.arange(ny) + 0.5) * dy
    xx, yy = np.meshgrid(cx, cy)
    cell_x0 = xx - 0.5 * dx
    cell_x1 = xx + 0.5 * dx
    cell_y0 = yy - 0.5 * dy
    cell_y1 = yy + 0.5 * dy

    # bbox cull: cells that cannot intersect the polygon stay False
    cand = (cell_x1 >= pmin[0]) & (cell_x0 <= pmax[0]) & (
        cell_y1 >= pmin[1]
    ) & (cell_y0 <= pmax[1])
    if not np.any(cand):
        return mask

    # full-coverage shortcut for cells entirely inside the polygon bbox is
    # NOT valid (bbox ≠ polygon); instead, cells entirely outside the polygon
    # bbox are 0 by construction and the candidates get subsampled.
    ix = np.flatnonzero(cand.any(axis=1))
    iy = np.flatnonzero(cand.any(axis=0))
    sub = cand[np.ix_(ix, iy)]
    rows = np.flatnonzero(sub.any(axis=1))
    cols = np.flatnonzero(sub.any(axis=0))
    ix2 = ix[rows]
    iy2 = iy[cols]

    cov = np.zeros((ix2.size, iy2.size), dtype=np.float64)
    path = Path(poly)
    for a, r in enumerate(ix2):
        for b, c in enumerate(iy2):
            cov[a, b] = coverage_fraction(
                poly, cell_x0[r, c], cell_y0[r, c], cell_x1[r, c], cell_y1[r, c], nsub
            )
    mask[np.ix_(ix2, iy2)] = cov > thresh
    return mask


def apply_polygon_to_hdf5(
    in_path: str,
    out_path: str,
    poly: np.ndarray,
    thresh: float = 0.5,
    nsub: int = 8,
    zero_fluid: bool = True,
) -> dict:
    """Write a copy of ``in_path`` with the polygon burned into the mask.

    terrain comp 0 = bed z, comp 1 = mask (-9999 = NODATA); fluid comp 0 = h.
    With ``zero_fluid``, h is also zeroed inside the mask so a wet dam column
    never starts on top of the new land mass.
    """
    with h5py.File(in_path, "r") as fin:
        tds = fin["terrain"]
        terrain = tds[:]
        attrs = dict(tds.attrs)
        fds = fin["fluid"]
        fluid = fds[:]
        fattrs = dict(fds.attrs)

    ny, nx = terrain.shape[-2:]
    dx = float(attrs["dx"])
    dy = float(attrs["dy"])
    x_ll = float(attrs["x_ll"])
    y_ll = float(attrs["y_ll"])

    mask = polygon_nodata_mask(poly, x_ll, y_ll, nx, ny, dx, dy, thresh, nsub)

    terrain[1][mask] = NODATA
    n_zeroed = 0
    if zero_fluid:
        n_zeroed = int(np.count_nonzero(fluid[0][mask]))
        fluid[0][mask] = 0.0

    with h5py.File(out_path, "w") as fout:
        t_out = fout.create_dataset("terrain", data=terrain, compression="gzip")
        for k, v in attrs.items():
            t_out.attrs[k] = v
        f_out = fout.create_dataset("fluid", data=fluid, compression="gzip")
        for k, v in fattrs.items():
            f_out.attrs[k] = v

    return {
        "nodata_cells": int(np.count_nonzero(mask)),
        "fluid_cells_zeroed": n_zeroed,
        "nx": nx,
        "ny": ny,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", help="source terrain HDF5")
    ap.add_argument("output", help="destination terrain HDF5")
    ap.add_argument("--polygon", required=True, help="vertex file (n, then x y)")
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--nsub", type=int, default=8)
    ap.add_argument(
        "--keep-fluid",
        action="store_true",
        help="do not zero h inside the mask",
    )
    args = ap.parse_args()

    poly = read_polygon(args.polygon)
    info = apply_polygon_to_hdf5(
        args.input,
        args.output,
        poly,
        thresh=args.thresh,
        nsub=args.nsub,
        zero_fluid=not args.keep_fluid,
    )
    print(
        f"burned {info['nodata_cells']} NODATA cells "
        f"({info['nx']}x{info['ny']}), zeroed h in {info['fluid_cells_zeroed']}"
    )


if __name__ == "__main__":
    main()