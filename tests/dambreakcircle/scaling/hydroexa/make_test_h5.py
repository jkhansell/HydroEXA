#!/usr/bin/env python3
"""Generate the HydroEXA HDF5 input for the circular dam-break case.

The grid is tailored to the AMR blocking factor.  HydroEXA asserts that the
level-0 grid is divisible by ``amr.blocking_factor``, and it derives level 0
from the HDF5 grid as ``HDF5 / 2**amr.terrain_ref_lev``.  The HDF5 grid must
therefore be a multiple of::

    blocking_factor * 2**terrain_ref_lev

The requested grid is rounded UP to that multiple and the resolved grid is
printed, so changing the blocking factor (or the terrain reference level)
cannot produce an input that trips the level-0 divisibility assertion or that
silently differs from the grid serghei is given.

Examples (the documented 1024 m case)::

    # shared 4096 x 4096 input, compatible with blocking_factor 32 at
    # terrain_ref_lev 0 (single level) and blocking_factor 32 at
    # terrain_ref_lev 2 (AMR, whose finest level is 4096 x 4096)
    python3 make_test_h5.py -o CircularDambreak_4096.h5 \
        --nx 4096 --blocking-factor 32 --terrain-ref-lev 2
"""

import argparse

import h5py
import numpy as np

parser = argparse.ArgumentParser(description="Generate circular dam break HDF5 input")
parser.add_argument("-o", "--output", default="CircularDambreak_4096.h5", help="Output filename")
parser.add_argument("--nx", type=int, default=4096, help="Requested HDF5 cells in x")
parser.add_argument("--ny", type=int, default=None, help="Requested HDF5 cells in y (default: nx)")
parser.add_argument("--blocking-factor", type=int, default=32,
                    help="amr.blocking_factor the input must satisfy")
parser.add_argument("--terrain-ref-lev", type=int, default=2,
                    help="amr.terrain_ref_lev the input must satisfy (HDF5 = L0 * 2**lev)")
parser.add_argument("--domain-size", type=float, default=1024.0, help="Domain size in meters (square)")
parser.add_argument("--dam-radius", type=float, default=256.0, help="Dam radius in meters")
parser.add_argument("--h-inner", type=float, default=1.0, help="Inner water depth (m)")
parser.add_argument("--h-outer", type=float, default=0.5, help="Outer water depth (m)")
parser.add_argument("--z-flat", type=float, default=0.0, help="Flat bathymetry (m)")
args = parser.parse_args()

assert args.nx > 0 and (args.ny is None or args.ny > 0)
assert args.blocking_factor > 0
assert args.terrain_ref_lev >= 0
assert args.domain_size > 0 and args.dam_radius > 0

# ------------------------------------------------------------
# Tailor the grid to the blocking factor / terrain ref level.
# ------------------------------------------------------------
scale = 2 ** args.terrain_ref_lev
stride = args.blocking_factor * scale

req_nx = args.nx
req_ny = args.ny if args.ny is not None else args.nx
nx = int(np.ceil(req_nx / stride) * stride)
ny = int(np.ceil(req_ny / stride) * stride)

# Level-0 grid as HydroEXA will derive it from this file.
l0_nx, l0_ny = nx // scale, ny // scale
assert l0_nx % args.blocking_factor == 0, "level-0 nx not a multiple of blocking_factor"
assert l0_ny % args.blocking_factor == 0, "level-0 ny not a multiple of blocking_factor"

domain_size = args.domain_size
dx = dy = domain_size / nx
x_ll, y_ll = 0.0, 0.0

z_flat = args.z_flat
h_inner = args.h_inner
h_outer = args.h_outer
dam_radius = args.dam_radius

center_x = (nx * dx) / 2.0
center_y = (ny * dy) / 2.0

print("=" * 64)
print(f"Dataset File       : {args.output}")
print(f"Requested Grid     : {req_nx} x {req_ny}")
print(f"Blocking Factor    : {args.blocking_factor}")
print(f"Terrain Ref Level  : {args.terrain_ref_lev}   (HDF5 = L0 x {scale})")
print(f"Required Multiple  : {stride}")
print(f"Resolved HDF5 Grid : {nx} x {ny}")
print(f"Resolved Level 0   : {l0_nx} x {l0_ny}")
print(f"Blocking Check     : {l0_nx}%{args.blocking_factor}=0, "
      f"{l0_ny}%{args.blocking_factor}=0 -> OK")
print(f"Domain Extent      : {nx * dx:.3f} m x {ny * dy:.3f} m")
print(f"Cell Size          : {dx:.8f} m")
print(f"Dam Radius         : {dam_radius:.3f} m (center at {center_x:.3f}, {center_y:.3f})")
print(f"Bathymetry Z       : constant {z_flat:.3f} m")
print(f"Water Depth (h)    : inner={h_inner:.3f} m | outer={h_outer:.3f} m")
print(f"Momenta (hu, hv)   : strictly 0.0")
print("=" * 64)

# Allocate arrays (only the final datasets live in memory; row chunks are
# used for the circular mask so large N does not need an N x N meshgrid).
print("Allocating arrays...")
fluid_stacked = np.empty((3, ny, nx), dtype=np.float64)
fluid_stacked[0, :, :] = h_outer
fluid_stacked[1, :, :] = 0.0  # hu = 0.0
fluid_stacked[2, :, :] = 0.0  # hv = 0.0
terrain_stacked = np.zeros((2, ny, nx), dtype=np.float64)
terrain_stacked[0, :, :] = z_flat
# terrain_stacked[1, :, :] = 0.0  # Manning n = 0 (already zero)

# Cell-centre coordinates, applied in row chunks to bound temporary memory
# (a full nx*ny meshgrid would need several extra N^2 arrays).
print("Computing geometry...")
x_coords = (np.arange(nx) + 0.5) * dx
chunk = 2048
r2_limit = dam_radius ** 2
for j0 in range(0, ny, chunk):
    j1 = min(ny, j0 + chunk)
    y_coords = (np.arange(j0, j1) + 0.5) * dy
    r2 = (x_coords[None, :] - center_x) ** 2 + (y_coords[:, None] - center_y) ** 2
    inside = r2 <= r2_limit
    fluid_stacked[0, j0:j1, :][inside] = h_inner

volume = np.sum(fluid_stacked[0, :, :]) * dx * dy
print(f"Initial water volume: {volume:.4f} m^3")

print(f"Writing {args.output}...")
with h5py.File(args.output, "w") as h5f:
    dset_fluid = h5f.create_dataset(
        "fluid",
        data=fluid_stacked,
        compression="gzip",
        dtype=np.float64
    )
    dset_fluid.attrs["dx"] = dx
    dset_fluid.attrs["dy"] = dy
    dset_fluid.attrs["x_ll"] = x_ll
    dset_fluid.attrs["y_ll"] = y_ll
    dset_fluid.attrs["nodata"] = 0.0

    dset_terrain = h5f.create_dataset(
        "terrain",
        data=terrain_stacked,
        compression="gzip",
        dtype=np.float64
    )
    dset_terrain.attrs["dx"] = dx
    dset_terrain.attrs["dy"] = dy
    dset_terrain.attrs["x_ll"] = x_ll
    dset_terrain.attrs["y_ll"] = y_ll
    dset_terrain.attrs["nodata"] = -9999.0

print(f"\nSuccessfully generated '{args.output}'.")
