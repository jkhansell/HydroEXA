#!/usr/bin/env python3
"""
Generate a NetCDF input file for serghei from the HydroEXA dambreak parameters.

This mirrors the dambreak test case:
  - Domain: 10m x 0.5m (L x width)
  - Dam location: x = 5.0m
  - Upstream water depth: hl = 0.005m
  - Downstream water depth: hr = 0.001m
  - Level-0 resolution: 256 x 16 cells
  - Terrain refinement level: 1 (default, matches HydroEXA AMR case)

The output NetCDF file follows the serghei input convention:
  Dimensions: t (time), y, x
  Variables: t, x, y, z (bathymetry), h (water depth), u (x-velocity), v (y-velocity)
"""

import argparse
import numpy as np

try:
    import netCDF4 as nc
except ImportError:
    print("ERROR: netCDF4 is required. Install with: pip install netCDF4")
    print("       or: conda install -c conda-forge netcdf4")
    raise


def main():
    parser = argparse.ArgumentParser(
        description="Generate a serghei-compatible NetCDF input for the rectangular dam-break."
    )
    parser.add_argument("--hl", type=float, default=0.005, help="Upstream water depth (m)")
    parser.add_argument("--hr", type=float, default=0.001, help="Downstream water depth (m)")
    parser.add_argument("--x0", type=float, default=5.0, help="Initial dam location (m)")
    parser.add_argument("--L", type=float, default=10.0, help="Domain extent in x (m)")
    parser.add_argument("--width", type=float, default=0.5, help="Domain extent in y (m)")
    parser.add_argument("--nx", type=int, default=256, help="Requested Level-0 cells in x")
    parser.add_argument("--ny", type=int, default=16, help="Requested Level-0 cells in y")
    parser.add_argument("--blocking-factor", type=int, default=32)
    parser.add_argument("--terrain-ref-lev", type=int, default=1, help="Terrain refinement level")
    parser.add_argument("-o", "--output", default="dambreak.nc", help="Output NetCDF file")
    args = parser.parse_args()

    assert args.L > 0.0
    assert args.width > 0.0
    assert 0.0 < args.x0 < args.L
    assert args.nx > 0 and args.ny > 0
    assert args.blocking_factor > 0
    assert args.terrain_ref_lev >= 0

    scale = 2 ** args.terrain_ref_lev

    # Adjust Level-0 upward to satisfy blocking factor, preserve square cells.
    adj_nx = int(np.ceil(args.nx / args.blocking_factor) * args.blocking_factor)
    adj_ny = int(np.ceil(args.ny / args.blocking_factor) * args.blocking_factor)

    # Enforce square cells: adjust ny so aspect ratio matches physical domain.
    aspect_ratio = args.L / args.width
    adj_ny = int(np.round(adj_nx / aspect_ratio / args.blocking_factor) * args.blocking_factor)
    if adj_ny < args.blocking_factor:
        adj_ny = args.blocking_factor

    # NetCDF dimensions derived from adjusted Level-0.
    nc_nx = adj_nx * scale
    nc_ny = adj_ny * scale

    cell_size = args.L / nc_nx

    x_ll, y_ll = 0.0, 0.0
    x_hi = x_ll + nc_nx * cell_size
    y_hi = y_ll + nc_ny * cell_size

    level0_cell_size = cell_size * scale

    z_flat = 0.0

    # Cell-centered coordinates
    x_coords = x_ll + (np.arange(nc_nx) + 0.5) * cell_size
    y_coords = y_ll + (np.arange(nc_ny) + 0.5) * cell_size
    xx, yy = np.meshgrid(x_coords, y_coords)  # shape: (ny, nx)

    left_of_dam = xx < args.x0

    # Bathymetry (flat)
    z = np.zeros((nc_ny, nc_nx), dtype=np.float64)

    # Initial water depth
    h = np.zeros((nc_ny, nc_nx), dtype=np.float64)
    h[left_of_dam] = args.hl
    h[~left_of_dam] = args.hr

    # Initial velocities (zero)
    u = np.zeros((nc_ny, nc_nx), dtype=np.float64)
    v = np.zeros((nc_ny, nc_nx), dtype=np.float64)

    total_volume = np.sum(h) * cell_size * cell_size

    print("=" * 60)
    print(f"Dataset File       : {args.output}")
    print(f"Requested Level 0  : {args.nx} x {args.ny}")
    print(f"Adjusted Level 0   : {adj_nx} x {adj_ny}")
    print(f"NetCDF Resolution  : {nc_nx} x {nc_ny}")
    print(f"Refinement Scale   : {scale}x")
    print(f"Level 0 Cell Size  : {level0_cell_size:.8f} m")
    print(f"NetCDF Cell Size   : {cell_size:.8f} m")
    print(f"Domain Extent      : {args.L:.6f} m x {args.width:.6f} m")
    print(f"Dam Location       : x = {args.x0:.6f} m")
    print(f"Water Depth        : Left={args.hl:.6f} m | Right={args.hr:.6f} m")
    print(f"Total Volume       : {total_volume:.6f} m^3")
    print(f"Blocking Factor    : {args.blocking_factor}")
    print("Geometry Status    : VALID")
    print("=" * 60)

    # Write NetCDF file (classic format for PnetCDF compatibility)
    with nc.Dataset(args.output, "w", format="NETCDF3_CLASSIC") as ncf:
        # Dimensions
        ncf.createDimension("x", nc_nx)
        ncf.createDimension("y", nc_ny)
        ncf.createDimension("t", 1)  # static initial condition

        # Coordinate variables
        x_var = ncf.createVariable("x", "f8", ("x",))
        x_var[:] = x_coords
        x_var.units = "m"
        x_var.long_name = "x coordinate"

        y_var = ncf.createVariable("y", "f8", ("y",))
        y_var[:] = y_coords
        y_var.units = "m"
        y_var.long_name = "y coordinate"

        t_var = ncf.createVariable("t", "f8", ("t",))
        t_var[0] = 0.0
        t_var.units = "s"
        t_var.long_name = "simulation time"

        # Field variables (fill_value must be set at creation time)
        z_var = ncf.createVariable("z", "f8", ("y", "x"), fill_value=np.nan)
        z_var[:] = z
        z_var.units = "m"
        z_var.long_name = "bathymetry / ground elevation"

        h_var = ncf.createVariable("h", "f8", ("y", "x"), fill_value=np.nan)
        h_var[:] = h
        h_var.units = "m"
        h_var.long_name = "water depth"

        u_var = ncf.createVariable("u", "f8", ("y", "x"), fill_value=np.nan)
        u_var[:] = u
        u_var.units = "m/s"
        u_var.long_name = "x-velocity"

        v_var = ncf.createVariable("v", "f8", ("y", "x"), fill_value=np.nan)
        v_var[:] = v
        v_var.units = "m/s"
        v_var.long_name = "y-velocity"

        # Global attributes
        ncf.title = "HydroEXA dambreak - serghei benchmark"
        ncf.description = (
            f"Rectangular dam-break test case. "
            f"Domain: {args.L}m x {args.width}m, "
            f"Dam at x={args.x0}m, "
            f"hl={args.hl}m, hr={args.hr}m, "
            f"Resolution: {nc_nx}x{nc_ny}"
        )

    print(f"\nSuccessfully generated '{args.output}'.")
    print(f"Variables: t, x, y, z, h, u, v")
    print(f"Dimensions: t(1), y({nc_ny}), x({nc_nx})")


if __name__ == "__main__":
    main()
