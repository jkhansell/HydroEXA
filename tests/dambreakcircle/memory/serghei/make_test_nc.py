#!/usr/bin/env python3
"""Generate NetCDF input for serghei circular dam break benchmark."""

import argparse
import numpy as np

try:
    import netCDF4 as nc
except ImportError:
    print("ERROR: netCDF4 is required. Install with: pip install netCDF4")
    raise


def main():
    parser = argparse.ArgumentParser(description='Generate serghei circular dam break input')
    parser.add_argument('-o', '--output', default='input.nc', help='Output NetCDF filename')
    parser.add_argument('--nx', type=int, default=4096, help='Requested HDF5 cells in x')
    parser.add_argument('--ny', type=int, default=None, help='Requested HDF5 cells in y (default: nx)')
    parser.add_argument('--blocking-factor', type=int, default=32,
                        help='amr.blocking_factor of the HydroEXA run this benchmark compares against')
    parser.add_argument('--terrain-ref-lev', type=int, default=2,
                        help='amr.terrain_ref_lev of the HydroEXA run (finest level = HDF5 grid)')
    parser.add_argument('--domain-size', type=float, default=1024.0, help='Domain size (square, meters)')
    parser.add_argument('--dam-radius', type=float, default=256.0, help='Dam radius (meters)')
    parser.add_argument('--h-inner', type=float, default=1.0, help='Inner water depth (m)')
    parser.add_argument('--h-outer', type=float, default=0.5, help='Outer water depth (m)')
    parser.add_argument('--z-flat', type=float, default=0.0, help='Flat bathymetry (m)')
    args = parser.parse_args()

    # Same grid tailing as make_test_h5.py: the serghei grid must be exactly the
    # grid HydroEXA runs on, and HydroEXA's level-0 grid must be a multiple of
    # amr.blocking_factor, so the shared grid is a multiple of
    # blocking_factor * 2**terrain_ref_lev.
    assert args.blocking_factor > 0
    assert args.terrain_ref_lev >= 0
    scale = 2 ** args.terrain_ref_lev
    stride = args.blocking_factor * scale
    req_nx = args.nx
    req_ny = args.ny if args.ny is not None else args.nx
    nx = int(np.ceil(req_nx / stride) * stride)
    ny = int(np.ceil(req_ny / stride) * stride)
    l0_nx, l0_ny = nx // scale, ny // scale
    assert l0_nx % args.blocking_factor == 0
    assert l0_ny % args.blocking_factor == 0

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
    print(f"Resolved Grid      : {nx} x {ny}")
    print(f"Resolved Level 0   : {l0_nx} x {l0_ny}")
    print(f"Blocking Check     : {l0_nx}%{args.blocking_factor}=0, "
          f"{l0_ny}%{args.blocking_factor}=0 -> OK")
    print(f"Domain Extent      : {nx*dx:.3f} m x {ny*dy:.3f} m")
    print(f"Cell Size          : {dx:.8f} m")
    print(f"Dam Radius         : {dam_radius:.3f} m (center at {center_x:.3f}, {center_y:.3f})")
    print(f"Bathymetry Z       : constant {z_flat:.3f} m")
    print(f"Water Depth (h)    : inner={h_inner:.3f} m | outer={h_outer:.3f} m")
    print("=" * 64)

    # Generate coordinates
    x_coords = (np.arange(nx) + 0.5) * dx
    y_coords = (np.arange(ny) + 0.5) * dy

    # Water depth: apply the circular dam mask in row chunks so large grids
    # do not need full meshgrid/r_dist temporaries.
    h = np.full((ny, nx), h_outer, dtype=np.float64)
    chunk = 2048
    r2_limit = dam_radius ** 2
    for j0 in range(0, ny, chunk):
        j1 = min(ny, j0 + chunk)
        yc = (np.arange(j0, j1) + 0.5) * dy
        r2 = (x_coords[None, :] - center_x) ** 2 + (yc[:, None] - center_y) ** 2
        sub = h[j0:j1, :]
        sub[r2 <= r2_limit] = h_inner

    # Momentum (zero)
    u = np.zeros((ny, nx), dtype=np.float64)
    v = np.zeros((ny, nx), dtype=np.float64)

    # Bathymetry
    z = np.full((ny, nx), z_flat, dtype=np.float64)

    # Initial volume
    volume = np.sum(h) * dx * dy
    print(f"Initial water volume: {volume:.4f} m^3")

    # Write NetCDF3 for PnetCDF compatibility.  Classic (CDF-1) is limited to
    # ~2 GiB; switch to 64-bit offset (CDF-2) for large grids (N >= 8192).
    grid_bytes = nx * ny * 8 * 4  # z, h, u, v in float64
    nc_format = "NETCDF3_CLASSIC" if grid_bytes < 2_000_000_000 else "NETCDF3_64BIT_OFFSET"
    print(f"Writing {args.output} ({nc_format})...")
    with nc.Dataset(args.output, "w", format=nc_format) as ncf:
        # Dimensions
        ncf.createDimension('x', nx)
        ncf.createDimension('y', ny)
        ncf.createDimension('t', 1)

        # Coordinates
        x_var = ncf.createVariable('x', 'f8', ('x',))
        x_var[:] = x_coords
        x_var.units = 'm'

        y_var = ncf.createVariable('y', 'f8', ('y',))
        y_var[:] = y_coords
        y_var.units = 'm'

        t_var = ncf.createVariable('t', 'f8', ('t',))
        t_var[:] = [0.0]
        t_var.units = 's'

        # Variables
        z_var = ncf.createVariable('z', 'f8', ('y', 'x'))
        z_var[:] = z
        z_var.units = 'm'

        h_var = ncf.createVariable('h', 'f8', ('y', 'x'))
        h_var[:] = h
        h_var.units = 'm'

        u_var = ncf.createVariable('u', 'f8', ('y', 'x'))
        u_var[:] = u
        u_var.units = 'm/s'

        v_var = ncf.createVariable('v', 'f8', ('y', 'x'))
        v_var[:] = v
        v_var.units = 'm/s'

    print(f"\nSuccessfully generated '{args.output}'.")


if __name__ == '__main__':
    main()
