#!/usr/bin/env python3
"""Generate NetCDF input for the SERGHEI dry-bed rectangular dam break.

Same Ritter setup as HydroEXA's tests/dambreak_dry (RectangularDambreakDry.h5):
domain L x width, flat bed z = 0, h = h_L for x < x0 and h_R to the right
(h_R = 0 for the dry bed), u = v = 0. Cell-centred coordinates and the dam
mask convention (cell centre < x0 -> wet) match make_test_h5.py exactly; the
NetCDF schema matches tests/dambreakcircle/memory/serghei/make_test_nc.py,
which is proven against this serghei binary.
"""

import argparse
import numpy as np

try:
    import netCDF4 as nc
except ImportError:
    print("ERROR: netCDF4 is required. Install with: pip install netCDF4")
    raise


def main():
    parser = argparse.ArgumentParser(
        description="Generate serghei dry-bed dambreak NetCDF input")
    parser.add_argument("-o", "--output", default="input.nc",
                        help="Output NetCDF filename")
    parser.add_argument("--nx", type=int, default=1024,
                        help="Cells in x (1024 = HydroEXA AMR level-1 cell size, "
                             "512 = level-0 cell size)")
    parser.add_argument("--ny", type=int, default=None,
                        help="Cells in y (default: round(nx * width / L))")
    parser.add_argument("--L", type=float, default=10.0, help="Domain extent in x (m)")
    parser.add_argument("--width", type=float, default=1.25,
                        help="Domain extent in y (m)")
    parser.add_argument("--hl", type=float, default=0.005,
                        help="Upstream water depth (m)")
    parser.add_argument("--hr", type=float, default=0.0,
                        help="Downstream water depth (m)")
    parser.add_argument("--x0", type=float, default=5.0, help="Dam location (m)")
    parser.add_argument("--z-flat", type=float, default=0.0,
                        help="Flat bathymetry (m)")
    args = parser.parse_args()

    assert args.L > 0.0 and args.width > 0.0
    assert 0.0 < args.x0 < args.L
    assert args.nx > 0

    nx = args.nx
    ny = args.ny if args.ny is not None else int(round(nx * args.width / args.L))

    dx = args.L / nx
    dy = args.width / ny

    print("=" * 64)
    print(f"Dataset File       : {args.output}")
    print(f"Grid               : {nx} x {ny}  "
          f"(dx = {dx:.8f} m, dy = {dy:.8f} m)")
    print(f"Domain Extent      : {args.L:.6f} m x {args.width:.6f} m")
    print(f"Dam Location       : x = {args.x0:.6f} m (cell centre < x0 -> wet)")
    print(f"Water Depth        : Left={args.hl:.6f} m | Right={args.hr:.6f} m")
    print(f"Bathymetry Z       : constant {args.z_flat:.3f} m")
    print("=" * 64)

    # Cell-centred coordinates, same convention as HydroEXA's make_test_h5.py
    x_coords = (np.arange(nx) + 0.5) * dx
    y_coords = (np.arange(ny) + 0.5) * dy

    # Water depth: 1-D dam mask, same convention as make_test_h5.py
    # (left_of_dam = xx < x0 evaluated at cell centres). Both grids below put
    # a cell boundary exactly at x = x0, like the HydroEXA runs.
    h = np.empty((ny, nx), dtype=np.float64)
    h[:, x_coords < args.x0] = args.hl
    h[:, x_coords >= args.x0] = args.hr

    # Momentum (zero) and flat bathymetry
    u = np.zeros((ny, nx), dtype=np.float64)
    v = np.zeros((ny, nx), dtype=np.float64)
    z = np.full((ny, nx), args.z_flat, dtype=np.float64)

    volume = np.sum(h) * dx * dy
    print(f"Initial water volume: {volume:.6f} m^3")

    # NetCDF3 for PnetCDF compatibility (small grids -> classic format)
    with nc.Dataset(args.output, "w", format="NETCDF3_CLASSIC") as ncf:
        ncf.createDimension('x', nx)
        ncf.createDimension('y', ny)
        ncf.createDimension('t', 1)

        x_var = ncf.createVariable('x', 'f8', ('x',))
        x_var[:] = x_coords
        x_var.units = 'm'

        y_var = ncf.createVariable('y', 'f8', ('y',))
        y_var[:] = y_coords
        y_var.units = 'm'

        t_var = ncf.createVariable('t', 'f8', ('t',))
        t_var[:] = [0.0]
        t_var.units = 's'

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