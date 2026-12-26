import xarray as xr
import numpy as np

# Serghei
ds_s = xr.open_dataset("/data/jovillalobos/CFD/HydroEXA/tests/dambreak/benchmark/serghei/output_serghei/output.nc")
dx_s = float(ds_s.x.values[1] - ds_s.x.values[0])
dy_s = abs(float(ds_s.y.values[1] - ds_s.y.values[0]))
vols_s = [float(np.sum(ds_s.h.isel(t=i).values)*dx_s*dy_s) for i in range(len(ds_s.t))]
print(f"Serghei: init={vols_s[0]:.6f} final={vols_s[-1]:.6f} loss={vols_s[0]-vols_s[-1]:.6f} ({(vols_s[0]-vols_s[-1])/vols_s[0]*100:.2f}%)")

# HydroEXA via pyhydroexa
from pyhydroexa.io.plotfile import Plotfile
pf = Plotfile("outputs/roe/plt00030")
print(f"HydroEXA: t={pf.time}, dims={pf.domain_dimensions}")

h_he = pf.extract("h_fluid", level=0)
print(f"h_fluid shape: {h_he.shape}")
print(f"h[y=64, 480:520]: {h_he[64, 480:520]}")

# Coarsen 2x2 to match Serghei resolution
h_he_c = (h_he[0::2, 0::2] + h_he[1::2, 0::2] + h_he[0::2, 1::2] + h_he[1::2, 1::2]) / 4
h_s = ds_s.h.isel(t=-1, y=32).values

# Compare profiles at dam location
print(f"\n{'x(m)':>8} {'HydroEXA':>12} {'Serghei':>12} {'Diff':>12}")
for i in range(0, 512, 32):
    x = i * 0.009765625
    h1 = h_he_c[32, i//2]
    h2 = h_s[i//2]
    print(f"{x:>8.3f} {h1:>12.6f} {h2:>12.6f} {h1-h2:>12.6e}")

# Full comparison stats
diff = h_he_c[32, :] - h_s[:]
print(f"\nMax abs diff: {np.max(np.abs(diff)):.6e}")
print(f"Mean abs diff: {np.mean(np.abs(diff)):.6e}")
print(f"RMSE: {np.sqrt(np.mean(diff**2)):.6e}")

ds_s.close()
