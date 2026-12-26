import xarray as xr
import numpy as np
from pyhydroexa.io.plotfile import Plotfile

# Serghei output
ds_s = xr.open_dataset('/data/jovillalobos/CFD/HydroEXA/tests/dambreak/benchmark/serghei/output_serghei_1024/output.nc')
dx_s = float(ds_s.x.values[1] - ds_s.x.values[0])
dy_s = abs(float(ds_s.y.values[1] - ds_s.y.values[0]))
vols_s = [float(np.sum(ds_s.h.isel(t=i).values) * dx_s * dy_s) for i in range(len(ds_s.t))]
print('Serghei 1024x128:')
print('  Time steps: %d, Final time: %.1f' % (len(ds_s.t), ds_s.t.values[-1]))
print('  Volume: init=%.6f final=%.6f loss=%.6f (%.2f%%)' % (vols_s[0], vols_s[-1], vols_s[0]-vols_s[-1], (vols_s[0]-vols_s[-1])/vols_s[0]*100))

# HydroEXA output
pf = Plotfile('/data/jovillalobos/CFD/HydroEXA/tests/dambreak/outputs/roe/plt00030')
h_he = pf.extract('h_fluid', level=0)
dx_he = 10.0 / 1024
dy_he = 1.25 / 128
vol_he = np.sum(h_he) * dx_he * dy_he
print('\nHydroEXA single_level_fine 1024x128:')
print('  Time: %.6f' % pf.time)
print('  Volume: %.6f loss=%.6f (%.2f%%)' % (vol_he, 0.0375-vol_he, (0.0375-vol_he)/0.0375*100))

# Compare profiles at y=middle
h_s = ds_s.h.isel(t=-1, y=64).values
h_he_mid = h_he[64, :]

print('\n%8s %12s %12s %12s' % ('x(m)', 'HydroEXA', 'Serghei', 'Diff'))
for i in range(0, 1024, 64):
    x = i * dx_he
    h1 = h_he_mid[i]
    h2 = h_s[i // 2]
    print('%8.3f %12.6f %12.6f %12.6e' % (x, h1, h2, h1-h2))

# Full comparison stats
diff = h_he_mid - h_s
print('\nMax abs diff: %.6e' % np.max(np.abs(diff)))
print('Mean abs diff: %.6e' % np.mean(np.abs(diff)))
print('RMSE: %.6e' % np.sqrt(np.mean(diff**2)))

ds_s.close()
