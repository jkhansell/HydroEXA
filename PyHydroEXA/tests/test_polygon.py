"""Tests for pyhydroexa.preprocessing.polygon (plans/polygon-boundaries.md P1)."""

import numpy as np
import h5py
import pytest

from pyhydroexa.preprocessing.polygon import (
    NODATA,
    apply_polygon_to_hdf5,
    coverage_fraction,
    polygon_nodata_mask,
    read_polygon,
)


def _rect(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def test_read_polygon(tmp_path):
    p = tmp_path / "poly.txt"
    p.write_text("# wall\n4\n0 0\n2 0\n2 1\n0 1\n")
    poly = read_polygon(str(p))
    assert poly.shape == (4, 2)
    assert np.allclose(poly[2], [2.0, 1.0])

    p.write_text("3\n0 0\n1 0\n")  # wrong count
    with pytest.raises(ValueError):
        read_polygon(str(p))


def test_coverage_fraction():
    big = _rect(-1, 2, -1, 2)
    assert coverage_fraction(big, 0.0, 0.0, 1.0, 1.0) == pytest.approx(1.0)
    small = _rect(5, 6, 5, 6)
    assert coverage_fraction(small, 0.0, 0.0, 1.0, 1.0) == pytest.approx(0.0)
    half = _rect(-1, 0.5, -1, 2)
    assert coverage_fraction(half, 0.0, 0.0, 1.0, 1.0) == pytest.approx(0.5)


def test_polygon_nodata_mask_aligned():
    # domain 10 x 5, dx = dy = 0.5; polygon edges on cell boundaries
    poly = _rect(2.0, 6.0, 1.0, 4.0)
    mask = polygon_nodata_mask(poly, 0.0, 0.0, nx=20, ny=10, dx=0.5, dy=0.5)
    expect = np.zeros((10, 20), dtype=bool)
    expect[2:8, 4:12] = True  # cell centres 1.25..3.75 x 2.25..5.75
    assert np.array_equal(mask, expect)


def test_polygon_nodata_mask_empty():
    poly = _rect(20.0, 30.0, 20.0, 30.0)  # far outside the domain
    mask = polygon_nodata_mask(poly, 0.0, 0.0, nx=20, ny=10, dx=0.5, dy=0.5)
    assert not mask.any()


def test_apply_polygon_to_hdf5(tmp_path):
    ny, nx = 10, 20
    src = tmp_path / "src.h5"
    with h5py.File(src, "w") as f:
        terrain = np.zeros((2, ny, nx))
        terrain[0, :, :] = 0.0
        terrain[1, :, :] = 1.0
        f.create_dataset("terrain", data=terrain)
        f["terrain"].attrs.update(dx=0.5, dy=0.5, x_ll=0.0, y_ll=0.0, nodata=NODATA)
        fluid = np.zeros((3, ny, nx))
        fluid[0, :, :] = 0.005
        f.create_dataset("fluid", data=fluid)
        f["fluid"].attrs.update(dx=0.5, dy=0.5, x_ll=0.0, y_ll=0.0, nodata=0.0)

    out = tmp_path / "out.h5"
    poly = _rect(2.0, 6.0, 1.0, 4.0)
    info = apply_polygon_to_hdf5(str(src), str(out), poly)

    assert info["nodata_cells"] == 6 * 8
    assert info["fluid_cells_zeroed"] == 6 * 8

    with h5py.File(out, "r") as f:
        terrain = f["terrain"][:]
        fluid = f["fluid"][:]
        assert f["terrain"].attrs["dx"] == 0.5
        assert f["fluid"].attrs["nodata"] == 0.0
    expect = np.zeros((ny, nx), dtype=bool)
    expect[2:8, 4:12] = True
    assert np.array_equal(terrain[1][expect], np.full(expect.sum(), NODATA))
    assert np.all(fluid[0][expect] == 0.0)
    assert np.all(fluid[0][~expect] == 0.005)
    assert np.all(terrain[0] == 0.0)  # bed untouched