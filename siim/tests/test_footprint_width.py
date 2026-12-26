"""The below-ELA ablation footprint of siim2d's flow accumulator, and its pre-clamp flux output.

Below the ELA a cell ablates over the footprint ``max(W*L, cell_area)``, ``W = width_hack_k*A**width_hack_p``.
"""
import numpy as np
import pytest

from siim._core.step import accumulate_glacial_flow

SHAPE = (6, 9)
CELL = 1e4                                                  # m^2
LENGTH = 100.0                                              # m


@pytest.mark.pin
def test_the_hack_width_sets_the_footprint_only():
    """The Hack width sets the below-ELA source to beta*(z - zELA)*max(W*L, cell_area) and leaves every above-ELA
    source and the drainage area alone. Self-receiving cells make the pre-clamp flux the source itself."""
    surface = 2000.0 + 500.0 * np.random.default_rng(3).random(SHAPE)
    n = surface.size

    def source(k):
        raw = np.empty(n)
        out = accumulate_glacial_flow(surface, 0.0, 2200.0, 1e-2, 1.0, CELL, k, 0.5, SHAPE, np.arange(n),
                                      np.arange(n), None, None, np.full(n, LENGTH), None, raw_out=raw)
        return raw, out[2]

    wide, area = source(2.0)                                # W*L = 2*sqrt(1e4)*100: two cells
    cell, area_0 = source(0.0)                              # no width: the cell itself
    below = (surface < 2200.0).ravel()
    assert below.any() and (~below).any()
    assert np.array_equal(wide[~below], cell[~below]) and np.array_equal(area, area_0)
    rate = 1e-2 * (surface - 2200.0).ravel()[below]
    assert np.allclose(wide[below], rate * 2.0 * CELL, rtol=1e-14, atol=0.0)
    assert np.allclose(cell[below], rate * CELL, rtol=1e-14, atol=0.0)


def test_accumulator_raw_out_is_the_preclamp_flux():
    """``raw_out`` is the ice flux before the clamp (its positive part is the returned flux) and changes nothing."""
    rng = np.random.default_rng(3)
    ny, nx = 6, 9
    shape, n = (ny, nx), ny * nx
    surface = 2000.0 + 500.0 * rng.random(shape)
    rec = np.r_[np.arange(nx), np.arange(nx, n) - nx]               # each row drains to the row below
    args = (surface, 0.0, 2200.0, 1e-2, 1.0, 1e4, 0.5, 0.5, shape, np.arange(n), rec, None, None,
            np.full(n, 100.0), None)
    ref = accumulate_glacial_flow(*args)
    raw = np.empty(n)
    out = accumulate_glacial_flow(*args, raw_out=raw)
    for a, b in zip(ref[:3], out[:3]):
        assert np.array_equal(a, b)
    assert np.array_equal(np.maximum(raw, 0.0).reshape(shape), ref[0])
    assert (raw < 0).any()
