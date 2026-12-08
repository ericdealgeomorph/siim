"""The overtopping-gated router surface of siim2d (``overtopping_router``, off by default).

With it on, the router graph alone is built on the bed plus the low-passed ice column where the valley holds the
ice and on the low-passed true surface where the ice overtops it (``siim._core.overtopping``). Gates here: its
knobs resolve from dx; off, the driver never calls it; the surface reproduces the ED-307 prototype it was ported
from, and its valley depth the scipy construction it replaced; modes B, C (single-flow and MFD) and D run with
it; bad values and the xsimlab driver refuse it.
"""
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

from siim._core import driver as _driver
from siim._core.overtopping import router_surface, valley_depth
from siim.siim2d import siim as siim2d

# 25 x 25 cells of 250 m; mode D needs every looped axis at least 17 cells long
_RUN = dict(Lx=6e3, Ly=6e3, nx=25, ny=25, T=3e3, nt=4, nt_out=2, zELA=600, initial_max_elevation=1500,
            seed=5, progress_bar=False, inner_damping='omega', inner_relax=1.0, inner_passes=1)
_MODES = [dict(mode='B', flow_routing='single'), dict(mode='C', flow_routing='single'),
          dict(mode='C', flow_routing='mfd'), dict(mode='D', routing_filter_factor=0.0)]


@pytest.fixture
def calls(monkeypatch):
    """Record the arguments of the driver's calls to the overtopping surface."""
    seen = []

    def spy(*args):
        seen.append(args)
        return router_surface(*args)
    monkeypatch.setattr(_driver, 'overtopping_surface', spy)
    return seen


def _resolved(ot):
    return (ot.sigma, ot.sigma_cells, ot.sigma_sheet, ot.sigma_sheet_cells, ot.radius, ot.radius_cells, ot.band)


def test_defaults_resolve_from_dx():
    ot =siim2d(dict(_RUN, overtopping_router=True)).overtopping_router
    assert _resolved(ot) == (1500.0, 6.0, 1500.0, 6.0, 1e4, 40, (1.5, 3.0))       # the ruled setting at 250 m
    coarse = siim2d(dict(_RUN, Lx=12e3, Ly=12e3, overtopping_router=True)).overtopping_router
    assert _resolved(coarse)[:4] == (2000.0, 4.0, 2000.0, 4.0)                      # the 4-cell floor
    own = siim2d(dict(_RUN, overtopping_router=True, overtopping_sigma=750, overtopping_sigma_sheet=0,
                      overtopping_radius=600, overtopping_band=(1, 2))).overtopping_router
    assert _resolved(own) == (750.0, 3.0, 0.0, 0.0, 600.0, 2, (1.0, 2.0))
    wide = siim2d(dict(_RUN, overtopping_router=True, overtopping_radius=1e9)).overtopping_router
    assert wide.radius_cells == 50                  # ny + nx: any wider closing is the bed's maximum everywhere
    assert siim2d(_RUN).overtopping_router is None


def test_the_outlet_guard_takes_the_fixed_value_sides_alone(calls):
    siim2d(dict(_RUN, overtopping_router=True, boundary_status=['fixed_value', 'core', 'core', 'core'])).run()
    border = calls[0][-1]
    assert border[:, 0].all() and not border[:, 1:].any()       # the closed sides take no guard


def test_a_direct_run_loop_refuses_it_with_the_trunk_surface():
    cfg = siim2d(dict(_RUN, mode='B', overtopping_router=True))._build_driver_config()
    cfg.trunk_surface = True
    with pytest.raises(ValueError, match='trunk_surface=False'):
        _driver.run_loop(cfg)


def test_a_direct_run_loop_refuses_it_with_the_filter():
    cfg = siim2d(dict(_RUN, mode='B', overtopping_router=True))._build_driver_config()
    cfg.routing_filter_factor = 2.0
    with pytest.raises(ValueError, match='routing_filter_factor=0'):
        _driver.run_loop(cfg)


def test_a_numpy_true_is_refused_with_the_filter():
    with pytest.raises(ValueError, match='overtopping_router'):
        siim2d(dict(_RUN, mode='B', overtopping_router=np.True_, routing_filter_factor=2.0))


@pytest.mark.parametrize('mode', _MODES, ids=['B', 'C', 'C-mfd', 'D'])
def test_off_makes_no_call(calls, mode):
    siim2d(dict(_RUN, **mode)).run()
    assert not calls


@pytest.mark.pin
def test_router_surface_matches_the_prototype():
    """The ED-307 prototype's sheets.router_surface (tree d08914c + sheets.py/lpf.py, SH_W=top, SH_KAP=0), run
    on three cases (scalar and per-cell datum, wrap on neither, one or both axes, with and without the outlet
    guard) and frozen; every gate branch (phi 0, between, 1) and the max(zb, .) floor are exercised. Bit for bit
    on the machine that froze it; the tolerance allows another platform's exp/gaussian rounding."""
    d = np.load(Path(__file__).parent / 'data' / 'overtopping_router_prototype.npz')
    zb, x, border, dx = d['zb'], d['x'], d['border'], float(d['dx'])
    for i in range(3):
        hc, wy, wx, n, ns, rc, lo, hi, guard = d[f'case{i}']
        hc = d['hcf'] if hc == 0.0 else hc
        dv = valley_depth(zb, max(1, int(round(rc / dx))), bool(wy), bool(wx))
        zr = router_surface(zb, zb + hc * x, hc, x, dv, n, ns, (lo, hi), bool(wy), bool(wx),
                            border if guard else np.zeros_like(border))
        np.testing.assert_allclose(zr, d[f'zr{i}'], rtol=1e-13, atol=0.0)


def _valley_depth_scipy(zb, radius_cells, wrap_y, wrap_x):
    """The scipy.ndimage construction ``valley_depth`` replaced (ED-365), kept as its oracle."""
    my, mx = ('wrap' if wrap_y else 'nearest', 'wrap' if wrap_x else 'nearest')
    n_cross, n_square = (radius_cells + 1) // 2, radius_cells // 2

    def half(f, fn1d, pick):
        for _ in range(n_cross):
            f = pick(fn1d(f, 3, axis=0, mode=my), fn1d(f, 3, axis=1, mode=mx))
        if n_square:
            size = 2 * n_square + 1
            f = fn1d(fn1d(f, size, axis=0, mode=my), size, axis=1, mode=mx)
        return f

    f = half(zb, ndi.maximum_filter1d, np.maximum)
    f = half(f, ndi.minimum_filter1d, np.minimum)
    return np.maximum(f, zb) - zb


@pytest.mark.pin
@pytest.mark.parametrize('wrap_y, wrap_x', [(False, False), (True, False), (False, True), (True, True)])
def test_valley_depth_is_the_scipy_construction(wrap_y, wrap_x):
    """``valley_depth`` equals the scipy min/max-filter construction it replaced, bit for bit: rough and tied
    surfaces, grids down to 3 x 3, radii from 1 (a cross alone) to beyond the grid. The contract is a finite
    float64 bed, the only kind the driver hands it: a NaN or a float32 bed is outside it."""
    rng = np.random.default_rng(11)
    for ny, nx in [(3, 3), (4, 7), (9, 5), (25, 31)]:
        rough = 1e3 + rng.normal(0.0, 100.0, (ny, nx))
        tied = 500.0 + 50.0 * np.round(rng.uniform(-1.5, 1.5, (ny, nx)))
        for zb in (rough, tied):
            for radius in (1, 2, 3, 6, 7, ny + nx, 2 * (ny + nx) + 1):
                got = valley_depth(zb, radius, wrap_y, wrap_x)
                want = _valley_depth_scipy(zb, radius, wrap_y, wrap_x)
                assert got.dtype == np.float64
                np.testing.assert_array_equal(got.view(np.int64), want.view(np.int64),
                                              err_msg=f'{ny}x{nx} radius {radius}')


@pytest.mark.parametrize('mode', _MODES, ids=['B', 'C', 'C-mfd', 'D'])
def test_each_mode_runs_with_it(calls, mode):
    m = siim2d(dict(_RUN, overtopping_router=True, **mode))
    m.run()
    assert len(calls) == m.nt - 1                              # one pass per step
    assert np.isfinite(m.ds_out['glacial_spl__ice_thickness'].values).all()


@pytest.mark.parametrize('params, match', [
    (dict(overtopping_router='yes'), 'True or False'),
    (dict(overtopping_sigma=5), 'overtopping_router=False'),
    (dict(overtopping_router=True, mode='A'), "mode 'B', 'C' or 'D'"),
    (dict(overtopping_router=True, mode='B', trunk_surface=True), 'trunk_surface=False'),
    (dict(overtopping_router=True, mode='D'), 'routing_filter_factor=0 to use overtopping_router'),
    (dict(overtopping_router=True, mode='C', routing_filter_factor=2.0), 'requires overtopping_router=False'),
    (dict(overtopping_router=True, Ly=7e3), 'square cells'),
    (dict(overtopping_router=True, overtopping_sigma=0.0), 'overtopping_sigma must be finite and > 0'),
    (dict(overtopping_router=True, overtopping_sigma=float('nan')), 'overtopping_sigma must be finite'),
    (dict(overtopping_router=True, overtopping_sigma=True), 'overtopping_sigma must be a real number'),
    (dict(overtopping_router=True, overtopping_sigma_sheet=-1.0), 'overtopping_sigma_sheet must be finite and >= 0'),
    (dict(overtopping_router=True, overtopping_sigma=2e3), 'overtopping_sigma = 2000 m: its kernel'),
    (dict(overtopping_router=True, overtopping_sigma_sheet=1e9), re.escape('overtopping_sigma_sheet = 1e+09 m: its kernel')),
    (dict(overtopping_router=True, overtopping_radius=0.0), 'overtopping_radius must be finite and > 0'),
    (dict(overtopping_router=True, overtopping_band=(3.0, 1.5)), 'overtopping_band hi must be finite and > 3'),
    (dict(overtopping_router=True, overtopping_band=(-1.0, 2.0)), 'overtopping_band lo must be finite and >= 0'),
    (dict(overtopping_router=True, overtopping_band=(1.0,)), 'overtopping_band must be a pair'),
    (dict(overtopping_router=True, overtopping_band='ab'), 'overtopping_band must be a pair'),
])
def test_bad_values_refuse(params, match):
    with pytest.raises(ValueError, match=match):
        siim2d(dict(_RUN, **params))


def test_the_xsimlab_driver_refuses_it():
    with pytest.raises(NotImplementedError, match='overtopping_router is in-house-driver only'):
        siim2d(dict(_RUN, overtopping_router=True)).run(driver='xsimlab')
