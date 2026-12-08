"""The ``fluvial_only`` step (1D and 2D, constants.FLUVIAL_ONLY).

With zELA out of the bed's reach no ice forms, and ``fluvial_only=True``
skips every ice pass of mode B. Its contract is BIT-FOR-BIT equality with the
stock run there, every output and the restart state, so pin it over a few
eroding steps for each fluvial kernel branch (power and Coulomb laws on the
iterative solver, the eff-exp n = nu = 1 closed form), the serial and the
level-parallel 2D eroders, per-side base levels on fixed borders, sediment
tracking and the 1D lake treatments. A runoff of 0.7 on non-square cells
makes the water flux and the drainage area round differently, so each must
come from its own stock accumulation. And pin the refusals: a configuration
with an ice device, and a bed (or 1D head) that rises above zELA.
"""
import numpy as np
import pytest

from siim.siim1d import siim as siim1d
from siim.siim2d import siim as siim2d

NO_ICE = 1e5   # zELA (m), out of the bed's reach


def _outputs(m):
    """Every ``*_out`` array of a run."""
    return {k: v for k, v in vars(m).items()
            if k.endswith('_out') and isinstance(v, np.ndarray)}


def _assert_identical(stock, fluvial):
    a, b = _outputs(stock), _outputs(fluvial)
    assert a.keys() == b.keys()
    for name in a:
        np.testing.assert_array_equal(b[name], a[name], err_msg=f"{name} differs")


def _cfg2d(**ov):
    base = dict(
        mode='B', flow_routing='single', zELA=NO_ICE, U=1e-3, P=0.7, Ko=2e-6,
        n=1, D=1e-2, Lx=1.5e4, Ly=1.3e4, nx=31, ny=27, seed=3, T=2e4, nt=21,
        nt_out=5, initial_max_elevation=800, progress_bar=False)
    base.update(ov)
    return base


def _cfg1d(**ov):
    base = dict(mode='B', zELA=NO_ICE, U=1e-3, P=0.7, Ko=1e-6, n=1, L=2e4,
                nx=201, T=1e5, nt=101, nt_out=5, progress_bar=False)
    base.update(ov)
    return base


@pytest.mark.parametrize("case", {
    'power': {},
    'coulomb': dict(sliding_law='coulomb', tau_c=1.2e5),
    'linear': dict(sliding_law='eff-exp', nu=1),
    'serial': dict(parallel_erode=False),
    'fixed-bl-sediment': dict(boundary_status=['fixed_value'] * 4,
                              bl={'left': 0.0, 'right': 50.0, 'bottom': -20.0, 'top': 10.0},
                              track_sediment='both'),
    'two-passes': dict(inner_damping='omega', inner_relax=0.5, inner_passes=2),
}.items(), ids=lambda c: c[0])
@pytest.mark.pin
def test_fluvial_only_2d_bit_for_bit(case):
    cfg = _cfg2d(**case[1])
    stock = siim2d(cfg); stock.run()
    fluvial = siim2d(dict(cfg, fluvial_only=True)); fluvial.run()
    assert stock.H_out.max() == 0.0, "precondition: no ice"
    assert stock.erosion_rate_out.max() > 0.0, "precondition: the bed erodes"
    _assert_identical(stock, fluvial)
    s, f = stock.restart_state(), fluvial.restart_state()
    assert s.keys() == f.keys()
    for key in s:
        if isinstance(s[key], np.ndarray):
            np.testing.assert_array_equal(f[key], s[key], err_msg=f"restart {key} differs")


@pytest.mark.parametrize("case", {
    'power': {},
    'coulomb': dict(sliding_law='coulomb', lambda_c=1e3),
    'linear': dict(sliding_law='eff-exp', n=1, nu=1),
    'grounded': dict(floating_termini=False),
    'two-sided': dict(right_bc='base_level'),
}.items(), ids=lambda c: c[0])
@pytest.mark.pin
def test_fluvial_only_1d_bit_for_bit(case):
    cfg = _cfg1d(**case[1])
    stock = siim1d(cfg); stock.run()
    fluvial = siim1d(dict(cfg, fluvial_only=True)); fluvial.run()
    assert stock.H_out[:, 1:].max() == 0.0, "precondition: no ice"
    assert stock.erosion_rate_out.max() > 0.0, "precondition: the bed erodes"
    _assert_identical(stock, fluvial)


@pytest.mark.parametrize("model, cfg, match", [
    (siim2d, _cfg2d(mode='C', fluvial_only=True), 'no carve'),
    (siim2d, _cfg2d(flexure=True, fluvial_only=True), 'no flexure'),
    (siim2d, _cfg2d(zELA=500.0, fluvial_only=True), 'above zELA'),
    (siim1d, _cfg1d(mode='A', fluvial_only=True), "mode='B'"),
    (siim1d, _cfg1d(zELA=500.0, fluvial_only=True), 'above zELA'),
], ids=['2d-carve', '2d-flexure', '2d-bed-above-ela', '1d-mode-a', '1d-bed-above-ela'])
def test_fluvial_only_refuses(model, cfg, match):
    with pytest.raises(ValueError, match=match):
        model(cfg).run()


def test_fluvial_only_2d_checks_every_step():
    """A flat 100 m bed lifted 10 m a step past a zELA at 150 m: refused on
    the step it rises above zELA, not only on the initial bed."""
    bed = np.full((27, 31), 100.0)
    cfg = _cfg2d(initial_topography=bed, noise_amplitude=0.0, zELA=150.0,
                 U=1e-2, Ko=0.0, D=0.0, fluvial_only=True)
    with pytest.raises(ValueError, match='above zELA = 150 m at step [1-9]'):
        siim2d(cfg).run()


def test_fluvial_only_1d_checks_the_extrapolated_head():
    """One-sided 1D profile with zELA above every node but below the head
    the flux solve extrapolates past the divide: stock siim grows ice there,
    so fluvial_only refuses it."""
    m = siim1d(_cfg1d())
    m.initialize_simulation()
    top, head = float(np.max(m.z)), m._flux_head_elevation()
    assert head > top, "precondition: the head stands above the profile"
    cfg = _cfg1d(zELA=0.5 * (top + head))
    stock = siim1d(cfg); stock.run()
    assert stock.H_out[:, 1:].max() > 0.0, "precondition: stock siim grows ice"
    with pytest.raises(ValueError, match='above zELA'):
        siim1d(dict(cfg, fluvial_only=True)).run()


@pytest.mark.pin
def test_fluvial_only_2d_adaptive_restart_state():
    """Started from a damping state the ice left behind (w < 1, a nonzero
    previous move), the run ends on the stock run's damping state."""
    cfg = _cfg2d(inner_damping='adaptive', inner_passes=2)
    first = siim2d(cfg); first.run()
    state = first.restart_state()
    state['damping_weight'] = np.full_like(state['damping_weight'], 0.3)
    state['damping_prev_move'] = np.full_like(state['damping_prev_move'], 1.0)
    stock = siim2d(dict(cfg, state=state, noise_amplitude=0.0)); stock.run()
    fluvial = siim2d(dict(cfg, state=state, noise_amplitude=0.0, fluvial_only=True))
    fluvial.run()
    _assert_identical(stock, fluvial)
    s, f = stock.restart_state(), fluvial.restart_state()
    for key in ('topography', 'damping_weight', 'damping_prev_move'):
        np.testing.assert_array_equal(f[key], s[key], err_msg=f"restart {key} differs")
