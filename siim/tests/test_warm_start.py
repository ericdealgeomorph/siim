"""Solver warm starts (``warm_start``, default ``constants.WARM_START``).

Three warm starts, each keeping its solver's cold stopping rule:

- thickness: the mode-B walk closures (1D, 2D SFR and D-inf) start from the
  incoming H, lifted toward the root's upper side
  (:func:`siim._core.solvers._warm_lift`); 1D mode A's Coulomb H starts from
  the previous step's H and the Coulomb erosion Newton's inner H solve from
  the previous residual's, in 2D the first from the walk's H (both
  :func:`_solve_ice_thickness_coulomb_K`);
- erosion, 1D Coulomb only: the Newton starts at ``z_o - E_prev*dt``.

For each: the warm solve lands on the cold root within the solver's
tolerance, in fewer iterations over a sample of nearby previous solutions; a
guess the solver cannot use (NaN, outside the bracket or safe interval, or on
the root's wrong side) is the cold solve bit for bit. ``warm_start=False``
hands every kernel the cold arguments, so it is the cold path bit for bit.
"""
import numpy as np
import pytest

from siim import constants as C
from siim._core.solvers import (_diag_solve_coulomb_H_newton, _diag_solve_power_H_newton,
                                _solve_ice_thickness_coulomb, _solver_glacial_coulomb)

_CG, _HC = C.cg_prefactor(), C.HC_OVER_H
_LAMBDA_C = 1e3


def _iters(f, *args, cap, **kw):
    """(iterations, result): the smallest ``max_iter`` that returns the full
    solve's result (a solver returns its current iterate when it runs out)."""
    full = f(*args, max_iter=cap, **kw)
    for k in range(1, cap + 1):
        if f(*args, max_iter=k, **kw) == full:
            return k, full
    raise AssertionError('unreachable: max_iter=cap is the full solve')


def _cases(n=120, seed=2611):
    """Glacier-scale closure inputs: ice flux (m^3/yr), cell length (m), the
    bed's height above the receiver surface a (m) and a surface slope."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield (10 ** rng.uniform(5.0, 8.5), rng.choice([100.0, 250.0, 1000.0]),
               rng.uniform(-30.0, 30.0), 10 ** rng.uniform(-2.5, -0.5))


def _power_closure(qi, L, a, lam=300.0):
    return (a, _HC ** 6 * qi * L ** 3 / _CG, (_HC * lam) ** 2)


def _coulomb_closure(qi, L, a):
    return (a, _HC ** 6 * qi * L ** 3 / _CG, _HC * _LAMBDA_C,
            C.RHO_ICE_G / (C.TAU_C * L) / _HC, C.COULOMB_CLAMP)


def _coulomb_H(qi, S):
    return ((qi / (_CG * S ** 3)) ** 0.2, (C.RHO_ICE_G * S / C.TAU_C) ** 3, _LAMBDA_C,
            C.COULOMB_CLAMP)


def _coulomb_erosion(qi, S, dx=500.0, dt=1e3, zr=1000.0):
    ell, t = C.NU / 2.0, 0.6 * C.NU
    A_pre = C.CE * (_CG ** 0.4 / C.ALPHA_G) ** ell * dt / dx ** t * qi ** (0.6 * ell)
    return (zr + S * dx, zr, qi, A_pre, ell, t, _CG, C.RHO_ICE_G, C.TAU_C, _LAMBDA_C, dx,
            C.COULOMB_CLAMP)


@pytest.mark.parametrize('kind', ['power_closure', 'coulomb_closure', 'coulomb_H'])
def test_thickness_warm_start_is_the_cold_root_in_fewer_iterations(kind):
    """The H solves started from the root of a neighbouring problem (1 % more
    flux or slope: a previous step's or residual's H) return the cold root to
    the solver's tolerance, in fewer iterations summed over the sample; a NaN
    guess is the cold solve bit for bit."""
    n_cold = n_warm = 0
    for qi, L, a, S in _cases():
        if kind == 'power_closure':
            f, args, cap = _diag_solve_power_H_newton, _power_closure(qi, L, a), 80
            prev = f(*_power_closure(qi * 1.01, L, a))
        elif kind == 'coulomb_closure':
            f, args, cap = _diag_solve_coulomb_H_newton, _coulomb_closure(qi, L, a), 80
            prev = f(*_coulomb_closure(qi * 1.01, L, a))
        else:
            f, args, cap = _solve_ice_thickness_coulomb, _coulomb_H(qi, S), 100
            prev = f(*_coulomb_H(qi, S * 1.01))
        kc, Hc = _iters(f, *args, cap=cap)
        kw, Hw = _iters(f, *args, cap=cap, H0=prev)
        assert Hc > 0.0
        assert abs(Hw - Hc) <= 1e-9 * Hc, (kind, qi, L, a, S, Hc, Hw)
        assert f(*args, H0=np.nan) == f(*args)
        n_cold += kc
        n_warm += kw
    assert n_warm < n_cold, (kind, n_warm, n_cold)


@pytest.mark.pin
@pytest.mark.parametrize('kind', ['power_closure', 'coulomb_closure'])
def test_closure_guess_below_the_root_falls_back_to_cold(kind):
    """A lifted guess on the root's lower side (f < 0, where Newton toward the
    wall can cycle) is dropped for the cold start: the cold solve bit for bit,
    one residual later (power) or two (Coulomb: the guess itself, then the
    lifted one)."""
    for qi, L, a, _S in _cases(40):
        if kind == 'power_closure':
            f, args = _diag_solve_power_H_newton, _power_closure(qi, L, a)
        else:
            f, args = _diag_solve_coulomb_H_newton, _coulomb_closure(qi, L, a)
        H = f(*args)
        wall = max(0.0, -a)
        low = wall + 0.5 * (H - wall)                 # lifted 1 %: still below the root
        assert f(*args, H0=low) == H


def test_coulomb_erosion_warm_start_is_the_cold_root_in_fewer_iterations():
    """1D Coulomb's erosion Newton started at z_o - E_prev*dt (here a previous
    rate 2 % off) returns the cold root within its tolerance
    epsilon*(1 + |z_o|), in fewer iterations summed over the sample; a guess
    outside the open bracket (z_o itself, the zero-rate first step; below the
    receiver; NaN) is the cold solve bit for bit. warm_H (the inner H solves
    from the previous residual's) moves the root within the same tolerance."""
    n_cold = n_warm = 0
    for qi, _L, _a, S in _cases():
        args = _coulomb_erosion(qi, S)
        zo, zr = args[0], args[1]
        tol = 1e-8 * (1.0 + abs(zo))
        kc, zc = _iters(_solver_glacial_coulomb, *args, cap=50)
        kw, zw = _iters(_solver_glacial_coulomb, *args, cap=50, z0=zo - 1.02 * (zo - zc))
        assert abs(zw - zc) <= tol
        assert abs(_solver_glacial_coulomb(*args, warm_H=True) - zc) <= tol
        for z0 in (zo, zr - 1.0, np.nan):
            assert _solver_glacial_coulomb(*args, z0=z0) == zc
        assert _solver_glacial_coulomb(*args, z0=np.nan, warm_H=False) == zc
        n_cold += kc
        n_warm += kw
    assert n_warm < n_cold, (n_warm, n_cold)


# ---------------------------------------------------------------------------
# The models: warm_start reaches the kernels, False as the cold arguments.
# ---------------------------------------------------------------------------
_PHYS_1D = dict(U=1e-3, zELA=300.0, P=1.0, beta=1e-2, Ko=1e-6, n=1, ce=1e-5, nu=2,
                alpha_g=5.0, sliding_law='coulomb', lambda_c=_LAMBDA_C, L=2e4, nx=101,
                T=2e4, nt=21, nt_out=2, progress_bar=False)


def _record(monkeypatch, module, name, calls):
    fn = getattr(module, name)

    def rec(*args, **kw):
        calls.append((name, kw))
        return fn(*args, **kw)
    monkeypatch.setattr(module, name, rec)


@pytest.mark.pin
@pytest.mark.parametrize('mode', ['A', 'B'])
def test_1d_warm_start_reaches_the_kernels(monkeypatch, mode):
    """siim1d hands the Coulomb kernels the warm arguments (the previous H,
    the previous erosion rate, warm_H) under warm_start=True and the cold ones
    (None, None, False) under False; the two runs agree to solver tolerance."""
    import siim.siim1d as s1
    out = {}
    for warm in (True, False):
        calls = []
        for name in ('_coulomb_erode', '_diag_walk', '_solve_ice_thickness_coulomb_vec'):
            _record(monkeypatch, s1, name, calls)
        m = s1.siim(dict(_PHYS_1D, mode=mode, warm_start=warm))
        m.run()
        assert (m.H > 0).any()
        names = {c[0] for c in calls}
        assert names == {'_coulomb_erode', '_solve_ice_thickness_coulomb_vec' if mode == 'A'
                         else '_diag_walk'}
        for name, kw in calls:
            if name == '_coulomb_erode':
                assert kw['warm_H'] is warm and (kw['E_prev'] is not None) is warm
            elif name == '_diag_walk':
                assert kw['warm_H'] is warm
            else:
                assert (kw['H0_arr'] is not None) is warm
        out[warm] = m.zb.copy(), m.H.copy()
        monkeypatch.undo()
    assert np.abs(out[True][0] - out[False][0]).max() < 1e-6
    assert np.abs(out[True][1] - out[False][1]).max() < 1e-6


@pytest.mark.pin
@pytest.mark.parametrize('routing', ['single', 'mfd'])
def test_2d_warm_start_reaches_the_kernel(monkeypatch, routing):
    """siim2d's driver hands the mode-B kernel its warm_start; the two runs
    agree to solver tolerance (Coulomb, the law with every 2D warm start)."""
    from siim._core import driver
    from siim.siim2d import siim as siim2d
    from siim.tests.test_parallel_erode import _cfg
    out = {}
    for warm in (True, False):
        calls = []
        _record(monkeypatch, driver, 'run_modeB_kernel', calls)
        m = siim2d(_cfg(sliding_law='coulomb', lambda_c=_LAMBDA_C, T=2e4, nt=21, nt_out=2,
                        Lx=1e4, Ly=1e4, nx=21, ny=21, mode='B', flow_routing=routing,
                        warm_start=warm))
        m.run()
        assert calls and {kw['warm_start'] for _name, kw in calls} == {warm}
        out[warm] = m.zb_out[-1].copy(), m.H_out[-1].copy()
        assert (out[warm][1] > 0).any()
        monkeypatch.undo()
    assert np.abs(out[True][0] - out[False][0]).max() < 1e-6
    assert np.abs(out[True][1] - out[False][1]).max() < 1e-6


def test_warm_start_must_be_a_bool():
    from siim.siim1d import siim as siim1d
    from siim.siim2d import siim as siim2d
    for cls in (siim1d, siim2d):
        with pytest.raises(ValueError, match='warm_start must be True or False'):
            cls(dict(warm_start='yes'))


@pytest.mark.adapter
@pytest.mark.parametrize('warm', [True, False])
def test_adapter_applies_the_same_warm_starts(warm):
    """The xsimlab adapter's mode-B kernel takes warm_start too
    (glacial_spl__warm_start): the two drivers stay bit for bit either way."""
    from siim.tests.test_driver_vs_xsimlab import _BASE, _assert_pair
    _assert_pair(dict(_BASE, mode='B', sliding_law='coulomb', lambda_c=_LAMBDA_C,
                      warm_start=warm))
