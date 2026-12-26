"""Mode-B 1D implicit ice-thickness relaxation (``H_relax_tau``, constants.H_RELAX_TAU).

Backward-Euler on ``tau_H * dH/dt = H_closure(Q_g, S) - H`` solved implicitly
inside ``_diag_walk`` via the exact algebraic rescaling ``a_eff, L_eff``, with
continuous melt where ``Q_g <= 0``. Preserves bit-for-bit invariance when off
(``None`` / ``0.0``) and stabilizes overdeepened toes and bare-ramp glaciation
onset across all four 1D sliding laws, including ``scale-coulomb`` and
``xi > 0``.
"""
import warnings

import numpy as np
import pytest

from siim import constants
from siim._core.params import GlacialParams
from siim._core.skeleton import _diag_walk
from siim._core.solvers import (
    LAW_COULOMB, LAW_EFFEXP, LAW_POWER, LAW_SCALE_COULOMB, _modeb_closure,
)
from siim.siim1d import siim as siim1d


BASE_NB = dict(
    U=1e-3, zELA=1400.0, beta=5e-3, P=1.0, Ko=2e-6, n=1, xo=100.0, k=0.8,
    left_bc='base_level', right_bc='reflecting',
    cap_ice_accumulation=False, flotation_ramp=0.0, progress_bar=False,
)

HG1_CFG = dict(
    **BASE_NB, L=1e5, dx=200.0, T=6e6, nt=12000, nt_out=121,
    sliding_law='scale-coulomb', xi=5.0 / 9.0, ell=2.0, ce=1.1e-6,
    tau_c=1.3e5, Lambda_c=55.5,
    toe_bed_gate=False,   # xi > 0: the steady toe sits on an overdeepening the gate would leave uncorrected
)


def _tail_ptp(arr, frac=0.25):
    i0 = int((1.0 - frac) * arr.size)
    tail = arr[i0:]
    return float(np.nanmax(tail) - np.nanmin(tail)) if np.any(np.isfinite(tail)) else float('nan')


@pytest.mark.pin
@pytest.mark.parametrize("law, xi", [
    ("eff-exp", 0.0),
    ("power", 0.0),
    ("power", 5.0 / 9.0),
    ("coulomb", 0.0),
    ("coulomb", 5.0 / 9.0),
    ("scale-coulomb", 0.0),
    ("scale-coulomb", 5.0 / 9.0),
])
def test_off_is_bit_for_bit_across_all_laws(law, xi):
    """H_relax_tau=None and 0.0 reproduce the default instantaneous walk bit
    for bit across every 1D sliding law and both xi=0 and xi=5/9."""
    cfg = dict(
        mode='B', sliding_law=law, xi=xi, nx=61, L=1.5e4, T=1e5, nt=201,
        nt_out=11, zELA=900.0, progress_bar=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_def = siim1d(dict(cfg))
        m_none = siim1d(dict(cfg, H_relax_tau=None))
        m_zero = siim1d(dict(cfg, H_relax_tau=0.0))
    m_def.run()
    m_none.run()
    m_zero.run()
    assert m_def.H_relax_tau is None
    assert m_zero.H_relax_tau is None
    for attr in ('z_out', 'zb_out', 'H_out', 'Qg_out', 'tau_out', 'ub_out'):
        np.testing.assert_array_equal(getattr(m_none, attr), getattr(m_def, attr))
        np.testing.assert_array_equal(getattr(m_zero, attr), getattr(m_def, attr))


@pytest.mark.pin
def test_mode_a_allows_none_and_zero_bit_for_bit():
    """Mode A accepts H_relax_tau=None/0.0 bit-for-bit and refuses active values."""
    cfg = dict(
        mode='A', sliding_law='scale-coulomb', xi=5.0 / 9.0, nx=41, L=1e4,
        T=5e4, nt=101, nt_out=11, zELA=900.0, progress_bar=False,
    )
    m0 = siim1d(dict(cfg))
    m1 = siim1d(dict(cfg, H_relax_tau=0.0))
    m0.run()
    m1.run()
    np.testing.assert_array_equal(m1.z_out, m0.z_out)
    np.testing.assert_array_equal(m1.H_out, m0.H_out)


@pytest.mark.parametrize("bad, match", [
    (dict(mode='A', H_relax_tau='auto'), "mode='B'"),
    (dict(mode='A', H_relax_tau=1e5), "mode='B'"),
    (dict(mode='B', H_relax_tau='fast'), "H_relax_tau"),
    (dict(mode='B', H_relax_tau=True), "H_relax_tau"),
    (dict(mode='B', H_relax_tau=False), "H_relax_tau"),
    (dict(mode='B', H_relax_tau=-10.0), "H_relax_tau"),
    (dict(mode='B', H_relax_tau=float('nan')), "H_relax_tau"),
    (dict(mode='B', H_relax_tau=float('inf')), "H_relax_tau"),
])
def test_H_relax_tau_validation(bad, match):
    with pytest.raises(ValueError, match=match):
        siim1d(dict(nx=21, nt=5, progress_bar=False, **bad))


def test_auto_weight_guards_zero_uplift_and_bare_bed():
    """_H_relax_weight returns 1.0 when U == 0 or the bare profile sits below zELA."""
    m_u0 = siim1d(dict(mode='B', U=0.0, nx=21, nt=5, H_relax_tau='auto', progress_bar=False))
    m_u0.initialize_simulation()
    assert m_u0._H_relax_weight() == 1.0

    m_bare = siim1d(dict(mode='B', zELA=5000.0, nx=21, nt=5, H_relax_tau='auto', progress_bar=False))
    m_bare.initialize_simulation()
    m_bare.H[:] = 0.0
    assert m_bare._H_relax_weight() == 1.0


@pytest.mark.pin
@pytest.mark.parametrize("law_code, lam_c", [
    (LAW_EFFEXP, constants.LAMBDA_C),
    (LAW_POWER, constants.LAMBDA_C),
    (LAW_COULOMB, constants.LAMBDA_C),
    (LAW_SCALE_COULOMB, 55.5),
])
def test_diag_walk_implicit_relaxation_residual(law_code, lam_c):
    """One relaxed _diag_walk pass solves H_new = (1-w)*H_old + w*H_closure(Q, S_new)
    to machine/solver accuracy on both positive and overdeepened beds, on both
    flanks, and melts continuously where Qg <= 0."""
    dx = 200.0
    nx = 15
    cg = constants.cg_prefactor()
    hc = constants.HC_OVER_H
    tau_c = 1.3e5
    p = GlacialParams(
        cg=cg, lambda_p=constants.LAMBDA_P, lambda_c=lam_c, tau_c=tau_c,
        coulomb_clamp=constants.COULOMB_CLAMP, rho_g_g=constants.RHO_ICE_G,
        hc_over_H=hc,
    )
    # Two-sided profile with an overdeepened trough on both flanks and bare cells
    zb = np.array([0.0, 40.0, 20.0, 5.0, 60.0, 120.0, 180.0, 240.0,
                   180.0, 120.0, 60.0, 5.0, 20.0, 40.0, 0.0])
    Qg = np.array([0.0, 0.0, 0.0, 2e7, 5e7, 8e7, 6e7, 2e7,
                   6e7, 8e7, 5e7, 2e7, 0.0, 0.0, 0.0])
    H_old = np.array([0.0, 5.0, 1e-10, 120.0, 180.0, 210.0, 190.0, 150.0,
                      190.0, 210.0, 180.0, 120.0, 1e-10, 5.0, 0.0])
    w = 0.02
    H_new = H_old.copy()
    _diag_walk(zb, Qg, H_new, law_code, p, dx, 7, 8, nx, relax_w=w)

    # Bare cells melt continuously by (1 - w), snapped to 0 below H_RELAX_BARE_H
    assert H_new[1] == pytest.approx((1.0 - w) * H_old[1], rel=1e-14)
    assert H_new[13] == pytest.approx((1.0 - w) * H_old[13], rel=1e-14)
    assert H_new[2] == 0.0
    assert H_new[12] == 0.0

    # Icy interior cells satisfy the exact Backward-Euler implicit closure equation
    zs = zb + hc * H_new
    for i, r in [(3, 2), (4, 3), (5, 4), (6, 5), (7, 6), (8, 9), (9, 10), (10, 11), (11, 12)]:
        S_new = (zs[i] - zs[r]) / dx
        assert S_new > 0.0
        Hc_expected = _modeb_closure(
            law_code, True, S_new, Qg[i], 1.0, 1.0,
            cg, constants.LAMBDA_P, lam_c, tau_c, constants.RHO_ICE_G,
            constants.COULOMB_CLAMP,
        )
        H_expected = (1.0 - w) * H_old[i] + w * Hc_expected
        assert H_new[i] == pytest.approx(H_expected, rel=1e-9)


@pytest.mark.pin
@pytest.mark.slow
@pytest.mark.parametrize("name, extra", [
    ("HG1", {}),
    # its terminus overshoots one cell and comes back at 5 to 6 Myr, so the last quarter needs the longer run
    ("HG2_width_matched", dict(alpha_g=6.5, Lambda_c=33.9, T=12e6, nt=24000)),
    ("HG1_high_bare_IC", dict(initial_topography=2200.0 * np.linspace(0.0, 1.0, 501) ** 2)),
])
def test_scale_coulomb_hg_benchmarks_settle_to_mode_a(name, extra):
    """Tuned V4 HG scale-coulomb (xi=5/9, ell=2) setups explode into a multi-km
    dome in stock mode B; with H_relax_tau='auto' they settle to the exact
    Mode-A steady state."""
    cfg = dict(HG1_CFG, **extra)
    mA = siim1d(dict(cfg, mode='A'))
    mA.run()
    mB = siim1d(dict(cfg, mode='B', H_relax_tau='auto'))
    mB.run()

    assert _tail_ptp(mB.Lt_out[0]) == 0.0
    assert mB.Lt_out[0, -1] == pytest.approx(mA.Lt_out[0, -1], abs=1e-9)
    assert np.max(np.abs(mB.z - mA.z)) < 0.5
    assert np.max(np.abs(mB.erosion_rate[1:] - mB.U)) / mB.U < 2e-2
    # Basal stress matches Mode A closely on the interior icy reach
    icy = (mB.H > 0.0) & (mB.Qg > 0.0)
    icy[[0, -1]] = False
    assert np.median(mB.tau[icy]) == pytest.approx(np.median(mA.tau[icy]), rel=1e-2)


@pytest.mark.pin
@pytest.mark.parametrize("tau_c, Lambda_c", [(135e3, 8.3), (100e3, 8.3)])
def test_scale_coulomb_xi0_cycling_case_settles(tau_c, Lambda_c):
    """Notebook scale-coulomb xi=0 cycling cases settle cleanly to a true
    Mode-B steady state under H_relax_tau='auto'."""
    cfg = dict(
        **BASE_NB, L=5e4, dx=100.0, T=6e6, nt=12000, nt_out=121,
        sliding_law='scale-coulomb', xi=0.0, nu=2.0, ce=1e-5,
        tau_c=tau_c, Lambda_c=Lambda_c,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mB = siim1d(dict(cfg, mode='B', H_relax_tau='auto'))
    mB.run()

    assert _tail_ptp(mB.Lt_out[0]) == 0.0
    assert np.max(np.abs(mB.erosion_rate[1:] - mB.U)) / mB.U < 5e-3
    # Verify H matches the instantaneous closure walk at the settled bed
    Hw = mB.H.copy()
    law_code, p = mB._glacial_params_and_code()
    _diag_walk(mB.zb, mB.Qg, Hw, law_code, p, mB.dx, mB.didx_l, mB.didx_r, mB.nx,
               *(mB._toe or ()), warm_H=False, relax_w=1.0)
    Hw[mB.Qg <= 0.0] = 0.0
    assert np.max(np.abs(mB.H - Hw)) < 0.5


@pytest.mark.pin
@pytest.mark.parametrize("law, extra", [
    ("coulomb", dict(tau_c=135e3)),
    ("power", {}),
])
def test_coulomb_and_power_xi59_settle(law, extra):
    """Notebook coulomb and power at xi=5/9 settle cleanly in mode B with
    H_relax_tau='auto' (both cycle violently or dome-latch in stock mode B)."""
    cfg = dict(
        **BASE_NB, L=5e4, dx=100.0, T=6e6, nt=12000, nt_out=121,
        sliding_law=law, xi=5.0 / 9.0, nu=2.0, ce=1e-5, toe_bed_gate=False, **extra,
    )
    mB = siim1d(dict(cfg, mode='B', H_relax_tau='auto'))
    mB.run()

    assert _tail_ptp(mB.Lt_out[0]) == 0.0
    assert np.max(np.abs(mB.erosion_rate[1:] - mB.U)) / mB.U < 1e-3
    if law == 'coulomb':
        mA = siim1d(dict(cfg, mode='A'))
        mA.run()
        assert mB.Lt_out[0, -1] == pytest.approx(mA.Lt_out[0, -1], abs=1e-9)
        assert np.max(np.abs(mB.z - mA.z)) < 0.1


def test_relaxed_bare_cells_keep_the_walk_melt_under_diffusion():
    """With H_relax_tau on and H_diffusivity > 0, cells with Qg <= 0 hold the
    walk's melt (1 - w) H_old after diffusion: no ice is diffused past the
    terminus."""
    m = siim1d(dict(mode="B", nx=81, L=4e4, nt=2, T=1.0, zELA=500.0, H_relax_tau=1e4,
                    H_diffusivity=1e4, progress_bar=False))
    m.initialize_simulation()
    m.locate_divide()
    m.calculate_ice_flux()
    bare = m.Qg <= 0.0
    assert bare.any() and (~bare).any()
    m.H = np.full(m.nx, 50.0)
    w = m._H_relax_weight()
    assert 0.0 < w < 1.0
    m.calculate_ice_thickness()
    np.testing.assert_allclose(m.H[bare], (1.0 - w) * 50.0, rtol=1e-12)
