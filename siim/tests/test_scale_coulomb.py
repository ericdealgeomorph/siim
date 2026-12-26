"""The scale-dependent Coulomb sliding law (siim1d, sliding_law='scale-coulomb'):
u_b = u_d (Lambda_c S)^(-3/2) / (1 - (tau/tau_c)^3), closed by
Q = cg S^3 H^6 (1 + phi), phi = u_b/u_d."""
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from siim import constants
from siim._core.solvers import _scale_coulomb_terms, _solve_H_scale_coulomb
from siim.siim1d import siim as siim1d

CG = constants.cg_prefactor(constants.ALPHA_G, constants.AC, constants.RHO_ICE, constants.GRAVITY)
LAM_TAU = 1.35e5 / (constants.RHO_ICE * constants.GRAVITY)
LC, CLAMP = 8.3, 1e-12
BASE = dict(sliding_law='scale-coulomb', xi=5.0 / 9.0, tau_c=1.35e5, mode='A', nx=21,
            L=2000.0, nt=2, T=10.0, progress_bar=False)


def _closure_q(H, S):
    phi = _scale_coulomb_terms(H, S, LC, LAM_TAU, CLAMP)[0]
    return CG * S ** 3 * H ** 6 * (1.0 + phi)


@pytest.mark.parametrize("Q", np.geomspace(1e3, 1e9, 7))
def test_closure_back_substitutes(Q):
    # fixed slope (mode A) and joint (mode B: S = (hc H + a)/L) forms, away from
    # the pole (tau/tau_c < 0.99^(1/3), where the residual is not ill-conditioned)
    def check(H, S):
        if (H * S / LAM_TAU) ** 3 < 0.99:
            assert _closure_q(H, S) == pytest.approx(Q, rel=1e-9)
    for S in np.geomspace(1e-3, 0.2, 6):
        check(_solve_H_scale_coulomb(Q, S, 1.0, 0.0, CG, LC, LAM_TAU, CLAMP), S)
    for a in (-50.0, 0.0, 30.0):
        H = _solve_H_scale_coulomb(Q, a, 100.0, 1.5, CG, LC, LAM_TAU, CLAMP)
        check(H, (1.5 * H + a) / 100.0)


def test_implicit_step_solves_the_erosion_law():
    # one backward-Euler step: z - zo + dt*E(z) = 0 at every icy node, with E
    # rebuilt independently, E = ce (kt ub (Q/Q_XI_REF)^-xi)^ell and
    # kt ub = Q phi/((1 + phi) alpha_g H^2) on the closure's H
    m = siim1d(dict(BASE))
    m.initialize_simulation()
    m.tj = 1
    i = np.arange(m.nx)
    m.z[:] = 500.0 + 0.08 * m.dx * i           # rising to the reflecting divide
    m.locate_divide()
    m.Qg[:] = np.linspace(0.2, 5.0, m.nx) * constants.Q_XI_REF
    m.Qf[:] = m.Qg
    m._toe = None
    np.copyto(m.z_o, m.z)
    m.dt = 1e3
    m.calculate_erosion()
    for j in range(1, m.didx_l + 1):
        S = (m.z[j] - m.z[j - 1]) / m.dx
        H = _solve_H_scale_coulomb(m.Qg[j], S, 1.0, 0.0, m.cg, m.Lambda_c, LAM_TAU, m.coulomb_clamp)
        phi = _scale_coulomb_terms(H, S, m.Lambda_c, LAM_TAU, m.coulomb_clamp)[0]
        kt_ub = m.Qg[j] * phi / ((1.0 + phi) * m.alpha_g * H * H)
        E = m.ce * (kt_ub * (m.Qg[j] / constants.Q_XI_REF) ** (-m.xi)) ** m.ell
        assert E > 0.0
        assert m.z[j] - m.z_o[j] + m.dt * E == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("xi", [0.0, 0.2, 0.45, 5.0 / 9.0, 0.9])
def test_toe_exponent_is_the_steady_toe(xi):
    # -dlnS/dlnQ of kt u_b = V (Q/Q_XI_REF)^xi as Q -> 0, solved for S on the law's own closure
    m = siim1d(dict(BASE, xi=xi))
    assert m.toe_slope_correction is True

    def lnS(q):
        def f(lnS):
            S = np.exp(lnS)
            H = _solve_H_scale_coulomb(q * constants.Q_XI_REF, S, 1.0, 0.0, CG, LC, LAM_TAU, CLAMP)
            phi = _scale_coulomb_terms(H, S, LC, LAM_TAU, CLAMP)[0]
            return np.log(q * constants.Q_XI_REF * phi / ((1.0 + phi) * constants.ALPHA_G * H * H)
                          / (38.0 * q ** xi))
        # ice too gentle slides too slowly, so f rises through 0 from the left
        s = np.linspace(np.log(1e-9), np.log(1e8), 3000)
        v = np.array([f(x) for x in s])
        k = np.flatnonzero((v[:-1] < 0.0) & (v[1:] >= 0.0))[-1]
        return brentq(f, s[k], s[k + 1], xtol=1e-12)
    local = -(lnS(1.1e-9) - lnS(1e-9)) / np.log(1.1)
    assert m.phi_toe == pytest.approx(local, abs=0.01)


@pytest.mark.parametrize("mode", ["A", "B"])
def test_short_run_keeps_the_flux_identity(mode):
    # Q = alpha_g H^2 kt (u_d + u_b) at interior icy nodes after a short run
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = siim1d(dict(BASE, mode=mode, nx=101, L=20e3, T=2e4, nt=201, zELA=700.0))
    m.run()
    ice = (m.H > 0.0) & (m.Qg > 0.0)
    ice[[0, 1, -1]] = False                     # outlet cells copy a neighbour's H
    assert ice.sum() > 10
    kt_ud = m.kt * (2.0 * m.Ac / 5.0) * m.tau ** 3 * m.H
    np.testing.assert_allclose(m.alpha_g * m.H[ice] ** 2 * (kt_ud[ice] + m.ub[ice]),
                               m.Qg[ice], rtol=1e-6)
