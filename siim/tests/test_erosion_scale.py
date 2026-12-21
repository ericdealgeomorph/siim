"""The erosion law's scale exponent xi: Eg = ce (kt ub (Qg/Q_XI_REF)^-xi)^ell
(power and Coulomb sliding laws, 1D). xi = 0 is the standard law."""
import numpy as np
import pytest
from siim import constants
from siim.siim1d import siim as siim1d

XI = 5.0 / 9.0
BASE = dict(mode='A', nx=21, L=2000.0, nt=2, T=10.0, progress_bar=False)


def _one_step(law, xi, ce, q):
    """One implicit erosion step on a ridge with uniform ice flux q*Q_XI_REF."""
    m = siim1d(dict(BASE, sliding_law=law, xi=xi, ce=ce))
    m.initialize_simulation()
    m.tj = 1
    i = np.arange(m.nx)
    m.z[:] = 100.0 + 0.05 * m.dx * np.minimum(i, m.nx - 1 - i)
    m.locate_divide()
    m.Qg[:] = q * constants.Q_XI_REF
    m.Qf[:] = m.Qg
    m.H[:] = 100.0
    m._toe = None
    np.copyto(m.z_o, m.z)
    m.calculate_erosion()
    return m.erosion_rate.copy(), m.ell


@pytest.mark.parametrize("law", ["power", "coulomb"])
def test_scale_term_is_a_flux_power_on_ce(law):
    # at uniform flux q*Q_XI_REF the scale term is the constant factor
    # q^(-xi*ell) on ce: the same step as xi = 0 with that ce
    q = 30.0
    E_xi, ell = _one_step(law, XI, constants.CE, q)
    E_0, _ = _one_step(law, 0.0, constants.CE * q ** (-XI * ell), q)
    assert np.any(E_xi > 0.0)
    np.testing.assert_allclose(E_xi, E_0, rtol=1e-9, atol=0.0)


def test_analytical_and_toe_exponents_follow_xi():
    m0 = siim1d(dict(BASE, sliding_law='coulomb'))
    m = siim1d(dict(BASE, sliding_law='coulomb', xi=XI))
    # saturated Coulomb: mu = ell (1 - xi), phi = (1 - xi)/2
    assert m.analytical.mu == pytest.approx(m.ell * (1.0 - XI))
    assert m.analytical.phi == pytest.approx((1.0 - XI) / 2.0)
    assert m.analytical.Co == pytest.approx(
        m0.analytical.Co * constants.Q_XI_REF ** (XI * m.ell))
    # thin-ice toe: E ~ Q^(3 ell/5 - xi ell) S^(6 ell/5)
    assert m.phi_toe == pytest.approx(0.5 - 5.0 * XI / 6.0)
    assert siim1d(dict(BASE, sliding_law='power', xi=XI)).phi_toe == pytest.approx(
        1.0 / 3.0 - 2.0 * XI / 3.0)


@pytest.mark.parametrize("law, xi", [("eff-exp", XI), ("coulomb", 1.0), ("power", -0.1),
                                     ("coulomb", float("nan"))])
def test_xi_refused_outside_its_domain(law, xi):
    with pytest.raises(ValueError, match="xi"):
        siim1d(dict(BASE, sliding_law=law, xi=xi))
