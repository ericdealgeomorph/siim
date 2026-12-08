"""Regression tests for the coulomb H-closure at an adverse bed step (audit B7).

For a < 0 (overdeepening / adverse step) with low ice flux, the pole-far
initial guess fell below the domain wall H_min = -a, got clipped to the wall,
and the first Newton step from the wall was astronomical; the halving line
search then died and the solver returned the wall (an exactly flat ice surface
with zero glacial erosion for the step). The fix mirrors the eff-exp / power
siblings' wall-aware initial guess. These tests pin the solver against a brentq
oracle on the exact closure residual.

The last test pins both Coulomb thickness solvers, the slope form and the
joint form, to a 60-digit root of the equation each docstring states.
"""

import os
import sys
from decimal import Decimal, localcontext

import numpy as np
import pytest
from scipy.optimize import brentq

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from siim import constants as C
from siim._core.solvers import (_diag_solve_coulomb_H_newton, _modeb_closure_coulomb,
                                _solve_ice_thickness_coulomb)

# The finder's regime: coulomb defaults with alpha_g=10 (the default until
# 2026-07-02) pinned explicitly so the brentq-oracle numbers stay valid.
CG = C.cg_prefactor(alpha_g=10.0)
RHO_G_G = C.RHO_ICE_G
TAU_C = C.TAU_C
LAMBDA_C = C.LAMBDA_C
CLAMP = C.COULOMB_CLAMP
HC = 1.5


def _solver_resid(G, a, K_c, lam_c, beta):
    """Residual of the closure the solver actually solves (in G = hc*H space):
    G^5 (G+a)^3 (G + lam_c/(1 - phi^3)) = K_c, phi = beta G (G+a)."""
    phi = beta * G * (G + a)
    return G**5 * (G + a)**3 * (G + lam_c / (1.0 - phi**3)) - K_c


def _oracle_H(a, qi, L):
    """brentq root of the closure (independent of the Newton solver), in mean
    depth H = G/hc. Mirrors the rescaling _modeb_closure_coulomb applies."""
    hc6 = HC**6
    lam_cc = HC * LAMBDA_C
    K_c = qi * L**3 / CG
    beta = RHO_G_G / (TAU_C * L)
    Ks, bs = hc6 * K_c, beta / HC
    target = 1.0 - CLAMP
    H_safe = 0.5 * (-a + np.sqrt(a * a + 4.0 * target / bs))
    lo, hi = -a + 1e-9, H_safe * (1.0 - 1e-9)
    G = brentq(_solver_resid, lo, hi, args=(a, Ks, lam_cc, bs),
               xtol=1e-11, maxiter=300)
    return G / HC, (Ks, lam_cc, bs)


def test_coulomb_wall_clipped_matches_oracle():
    """The finder's confirmed case: a=-150, qi=1e4, L=50, hc=1.5. Without the
    fix the solver returns the wall H = -a/hc = 100.0; the true root is
    ~100.5210."""
    a, qi, L = -150.0, 1e4, 50.0
    H_true, _ = _oracle_H(a, qi, L)
    H_ret = _modeb_closure_coulomb(False, a, qi, L, HC, CG,
                                   LAMBDA_C, TAU_C, RHO_G_G, CLAMP)
    assert H_true == pytest.approx(100.5210, abs=1e-3)     # sanity vs the finding
    assert H_ret == pytest.approx(H_true, rel=1e-8)
    assert H_ret > -a / HC + 0.1, "solver stuck at the flat-surface wall"


@pytest.mark.parametrize("a", [-50.0, -80.0, -120.0, -150.0, -200.0])
@pytest.mark.parametrize("L", [25.0, 50.0, 100.0, 200.0])
@pytest.mark.parametrize("qi", [1e1, 1e2, 1e3, 1e4])
def test_coulomb_wall_clipped_sweep_residuals(a, L, qi):
    """A sweep of low-flux adverse-step (wall-clipping-prone) configs: the
    returned H must satisfy the closure residual, not sit at the wall."""
    H_true, (Ks, lam_cc, bs) = _oracle_H(a, qi, L)
    H_ret = _modeb_closure_coulomb(False, a, qi, L, HC, CG,
                                   LAMBDA_C, TAU_C, RHO_G_G, CLAMP)
    assert H_ret == pytest.approx(H_true, rel=1e-7)
    # |residual| at the returned root, in G space, relative to K_c.
    resid = _solver_resid(H_ret * HC, a, Ks, lam_cc, bs)
    assert abs(resid) <= 1e-6 * Ks


def _bisect(f, lo, hi):
    """Root of an increasing ``f`` on ``(lo, hi)``: 200 halvings, returned as a float."""
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    return float((lo + hi) / 2)


def _slope_root(D, a, lam):
    """The slope form's equation H*(H + lam/(1 - a*H^3))^(1/5) = D on
    (0, a^(-1/3)), at 60 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        D, a, lam = Decimal(D), Decimal(a), Decimal(lam)
        fifth = Decimal(1) / 5

        def f(H):
            q = 1 - a * H ** 3
            return Decimal(1) if q <= 0 else H * (H + lam / q) ** fifth - D   # past the pole: above
        return _bisect(f, Decimal(0), (1 / a) ** (Decimal(1) / 3))


def _joint_root(a, K, lam, beta):
    """The joint form's equation H^5 (H+a)^3 (H + lam/(1 - phi^3)) = K,
    phi = beta*H*(H+a), on (max(0, -a), the pole phi = 1), at 60 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        a, K, lam, beta = (Decimal(v) for v in (a, K, lam, beta))

        def f(H):
            phi = beta * H * (H + a)
            if phi >= 1:
                return Decimal(1)                                        # past the pole: above
            return H ** 5 * (H + a) ** 3 * (H + lam / (1 - phi ** 3)) - K
        return _bisect(f, max(Decimal(0), -a), (-a + (a * a + 4 / beta).sqrt()) / 2)


@pytest.mark.pin
@pytest.mark.parametrize("form", ["slope", "joint"])
def test_coulomb_thickness_solvers_return_the_exact_root(form):
    """The slope form (``_solve_ice_thickness_coulomb``) and the joint form
    (``_diag_solve_coulomb_H_newton``) return the root of the equation their
    docstrings state to 1e-11 relative on glacier-scale inputs, from a cold
    start, a warm guess on either side of the root (both inside the bracket,
    so neither falls back to cold), a guess just above the wall (H = 0, or -a
    under an adverse step) and one just below the pole.
    The oracle bisects that equation at 60 digits, not the solvers' pole-free
    polynomial."""
    rng = np.random.default_rng(2612)
    cg, hc = C.cg_prefactor(), C.HC_OVER_H
    tau_ratio = []                                  # tau/tau_c at the root
    for _ in range(32):
        qi, S = 10 ** rng.uniform(5.0, 8.5), 10 ** rng.uniform(-2.5, -0.5)
        L, a = rng.choice([100.0, 250.0, 1000.0]), rng.uniform(-30.0, 30.0)
        lam = rng.choice([10.0, 100.0, 1000.0])
        D, a3 = (qi / (cg * S ** 3)) ** 0.2, (C.RHO_ICE_G * S / C.TAU_C) ** 3
        K, lam_h, beta = hc ** 6 * qi * L ** 3 / cg, hc * lam, C.RHO_ICE_G / (C.TAU_C * L) / hc
        if form == "slope":
            args = (D, a3, lam)
            root = _slope_root(D, a3, lam)
            wall, pole = 0.0, a3 ** (-1.0 / 3.0)
            tau_ratio.append(root / pole)
        else:
            args = (a, K, lam_h, beta)
            root = _joint_root(a, K, lam_h, beta)
            wall, pole = max(0.0, -a), 0.5 * (-a + np.sqrt(a * a + 4.0 / beta))
            tau_ratio.append(beta * root * (root + a))
        top = pole * (1.0 - 1e-9)                   # inside the bracket, beside the pole
        guesses = {"cold": np.nan,
                   "warm below": wall + rng.uniform(0.5, 1.0) * (root - wall),
                   "warm above": root + rng.uniform(0.0, 1.0) * (top - root),
                   "wall": wall + 1e-6 * (root - wall), "pole": top}
        for kind, H0 in guesses.items():
            if form == "slope":
                H = _solve_ice_thickness_coulomb(D, a3, lam, CLAMP, H0=H0)
            else:
                H = _diag_solve_coulomb_H_newton(a, K, lam_h, beta, CLAMP, H0=H0)
            assert abs(H - root) <= 1e-11 * root, (form, kind, args, H0, H, root)
    # the sample reaches from well below the yield stress to beside it
    assert min(tau_ratio) < 0.9 and max(tau_ratio) > 0.999, tau_ratio


@pytest.mark.pin
def test_coulomb_joint_solver_keeps_the_clamp_at_a_km_scale_step():
    """A 4 km bed step over a 50 m cell: -a + sqrt(a^2 + 4/beta) cancels
    there, and a bracket end computed that way rounds onto the pole. With a
    flux whose root lies beyond the clamp the solver still returns H with
    1 - phi >= clamp; with a moderate flux it returns the root."""
    a, L = 4000.0, 50.0
    beta = C.RHO_ICE_G / (C.TAU_C * L) / C.HC_OVER_H
    lam = C.HC_OVER_H * C.LAMBDA_C

    def one_minus_phi(H):
        with localcontext() as ctx:
            ctx.prec = 60
            return float(1 - Decimal(beta) * Decimal(H) * (Decimal(H) + Decimal(a)))

    H = _diag_solve_coulomb_H_newton(a, 1e40, lam, beta, CLAMP)
    assert 0.99 * CLAMP <= one_minus_phi(H) <= 1.01 * CLAMP, one_minus_phi(H)
    K = 1e22
    root = _joint_root(a, K, lam, beta)
    for H0 in (np.nan, 0.5 * root, 0.5 * (root + H)):
        Hs = _diag_solve_coulomb_H_newton(a, K, lam, beta, CLAMP, H0=H0)
        assert abs(Hs - root) <= 1e-11 * root, (H0, Hs, root)
