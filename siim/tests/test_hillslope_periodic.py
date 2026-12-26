"""The hillslope ADI on looped axes (audit #2, #26; ED-174) and closed edges. A
looped axis has no edge: its first and last rows (columns) are neighbours across
the seam and the implicit systems are cyclic (before, a looped edge was a no-flux
wall). A closed row or column takes both half-steps, with no exchange across it."""
import itertools

import numpy as np
import pytest

from siim._core.hillslope import _solve_cyclic_tridiagonal, diffuse
from siim.siim2d import _ibc_from_border_status

_LR_FIXED = _ibc_from_border_status(['fixed_value', 'fixed_value', 'looped', 'looped'])
_TB_FIXED = _ibc_from_border_status(['looped', 'looped', 'fixed_value', 'fixed_value'])
_ALL_FREE = _ibc_from_border_status(['looped'] * 4)


def test_cyclic_tridiagonal_matches_a_dense_solve():
    rng = np.random.default_rng(3)
    n = 9
    lower, upper = -rng.uniform(.1, .5, n), -rng.uniform(.1, .5, n)
    diag = 1.0 - lower - upper + rng.uniform(0., .2, n)
    rhs = rng.normal(size=n)
    A = np.diag(diag) + np.diag(lower[1:], -1) + np.diag(upper[:-1], 1)
    A[0, -1], A[-1, 0] = lower[0], upper[-1]
    got = np.empty(n)
    _solve_cyclic_tridiagonal(lower, diag, upper, rhs, got, n)
    np.testing.assert_allclose(got, np.linalg.solve(A, rhs), rtol=1e-13, atol=1e-13)


@pytest.mark.pin
@pytest.mark.parametrize('wrap', [(True, False), (False, True), (True, True)],
                         ids=['y', 'x', 'xy'])
def test_diffusion_commutes_with_a_seam_shift(wrap):
    """Rolling the surface k cells along a looped axis rolls the diffused
    surface k cells: the seam is invisible (it was a no-flux wall)."""
    rng = np.random.default_rng(5)
    ny, nx = 13, 16
    z = rng.uniform(0., 1000., (ny, nx))
    kd = rng.uniform(.5, 2., (ny, nx))
    ibc = _ALL_FREE if wrap == (True, True) else (_LR_FIXED if wrap[0] else _TB_FIXED)

    def run(z_, kd_):
        return diffuse(z_, kd_, 2e3, nx, ny, 15e3, 12e3, ibc, *wrap)

    base = run(z, kd)
    for axis, looped in enumerate(wrap):
        if looped:
            for k in (1, 5):
                np.testing.assert_allclose(run(np.roll(z, k, axis), np.roll(kd, k, axis)),
                                           np.roll(base, k, axis), rtol=0, atol=1e-9)


def test_periodic_axis_matches_the_dense_adi_and_conserves():
    """A surface that varies along the looped y axis only: the x pass leaves it
    alone (free x edges), so each column is the periodic 1-D ADI pair,
    z' = (I - h L)^-1 (I + h L) z with h = dt/2, exactly; and the column sums
    are conserved."""
    ny, nx, D, dt, dy = 11, 6, 1.5, 4e3, 1e3
    zy = np.sin(2 * np.pi * np.arange(ny) / ny) * 300 + np.arange(ny) % 3 * 40.
    z = np.repeat(zy[:, None], nx, axis=1)
    got = diffuse(z, D, dt, nx, ny, (nx - 1) * 1e3, (ny - 1) * dy, _ALL_FREE, True, False)
    a = D * 0.5 * dt / dy ** 2
    L = -2 * np.eye(ny) + np.roll(np.eye(ny), 1, 1) + np.roll(np.eye(ny), -1, 1)
    want = np.linalg.solve(np.eye(ny) - a * L, (np.eye(ny) + a * L) @ zy)
    # gate: the free x edges were frozen, as in the fortran; they diffuse now
    for c in range(nx):
        np.testing.assert_allclose(got[:, c], want, rtol=0, atol=1e-9)
        assert abs(got[:, c].sum() - zy.sum()) < 1e-8


@pytest.mark.pin
def test_closed_side_edges_diffuse_like_the_interior():
    """Free left and right columns were frozen at their starting relief, a
    fortran quirk: with x closed and y looped the step is the exact ADI pair of
    the no-flux operator, and conserves the summed elevation."""
    rng = np.random.default_rng(2)
    ny, nx, D, dt = 9, 11, 0.8, 5e3
    z = rng.uniform(0., 100., (ny, nx))
    a = D * 0.5 * dt / 1e3 ** 2
    Lx = -2 * np.eye(nx) + np.eye(nx, k=1) + np.eye(nx, k=-1)
    Lx[0, 0] = Lx[-1, -1] = -1.0
    Ly = -2 * np.eye(ny) + np.roll(np.eye(ny), 1, 1) + np.roll(np.eye(ny), -1, 1)
    half = np.linalg.solve(np.eye(nx) - a * Lx, ((np.eye(ny) + a * Ly) @ z).T).T
    want = np.linalg.solve(np.eye(ny) - a * Ly, half @ (np.eye(nx) + a * Lx).T)
    got = diffuse(z, D, dt, nx, ny, (nx - 1) * 1e3, (ny - 1) * 1e3, _ALL_FREE, True, False)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
    assert abs(got.sum() - z.sum()) < 1e-9


_AXES = {'fixed': ['fixed_value'] * 2, 'fixed_closed': ['fixed_value', 'core'],
         'closed_fixed': ['core', 'fixed_value'], 'closed': ['core'] * 2, 'looped': ['looped'] * 2}


@pytest.mark.pin
@pytest.mark.parametrize('x, y', itertools.product(_AXES, _AXES))
def test_the_transposed_grid_gives_the_transposed_answer(x, y):
    """Rows and columns are treated alike, corners included. Closed top and
    bottom rows used to miss the first half-step, so they diffused along
    themselves at half strength. (D uniform: the two half-steps then commute.)"""
    ny, nx = 9, 13
    z = np.random.default_rng(1).uniform(0., 1000., (ny, nx))

    def run(z_, x_, y_):
        n_y, n_x = z_.shape
        return diffuse(z_, 1.3, 3e5, n_x, n_y, (n_x - 1) * 1e3, (n_y - 1) * 1e3,
                       _ibc_from_border_status(_AXES[x_] + _AXES[y_]), y_ == 'looped', x_ == 'looped')
    np.testing.assert_allclose(run(z, x, y), run(z.T, y, x).T, rtol=0, atol=1e-11)


@pytest.mark.pin
def test_a_closed_grid_conserves_its_mass():
    ny, nx = 9, 13
    start = z = np.random.default_rng(1).uniform(0., 1000., (ny, nx))
    for _ in range(500):
        z = diffuse(z, 1.3, 3e4, nx, ny, 12e3, 8e3, _ALL_FREE)
    assert abs(z.sum() - start.sum()) < 1e-11 * start.sum()
    assert np.ptp(z) < 0.1 * np.ptp(start)


@pytest.mark.parametrize('kx, ky', [(1, 0), (0, 1), (2, 1)], ids=['x', 'y', 'xy'])
def test_a_cosine_mode_on_a_closed_grid_decays_at_the_analytical_rate(kx, ky):
    """cos(kx pi x/L) cos(ky pi y/L) decays as exp(-D (kx^2 + ky^2) pi^2 t/L^2):
    by one factor on every cell, edges and corners too, and to second order in
    the cell and the step. At half strength the edge along the mode lags."""
    L, D, T = 16e3, 1.0, 1e7
    exact = np.exp(-D * (kx ** 2 + ky ** 2) * (np.pi / L) ** 2 * T)
    errors = []
    for n in (16, 32):
        c = (np.arange(n) + 0.5) / n                       # cell centres; the walls are half a cell out
        start = z = np.cos(ky * np.pi * c)[:, None] * np.cos(kx * np.pi * c)[None]
        for _ in range(n):
            z = diffuse(z, D, T / n, n, n, L - L / n, L - L / n, _ALL_FREE)
        ratio = z / start
        np.testing.assert_allclose(ratio, ratio[n // 2, n // 2], rtol=1e-10)
        errors.append(abs(ratio[0, 0] - exact))
    assert errors[0] < 0.02 * exact and 3.5 < errors[0] / errors[1] < 4.5
