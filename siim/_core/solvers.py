"""Shared scalar Newton solvers and ice-thickness closures for the siim
numerical core.

Single canonical home for the per-law scalar kernels that the 1D profile model
(:mod:`siim.siim1d`) and the 2D step skeletons (:mod:`siim._core.skeleton`)
both consume. These were previously maintained as duplicate copies in the 1D
and 2D modules; they are verified identical in executable logic and unified
here so a fix lands once. numpy/numba only -- no model, fastscape or matplotlib imports,
so the numerical core stays importable without the fastscape stack.

All public entry points are ``@numba.njit(cache=True)`` and topology-agnostic:
scalar (or small fixed-size) inputs, called per-node by the skeleton kernels.
The ``_*_func`` / ``_dz*_func`` helpers are the per-law residuals and their
derivatives used by the bracketed Newton iterations. The one plain-numpy
entry point, :func:`ice_speeds`, runs those closures backwards on stored
output (post-hoc ice speed for display).
"""
import math

import numba
import numpy as np

from ..constants import RHO_ICE_G, WARM_LIFT, cg_prefactor

# Sliding-law dispatch codes for the law_code skeleton kernels (one real-file
# @njit kernel per mode x routing branches on these; per-law physics lives in
# the helpers below). The integer switch keeps cache=True working where a
# closure factory / exec templating cannot (see core_rewrite_plan.md step 0).
LAW_EFFEXP = 0
LAW_POWER = 1
LAW_COULOMB = 2
LAW_SCALE_COULOMB = 3   # 1D only (siim1d)


@numba.njit(cache=True)
def _solve_ice_thickness_power_analytical(D, lambda_p):
    """Closed-form root of x^3 + lambda_p^2 x^2 - lambda_p^2 D^4 = 0 with x = H^2.
    Equivalent to solving H*(1 + (H/lambda_p)^2)^(1/4) = D, but with no iteration.
    Picks the unique positive real root via Cardano (single-root regime) or trig
    form (three-real-roots regime)."""
    if D <= 0.0 or not math.isfinite(D):
        return 0.0
    lambda_p2 = lambda_p * lambda_p
    a  = lambda_p2 / 3.0
    b  = 0.5 * lambda_p2 * D**4
    a3 = a * a * a
    disc = b * (b - 2.0 * a3)         # factored form, stable near b ≈ 2a^3
    if disc >= 0.0:                   # single real root — Cardano
        D1 = math.sqrt(disc)
        u  = (b - a3 + D1) ** (1.0 / 3.0)
        y  = u + a * a / u            # = cbrt(b - a^3 + D1) + cbrt(b - a^3 - D1), no cancellation
    else:                             # three real roots — trig form, k=0 is the positive one
        arg = b / a3 - 1.0
        if arg < -1.0: arg = -1.0
        if arg >  1.0: arg =  1.0
        theta = math.acos(arg) / 3.0
        y = 2.0 * a * math.cos(theta)
    # m10 (WON'T-FIX): x = y - a cancels catastrophically for D -> 0 in the trig
    # branch (y -> a), but the returned H is then capped at ~lambda_p*sqrt(eps/3)
    # ~ 2.6 um at defaults, where the rheology factor 1+(H/lambda_p)^2 differs
    # from 1 by ~1e-17 — no physical consequence at any plausible parameter.
    x = y - a
    if x < 0.0:                       # guard FP undershoot when H is tiny
        x = 0.0
    return math.sqrt(x)

@numba.njit(cache=True, inline='always')
def _bracketed_H_step(H, R, dR, lo, hi):
    """One step of the Coulomb thickness solvers' bracketed Newton, on a
    residual ``R`` that is negative below the root and positive above it: the
    sign of ``R`` moves that end of ``(lo, hi)`` to ``H``; the Newton step is
    taken when it lands strictly inside, else the midpoint. Returns
    ``(H, lo, hi, done)``, ``done`` once the bracket has closed to adjacent
    floats."""
    if R > 0.0:
        hi = H
    else:
        lo = H
    if dR > 0.0:
        H_new = H - R / dR
        if lo < H_new < hi:
            return H_new, lo, hi, False
    mid = 0.5 * (lo + hi)
    return mid, lo, hi, mid == lo or mid == hi


@numba.njit(cache=True)
def _solve_ice_thickness_coulomb_K(K, H_max, lambda_c, clamp, tol=1e-12,
                                   max_iter=100, H0=np.nan):
    """Pole-free bracketed polynomial Newton for
    ``H^5 * (H + lambda_c / (1 - (H/H_max)^3)) = K`` in ``(0, H_safe)`` —
    equivalent to ``H * (H + lambda_c / (1 - a*H^3))^(1/5) = D`` with
    ``K = D^5``, ``H_max = a^(-1/3)``, with zero ``pow()`` calls in the loop.

    Multiplying through by the cancellation-free pole factor
    ``q = 1 - u^3 = (1 - u)*(1 + u + u^2)`` (``u = H / H_max``) yields the
    smooth polynomial ``R(H) = (H^6 - K)*q + lambda_c*H^5 = 0``, strictly
    increasing on ``(0, min(H_max, K^(1/6)))`` and strictly positive above the
    root. Converges quadratically in 1-4 iterations to a residual
    ``|H*g^(1/5) - D|`` of about ``0.8 * tol * D`` (relative at every D, so
    inside ``tol * max(D, 1)``).

    ``clamp``: the bracket's upper end is ``H_safe = (1 - clamp)*H_max``, so H
    stays short of the pole. ``H0`` (NaN = cold) inside ``(0, H_safe)`` starts
    the Newton there; the stopping rule is unchanged, so the root moves only
    within ``tol``.
    """
    if K <= 0.0 or H_max <= 0.0:
        return 0.0
    inv_Hm = 1.0 / H_max
    H_safe = (1.0 - clamp) * H_max

    lo = 0.0
    hi = H_safe
    if 0.0 < H0 < H_safe:
        H = H0
    else:
        Hm2 = H_max * H_max
        Hm5 = Hm2 * Hm2 * H_max
        Hm6 = Hm5 * H_max
        if K > Hm6 and lambda_c > 0.0:
            # Pole-near zero-pow estimate: q ~ lambda_c*H_max^5 / (K - H_max^6)
            q_est = lambda_c * Hm5 / (K - Hm6)
            if q_est < 0.7:
                u_est = 1.0 - q_est * (1.0 / 3.0 + q_est * (1.0 / 9.0))
                if u_est < 0.5:
                    u_est = 0.5
                H = u_est * H_max
            else:
                H = 0.5 * H_max
        else:
            H = K ** (1.0 / 6.0)
            if H >= H_safe:
                H = 0.5 * H_max
        if H >= H_safe:
            H = 0.999 * H_safe

    # |H*g^(1/5) - D| ~= |R| / (5 * q * D^4); 4*tol*K <= 0.8 * 5*D^4*tol*max(D,1)
    tol_K = 4.0 * tol * K
    for _ in range(max_iter):
        u = H * inv_Hm
        one_m_u = 1.0 - u
        q = one_m_u * (1.0 + u + u * u)
        H2 = H * H
        H4 = H2 * H2
        H5 = H4 * H
        H6 = H5 * H
        diff = H6 - K
        R = diff * q + lambda_c * H5
        if abs(R) <= tol_K * q:
            return H
        dR = 6.0 * H5 * q + (3.0 * u * u * inv_Hm) * (-diff) + 5.0 * lambda_c * H4
        H, lo, hi, done = _bracketed_H_step(H, R, dR, lo, hi)
        if done:
            return H
    return H


@numba.njit(cache=True)
def _solve_ice_thickness_coulomb(D, a, lambda_c, clamp, tol=1e-12, max_iter=100,
                                 H0=np.nan):
    """Solve H*(H + lambda_c/(1 - a*H^3))^(1/5) = D for H in (0, H_max).
    a = (rho_g*g*S / tau_c)^3, pole at H = H_max = a^(-1/3) (tau = tau_c).

    Delegates to the pole-free polynomial Newton :func:`_solve_ice_thickness_coulomb_K`.
    """
    if D <= 0.0 or a <= 0.0:
        return 0.0
    D2 = D * D
    K = D2 * D2 * D
    H_max = (1.0 / a) ** (1.0 / 3.0)
    return _solve_ice_thickness_coulomb_K(K, H_max, lambda_c, clamp, tol, max_iter, H0)

@numba.njit(cache=True, inline='always')
def _bracketed_newton_step(zik, f, df, lo, hi, epsilon):
    """One step of the bracketed erosion Newtons, with their stopping rule.

    The erosion residuals ``f(z) = z - zo + sum_k G_k*max(0, z - zr_k)^p``
    (and the Coulomb ones, whose erosion term also grows with the slope) rise
    with slope ``f' >= 1``, so ``|z - root| <= |f(z)|``: the residual bounds
    the error, which a step-size test does not (a sub-linear exponent's
    steep slope near a receiver makes the step tiny far from the root; a step
    that rounds to nothing at the root fell outside the strict bracket test and
    bisected away; ED-270). Narrows the bracket ``[lo, hi]`` by the sign of
    ``f(zik)`` and returns ``(z, lo, hi, done)``:

    - a non-finite residual or Newton step: bisect;
    - ``|f| < epsilon/2``: done, at the Newton step if it lies strictly inside
      the bracket (within ``2|f|`` of the root, and at round-off once Newton
      has converged), else at ``zik``;
    - the Newton step rounds to nothing: done at ``zik``, a floating-point
      fixed point whose residual sits at its round-off floor (which a steep
      slope can lift above a tight epsilon);
    - the Newton step leaves the open bracket: bisect, or, once the bracket is
      narrower than epsilon, done at the float just inside the end Newton
      points past (a steep sub-linear slope near a receiver, where Newton
      overshoots and the residual cannot certify);
    - otherwise continue from the Newton step.

    So the result lies within epsilon of the root, and strictly inside the
    bracket unless it is an iterate the solver evaluated: never the receiver
    elevation."""
    if f > 0.0:
        hi = zik
    elif f < 0.0:
        lo = zik
    elif f == 0.0:
        return zik, lo, hi, True
    if not (np.isfinite(f) and np.isfinite(df)):
        # an inf/NaN residual or derivative (the Coulomb gamma pole) certifies nothing
        return 0.5 * (lo + hi), lo, hi, False
    z_new = zik - f / df
    if z_new == zik:
        return zik, lo, hi, True
    if abs(f) < 0.5 * epsilon:
        return (z_new if lo < z_new < hi else zik), lo, hi, True
    if lo < z_new < hi:
        return z_new, lo, hi, False
    if hi - lo < epsilon:
        # the float next to the end Newton points past
        if z_new <= lo:
            return np.nextafter(lo, hi), lo, hi, True
        return np.nextafter(hi, lo), lo, hi, True
    return 0.5 * (lo + hi), lo, hi, False

@numba.njit(cache=True)
def _solver_bracketed_power(zio, zr, C, e, epsilon=1e-3, max_iter=50):
    """Bracketed implicit erosion Newton on one receiver: the root of
    ``f(z) = z - zio + C*max(0, z - zr)^e`` in ``[zr, zio]``, stopped by
    :func:`_bracketed_newton_step`.

    f is strictly increasing with its root in the bracket. Plain Newton
    2-cycles for e < 1 once C*e*(1-e)*dz^(e-1) is large enough, silently
    returning zio (zero erosion); the bracket bisects whenever the Newton step
    leaves it. One solver for the fluvial (``C = Fi``, ``e = n``), eff-exp
    glacial (``Gi``, ``nu``) and power glacial (``Gi``, ``t``) laws, reached
    under those three names. ``e - 1`` keeps an integer exponent integer, as
    the three copies it replaced did.
    """
    if zio <= zr:
        return zio
    lo = zr
    hi = zio
    zik = zio
    for _ in range(max_iter):
        if zik > zr:
            dz = zik - zr
            f = zik - zio + C * dz ** e
            df = 1.0 + e * C * dz ** (e - 1)
        else:
            f = zik - zio
            df = 1.0
        zik, lo, hi, done = _bracketed_newton_step(zik, f, df, lo, hi, epsilon)
        if done:
            return zik
    return zik


_solver_fluvial = _solver_bracketed_power        # (zio, zr, Fi, n)
_solver_glacial = _solver_bracketed_power        # (zio, zr, Gi, nu), eff-exp law
_solver_glacial_power = _solver_bracketed_power  # (zio, zr, Gi, t), power law

@numba.njit(cache=True)
def _solver_nonlinear_dinf(zo_i, n_rec, receivers_i, weights_i, lengths_i,
                           z_flat, A, p, dt, epsilon=1e-3, max_iter=50):
    """Multi-receiver D-inf counterpart of ``_solver_fluvial``: one bracketed
    implicit erosion Newton summed over a cell's receivers.

    ``F(z) = z - zo_i + sum_k w_k * (dt / L_k^p) * A * max(0, z - z_rk)^p``

    F is strictly increasing with its root in ``[min_k z_rk, zo_i]``; the step
    bisects whenever Newton leaves the bracket. Plain (unbracketed) Newton
    2-cycles for ``p < 1`` and silently returns ``zo_i`` (zero erosion) -- the
    same failure the scalar ``_solver_fluvial`` guards against, one
    receiver-dimension up. Shared by all three ``*_erode_2d_dinf`` eroders:
    ``(A, p) = (Ko*Qf^m, n)`` for the fluvial branch of every law, and the
    eff-exp / power glacial branches pass their own ``(A, p)``. Returns the
    updated node elevation ``z_i``.

    Genuinely k-ary: the per-receiver prefactors and receiver surfaces are
    gathered into two small fixed-size locals (``n_rec`` slots, i.e. 2 under
    D-inf and 8 under MFD), so EVERY active receiver enters the residual, its
    derivative and the bracket's lower bound. The earlier allocation-free form
    (audit N31) held only the first and the last active receiver in scalar
    pairs, which is exact at the D-inf arity it was written for but silently
    dropped receivers ``1 .. k-2`` at k > 2 -- under-eroding, and (when a
    dropped middle receiver held the lowest surface) bracketing the root out of
    reach entirely. Same arithmetic in the same order at k <= 2, so the D-inf
    path is bit-for-bit with the scalar form it replaced.
    """
    G = np.empty(n_rec)
    ZR = np.empty(n_rec)
    n_active = 0
    for k in range(n_rec):
        L = lengths_i[k]
        if L <= 0.0:
            continue
        G[n_active] = weights_i[k] * (dt / L ** p) * A
        ZR[n_active] = z_flat[receivers_i[k]]
        n_active += 1
    if n_active == 0:
        return zo_i
    lo = ZR[0]
    for k in range(1, n_active):
        if ZR[k] < lo:
            lo = ZR[k]
    if zo_i <= lo:
        return zo_i
    hi = zo_i
    zik = zo_i
    for _ in range(max_iter):
        F = zik - zo_i
        dF = 1.0
        for k in range(n_active):
            dz = zik - ZR[k]
            if dz > 0.0:
                F  += G[k] * dz ** p
                dF += p * G[k] * dz ** (p - 1.0)
        zik, lo, hi, done = _bracketed_newton_step(zik, F, dF, lo, hi, epsilon)
        if done:
            return zik
    return zik

@numba.njit(cache=True)
def _F_and_dF_coulomb(zik, zio, zr, Qg, A_pre, ell, t,
                       cg, rho_g_g, tau_c, lambda_c, dx, clamp, H0=np.nan):
    """Residual F(zik) and analytical total derivative dF/dz for the
    regularized Coulomb erosion law, and the H it solved (NaN where none; the
    next residual's warm start ``H0``, NaN = the cold guess).

    The rheology factor R*(H+R)^(-3/5) is evaluated via the H-eq substitution::

        H + R = D^5/H^5   =>   R*(H+R)^(-3/5) = (D/H)^2 * (1 - H^6/D^5)

    which bypasses the catastrophic cancellation in 1 - (rho_g*g*H*S/tau_c)^3.
    The H^6/D^5 intermediate also gives R = H*(1-H^6/D^5)/(H^6/D^5) without
    recomputing 1-y, so the derivative stays precision-clean.

    Derivation: differentiate H^5(H+R) = D^5 implicitly, using dD/dS = -3D/(5S).
    The log-slope gamma = (S/H) dH/dS comes out as::

        gamma = -3(q+1) / (6q + 5 - 2y),   q = H*lambda_c/R^2,  y = a*H^3

    with gamma -> -1 at the pole (H -> H_max) and gamma -> -1/2 in the
    zero-sliding regime. Then dM/dS = (dM/dD)(dD/dS) + (dM/dH)(dH/dS) using
    the expanded form M = D^2/H^2 - H^4/D^3 for the partials.
    """
    dz = zik - zr
    if dz <= 0.0:
        return zik - zio, 1.0, np.nan
    S = dz / dx
    # K = D^5 = Qg/(cg*S^3), H_max = tau_c/(rho_g_g*S). With kt inside cg there
    # is no explicit kt factor; Qg in m^3/yr, cg in m^-3/yr. Solving directly in
    # (K, H_max) avoids both (1/a)^(1/3) and every pow() inside the inner loop.
    S3 = S * S * S
    K = Qg / (cg * S3)
    H_max = tau_c / (rho_g_g * S)
    H = _solve_ice_thickness_coulomb_K(K, H_max, lambda_c, clamp, H0=H0)
    if H <= 0.0:
        return zik - zio, 1.0, np.nan

    D = K ** 0.2
    a = (rho_g_g * S / tau_c) ** 3

    # Rheology factor M = (D/H)^2 * (1 - H^6/D^5).
    H_over_D = H / D
    D_over_H = 1.0 / H_over_D
    D_H_2 = D_over_H * D_over_H                 # (D/H)^2 = D^2/H^2
    H_D_3 = H_over_D * H_over_D * H_over_D      # (H/D)^3
    H6_D5 = H * H_over_D ** 5                   # H^6/D^5 = H/(H+R)
    one_minus_H6_D5 = 1.0 - H6_D5
    M = D_H_2 * one_minus_H6_D5
    if M <= 0.0:                                # match the D-inf twin's guard
        return zik - zio, 1.0, H               # (M**ell NaN / dG_dz 1/M pole; m12)
    G = A_pre * (M if ell == 1.0 else M ** ell)
    dz_t = dz ** t
    F = zik - zio + G * dz_t

    # --- analytical dF/dz ---
    # R via mass conservation (no 1-y cancellation): H+R = H/H6_D5; R = (H+R)-H.
    R = H * one_minus_H6_D5 / H6_D5
    y = a * H * H * H                           # (rho_g*g*H*S/tau_c)^3
    q = H * lambda_c / (R * R)
    gamma = -3.0 * (q + 1.0) / (6.0 * q + 5.0 - 2.0 * y)

    # dM/dS = -(1/S) [(6/5 + 2 gamma) D^2/H^2 + (9/5 + 4 gamma) H^4/D^3]
    A2 = H * H_D_3                              # H^4/D^3 = H * (H/D)^3
    dM_dS = -(1.0 / S) * ((1.2 + 2.0 * gamma) * D_H_2
                          + (1.8 + 4.0 * gamma) * A2)
    # dG/dz = (G * ell / M) * (dM/dS) * (dS/dz),  dS/dz = 1/dx
    dG_dz = (G * ell / M) * dM_dS / dx
    # dF/dz = 1 + (dG/dz) dz^t + G * t * dz^(t-1);  dz^(t-1) = dz^t / dz
    dF = 1.0 + dG_dz * dz_t + G * t * dz_t / dz
    if dF < 1.0:
        dF = 1.0                                # physical lower bound

    return F, dF, H

@numba.njit(cache=True)
def _solver_glacial_coulomb(zio, zr, Qg, A_pre, ell, t,
                                cg, rho_g_g, tau_c, lambda_c, dx, clamp,
                                epsilon=1e-8, max_iter=50, z0=np.nan,
                                warm_H=False, H_init=np.nan):
    """Bracketed scalar Newton on zik in ``[zr, zio]``, using the analytical
    total derivative (see _F_and_dF_coulomb) and the stopping rule of the
    power-law solvers (:func:`_bracketed_newton_step`) at the absolute
    tolerance ``epsilon * (1 + |zio|)``. The residual rises with slope >= 1 (the
    erosion term grows with the slope; dF is clamped to 1 against round-off),
    so ``|F|`` bounds the error, and the bracket replaces the Armijo
    ``|F|``-decrease backtracking of the step-size rule it replaced (ED-270).
    One H-solve per residual.

    Warm starts (the model's ``warm_start``; the defaults are the cold path):
    ``z0`` (NaN = cold) starts the Newton there when it lies strictly inside
    the bracket; ``warm_H`` starts each inner H solve from the previous
    residual's H (and the first from ``H_init`` when given). The stopping rule
    is unchanged, so either moves the result only within the tolerance.
    """
    if zio <= zr:
        return zio
    tol = epsilon * (1.0 + abs(zio))
    lo = zr
    hi = zio
    zik = zio
    if lo < z0 < hi:
        zik = z0
    H = H_init if warm_H else np.nan
    for _ in range(max_iter):
        F, dF, H = _F_and_dF_coulomb(zik, zio, zr, Qg, A_pre, ell, t,
                                     cg, rho_g_g, tau_c, lambda_c, dx, clamp,
                                     H0=H if warm_H else np.nan)
        zik, lo, hi, done = _bracketed_newton_step(zik, F, dF, lo, hi, tol)
        if done:
            return zik
    return zik

@numba.njit(cache=True)
def _diag_solve_eff_exp_H_newton(a, C, tol=1e-12, max_iter=60):
    if C <= 0.0:
        return 0.0
    # initial guess
    if a > 0.0:
        # try both asymptotic branches and take the smaller positive one
        H1 = C ** (3.0 / 5.0)
        H2 = C / (a ** (2.0 / 3.0))
        H = H1 if H1 < H2 else H2
        if H <= 0.0:
            H = H1
    else:
        # need H > -a; start above the singular wall
        H = -a + max(1e-6, C ** (3.0 / 5.0))

    for _ in range(max_iter):
        ha = H + a
        if ha <= 0.0:
            # bisect back into H + a > 0
            H = 0.5 * (H + (-a + 1e-12))
            continue
        ha13 = ha ** (1.0 / 3.0)
        ha23 = ha13 * ha13
        f = H * ha23 - C
        # f'(H) = (ha + (2/3)*H) / ha^(1/3)
        fprime = (ha + (2.0 / 3.0) * H) / ha13
        if fprime <= 0.0:
            break
        dH = f / fprime
        H_new = H - dH
        if H_new + a <= 0.0:
            H_new = 0.5 * (H + (-a + 1e-12))
        if H_new < 0.0:
            H_new = 0.5 * H
        H = H_new
        if abs(dH) < tol * (1.0 + abs(H)):
            break
    if H < 0.0:
        H = 0.0
    return H

@numba.njit(cache=True, inline='always')
def _warm_lift(H0, H_min):
    """The mode-B closures' warm guess: the previous ``H0`` lifted by
    ``constants.WARM_LIFT`` of its height above the ``H_min`` wall, toward the
    root's upper side, from which Newton on these convex residuals descends
    monotonically. NaN (a cold call) stays NaN and fails every range test."""
    return H0 + WARM_LIFT * (H0 - H_min)

@numba.njit(cache=True)
def _diag_solve_power_H_newton(a, K_p, lambda_p2, tol=1e-12, max_iter=80, H0=np.nan):
    """Solve H^4 * (H^2 + lambda_p^2) * (H + a)^3 = K_p for H > max(0, -a).
    K_p = Q_g * dx^3 / cg, lambda_p2 = lambda_p^2. f is strictly increasing on
    the admissible interval, so Newton + bisect-on-bad-step converges."""
    if K_p <= 0.0:
        return 0.0
    if a > 0.0:
        # small-a (H^9 ≈ K_p) vs large-a (H^6 a^3 ≈ K_p, lambda<<H) asymptotes
        H1 = K_p ** (1.0 / 9.0)
        H2 = (K_p / (a * a * a)) ** (1.0 / 6.0)
        H = H1 if H1 < H2 else H2
        if H <= 0.0:
            H = H1
    else:
        H = -a + max(1e-6, K_p ** (1.0 / 9.0))
    # Warm start (H0 NaN = cold): the cold start sits above the root (f >= 0
    # there), so a lifted previous H between the wall and it is tried first;
    # f < 0 at it falls back to the cold start (one residual spent).
    H_cold = H
    H_min = -a if a < 0.0 else 0.0
    Hw = _warm_lift(H0, H_min)
    trial = H_min < Hw < H_cold
    if trial:
        H = Hw

    for _ in range(max_iter):
        ha = H + a
        if ha <= 0.0:
            H = 0.5 * (H + (-a + 1e-12))
            continue
        H_sq = H * H
        H3 = H_sq * H
        H4 = H_sq * H_sq
        ha2 = ha * ha
        ha3 = ha2 * ha
        g = H4 * (H_sq + lambda_p2)                       # H^6 + lambda_p^2 H^4
        f = g * ha3 - K_p
        if trial:
            trial = False
            if f < 0.0:                                   # below the root: cold
                H = H_cold
                continue
        gp = 2.0 * H3 * (3.0 * H_sq + 2.0 * lambda_p2)    # g'(H)
        fp = gp * ha3 + g * 3.0 * ha2
        if fp <= 0.0:
            break
        dH = f / fp
        H_new = H - dH
        if H_new + a <= 0.0:
            H_new = 0.5 * (H + (-a + 1e-12))
        if H_new < 0.0:
            H_new = 0.5 * H
        H = H_new
        if abs(dH) < tol * (1.0 + abs(H)):
            break
    if H < 0.0:
        H = 0.0
    return H

@numba.njit(cache=True, inline='always')
def _coulomb_joint_R(H, a, K_c, lambda_c, beta, H_pole, Hp_plus_a):
    """The joint Coulomb closure with its pole multiplied out, and its
    derivative, at ``H``: ``R = (W*H - K_c)*q + lambda_c*W`` with
    ``W = H^5*(H+a)^3``, ``q = (1 - phi)*(1 + phi + phi^2)`` and the
    cancellation-free ``1 - phi = beta*(H_pole - H)*(H + H_pole + a)``.
    Returns ``(R, q, dR)``."""
    ha = H + a
    H2 = H * H
    H4 = H2 * H2
    H5 = H4 * H
    ha2 = ha * ha
    ha3 = ha2 * ha
    W = H5 * ha3
    one_m_P = beta * (H_pole - H) * (H + Hp_plus_a)
    P = 1.0 - one_m_P
    P2 = P * P
    q = one_m_P * (1.0 + P + P2)
    WH_m_K = W * H - K_c
    R = WH_m_K * q + lambda_c * W
    Wp = H4 * ha2 * (8.0 * H + 5.0 * a)
    dR = (Wp * H + W) * q + lambda_c * Wp + (-WH_m_K) * (3.0 * P2 * beta * (2.0 * H + a))
    return R, q, dR


@numba.njit(cache=True)
def _diag_solve_coulomb_H_newton(a, K_c, lambda_c, beta, clamp, tol=1e-12, max_iter=80,
                                 H0=np.nan):
    """Solve H^5 * (H+a)^3 * (H + lambda_c/(1-phi^3)) = K_c for H in admissible domain.
    K_c = Q_g * dx^3 / cg, beta = rho_g*g/(tau_c*dx), phi = beta*H*(H+a),
    pole at phi=1 (tau = tau_c). Domain: H > max(0, -a), phi < 1-clamp.

    A bracketed Newton on the pole-free polynomial ``R(H) = 0`` of
    :func:`_coulomb_joint_R`.
    """
    if K_c <= 0.0:
        return 0.0
    H_min = -a if a < 0.0 else 0.0
    target = 1.0 - clamp
    # Pole-bound H: phi = target → beta*H*(H+a) = target → H^2 + a*H - target/beta = 0
    disc_safe = a * a + 4.0 * target / beta
    if disc_safe < 0.0:
        return 0.0
    sq_safe = math.sqrt(disc_safe)
    sq_pole = math.sqrt(a * a + 4.0 / beta)
    if a > 0.0:
        # Conjugate form: -a + sqrt(.) cancels for a large bed step, by as much
        # as the clamp itself at a km-scale one.
        H_safe = (2.0 * target / beta) / (a + sq_safe)
        H_pole = (2.0 / beta) / (a + sq_pole)
    else:
        H_safe = 0.5 * (-a + sq_safe)
        H_pole = 0.5 * (-a + sq_pole)
    if H_safe <= H_min:
        return 0.0
    H_lo = H_min + 1e-12 * max(1.0, abs(H_min))
    if H_lo >= H_safe:
        return H_safe

    f_tol = tol * K_c if K_c > 1.0 else tol
    Hp_plus_a = H_pole + a
    lo = H_lo
    hi = H_safe

    # Warm start (H0 NaN = cold):
    # (1) If H0 itself already satisfies the residual (pass 2 unchanged cells),
    #     return immediately in 1 polynomial evaluation.
    # (2) If R(H0) >= 0 (already on the root's upper side), start directly at H0.
    # (3) Otherwise try lifted Hw inside (H_lo, H_safe): if R(Hw) >= 0, start
    #     there; if R(Hw) < 0 (below the root), fall back to the exact cold
    #     start so guesses on the wrong side match cold bitwise.
    # An accepted warm guess hands its residual to the loop's first pass.
    use_warm = False
    H = 0.0
    R = 0.0
    q = 0.0
    dR = 0.0
    if H_lo < H0 < H_safe:
        R, q, dR = _coulomb_joint_R(H0, a, K_c, lambda_c, beta, H_pole, Hp_plus_a)
        if abs(R) < f_tol * q:
            return H0
        if R > 0.0:
            use_warm = True
            H = H0
            hi = H0
        else:
            Hw = _warm_lift(H0, H_min)
            if Hw >= H_safe:
                Hw = 0.5 * (H0 + H_safe)
            if H_lo < Hw < H_safe:
                R, q, dR = _coulomb_joint_R(Hw, a, K_c, lambda_c, beta, H_pole, Hp_plus_a)
                if abs(R) < f_tol * q:
                    return Hw
                if R >= 0.0:
                    use_warm = True
                    H = Hw
                    hi = Hw

    if not use_warm:
        # Pole-aware zero-pow cold initial guess: at H_pole, H_pole*(H_pole+a)=1/beta
        # so W_pole = H_pole^2 / beta^3.
        inv_b = 1.0 / beta
        W_pole = (H_pole * H_pole) * (inv_b * inv_b * inv_b)
        WH_pole = W_pole * H_pole
        if K_c > WH_pole and lambda_c > 0.0:
            q_est = lambda_c * W_pole / (K_c - WH_pole)
            if q_est < 0.7:
                one_m_P = q_est * (1.0 / 3.0 + q_est * (1.0 / 9.0))
                H = H_pole - one_m_P / (beta * (2.0 * H_pole + a))
            else:
                H = 0.5 * (H_lo + H_safe)
        else:
            # Pole-far asymptote H^5*(H+a)^3*(H+lambda_c) = K_c.
            # In H << lambda_c, a≈0 limit: H^5*lambda_c = K_c → H ~ (K_c/lambda_c)^(1/5).
            # In H << lambda_c, a >> H limit: H^5*a^3*lambda_c = K_c → H ~ (K_c/(a^3*lambda_c))^(1/5).
            if lambda_c > 0.0:
                H = (K_c / lambda_c) ** 0.2
                if a > 0.0:
                    H_alt = (K_c / (a * a * a * lambda_c)) ** 0.2
                    if H_alt < H:
                        H = H_alt
            else:
                H = K_c ** (1.0 / 9.0)
            # For an adverse bed step (a < 0) the pole-far asymptote can fall
            # below the H_min = -a wall; start just above the wall instead
            # (mirrors the eff-exp / power siblings; audit B7).
            if a < 0.0:
                H = -a + max(1e-6, H)
        # Keep the guess strictly inside the bracket (H_lo, H_safe).
        if H <= H_lo:
            H = 0.5 * (H_lo + H_safe)
        elif H >= H_safe:
            H = H_lo + 0.999 * (H_safe - H_lo)
        R, q, dR = _coulomb_joint_R(H, a, K_c, lambda_c, beta, H_pole, Hp_plus_a)

    for _ in range(max_iter):
        if abs(R) < f_tol * q:
            if dR > 0.0:
                H_pol = H - R / dR
                if lo < H_pol < hi:
                    return H_pol
            return H
        H, lo, hi, done = _bracketed_H_step(H, R, dR, lo, hi)
        if done:
            return H
        R, q, dR = _coulomb_joint_R(H, a, K_c, lambda_c, beta, H_pole, Hp_plus_a)

    if H < 0.0:
        H = 0.0
    return H


# =============================================================================
# Mode-B joint-walk H-closures (drive -> H), per law. The skeleton calls these
# at the closure sub-sites; ``from_slope`` picks the local-slope analytic form
# (H from a given surface slope — mode A, and the mode-A-style outlet) over the
# from-a joint Newton form (mode-B interior, a = zb_i - zs_receiver). The
# hc_over_H column substitution G = hc_over_H*H is applied here. The surrounding
# BC logic is law-agnostic and lives in the skeleton; only these closures and
# the per-law erosion vary by law.
# =============================================================================

@numba.njit(cache=True)
def _modeb_closure_effexp(from_slope, x, qi, L, hc_over_H, cg, lambda_p):
    """Eff-exp H-closure. from_slope: x = surface slope (L unused); else
    x = a with cell length L."""
    K = cg * lambda_p ** 1.5
    exp_C = 2.0 / 9.0
    if from_slope:
        # N7 (WON'T-FIX): no x <= 0 guard here (unlike the power isfinite(D) and
        # coulomb a <= 0 branches) — unreachable because every skeleton call site
        # gates S > 0 and the post-solve scrubs any zero-NaN H. Left for parity
        # with the historical form; add `if x <= 0.0: return 0.0` if that ever
        # changes.
        return (qi / (K * x ** 3)) ** exp_C
    C = (qi / K) ** exp_C * L ** (2.0 / 3.0)
    return _diag_solve_eff_exp_H_newton(x, hc_over_H * C) / hc_over_H


@numba.njit(cache=True)
def _modeb_closure_power(from_slope, x, qi, L, hc_over_H, cg, lambda_p, H0=np.nan):
    """Power H-closure. from_slope: x = surface slope (L unused); else x = a
    with cell length L. ``H0``: the joint form's warm start (NaN = cold)."""
    if from_slope:
        lambda_p2 = lambda_p * lambda_p
        D0 = (qi / (cg * lambda_p2 * x ** 3)) ** 0.25
        return _solve_ice_thickness_power_analytical(D0, lambda_p)
    hc6 = hc_over_H ** 6
    lpc = hc_over_H * lambda_p
    lambda_p2c = lpc * lpc
    K_p = qi * L * L * L / cg
    return _diag_solve_power_H_newton(x, hc6 * K_p, lambda_p2c,
                                      H0=hc_over_H * H0) / hc_over_H


@numba.njit(cache=True)
def _modeb_closure_coulomb(from_slope, x, qi, L, hc_over_H, cg, lambda_c, tau_c,
                           rho_g_g, clamp, H0=np.nan):
    """Coulomb H-closure. from_slope: x = surface slope (L unused); else
    x = a with cell length L. ``H0``: the joint form's warm start (NaN = cold)."""
    if from_slope:
        D0 = (qi / (cg * x ** 3)) ** 0.2
        a0 = (rho_g_g * x / tau_c) ** 3
        return _solve_ice_thickness_coulomb(D0, a0, lambda_c, clamp)
    hc6 = hc_over_H ** 6
    lambda_cc = hc_over_H * lambda_c
    K_c = qi * L * L * L / cg
    beta = rho_g_g / (tau_c * L)
    return _diag_solve_coulomb_H_newton(
        x, hc6 * K_c, lambda_cc, beta / hc_over_H, clamp,
        H0=hc_over_H * H0) / hc_over_H


# --- Scale-dependent Coulomb law (1D, the scale_coulomb draft) ---------------
# u_b = u_d * (rho g H/(Lambda_c tau))^(3/2) / (1 - y),  y = (tau/tau_c)^3, and
# with tau = rho g H S the sliding/deformation ratio is phi = r/(1 - y),
# r = (Lambda_c S)^(-3/2): sliding equals deformation where the ice is Lambda_c
# shear depths thick. Mass conservation, W = alpha_g H:
#   Q = cg S^3 H^6 (1 + phi),   kt u_b = (cg/alpha_g) S^3 H^4 phi.

@numba.njit(cache=True)
def _scale_coulomb_terms(H, S, Lambda_c, lam_tau, clamp):
    """(phi, w, a_y) at (H, S): phi = u_b/u_d, w = phi/(1 + phi) (the sliding
    fraction) and a_y = 3y/(1 - y) = dln(1/(1 - y))/dln(tau), y clamped at
    1 - clamp like the regularized-Coulomb closures."""
    y = min((H * S / lam_tau) ** 3, 1.0 - clamp)
    phi = (Lambda_c * S) ** -1.5 / (1.0 - y)
    return phi, phi / (1.0 + phi), 3.0 * y / (1.0 - y)


@numba.njit(cache=True)
def _solve_H_scale_coulomb(qi, a, L, hc, cg, Lambda_c, lam_tau, clamp,
                           tol=1e-13, max_iter=100):
    """H from Q = cg S^3 H^6 (1 + phi(H, S)) with the slope S = (hc*H + a)/L:
    the mode-B joint form (a = zb - zs_receiver, L the cell length, hc the
    centerline-to-mean ratio), or the fixed-slope form with hc = 0, a = S,
    L = 1. ln Q(H) rises with ln H at rate >= 4.5 on (H_lo, H_hi), H_lo where
    S = 0 and H_hi where y = 1 - clamp, so the root is unique; a bracketed
    Newton in ln H finds it. Past H_hi (a flux the clamped pole cannot carry)
    returns H_hi, as the Coulomb closures stop at their bracket."""
    if qi <= 0.0:
        return 0.0
    c0 = lam_tau * (1.0 - clamp) ** (1.0 / 3.0)     # H*S at the clamp
    if hc > 0.0:
        lo = max(0.0, -a / hc)
        hi = (-a + math.sqrt(a * a + 4.0 * hc * c0 * L)) / (2.0 * hc)
    else:
        if a <= 0.0:
            return 0.0
        lo, hi = 0.0, c0 * L / a
    lnQ = math.log(qi / cg)
    H = 0.5 * (lo + hi)
    if hc == 0.0:     # fixed slope: start from the closed form at y = 0
        H0 = (qi / (cg * a ** 3 * (1.0 + (Lambda_c * a) ** -1.5))) ** (1.0 / 6.0)
        if lo < H0 < hi:
            H = H0
    for _ in range(max_iter):
        S = (hc * H + a) / L
        phi, w, a_y = _scale_coulomb_terms(H, S, Lambda_c, lam_tau, clamp)
        g = 3.0 * math.log(S) + 6.0 * math.log(H) + math.log1p(phi) - lnQ
        if g > 0.0:
            hi = H
        else:
            lo = H
        sH = hc * H / (hc * H + a)                   # dln S / dln H
        dg = 6.0 + w * a_y + sH * (3.0 + w * (a_y - 1.5))
        H_new = H * math.exp(-g / dg)
        if not (lo < H_new < hi):
            H_new = 0.5 * (lo + hi)
        if abs(H_new - H) <= tol * H:
            return H_new
        H = H_new
    return H


@numba.njit(cache=True)
def _scale_coulomb_ktub(H, S, cg_over_ag, Lambda_c, lam_tau, clamp):
    """kt u_b = (cg/alpha_g) S^3 H^4 phi [m/yr]."""
    phi = _scale_coulomb_terms(H, S, Lambda_c, lam_tau, clamp)[0]
    return cg_over_ag * S * S * S * H ** 4 * phi


@numba.njit(cache=True)
def _solver_glacial_scale_coulomb(zio, zr, Qg, A_pre, ell, dx_i, cg, Lambda_c,
                                  lam_tau, clamp, epsilon=1e-8, max_iter=100):
    """Backward-Euler erosion step of the scale-dependent Coulomb law (siim1d's
    _scale_coulomb_erode): the root of F = z - zio + A_pre (S^3 H^4 phi)^ell on
    [zr, zio], S = (z - zr)/dx_i, H re-solved from (Qg, S) in every residual,
    and the total derivative from the closure at fixed Q::

        h' = dln H/dln S = -(3 + w(a_y - 3/2)) / (6 + w a_y)
        dln E/dln S = ell (3 + 4h' + a_y - 3/2 + a_y h')

    dln E/dln S can be negative (thin, deformation-dominated ice on a steep
    slope slides less), so F' may fall below 1 and the residual no longer
    bounds the error: the stopping residual is scaled by min(1, F'), and the
    bracket alone decides where F' <= 0."""
    if zio <= zr:
        return zio
    tol = epsilon * (1.0 + abs(zio))
    lo, hi, zik = zr, zio, zio
    for _ in range(max_iter):
        S = (zik - zr) / dx_i
        H = _solve_H_scale_coulomb(Qg, S, 1.0, 0.0, cg, Lambda_c, lam_tau, clamp)
        phi, w, a_y = _scale_coulomb_terms(H, S, Lambda_c, lam_tau, clamp)
        dtE = A_pre * (S * S * S * H ** 4 * phi) ** ell
        hp = -(3.0 + w * (a_y - 1.5)) / (6.0 + w * a_y)
        D = ell * (1.5 + 4.0 * hp + a_y * (1.0 + hp))
        F = zik - zio + dtE
        dF = 1.0 + dtE * D / (zik - zr)
        tol_i = tol * min(1.0, dF) if dF > 0.0 else tol * 1e-6
        zik, lo, hi, done = _bracketed_newton_step(zik, F, dF, lo, hi, tol_i)
        if done:
            return zik
    return zik


@numba.njit(cache=True)
def _modeb_closure(law_code, from_slope, x, qi, L, hc_over_H,
                   cg, lambda_p, lambda_c, tau_c, rho_g_g, clamp, H0=np.nan):
    """Dispatch the mode-B joint-walk H-closure on ``law_code``.

    Called at each skeleton's interior closure: from ``a`` in the mode-B walks
    (2D and 1D), from the surface slope in mode A, whose border cells also
    close this way (``step._H_from_QS_modeA``). A mode-B border copies its
    dominant donor's thickness (zero gradient) and calls no closure. The
    inactive law's constants are passed as 0.0 by the thin wrappers and reach
    only the unused branch. ``H0`` (NaN = cold) warm-starts the power and
    Coulomb joint Newtons of the mode-B walks from the previous H.
    """
    if law_code == LAW_EFFEXP:
        return _modeb_closure_effexp(from_slope, x, qi, L, hc_over_H, cg, lambda_p)
    elif law_code == LAW_POWER:
        return _modeb_closure_power(from_slope, x, qi, L, hc_over_H, cg, lambda_p, H0=H0)
    elif law_code == LAW_SCALE_COULOMB:
        # lazy: lambda_c carries Lambda_c for this 1D-only law, so GlacialParams and
        # the 2D call sites stay unchanged; give it its own field if 2D takes the law.
        # from_slope: x is the slope (hc = 0, a = S, L = 1); else x = a, cell length L.
        return _solve_H_scale_coulomb(qi, x, 1.0 if from_slope else L,
                                      0.0 if from_slope else hc_over_H, cg, lambda_c,
                                      tau_c / rho_g_g, clamp)
    else:
        return _modeb_closure_coulomb(from_slope, x, qi, L, hc_over_H,
                                      cg, lambda_c, tau_c, rho_g_g, clamp, H0=H0)


def ice_speeds(H, Qg, sliding_law, alpha_g, Ac, lambda_p, lambda_c, tau_c,
               receivers=None):
    """Ice speeds (m/yr) recovered post hoc from a closure pair (H, Qg).

    No velocity is stored; it is implied exactly by the flux closure when the
    closure solved this H from this Qg (the pair
    :func:`siim._core.outputs.closure_pair` reads off a run). With the
    channel width W = alpha_g*H
    the cross-section mean speed is ``U = Qg / (alpha_g*H**2)`` under every
    law. The depth-mean deformation speed is ``ud = (2*Ac/5)*kt*tau**3*H``
    (n = 3), sliding is ``ub = U - ud``, and the surface speed is
    ``us = ub + (5/4)*ud``, so ``U <= us <= 1.25*U``.

    - ``'power'``: ``ud = U*H**2/(lambda_p**2 + H**2)``, closed form.
    - ``'coulomb'``: the closure ``U = ud*(1 + lambda_c/(H*(1 - y)))`` with
      ``y = (tau/tau_c)**3`` is a quadratic in y with exactly one root in
      [0, 1); it is taken in its cancellation-free form.
    - ``'eff-exp'``: the law has no deformation/sliding split, so ``us = U``.

    Exact only where H is the closure's own: not after
    ``H_diffusivity`` smoothing, and not at an outlet (self-receiving) cell,
    whose H is its dominant donor's copied thickness rather than a solve
    with its own Qg. Pass the frame's flat-index ``receivers`` to return 0
    at outlets (NaN receivers count as outlets). Cells with H <= 0 or
    Qg <= 0 also return 0. Returns ``(us, U)``, arrays shaped like H.
    """
    H = np.asarray(H, dtype=float)
    Qg = np.asarray(Qg, dtype=float)
    icy = (H > 0.0) & (Qg > 0.0)
    if receivers is not None:
        rec = np.asarray(receivers, dtype=float).reshape(H.shape)
        idx = np.arange(H.size).reshape(H.shape)
        icy &= (rec != idx) & ~np.isnan(rec)    # outlet: self or NaN receiver
    Hs = np.where(icy, H, 1.0)
    U = np.where(icy, Qg / (alpha_g * Hs * Hs), 0.0)
    if sliding_law == 'power':
        ud = U * Hs * Hs / (lambda_p * lambda_p + Hs * Hs)
    elif sliding_law == 'coulomb':
        # U = a*y + b*y/(1 - y)  <=>  a*y**2 - (a + b + U)*y + U = 0;
        # cg/(alpha_g (rho g)^3) = kt*(2A/5), the depth-mean Glen factor
        k = cg_prefactor(alpha_g, Ac) / (alpha_g * RHO_ICE_G ** 3) * tau_c ** 3
        a, b = k * Hs, k * lambda_c
        # discriminant (a+b+U)^2 - 4aU written as a sum of non-negatives
        disc = (a - U) ** 2 + b * b + 2.0 * b * (a + U)
        y = 2.0 * U / (a + b + U + np.sqrt(disc))
        ud = a * y
    elif sliding_law == 'eff-exp':
        ud = np.zeros_like(U)
    else:
        raise ValueError(f"unknown sliding_law {sliding_law!r}")
    return U + 0.25 * ud, U          # ud = 0 wherever U = 0
