"""Mode-A/B step skeletons (law_code switch) for the siim numerical core.

One ``@njit(cache=True)`` skeleton per (mode x routing) for 2D, plus the 1D
joint-walk skeleton. Each takes a small-int ``law_code`` and reaches the per-law
physics through the shared dispatchers in :mod:`siim._core.solvers` /
:mod:`siim._core.eroders`. The 2D model (:mod:`siim.fastscape.processes`)
and the 1D model (:mod:`siim.siim1d`) call these skeletons directly with a
``GlacialParams`` record + an integer ``law_code``. numpy/numba only -- no
model/fastscape imports, so the numerical core stays importable without the
fastscape stack.
"""
import numpy as np
import numba

from ..constants import (BL as _BL, FLOTATION_GATE as _FLOT_GATE,
                         FLOTATION_RAMP as _FLOT_RAMP,
                         H_RELAX_BARE_H as _H_RELAX_BARE_H,
                         S_FLOOR_BC as _S_FLOOR)
from .solvers import _modeb_closure
from .eroders import (_erode_modeb_sfr, _erode_modeb_dinf,
                      _erode_modeb_sfr_subtrees,
                      _erode_modeb_eff, _erode_modeb_eff_levels,
                      _modeb_border_erosion)
from .diffusion import _diffuse_H_2d
from .routing import (_priority_flood_eps, _levels_dinf, _subtrees_sfr,
                      gamma_scaled_lengths)


@numba.njit(cache=True)
def _flot_factor(zs, H, bl, hc_over_H, ramp):
    """Waterline-flotation factor f in [0, 1] multiplying glacial erosion
    (the effective-pressure ramp described in ``docs/guides/configuring_a_run.md``)::

        f = clip((zs - bl) / (ramp*hc_over_H*H), 0, 1)

    with f = 0 EXACTLY for zs <= bl (the anti-runaway backstop: a fully
    afloat column does no glacial erosion and, via E_c <= 0, carves
    nothing). ``ramp`` = gamma, the ramp width in ice-column heights
    (delta = gamma*hc*H). ramp <= 0 — or a degenerate delta (thin ice) —
    falls back to the hard binary gate: f = 1 for zs >= bl, 0 below,
    bit-for-bit the pre-ramp behavior. Callers apply it only where the
    gate is on and the cell is icy."""
    d = ramp * hc_over_H * H
    if d <= 0.0:
        return 1.0 if zs >= bl else 0.0
    if zs <= bl:
        return 0.0
    f = (zs - bl) / d
    return 1.0 if f > 1.0 else f


@numba.njit(cache=True)
def _implicit_border_step(zb0, U, E, dt, H, hc_over_H, bl, ramp):
    """Closed-form backward-Euler step of the border-bed budget
    dzb/dt = U - f(zb)*E, with f the flotation ramp evaluated at the NEW bed::

        g(z) = z - zb0 - (U - f(z)*E)*dt
        f(z) = clip((z + hc*H - bl) / (ramp*hc*H), 0, 1)

    E (the arrival-slope border erosion rate), H and the slope are frozen per
    step, so f is piecewise linear in z and g is strictly increasing
    (g' = 1 + f'*E*dt >= 1): exactly one of three branches is consistent —
    fully grounded (f = 1), fully afloat (f = 0), or the linear ramp. The
    iterate approaches the flotation-draft equilibrium
    zb* = bl - hc*H + delta*U/E (delta = ramp*hc*H) MONOTONICALLY — it cannot
    overshoot at any dt (the reason the border budget is dt-robust where the
    explicit form dug km/step). ramp <= 0 is the binary gate, whose implicit
    solution is the Filippov sliding mode: the bed sticks at the flotation
    manifold z = bl - hc*H (no chatter possible). Verified closed-form-exact:
    residual < 2e-11 over 20 000 random draws (probe + build-time check)."""
    z1 = zb0 + (U - E) * dt          # f = 1 (fully grounded all step)
    z0 = zb0 + U * dt                # f = 0 (fully afloat all step)
    hcH = hc_over_H * H
    d = ramp * hcH
    if d <= 0.0:                     # binary gate: implicit = sliding mode
        if z1 + hcH >= bl:
            return z1
        if z0 + hcH <= bl:
            return z0
        return bl - hcH
    if z1 + hcH - bl >= d:
        return z1
    if z0 + hcH - bl <= 0.0:
        return z0
    a = E * dt / d                   # ramp branch (linear in z)
    return (zb0 + U * dt - a * (hcH - bl)) / (1.0 + a)


@numba.njit(cache=True)
def _lake_fill_sfr_2d(z_flat, stack, rec):
    """In-place monotone fill: walk stack outlet-first; any cell below its
    receiver gets raised to receiver level. The 2D analog of lake_fill_1d —
    relies on the in-house D8 receivers, routed on the eps-filled surface
    (:func:`siim._core.step.route_d8`; lake-interior cells point toward the
    spillway), so this single pass fills closed depressions to the spillway
    elevation. Boundary cells
    (rec == self) are untouched.
    """
    for inode in stack:
        r = rec[inode]
        if r != inode and z_flat[inode] < z_flat[r]:
            z_flat[inode] = z_flat[r]


@numba.njit(cache=True)
def _lake_fill_1d(zb, didx_l, didx_r, nx):
    """In-place monotone fill on the 1D bed: walk each flank from the divide
    outward and raise any node below its downstream (already-filled) receiver
    to it — the 1D analog of :func:`_lake_fill_sfr_2d`. Every closed basin
    spills at its downstream rim. ``zb`` is MODIFIED IN PLACE. njit'd because
    it is on the default mode-B 1D hot path (~33% of the step; audit m55)."""
    if didx_l >= 0:
        for i in range(1, didx_l + 1):
            if zb[i] < zb[i - 1]:
                zb[i] = zb[i - 1]
    if didx_r < nx:
        for i in range(nx - 2, didx_r - 1, -1):
            if zb[i] < zb[i + 1]:
                zb[i] = zb[i + 1]


@numba.njit(cache=True)
def _glac_fast_solve_modeA_sfr(z_flat, ice_flux, water_flux, H_flat, law_code, p,
                               dt, lengths, stack, rec):
    """SFR + mode A (z-tracking), law-agnostic skeleton.

    One ``@njit(cache=True)`` kernel for all three sliding laws (see the mode-B
    skeleton :func:`_glac_fast_solve_modeB_sfr` for the dispatch design). Mode A
    tracks the ice surface ``z_flat`` directly, so H is a per-node local solve
    from the surface slope ``S = (z_i - z_r)/L`` — exactly the ``from_slope``
    branch of :func:`_modeb_closure` (hc_over_H is irrelevant when the surface is
    tracked, so 1.0 is passed) — and there is no lake-fill, border-bed budget,
    ``surface_out`` or ``hc_over_H``. The law enters only at the H-closure and the
    erosion step, both dispatched on ``law_code``; the thin wrappers pass their
    ``LAW_*`` code and 0.0 for the inactive-law constants (which reach only the
    unused branch). ``z_flat`` and ``H_flat`` are MODIFIED IN PLACE.

    Parameters
    ----------
    z_flat : ndarray
        Ice surface elevation, flattened — MODIFIED IN PLACE.
    ice_flux, water_flux : ndarray
        Accumulated ice / water flux (m^3/yr), flattened.
    H_flat : ndarray
        Ice thickness (m), flattened — MODIFIED IN PLACE.
    law_code : int
        ``LAW_EFFEXP`` / ``LAW_POWER`` / ``LAW_COULOMB`` (see _core.solvers).
    p : GlacialParams
        Packed law/physics constants (see :mod:`siim._core.params`). Notable
        field: ``cg`` = ``alpha_g * kt * (2*Ac/5) * (rho_g*g)^3`` [m^-3 yr^-1]
        (kt absorbed).
    lengths : ndarray
        Distance from each node to its receiver (m).
    stack : ndarray
        Topological sort, outlet-first (downstream → upstream: each receiver
        precedes its donors).
    rec : ndarray
        Receiver indices.
    """
    Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p, lambda_c, tau_c, coulomb_clamp, rho_g_g, hc_over_H, D_H = p
    nn = z_flat.shape[0]
    zo = z_flat.copy()  # pre-erosion ice surface

    # --- Ice thickness: per-node H from the local surface slope (the
    # from_slope branch of the mode-B closure). ---
    for i in range(nn):
        r = rec[i]
        if r != i and ice_flux[i] > 0.0 and lengths[i] > 0.0:
            S = (z_flat[i] - z_flat[r]) / lengths[i]
            if S > 0.0:
                H_flat[i] = _modeb_closure(
                    law_code, True, S, ice_flux[i], 0.0, 1.0,
                    cg, lambda_p, lambda_c, tau_c, rho_g_g, coulomb_clamp)
            else:
                H_flat[i] = 0.0
        else:
            H_flat[i] = 0.0

    # Clean up H: remove negatives and NaNs
    for i in range(nn):
        if H_flat[i] < 0.0 or H_flat[i] != H_flat[i]:
            H_flat[i] = 0.0

    # --- Erosion: erode the surface in place (per-law dispatch; mode A erodes
    # z_flat directly against its pre-erosion copy zo, no lake-fill). ---
    _erode_modeb_sfr(law_code, z_flat, zo, water_flux, ice_flux, H_flat,
                     Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p,
                     lambda_c, tau_c, coulomb_clamp, rho_g_g,
                     dt, lengths, stack, rec)

@numba.njit(cache=True)
def _glac_fast_solve_modeA_dinf(z_flat, ice_flux, water_flux, H_flat, law_code, p,
                                dt, stack, nb_receivers, receivers, weights,
                                lengths):
    """D-inf + mode A (z-tracking), law-agnostic skeleton.

    The D-inf twin of :func:`_glac_fast_solve_modeA_sfr`: H is solved per node
    from the weighted-mean per-cell slope ``S = Σ_k w_k·max(0, (z_i-z_rk)/L_k)``
    over the cell's D-inf receivers — that single effective slope feeds the same
    ``from_slope`` branch of :func:`_modeb_closure` (hc_over_H irrelevant, 1.0 passed).
    Erosion uses the D-inf eroders via :func:`_erode_modeb_dinf` on
    ``(z_flat, zo)``. ``z_flat`` and ``H_flat`` are MODIFIED IN PLACE.
    """
    Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p, lambda_c, tau_c, coulomb_clamp, rho_g_g, hc_over_H, D_H = p
    nn = z_flat.shape[0]
    zo = z_flat.copy()

    # --- Ice thickness: H from the weighted-mean per-cell slope ---
    for i in range(nn):
        if ice_flux[i] <= 0.0:
            H_flat[i] = 0.0
            continue
        n_rec = nb_receivers[i]
        if n_rec == 0 or (n_rec == 1 and receivers[i, 0] == i):
            H_flat[i] = 0.0
            continue
        S = 0.0
        for k in range(n_rec):
            L = lengths[i, k]
            if L <= 0.0:
                continue
            r = receivers[i, k]
            dz = z_flat[i] - z_flat[r]
            if dz > 0.0:
                S += weights[i, k] * (dz / L)
        if S > 0.0:
            H_flat[i] = _modeb_closure(
                law_code, True, S, ice_flux[i], 0.0, 1.0,
                cg, lambda_p, lambda_c, tau_c, rho_g_g, coulomb_clamp)
        else:
            H_flat[i] = 0.0
    for i in range(nn):
        if H_flat[i] < 0.0 or H_flat[i] != H_flat[i]:
            H_flat[i] = 0.0

    # --- Erosion: D-inf eroders on the surface in place (per-law dispatch) ---
    _erode_modeb_dinf(law_code, z_flat, zo, water_flux, ice_flux, H_flat,
                      Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p,
                      lambda_c, tau_c, coulomb_clamp, rho_g_g, dt,
                      stack, nb_receivers, receivers, weights, lengths)

@numba.njit(cache=True, inline='always')
def _walk_node_sfr(inode, zb_flat, ice_flux, H_flat, law_code, Lg, rec, hcc,
                   cg, lambda_p, lambda_c, tau_c, rho_g_g, coulomb_clamp,
                   warm_H):
    """One node of the SFR mode-B joint walk (step 1 of
    :func:`_glac_fast_solve_modeB_sfr`), its receiver already solved. It writes
    ``H_flat[inode]`` itself because an icy border is left as it is: the
    zero-gradient thickness is set after the interior is solved."""
    r = rec[inode]
    if r == inode:
        # border: ice-free -> H = 0; icy -> leave provisional here and
        # set the zero-gradient thickness after the interior is solved.
        if ice_flux[inode] <= 0.0:
            H_flat[inode] = 0.0
        return
    if ice_flux[inode] <= 0.0:
        H_flat[inode] = 0.0
        return
    L = Lg[inode]
    if L <= 0.0:
        H_flat[inode] = 0.0
        return
    zs_r = zb_flat[r] + hcc[r] * H_flat[r]
    a = zb_flat[inode] - zs_r
    H_flat[inode] = _modeb_closure(
        law_code, False, a, ice_flux[inode], L, hcc[inode],
        cg, lambda_p, lambda_c, tau_c, rho_g_g, coulomb_clamp,
        H0=H_flat[inode] if warm_H else np.nan)


@numba.njit(cache=True, parallel=True)
def _walk_modeb_sfr_subtrees(zb_flat, ice_flux, H_flat, law_code, Lg, rec, hcc,
                             cg, lambda_p, lambda_c, tau_c, rho_g_g,
                             coulomb_clamp, warm_H,
                             trunk, n_trunk, sub_nodes, bin_off, n_bins):
    """One pass of the SFR joint walk on the subtree schedule of
    :func:`siim._core.routing._subtrees_sfr`: the trunk serially, then the bins
    under one ``prange``. The stack walk's result bit for bit at any thread
    count (each node reads its receiver alone and writes itself alone)."""
    for j in range(n_trunk):
        _walk_node_sfr(trunk[j], zb_flat, ice_flux, H_flat, law_code, Lg, rec,
                       hcc, cg, lambda_p, lambda_c, tau_c, rho_g_g,
                       coulomb_clamp, warm_H)
    for b in numba.prange(n_bins):
        for k in range(bin_off[b], bin_off[b + 1]):
            _walk_node_sfr(sub_nodes[k], zb_flat, ice_flux, H_flat, law_code,
                           Lg, rec, hcc, cg, lambda_p, lambda_c, tau_c,
                           rho_g_g, coulomb_clamp, warm_H)


def flat_datum(bl, nn):
    """A base level as the kernels' flat ``(nn,)`` field: the per-side field
    itself, or a scalar (possibly a size-1 clock slice) broadcast."""
    bl = np.asarray(bl, dtype=np.float64)
    if bl.size == nn:
        return np.ascontiguousarray(bl.ravel())
    return np.full(nn, float(bl.ravel()[-1]))


def last_finite(bl, bl_prev):
    """The base level a fall is measured from after a step at ``bl``: ``bl``,
    or ``bl_prev`` where ``bl`` is infinite (no water)."""
    return np.where(np.isfinite(bl), bl, bl_prev)


@numba.njit(cache=True)
def _outlets_follow_bl(zb_flat, H_flat, rec, bl, bl_prev):
    """A falling base level takes the coast down with it: each ice-free outlet
    (``rec[i] == i``) whose bed stood at or below the last finite datum
    ``bl_prev[i]`` and now stands above ``bl[i]`` moves to ``bl[i]``, IN PLACE,
    before the erosion view is built, and the interior erodes to it as a
    knickpoint. Without it the view's floor ``max(zb, bl)`` transmits a rise
    alone. An outlet above ``bl_prev`` (a high edge) or under ice stays, and
    all of them where ``bl`` is -inf (no water)."""
    for i in range(zb_flat.shape[0]):
        if (rec[i] == i and H_flat[i] <= 0.0
                and -np.inf < bl[i] < zb_flat[i] <= bl_prev[i]):
            zb_flat[i] = bl[i]


@numba.njit(cache=True)
def _glac_fast_solve_modeB_sfr(zb_flat, ice_flux, water_flux,
                               H_flat, surface_out,
                               law_code, p,
                               dt, lengths, stack, rec,
                               ny, nx, dx_cell, dy_cell, border_bed_uplift,
                               bl=_BL, gate=_FLOT_GATE, ramp=_FLOT_RAMP,
                               wrap_y=False, wrap_x=False,
                               parallel_erode=False, hc_cell=None,
                               warm_H=False, subtree_target=0, bl_prev=None):
    """SFR + mode B (zb-tracking joint walk + lake-fill), law-agnostic skeleton.

    One ``@njit(cache=True)`` kernel for all three sliding laws; the per-law
    physics is reached through the ``law_code`` dispatch at the two sites that
    vary — the joint-walk H-closure (:func:`_modeb_closure`) and the erosion
    step (:func:`_erode_modeb_sfr`). Everything else (the outflow base-level
    ice BC, the two-view waterline lake-fill and the interior flotation ramp)
    is law-agnostic. The thin public wrappers pass their law's ``LAW_*`` code
    and 0.0 for the inactive-law constants, which reach only the unused
    dispatch branch.

    Base-level ice border = OUTFLOW: the domain
    edge is an arbitrary cut through a continuing glacier. A through-flowing
    border gets zero-gradient thickness ``H_border = H_dominant_donor`` (the
    max-ice-flux interior donor), and its bed keeps eroding by the IMPLICIT
    BORDER BUDGET ``dzb/dt = U - f*E`` — E the glacial law on the interior
    ARRIVAL slope, f the flotation ramp — integrated by the closed-form
    backward-Euler step :func:`_implicit_border_step`, so the bed approaches
    the flotation-draft equilibrium ``zb* = bl - hc*H + delta*U/E``
    monotonically at any dt. The waterline-flotation gate (``gate``/``ramp``)
    is the rho_i = rho_w effective-pressure law, applied to the interior
    erosion delta via :func:`_flot_factor` and inside the border step
    (``ramp = 0`` is the hard binary gate / its Filippov sliding mode).

    Parameters
    ----------
    zb_flat : ndarray
        Bedrock, flat — uplift already applied; MODIFIED IN PLACE.
    ice_flux, water_flux : ndarray
        Accumulated ice / water flux (m^3/yr), flattened. The interior
        flotation ramp, H-closure, erosion, the dominant-donor pick and the
        border icy/ice-free switch all read ``ice_flux``.
    H_flat : ndarray
        Ice thickness; previous-step value on input, MODIFIED IN PLACE.
    surface_out : ndarray
        Filled with zb + hcc*H_new (the new ice surface; hcc = the per-cell
        datum, ``hc_over_H`` everywhere unless ``hc_cell`` is given) on return.
    law_code : int
        ``LAW_EFFEXP`` / ``LAW_POWER`` / ``LAW_COULOMB`` (see _core.solvers).
    p : GlacialParams
        Packed law/physics constants (see :mod:`siim._core.params`). Notable
        fields: ``D_H`` (H diffusivity [m^2/yr]; 0 disables, sub-stepped CFL)
        and ``hc_over_H`` (centerline-to-mean depth ratio; zs = zb + hc_over_H*H).
    border_bed_uplift : ndarray
        Flat (nn,) uplift rate (m/yr); only border (self-receiving) cells are
        read — the U in the icy border budget and the rate of the ice-free
        post-glacial recovery toward bl.
    bl : float or ndarray
        Base level: the per-step water-line (Dirichlet) datum. Replaces the
        literal 0 at every waterline site — the ice-free-border erosion-view
        floor + lake-fill seed, the border recovery threshold, and the
        flotation reference. A scalar is the single domain-wide datum
        (default 0.0, bit-for-bit with the historical hard-coded datum); a
        flat ``(nn,)`` array carries each base-level BORDER node's own side
        datum (per-side ``bl``), and every interior node then inherits the
        datum of the outlet its basin drains to (step 0a).
    bl_prev : ndarray, optional
        Flat ``(nn,)``: the last finite ``bl`` at the border nodes, for
        :func:`_outlets_follow_bl`. None = base level is not falling.
    gate : bool
        Waterline-flotation gate (default constants.FLOTATION_GATE = True):
        the rho_i = rho_w effective-pressure law. Interior: scales the erosion
        delta. Border: the physical bound inside the implicit budget. Off is
        for diagnostics only — it un-bounds the border (f == 1, measured
        runaway).
    ramp : float
        Flotation-ramp width gamma (default constants.FLOTATION_RAMP = 0.1):
        glacial erosion is scaled by
        ``f = clip((zs - bl)/(gamma*hc*H), 0, 1)`` instead of the hard on/off
        switch. 0 = the hard binary gate (interior bit-for-bit; at the border
        its implicit solution is the flotation sliding mode). Safe ceiling 0.2
        (see constants.FLOTATION_RAMP). Only active when ``gate`` is on.
    parallel_erode : bool
        Run the joint walk and the erosion step in parallel on independent
        subtrees of the flow graph (_core.routing._subtrees_sfr +
        _walk_modeb_sfr_subtrees and eroders._erode_modeb_sfr_subtrees).
        BIT-FOR-BIT with the serial walk and eroder at any thread count
        (disjoint writes, identical per-node arithmetic; pinned by
        test_parallel_erode). Default False.
    warm_H : bool
        Warm starts (the model's ``warm_start``): each joint-walk closure
        starts from the cell's incoming H, and the Coulomb erosion Newton's
        inner H solves from the previous residual's. Results move only within
        solver tolerance. False (default) = the cold path, bit for bit.
    subtree_target : int
        Under ``parallel_erode``, the most nodes a subtree bin holds (the
        ``target`` of _core.routing._subtrees_sfr); a node draining more is on
        the serial trunk, so 0 (default) walks every node serially.
        Scheduling only: results do not depend on it. run_modeB_kernel passes
        the constants.PARALLEL_SUBTREE_* value.
    """
    Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p, lambda_c, tau_c, coulomb_clamp, rho_g_g, hc_over_H, D_H = p
    nn = zb_flat.shape[0]
    # Per-cell channel-floor datum (mode D's valley <-> sheet map, constants.
    # HC_SHEET): hcc[i]*H is the ice column every surface below is built
    # from. None = the run's scalar everywhere (hcc[i] == hc_over_H bit-for-bit).
    # lazy: one nn-float fill per call outside mode D (~1-2 ms at 1000^2,
    # beside this kernel's own nn allocations); upgrade path: a per-run scratch
    # handed down from run_modeB_kernel.
    if hc_cell is None:
        hcc = np.full(nn, hc_over_H)
    else:
        hcc = hc_cell

    # --- 0a. Per-node water datum: ``bl`` carries each base-level BORDER
    # node's own side datum (a scalar broadcasts to the uniform field, so the
    # single-datum case is bit-for-bit), and every interior node inherits the
    # datum of the OUTLET its basin drains to. The stack is receiver-first, so
    # one forward pass resolves it; a self-receiving node (a border, or an
    # interior pit the fill left) keeps its own entry. ---
    bl_node = np.zeros(nn) + bl
    for inode in stack:
        r = rec[inode]
        if r != inode:
            bl_node[inode] = bl_node[r]

    # --- 0. Dominant donor per cell (the max-ice-flux cell draining into it).
    # A border reads dom for its zero-gradient thickness (step 1) and the
    # arrival slope of its implicit bed budget (step 5b). ---
    dom = np.full(nn, -1, dtype=np.int64)
    any_icy_border = False
    for i in range(nn):
        r = rec[i]
        if r == i:
            if ice_flux[i] > 0.0:
                any_icy_border = True
            continue
        if ice_flux[i] > 0.0 and (dom[r] < 0 or ice_flux[i] > ice_flux[dom[r]]):
            dom[r] = i

    # --- 1. Joint walk for H on zb (outlet-first; receiver visited before cell).
    # OUTFLOW border = zero-gradient thickness H_border = H_dominant_donor,
    # resolved by a 2-pass walk when any border is icy (the donor is visited
    # AFTER the border, so pass 1 uses the lagged border H as a bounded
    # provisional and pass 2 the corrected one — the 2D twin of siim1d's 2-pass
    # _diag_walk). Ice-free borders get H = 0. Under parallel_erode the walk
    # and the eroder (step 4) share one subtree schedule. ---
    if parallel_erode:
        trunk, n_trunk, sub_nodes, bin_off, n_bins = _subtrees_sfr(
            stack, rec, subtree_target)
    n_pass = 2 if any_icy_border else 1
    for _pass in range(n_pass):
        if parallel_erode:
            _walk_modeb_sfr_subtrees(
                zb_flat, ice_flux, H_flat, law_code, lengths, rec, hcc,
                cg, lambda_p, lambda_c, tau_c, rho_g_g, coulomb_clamp, warm_H,
                trunk, n_trunk, sub_nodes, bin_off, n_bins)
        else:
            for inode in stack:
                _walk_node_sfr(inode, zb_flat, ice_flux, H_flat, law_code, lengths,
                               rec, hcc, cg, lambda_p, lambda_c, tau_c,
                               rho_g_g, coulomb_clamp, warm_H)
        if any_icy_border:
            for i in range(nn):
                if rec[i] == i and ice_flux[i] > 0.0:
                    # zero-gradient thickness; 0 with no icy donor (the 1D twin; audit #14)
                    H_flat[i] = H_flat[dom[i]] if dom[i] >= 0 else 0.0

    # --- 1b. Pre-diffusion H scrub: heal negative/NaN H from Newton edge cases
    # BEFORE diffusion, so one bad cell can't spread through the 5-point stencil
    # (the per-substep clamp catches negatives but not NaN; audit m18). ---
    for i in range(nn):
        if H_flat[i] < 0.0 or H_flat[i] != H_flat[i]:
            H_flat[i] = 0.0

    # --- 2. Optional H diffusion (seam-aware on looped axes; audit m16) ---
    _diffuse_H_2d(H_flat, ny, nx, dx_cell, dy_cell, D_H, dt, wrap_y, wrap_x)

    # --- 2b. Post-diffusion scrub: re-zero H at ice-free cells so diffusion
    # can't leave a phantom ice apron past the terminus (1D mode-B parity;
    # audit m15), and heal any residual negative/NaN before the filled view,
    # the width carve, or the output surface. ---
    for i in range(nn):
        if ice_flux[i] <= 0.0 or H_flat[i] < 0.0 or H_flat[i] != H_flat[i]:
            H_flat[i] = 0.0

    if bl_prev is not None:
        _outlets_follow_bl(zb_flat, H_flat, rec, bl_node, bl_prev)

    # --- 3. Build z' = zb + hcc*H and lake-fill in place via stack walk.
    # An ICE-FREE border presents the WATER LINE max(.., bl) BEFORE the fill
    # (rho_i = rho_w: a still-water border below the datum is open water), so
    # the fill propagates the waterline across the submerged connected reach —
    # those nodes see delta = 0 and the rock problem grades to the datum. An
    # ICY (outflow) border is a free outflow: it keeps its true surface (the
    # through-flowing ice is not still base water), so the interior grades to
    # the real border surface, not to bl. ---
    z_filled = np.empty(nn)
    for i in range(nn):
        z_filled[i] = zb_flat[i] + hcc[i] * H_flat[i]
        if rec[i] == i and H_flat[i] <= 0.0 and z_filled[i] < bl_node[i]:
            z_filled[i] = bl_node[i]
    _lake_fill_sfr_2d(z_filled, stack, rec)
    z_pre = z_filled.copy()

    # --- 4. Erode the lake-filled view in place (per-law dispatch; serial
    # walk, or subtree-scheduled parallel under the parallel_erode toggle —
    # bit-for-bit twins). ---
    if parallel_erode:
        _erode_modeb_sfr_subtrees(law_code, z_filled, z_pre, water_flux,
                                  ice_flux, H_flat,
                                  Ko, Co, ce, n, nu, m, mu, cg, alpha_g,
                                  lambda_p, lambda_c, tau_c, coulomb_clamp,
                                  rho_g_g, dt, lengths, rec, trunk, n_trunk,
                                  sub_nodes, bin_off, n_bins, warm_H=warm_H)
    else:
        _erode_modeb_sfr(law_code, z_filled, z_pre, water_flux, ice_flux,
                         H_flat,
                         Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p,
                         lambda_c, tau_c, coulomb_clamp, rho_g_g,
                         dt, lengths, stack, rec, warm_H=warm_H)

    # --- 5. Erosion delta to zb (delta ≈ 0 inside lakes; carves persist).
    # Flotation gate: scale the glacial-erosion delta at an icy interior cell by
    # the effective-pressure ramp f (_flot_factor: f = 0 exactly for zs <= bl —
    # no erosion beneath the waterline; ramp = 0 = the hard binary gate). The
    # carve is throttled for free downstream: the scaled bed drop IS the source
    # E_c the carve reads, and an afloat source has E_c = 0 and carves nothing
    # (siim/_core/carve.py). ---
    for i in range(nn):
        delta = z_pre[i] - z_filled[i]
        if delta > 0.0:
            if gate and H_flat[i] > 0.0:
                f = _flot_factor(zb_flat[i] + hcc[i] * H_flat[i],
                                 H_flat[i], bl_node[i], hcc[i], ramp)
                if f <= 0.0:
                    continue
                delta *= f
            zb_flat[i] -= delta

    # --- 5b. Border bed at base-level outlets (OUTFLOW BC): the IMPLICIT
    # BORDER BUDGET. An icy border bed
    # keeps ERODING — dzb/dt = U − f·E with E the glacial law on the ARRIVAL
    # slope (the interior flow slope one cell inside: the dominant donor's own
    # upstream surface slope, floored at S_FLOOR_BC — the ~0 local slope of
    # zero-gradient-H would starve it into a sill) and f the flotation ramp —
    # integrated by the CLOSED-FORM backward-Euler step (_implicit_border_step),
    # so the bed approaches the flotation-draft equilibrium
    # zb* = bl − hc·H + δ·U/E monotonically at any dt (no explicit overshoot,
    # no single-cell pits, no sill: the digging border always hands the donor a
    # real receiver drop). gate off → f ≡ 1, the unbounded control (diagnostics
    # only). Ice-free, a bed below the datum rises tectonically toward bl
    # (post-glacial recovery). ---
    for i in range(nn):
        if rec[i] != i:
            continue
        if ice_flux[i] > 0.0:
            d = dom[i]
            S_arr = _S_FLOOR
            if d >= 0:
                d2 = dom[d]
                if d2 >= 0 and lengths[d2] > 0.0:
                    s = (zb_flat[d2] + hcc[d2] * H_flat[d2]
                         - zb_flat[d] - hcc[d] * H_flat[d]) / lengths[d2]
                    if s > S_arr:
                        S_arr = s
            E = _modeb_border_erosion(law_code, ice_flux[i], S_arr,
                                      H_flat[i], Co, mu, nu, ce, cg,
                                      alpha_g, lambda_p)
            if gate:
                zb_flat[i] = _implicit_border_step(
                    zb_flat[i], border_bed_uplift[i], E, dt,
                    H_flat[i], hcc[i], bl_node[i], ramp)
            else:                    # unbounded control (diagnostics only)
                zb_flat[i] += (border_bed_uplift[i] - E) * dt
        elif zb_flat[i] < bl_node[i]:
            zb_flat[i] = min(zb_flat[i] + border_bed_uplift[i] * dt,
                             bl_node[i])

    # --- 6. Output surface = zb + hcc*H — the TRUE state everywhere: a relict
    # drowned border bed shows through below bl, an icy through-flowing (outflow)
    # border stands at its true surface, and interior trough cells present their
    # drowned bed (mass balance melts at the real deep elevation, ice flux dies
    # crossing an empty trough). The ice-free-border floor + lake fill live ONLY
    # in the erosion working view (steps 3-4); water is a display layer at bl. ---
    for i in range(nn):
        surface_out[i] = zb_flat[i] + hcc[i] * H_flat[i]

@numba.njit(cache=True)
def _dinf_modeB_recv(zb_flat, H_flat, inode, nb_receivers, receivers,
                     weights, lengths, hcc):
    """Effective receiver for the joint walk: a = zb_i − Z̄ and L̄ from the
    weighted receiver surfaces (receivers already solved — stack order).
    Returns (a, L_eff, ok)."""
    A = 0.0
    B = 0.0
    for k in range(nb_receivers[inode]):
        r = receivers[inode, k]
        L = lengths[inode, k]
        w = weights[inode, k]
        if L <= 0.0 or w <= 0.0 or r == inode:
            continue
        zs_r = zb_flat[r] + hcc[r] * H_flat[r]
        A += w / L
        B += w * zs_r / L
    if A <= 0.0:
        return 0.0, 0.0, False
    L_eff = 1.0 / A
    return zb_flat[inode] - B * L_eff, L_eff, True

@numba.njit(cache=True)
def _dinf_modeB_filled_view(zb_flat, H_flat, receivers, hcc, ny, nx,
                            wrap_y, wrap_x, bl_node):
    """Erosion working view: z' = zb + hcc*H with ICE-FREE borders floored
    at their own water line ``bl_node[i]``, depression-filled by the flat
    (eps = 0) priority flood
    seeded at the borders — the 2D generalization of the SFR lake-fill stack
    walk. An ICY (outflow) border keeps its true surface (a free outflow, not
    still base water). Returns the filled view."""
    nn = zb_flat.shape[0]
    z_raw = np.empty(nn)
    interior = np.empty(nn, dtype=np.int8)
    for i in range(nn):
        z_raw[i] = zb_flat[i] + hcc[i] * H_flat[i]
        if receivers[i, 0] == i:
            interior[i] = 0
            if H_flat[i] <= 0.0 and z_raw[i] < bl_node[i]:
                z_raw[i] = bl_node[i]
        else:
            interior[i] = 1
    z_filled = np.empty(nn)
    _priority_flood_eps(z_raw, ny, nx, interior, 0.0, wrap_y, wrap_x,
                        z_filled)
    return z_filled

@numba.njit(cache=True)
def _glac_fast_solve_modeB_dinf(zb_flat, ice_flux, water_flux, H_flat,
                                surface_out, law_code, p,
                                dt, stack, nb_receivers, receivers, weights,
                                lengths,
                                ny, nx, dx_cell, dy_cell,
                                border_bed_uplift, wrap_y, wrap_x,
                                bl=_BL, gate=_FLOT_GATE, ramp=_FLOT_RAMP,
                                parallel_erode=False, slope_normalise=False,
                                hc_cell=None, warm_H=False, erode_min=0,
                                bl_prev=None):
    """D-inf + mode B, law-agnostic skeleton.

    The D-inf twin of :func:`_glac_fast_solve_modeB_sfr` and the routing twin of
    :func:`_glac_fast_solve_modeA_dinf`: same six-step structure (joint walk,
    diffuse, filled view, erode, implicit border budget, output surface) over the
    D-inf graph. The joint walk visits the donor-first stack in REVERSE
    (receivers-first) and collapses the weighted receiver surfaces to a single
    effective receiver (:func:`_dinf_modeB_recv`, ``a = zb_i - Z̄`` and
    ``L̄``), so the per-law H-closure is the SAME :func:`_modeb_closure`
    used by SFR; erosion is the D-inf dispatch :func:`_erode_modeb_dinf`. See
    the D-inf mode-B block comment above. Thin wrappers pass their ``LAW_*``
    code and 0.0 for the inactive-law constants. ``zb_flat`` / ``H_flat`` are
    MODIFIED IN PLACE and ``surface_out`` is filled.

    OUTFLOW base-level ice BC (see the SFR twin): a through-flowing border
    gets zero-gradient thickness ``H_border = H_dominant_donor`` (max ice flux
    into it) and its bed erodes by the IMPLICIT BORDER BUDGET on the interior
    arrival slope (:func:`_implicit_border_step`, ramp-bounded at the
    flotation draft). The flotation ``gate``/``ramp`` is the rho_i = rho_w
    effective-pressure law (``ramp`` = gamma; 0 = the hard binary gate /
    sliding mode). ``bl`` is the per-step water-line datum — a scalar
    (default 0.0 = bit-for-bit) or a flat ``(nn,)`` per-side border datum
    resolved to the interior by the dominant-receiver basin-outlet walk (see
    the SFR twin).
    ``parallel_erode``: level-scheduled parallel erosion step,
    bit-for-bit with the serial eroder (see the SFR twin); it acts under
    ``slope_normalise`` only. Default False.
    ``erode_min``: the effective-receiver eroder runs a level of fewer nodes
    serially (0, the default: every level in parallel); scheduling only,
    results do not depend on it. run_modeB_kernel passes the
    constants.PARALLEL_ERODE_LEVEL_MIN values. The joint walk stays serial
    here: level-scheduled it gains nothing (conventions.md, 2026-11-13 and
    2026-12-07).

    ``slope_normalise`` (kernel default False; the facades pass the
    router-derived value, see
    ``siim._core.router.SLOPE_NORMALISED_ROUTERS``): divide every effective
    slope by the per-cell ``gamma = |sum_k w_k*e_k|``, applied as gamma-scaled
    link lengths (:func:`siim._core.routing.gamma_scaled_lengths`). The CLOSURE
    reduction and the EROSION step both read the scaled array, so thickness and
    erosion see the same effective slope -- and erosion switches to the
    EFFECTIVE-RECEIVER eroders (:func:`siim._core.eroders._erode_modeb_eff`),
    which collapse the fan to the closure's own ``(Z̄, L̄_eff = gamma*L̄)``;
    scaled lengths alone would be exact only at residual exponent 1 (Jensen; see
    the eroders block comment). The step-5b border budget deliberately keeps the
    RAW lengths, because its arrival slope is a single donor-to-donor EDGE, not
    a multi-receiver reduction, and gamma is not defined for it. Router-gated
    by :data:`siim._core.router.SLOPE_NORMALISED_ROUTERS`: on by default for
    every multi-receiver router (D-inf since 2026-09-05, and MFD), off for SFR,
    where gamma == 1 identically. See ``constants.MFD_GAMMA_FLOOR``.

    ``warm_H``: the solver warm starts of the SFR twin (default False = cold;
    the non-normalised D-inf eroders always run cold).
    """
    Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p, lambda_c, tau_c, coulomb_clamp, rho_g_g, hc_over_H, D_H = p
    nn = zb_flat.shape[0]
    # Per-cell channel-floor datum (mode D's valley <-> sheet map, constants.
    # HC_SHEET): hcc[i]*H is the ice column every surface below is built
    # from. None = the run's scalar everywhere (hcc[i] == hc_over_H bit-for-bit).
    # lazy: one nn-float fill per call outside mode D (~1-2 ms at 1000^2,
    # beside this kernel's own nn allocations); upgrade path: a per-run scratch
    # handed down from run_modeB_kernel.
    if hc_cell is None:
        hcc = np.full(nn, hc_over_H)
    else:
        hcc = hc_cell

    # Effective-slope normalisation: one (n, k) scaled-length array per step,
    # shared by the closure reduction (step 1) and the eroders (step 4).
    if slope_normalise:
        lengths_s = gamma_scaled_lengths(receivers, weights, nb_receivers,
                                         lengths, ny, nx, dx_cell, dy_cell,
                                         wrap_y, wrap_x)
    else:
        lengths_s = lengths

    # --- 0a. Per-node water datum (see the SFR twin): border nodes carry their
    # own side's datum, interior nodes inherit their basin OUTLET's. The D-inf
    # stack is donor-first, so the resolving pass runs in REVERSE, following the
    # DOMINANT (largest-weight) receiver — slot 0 is the cardinal facet of the
    # _dinf_pack layout, not necessarily the bigger share, so the argmax is
    # taken explicitly (ties keep slot 0). ``receivers[i, 0] == i`` stays the
    # border marker the rest of the kernel uses. ---
    bl_node = np.zeros(nn) + bl
    for idx in range(stack.shape[0] - 1, -1, -1):
        inode = stack[idx]
        r = receivers[inode, 0]
        if r == inode:
            continue                             # outlet: keeps its own datum
        w_max = weights[inode, 0]
        for k in range(1, nb_receivers[inode]):
            if weights[inode, k] > w_max:
                w_max = weights[inode, k]
                r = receivers[inode, k]
        bl_node[inode] = bl_node[r]

    # --- 0. Dominant donor per cell (max-ice-flux donor over its D-inf
    # receivers); borders read it for zero-gradient thickness (step 1) and
    # the arrival slope of the implicit bed budget (step 5b; see the SFR
    # twin). ---
    dom = np.full(nn, -1, dtype=np.int64)
    any_icy_border = False
    for i in range(nn):
        if ice_flux[i] <= 0.0:
            continue
        if receivers[i, 0] == i:
            any_icy_border = True
            continue
        for k in range(nb_receivers[i]):
            r = receivers[i, k]
            if r == i:
                continue
            if dom[r] < 0 or ice_flux[i] > ice_flux[dom[r]]:
                dom[r] = i

    # --- 1. joint walk (receivers-first = reversed donor-first stack). OUTFLOW
    # border = zero-gradient thickness from the dominant donor, resolved by the
    # same 2-pass scheme as the SFR twin (donor visited after the border). ---
    n_pass = 2 if any_icy_border else 1
    for _pass in range(n_pass):
        for idx in range(stack.shape[0] - 1, -1, -1):
            inode = stack[idx]
            if receivers[inode, 0] == inode:
                # border: ice-free -> H = 0; icy -> zero-gradient set below.
                if ice_flux[inode] <= 0.0:
                    H_flat[inode] = 0.0
                continue
            if ice_flux[inode] <= 0.0:
                H_flat[inode] = 0.0
                continue
            a, L_eff, ok = _dinf_modeB_recv(zb_flat, H_flat, inode, nb_receivers,
                                            receivers, weights, lengths_s,
                                            hcc)
            if not ok:
                H_flat[inode] = 0.0
                continue
            H_flat[inode] = _modeb_closure(
                law_code, False, a, ice_flux[inode], L_eff, hcc[inode],
                cg, lambda_p, lambda_c, tau_c, rho_g_g, coulomb_clamp,
                H0=H_flat[inode] if warm_H else np.nan)
        if any_icy_border:
            for i in range(nn):
                if receivers[i, 0] == i and ice_flux[i] > 0.0:
                    # zero-gradient thickness; 0 with no icy donor (as the SFR twin)
                    H_flat[i] = H_flat[dom[i]] if dom[i] >= 0 else 0.0

    # --- 1b. pre-diffusion scrub: heal negative/NaN H before the stencil can
    # spread a bad cell (audit m18). ---
    for i in range(nn):
        if H_flat[i] < 0.0 or H_flat[i] != H_flat[i]:
            H_flat[i] = 0.0

    # --- 2. optional H diffusion (seam-aware on looped axes; m16) + post-scrub:
    # re-zero ice-free cells (no phantom apron past the terminus; 1D parity,
    # m15) and heal any residual negative/NaN. ---
    _diffuse_H_2d(H_flat, ny, nx, dx_cell, dy_cell, D_H, dt, wrap_y, wrap_x)
    for i in range(nn):
        if ice_flux[i] <= 0.0 or H_flat[i] < 0.0 or H_flat[i] != H_flat[i]:
            H_flat[i] = 0.0

    if bl_prev is not None:
        _outlets_follow_bl(zb_flat, H_flat, receivers[:, 0], bl_node, bl_prev)

    # --- 3. filled erosion view ---
    z_filled = _dinf_modeB_filled_view(zb_flat, H_flat, receivers, hcc,
                                       ny, nx, wrap_y, wrap_x, bl_node)
    z_pre = z_filled.copy()

    # --- 4. erode the filled view in place (per-law dispatch). Under
    # slope_normalise the EFFECTIVE-RECEIVER eroders run (serial walk, or
    # level-scheduled parallel under the parallel_erode toggle — bit-for-bit
    # twins):
    # the same single (Z̄, L̄_eff) the closure reduced to one step earlier, so
    # thickness and erosion see the same normalised slope (scaled lengths alone
    # would only be exact at residual exponent 1; see the eroders block
    # comment). Without it the per-receiver eroders run, serially always. ---
    if slope_normalise and parallel_erode:
        order, offsets, nlev = _levels_dinf(stack, nb_receivers, receivers)
        _erode_modeb_eff_levels(law_code, z_filled, z_pre, water_flux,
                                ice_flux, H_flat,
                                Ko, Co, ce, n, nu, m, mu, cg, alpha_g,
                                lambda_p, lambda_c, tau_c, coulomb_clamp,
                                rho_g_g, dt,
                                nb_receivers, receivers, weights, lengths_s,
                                order, offsets, nlev, erode_min,
                                warm_H=warm_H)
    elif slope_normalise:
        _erode_modeb_eff(law_code, z_filled, z_pre, water_flux, ice_flux,
                         H_flat,
                         Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p,
                         lambda_c, tau_c, coulomb_clamp, rho_g_g, dt,
                         stack, nb_receivers, receivers, weights, lengths_s,
                         warm_H=warm_H)
    else:
        _erode_modeb_dinf(law_code, z_filled, z_pre, water_flux, ice_flux,
                          H_flat,
                          Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p,
                          lambda_c, tau_c, coulomb_clamp, rho_g_g, dt,
                          stack, nb_receivers, receivers, weights, lengths_s)

    # --- 5. erosion delta to zb (flotation gate: scale icy interior cells by
    # the effective-pressure ramp f — f = 0 exactly for zs <= bl, no glacial
    # erosion below the waterline; ramp = 0 = binary; see the SFR twin). ---
    for i in range(nn):
        delta = z_pre[i] - z_filled[i]
        if delta > 0.0:
            if gate and H_flat[i] > 0.0:
                f = _flot_factor(zb_flat[i] + hcc[i] * H_flat[i],
                                 H_flat[i], bl_node[i], hcc[i], ramp)
                if f <= 0.0:
                    continue
                delta *= f
            zb_flat[i] -= delta

    # --- 5b. border bed: the IMPLICIT BORDER BUDGET on the arrival slope
    # (OUTFLOW BC; see _glac_fast_solve_modeB_sfr). The arrival slope is the
    # dominant donor's own upstream surface slope (one cell inside the border);
    # in D-inf the donor-to-dominant-donor edge length is looked up over the
    # inner donor's receivers. Closed-form implicit step, ramp-bounded at the
    # flotation draft.
    #
    # RAW lengths on purpose, even under slope_normalise: this is one donor-side
    # EDGE slope, not a multi-receiver reduction, so gamma is undefined for it
    # (mfd_router_plan.md, amendment b). Consequence, measured: under a widely
    # spreading router the dominant-donor chain can leave the border
    # DIAGONALLY, so on a cardinal plane the arrival slope is G/sqrt(2) where D8
    # sees G — the border column is the one place MFD does not reproduce the D8
    # mode-B step (pinned by test_mfd_routing's a7 border arm). ---
    for i in range(nn):
        if receivers[i, 0] != i:
            continue
        if ice_flux[i] > 0.0:
            d = dom[i]
            S_arr = _S_FLOOR
            if d >= 0:
                d2 = dom[d]
                if d2 >= 0:
                    L2 = 0.0
                    for k in range(nb_receivers[d2]):
                        if receivers[d2, k] == d:
                            L2 = lengths[d2, k]
                            break
                    if L2 > 0.0:
                        s = (zb_flat[d2] + hcc[d2] * H_flat[d2]
                             - zb_flat[d] - hcc[d] * H_flat[d]) / L2
                        if s > S_arr:
                            S_arr = s
            E = _modeb_border_erosion(law_code, ice_flux[i], S_arr,
                                      H_flat[i], Co, mu, nu, ce, cg,
                                      alpha_g, lambda_p)
            if gate:
                zb_flat[i] = _implicit_border_step(
                    zb_flat[i], border_bed_uplift[i], E, dt,
                    H_flat[i], hcc[i], bl_node[i], ramp)
            else:                    # unbounded control (diagnostics only)
                zb_flat[i] += (border_bed_uplift[i] - E) * dt
        elif zb_flat[i] < bl_node[i]:
            zb_flat[i] = min(zb_flat[i] + border_bed_uplift[i] * dt,
                             bl_node[i])

    # --- 6. output surface = zb + hc_over_H*H, the TRUE state everywhere
    # (true-state output convention; see the SFR twin's step 6). ---
    for i in range(nn):
        surface_out[i] = zb_flat[i] + hcc[i] * H_flat[i]


@numba.njit(cache=True)
def _diag_walk(zb, Qg, H_out, law_code, p, dx, didx_l, didx_r, nx, cs=None, wx=None,
               warm_H=False, relax_w=1.0):
    """Mode-B 1D joint walk (H + surface), law-agnostic skeleton.

    The 1D twin of the 2D mode-B skeletons. Walk both sides of the divide from
    the base-level outlets inward, solving H and z_s = zb + hc_over_H*H jointly
    per node. The per-law H-closure is the SAME ``_modeb_closure`` the 2D kernels
    use — the from-a branch with cell length L = dx at interior nodes. A
    through-flowing base-level outlet is an OUTFLOW border with zero-gradient
    thickness ``H_outlet = H_interior_neighbour``, resolved by a 2-pass walk (the
    neighbour is solved after the outlet, so pass 1 uses the lagged outlet H as a
    bounded provisional and pass 2 the corrected one). Qg = 0 keeps H = 0. Only
    the closure dispatch varies by law; the outflow outlet BC and the Qg<=0
    terminus are law-agnostic and live here. ``H_out`` is MODIFIED IN PLACE (its
    incoming value is the previous-step provisional); the thin wrappers pass
    their ``LAW_*`` code and 0.0 for the inactive-law constants.

    The 1D border bed (the implicit arrival-slope budget) lives in
    ``siim.siim1d._erode_border_bed_1d`` — this walk solves only H.

    ``cs``, ``wx`` (both omitted when off): siim1d's toe slope correction
    (``siim.siim1d.siim._toe_cells``). A node's slope is cs*(zs_i - zs_r)/dx, so
    its cell length is dx/cs, and where wx > 0 the receiver surface zs_r is
    extended to the sub-grid terminus by wx times the receiver's own
    downstream rise; where the solved corrected slope is no steeper than that
    rise over dx, the node is solved again at the uncorrected step (L = dx,
    the plain receiver), as ``siim.siim1d._toe_receiver``. The branch is
    judged on the closure's H, before siim1d's optional interior H diffusion.

    ``warm_H``: each closure starts from the node's incoming H (the previous
    step's, or pass 1's on pass 2) instead of its cold guess.

    ``relax_w`` (default 1.0 = instantaneous walk, bit for bit): when
    ``0 < relax_w < 1``, solves the Backward-Euler implicit thickness relaxation
    ``H_new = (1 - w)*H_old + w*H_closure(Qg, S_new)`` with
    ``w = dt / (dt + tau_H)`` via the exact algebraic rescaling
    ``a_eff = (zb + hc*(1 - w)*H_old - zr) / w``, ``L_eff = L / w`` so the same
    ``_modeb_closure`` solves ``H_c = (H_new - (1 - w)*H_old) / w`` in one call.
    Where ``Qg <= 0`` ice melts continuously as ``(1 - w)*H_old`` (snapped to 0
    below ``constants.H_RELAX_BARE_H``). Preserves the exact mode-B steady state
    while stabilizing overdeepened toes and suppressing bare-ramp dome-latching.
    """
    Ko, Co, ce, n, nu, m, mu, cg, alpha_g, lambda_p, lambda_c, tau_c, clamp, rho_g_g, hc_over_H, D_H = p
    relaxed = 0.0 < relax_w < 1.0
    omw = 1.0 - relax_w
    inv_w = 1.0 / relax_w if relaxed else 1.0
    H_old = H_out.copy() if relaxed else H_out
    # left side: outlet at i=0; walk i=1..didx_l, receiver is i-1.
    if didx_l >= 0:
        icy = Qg[0] > 0.0
        if not icy:
            if relaxed:
                h = omw * H_old[0]
                H_out[0] = 0.0 if h < _H_RELAX_BARE_H else h
            else:
                H_out[0] = 0.0
        for _pass in range(2 if icy else 1):
            for i in range(1, didx_l + 1):
                if Qg[i] <= 0.0:
                    if relaxed:
                        h = omw * H_old[i]
                        H_out[i] = 0.0 if h < _H_RELAX_BARE_H else h
                    else:
                        H_out[i] = 0.0
                    continue
                zs_r = zb[i - 1] + hc_over_H * H_out[i - 1]
                zr, L, rise = zs_r, dx, 0.0
                # the walk's copy of siim1d._toe_receiver's rule
                if cs is not None:
                    if wx[i] > 0.0 and i >= 2:
                        rise = max(zs_r - zb[i - 2] - hc_over_H * H_out[i - 2], 0.0)
                        zr += wx[i] * rise
                    L = dx / cs[i]
                H0 = H_out[i] if warm_H else np.nan
                if relaxed:
                    h_base = omw * H_old[i]
                    a_eff = (zb[i] + hc_over_H * h_base - zr) * inv_w
                    Hc = _modeb_closure(law_code, False, a_eff, Qg[i], L * inv_w,
                                        hc_over_H, cg, lambda_p, lambda_c,
                                        tau_c, rho_g_g, clamp, H0=H0)
                    H_new = h_base + relax_w * Hc
                    if rise > 0.0 and cs[i] * (zb[i] + hc_over_H * H_new - zr) <= rise:
                        a_eff0 = (zb[i] + hc_over_H * h_base - zs_r) * inv_w
                        Hc = _modeb_closure(law_code, False, a_eff0, Qg[i], dx * inv_w,
                                            hc_over_H, cg, lambda_p, lambda_c,
                                            tau_c, rho_g_g, clamp, H0=H0)
                        H_new = h_base + relax_w * Hc
                    H_out[i] = H_new
                else:
                    H_out[i] = _modeb_closure(law_code, False, zb[i] - zr, Qg[i], L,
                                              hc_over_H, cg, lambda_p, lambda_c,
                                              tau_c, rho_g_g, clamp, H0=H0)
                    # its fallback: a corrected slope no steeper than the bare rise
                    # takes the uncorrected step (without an extension it would be
                    # a non-positive slope, which the mode-B closure never yields)
                    if rise > 0.0 and cs[i] * (zb[i] + hc_over_H * H_out[i] - zr) <= rise:
                        H_out[i] = _modeb_closure(law_code, False, zb[i] - zs_r, Qg[i], dx,
                                                  hc_over_H, cg, lambda_p, lambda_c,
                                                  tau_c, rho_g_g, clamp, H0=H0)
            if icy:
                H_out[0] = H_out[1]                  # zero-gradient thickness
    # right side: outlet at i=nx-1; walk i=nx-2..didx_r, receiver is i+1
    if didx_r < nx:
        icy = Qg[nx - 1] > 0.0
        if not icy:
            if relaxed:
                h = omw * H_old[nx - 1]
                H_out[nx - 1] = 0.0 if h < _H_RELAX_BARE_H else h
            else:
                H_out[nx - 1] = 0.0
        for _pass in range(2 if icy else 1):
            for i in range(nx - 2, didx_r - 1, -1):
                if Qg[i] <= 0.0:
                    if relaxed:
                        h = omw * H_old[i]
                        H_out[i] = 0.0 if h < _H_RELAX_BARE_H else h
                    else:
                        H_out[i] = 0.0
                    continue
                zs_r = zb[i + 1] + hc_over_H * H_out[i + 1]
                zr, L, rise = zs_r, dx, 0.0
                # the walk's copy of siim1d._toe_receiver's rule (see the left side)
                if cs is not None:
                    if wx[i] > 0.0 and i + 2 < nx:
                        rise = max(zs_r - zb[i + 2] - hc_over_H * H_out[i + 2], 0.0)
                        zr += wx[i] * rise
                    L = dx / cs[i]
                H0 = H_out[i] if warm_H else np.nan
                if relaxed:
                    h_base = omw * H_old[i]
                    a_eff = (zb[i] + hc_over_H * h_base - zr) * inv_w
                    Hc = _modeb_closure(law_code, False, a_eff, Qg[i], L * inv_w,
                                        hc_over_H, cg, lambda_p, lambda_c,
                                        tau_c, rho_g_g, clamp, H0=H0)
                    H_new = h_base + relax_w * Hc
                    if rise > 0.0 and cs[i] * (zb[i] + hc_over_H * H_new - zr) <= rise:
                        a_eff0 = (zb[i] + hc_over_H * h_base - zs_r) * inv_w
                        Hc = _modeb_closure(law_code, False, a_eff0, Qg[i], dx * inv_w,
                                            hc_over_H, cg, lambda_p, lambda_c,
                                            tau_c, rho_g_g, clamp, H0=H0)
                        H_new = h_base + relax_w * Hc
                    H_out[i] = H_new
                else:
                    H_out[i] = _modeb_closure(law_code, False, zb[i] - zr, Qg[i], L,
                                              hc_over_H, cg, lambda_p, lambda_c,
                                              tau_c, rho_g_g, clamp, H0=H0)
                    if rise > 0.0 and cs[i] * (zb[i] + hc_over_H * H_out[i] - zr) <= rise:
                        H_out[i] = _modeb_closure(law_code, False, zb[i] - zs_r, Qg[i], dx,
                                                  hc_over_H, cg, lambda_p, lambda_c,
                                                  tau_c, rho_g_g, clamp, H0=H0)
            if icy:
                H_out[nx - 1] = H_out[nx - 2]        # zero-gradient thickness
