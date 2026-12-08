"""Mode B's single-flow step with the ice machinery off, for a 2D run in which
no ice can form (``fluvial_only``: a scalar zELA above the bed; driven by
:func:`siim._core.driver.run_loop`). What a fluvial step needs and no more:
the water flux and drainage area, the lake-filled working view with ice-free
borders floored at their datum, the implicit stream-power walk, the erosion
delta, and the ice-free border recovery toward the datum.

Every expression is the one the stock kernel evaluates on its ice-free branch
(``skeleton._glac_fast_solve_modeB_sfr`` with ``ice_flux == 0`` and
``H == 0``; ``eroders._erode_modeb_sfr`` and ``eroders._erode_node_sfr`` on
the fluvial branch), so a fluvial-only run reproduces the stock run without
ice bit for bit. The
copies must move with their originals: ``siim/tests/test_fluvial_only.py``
pins the identity.
"""
import numba
import numpy as np

from .eroders import _linear_implicit
from .routing import _flow_accumulate_sd, _levels_sfr
from .skeleton import _lake_fill_sfr_2d
from .solvers import LAW_EFFEXP, _solver_fluvial
from .threads import level_threads


@numba.njit(cache=True)
def _accumulate_water(field, stack, receivers):
    """The water line of ``routing._flow_accumulate_sd_2``, alone."""
    for inode in stack[::-1]:
        r = receivers[inode]
        if r != inode:
            field[r] += field[inode]


def accumulate_water_flow(runoff, cell_area, shape, stack, receivers, area=True):
    """``(water_flux, area)`` of :func:`step.accumulate_glacial_flow` with no
    ice: the accumulated runoff and the accumulated cell area, each by the
    stock accumulation. ``area=False`` skips the area (an output only) and
    returns None for it."""
    water = np.broadcast_to(runoff * cell_area, shape).flatten()
    _accumulate_water(water, stack, receivers)
    if not area:
        return water.reshape(shape), None
    acc = np.broadcast_to(cell_area, shape).flatten()
    _flow_accumulate_sd(acc, stack, receivers)
    return water.reshape(shape), acc.reshape(shape)


@numba.njit(cache=True)
def _erode_fluvial_sfr(z, zo, water_flux, Ko, n, m, linear, dt, lengths,
                       stack, rec):
    """The fluvial branch of the serial mode-B SFR eroders."""
    for i in stack:
        r = rec[i]
        if r != i:
            Kf_i = dt / lengths[i] ** n * Ko if lengths[i] > 0.0 else 0.0
            Fi = Kf_i * water_flux[i] ** m
            if linear:
                z[i] = _linear_implicit(zo[i], z[r], Fi)
            else:
                z[i] = _solver_fluvial(zo[i], z[r], Fi, n)


@numba.njit(cache=True, parallel=True)
def _erode_fluvial_sfr_levels(z, zo, water_flux, Ko, n, m, linear, dt,
                              lengths, rec, order, offsets, nlev):
    """The fluvial branch of ``eroders._erode_node_sfr``, level-scheduled."""
    for lev in range(nlev):
        for k in numba.prange(offsets[lev], offsets[lev + 1]):
            i = order[k]
            r = rec[i]
            if r == i:
                continue
            Kf_i = dt / lengths[i] ** n * Ko if lengths[i] > 0.0 else 0.0
            Fi = Kf_i * water_flux[i] ** m
            if linear:
                z[i] = _linear_implicit(zo[i], z[r], Fi)
            else:
                z[i] = _solver_fluvial(zo[i], z[r], Fi, n)


@numba.njit(cache=True)
def _fluvial_solve_sfr(zb_flat, water_flux, Ko, n, m, linear, dt, lengths,
                       stack, rec, border_bed_uplift, bl, parallel_erode):
    """Steps 3-5b of ``skeleton._glac_fast_solve_modeB_sfr`` with no ice:
    ``zb_flat`` MODIFIED IN PLACE. ``bl`` flat (nn,): a border node's own
    datum (the stock per-basin datum reaches only the flotation gate and
    the borders, where it is the node's own)."""
    nn = zb_flat.shape[0]
    # 3. the working view: ice-free borders floored at the datum, lake-filled
    z_filled = zb_flat.copy()
    for i in range(nn):
        if rec[i] == i and z_filled[i] < bl[i]:
            z_filled[i] = bl[i]
    _lake_fill_sfr_2d(z_filled, stack, rec)
    z_pre = z_filled.copy()
    # 4. implicit stream power on the filled view
    if parallel_erode:
        order, offsets, nlev = _levels_sfr(stack, rec)
        _erode_fluvial_sfr_levels(z_filled, z_pre, water_flux, Ko, n, m,
                                  linear, dt, lengths, rec, order, offsets,
                                  nlev)
    else:
        _erode_fluvial_sfr(z_filled, z_pre, water_flux, Ko, n, m, linear, dt,
                           lengths, stack, rec)
    # 5. the erosion delta to the bed
    for i in range(nn):
        delta = z_pre[i] - z_filled[i]
        if delta > 0.0:
            zb_flat[i] -= delta
    # 5b. an ice-free border bed below its datum recovers toward it
    for i in range(nn):
        if rec[i] == i and zb_flat[i] < bl[i]:
            zb_flat[i] = min(zb_flat[i] + border_bed_uplift[i] * dt, bl[i])


def run_fluvial_kernel(zb_flat, water_flux, law_code, gp, dt, stack, receivers,
                       lengths, shape, border_bed_uplift, bl, parallel):
    """:func:`step.run_modeB_kernel` (SFR) with no ice; mutates ``zb_flat``."""
    ny, nx = int(shape[0]), int(shape[1])
    bbu = np.asarray(border_bed_uplift, dtype=np.float64)
    bbu_flat = np.broadcast_to(bbu, (ny, nx)).ravel()
    bl_arr = np.asarray(bl, dtype=np.float64)
    if bl_arr.size == ny * nx:
        bl = np.ascontiguousarray(bl_arr.ravel())
    else:
        bl = np.full(ny * nx, float(bl_arr.ravel()[-1]))
    # the eff-exp law's closed form at n = nu = 1 (its fluvial branch too)
    linear = law_code == LAW_EFFEXP and gp.n == 1.0 and gp.nu == 1.0
    par = bool(parallel)
    with level_threads(par):
        _fluvial_solve_sfr(zb_flat, water_flux.ravel(), gp.Ko, gp.n, gp.m,
                           linear, dt, lengths, stack, receivers, bbu_flat, bl,
                           par)
