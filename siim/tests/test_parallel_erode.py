"""The ``parallel_erode`` toggle — parallel mode-B erosion, and joint walk
under single flow.

Under the toggle the single-flow kernel runs the joint walk and the eroder on
independent subtrees (``siim._core.routing._subtrees_sfr``,
:mod:`siim._core.eroders` ``_erode_modeb_sfr_subtrees``); the D-inf/MFD kernel
runs the eroder on topological levels (every node's receivers live in
strictly lower levels; ``_erode_modeb_eff_levels``), a level smaller than its
``constants.PARALLEL_ERODE_LEVEL_MIN`` cutoff serially. Writes are
disjoint and the per-node arithmetic replicates the serial walk and eroders
expression-for-expression, so the toggle must be BIT-FOR-BIT with the serial
walk at any thread count and any cutoff. That exact equality is the whole
contract — pin it over a multi-step glaciating run for every schedule (single
flow; D-inf through the effective-receiver eroder, the ``slope_normalise``
default; D-inf through the per-receiver eroder, ``slope_normalise=False``,
which the toggle leaves serial; MFD), every law (power, Coulomb, eff-exp at nu = 2, and its n = nu = 1 linear
branch), with the shipped cutoffs and with every cutoff at 0: no level of the
41 x 41 grid reaches the shipped ones, so only that arm runs every level
under ``prange``.
"""
import numpy as np
import pytest

from siim import constants
from siim._core.routing import _subtrees_sfr
from siim._core.step import route_d8
from siim.siim2d import siim as siim2d


@pytest.fixture(autouse=True)
def _run_under_both_drivers(both_drivers):
    """S3 (Map 4 §1 PARAM): every test in this file runs under BOTH drivers --
    the conftest ``both_drivers`` fixture patches ``constants.DRIVER_DEFAULT``,
    so the existing assertions gate the in-house driver too."""



def _cfg(**ov):
    """Glaciating mode-C config (mirrors test_mode_c / test_dinf_routing)."""
    base = dict(
        U=1e-3, zELA=200, beta=1e-2, P=1, alpha_g=8, Ko=2e-6, n=1, ce=1e-4,
        nu=2, sliding_law='power', lambda_p=500, k=0.9,
        T=6e4, nt=61, nt_out=13, Lx=2e4, Ly=2e4, nx=41, ny=41, seed=7,
        boundary_status=['fixed_value'] * 4, initial_max_elevation=800,
        progress_bar=False)
    base.update(ov)
    return base


# the serial cutoffs and the subtree floor that run_modeB_kernel hands the kernels
_CUTOFFS = ('PARALLEL_ERODE_LEVEL_MIN', 'PARALLEL_ERODE_LEVEL_MIN_COULOMB',
            'PARALLEL_SUBTREE_MIN')


@pytest.mark.pin
@pytest.mark.parametrize("cutoffs", ['shipped', 'zero'])
@pytest.mark.parametrize("routing", ['single', 'dinf', 'dinf-raw', 'mfd'])
@pytest.mark.parametrize("law", ['power', 'coulomb', 'eff-exp', 'linear'])
def test_parallel_erode_bit_for_bit(routing, law, cutoffs, monkeypatch):
    if cutoffs == 'zero':       # read per call and passed as arguments: no cached kernel is stale
        for name in _CUTOFFS:
            monkeypatch.setattr(constants, name, 0)
    cfg = _cfg(flow_routing=routing)
    if routing == 'dinf-raw':   # the per-receiver eroder: serial in both arms
        cfg.update(flow_routing='dinf', slope_normalise=False)
    if law == 'eff-exp':        # the eff-exp nonlinear branch, nu = 2 (audit #9)
        cfg.update(sliding_law='eff-exp')
    if law == 'coulomb':
        cfg.update(sliding_law='coulomb', tau_c=1.2e5, k=0.65)
    if law == 'linear':     # n = nu = 1: the closed-form eroders and their guard (audit #7)
        cfg.update(sliding_law='eff-exp', nu=1)
    # Both arms explicit: parallel_erode defaults ON (constants.PARALLEL_ERODE;
    # under MFD it follows the threading layer), so neither arm is left to it.
    ref = siim2d(dict(cfg, parallel_erode=False)); ref.run()
    par = siim2d(dict(cfg, parallel_erode=True)); par.run()
    assert ref.H_out.max() > 10.0, "precondition: run must glaciate"
    for name in ('zb_out', 'z_out', 'H_out', 'denudation_out',
                 'erosion_rate_out'):
        np.testing.assert_array_equal(
            getattr(par, name), getattr(ref, name),
            err_msg=f"{name} diverged from the serial eroder "
                    f"(routing={routing}, law={law})")


def _forest(rng, n, n_roots):
    """A random single-flow forest and its outlet-first stack: in a random
    order, the first ``n_roots`` nodes receive themselves and every other node
    drains to a node before it."""
    stack = rng.permutation(n).astype(np.int64)
    rec = np.empty(n, dtype=np.int64)
    for k, i in enumerate(stack):
        rec[i] = i if k < n_roots else stack[rng.integers(0, k)]
    return stack, rec


@pytest.mark.pin
def test_subtrees_partition_the_forest_receivers_first():
    """``_subtrees_sfr``: the trunk and the bins partition the nodes, no bin
    holds more than ``target`` nodes, and every node's receiver is itself, on
    the trunk before it, or earlier in its own bin, so the trunk walked first
    and then the bins in any order is the serial walk. Random forests and the
    D8 graph of a looped grid, from every node on the trunk (target 0) to one
    bin holding everything."""
    rng = np.random.default_rng(3)
    graphs = [_forest(rng, n, roots) for n, roots in ((1, 1), (50, 1), (400, 7), (2000, 40))]
    z = rng.normal(0.0, 50.0, (37, 29)) + np.linspace(0.0, 800.0, 29)
    rec, _, _, _, stack, _ = route_d8(z, z.shape, 100.0, 100.0,
                                      ['fixed_value', 'fixed_value', 'looped', 'looped'])
    graphs.append((stack, rec))
    for stack, rec in graphs:
        n = stack.shape[0]
        for target in (0, 1, 2, 5, 26, 128, n):
            trunk, n_trunk, sub_nodes, bin_off, n_bins = _subtrees_sfr(stack, rec, target)
            trunk = trunk[:n_trunk]
            assert np.array_equal(np.sort(np.concatenate([trunk, sub_nodes])), np.arange(n))
            assert bin_off[0] == 0 and bin_off[n_bins] == sub_nodes.shape[0]
            assert (np.diff(bin_off) <= target).all()
            done = np.zeros(n, dtype=bool)
            for i in trunk:
                assert rec[i] == i or done[rec[i]], "trunk out of receivers-first order"
                done[i] = True
            on_trunk = done.copy()
            for b in range(n_bins):
                done[:] = on_trunk
                for i in sub_nodes[bin_off[b]:bin_off[b + 1]]:
                    assert rec[i] == i or done[rec[i]], \
                        "a receiver neither on the trunk nor earlier in the bin"
                    done[i] = True
