"""The in-house D8 router hands its ``basin`` labels over lazily.

Nothing in a step reads the labels but the saved frames (``basin_out``), so
the single-flow router, like the multi-receiver ones, defers the labelling
pass to the first read: the driver runs it on the steps a frame saves alone.
Pin that the deferred labels are the eager ones, that a run's every saved
field is bit for bit the eager router's (mode B with a uniform and a
per-side base level, mode C with the overtopping router, fluvial_only), and
that the pass runs only on the saved steps.
"""
import numpy as np
import pytest

import siim._core.router as router_mod
import siim._core.step as step_mod
from siim._core.step import route_d8
from siim.siim2d import siim as siim2d


@pytest.mark.parametrize("border", [['fixed_value'] * 4,
                                    ['looped', 'looped', 'fixed_value', 'fixed_value']])
@pytest.mark.pin
def test_route_d8_lazy_basin_is_the_eager_one(border):
    rng = np.random.default_rng(1)
    z = rng.random((23, 29)) * 100.0
    eager = route_d8(z, z.shape, 50.0, 40.0, border)
    lazy = route_d8(z, z.shape, 50.0, 40.0, border, lazy_basin=True)
    assert callable(lazy[5])
    for a, b in zip(eager[:5], lazy[:5]):
        np.testing.assert_array_equal(b, a)
    np.testing.assert_array_equal(lazy[5](), eager[5])


NT, NT_OUT = 31, 4
_RUN = dict(U=1e-3, zELA=1500.0, P=1.0, beta=1e-2, Ko=1e-6, n=1, ce=1e-5, nu=2,
            alpha_g=5.0, Lx=2.4e4, Ly=2.4e4, nx=41, ny=41, seed=5, T=3e4, nt=NT,
            nt_out=NT_OUT, boundary_status=['fixed_value'] * 4,
            initial_max_elevation=2500, progress_bar=False,
            inner_damping='omega', inner_relax=1.0, inner_passes=1)
_CASES = {
    'B-uniform': dict(mode='B', flow_routing='single', bl=20.0),
    'B-sides': dict(mode='B', flow_routing='single',
                    bl={'left': 0.0, 'right': 50.0, 'bottom': -20.0, 'top': 10.0}),
    'C-og3': dict(mode='C', flow_routing='single', overtopping_router=True),
    'fluvial': dict(mode='B', flow_routing='single', zELA=1e5, fluvial_only=True),
}


@pytest.mark.parametrize("case", _CASES.items(), ids=lambda c: c[0])
@pytest.mark.pin
def test_lazy_basin_runs_match_the_eager_router(case, monkeypatch):
    # (mode D routes on MFD alone, whose labels were already lazy)
    cfg = dict(_RUN, **case[1])
    calls = []
    real_route, real_label = router_mod.route_d8, step_mod._d8_basin_of
    monkeypatch.setattr(step_mod, '_d8_basin_of',
                        lambda *a: calls.append(1) or real_label(*a))
    lazy = siim2d(cfg); lazy.run()
    n_labelled = len(calls)
    monkeypatch.setattr(router_mod, 'route_d8',
                        lambda *a, **k: real_route(*a, **dict(k, lazy_basin=False)))
    eager = siim2d(cfg); eager.run()
    if case[0] != 'fluvial':
        assert eager.H_out.max() > 0.0, "precondition: the run glaciates"
    # one routing per step (inner_passes=1, no second routing pass in these modes)
    assert len(calls) - n_labelled == NT - 1, "precondition: eager labels every step"
    assert 0 < n_labelled <= NT_OUT, "the labels are computed on the saved steps alone"
    for m in (lazy,):
        for name, v in vars(eager).items():
            if name.endswith('_out') and isinstance(v, np.ndarray):
                np.testing.assert_array_equal(getattr(m, name), v,
                                              err_msg=f"{name} differs")
