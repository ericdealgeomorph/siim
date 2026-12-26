"""MFD in valleys, the xsimlab-adapter half (plan-2026-09-22-mfd-guard-lift.md).

The in-house routers and the accumulator read ``elevation``. xsimlab captures
process methods at class decoration, so every test here EXECUTES a model;
nothing monkeypatches a process.
"""
import numpy as np
import pytest

pytest.importorskip('fastscape')
xs = pytest.importorskip('xsimlab')
pytestmark = pytest.mark.adapter

from siim._core.router import InhouseRouter
from siim._core.step import routing_surface
from siim.fastscape import MfdFlowRouter, glacial_model
from siim.siim2d import siim as siim2d

from .test_adapter_conformance import _direct_inputs
from .test_driver_vs_xsimlab import _assert_pair
from .test_mfd_routing import _VALLEY_RUN as _VALLEY

_SHORT = dict(_VALLEY, T=4e3, nt=5, nt_out=2)


def _direct_run(m, model, **over):
    """Run ``model`` (a DIRECT composition) through xsimlab on the inputs an
    external user would write for the configured siim2d ``m``."""
    iv = _direct_inputs(m)
    iv.update(over)
    ds_in = xs.create_setup(
        model=model, clocks={'time': m.t_out, 'tstep': m.t},
        master_clock='tstep', input_vars=iv,
        output_vars={'topography__elevation': 'time',
                     'glacial_spl__ice_thickness': 'time'})
    return ds_in.xsimlab.run(model=model)


# --- acceptance 2: the guards the processes own raise at RUN time --------------

@pytest.mark.parametrize("over,msg", [
    ({'glacial_spl__closure_flux': 'cell'}, "closure_flux"),
    ({'grid__length': [2 * _SHORT['Ly'], _SHORT['Lx']]}, "square cells"),
    ({'glacial_spl__slope_normalise': False}, "slope_normalise"),
], ids=['cell_closure', 'rectangular_cells', 'unnormalised'])
def test_mfd_process_guards_raise_when_the_model_runs(over, msg):
    """siim2d and the facade cannot see these inputs on a direct composition,
    so the erosion process (closure) and the router process (grid spacing)
    refuse them when the model executes."""
    m = siim2d(dict(_SHORT))
    with pytest.raises(ValueError, match=msg):
        _direct_run(m, glacial_model(mode='B', routing='mfd'), **over)


def test_mfd_mode_a_raises_when_a_hand_built_model_runs():
    """glacial_processes refuses MFD + mode A up front; a model composed around
    it (mode A with the MFD router swapped in) is refused by the erosion
    process when it runs, the cell closure being mode A's only one."""
    m = siim2d(dict(_SHORT, mode='A', flow_routing='single'))
    model = glacial_model(mode='A').update_processes({'flow': MfdFlowRouter})
    with pytest.raises(ValueError, match="closure_flux"):
        _direct_run(m, model)


@pytest.mark.parametrize("mode,over,msg", [
    ('B', {'glacial_spl__closure_flux': 'CELL'}, "closure_flux"),
    ('B', {'glacial_spl__carve_width': True}, "never carves"),
    ('A', {'glacial_spl__closure_flux': 'transect'}, "closure_flux"),
], ids=['closure_typo', 'carve_on_mode_b', 'closure_on_mode_a'])
def test_the_adapter_refuses_what_siim2d_refuses(mode, over, msg):
    """A direct composition used to run these silently: an unknown closure
    string ran the transect closure, the carve on a non-carving class and a
    closure on mode A were ignored (audit #45, #49)."""
    m = siim2d(dict(_SHORT, flow_routing='single', mode=mode))
    with pytest.raises(ValueError, match=msg):
        _direct_run(m, glacial_model(mode=mode, routing='single'), **over)


def test_the_adapter_refuses_lake_depth():
    """flow__lake_depth read a fortran field no in-house router fills, so it
    came back all zeros; it now says so (audit #48)."""
    m = siim2d(dict(_SHORT, flow_routing='single', mode='B'))
    model = glacial_model(mode='B', routing='single')
    ds_in = xs.create_setup(
        model=model, clocks={'time': m.t_out, 'tstep': m.t}, master_clock='tstep',
        input_vars=_direct_inputs(m), output_vars={'flow__lake_depth': 'time'})
    with pytest.raises(NotImplementedError, match="lake_depth"):
        ds_in.xsimlab.run(model=model)


# --- acceptance 2 + 3 + B4b: construct and run every provider x router ---------

_SMOKE = [(mode, routing) for mode in 'ABC' for routing in ('single', 'dinf', 'mfd')
          if (mode, routing) != ('A', 'mfd')]          # refused by the facade


@pytest.mark.parametrize('mode,routing', _SMOKE)
def test_every_provider_runs_under_every_router(mode, routing):
    """Direct composition, a few steps: A, plain B and C under D8, D-inf and
    MFD."""
    m = siim2d(dict(_SHORT, flow_routing=routing, mode=mode))
    model = glacial_model(mode=mode, routing=routing)
    ds = _direct_run(m, model)
    H = ds['glacial_spl__ice_thickness'].values
    assert np.isfinite(ds['topography__elevation'].values).all()
    # gate: the trunk dip this read back was removed with trunk_surface (Eric, 2026-12-25)
    assert np.isfinite(H).all() and (H >= 0.0).all() and H[-1].max() > 0.0


@pytest.mark.parametrize('routing', ['mfd', 'single'])
def test_mode_c_matches_the_inhouse_driver(routing):
    """The two drivers agree byte-for-byte on mode C at 250 m."""
    _assert_pair(dict(_VALLEY, mode='C', flow_routing=routing))


# --- acceptance 4: the adapter FIREWALL, instrumented --------------------------

class _SurfaceSpy(xs.RuntimeHook):
    """Records, per step, what surf2erode published and what the router made
    of it. ``pre`` snapshots the step-start bed and the LAGGED H (glacial_spl
    overwrites ice_thickness within run_step); ``post`` reads the step's
    surfaces, uplift and flow graph once every process has run."""

    def __init__(self, hc, routing):
        super().__init__()
        self.hc, self.routing = hc, routing
        self.router = self.wiring = None
        self.dynamic_exact, self.uplifted, self.graph_from_elevation = [], [], []

    @xs.runtime_hook('run_step', 'model', 'pre')
    def pre(self, model, context, state):
        self.zb0 = np.array(state[('topography', 'elevation')])
        self.H_lag = np.array(state[('glacial_spl', 'ice_thickness')])

    @xs.runtime_hook('run_step', 'model', 'post')
    def post(self, model, context, state):
        if self.wiring is None:
            self.wiring = {(p, v): model[p].__xsimlab_state_keys__.get(v)
                           for p, v in (('flow', 'elevation'),
                                        ('glacial_flow', 'surface'),
                                        ('diffusion', 'elevation'))}
            self.router = InhouseRouter(
                state[('grid', 'shape')], state[('boundary', 'border_status')],
                self.routing, state[('grid', 'dx')], state[('grid', 'dy')])
        elev = state[('surf2erode', 'elevation')]
        uplift = state[('tectonics', 'surface_upward')]
        self.uplifted.append(bool(np.max(uplift) > 0.0))
        zb = self.zb0 + uplift                              # post-uplift bed
        self.dynamic_exact.append(
            np.array_equal(elev, routing_surface(zb, self.hc, self.H_lag)))
        rec = state[('flow', 'receivers')]
        self.graph_from_elevation.append(
            np.array_equal(self.router(elev).receivers, rec))


@pytest.mark.parametrize('routing', ['single', 'dinf', 'mfd'])
def test_router_and_accumulator_read_the_dynamic_surface(routing):
    """With uplift, the router and the accumulator read ``elevation``, exactly the dynamic ``zb + hc*H`` on
    every cell at every step, the router's graph is the one that surface
    produces, and the diffusion reads ``bed_elevation``, the post-uplift bed."""
    params = dict(_VALLEY, mode='C', flow_routing=routing,
                  inner_passes=1, inner_relax=1.0, D=1.0)   # the adapter's one pass
    m = siim2d(params)
    spy = _SurfaceSpy(m.hc_over_H, routing)
    m.run(driver='xsimlab', hooks=[spy])
    dynamic = ('surf2erode', 'elevation')
    assert spy.wiring == {
        ('flow', 'elevation'): dynamic,
        ('glacial_flow', 'surface'): dynamic,
        ('diffusion', 'elevation'): ('surf2erode', 'bed_elevation')}
    assert all(spy.uplifted)
    assert all(spy.dynamic_exact)
    assert all(spy.graph_from_elevation)
