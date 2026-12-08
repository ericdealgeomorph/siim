"""Sanity checks for the public fastscape process surface (``siim.fastscape``).

Intentionally light. siim is pre-1.0, so this guards against *accidental*
removal/breakage of the advertised names and against the assembly helper
drifting from siim2d — NOT against deliberate evolution. When you intentionally
change the surface, update ``ADVERTISED`` below.
"""
import pytest

pytest.importorskip('fastscape')
pytest.importorskip('xsimlab')
pytestmark = pytest.mark.adapter

from fastscape.models import basic_model

import siim.fastscape as F

# The process classes promoted as the intended-stable public surface (modes A,
# B and C + auxiliaries + every class glacial_processes wires in). Subset check:
# adding names is fine, dropping one breaks.
ADVERTISED = {
    "GlacialLaw", "GlacialFlowAccumulator", "GlacialSPLModeA", "GlacialSPLModeB",
    "GlacialSPLModeC", "GlacialSurfaceToErode", "TrunkSurfaceToErode",
    "SedimentTracker", "GlacialFlexure", "DinfFlowRouter",
    "D8FlowRouter", "GlacialBlockUplift", "HillslopeDiffusion", "InitialTopography",
    "MfdFlowRouter",
}


def test_all_names_importable():
    for name in F.__all__:
        assert hasattr(F, name), f"{name!r} is in __all__ but not importable"


def test_advertised_surface_present():
    assert ADVERTISED <= set(F.__all__)
    assert {"glacial_processes", "glacial_model"} <= set(F.__all__)


@pytest.mark.parametrize("mode,carve,citizen_slot", [
    ('A', False, False),   # mode A -> stock surf2erode
    ('B', False, True),    # mode B citizen -> adds surf2erode
    ('B', True, True),     # mode B + carve (ModeC citizen) -> adds surf2erode
])
def test_glacial_processes_assembles(mode, carve, citizen_slot):
    ov = F.glacial_processes(mode=mode, carve=carve)
    # The always-present slots.
    assert ov['glacial_flow'] is F.GlacialFlowAccumulator
    assert ov['law'] is F.GlacialLaw
    assert 'glacial_spl' in ov and 'init_topography' in ov
    assert ('surf2erode' in ov) is citizen_slot
    # mode B/C diffuse the post-uplift bed, mode A its state surface (since 0.11.0)
    assert ov['diffusion'] is (F.GlacialHillslopeDiffusion if citizen_slot else F.HillslopeDiffusion)
    # And it builds a real xsimlab model the way siim2d does.
    model = basic_model.drop_processes(['spl', 'drainage']).update_processes(ov)
    assert 'glacial_spl' in model and 'glacial_flow' in model


def test_routing_and_optional_slots():
    assert F.glacial_processes(routing='dinf')['flow'] is F.DinfFlowRouter
    assert F.glacial_processes(routing='infinite')['flow'] is F.DinfFlowRouter
    assert F.glacial_processes(routing='multiple', mode='B')['flow'] is F.MfdFlowRouter
    assert 'flexure' in F.glacial_processes(flexure=True)
    assert 'sediment' in F.glacial_processes(sediment=True)


def test_case_insensitive_mode_and_validation():
    assert F.glacial_processes(mode='b') == F.glacial_processes(mode='B')
    # 'C' is now the B + sub-grid-carve alias (implies carve=True); it used to
    # be rejected. A genuinely-unknown mode still raises.
    assert F.glacial_processes(mode='C')['glacial_spl'] is F.GlacialSPLModeC
    with pytest.raises(ValueError):
        F.glacial_processes(mode='nonsense')
    with pytest.raises(ValueError):
        F.glacial_processes(routing='nonsense')


def test_glacial_processes_accepts_the_legible_mode_names():
    """Upper-cased before normalize_mode, the legible names were refused by the
    very error that lists them (audit #53); siim2d accepts them."""
    assert F.glacial_processes(mode='ice_surface') == F.glacial_processes(mode='A')
    assert F.glacial_processes(mode='bedrock+ice_thickness') == F.glacial_processes(mode='B')


def test_glacial_model_builds():
    m = F.glacial_model(mode='B', carve=False)
    assert 'glacial_spl' in m and 'surf2erode' in m


def test_siim2d_uses_the_helper():
    """siim2d's private assembly must equal the public helper for the same
    config — the single-source-of-truth guarantee."""
    from siim.siim2d import siim
    m = siim({'mode': 'B', 'carve_width': False, 'flow_routing': 'single',
              'inner_passes': 1, 'inner_relax': 1.0})   # the adapter's one pass
    assert m._process_overrides() == F.glacial_processes(
        mode='B', carve=False, routing='single')



@pytest.mark.parametrize("kw,surf2erode", [
    # gate: the mode-C standard's trunk surface is off since 2026-11-20 (Eric)
    (dict(mode='C'), 'GlacialSurfaceToErode'),                   # the mode-C standard (off)
    (dict(mode='C', trunk_surface=True), 'TrunkSurfaceToErode'),  # explicit opt-in
    (dict(mode='B'), 'GlacialSurfaceToErode'),                   # plain B: standard off
    (dict(mode='B', carve=True), 'GlacialSurfaceToErode'),       # B + carve IS mode C
    (dict(mode='B', trunk_surface=True), 'TrunkSurfaceToErode'),  # explicit opt-in
])
def test_glacial_processes_resolves_mode_C_standard(kw, surf2erode):
    """The facade resolves trunk_surface=None by siim2d's rule (off in every
    mode since 2026-11-20); an explicit value wins."""
    assert F.glacial_processes(**kw)['surf2erode'] is getattr(F, surf2erode)


def test_glacial_processes_mode_A_ignores_trunk_surface():
    """Mode A keeps fastscape's stock surf2erode whatever trunk_surface says."""
    assert 'surf2erode' not in F.glacial_processes(mode='A')
    assert F.glacial_processes(mode='A', trunk_surface=True) == F.glacial_processes(mode='A')
