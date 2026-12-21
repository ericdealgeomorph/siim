"""Display-side anti-flicker for landscape(): the ice_smoothing='field' variant
and min_ice_cells speckle/hole cleanup.

Unit-tests the pure mask helpers in siim.plotting._render on small synthetic
arrays (no figure rendering), plus a figure-level smoke test that landscape()
accepts and renders the new kwargs.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')            # headless
import matplotlib.pyplot as plt
import numpy as np
import pytest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from siim.plotting._render import (
    _smooth_ice_mask, _field_ice_mask, _clean_ice_mask)


def _subgrid_coords(ny, nx, oversample):
    """The (Y, X) upsample coordinates landscape() builds for a native grid."""
    ny_sub = (ny - 1) * oversample + 1
    nx_sub = (nx - 1) * oversample + 1
    y_idx = np.arange(ny_sub) * (ny - 1) / (ny_sub - 1)
    x_idx = np.arange(nx_sub) * (nx - 1) / (nx_sub - 1)
    return np.meshgrid(y_idx, x_idx, indexing='ij')


# ---------------------------------------------------------------------------
# 1. field mode is less sensitive to threshold-straddling flips than mask mode.
# ---------------------------------------------------------------------------
def test_field_mode_damps_threshold_straddle():
    ny = nx = 24
    thr, sigma, os = 50.0, 2.0, 2
    Y, X = _subgrid_coords(ny, nx, os)

    def frame(fringe):
        H = np.zeros((ny, nx))
        H[:, :10] = 100.0        # solid ice interior (= 2*thr, clip keeps it)
        H[:, 10:12] = fringe     # a 2-col margin fringe straddling the threshold
        return H

    Ha, Hb = frame(47.0), frame(53.0)   # fringe flips just across thr (+/- eps)

    m_a = _smooth_ice_mask(Ha > thr, Y, X, sigma)
    m_b = _smooth_ice_mask(Hb > thr, Y, X, sigma)
    changed_mask = int(np.logical_xor(m_a, m_b).sum())

    f_a = _field_ice_mask(Ha, Y, X, sigma, thr)
    f_b = _field_ice_mask(Hb, Y, X, sigma, thr)
    changed_field = int(np.logical_xor(f_a, f_b).sum())

    assert changed_mask > 0, "test setup: mask mode should register the flip"
    assert changed_field < changed_mask, (
        f"field mode not less flip-sensitive: field {changed_field} "
        f">= mask {changed_mask}")


# ---------------------------------------------------------------------------
# 2. min_ice_cells: drop small components, fill enclosed holes, keep border holes.
# ---------------------------------------------------------------------------
def test_clean_ice_mask_components_and_holes():
    os, minc = 2, 4                         # minpix = minc*os**2 = 16 subgrid px
    m = np.zeros((40, 40), dtype=bool)
    m[5:25, 0:25] = True                    # big blob (kept; touches left border)
    m[30:32, 30:32] = True                  # isolated 4-px speckle (removed)
    m[14:16, 14:16] = False                 # 4-px enclosed interior hole (filled)
    m[9:11, 0:2] = False                    # 4-px bare notch on the border (kept bare)

    out = _clean_ice_mask(m, minc, os)

    assert out[6, 6], "big blob removed"
    assert not out[30:32, 30:32].any(), "small speckle not removed"
    assert out[14:16, 14:16].all(), "enclosed interior hole not filled"
    assert not out[9:11, 0:2].any(), "border-touching bare notch wrongly filled"
    # min_ice_cells <= 0 is a no-op (identity).
    assert np.array_equal(_clean_ice_mask(m, 0, os), m)


# ---------------------------------------------------------------------------
# 3. Defaults-identity: the default kwargs reproduce the current mask pipeline.
# ---------------------------------------------------------------------------
def test_defaults_identity():
    rng = np.random.RandomState(1)
    ny = nx = 20
    os_ = 4
    Y, X = _subgrid_coords(ny, nx, os_)
    mask_nat = rng.rand(ny, nx) > 0.6
    sm = _smooth_ice_mask(mask_nat, Y, X, 2.0)
    # min_ice_cells default (0) leaves the smoothed mask untouched -> the whole
    # default path equals today's _smooth_ice_mask output.
    # gate: the ice_time_avg identity check went with the knob (removed 0.10.0)
    np.testing.assert_array_equal(_clean_ice_mask(sm, 0, os_), sm)


# ---------------------------------------------------------------------------
# 4. Figure-level smoke: landscape() accepts + renders the new kwargs.
# ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def _iced_model():
    from siim.siim2d import siim as siim2d
    cfg = dict(
        U=1e-3, P=1, beta=1e-2, Ko=1e-6, n=1, ce=1e-5, nu=2,
        sliding_law='power', lambda_p=300.0, alpha_g=8,
        zELA=400.0, T=3e5, Lx=3e4, Ly=3e4, nx=31, ny=31, nt=11, nt_out=4,
        D=1e-3, seed=7, boundary_status=['fixed_value'] * 4,
        initial_max_elevation=800, noise_amplitude=10, mode='C',
        flow_routing='single', progress_bar=False,
        # The display heuristics below (ribbon/apron contrast factor 2.0) were
        # calibrated on the cell closure; under the branch default
        # closure_flux='transect_min' the contrast lands at 1.99x (a 0.6 % miss),
        # so pin the closure this fixture was tuned for (branch closure-transect-flux).
        closure_flux='cell',
        # ... and the damping it was tuned under (mode C's default until 2026-12-12)
        inner_damping='adaptive',
    )
    m = siim2d(cfg)
    m.run()
    return m


def test_landscape_accepts_new_kwargs(_iced_model):
    m = _iced_model
    # gate: ice_time_avg removed (0.10.0); the smoke keeps the other knobs
    # cells + field smoothing + cleanup.
    m.plot.landscape(field='bedrock+ice', ice_extent='cells',
                     ice_smoothing='field', H_threshold=20.0,
                     min_ice_cells=2, i=-1, colorbar=False)
    # footprint + cleanup (field smoothing not allowed here).
    m.plot.landscape(field='bedrock+ice', ice_extent='footprint',
                     min_ice_cells=2, i=-1, colorbar=False)
    plt.close('all')


def test_landscape_field_footprint_raises(_iced_model):
    with pytest.raises(ValueError, match="ice_smoothing='field'"):
        _iced_model.plot.landscape(field='bedrock+ice', ice_extent='footprint',
                                   ice_smoothing='field', i=-1)
    # gate: the ice_time_avg >= 1 check went with the knob (removed 0.10.0);
    # test_plotting_review pins the refusal that replaced it
    plt.close('all')


def test_style_preset_resolution():
    """The style preset (Eric, 2026-07-07): 'smooth' (DEFAULT) is the
    cartographic view; 'raw' is the naked model output (one pixel per cell, no
    hillshade or smoothing, ice cells shown directly, contours off, and
    small-catchment ice dropped by an area gate). BOTH styles resolve field to
    'bedrock+ice' (Eric, 2026-09-03: resolving smooth to bare 'bedrock' made
    every ice knob a silent no-op on the default render), and ice_shading
    splits them — smooth veils ice by depth, raw paints it flat. Every
    style-differentiated knob resolves per style when left None; an explicit
    value always wins. H_threshold resolves to 0 under BOTH styles (Eric,
    2026-09-03: the veil fades thin ice out, so a thickness gate only deletes
    real glacierets) — area_threshold still splits them. trunk_display
    resolves to 'strips' under smooth where the footprint is drawn and to
    'none' otherwise (Eric, 2026-11-30: link strips on; ribbons stay opt-in,
    2026-11-05). Smooth's
    ice_sigma_cells is half the oversample (Eric, 2026-11-06).
    Args/return order: (field, H_threshold,
    ice_sigma_cells, sigma_cells, oversample, hillshade,
    ice_extent, show_margin, area_threshold, contour_interval, ice_shading,
    trunk_display)."""
    from siim.plotting.landscape import _resolve_style
    # gate: ice_time_avg (always resolved to 1) left the args and the
    # resolved tuple with the knob (removed 0.10.0); every other value as before
    # gate: smooth's trunk_display resolves to 'strips' (link strips, Eric
    # 2026-11-30; it was 'none'); raw's stays 'none'
    # smooth: bed AND ice, hillshaded, supersampled, footprint width, NOTHING
    # hidden by thickness, no area gate, contours at 100, margin on, veiled ice,
    # link strips.
    assert _resolve_style(
        'smooth', None, None, None, None, None, None, None, None, None,
        None) == (
        'bedrock+ice', 0.0, 2.0, 4.0, 4, True, 'footprint', True, 0.0,
        100.0, 'veil', 'strips')
    # raw: bed AND ice, everything stripped — no smoothing, no hillshade, no
    # margin outline, no contours, one pixel per cell, cells drawn directly,
    # flat ice, and small-catchment specks dropped by the 1e6 m^2 area gate.
    assert _resolve_style(
        'raw', None, None, None, None, None, None, None, None, None,
        None) == (
        'bedrock+ice', 0.0, 0.0, 0.0, 1, False, 'cells', False, 1e6, 0.0,
        'flat', 'none')
    # explicit values override the preset, including explicit field / zeros / False
    assert _resolve_style(
        'smooth', 'bedrock+lakes', 20.0, 0, 0.0, 2, False, 'cells', False,
        5e5, 50.0, 'flat', 'none') == (
        'bedrock+lakes', 20.0, 0, 0.0, 2, False, 'cells', False, 5e5, 50.0,
        'flat', 'none')
    # raw with explicit field/hillshade/oversample/margin kept; area_threshold,
    # contour_interval, ice_shading and trunk_display left None still resolve
    # to the raw preset (1e6, off, flat, no strips or ribbons)
    assert _resolve_style(
        'raw', 'bedrock', None, None, None, 4, True, None, True,
        None, None) == (
        'bedrock', 0.0, 0.0, 0.0, 4, True, 'cells', True, 1e6, 0.0, 'flat',
        'none')
    # gate: smooth's ice_sigma_cells follows half the oversample (Eric,
    # 2026-11-06): 1.0 at oversample 2, the same half-cell outline smoothing in
    # model cells as 2.0 at the default 4 (was a fixed 2.0)
    assert _resolve_style(
        'smooth', None, None, None, None, 2, None, None, None,
        None, None) == (
        'bedrock+ice', 0.0, 1.0, 2.0, 2, True, 'footprint', True, 0.0,
        100.0, 'veil', 'strips')
    # the strips complete the footprint: smooth under the cells extent, and
    # raw under the footprint, resolve to no trunk layer; an explicit one wins
    assert _resolve_style(
        'smooth', None, None, None, None, None, None, 'cells', None, None,
        None).trunk_display == 'none'
    assert _resolve_style(
        'raw', None, None, None, None, None, None, 'footprint', None, None,
        None).trunk_display == 'none'
    assert _resolve_style(
        'smooth', None, None, None, None, None, None, None, None, None,
        None, None, 'ribbons').trunk_display == 'ribbons'
    # ...and H_threshold stays fully functional as an explicit knob.
    assert _resolve_style(
        'smooth', None, 100.0, None, None, None, None, None, None, None,
        None)[1] == 100.0
    with pytest.raises(ValueError, match="style"):
        _resolve_style(
            'shiny', None, None, None, None, None, None, None, None, None,
            None)
    with pytest.raises(ValueError, match="ice_shading"):
        _resolve_style(
            'smooth', None, None, None, None, None, None, None, None, None,
            None, 'frosted')
    with pytest.raises(ValueError, match="trunk_display"):
        _resolve_style(
            'smooth', None, None, None, None, None, None, None, None, None,
            None, None, 'streaks')


def test_landscape_style_smoke(_iced_model):
    """Both styles render end-to-end (smooth is the signature default), and a
    bare style='raw' (no explicit field) resolves field to 'bedrock+ice' so it
    draws ice out of the box (Eric, 2026-07-07)."""
    m = _iced_model
    m.plot.landscape(field='bedrock+ice', i=-1, colorbar=False)
    m.plot.landscape(field='bedrock+ice', style='raw', i=-1, colorbar=False)
    # bare raw: field defaults to 'bedrock+ice', so ice draws. Compare against
    # an explicit 'bedrock' raw (no ice): the rendered images must differ.
    assert (m.H_out[-1] > 0).any()                     # fixture has ice
    fig_i, ax_i = m.plot.landscape(style='raw', i=-1, colorbar=False)
    fig_b, ax_b = m.plot.landscape(style='raw', field='bedrock', i=-1, colorbar=False)
    img_i = ax_i.get_images()[0].get_array()
    img_b = ax_b.get_images()[0].get_array()
    assert not np.allclose(img_i, img_b)               # ice overlay changed pixels
    plt.close('all')


def test_subthreshold_ice_does_not_pulse_terrain(_iced_model):
    """Ice hidden by H_threshold must NOT bulge the terrain (Eric, 2026-07-07):
    the rendered 'bedrock' is the bare bed where ice isn't drawn, so two frames
    that differ ONLY in sub-threshold ice render identically — no animation pulse
    of the terrain (or of the auto z_max / hillshade)."""
    m = _iced_model
    i = -1
    zb = m.zb_out[i].copy()
    H0, z0 = m.H_out[i].copy(), m.z_out[i].copy()
    try:
        def render(hpatch):                            # 0 < hpatch < H_threshold
            H = np.zeros_like(zb); H[10:20, 10:20] = hpatch
            m.H_out[i] = H
            m.z_out[i] = zb + m.hc_over_H * H
            fig, ax = m.plot.landscape(field='bedrock+ice', i=i,
                                       H_threshold=100.0, colorbar=False)
            img = np.asarray(ax.get_images()[0].get_array()).copy()
            plt.close(fig)
            return img
        a = render(30.0)
        b = render(95.0)                               # both < 100 -> never drawn
        assert np.array_equal(a, b)                     # terrain identical: no pulse
    finally:
        m.H_out[i], m.z_out[i] = H0, z0


# ---------------------------------------------------------------------------
# 6. The 2026-09-03 ice-rendering pass: ice on by default, the depth-graded
#    veil, honest thickness labels, and the margin rename.
# ---------------------------------------------------------------------------
ICE_COLOR_RGB = np.asarray(matplotlib.colors.to_rgb('#e5e8ed'))  # flat default


def test_default_landscape_draws_ice(_iced_model):
    """A bare landscape() must SHOW the ice (Eric, 2026-09-03). 'smooth' used
    to resolve field to bare 'bedrock', so the signature default render hid the
    model's headline state and every ice kwarg was a silent no-op."""
    m = _iced_model
    assert (np.asarray(m.H_out[-1]) > 0).any()         # fixture has ice
    fig_d, ax_d = m.plot.landscape(colorbar=False)     # NO arguments but the axes
    fig_b, ax_b = m.plot.landscape(field='bedrock', colorbar=False)
    img_d = np.asarray(ax_d.get_images()[0].get_array(), dtype=float)
    img_b = np.asarray(ax_b.get_images()[0].get_array(), dtype=float)
    assert not np.allclose(img_d, img_b), "the default render paints no ice"
    plt.close('all')


def test_veil_is_depth_graded_and_translucent(_iced_model):
    """style='smooth' shades ice as a depth-graded translucent veil: the ramp
    colour at the column's depth, alpha-blended over the terrain so thin apron
    ice lets the bed read through. Ice at least ``ice_opaque_depth`` deep
    (default 100 m) is fully opaque, so it lands exactly on the ramp; thin ice
    must be a strict blend of both."""
    from siim.plotting._render import _ice_ramp
    m = _iced_model
    i = -1
    zb = np.asarray(m.zb_out[i])
    H0, z0 = m.H_out[i].copy(), m.z_out[i].copy()
    try:
        H = np.zeros_like(zb)
        H[5:10, 5:25] = 20.0                           # thin: t = 0.02 (a 30 m column)
        H[15:20, 5:25] = 1000.0                        # thick: t = 1
        m.H_out[i] = H
        m.z_out[i] = zb + m.hc_over_H * H
        # cells extent at oversample=1 with no mask smoothing: H_col is exactly
        # hc_over_H * H, so t is known in closed form.
        fig, ax = m.plot.landscape(
            field='bedrock+ice', i=i, ice_extent='cells', oversample=1,
            ice_sigma_cells=0, sigma_cells=0, hillshade=False,
            contour_interval=0, H_threshold=1.0,
            H_max=m.hc_over_H * 1000.0, colorbar=False)
        rgb = np.asarray(ax.get_images()[0].get_array(), dtype=float)
        plt.close(fig)
        ramp = _ice_ramp()
        thin, thick = rgb[7, 15], rgb[17, 15]
        np.testing.assert_allclose(thick, ramp(1.0)[:3], atol=1e-9)
        # gate: the thin column moves under the 100 m opaque depth (2026-11-05)
        assert not np.allclose(thin, ramp(0.02)[:3], atol=1e-3)  # translucent
        assert not np.allclose(thin, ICE_COLOR_RGB, atol=1e-3)   # not the flat fill
        assert not np.allclose(thin, thick, atol=1e-3)           # depth-graded
        # ...and 'flat' still stamps the one opaque ice_color (raw's shading).
        fig, ax = m.plot.landscape(
            field='bedrock+ice', i=i, ice_extent='cells', oversample=1,
            ice_sigma_cells=0, sigma_cells=0, hillshade=False,
            contour_interval=0, H_threshold=1.0, ice_shading='flat',
            colorbar=False)
        flat = np.asarray(ax.get_images()[0].get_array(), dtype=float)
        plt.close(fig)
        np.testing.assert_allclose(flat[7, 15], ICE_COLOR_RGB, atol=1e-9)
        np.testing.assert_allclose(flat[17, 15], ICE_COLOR_RGB, atol=1e-9)
    finally:
        m.H_out[i], m.z_out[i] = H0, z0
    plt.close('all')


def test_veil_depth_scale_is_run_global(_iced_model):
    """The veil normalises on the RUN-GLOBAL column depth, not this frame's
    max, so a movie's frames are directly comparable (and the still agrees with
    what animate_landscape freezes)."""
    from siim.plotting.landscape import _frozen_scale_kwargs, _run_global_H_max
    m = _iced_model
    mdl = m.plot.model
    run_max = _run_global_H_max(mdl)
    assert _frozen_scale_kwargs(mdl, {})['H_max'] == run_max

    def render(**kw):
        fig, ax = m.plot.landscape(field='bedrock+ice', i=0, oversample=1,
                                   hillshade=False, contour_interval=0,
                                   H_threshold=0.0, colorbar=False, **kw)
        img = np.asarray(ax.get_images()[0].get_array(), dtype=float).copy()
        plt.close(fig)
        return img

    frame_max = mdl.hc_over_H * float(np.asarray(mdl.H_out[0]).max())
    assert frame_max < run_max, "test setup: frame 0 already carries the run max"
    np.testing.assert_array_equal(render(), render(H_max=run_max))
    assert not np.allclose(render(), render(H_max=frame_max))


def test_ice_labels_say_what_they_show(_iced_model):
    """The landscape bar shows the local COLUMN depth (hc_over_H * H at the
    thalweg, more on carved flanks); map(field='ice') and the profile panels
    show the width-mean H the physics consumes. The labels must not both say
    'Ice thickness (m)' (Eric, 2026-09-03)."""
    from siim.plotting.maps import FIELD_REGISTRY
    m = _iced_model
    fig, _ = m.plot.landscape(field='bedrock+ice', i=-1)     # veil -> ice bar
    labels = [a.get_ylabel() for a in fig.axes]
    assert 'Ice column depth (m)' in labels
    assert 'Surface elevation (m)' in labels
    plt.close(fig)
    # gate: the unicode H-bar crashed savefig under usetex (audit C9)
    assert FIELD_REGISTRY['ice'][2] == r'Mean ice thickness $\bar{H}$ (m)'
    ax = m.plot.map(field='ice', i=-1)
    assert FIELD_REGISTRY['ice'][2] in [a.get_ylabel() for a in ax.figure.axes]
    plt.close('all')


def test_map_ice_masks_the_bare_ground(_iced_model):
    """map(field='ice') painted H = 0 the colormap's palest blue, so ice-free
    ground read as a thin skin of ice. Zero ice is masked to a neutral bare
    tone; the figure follows the domain aspect and carries the time stamp."""
    m = _iced_model
    mdl = m.plot.model
    ax = m.plot.map(field='ice', i=-1)
    im = ax.get_images()[0]
    arr = im.get_array()
    assert np.ma.is_masked(arr)
    np.testing.assert_array_equal(np.asarray(np.ma.getmaskarray(arr)),
                                  np.asarray(mdl.H_out[-1]) <= 0)
    np.testing.assert_allclose(im.get_cmap().get_bad()[:3],
                               matplotlib.colors.to_rgb('#eeeae4'), atol=1e-9)
    w, h = ax.figure.get_size_inches()
    assert h / w == pytest.approx(mdl.Ly / mdl.Lx)
    assert ax.get_title(loc='right')                  # output time stamped
    # the bedrock field is untouched (nothing to mask, no bad colour needed)
    ax_b = m.plot.map(field='bedrock', i=-1)
    assert not np.ma.is_masked(ax_b.get_images()[0].get_array())
    plt.close('all')


def test_show_margin_replaces_show_trimline(_iced_model):
    """The outline is the CURRENT ice margin, not a trimline. The old names
    still work as deprecated aliases and must map through unchanged."""
    m = _iced_model
    kw = dict(field='bedrock+ice', i=-1, colorbar=False)
    with pytest.warns(DeprecationWarning, match='show_trimline'):
        fig_a, ax_a = m.plot.landscape(show_trimline=False, **kw)
    fig_b, ax_b = m.plot.landscape(show_margin=False, **kw)
    assert len(ax_a.collections) == len(ax_b.collections)
    fig_on, ax_on = m.plot.landscape(show_margin=True, **kw)
    assert len(ax_on.collections) > len(ax_b.collections)   # margin really drawn
    plt.close('all')
    with pytest.warns(DeprecationWarning, match='trimline_color'):
        m.plot.landscape(trimline_color='red', **kw)
    with pytest.warns(DeprecationWarning, match='trimline_lw'):
        m.plot.landscape(trimline_lw=2.0, **kw)
    plt.close('all')


# ---------------------------------------------------------------------------
# 7. The trunk-ribbon ice look (2026-09-03): the downstream-closure trunk
#    class, its true-width ribbons, and the linear veil ramp underneath.
# ---------------------------------------------------------------------------
STEM_ROW = 4
STEM_NX, STEM_NY = 13, 9
STEM_LX, STEM_LY = 6000.0, 4000.0        # dx = dy = 500 m
STEM_ALPHA_G = 6.0


def _stem_network(H_head=200.0, H_tail=20.0):
    """One stem along row 4 flowing +x: cells 1..5 thick enough to seed the
    trunk class (W = 6*200 = 1200 m >= dx), 6..11 a thinning tongue below the
    cut, cell 12 ice-free (the terminus). Returns (H, rec, area)."""
    H = np.zeros((STEM_NY, STEM_NX))
    H[STEM_ROW, 1:6] = H_head
    H[STEM_ROW, 6:12] = H_tail
    rec = np.arange(STEM_NY * STEM_NX).reshape(STEM_NY, STEM_NX)
    rec[STEM_ROW, 1:12] = np.arange(2, 13) + STEM_ROW * STEM_NX
    return H, rec, np.ones_like(H)


def test_channel_closure_carries_the_class_to_the_terminus():
    """The trunk class is the DOWNSTREAM closure of the width cut, not the cut:
    a plain 'W >= dx' cut stops where the tongue thins (measured on the
    reference run: 0 of 64 termini reached), so the closure carries it down to
    the last icy cell — and never past it, onto bare ground."""
    from siim.plotting._render import _channel_closure
    H, rec, _ = _stem_network()
    dx = STEM_LX / (STEM_NX - 1)
    seed = STEM_ALPHA_G * H >= dx
    assert seed.sum() == 5 and not seed[STEM_ROW, 6:].any()   # cut stops early
    cls = _channel_closure(H, rec, seed)
    want = np.zeros_like(cls)
    want[STEM_ROW, 1:12] = True                              # the whole tongue
    np.testing.assert_array_equal(cls, want)
    # ...and walking receivers from any class cell never leaves the class.
    flat, r = cls.ravel(), rec.ravel()
    for node in np.nonzero(flat)[0]:
        while r[node] != node and H.ravel()[r[node]] > 0:
            node = r[node]
            assert flat[node], 'closure leaks: a downstream icy cell is out'


def test_trunk_ribbons_draw_true_width_ice_only():
    """The ribbon is the claimed width W = alpha_g*H, centreline depth
    hc_over_H*H — and it is drawn ONLY over ice: no ribbon pixel may sit on a
    native cell whose whole 3x3 neighbourhood is bare."""
    from scipy.ndimage import maximum_filter
    from siim.plotting._render import _channel_closure, _trunk_ribbons
    H, rec, area = _stem_network()
    dx = STEM_LX / (STEM_NX - 1)
    cls = _channel_closure(H, rec, STEM_ALPHA_G * H >= dx)
    oversample = 4
    depth, surface = _trunk_ribbons(
        rec, H, area, 100.0 + 1.5 * H, cls, STEM_NX, STEM_NY,
        STEM_LX, STEM_LY, STEM_ALPHA_G, oversample, hc_over_H=1.5)
    ribbon = depth > 0
    assert ribbon.any()
    dy_sub = STEM_LY / ((STEM_NY - 1) * oversample)
    j_mid = STEM_ROW * oversample
    # width at a head column: the drawn band spans W = 6*200 = 1200 m
    col = ribbon[:, 3 * oversample]
    assert col.sum() * dy_sub == pytest.approx(1200.0, abs=2 * dy_sub)
    # centreline depth is the channel-floor column, not the mean thickness
    assert depth[j_mid, 3 * oversample] == pytest.approx(1.5 * 200.0, rel=1e-6)
    # ...and the flat source ice surface rides along (zs = 100 + 1.5*H here)
    assert surface[j_mid, 3 * oversample] == pytest.approx(100.0 + 1.5 * 200.0)
    # honesty: every ribbon pixel has ice in its native 3x3 neighbourhood
    icy_near = maximum_filter(H, size=3, mode='constant') > 0
    Y, X = _subgrid_coords(STEM_NY, STEM_NX, oversample)
    near_sub = icy_near[np.rint(Y).astype(int), np.rint(X).astype(int)]
    assert not (ribbon & ~near_sub).any()


def test_trunk_ribbons_cross_a_looped_seam():
    """A trunk that wraps a looped axis must be drawn on BOTH sides of the
    seam. The path tracer CLOSES its path at a wrap (one segment from column
    nx-1 to column 0 would otherwise rasterize as a stripe across the domain),
    so the wrapped step is drawn explicitly, once per side — without it the
    cell that only wraps draws nothing at all."""
    from siim.plotting._render import _channel_closure, _trunk_ribbons
    H = np.zeros((STEM_NY, STEM_NX))
    H[STEM_ROW, [STEM_NX - 1, 0, 1, 2]] = 200.0        # wraps at the seam
    rec = np.arange(STEM_NY * STEM_NX).reshape(STEM_NY, STEM_NX)
    rec[STEM_ROW, STEM_NX - 1] = STEM_ROW * STEM_NX    # nx-1 -> column 0
    rec[STEM_ROW, 0:3] = np.arange(1, 4) + STEM_ROW * STEM_NX
    dx = STEM_LX / (STEM_NX - 1)
    cls = _channel_closure(H, rec, STEM_ALPHA_G * H >= dx)
    assert cls[STEM_ROW, STEM_NX - 1] and cls[STEM_ROW, 2]
    oversample = 4
    args = (rec, H, np.ones_like(H), 1.5 * H, cls, STEM_NX, STEM_NY,
            STEM_LX, STEM_LY, STEM_ALPHA_G, oversample)
    j_mid = STEM_ROW * oversample
    seam = _trunk_ribbons(*args, wrap_x=True, hc_over_H=1.5)[0]
    cut = _trunk_ribbons(*args, wrap_x=False, hc_over_H=1.5)[0]
    assert seam[j_mid, 0] > 0 and seam[j_mid, -1] > 0     # drawn on both sides
    assert cut[j_mid, 0] > 0 and cut[j_mid, -1] == 0      # the far side is lost


# ---------------------------------------------------------------------------
# 8. Link strips (trunk_display='strips'): a one-cell-wide glacier narrower
#    than three cells is drawn at its closure width along its receiver links.
# ---------------------------------------------------------------------------
STRIP_CELL = 500.0
STRIP_ALPHA_G = 5.0
STRIP_OVERSAMPLE = 4                     # the smooth preset's
STRIP_N, STRIP_ROW = 17, 8               # the test grid; the row strings run along


def _string(n, path, W_cells):
    """``n`` x ``n`` bare cells but for one string of ice along ``path`` (a
    list of (row, col)), ``W_cells`` cells wide by the closure
    (W = alpha_g*H): each cell drains to the next, the last icy one onto the
    bare cell that ends the list. Returns (H, rec)."""
    H = np.zeros((n, n))
    rec = np.arange(n * n).reshape(n, n)
    for (j, i), (j_to, i_to) in zip(path[:-1], path[1:]):
        H[j, i] = W_cells * STRIP_CELL / STRIP_ALPHA_G
        rec[j, i] = j_to * n + i_to
    return H, rec


def _row_string(W_cells, first=2, bare=14):
    """``_string`` along row STRIP_ROW of the STRIP_N grid: icy from column
    ``first``, draining +x onto the bare cell in column ``bare``."""
    return _string(STRIP_N, [(STRIP_ROW, i) for i in range(first, bare + 1)],
                   W_cells)


def _threads(H, rec, width_cells=3.0, **kw):
    """``_thread_cells`` on the STRIP_CELL grid: (the class, the opened
    thickness), at the default three-cell hand-off."""
    from siim.plotting._render import _thread_cells
    return _thread_cells(H, rec, STRIP_ALPHA_G, STRIP_CELL, width_cells, **kw)


def _strips(H, rec, payload=None, cells=None, os_=8, **kw):
    """``_link_strips`` on a square STRIP_CELL grid: every icy cell a strip
    unless ``cells`` says, carrying the flat ice surface 1.5 H unless
    ``payload`` says."""
    from siim.plotting._render import _link_strips
    n = H.shape[0]
    L = (n - 1) * STRIP_CELL
    return _link_strips(rec, H, 1.5 * H if payload is None else payload,
                        H > 0 if cells is None else cells, n, n, L, L,
                        STRIP_ALPHA_G, os_, hc_over_H=1.5, **kw)


def _strip_plotter(H, rec, hc=None, boundary_status=None):
    """A one-frame stand-in model on a flat bed, as landscape() reads it;
    ``hc`` is mode D's per-cell datum."""
    from types import SimpleNamespace
    from siim.plotting import siim_plotter
    ny, nx = H.shape
    return siim_plotter(SimpleNamespace(
        H_out=H[None], zb_out=np.zeros((1, ny, nx)),
        z_out=((1.5 if hc is None else hc) * H)[None],
        hc_cell_out=None if hc is None else hc[None],
        area_out=np.full((1, ny, nx), 1e8),
        receivers_out=rec[None].astype(float),
        Lx=(nx - 1) * STRIP_CELL, Ly=(ny - 1) * STRIP_CELL, grid_nx=nx,
        grid_ny=ny, alpha_g=STRIP_ALPHA_G, hc_over_H=1.5,
        output_times=np.array([0.0]), _zELA_output=np.array([1e5]),
        boundary_status=boundary_status or ['fixed_value'] * 4))


def _drawn_ice(plotter, **kw):
    """The smooth preset's ice mask, read off a flat-coloured render."""
    from matplotlib.colors import to_rgb
    fig, ax = plotter.landscape(
        ice_shading='flat', ice_color='#ff00ff', cmap_bed='Greys',
        hillshade=False, contour_interval=0, show_margin=False,
        colorbar=False, z_min=0.0, z_max=1000.0, **kw)
    rgb = np.asarray(ax.images[0].get_array())
    plt.close(fig)
    return np.all(np.isclose(rgb, to_rgb('#ff00ff')), axis=-1)


def _d8(z):
    """Each cell's receiver: its lowest neighbour, itself if none is lower."""
    ny, nx = z.shape
    padded = np.pad(z, 1, constant_values=np.inf)
    best, rec = z.copy(), np.arange(ny * nx).reshape(ny, nx)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            nb = padded[1 + dj:ny + 1 + dj, 1 + di:nx + 1 + di]
            lower = nb < best
            best = np.where(lower, nb, best)
            rec = np.where(lower, rec + dj * nx + di, rec)
    return rec


def test_thread_cells_are_the_one_cell_wide_ice_on_a_flow_path():
    """The class behind the strips: one-cell-wide ice (its 2x2-opened
    thickness under half its own) narrower than the hand-off width, on a flow
    path. The opening is the grey opening by a 2x2 block, with bare ground off
    the grid and the far edge across a looped seam."""
    # gate: the class is read through the module helper _threads
    from scipy.ndimage import grey_opening
    rng = np.random.RandomState(3)
    field = rng.rand(15, 19) * (rng.rand(15, 19) > 0.3)
    unrouted = np.arange(field.size).reshape(field.shape)
    np.testing.assert_array_equal(
        _threads(field, unrouted)[1],
        grey_opening(field, size=(2, 2), mode='constant', cval=0.0))
    # across a looped seam: the same field tiled, opened, and cut back out
    np.testing.assert_array_equal(
        _threads(field, unrouted, wrap_y=True)[1],
        grey_opening(np.tile(field, (3, 1)), size=(2, 2), mode='constant',
                     cval=0.0)[15:30])

    # a string on bare ground: every icy cell, with nothing left under it
    path = [(k, k) for k in range(3, 14)]
    H, rec = _string(STRIP_N, path, 0.8)
    in_class, opened = _threads(H, rec)
    np.testing.assert_array_equal(in_class, H > 0)
    assert not opened.any()
    # ...through a film a tenth as thick: the film is what the cell layer keeps
    film = np.where(H > 0, H, 0.1 * H.max())
    in_class, opened = _threads(film, rec)
    np.testing.assert_array_equal(in_class, H > 0)
    np.testing.assert_allclose(opened[H > 0], 0.1 * H.max())
    # ...too wide for a strip at the default hand-off (the footprint draws
    # it), a strip under a wider one
    wide = _string(STRIP_N, path, 3.5)
    assert not _threads(*wide)[0].any()
    assert _threads(*wide, width_cells=4.0)[0].any()
    # ...where the model reads sheet (mode D), a slab: not a strip
    assert not _threads(H, rec, channel=np.zeros(H.shape, dtype=bool))[0].any()
    np.testing.assert_array_equal(
        _threads(H, rec, channel=np.ones(H.shape, dtype=bool))[0], H > 0)
    # ...with no routing (every cell its own receiver): not a strip
    assert not _threads(H, np.arange(H.size).reshape(H.shape))[0].any()
    # a lone icy cell, and a one-cell-wide finger whose cells each shed
    # sideways onto bare ground, lie on no flow path: left to the cell layer
    lone, rec_lone = _string(9, [(4, 4), (4, 5)], 0.8)
    assert not _threads(lone, rec_lone)[0].any()
    finger = np.zeros((9, 9))
    finger[2:7, 4] = lone.max()
    rec_finger = np.arange(81).reshape(9, 9)
    rec_finger[2:7, 4] += 1                       # each cell drains east
    assert not _threads(finger, rec_finger)[0].any()


def test_link_strips_draw_true_width_and_carry_their_payload():
    """A strip is the claimed width W = alpha_g*H with centreline depth
    hc_over_H*H, shaped ``1 - u**profile`` across (the parabola at 2), and it
    carries its per-cell payload along the link; a bare receiver ends it in a
    toe."""
    # gate: rasterized through the module helper _strips
    row, W_cells, os_ = STRIP_ROW, 1.6, 8
    H, rec = _row_string(W_cells)
    payload = 100.0 + np.arange(H.size, dtype=float).reshape(H.shape)
    px = STRIP_CELL / os_
    col, j_mid = 8 * os_, row * os_
    hc_H = 1.5 * H.max()
    depth, carried = _strips(H, rec, payload)
    assert (depth[:, col] > 0).sum() * px == pytest.approx(
        W_cells * STRIP_CELL, abs=1.5 * px)
    assert depth[j_mid, col] == pytest.approx(hc_H)
    assert carried[j_mid, col] == payload[row, 8]          # on the node
    assert carried[j_mid, col + os_ // 2] == pytest.approx(
        0.5 * (payload[row, 8] + payload[row, 9]))          # half-way down the link
    # the section: 1 - u**profile at the fraction u of the half-width
    k = 3
    u = k * px / (0.5 * W_cells * STRIP_CELL)
    assert depth[j_mid + k, col] == pytest.approx(hc_H * (1 - u ** 2))
    flatter = _strips(H, rec, payload, profile=4.0)[0]
    assert flatter[j_mid + k, col] == pytest.approx(hc_H * (1 - u ** 4))
    # the toe: the last link thins to nothing at the bare cell that ends it,
    # and nothing is drawn beyond
    toe = depth[j_mid, 13 * os_:14 * os_ + 1]
    assert (np.diff(toe) < 0).all() and toe[-1] == 0
    assert not depth[:, 14 * os_ + 1:].any()


@pytest.mark.parametrize('outlet', [False, True])
def test_link_strips_hold_their_payload_to_the_end(outlet):
    """A per-cell ``value`` (the speed) is carried along a link as the surface
    is, but HELD at the cell's own to the end of a link whose receiver has
    none: bare ground, or a self-receiving outlet cell. A speed running on to
    that receiver's zero would put the strip's tail under speed_min, an
    uncoloured hole inside the outlined ice."""
    row, os_ = STRIP_ROW, 8
    H, rec = _row_string(1.6)
    if outlet:
        H[row, 14] = H[row, 13]             # icy, and its own receiver
    payload = 100.0 + np.arange(H.size, dtype=float).reshape(H.shape)
    j_mid, near_end = row * os_, 14 * os_ - 1
    depth, carried, held = _strips(H, rec, payload, value=payload)
    assert depth[j_mid, near_end] > 0
    assert carried[j_mid, near_end] == pytest.approx(
        payload[row, 13] + 7 / 8 * (payload[row, 14] - payload[row, 13]))
    last_link = slice(13 * os_, 14 * os_)
    np.testing.assert_allclose(held[j_mid, last_link], payload[row, 13])
    # a link between two cells with values of their own still interpolates
    assert held[j_mid, 12 * os_ + os_ // 2] == pytest.approx(
        0.5 * (payload[row, 12] + payload[row, 13]))


def test_link_strip_into_wide_ice_keeps_its_own_depth():
    """Where a strip runs into ice that is not a strip it keeps its own width
    AND depth up to the receiver's node: that ice is the cell layer's to
    draw (the receiver's full column at the strip's width would be a deep
    finger into the trunk)."""
    row, os_ = STRIP_ROW, 8
    H, rec = _row_string(0.8, bare=10)
    thin = H[row, 2]
    H[row - 1:row + 2, 10:13] = 10 * thin           # the wide ice it joins
    cells = np.zeros(H.shape, dtype=bool)
    cells[row, 2:10] = True
    depth = _strips(H, rec, cells=cells)[0]
    np.testing.assert_allclose(depth[row * os_, 9 * os_:10 * os_ + 1],
                               1.5 * thin)
    assert not depth[:, 10 * os_ + 1:].any()        # and it stops on that node


def test_link_strips_bend_towards_the_thickest_donor():
    """Where two threads join, the node is relaxed towards its THICKEST donor
    (and its receiver): the trunk runs straight through the junction and the
    tributary bends to meet it, whatever order the cells come in."""
    row, os_ = STRIP_ROW, 8

    def junction_row(W_along, W_diagonal):
        """Row of the centreline at the junction node (row, 9): one thread
        comes in along the row, one up the diagonal from below."""
        H, rec = _row_string(1.2, first=5, bare=13)
        H[row, 5:9] = W_along * STRIP_CELL / STRIP_ALPHA_G
        for j, i in ((5, 6), (6, 7), (7, 8)):
            H[j, i] = W_diagonal * STRIP_CELL / STRIP_ALPHA_G
            rec[j, i] = (j + 1) * STRIP_N + i + 1
        return int(np.argmax(_strips(H, rec)[0][:, 9 * os_]))

    assert junction_row(1.0, 0.6) == row * os_      # straight through
    assert junction_row(0.6, 1.0) < row * os_ - 2   # pulled down the diagonal


def test_strip_arguments_are_validated():
    """``trunk_display='strips'`` needs the footprint extent: asked for under
    'cells' or the raw preset it is refused (the presets choose it under the
    footprint alone, so those renders draw none unasked). The strip width and
    profile must be positive."""
    plotter = _strip_plotter(*_row_string(1.4))
    for kw in (dict(ice_extent='cells'), dict(style='raw')):
        with pytest.raises(ValueError, match="needs ice_extent='footprint'"):
            plotter.landscape(trunk_display='strips', **kw)
        plotter.landscape(colorbar=False, **kw)
    for name in ('strip_width_cells', 'strip_profile'):
        for bad in (0.0, -1.0, float('nan')):
            with pytest.raises(ValueError, match=name):
                plotter.landscape(**{name: bad})
    plt.close('all')


def test_link_strips_draw_a_diagonal_thread():
    """A one-cell-wide glacier running at 45 degrees is drawn in one piece,
    from its head to a toe on the bare cell past its last one. Without the
    strips the outline smoothing erases it whole: every step is diagonal, so
    the smoothed indicator never reaches 1/2."""
    # gate: the strip-free render is trunk_display='none'
    from scipy.ndimage import label
    path = [(k, k) for k in range(3, 14)]
    plotter = _strip_plotter(*_string(STRIP_N, path, 0.8))
    assert not _drawn_ice(plotter, trunk_display='none').any()
    ice = _drawn_ice(plotter)
    os_ = STRIP_OVERSAMPLE
    for j, i in path[:-1]:
        assert ice[j * os_, i * os_], 'an icy node is not drawn'
        assert ice[j * os_ + os_ // 2, i * os_ + os_ // 2], 'a link is broken'
    assert label(ice)[1] == 1
    jj, ii = np.nonzero(ice)
    assert np.abs(jj - ii).max() <= os_           # within a cell of the string
    assert max(jj.max(), ii.max()) <= path[-1][0] * os_     # not past the toe


@pytest.mark.parametrize('W_cells', [0.6, 1.4, 2.6])
def test_link_strip_is_drawn_at_the_closure_width(W_cells):
    """An isolated one-cell-wide glacier is drawn W = alpha_g*H wide, to
    within a subgrid pixel, whether W is under a cell or over two. Without
    the strips the same glacier is the outline-smoothed line of its cells,
    three quarters of a cell wide whatever W is, until the footprint's discs
    reach the next cells at two."""
    plotter = _strip_plotter(*_row_string(W_cells))
    px = STRIP_CELL / STRIP_OVERSAMPLE
    col = 8 * STRIP_OVERSAMPLE                             # mid-glacier
    width = _drawn_ice(plotter)[:, col].sum() * px
    assert width == pytest.approx(W_cells * STRIP_CELL, abs=px)
    plain = _drawn_ice(plotter, trunk_display='none')[:, col].sum() * px
    if W_cells < 2:
        assert plain == pytest.approx(0.75 * STRIP_CELL)
    else:
        assert plain > W_cells * STRIP_CELL + px          # three cells' worth


def test_link_strips_leave_a_sheet_alone():
    """A dome has no one-cell-wide ice on a flow path: every icy cell sits in
    a 2x2 block of comparable ice or, on the ragged margin, drains straight
    onto bare ground. The thread class is empty and the default render is the
    strip-free one."""
    # gate: pins the thread class and the render alone (the ribbons' trunk
    # class has its own tests); the strip-free render is trunk_display='none'
    n = 41
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - 20, yy - 20) * STRIP_CELL
    H = 600.0 * np.sqrt(np.clip(1.0 - (r / 8000.0) ** 2, 0.0, None))
    rec = _d8(H)
    assert not _threads(H, rec)[0].any()
    plotter = _strip_plotter(H, rec)
    np.testing.assert_array_equal(
        _drawn_ice(plotter), _drawn_ice(plotter, trunk_display='none'))


def test_link_strips_follow_mode_d_channel_cells():
    """On a mode-D frame the strips are drawn on the model's channel cells
    only, those whose per-cell datum is at least halfway from the sheet's to
    the valley's: a string the model reads sheet (datum 1) is a slab and
    renders strip-free; the same string as channel cells (datum 1.5) is drawn
    as strips."""
    H, rec = _row_string(1.4)
    sheet = _strip_plotter(H, rec, hc=np.ones_like(H))
    np.testing.assert_array_equal(
        _drawn_ice(sheet), _drawn_ice(sheet, trunk_display='none'))
    channel = _strip_plotter(H, rec, hc=np.full_like(H, 1.5))
    assert (_drawn_ice(channel).sum()
            > 1.5 * _drawn_ice(channel, trunk_display='none').sum())


def test_link_strips_cross_a_looped_seam():
    """A thread that wraps a looped axis is drawn up to BOTH edges and never
    as a stripe across the map: the wrapped link itself lies off the raster
    (column nx-1's right neighbour is column 0, a cell beyond the last node),
    so the discs on its two nodes are all of it that shows, and the node
    relaxation does not pull a seam node towards its neighbour across the
    map."""
    from siim.plotting._render import _link_strips, _thread_cells
    H = np.zeros((STEM_NY, STEM_NX))
    H[STEM_ROW, [STEM_NX - 2, STEM_NX - 1, 0, 1, 2]] = 60.0   # W = 360 m < dx
    rec = np.arange(STEM_NY * STEM_NX).reshape(STEM_NY, STEM_NX)
    rec[STEM_ROW, STEM_NX - 2] = STEM_ROW * STEM_NX + STEM_NX - 1
    rec[STEM_ROW, STEM_NX - 1] = STEM_ROW * STEM_NX    # nx-1 -> column 0
    rec[STEM_ROW, 0:3] = np.arange(1, 4) + STEM_ROW * STEM_NX
    dx = STEM_LX / (STEM_NX - 1)
    oversample = 4
    j_mid = STEM_ROW * oversample

    def draw():
        """The thread class of H across the looped x seam, and its strips."""
        cells = _thread_cells(H, rec, STEM_ALPHA_G, dx, 3.0, wrap_x=True)[0]
        return cells, _link_strips(
            rec, H, 1.5 * H, cells, STEM_NX, STEM_NY, STEM_LX, STEM_LY,
            STEM_ALPHA_G, oversample, hc_over_H=1.5)[0]

    cells, depth = draw()
    np.testing.assert_array_equal(cells, H > 0)
    drawn = depth[j_mid] > 0
    assert drawn[:3 * oversample].all()               # columns 0..2, to the toe
    assert drawn[(STEM_NX - 2) * oversample:].all()   # columns nx-2..nx-1
    assert not drawn[3 * oversample + 1:(STEM_NX - 2) * oversample - 1].any()
    # the strip stays on its row: half its width, to the pixel
    rows = np.nonzero((depth > 0).any(axis=1))[0]
    assert rows.min() == j_mid - 1 and rows.max() == j_mid + 1
    # The limit: a strip whose LAST link wraps the seam onto bare ground has
    # no toe on the map. The toe lies in the unseen cell past the edge, so the
    # strip ends at the edge on its source's disc, with nothing drawn on the
    # far side.
    H[STEM_ROW, 0:3] = 0.0
    cells, depth = draw()
    np.testing.assert_array_equal(cells, H > 0)
    drawn = depth[j_mid] > 0
    assert drawn[(STEM_NX - 2) * oversample:].all()
    assert not drawn[:(STEM_NX - 2) * oversample - 1].any()


@pytest.mark.filterwarnings('ignore:this run did not store the closure')
def test_link_strips_carry_the_speed(_iced_model, monkeypatch):
    """Under 'bedrock+speed' the strips carry the per-cell speed beside their
    ice surface, as the ``value`` of their one ``_link_strips`` call, and the
    render differs from the strip-free one, which rasterizes none. (The
    fixture stores no closure pair, so its speed is the approximate one: the
    warning is the fixture's, not the strips'.)"""
    # gate: one _link_strips call carries the surface and, as ``value``, the
    # speed; the strip-free render is trunk_display='none'
    import siim.plotting.landscape as landscape_mod
    m = _iced_model
    calls = []
    real = landscape_mod._link_strips

    def spy(rec, H, payload, *args, **kwargs):
        calls.append((np.array(payload, dtype=float), kwargs['value']))
        return real(rec, H, payload, *args, **kwargs)

    monkeypatch.setattr(landscape_mod, '_link_strips', spy)

    def raster(**kw):
        fig, ax = m.plot.landscape(field='bedrock+speed', i=-1,
                                   colorbar=False, speed_min=1e-3, **kw)
        img = np.asarray(ax.get_images()[0].get_array(), dtype=float).copy()
        plt.close(fig)
        return img

    assert not np.array_equal(raster(), raster(trunk_display='none'))
    (surface, speed), = calls                     # one call, the first render's
    H, zb = np.asarray(m.H_out[-1]), np.asarray(m.zb_out[-1])
    np.testing.assert_allclose(surface, zb + m.hc_over_H * H)
    assert (speed >= 0).all() and (speed[H > 0] > 0).any()
    assert not np.allclose(speed, surface)


def _bar_extends(fig):
    """``{colorbar label: extend}`` of a landscape figure."""
    return {a.get_ylabel(): a._colorbar.extend for a in fig.axes
            if getattr(a, '_colorbar', None) is not None}


def test_ice_colorbar_arrows_where_the_drawn_depth_saturates(_iced_model):
    """The ice bar gets an arrow where the drawn column depth runs past its
    H_max, as the bed bar does at z_min/z_max (Eric, 2026-11-05): none at the
    default run-global H_max, 'max' under a shallower explicit one, an
    explicit extend_ice wins, and a movie decides it once."""
    from siim.plotting.landscape import _frozen_scale_kwargs
    m = _iced_model
    for kw, want in ((dict(), 'neither'), (dict(H_max=10.0), 'max'),
                     (dict(H_max=10.0, extend_ice='neither'), 'neither')):
        fig, _ = m.plot.landscape(field='bedrock+ice', i=-1, **kw)
        assert _bar_extends(fig)['Ice column depth (m)'] == want, kw
        plt.close(fig)
    with pytest.raises(ValueError, match='extend_ice'):
        m.plot.landscape(field='bedrock+ice', i=-1, extend_ice='up')
    assert _frozen_scale_kwargs(m, dict(field='bedrock+ice'))['extend_ice'] == 'neither'
    assert _frozen_scale_kwargs(m, dict(field='bedrock+ice', H_max=10.0))['extend_ice'] == 'max'
    # a one-frame movie decides exactly as the still does, at both ends
    last = len(m.output_times) - 1
    for kw in (dict(), dict(H_max=10.0), dict(H_min=20.0), dict(H_min=20.0, H_max=10.0)):
        fig, _ = m.plot.landscape(field='bedrock+ice', i=last, **kw)
        still = _bar_extends(fig)['Ice column depth (m)']
        plt.close(fig)
        frozen = _frozen_scale_kwargs(m, dict(field='bedrock+ice', **kw), [last])['extend_ice']
        assert frozen == still, kw


def test_section_panel_is_sized_for_its_vertical_exaggeration(_iced_model):
    """The section panel's height gives it section_ve (default 4) over its
    z_min..z_max range, clamped to 0.8-2.6 in; the panel prints the VE it
    actually got, so a clamped one says so (Eric, 2026-11-05)."""
    m = _iced_model

    def ve_label(**kw):
        fig, _ = m.plot.landscape(field='bedrock+ice', i=-1, cross_section=15.0, **kw)
        cs = [a for a in fig.axes if any(t.get_text().startswith('VE') for t in a.texts)]
        assert len(cs) == 1, "test setup: one section panel"
        text = [t.get_text() for t in cs[0].texts if t.get_text().startswith('VE')][0]
        height = cs[0].get_position().height * fig.get_figheight()
        plt.close(fig)
        return text, height

    text, height = ve_label()
    assert 0.8 < height < 2.6, "test setup: the default panel must not be clamped"
    assert text == 'VE 4$\\times$'
    text, height = ve_label(section_ve=40.0)
    assert height == pytest.approx(2.6) and text != 'VE 40$\\times$'   # clamped, and says so
    with pytest.raises(ValueError, match='section_ve'):
        m.plot.landscape(field='bedrock+ice', i=-1, cross_section=15.0, section_ve=0.0)


def test_veil_ramp_is_linear_and_keeps_thin_ice_subordinate():
    """The veil opacity is set by ABSOLUTE column depth (a straight line at
    sharpness 1, the shipped S-curve at 2), 0 at no ice and
    opaque from ``opaque_depth`` down, with no floor: a few metres of ice no
    longer tint the terrain, and the ramp does not stretch with the run's
    H_max (kilometres on a sheet run). The shipped S-curve (sharpness 2)
    fades thin ice further, is 50 % at half ``opaque_depth`` (100 m) and
    eases into full opacity there."""
    import inspect
    from siim.plotting.landscape import LandscapeMixin, _veil_alpha
    depth = np.array([0.0, 3.0, 30.0, 150.0, 300.0, 600.0])
    # gate: opacity by absolute depth (Eric, 2026-11-05), replacing the
    # 0.12-floored ramp on depth / H_max; then an S-curve, sharpness 2,
    # opaque at 100 m
    a = _veil_alpha(depth, 300.0)
    np.testing.assert_allclose(a, [0.0, 0.01, 0.1, 0.5, 1.0, 1.0], atol=1e-12)
    assert a[1] < 0.12 - 0.1                # 3 m: far below the old floor
    params = inspect.signature(LandscapeMixin.landscape).parameters
    opaque, k = params['ice_opaque_depth'].default, params['ice_alpha_sharpness'].default
    assert (opaque, k) == (100.0, 2.0)
    d = np.array([10.0, 20.0, 50.0, 80.0, 100.0, 150.0])
    np.testing.assert_allclose(_veil_alpha(d, opaque, k),
                               [1 / 82, 1 / 17, 0.5, 16 / 17, 1.0, 1.0], atol=1e-12)
    assert _veil_alpha(20.0, opaque, k) < 0.06                   # 20 m: under 6 %
    d = np.linspace(0.0, opaque, 41)                            # symmetric about half depth
    np.testing.assert_allclose(_veil_alpha(d, opaque, k) + _veil_alpha(opaque - d, opaque, k),
                               1.0, atol=1e-12)


def test_trunk_display_none_is_the_plain_veil(_iced_model, monkeypatch):
    """``trunk_display='none'`` is the plain veil: neither trunk layer's
    machinery is invoked (nor under ``style='raw'``, nor under the cells
    extent), the layers' kwargs are no-ops, and ribbons with a seed width no
    cell can reach collapse onto the same image pixel for pixel. The smooth
    default is ``'strips'``, a different render that never runs the ribbons;
    ribbons never run the strips."""
    import siim.plotting.landscape as landscape_mod
    m = _iced_model

    def raster(**kw):
        fig, ax = m.plot.landscape(i=-1, colorbar=False, z_min=0.0,
                                   z_max=1500.0, **kw)
        img = np.asarray(ax.get_images()[0].get_array(), dtype=float).copy()
        plt.close(fig)
        return img

    base = raster(trunk_display='none')
    np.testing.assert_array_equal(base, raster(
        trunk_display='none', trunk_alpha=0.2, trunk_width_cells=0.1,
        strip_width_cells=1.0, strip_profile=4.0))
    # gate: the default draws link strips (Eric, 2026-11-30), so it is no
    # longer the plain veil (the assertion was equality with it); ribbons stay
    # opt-in (Eric, 2026-11-05)
    default = raster()
    assert not np.array_equal(base, default)
    np.testing.assert_array_equal(default, raster(trunk_display='strips'))
    np.testing.assert_array_equal(base, raster(trunk_display='ribbons',
                                               trunk_width_cells=1e6))
    assert not np.allclose(base, raster(trunk_display='ribbons'))

    def boom(*args, **kwargs):
        raise AssertionError('a trunk layer ran on a path that draws none')

    monkeypatch.setattr(landscape_mod, '_trunk_ribbons', boom)
    monkeypatch.setattr(landscape_mod, '_channel_closure', boom)
    raster()                                        # the default: 'strips'
    raster(trunk_display='none')
    m.plot.landscape(i=-1, style='raw', colorbar=False)
    plt.close('all')
    monkeypatch.undo()
    monkeypatch.setattr(landscape_mod, '_thread_cells', boom)
    monkeypatch.setattr(landscape_mod, '_link_strips', boom)
    raster(trunk_display='none')
    raster(trunk_display='ribbons')
    raster(ice_extent='cells')              # the presets' strips follow the footprint
    m.plot.landscape(i=-1, style='raw', colorbar=False)
    plt.close('all')


def test_ribbons_separate_the_trunks_from_the_apron(_iced_model):
    """The point of the look: the resolved trunks stop reading as slightly
    darker streaks in a uniform veil. Measured as the mean RGB distance
    between trunk and apron pixels (the veil-only render scored 0.13 against
    0.67 for apron-vs-bare on the reference run)."""
    from siim.plotting._render import (_channel_closure, _trunk_ribbons,
                                       _footprint_ice_surface, _smooth_ice_mask)
    m = _iced_model
    i = -1
    H = np.asarray(m.H_out[i], dtype=float)
    zb = np.asarray(m.zb_out[i], dtype=float)
    rec, area = m.receivers_out[i], np.asarray(m.area_out[i], dtype=float)
    ny, nx = H.shape
    dx, dy = m.Lx / (nx - 1), m.Ly / (ny - 1)
    oversample = 4
    cls = _channel_closure(H, rec, m.alpha_g * H >= dx)
    assert cls.any() and cls.sum() < (H > 0).sum()   # some, not all, ice
    trunk = _trunk_ribbons(rec, H, area, zb + m.hc_over_H * H, cls, nx, ny,
                           m.Lx, m.Ly, m.alpha_g, oversample,
                           hc_over_H=m.hc_over_H)[0] > 0
    _, ice_nat, _ = _footprint_ice_surface(H, zb, rec, m.alpha_g, dy, dx,
                                           False, False,
                                           hc_over_H=m.hc_over_H)
    Y, X = _subgrid_coords(ny, nx, oversample)
    apron = _smooth_ice_mask(ice_nat, Y, X, 2.0) & ~trunk
    assert trunk.any() and apron.any()

    def contrast(**kw):
        # gate: the 2.0 factor was calibrated on the gist_earth bed, which shows
        # through the translucent apron; pinned when the default bed map became
        # the trimmed turku (Phase C, 2026-11-05), where it measures 1.97x.
        fig, ax = m.plot.landscape(i=i, colorbar=False, z_min=0.0,
                                   z_max=1500.0, cmap_bed='gist_earth', **kw)
        img = np.asarray(ax.get_images()[0].get_array(), dtype=float)
        d = float(np.linalg.norm(img[trunk].mean(0) - img[apron].mean(0)))
        plt.close(fig)
        return d

    # gate: the outline asserts moved to test_ribbons_outline_the_margin,
    # unmarked; ribbons are opt-in since 2026-11-05, so asked for explicitly
    assert contrast(trunk_display='ribbons') > 2.0 * contrast(trunk_display='none')


def test_ribbons_outline_the_margin(_iced_model):
    """Under ribbons the margin outlines the RIBBONS only, so a frame with no
    resolved trunk draws no outline at all rather than ringing every
    glacieret."""
    m, i = _iced_model, -1

    def n_outlines(**kw):
        fig, ax = m.plot.landscape(i=i, colorbar=False, contour_interval=0,
                                   z_min=0.0, z_max=1500.0, **kw)
        n = len(ax.collections)
        plt.close(fig)
        return n

    # gate: ribbons are opt-in since 2026-11-05, so asked for explicitly
    assert n_outlines(trunk_display='none') == 1     # the veil is outlined
    assert n_outlines(trunk_display='ribbons') == 1  # ...the ribbons are
    assert n_outlines(trunk_display='ribbons',
                      trunk_width_cells=1e6) == 0    # ...the veil is NOT
