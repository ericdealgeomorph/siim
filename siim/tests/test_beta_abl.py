"""The two-slope mass balance (beta above the ELA, beta_abl below it) and P / beta as (ny, nx) fields (2D,
in-house driver).

- unset beta_abl, or beta_abl = beta, is the one-slope run bit for bit;
- uniform P / beta / beta_abl fields are their scalars bit for bit (modes C and D);
- the source itself: each slope on its side of the ELA, the cap at P;
- wrong shapes and the xsimlab adapter are refused.
"""
import numpy as np
import pytest

from siim._core.step import _ice_source
from siim.siim2d import siim as siim2d
from siim.tests.test_constructor_knobs import _NX, _NY, _cfg, _run
from siim.tests.test_sheet_knobs import _assert_same_outputs


def _mode(mode, **kw):
    return _cfg(mode=mode, **(dict(flow_routing='mfd') if mode == 'D' else {}), **kw)


def test_ice_source_two_slopes_and_cap():
    z = np.array([0.0, 50.0, 100.0, 300.0, 5000.0])
    b = _ice_source(z, 100.0, 0.01, 1.0, 2.0, beta_abl=0.03)
    np.testing.assert_allclose(b, [-3.0, -1.5, 0.0, 2.0, 2.0])   # below: 0.03; above: 0.01, capped at P = 2
    np.testing.assert_array_equal(_ice_source(z, 100.0, 0.01, 1.0, 2.0),
                                  _ice_source(z, 100.0, 0.01, 1.0, 2.0, beta_abl=0.01))


@pytest.mark.pin
@pytest.mark.parametrize('mode', ['B', 'C', 'D'])
def test_beta_abl_equal_to_beta_is_one_slope(mode):
    ref = _run(_mode(mode))
    _assert_same_outputs(_run(_mode(mode, beta_abl=_cfg()['beta'])), ref)


@pytest.mark.pin
@pytest.mark.parametrize('mode', ['C', 'D'])
def test_uniform_fields_are_their_scalars(mode):
    P, beta, abl = 1.3, 0.008, 0.02
    full = lambda v: np.full((_NY, _NX), v)
    m = _run(_mode(mode, P=full(P), beta=full(beta), beta_abl=full(abl)))
    _assert_same_outputs(m, _run(_mode(mode, P=P, beta=beta, beta_abl=abl)))
    assert m.H_out.max() > 0 and m.P == pytest.approx(P) and m.beta == pytest.approx(beta)


@pytest.mark.pin
def test_references_keep_one_slope():
    """A beta field's spatial mean is the analytical reference's beta; beta_abl stays out of it; a given zT
    stays the zT reported; zELA = zT - P/beta cell by cell."""
    beta = np.linspace(0.005, 0.015, _NX)[None, :] * np.ones((_NY, 1))
    m = siim2d(_cfg(zELA=None, zT=400.0, P=1.0, beta=beta, beta_abl=0.05))
    assert m.beta == pytest.approx(beta.mean()) and m.zT == 400.0
    assert m._analytical_user_params(_cfg(beta=beta))['beta'] == pytest.approx(beta.mean())
    np.testing.assert_allclose(m._zELA_static, 400.0 - 1.0 / beta)


def test_zT_series_with_a_field_raises():
    with pytest.raises(ValueError, match='zT with a P or beta field'):
        siim2d(_cfg(zELA=None, zT=np.full(_cfg()['nt'], 400.0), P=np.ones((_NY, _NX))))


def test_steeper_ablation_shrinks_the_ice():
    one, two = _run(_mode('C')), _run(_mode('C', beta_abl=3 * _cfg()['beta']))
    assert two.H_out[-1].sum() < one.H_out[-1].sum()


@pytest.mark.parametrize('key', ['P', 'beta', 'beta_abl'])
def test_field_wrong_shape_raises(key):
    with pytest.raises(ValueError, match=key):
        siim2d(_cfg(**{key: np.full((_NY + 1, _NX), 0.01)}))


@pytest.mark.parametrize('kw', [dict(beta_abl=0.02), dict(P=np.ones((_NY, _NX))), dict(beta=np.full((_NY, _NX), 0.01))])
def test_adapter_refuses(kw):
    with pytest.raises(NotImplementedError, match='beta_abl'):
        siim2d(_cfg(**kw)).run(driver='xsimlab')
