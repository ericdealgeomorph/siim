"""``initial_topography`` from a CSV file or a DataFrame, in both models."""
import numpy as np
import pandas as pd
import pytest

from siim.siim1d import siim as siim1d
from siim.siim2d import siim as siim2d

_NY, _NX = 5, 7
_X, _Y = 2000.0 * np.arange(_NX), 1500.0 * np.arange(_NY)
_Z = np.arange(_NY * _NX, dtype=float).reshape(_NY, _NX) ** 2      # no symmetry to hide a flip
_RUN = dict(T=1e3, nt=3, nt_out=2, progress_bar=False)
_SEEDED = dict(_RUN, seed=1)


def _table_2d():
    xx, yy = np.meshgrid(_X + 5e5, _Y - 3e4)              # map coordinates, not a 0 origin
    return pd.DataFrame({'x': xx.ravel(), 'y': yy.ravel(), 'topography__elevation': _Z.ravel()})


def _table_1d():
    return pd.DataFrame({'x': _X + 5e5, 'topography__elevation': _Z[0]})


def _as(kind, df, tmp_path):
    if kind == 'frame':
        return df
    df.to_csv(tmp_path / 'topo.csv', index=False)
    return str(tmp_path / 'topo.csv') if kind == 'csv' else tmp_path / 'topo.csv'


@pytest.mark.parametrize("kind", ['frame', 'csv', 'path'])
def test_2d_table_sets_the_grid_and_keeps_every_cell_in_place(tmp_path, kind):
    """Rows in any order; row 0 is the lowest y, column 0 the lowest x."""
    m = siim2d(dict(_SEEDED, initial_topography=_as(kind, _table_2d().sample(frac=1, random_state=3), tmp_path)))
    assert (m.grid_nx, m.grid_ny, m.Lx, m.Ly) == (_NX, _NY, _X[-1], _Y[-1])
    np.testing.assert_array_equal(m.initial_topography, _Z)
    m.run()
    same = siim2d(dict(_SEEDED, nx=_NX, ny=_NY, Lx=_X[-1], Ly=_Y[-1], initial_topography=_Z))
    same.run()
    np.testing.assert_array_equal(m.zb_out, same.zb_out)


@pytest.mark.parametrize("kind", ['frame', 'csv', 'path'])
def test_1d_table_sets_the_grid(tmp_path, kind):
    m = siim1d(dict(_RUN, initial_topography=_as(kind, _table_1d(), tmp_path)))
    assert (m.nx, m.L, m.dx) == (_NX, _X[-1], 2000.0)


@pytest.mark.parametrize("kind", ['frame', 'csv', 'path'])
def test_1d_table_is_placed_by_its_x_column(tmp_path, kind):
    """It loaded mirrored: m.x runs from L down to 0, and the table was sorted
    ascending. Saving a profile against m.x and loading it back is the identity,
    whatever the order of the rows."""
    ref = siim1d(dict(_RUN, nx=_NX, L=_X[-1]))
    ref.run()
    df = pd.DataFrame({'x': ref.x, 'topography__elevation': np.round(ref.zb)})
    assert df['topography__elevation'].iloc[0] == 0 < df['topography__elevation'].iloc[-1]
    for rows in (df, df[::-1], df.sample(frac=1, random_state=3)):
        m = siim1d(dict(_RUN, initial_topography=_as(kind, rows, tmp_path)))
        np.testing.assert_allclose(m.x, ref.x)
        np.testing.assert_array_equal(m.initial_topography, np.round(ref.zb))


@pytest.mark.parametrize("model, table", [(siim1d, _table_1d), (siim2d, _table_2d)])
def test_the_latest_time_slice_is_read(model, table):
    late = table()
    early = late.assign(topography__elevation=-1.0, time=0.0)
    both = pd.concat([late.assign(time=2e4), early])
    np.testing.assert_array_equal(
        model(dict(_RUN, initial_topography=both)).initial_topography,
        model(dict(_RUN, initial_topography=late)).initial_topography)


@pytest.mark.parametrize("model, table", [(siim1d, _table_1d), (siim2d, _table_2d)])
def test_unusable_tables_are_refused(model, table):
    df = table()
    for bad, match in [
            (df.drop(columns='x'), r"missing column\(s\): \['x'\]"),
            (df.assign(x=df['x'] ** 1.1), "x coordinates are not uniformly spaced"),
            (df.assign(topography__elevation=[np.nan, *df['topography__elevation'][1:]]), "1 of"),
            (df.assign(topography__elevation=[-9999.0, *df['topography__elevation'][1:]]), "nodata")]:
        with pytest.raises(ValueError, match=match):
            model(dict(_RUN, initial_topography=bad))
    with pytest.raises(TypeError, match="DataFrame, or CSV"):
        model(dict(_RUN, initial_topography=[0.0, 1.0]))


def test_a_2d_table_with_a_missing_cell_is_refused():
    with pytest.raises(ValueError, match="1 of 35 cells"):
        siim2d(dict(_RUN, initial_topography=_table_2d().drop(index=11)))
