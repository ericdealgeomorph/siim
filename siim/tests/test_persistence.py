"""Focused tests for the versioned siim2d pickle envelope."""
import importlib
import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from siim import __version__, constants


siim2d_module = importlib.import_module("siim.siim2d")
siim2d = siim2d_module.siim


@pytest.mark.parametrize('case', ['mode_D', 'table', 'frame', 'ell', 'zT_overtopping'])
def test_the_parameters_in_ds_out_rebuild_the_run(case, tmp_path):
    """``siim_parameters`` holds what the run used: mode D's own defaults, the
    grid of a topography table, and no default that was replaced on the way."""
    x, y = np.meshgrid(500.0 * np.arange(12), 500.0 * np.arange(9))
    table = pd.DataFrame({'x': x.ravel(), 'y': y.ravel(),
                          'topography__elevation': (900.0 + 0.1 * x * np.sin(y / 900.0)).ravel()})
    table.to_csv(tmp_path / 'z.csv', index=False)
    given, expected = {
        'mode_D': (dict(mode='D', nx=19, ny=19, Lx=9e3, Ly=9e3, P=None),
                   dict(mode='D', flow_routing='mfd', inner_damping='adaptive', carve_width=True,
                        widening_rate=constants.MODE_D_WIDENING_RATE,
                        routing_filter_factor=constants.MODE_D_ROUTING_FILTER_FACTOR,
                        channel_bed_bar=constants.REGIME_BED_BAR, zELA=constants.ZELA,
                        P=constants.P)),
        'table': (dict(initial_topography=str(tmp_path / 'z.csv')),
                  dict(nx=12, ny=9, Lx=5500.0, Ly=4000.0)),
        'frame': (dict(initial_topography=table, mode='A'), dict(nx=12, ny=9, closure_flux='cell')),
        'ell': (dict(nx=9, ny=9, ell=1.5, zELA=600.0), dict(ell=1.5, nu=None)),
        'zT_overtopping': (dict(mode='B', nx=41, ny=41, Lx=2e4, Ly=2e4, zT=900.0,
                                overtopping_router=True),
                           dict(zT=900.0, zELA=None, overtopping_radius=constants.OVERTOPPING_RADIUS)),
    }[case]
    m = siim2d(dict(given, T=4e3, nt=5, nt_out=2, seed=1, progress_bar=False)); m.run()
    params = json.loads(m.ds_out.attrs['siim_parameters'])
    assert {k: params[k] for k in expected} == expected
    if case == 'frame':
        params['initial_topography'] = np.asarray(params['initial_topography'])
    again = siim2d(params); again.run()
    xr.testing.assert_identical(again.ds_out, m.ds_out)
    assert again.analytical.Lt == m.analytical.Lt or np.isnan(m.analytical.Lt)


def _model_for_save():
    """A minimal object is enough to exercise envelope serialization."""
    model = object.__new__(siim2d)
    model._user_params, model._removed_on = {}, {}
    model.ds_out = xr.Dataset()
    return model


def _valid_payload():
    return {
        "save_format": "siim.model-state.pickle",
        "schema_version": 1,
        "siim_version": __version__,
        "model_identity": "siim.siim2d.siim",
        "_user_params": {},
        "ds_out": xr.Dataset(),
    }


def _dump(path, payload):
    with path.open("wb") as stream:
        pickle.dump(payload, stream)


def test_save_writes_versioned_envelope(tmp_path):
    path = _model_for_save().save(tmp_path / "state")

    assert path == tmp_path / "state.pkl"
    with path.open("rb") as stream:
        payload = pickle.load(stream)

    assert set(payload) == {
        "save_format", "schema_version", "siim_version", "model_identity",
        "_user_params", "ds_out",
    }
    assert payload["save_format"] == "siim.model-state.pickle"
    assert payload["schema_version"] == 1
    assert payload["siim_version"] == __version__
    assert payload["model_identity"] == "siim.siim2d.siim"
    assert not list(tmp_path.glob(".state.pkl.*.tmp"))


def test_versioned_save_load_reconstructs_outputs_without_running(tmp_path):
    params = {
        "U": 1e-3, "zELA": 150, "beta": 1e-2, "P": 2,
        "alpha_g": 12, "Ko": 2e-6, "n": 1, "ce": 1e-4, "nu": 2,
        "sliding_law": "power", "lambda_p": 500, "k": 0.9,
        "T": 1.0, "nt": 2, "nt_out": 1, "Lx": 2e4, "Ly": 2e4,
        "nx": 3, "ny": 3, "seed": 1, "progress_bar": False,
    }
    shape = (1, 3, 3)
    floats = np.arange(9, dtype=float).reshape(shape)
    receivers = np.arange(9, dtype=np.int32).reshape(shape)
    data_vars = {
        name: (("time", "y", "x"), floats.copy())
        for name in (
            "topography__elevation", "glacial_flow__area",
            "glacial_flow__ice_flux", "glacial_flow__water_flux",
            "glacial_spl__erosion_rate", "glacial_spl__denudation",
        )
    }
    data_vars["glacial_spl__ice_thickness"] = (
        ("time", "y", "x"), np.ones(shape))
    data_vars["glacial_flow__receivers_2d"] = (
        ("time", "y", "x"), receivers)
    data_vars["glacial_flow__basin_ids"] = (
        ("time", "y", "x"), np.zeros(shape, dtype=np.int32))
    data_vars["glacial_flow__stack_2d"] = (
        ("time", "y", "x"), receivers)
    dataset = xr.Dataset(
        data_vars,
        coords={"time": [0.0], "x": [0.0, 1e4, 2e4],
                "y": [0.0, 1e4, 2e4], "tstep": ("time", [0.0])},
    )

    model = siim2d(params)
    model.ds_out = dataset
    loaded = siim2d.load(model.save(tmp_path / "roundtrip.pkl"))

    assert loaded._user_params == params
    assert np.array_equal(loaded.H_out, np.ones(shape))
    assert np.array_equal(loaded.zb_out, floats)
    assert np.array_equal(loaded.z_out, floats + 1.5)
    assert np.array_equal(loaded.output_times, np.array([0.0]))


def test_save_load_round_trip_subfolder_name(tmp_path, monkeypatch):
    """A batch-style name with a subfolder loads by the same relative name."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(siim2d, "_unpack_outputs", lambda self: None)
    path = _model_for_save().save("batch/run003")
    assert path == tmp_path / "model_outputs" / "saved_models" / "batch" / "run003.pkl"
    assert siim2d.load("batch/run003")._user_params == {}
    assert siim2d.load("batch/run003.pkl")._user_params == {}


def test_load_appends_the_suffix_to_a_dotted_name(tmp_path, monkeypatch):
    """A name with a dot loads the run saved under it, not its prefix's
    (audit #33: with_suffix turned 'sweep_nu1.5' into 'sweep_nu1.pkl')."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(siim2d, "_unpack_outputs", lambda self: None)
    for nu in (1.0, 1.5):
        model = _model_for_save()
        model._user_params = {"nu": nu}
        model.save(f"sweep_nu{nu:g}")
    assert siim2d.load("sweep_nu1.5")._user_params == {"nu": 1.5}
    assert siim2d.load("sweep_nu1")._user_params == {"nu": 1.0}


def test_failed_save_preserves_existing_file_and_cleans_temp(tmp_path, monkeypatch):
    path = tmp_path / "state.pkl"
    original = b"existing saved model"
    path.write_bytes(original)

    def fail_after_partial_write(_state, stream, protocol=None):
        stream.write(b"partial replacement")
        raise RuntimeError("simulated serialization failure")

    monkeypatch.setattr(siim2d_module.pickle, "dump", fail_after_partial_write)
    with pytest.raises(RuntimeError, match="simulated serialization failure"):
        _model_for_save().save(path)

    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".state.pkl.*.tmp"))


def test_load_rejects_unversioned_legacy_payload(tmp_path):
    path = tmp_path / "legacy.pkl"
    _dump(path, {"_user_params": {}, "ds_out": xr.Dataset()})

    with pytest.raises(ValueError, match="Unsupported legacy SIIM saved model"):
        siim2d.load(path)


def test_load_rejects_non_mapping_payload(tmp_path):
    path = tmp_path / "not-a-mapping.pkl"
    _dump(path, ["not", "a", "model"])

    with pytest.raises(ValueError, match="top-level pickle payload must be a dict"):
        siim2d.load(path)


def test_load_rejects_missing_required_key(tmp_path):
    path = tmp_path / "missing-key.pkl"
    payload = _valid_payload()
    del payload["siim_version"]
    _dump(path, payload)

    with pytest.raises(ValueError, match=r"missing required key.*siim_version"):
        siim2d.load(path)


@pytest.mark.parametrize(("changes", "match"), [
    ({"save_format": 1}, "'save_format' must be a string"),
    ({"save_format": "another.format"}, "Unsupported SIIM save format"),
    ({"schema_version": True}, "'schema_version' must be an integer"),
    ({"schema_version": 99}, "Unsupported SIIM save schema version 99"),
    ({"siim_version": ""}, "'siim_version' must be a non-empty string"),
    ({"model_identity": 1}, "'model_identity' must be a string"),
    ({"model_identity": "siim.siim1d.siim"}, "load it with the matching model class"),
    ({"_user_params": []}, "'_user_params' must be a dict"),
    ({"ds_out": {}}, "'ds_out' must be an xarray.Dataset"),
])
def test_load_rejects_invalid_envelope_values(tmp_path, changes, match):
    path = tmp_path / "invalid-envelope.pkl"
    payload = _valid_payload()
    payload.update(changes)
    _dump(path, payload)

    with pytest.raises(ValueError, match=match):
        siim2d.load(path)


def test_load_reports_invalid_pickle(tmp_path):
    path = tmp_path / "corrupt.pkl"
    path.write_bytes(b"this is not a pickle")

    with pytest.raises(ValueError, match="pickle is invalid or incompatible"):
        siim2d.load(path)


def test_load_drops_removed_routing_relax_with_a_warning(tmp_path, monkeypatch):
    """A model saved with routing_relax (removed 2026-11-04) still loads: the
    key is dropped with a warning and the stored outputs are kept as saved."""
    monkeypatch.setattr(siim2d, "_unpack_outputs", lambda self: None)
    payload = _valid_payload()
    payload["_user_params"] = {"routing_relax": 0.5, "progress_bar": False}
    path = tmp_path / "old.pkl"
    _dump(path, payload)
    with pytest.warns(RuntimeWarning, match="routing_relax"):
        loaded = siim2d.load(path)
    assert loaded._user_params == {"progress_bar": False}
    assert loaded.ds_out.identical(payload["ds_out"])


@pytest.mark.parametrize("removed", [
    {"routing_relax": 0.5},
    {"trunk_surface": True, "trunk_dip_k": 0.8},
    {"toe_slope_correction_2d": True},
    {"footprint_from_H": True},
    {"footprint_width_factor": 3.2},
])
def test_a_run_made_with_a_removed_option_does_not_run_again(tmp_path, monkeypatch, removed):
    """A saved run with a removed option switched on loads its outputs with a
    warning, refuses to run (it would be another model), and keeps the option
    when saved again, so the copy refuses too."""
    monkeypatch.setattr(siim2d, "_unpack_outputs", lambda self: None)
    payload = _valid_payload()
    payload["_user_params"] = removed
    _dump(tmp_path / "old.pkl", payload)
    name = next(iter(removed))
    with pytest.warns(RuntimeWarning, match=name):
        loaded = siim2d.load(tmp_path / "old.pkl")
    with pytest.raises(RuntimeError, match=f"was run with {name}"):
        loaded.run()
    with pytest.warns(RuntimeWarning, match=name):
        again = siim2d.load(loaded.save(tmp_path / "again"))
    with pytest.raises(RuntimeError, match=f"was run with {name}"):
        again.run()


def test_a_removed_option_left_off_loads_as_an_ordinary_run(tmp_path, monkeypatch):
    """Removed options at the setting that changed nothing are dropped quietly."""
    monkeypatch.setattr(siim2d, "_unpack_outputs", lambda self: None)
    monkeypatch.setattr(siim2d, "_run_inhouse", lambda self, hooks: None)
    payload = _valid_payload()
    payload["_user_params"] = {"routing_relax": 0.0, "router_backend": "inhouse_d8",
                               "numerics_backend": "inhouse", "progress_bar": False,
                               "trunk_surface": False, "trunk_dip_k": 0.6,
                               "toe_slope_correction_2d": False,
                               "footprint_from_H": False, "footprint_width_factor": 1.0}
    _dump(tmp_path / "old.pkl", payload)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        loaded = siim2d.load(tmp_path / "old.pkl")
    assert loaded._user_params == {"progress_bar": False}
    loaded.run()


@pytest.mark.parametrize("version, params, on", [
    ("0.10.1", {}, True),                                     # mode C is the default
    ("0.9.10", {"mode": "B", "carve_width": True}, True),
    ("0.10.1", {"mode": "B"}, False),
    ("0.10.1", {"mode": "D"}, False),
    ("0.10.1", {"trunk_surface": False}, False),
    ("0.11.0", {}, False),
])
def test_an_old_mode_c_run_had_the_trunk_surface_by_default(version, params, on):
    """Before 0.11.0 mode C ran trunk_surface unless told otherwise, so such a
    run saved without the key was still made with it."""
    assert siim2d_module._removed_options_on(params, version) == ({"trunk_surface": True} if on else {})


@pytest.mark.parametrize("extra", [dict(mode='A'), dict(mode='B', save_closure_pair=True, flexure=True,
                                                        track_sediment='both'),
                                   dict(mode='D', nx=19, ny=19, P=np.full((19, 19), 2.0))])
def test_netcdf_of_a_run_describes_itself(tmp_path, extra):
    """Every variable names its unit and the attribute it becomes, and the file
    carries the mode, the version and the parameters."""
    m = siim2d({**dict(nx=9, ny=9, T=4e3, nt=5, nt_out=2, seed=1, progress_bar=False), **extra})
    m.run()
    m.ds_out.to_netcdf(tmp_path / 'run.nc')
    with xr.open_dataset(tmp_path / 'run.nc') as ds:
        assert ds.attrs['siim_mode'] == extra['mode'] and ds.attrs['siim_version'] == __version__
        params = json.loads(ds.attrs['siim_parameters'])
        assert params['seed'] == 1 and params['ce'] == constants.CE
        if extra['mode'] == 'D':
            assert np.array_equal(params['P'], extra['P'])
        # gate: the first version failed on correct output: an edge that is no outlet is NaN,
        # and the side labels have no attribute of their own
        for name, var in ds.variables.items():
            assert var.attrs['long_name'] and (var.attrs.get('units') or name == 'side'), name
            attr = var.attrs.get('siim_name')
            if attr is None:
                assert name in ('x', 'y', 'side', 'uplift__uplift')
            else:
                assert np.array_equal(getattr(m, attr), var.values, equal_nan=True), name
