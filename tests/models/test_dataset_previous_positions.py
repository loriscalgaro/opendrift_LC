"""Dataset seeding cardinality and previous-position history."""
from datetime import datetime, timedelta

import numpy as np
import pytest
import xarray as xr

from opendrift.models.oceandrift import OceanDrift
from opendrift.readers import reader_constant


T0 = datetime(2023, 1, 1)


def _dataset(lon=(4., 5.), ages=(7200., 7200.), previous=True):
    lon = np.asarray(lon)
    dims = ('trajectory', 'time')
    ds = xr.Dataset({
        'lon': (dims, lon[:, None]),
        'lat': (dims, np.full((len(lon), 1), 60.)),
        'age_seconds': (dims, np.asarray(ages)[:, None]),
        'z': (dims, np.full((len(lon), 1), -1.)),
    }, coords={'trajectory': np.arange(len(lon)) + 100,
               'time': [np.datetime64(T0)]}, attrs={'opendrift_class': 'OceanDrift'})
    if previous:
        ds['prev_lon'] = ds.lon - .25
        ds['prev_lat'] = ds.lat + .01
    return ds


def _model(reader=None):
    o = OceanDrift(loglevel=50, seed=3)
    o.set_config('seed:number', 17)
    o.set_config('seed:ocean_only', False)
    o.set_config('general:use_auto_landmask', False)
    o.set_config('general:coastline_action', 'previous')
    o.set_config('drift:vertical_mixing', False)
    if reader is None:
        reader = reader_constant.Reader({'x_sea_water_velocity': 0.,
                                         'y_sea_water_velocity': 0.,
                                         'land_binary_mask': 0.,
                                         'sea_floor_depth_below_sea_level': 100.})
    o.add_reader(reader)
    return o


@pytest.mark.parametrize('keep_properties', [True, False])
@pytest.mark.parametrize('from_file', [True, False])
def test_single_initiated_trajectory(keep_properties, from_file, tmp_path):
    ds = _dataset(ages=(-1., 7200.))
    o = _model()
    if from_file:
        path = tmp_path / 'trajectory.nc'
        ds.to_netcdf(path)
        o.seed_from_file(str(path), keep_properties=keep_properties)
    else:
        o.seed_from_dataset(ds, keep_properties=keep_properties)
    assert o.num_elements_scheduled() == 1
    np.testing.assert_array_equal(o.elements_scheduled.lon, [5.])
    np.testing.assert_array_equal(o.elements_scheduled.age_seconds,
                                  7200. if keep_properties else 0.)
    ids, plon, plat = o._seed_previous
    np.testing.assert_array_equal(ids, [0])
    np.testing.assert_array_equal(plon, [4.75])
    np.testing.assert_allclose(plat, [60.01])


@pytest.mark.parametrize('kwargs', [{'number': 4}, {'number_per_point': 2}])
def test_position_only_replication_preserves_count_and_order(kwargs):
    o = _model()
    o.seed_from_dataset(_dataset(), keep_properties=False, **kwargs)
    np.testing.assert_array_equal(o.elements_scheduled.lon, [4., 4., 5., 5.])
    np.testing.assert_array_equal(o._seed_previous[0], [0, 1, 2, 3])
    np.testing.assert_array_equal(o._seed_previous[1], [3.75, 3.75, 4.75, 4.75])


def test_separate_dataset_calls_and_staggered_release(monkeypatch):
    o = _model()
    o.seed_elements(lon=3., lat=60., number=1, time=T0)
    o.seed_from_dataset(_dataset(), time=T0 + timedelta(hours=2))
    o.seed_from_dataset(_dataset(lon=(6., 7.), ages=(-1., 7200.)),
                        time=T0 + timedelta(hours=1))
    release = o.release_elements
    seen = {}

    def record():
        release()
        for pid in o.newly_seeded_IDs if o.newly_seeded_IDs is not None else ():
            seen[int(pid)] = (o.time, float(o._elements_previous.lon[pid]),
                              float(o._elements_previous.lat[pid]))

    monkeypatch.setattr(o, 'release_elements', record)
    o.run(steps=3, time_step=3600, time_step_output=3600)
    assert o.steps_calculation == 3
    assert o._seed_previous is None
    assert [seen[i][0] for i in range(4)] == [T0, T0 + timedelta(hours=2),
                                             T0 + timedelta(hours=2), T0 + timedelta(hours=1)]
    np.testing.assert_allclose([seen[i][1] for i in range(4)], [3., 3.75, 4.75, 6.75])
    np.testing.assert_allclose([seen[i][2] for i in range(4)], [60., 60.01, 60.01, 60.01], atol=1e-5, rtol=0)


def test_no_previous_fields_uses_seed_position(monkeypatch):
    o = _model()
    o.seed_from_dataset(_dataset(previous=False))
    assert o._seed_previous is None
    release = o.release_elements
    seen = []

    def record():
        release()
        seen.extend(o._elements_previous.lon[o.newly_seeded_IDs].values)

    monkeypatch.setattr(o, 'release_elements', record)
    o.run(steps=1, time_step=3600)
    np.testing.assert_array_equal(seen, [4., 5.])


def test_invalid_previous_positions_fail_before_scheduling():
    ds = _dataset()
    ds.prev_lon.values[0, 0] = np.nan
    o = _model()
    with pytest.raises(ValueError, match='previous positions are invalid'):
        o.seed_from_dataset(ds)
    assert o.num_elements_scheduled() == 0


def test_first_coastline_interaction_uses_saved_water_position():
    class ShoreReader(reader_constant.Reader):
        def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
            env = super().get_variables(requestedVariables, time, x, y, z)
            if 'land_binary_mask' in requestedVariables:
                env['land_binary_mask'] = (x >= 4.).astype(float)
            return env

    reader = ShoreReader({'x_sea_water_velocity': 0., 'y_sea_water_velocity': 0.,
                          'land_binary_mask': 0., 'sea_floor_depth_below_sea_level': 100.})
    o = _model(reader)
    o.set_config('general:coastline_crossing_use_supplied_landmask', True)
    ds = _dataset(lon=(4.01,), ages=(7200.,))
    o.seed_from_dataset(ds)
    o.run(steps=1, time_step=3600)
    assert o.steps_calculation == 1
    assert o.num_elements_active() == 1
    assert 3.998 <= o.result.lon.values[0, 0] < 4.
