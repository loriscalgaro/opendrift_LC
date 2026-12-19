from datetime import datetime, timedelta
import pytest
import numpy as np
import pandas as pd
import xarray as xr
from opendrift.models.basemodel.environment import Environment
from opendrift.models.oceandrift import OceanDrift
from opendrift.readers import reader_oscillating, reader_netCDF_CF_generic
from opendrift.config import Configurable


def test_add_readers(test_data_roms):
    c = Configurable()
    required_variables = {
        'x_sea_water_velocity': {
            'fallback': 0
        },
        'y_sea_water_velocity': {
            'fallback': 10
        },
    }
    env = Environment(required_variables, c._config)
    env.add_reader(test_data_roms)
    env.finalize()

    e, p, k = env.get_environment(
        ['x_sea_water_velocity', 'y_sea_water_velocity'],
        test_data_roms.start_time, [10], [50], [0], [])
    assert e[0][0] == 0
    assert e[0][1] == 10

def test_previous():
    o = OceanDrift()  # With coastline_action = none
    o.set_config('general:coastline_action', 'none')
    o.set_config('drift:vertical_advection', False)
    o.set_config('environment:constant:land_binary_mask', 0)
    o.set_config('environment:constant:x_sea_water_velocity', 1)
    o.seed_elements(lon=3, lat=60, time=datetime.now())
    o.run(steps=1)
    assert o.elements.lon == pytest.approx(3.0645, .001)
    assert o.elements_previous is None
    assert o.environment_previous is None

    o = OceanDrift()  # With coastline_action = previous
    o.set_config('general:coastline_action', 'previous')
    o.set_config('drift:vertical_advection', False)
    o.set_config('environment:constant:land_binary_mask', 0)
    o.set_config('environment:constant:x_sea_water_velocity', 1)
    o.seed_elements(lon=3, lat=60, time=datetime.now())
    o.run(steps=1)
    assert o.elements.lon == pytest.approx(3.0645, .001)
    assert o.elements_previous.lon == pytest.approx(3.0, .001)
    assert o.elements_previous is not None
    assert o.environment_previous is None
 
    o = OceanDrift()  # For newly seeded, previous shall equal present
    o.seed_elements(lon=3, lat=60, time=[datetime.now(), datetime.now()+timedelta(hours=1)], number=10)
    o.run(steps=1, time_step=timedelta(minutes=30))
    assert len(o.environment.sea_surface_height) == 5
    assert len(o.environment_previous.sea_surface_height) == 5
    assert len(o._environment_previous.sea_surface_height) == 10
    assert o.environment_previous.sea_surface_height[0] == 0
    assert np.isnan(o._environment_previous.sea_surface_height[-1])

    o = OceanDrift()  # Check gradient
    time = datetime.now()
    reader_tidal = reader_oscillating.Reader('sea_surface_height', amplitude=1,
                                             period=timedelta(hours=6), phase=0, zero_time=time)
    o.add_reader(reader_tidal)
    o.seed_elements(lon=3, lat=60, time=[time, time+timedelta(hours=1)], number=10)
    o.run(steps=2, time_step=timedelta(minutes=30))
    assert len(o.environment.sea_surface_height) == 9
    assert len(o.environment_previous.sea_surface_height) == 9
    assert len(o._environment_previous.sea_surface_height) == 10
    assert o.environment.sea_surface_height[0] == pytest.approx(0.2588, 3)
    assert o.environment_previous.sea_surface_height[0] == 0
    assert np.isnan(o._environment_previous.sea_surface_height[-1])
    assert not np.isnan(o._environment_previous.sea_surface_height[-2])


def test_skip_env_variable():
    o = OceanDrift()
    o.set_config('drift:vertical_mixing', True)  # Diffusivity shall be included
    o.set_config('environment:constant:land_binary_mask', 0)
    o.seed_elements(lon=3, lat=60, time=datetime.now())
    o.run(steps=1)
    assert 'ocean_vertical_diffusivity' in o.required_variables

    o = OceanDrift()
    o.set_config('drift:vertical_mixing', False)  # Diffusivity shall be skipped
    o.set_config('environment:constant:land_binary_mask', 0)
    o.seed_elements(lon=3, lat=60, time=datetime.now())
    o.run(steps=1)
    assert 'ocean_vertical_diffusivity' not in o.required_variables


def test_lcc_at_high_latitudes(test_data_fake_ig):
    """
    Test that data with lcc projection such as the DMI HARMONIE/IG model
    is not discarded at high latitutes within actual coverage. 
    """
    from opendrift.config import CONFIG_LEVEL_ADVANCED
    c = Configurable()
    c._add_config(
        {'drift:wind_uncertainty': 
            {
                'type': 'float',
                'default': 0,
                'min': 0,
                'max': 5,
                'units': 'm/s',
                'description':
                'Add gaussian perturbation with this standard deviation to wind components at each time step.',
                'level': CONFIG_LEVEL_ADVANCED
            }
        }
    )
    required_variables = {
        'x_wind': {
            'fallback': None
        },
        'y_wind': {
            'fallback': None
        },
    }
    env = Environment(required_variables, c._config)
    env.add_reader(test_data_fake_ig)
    env.finalize(simulation_extent=(-10.0, 81.0, -9.0, 82.0))
    e, p, k = env.get_environment(
        variables=['x_wind', 'y_wind'],
        time=test_data_fake_ig.start_time, lon=np.array([-9.5]), lat=np.array([81.5]), z=np.array([0]))
    assert np.isclose(e.tolist(), [1.33, 0.48], rtol=0.1).all()
    assert not env.discarded_readers

def test_profiles_from_later_reader_group():
    # Two readers, so two variable groups: temperature profiles come first,
    # diffusivity profiles (= depth/1000) only from the second group
    depth = np.array([0., 5, 10, 20, 30, 50, 75, 100])

    def reader(var, values):
        data = np.broadcast_to(values[None, :, None, None], (2, len(depth), 3, 4)).copy()
        coords = {'time': pd.date_range('2023-01-01', periods=2, freq='1D'),
                  'depth': ('depth', depth, {'standard_name': 'depth', 'positive': 'down'}),
                  'lat': ('lat', [59., 60, 61], {'standard_name': 'latitude'}),
                  'lon': ('lon', [0., 1, 2, 3], {'standard_name': 'longitude'})}
        return reader_netCDF_CF_generic.Reader(xr.Dataset(
            {var: (('time', 'depth', 'lat', 'lon'), data, {'standard_name': var})}, coords=coords))

    c = Configurable()
    required_variables = {'sea_water_temperature': {'fallback': 10, 'profiles': True},
                          'ocean_vertical_diffusivity': {'fallback': 0.02, 'profiles': True}}
    env = Environment(required_variables, c._config)
    env.add_reader(reader('sea_water_temperature', 10 - depth / 10))
    env.add_reader(reader('ocean_vertical_diffusivity', depth / 1000))
    env.finalize()
    profiles = None
    for i in range(2):  # identical calls must give identical profiles
        e, p, k = env.get_environment(
            variables=list(required_variables), time=env.readers[list(env.readers)[0]].start_time,
            lon=np.array([1., 2.]), lat=np.array([60., 60.]), z=np.array([-5., -5.]),
            profiles=list(required_variables), profiles_depth=50)
        kz = p['ocean_vertical_diffusivity']
        np.testing.assert_allclose(kz, np.tile(-p['z'][:, None] / 1000, (1, 2)), atol=1e-6)
        if profiles is not None:
            np.testing.assert_array_equal(kz, profiles)
        profiles = kz.copy()


@pytest.mark.parametrize('per_id', [False, True])
@pytest.mark.parametrize('with_lazy', [False, True])
def test_empty_environment_lookup_preserves_readers_and_provenance(per_id, with_lazy, monkeypatch):
    from opendrift.readers.reader_constant import Reader
    from opendrift.readers.reader_lazy import Reader as LazyReader

    t0 = datetime(2023, 1, 1)
    required = {'sea_water_temperature': {'fallback': 10, 'profiles': True},
                'sea_water_salinity': {'fallback': 34}}
    c = Configurable()
    env = Environment(required, c._config)
    env.set_config('readers:max_number_of_fails', 0)
    values = {'sea_water_salinity': [31., 32.] if per_id else 31.}
    if per_id:
        values['element_ID'] = [4, 8]
    reader = Reader(values)
    env.add_reader(reader)
    env.finalize()
    args = dict(variables=list(required), profiles=['sea_water_temperature'],
                profiles_depth=20.)
    def query(time, ids):
        return env.get_environment(time=time, lon=np.full(len(ids), 4.),
                                   lat=np.full(len(ids), 60.), z=np.full(len(ids), -1.),
                                   element_ID=np.array(ids, dtype=int), **args)

    expected = [31., 32.] if per_id else [31., 31.]
    before, _, missing = query(t0, [4, 8])
    np.testing.assert_array_equal(before.sea_water_salinity, expected)
    assert not np.any(missing)
    # The unneeded lazy source must not be opened on an empty query.
    if with_lazy:
        lazy = LazyReader('unused-empty-lookup.nc')
        env.add_reader(lazy)
    def unexpected(*args, **kwargs):
        pytest.fail('A reader was accessed for an empty position query')
    original = reader.get_variables_interpolated
    monkeypatch.setattr(reader, 'get_variables_interpolated', unexpected)
    if with_lazy:
        monkeypatch.setattr(lazy, 'initialise', unexpected)
    time = t0 + timedelta(hours=1)
    result, profiles, missing = query(time, [])
    assert isinstance(result, np.recarray)
    assert result.dtype.names == tuple(required)
    assert result.shape == missing.shape == (0,)
    assert missing.dtype == bool
    assert profiles['sea_water_temperature'].shape == (2, 0)
    np.testing.assert_array_equal(profiles['z'], [0., -20.])
    assert env.last_environment_provenance_time == time
    for var in required:
        assert env.last_environment_provenance[var].shape == (0,)
        assert env.last_environment_provenance[var].dtype == np.uint8
    assert env.last_environment_profile_provenance['sea_water_temperature'].shape == (2, 0)
    assert env.last_environment_provenance_sources['sea_water_salinity'] == (reader.name,)
    assert env.last_environment_source_available['sea_water_salinity']
    assert not env.last_environment_source_available['sea_water_temperature']
    assert reader.number_of_fails == 0
    if with_lazy:
        assert not lazy.initialised
    assert not env.discarded_readers
    assert env.timers['main loop:readers'] is None

    # Nonempty requests still reach the selected reader, and genuine failures
    # still apply the existing failure/discard policy.
    if with_lazy:
        env.discard_reader(lazy, 'test cleanup')
    monkeypatch.setattr(reader, 'get_variables_interpolated', original)
    after, _, _ = query(time, [4, 8])
    np.testing.assert_array_equal(after.sea_water_salinity, expected)
    def failed(*args, **kwargs):
        raise RuntimeError('controlled nonempty reader failure')
    monkeypatch.setattr(reader, 'get_variables_interpolated', failed)
    fallback, _, _ = query(time, [4, 8])
    np.testing.assert_array_equal(fallback.sea_water_salinity, [34., 34.])
    assert reader.number_of_fails == 1
    assert reader.name in env.discarded_readers


def test_empty_environment_with_parameterised_stokes():
    o = OceanDrift(loglevel=50)
    o.set_config('general:use_auto_landmask', False)
    o.set_config('environment:constant:land_binary_mask', 0)
    o.set_config('drift:use_tabularised_stokes_drift', True)
    o.env.finalize()
    variables = ['x_wind', 'y_wind', 'sea_surface_wave_significant_height',
                 'sea_surface_wave_stokes_drift_x_velocity',
                 'sea_surface_wave_stokes_drift_y_velocity']
    result, profiles, missing = o.env.get_environment(
        variables, datetime(2023, 1, 1), np.array([]), np.array([]), np.array([]))
    assert result.shape == missing.shape == (0,)
    assert result.dtype.names == tuple(variables)
    assert profiles is None


@pytest.mark.parametrize('future_release', [False, True])
def test_native_empty_population_reader_lifecycle(future_release, caplog):
    from opendrift.readers.reader_constant import Reader

    t0 = datetime(2023, 1, 1)
    class RetiringOceanDrift(OceanDrift):
        def update(self):
            super().update()
            if self.time == t0 + timedelta(hours=2):
                self.deactivate_elements(self.elements.ID == 0, reason='retired')
                self.remove_deactivated_elements()

    o = RetiringOceanDrift(loglevel=10, seed=0)
    o.set_config('general:use_auto_landmask', False)
    o.set_config('environment:constant:land_binary_mask', 0)
    o.set_config('readers:max_number_of_fails', 0)
    o.set_config('drift:vertical_mixing', False)
    o.set_config('drift:vertical_advection', False)
    reader = Reader({'x_sea_water_velocity': 0., 'y_sea_water_velocity': 0.})
    o.add_reader(reader)
    o.seed_elements(lon=4., lat=60., number=1, time=t0)
    if future_release:
        o.seed_elements(lon=5., lat=60., number=1, time=t0 + timedelta(hours=5))
    o.run(steps=6, time_step=3600, time_step_output=3600)
    assert reader.number_of_fails == 0
    assert not o.env.discarded_readers
    assert 'arrays used as indices must be of integer' not in caplog.text
    assert 'zero-size array to reduction operation' not in caplog.text
    np.testing.assert_array_equal(o.elements_deactivated.ID, [0])
    assert o.status_categories[int(o.elements_deactivated.status[0])] == 'retired'
    if future_release:
        assert o.time == t0 + timedelta(hours=6)
        np.testing.assert_array_equal(o.elements.ID, [1])
        np.testing.assert_allclose(o.elements.lon, [5.])
    else:
        assert o.num_elements_active() == o.num_elements_scheduled() == 0
        assert o.time == t0 + timedelta(hours=3)
        assert 'population_exhausted:' in caplog.text
        assert o.result.attrs['termination_reason'] == 'population_exhausted'
        assert o.result.attrs['requested_end_time'] == str(
            t0 + timedelta(hours=6)
        )
        assert any(
            record.levelname == 'WARNING'
            and 'population_exhausted:' in record.getMessage()
            for record in caplog.records
        )
        np.testing.assert_array_equal(
            o.result.time.values,
            np.array(
                [t0 + timedelta(hours=h) for h in range(4)],
                dtype='datetime64[ns]'
            )
        )
