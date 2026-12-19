"""Seafloor release gaps retain IDs and inventory without inventing depth."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from opendrift.errors import MissingDataExhaustionError
from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.models.oceandrift import OceanDrift
from opendrift.readers.reader_constant import Reader

T0 = datetime(2023, 6, 1)
H = 'sea_floor_depth_below_sea_level'
ETA = 'sea_surface_height'


class Geometry(Reader):
    def __init__(self, field, gap=True, by_time=False, value=None):
        super().__init__({field: (100. if field == H else 2.) if value is None else value})
        self.field, self.gap, self.by_time = field, gap, by_time
        self.name = f'{field}_{gap}_{by_time}'

    def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
        values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
        if self.field in values and self.gap:
            bad = np.asarray(x) > 4.5
            if self.by_time:
                bad &= time == T0 + timedelta(hours=1)
            values[self.field][bad] = np.nan
        return values


def model(cls, stretching, field):
    o = cls(loglevel=50, seed=3)
    for key, value in {'general:use_auto_landmask': False,
                       'general:coastline_action': 'none',
                       'seed:ocean_only': False,
                       'drift:vertical_mixing': False,
                       'drift:vertical_advection': False,
                       'drift:water_column_stretching': stretching}.items():
        o.set_config(key, value)
    if cls is ChemicalDrift:
        o.set_config('chemical:compound', 'Mercury')
        o.init_chemical_compound('Mercury')
        for key, value in {'chemical:dynamic_partitioning': False,
                           'chemical:transformations:volatilization': False,
                           'chemical:sediment:enable_deposition': False,
                           'chemical:sediment:enable_resuspension': False,
                           'seed:LMM_fraction': 1, 'seed:particle_fraction': 0,
                           'drift:water_column_stretching': stretching}.items():
            o.set_config(key, value)
    for key, value in {H: 100., ETA: 2., 'x_sea_water_velocity': 0.,
                       'y_sea_water_velocity': 0., 'sea_water_temperature': 10.,
                       'sea_water_salinity': 35., 'spm': 5., 'land_binary_mask': 0.}.items():
        if key != field and key in o.required_variables:
            o.set_config('environment:constant:' + key, value)
    return o


@pytest.mark.parametrize('cls,stretching,field', [
    (ChemicalDrift, True, H), (ChemicalDrift, True, ETA),
    (ChemicalDrift, False, H), (ChemicalDrift, False, ETA),
    (OceanDrift, True, H), (OceanDrift, True, ETA)])
@pytest.mark.parametrize('recovery', ['missing', 'fallback', 'secondary'])
def test_local_release_gap(cls, stretching, field, recovery):
    o = model(cls, stretching, field)
    fallback = (100. if field == H else 2.) if recovery == 'fallback' else None
    o.set_config('environment:fallback:' + field, fallback)
    o.add_reader(Geometry(field))
    if recovery == 'secondary':
        o.add_reader(Geometry(field, gap=False))
    kw = {'mass': [1., 2., 4.]} if cls is ChemicalDrift else {}
    # Use distinct scheduled times: rejected particles have no trajectory before release.
    o.seed_elements(lon=[4., 5., 4.1], lat=[60.]*3, z='seafloor+1',
                    radius=0, time=[T0, T0+timedelta(hours=1), T0+timedelta(hours=2)], **kw)
    rejected = (recovery == 'missing' or (cls is ChemicalDrift and stretching and recovery == 'fallback'))
    # Static ChemicalDrift seeding does not depend on elevation, but normal
    # run-time hard-missing elevation remains a separate required-data policy.
    if cls is ChemicalDrift and not stretching and field == ETA:
        assert np.all(o.elements_scheduled.z == -99.)
        return
    np.testing.assert_array_equal(o.elements_scheduled.ID, [0, 1, 2])
    target = -101. if stretching else -99.
    np.testing.assert_allclose(o.elements_scheduled.z, [target, np.nan if rejected else target, target])
    if rejected:
        assert o.elements_scheduled.status[1] == o.status_categories.index('missing_data')
    o.run(steps=4, time_step=3600, time_step_output=3600, stop_on_error=True)
    assert o.time == o.expected_end_time
    np.testing.assert_array_equal(o.elements.ID, [0, 2] if rejected else [0, 1, 2])
    if rejected:
        np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
        np.testing.assert_array_equal(o.elements_deactivated.lon, [5.])
        assert np.isnan(o.elements_deactivated.z[0])
        assert o.elements_deactivated.age_seconds[0] == 0.
        assert o.elements_deactivated.moving[0] == 0
        assert np.isnan(o.result.status.sel(trajectory=1).isel(time=0))
        assert o.result.status.sel(trajectory=1).isel(time=1).item() == o.status_categories.index('missing_data')
        assert np.isnan(o.result.z.sel(trajectory=1).isel(time=1))
    if cls is ChemicalDrift:
        for pool in (o.elements, o.elements_deactivated):
            if len(pool):
                np.testing.assert_array_equal(pool.mass, 2.**np.asarray(pool.ID))
                np.testing.assert_array_equal(pool.specie, np.full(len(pool), o.num_lmm))
        if stretching:
            state = o._read_stranded_restart_sidecar(o.result, -1)
            assert state['initial'] == 7.
            assert state['fields']['mass'] == (2. if rejected else 0.)
            if rejected:
                assert state['records'][0]['id'] == 1


@pytest.mark.parametrize('cls,stretching', [(OceanDrift, False), (ChemicalDrift, True)])
def test_first_release_rejected_then_later_release(cls, stretching):
    o = model(cls, stretching, H)
    o.add_reader(Geometry(H))
    o.set_config('environment:fallback:' + H, None)
    kw = {'mass': [2., 4.]} if cls is ChemicalDrift else {}
    o.seed_elements(lon=[5., 4.], lat=[60.,60.], z='seafloor+1', radius=0,
                    time=[T0,T0+timedelta(hours=2)], **kw)
    o.run(steps=4, time_step=3600, time_step_output=3600, stop_on_error=True)
    assert o.time == o.expected_end_time
    np.testing.assert_array_equal(o.elements.ID, [1])
    np.testing.assert_array_equal(o.elements_deactivated.ID, [0])
    assert o.result.status.sel(trajectory=0).isel(time=0).item() == o.status_categories.index('missing_data')
    assert np.isnan(o.result.status.sel(trajectory=1).isel(time=0))
    if cls is ChemicalDrift:
        assert o.elements_deactivated.mass[0] == 2.
        assert o.elements.mass[0] == 4.
        assert o._read_stranded_restart_sidecar(o.result, -1)['initial'] == 6.


@pytest.mark.parametrize('field', [H, ETA])
def test_staggered_geometry_uses_each_release_time(field):
    o = model(ChemicalDrift, True, field)
    o.set_config('environment:fallback:' + field, 0.)
    o.add_reader(Geometry(field, by_time=True))
    o.seed_elements(lon=[5.,5.,5.], lat=[60.]*3, time=[T0,T0+timedelta(hours=1),T0+timedelta(hours=2)],
                    z='seafloor+1', mass=[1.,2.,4.], radius=0)
    np.testing.assert_allclose(o.elements_scheduled.z, [-101.,np.nan,-101.])
    # The same position at a different release time is not rejected at seeding.
    np.testing.assert_array_equal(o.elements_scheduled.status == 0, [True,False,True])


@pytest.mark.parametrize('offset', ['seafloor+-1', 'seafloor+nan', 'seafloor+inf'])
def test_invalid_global_offset_remains_error(offset):
    o = model(ChemicalDrift, True, None)
    with pytest.raises(ValueError, match='Invalid.*offset'):
        o.seed_elements(lon=4., lat=60., number=1, time=T0, z=offset, mass=1.)
    assert o.num_elements_scheduled() == 0


def test_local_invalid_offset_is_not_missing():
    o = model(ChemicalDrift, True, H)
    class Shallow(Geometry):
        def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
            values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
            values[H][np.asarray(x)>4.5] = 1.
            return values
    o.add_reader(Shallow(H, gap=False))
    o.seed_elements(lon=[4.,5.],lat=[60.,60.],time=T0,z='seafloor+4',mass=[1.,2.],radius=0)
    np.testing.assert_allclose(o.elements_scheduled.z, [-98., np.nan])
    o.run(steps=2,time_step=3600,time_step_output=3600,stop_on_error=True)
    assert o.elements_deactivated.status[0] == o.status_categories.index('invalid_geometry')
    assert o.elements_deactivated.mass[0] == 2.


@pytest.mark.parametrize('field', [H, ETA])
@pytest.mark.parametrize('canonical', [False, True])
def test_same_time_mixed_sediment_release(field, canonical):
    o = model(ChemicalDrift, True, field)
    o.set_config('environment:fallback:' + field, None)
    o.add_reader(Geometry(field))
    o.init_species()
    o.init_transfer_rates()
    # The LMM particle is valid; the sediment-bound seed has no physical depth.
    # Its species and inventory must survive, without entering bed processes.
    o.seed_elements(lon=[4.,5.], lat=[60.,60.], time=T0, z='seafloor',
                    specie=[o.num_lmm,o.num_srev], mass=[1.,2.], radius=0)
    np.testing.assert_allclose(o.elements_scheduled.z, [-102.,np.nan])
    o.run(steps=2,time_step=3600,time_step_output=3600,stop_on_error=True,
          intermediate_simulation=canonical, canonical_final_checkpoint=canonical)
    assert o.time == o.expected_end_time
    np.testing.assert_array_equal(o.elements.ID, [0])
    np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
    assert o.elements_deactivated.specie[0] == o.num_srev
    assert o.elements_deactivated.mass[0] == 2.
    assert o.elements_deactivated.age_seconds[0] == 0.
    assert np.isnan(o.elements_deactivated.z[0])
    assert o.result.mass.sel(trajectory=1).isel(time=0).item() == 2.
    assert o.result.status.sel(trajectory=1).isel(time=0).item() == o.status_categories.index('missing_data')
    state = o._read_stranded_restart_sidecar(o.result,-1)
    assert state['initial'] == 3.
    assert state['fields']['mass'] == 2.
    assert state['records'][0]['specie'] == o.num_srev
    assert state['records'][0]['id'] == 1
    if canonical:
        assert o.result.attrs['checkpoint_mass_schema_version']
        np.testing.assert_array_equal(o.result.checkpoint_exact_lon64.notnull(), [True,False])


def test_future_release_lookup_preserves_earlier_reader():
    o = model(ChemicalDrift, True, ETA)
    o.set_config('environment:fallback:' + ETA, 0.)
    early = Geometry(ETA, gap=False)
    early.always_valid = False
    early.start_time = T0
    early.end_time = T0 + timedelta(hours=1)
    o.add_reader(early)
    late = Geometry(ETA, gap=False, value=3.)
    late.name = 'late_elevation'
    late.always_valid = False
    late.start_time = T0 + timedelta(hours=2)
    late.end_time = T0 + timedelta(hours=5)
    o.add_reader(late)
    o.seed_elements(lon=[4.,4.], lat=[60.,60.], time=[T0,T0+timedelta(hours=2)],
                    z='seafloor+1', radius=0,mass=[1.,2.])
    np.testing.assert_allclose(o.elements_scheduled.z, [-101.,-102.])
    assert early.name in o.env.readers
    assert early.name not in o.env.discarded_readers
    o.run(steps=3,time_step=3600,time_step_output=3600,stop_on_error=True)
    assert o.time == o.expected_end_time
    assert o.result.status.sel(trajectory=0).isel(time=0).item() == 0.
    assert early.name in o.env.discarded_readers  # ordinary runtime expiry
    assert o.result.status.sel(trajectory=1).isel(time=2).item() == 0.


def test_seafloor_geometry_reader_uses_scheduled_ids():
    o = model(OceanDrift, False, H)
    o.set_config('environment:fallback:' + H, None)
    o.add_reader(Reader({H: [100.,np.nan,200.], 'element_ID': [0,1,2]}))
    o.seed_elements(lon=4.,lat=60.,time=T0,z='seafloor+1',number=1,radius=0)
    o.seed_elements(lon=[4.,4.],lat=[60.,60.],time=T0,z='seafloor+1',radius=0)
    np.testing.assert_allclose(o.elements_scheduled.z, [-99.,np.nan,-199.])
    o.run(steps=2,time_step=3600,time_step_output=3600,stop_on_error=True)
    np.testing.assert_array_equal(o.elements.ID,[0,2])
    np.testing.assert_array_equal(o.elements_deactivated.ID,[1])


def test_global_geometry_source_missing_still_configuration_error():
    o = model(ChemicalDrift, True, H)
    o.set_config('environment:fallback:' + H, 10000.)
    with pytest.raises(ValueError,match='bathymetry source'):
        o.seed_elements(lon=4.,lat=60.,time=T0,z='seafloor',number=1,mass=1.)


def test_release_terminal_record_survives_buffered_export(tmp_path):
    o = model(ChemicalDrift, True, H)
    o.set_config('environment:fallback:' + H, None)
    o.add_reader(Geometry(H))
    o.seed_elements(lon=[4.,5.],lat=[60.,60.],time=[T0,T0+timedelta(hours=1)],
                    z='seafloor+1',mass=[1.,2.],radius=0)
    o.run(steps=4,time_step=3600,time_step_output=7200,stop_on_error=True,
          outfile=str(tmp_path/'result.nc'),export_buffer_length=2)
    assert o.time == o.expected_end_time
    assert o.result.status.sel(trajectory=1).isel(time=1).item() == o.status_categories.index('missing_data')
    assert np.isnan(o.result.status.sel(trajectory=1).isel(time=0))
    assert np.isnan(o.result.z.sel(trajectory=1).isel(time=1))
    assert o.result.mass.sel(trajectory=1).isel(time=1).item() == 2.
    assert o.elements_deactivated.mass[0] == 2.


def test_rejected_seafloor_seed_does_not_move_to_ocean():
    o = model(OceanDrift, False, H)
    o.set_config('seed:ocean_only', True)
    o.set_config('environment:fallback:' + H, None)
    o.add_reader(Geometry(H))
    o.seed_elements(lon=[4.,5.],lat=[60.,60.],time=T0,z='seafloor',radius=0)
    # Exercise the native adjustment, with a spy to prove no rejected
    # coordinate is sent to its landmask reader.
    original = o.closest_ocean_points
    def ocean_points(lon,lat):
        np.testing.assert_array_equal(lon,[4.])
        return original(lon,lat)
    o.closest_ocean_points = ocean_points
    o.run(steps=2,time_step=3600,time_step_output=3600,stop_on_error=True)
    assert o.elements_deactivated.lon[0] == 5.
    assert o.elements_deactivated.lat[0] == 60.


def test_missing_first_cohort_does_not_change_other_seeded_mass_or_time():
    o = model(ChemicalDrift,True,H)
    o.set_config('environment:fallback:' + H,None)
    o.add_reader(Geometry(H))
    o.seed_elements(lon=5.,lat=60.,number=1,time=T0,z='seafloor',mass=2.,radius=0)
    o.seed_elements(lon=4.,lat=60.,number=1,time=T0+timedelta(hours=2),z=-20.,mass=4.,radius=0)
    o.run(steps=4,time_step=3600,time_step_output=3600,stop_on_error=True,
          canonical_final_checkpoint=True,intermediate_simulation=True)
    assert o.time == o.expected_end_time
    assert o.elements_deactivated.mass[0] == 2.
    assert o.elements.mass[0] == 4.
    assert o.result.status.sel(trajectory=1).isel(time=2).item() == 0.
    assert o.result.z.sel(trajectory=1).isel(time=2).item() == -20.
    assert o._read_stranded_restart_sidecar(o.result,-1)['initial'] == 6.


def test_missing_depth_never_reaches_environment_lookup():
    o = model(ChemicalDrift, True, H)
    o.set_config('environment:fallback:' + H, None)
    o.add_reader(Geometry(H))
    o.seed_elements(lon=[4.,5.],lat=[60.,60.],time=T0,z='seafloor',mass=[1.,2.],radius=0)
    get_environment = o.env.get_environment
    calls = []
    def checked(variables,time,lon,lat,z,*args,**kwargs):
        calls.append(np.array(z))
        assert np.all(np.isfinite(z))
        assert not np.any(np.asarray(lon) == 5.)
        return get_environment(variables,time,lon,lat,z,*args,**kwargs)
    o.env.get_environment = checked
    o.run(steps=2,time_step=3600,time_step_output=3600,stop_on_error=True)
    assert len(calls) >= 2
    np.testing.assert_array_equal(o.elements_deactivated.ID,[1])


def test_all_seafloor_seeds_rejected_preserves_inventory_before_exhaustion():
    o = model(ChemicalDrift, True, H)
    o.set_config('environment:fallback:' + H, None)
    o.add_reader(Geometry(H))
    o.seed_elements(lon=[5.,6.],lat=[60.,60.],time=T0,z='seafloor',mass=[1.,2.],radius=0)
    with pytest.raises(MissingDataExhaustionError):
        o.run(steps=2,time_step=3600,time_step_output=3600,stop_on_error=True)
    assert o.time == T0
    assert o.result.attrs['termination_reason'] == 'missing_data_exhaustion'
    assert not o.num_elements_active() and not o.num_elements_scheduled()
    np.testing.assert_array_equal(o.elements_deactivated.ID,[0,1])
    np.testing.assert_array_equal(o.elements_deactivated.mass,[1.,2.])
    np.testing.assert_array_equal(o.result.status.isel(time=0),[o.status_categories.index('missing_data')]*2)


def test_backward_release_uses_native_terminal_output_slot():
    o = model(OceanDrift,False,H)
    o.set_config('environment:fallback:' + H,None)
    o.add_reader(Geometry(H))
    o.seed_elements(lon=[4.,5.,4.],lat=[60.]*3,time=[T0,T0+timedelta(hours=1),T0+timedelta(hours=2)],
                    z='seafloor',radius=0)
    o.run(steps=4,time_step=-3600,time_step_output=7200,stop_on_error=True)
    assert np.isnan(o.result.status.sel(trajectory=1).isel(time=0))
    assert o.result.status.sel(trajectory=1).isel(time=1).item() == o.status_categories.index('missing_data')
    assert np.isnan(o.result.z.sel(trajectory=1).isel(time=1))


def test_optional_elevation_does_not_open_unneeded_lazy_reader():
    from opendrift.readers.reader_lazy import Reader as LazyReader
    o = model(OceanDrift, True, ETA)
    o.set_config('environment:fallback:' + ETA, 4.)
    lazy = LazyReader('unused-elevation-source.nc')
    o.add_reader(lazy)
    o.seed_elements(lon=4.,lat=60.,time=T0,z='seafloor+1',number=1,radius=0)
    assert o.elements_scheduled.z[0] == -99.
    assert not lazy.initialised
    assert lazy.name in o.env.readers


def test_lazy_bathymetry_source_keeps_optional_elevation_static(tmp_path):
    from opendrift.readers.reader_lazy import Reader as LazyReader
    import xarray as xr
    o = model(OceanDrift, True, H)
    o.set_config('environment:constant:' + ETA, None)
    o.set_config('environment:fallback:' + ETA, 4.)
    ds = xr.Dataset({'h': (('latitude','longitude'), np.full((3,3),100.),
                          {'standard_name':H,'units':'m','positive':'down'})},
                    coords={'latitude':('latitude',[59.,60.,61.],{'standard_name':'latitude','units':'degrees_north'}),
                            'longitude':('longitude',[3.,4.,5.],{'standard_name':'longitude','units':'degrees_east'})})
    f = tmp_path/'bathy.nc'; ds.to_netcdf(f)
    lazy = LazyReader(str(f)); o.add_reader(lazy)
    o.seed_elements(lon=4.,lat=60.,time=T0,z='seafloor+1',number=1,radius=0)
    assert lazy.initialised
    assert o.elements_scheduled.z[0] == -99.
