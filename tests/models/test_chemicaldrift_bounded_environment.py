"""Bounded forcing: source priority, units, profile recovery and rate inputs."""
from datetime import datetime
import numpy as np
import pytest
from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.readers.reader_constant import Reader

T = 'sea_water_temperature'
S = 'sea_water_salinity'
P = 'sea_water_ph_reported_on_total_scale'
X = 'x_sea_water_velocity'
Y = 'y_sea_water_velocity'
K = 'ocean_vertical_diffusivity'
NOW = datetime(2023, 6, 1)


class ProfileReader(Reader):
    """Deterministic per-ID scalar and depth-resolved reader responses."""
    def __init__(self, name, values, n, profiles=None, depths=(0., -5., -10.)):
        super().__init__({'element_ID': np.arange(n), **values})
        self.name = name
        self.calls = []
        self.profile_data = profiles or {}
        self.depths = np.asarray(depths)

    def get_variables_interpolated(self, variables, profiles=None, **kwargs):
        ids = np.asarray(self._element_ID, dtype=int).copy()
        self.calls.append(ids.tolist())
        env, _ = super().get_variables_interpolated(variables, profiles=profiles, **kwargs)
        p = None if profiles is None else {'z': self.depths}
        for v in profiles or []:
            if v in self.profile_data:
                p[v] = np.ma.asarray(self.profile_data[v])[:, ids]
            else:
                p[v] = np.ma.asarray(np.tile(env[v], (len(self.depths), 1)))
        return env, p


def manager(fields, readers, *, consumed=True, fallback=None):
    o = ChemicalDrift(loglevel=50, seed=0)
    o.set_config('general:use_auto_landmask', False)
    o.set_config('drift:vertical_mixing', consumed)
    o.set_config('vertical_mixing:TSprofiles', consumed)
    req = {v: dict(o.required_variables[v]) for v in fields}
    for name in req:
        prefix = o.ENVIRONMENT_DATA_QUALITY_POLICIES[name].get('ph_config_prefix')
        if prefix:
            req[name]['valid_range'] = (prefix+'_min', prefix+'_max')
    o.required_variables = req
    o.env.required_variables = req
    for v, value in (fallback or {}).items():
        o.set_config('environment:fallback:'+v, value)
    for r in readers:
        o.env.add_reader(r)
    o.env.finalize()
    return o


def sample(o, n, profiles=None):
    return o.env.get_environment(list(o.required_variables), NOW,
        np.full(n, 4.1), np.full(n, 60.1), np.full(n, -1.),
        profiles=profiles, profiles_depth=10., element_ID=np.arange(n))


def test_first_valid_bounded_source_preserves_unrelated_vector():
    n = 5
    a = ProfileReader('a', {T: [-2., 500., -9999., np.nan, 0.],
        S: [0., -1., 150., np.nan, 34.], P: [8., 4., 12., np.nan, 8.],
        X: [1., 2., 3., 4., 5.], Y: [2., 3., 4., 5., 6.]}, n)
    b = ProfileReader('b', {T: 12., S: 35., P: 8.5, X: 9., Y: 9.}, n)
    o = manager([T,S,P,X,Y], [a,b])
    e, _, missing = sample(o,n)
    np.testing.assert_array_equal(e[T], [-2.,12.,12.,12.,0.])
    np.testing.assert_array_equal(e[S], [0.,35.,35.,35.,34.])
    np.testing.assert_array_equal(e[P], [8.,8.5,8.5,8.5,8.])
    np.testing.assert_array_equal(e[X], [1.,2.,3.,4.,5.])
    np.testing.assert_array_equal(e[Y], [2.,3.,4.,5.,6.])
    assert b.calls == [[1,2,3]]
    assert not np.any(missing)
    assert not o.env.last_environment_invalid


def test_kelvin_source_and_celsius_fallback():
    a = ProfileReader('a', {T: [283.15,np.nan,285.15]}, 3,
        {T: [[283.15,np.nan,285.15],[284.15,10.,np.nan],[285.15,500.,-2.]]})
    o = manager([T],[a])
    e,p,m = sample(o,3,[T])
    np.testing.assert_allclose(e[T],[10.,10.,12.],atol=2e-5)
    np.testing.assert_allclose(p[T],[[10.,10.,12.],[11.,10.,10.],[12.,10.,-2.]],atol=2e-5)
    assert not m.any()
    assert o.env.last_environment_profile_provenance[T][2,1] == o.env.PROVENANCE_FALLBACK
    assert o.env.last_environment_invalid[T,True][2,1]


@pytest.mark.parametrize('consumed', [True,False])
@pytest.mark.parametrize('field', [T,S])
def test_profile_only_recovery(field,consumed):
    a=ProfileReader('a',{field:[10.,11.],X:[1.,2.],Y:[3.,4.]},2,
        {field:[[10.,11.],[np.nan,12.],[13.,14.]]})
    b=ProfileReader('b',{field:30.,X:9.,Y:9.},2,
        {field:[[12.,12.],[15.,15.],[25.,25.],[30.,30.]]},depths=(0.,-2.5,-7.5,-10.))
    o=manager([field,X,Y],[a,b],consumed=consumed)
    e,p,m=sample(o,2,[field])
    np.testing.assert_array_equal(e[field],[10.,11.])
    np.testing.assert_array_equal(e[X],[1.,2.])
    np.testing.assert_array_equal(p[field],[[10.,11.],[20. if consumed else o.get_config('environment:fallback:'+field),12.],[13.,14.]])
    assert b.calls == ([[0]] if consumed else [])
    assert not m.any()


@pytest.mark.parametrize('consumed',[True,False])
def test_missing_profile_without_fallback_stays_nan(consumed):
    a=ProfileReader('a',{T:[10.,11.]},2,{T:[[10.,11.],[np.nan,12.],[13.,14.]]})
    o=manager([T],[a],consumed=consumed,fallback={T:None})
    e,p,m=sample(o,2,[T])
    assert np.isnan(p[T][1,0])
    np.testing.assert_array_equal(m,[consumed,False])
    assert o.env.last_environment_profile_provenance[T][1,0] == o.env.PROVENANCE_HARD_MISSING


def test_ph_diagnostic_profile_no_extra_reader_query():
    a=ProfileReader('a',{P:[8.,8.]},2,{P:[[8.,8.],[np.nan,8.],[8.,8.]]})
    b=ProfileReader('b',{P:9.},2)
    o=manager([P],[a,b])
    e,p,m=sample(o,2,[P])
    assert p[P][1,0] == pytest.approx(o.get_config('environment:fallback:'+P))
    assert b.calls == []
    assert not m.any()


def test_invalid_rejected_masks_follow_particle_filter():
    a=ProfileReader('a',{T:[10.,500.,np.nan]},3,{T:[[10.,500.,np.nan],[10.,10.,10.],[10.,10.,10.]]})
    o=manager([T],[a])
    e,p,m=sample(o,3,[T])
    np.testing.assert_array_equal(o.env.last_environment_invalid[T,False],[False,True,False])
    o.env.filter_last_environment_provenance(np.array([False,True,True]))
    np.testing.assert_array_equal(o.env.last_environment_invalid[T,False],[True,False])
    np.testing.assert_array_equal(o.env.last_environment_invalid[T,True][0],[True,False])


@pytest.mark.parametrize('field,bad',[(T,500.),(S,150.),(P,12.)])
def test_invalid_config_fallback_fails(field,bad):
    o=manager([field],[],fallback={field:bad})
    with pytest.raises(ValueError,match='Invalid environmental fallback'):
        sample(o,2)


def test_ph_rejection_accounting_and_abort():
    a=ProfileReader('a',{P:[8.,12.,np.nan]},3,{P:[[8.,12.,np.nan],[8.,8.,8.],[8.,8.,8.]]})
    o=manager([P],[a])
    e,p,m=sample(o,3,[P])
    o.environment=e.view(np.recarray)
    o.environment_profiles=p
    o.num_elements_active=lambda:3
    o.time=NOW
    o._initialize_data_quality_report()
    o._data_quality_scan_step()
    rec=o.get_environment_data_quality_report()['variables'][P]
    assert rec['reader_invalid']==1
    assert rec['reader_missing']==1
    assert rec['fallback_used']==2
    assert rec['profile_reader_invalid']==1
    # Ordinary fallback is not reportable under the existing pH policy.
    o.set_config('chemical:environment:data_quality_abort_fraction',.5)
    o._data_quality_last_scan_key=None
    o._data_quality_scan_step()
    o.set_config('chemical:environment:data_quality_abort_fraction',.25)
    o._data_quality_last_scan_key=None
    with pytest.raises(RuntimeError,match='Data-quality abort'):
        o._data_quality_scan_step()


@pytest.mark.parametrize('save',[False,True])
@pytest.mark.parametrize('mixing',[False,True])
def test_native_bounded_forcing_matches_valid_reference(save,mixing):
    from tests.models.test_chemicaldrift_sediment_oxygen_gaps import T as TX, S as SX
    def run(bad):
        o=ChemicalDrift(loglevel=50,seed=0)
        settings={'general:use_auto_landmask':False,'chemical:transfer_setup':'organics',
            'chemical:species:Sediment_reversible':True,'chemical:dynamic_partitioning':False,
            TX+'degradation':True,TX+'degradation_mode':'SingleRateConstants',
            TX+'Biodegradation':True,TX+'Photodegradation':False,TX+'Hydrolysis':False,
            TX+'volatilization':False,TX+'k_DecayMax_water':.054,TX+'k_Anaerobic_water':.0162,
            TX+'sediment_aerobic_rate_mode':'DIRECT',TX+'k_DecayMax_sediment':.054,
            TX+'mass_checks':True,TX+'Save_single_degr_mass':save,
            'drift:vertical_mixing':mixing,'vertical_mixing:TSprofiles':mixing,
            'drift:vertical_advection':False,'drift:water_column_stretching':False,
            SX+'enable_deposition':False,SX+'enable_resuspension':False,SX+'include_wave_stress':False}
        for k,v in settings.items(): o.set_config(k,v)
        base={'land_binary_mask':0.,'sea_surface_height':0.,'x_wind':0.,'y_wind':0.,
              X:0.,Y:0.,'sea_floor_depth_below_sea_level':10.,'mass_concentration_of_oxygen_in_sea_water':8.,
              'pH_sediment':6.9,K:0.0001}
        o.add_reader(Reader(base))
        values={T:[-2.,500. if bad else 10.,12.], S:[0.,150. if bad else 34.,35.],
                P:[8.,12. if bad else 8.1,8.2]}
        o.add_reader(ProfileReader('bounded',values,3))
        o.init_species(); o.init_transfer_rates()
        o.seed_elements(lon=[4.1]*3,lat=[60.1]*3,z=[-1.]*3,number=3,
            specie=[o.num_lmm]*3,moving=[1]*3,radius=0.,mass=1.,time=NOW)
        o.run(steps=3,time_step=60,time_step_output=60)
        assert o.time==o.expected_end_time
        np.testing.assert_array_equal(o.elements.ID,[0,1,2])
        return o.elements
    a,b=run(True),run(False)
    for name in ('mass','mass_degraded','lon','lat','z'):
        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
    assert np.all(a.mass < 1.)


@pytest.mark.parametrize('units,primary,expected', [
    ('degree_Celsius', 283.15, 12.), ('K', 283.15, 10.),
    ('K', 10., 12.), ('degree_Celsius', -2., -2.)])
def test_cf_declared_temperature_units(units, primary, expected):
    import xarray as xr
    import pandas as pd
    from opendrift.readers.reader_netCDF_CF_generic import Reader as CFReader
    coords = {'time': pd.date_range(NOW, periods=2, freq='1D'),
              'depth': ('depth', [0.,5.,10.], {'standard_name':'depth','positive':'down'}),
              'lat': ('lat', [59.,60.,61.], {'standard_name':'latitude'}),
              'lon': ('lon', [3.,4.,5.], {'standard_name':'longitude'})}
    ds = xr.Dataset({T: (('time','depth','lat','lon'),
        np.full((2,3,3,3), primary), {'standard_name':T,'units':units})}, coords=coords)
    a = CFReader(ds, name='primary')
    b = ProfileReader('secondary', {T:12.}, 2)
    o = manager([T], [a,b])
    e,p,m = sample(o,2,[T])
    np.testing.assert_allclose(e[T],expected,atol=2e-5)
    np.testing.assert_allclose(p[T],expected,atol=2e-5)
    assert not m.any()
    assert b.calls == ([[0,1]] if expected == 12. else [])


@pytest.mark.parametrize('subset',[False,True])
def test_poststretch_ph_rejection_mask_alignment(subset, monkeypatch):
    from types import SimpleNamespace
    a = ProfileReader('ph', {P:[8.,12.,8.5]}, 3)
    o = manager([P],[a],consumed=False)
    o.set_config('drift:water_column_stretching', True)
    o.elements = SimpleNamespace(ID=np.arange(3),lon=np.full(3,4.1),
        lat=np.full(3,60.1),z=np.array([-1.,-2.,-1.]))
    o.num_elements_active = lambda:3
    o.time=NOW
    o.environment, o.environment_profiles, _ = sample(o,3)
    o._initialize_data_quality_report()
    # Reader outputs change only at the independently sampled depth.
    a._parameter_value_map[P] = np.array([8.,9.,8.5])
    monkeypatch.setattr(o,'_classify_doc_spm_reader',lambda *args:('3D','controlled'))
    kw={'partitioning_fields':[P], 'indices':np.array([1])} if subset else {}
    assert o._refresh_poststretch_native_scalar_environment(np.full(3,-1.),**kw) == 1
    np.testing.assert_allclose(o.environment[P],[8.,9.,8.5])
    np.testing.assert_array_equal(o.env.last_environment_invalid[P,False],[False]*3)
    # The next independent invalid sample uses the existing pH fallback.
    a._parameter_value_map[P] = np.array([8.,12.,8.5])
    assert o._refresh_poststretch_native_scalar_environment(np.full(3,-1.),**kw) == 1
    np.testing.assert_allclose(o.environment[P],[8.,8.1,8.5])
    np.testing.assert_array_equal(o.env.last_environment_invalid[P,False],[False,True,False])
    assert o.get_environment_data_quality_report()['variables'][P]['reader_invalid']==1


@pytest.mark.parametrize('name,prefix', [(P,'seawater_ph'), ('pH_sediment','sediment_ph')])
def test_configured_ph_bounds_and_secondary_reader(name,prefix):
    a = ProfileReader('a',{name:[6.,8.5,9.]},3)
    b = ProfileReader('b',{name:8.},3)
    o = manager([name],[a,b])
    o.set_config('chemical:environment:'+prefix+'_min',6.)
    o.set_config('chemical:environment:'+prefix+'_max',8.5)
    e,_,m = sample(o,3)
    np.testing.assert_array_equal(e[name],[6.,8.5,8.])
    assert b.calls == [[2]]
    assert not m.any()


@pytest.mark.parametrize('recovery',['reader','fallback','none'])
def test_native_profile_only_gap_in_settling(recovery):
    def run(bad):
        o = ChemicalDrift(loglevel=50,seed=0)
        for k,v in {'general:use_auto_landmask':False,'chemical:transfer_setup':'organics',
            'chemical:dynamic_partitioning':False,'chemical:transformations:degradation':False,
            'chemical:transformations:volatilization':False,'chemical:particle_diameter':1e-4,
            'chemical:particle_diameter_uncertainty':0.,'drift:vertical_mixing':True,
            'vertical_mixing:TSprofiles':True,'drift:vertical_advection':False,
            'drift:water_column_stretching':False,'chemical:sediment:enable_deposition':False,
            'chemical:sediment:enable_resuspension':False,'chemical:sediment:include_wave_stress':False}.items():
            o.set_config(k,v)
        if recovery == 'none':
            o.set_config('environment:fallback:'+T,None)
        # Profile values differ only in the middle layer for particle 1.
        primary = np.full((3,3),10.)
        if bad:
            primary[1,1] = np.nan
        a = ProfileReader('primary',{T:10.,S:34.},3,{T:primary})
        o.add_reader(a)
        if recovery == 'reader':
            o.add_reader(ProfileReader('secondary',{T:10.,S:34.},3))
        o.add_reader(Reader({'land_binary_mask':0.,'sea_surface_height':0.,'x_wind':0.,'y_wind':0.,
            X:0.,Y:0.,'sea_floor_depth_below_sea_level':10.,K:0.0001}))
        o.init_species(); o.init_transfer_rates()
        o.seed_elements(lon=[4.1]*3,lat=[60.1]*3,z=[-4.]*3,number=3,
            specie=[o.num_prev]*3,moving=[1]*3,radius=0.,mass=1.,time=NOW)
        o.run(steps=2,time_step=60,time_step_output=60)
        assert o.time == o.expected_end_time
        return o
    a = run(True)
    if recovery == 'none':
        np.testing.assert_array_equal(a.elements.ID,[0,2])
        np.testing.assert_array_equal(a.elements_deactivated.ID,[1])
        assert a.status_categories[int(a.elements_deactivated.status[0])] == 'missing_data'
    else:
        b = run(False)
        np.testing.assert_array_equal(a.elements.ID,[0,1,2])
        np.testing.assert_array_equal(a.elements.z,b.elements.z)
        np.testing.assert_array_equal(a.elements.terminal_velocity,b.elements.terminal_velocity)
    assert np.all(a.elements.terminal_velocity < 0.)
    assert np.isclose(a.elements.mass.sum()+a.elements_deactivated.mass.sum(),3.)
