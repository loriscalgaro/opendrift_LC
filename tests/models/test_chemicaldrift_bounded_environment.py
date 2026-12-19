"""ChemicalDrift-only bounded forcing after ordinary reader retrieval."""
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


def resolve(o, e, p):
    o.environment = e.view(np.recarray)
    o.environment_profiles = p
    o.num_elements_active = lambda: len(e)
    o.time = NOW
    o._data_quality_scan_step()
    o._resolve_current_nonnegative_environment()
    o._resolve_current_environment_ph()
    return o.environment, o.environment_profiles


def test_finite_invalid_uses_model_fallback_and_nan_uses_secondary():
    n = 5
    a = ProfileReader('a', {T: [-2., 60., -9999., np.nan, 0.],
        S: [0., -1., 150., np.nan, 34.], P: [8., 4., 12., np.nan, 8.],
        X: [1., 2., 3., 4., 5.], Y: [2., 3., 4., 5., 6.]}, n)
    b = ProfileReader('b', {T: 12., S: 35., P: 8.5, X: 9., Y: 9.}, n)
    o = manager([T,S,P,X,Y], [a,b])
    e, p, missing = sample(o,n)
    assert b.calls == [[3]]
    assert not missing.any()
    # The Environment still returns finite invalid data; only ChemicalDrift resolves it.
    np.testing.assert_array_equal(e[T], [-2.,60.,-9999.,12.,0.])
    np.testing.assert_array_equal(e[S], [0.,-1.,150.,35.,34.])
    np.testing.assert_array_equal(e[P], [8.,4.,12.,8.5,8.])
    vectors = {name:e[name].copy() for name in (X,Y)}
    e, _ = resolve(o,e,p)
    np.testing.assert_allclose(e[T], [-2.,10.,10.,12.,0.])
    np.testing.assert_allclose(e[S], [0.,34.,34.,35.,34.])
    np.testing.assert_allclose(e[P], [8.,8.1,8.1,8.5,8.])
    for name in (X,Y):
        np.testing.assert_array_equal(e[name],vectors[name])
    for name in (T,S,P):
        np.testing.assert_array_equal(o.env.last_environment_provenance[name], [1,3,3,1,1])
        rec = o.get_environment_data_quality_report()['variables'][name]
        assert rec['reader_invalid'] == 2
        assert rec['fallback_used'] == 2
    assert b.calls == [[3]]  # no additional model lookup


@pytest.mark.parametrize('name,lo,hi', [(T,-5.,50.),(S,0.,100.),(P,5.,10.5),('pH_sediment',4.,10.)])
def test_shared_range_resolver_masks_boundaries_and_valid_identity(name,lo,hi):
    o = ChemicalDrift(loglevel=50)
    raw = np.ma.array([lo,hi,lo-1.,hi+1.,np.nan,np.inf,-np.inf,lo], mask=[0,0,0,0,0,0,0,1])
    codes = np.full(raw.shape,o.env.PROVENANCE_READER,dtype=np.uint8)
    valid, valid_codes = raw[:2], codes[:2]
    result, provenance = o._resolve_environment_ph(name,valid,valid_codes)
    assert result is valid and provenance is valid_codes
    result, provenance = o._resolve_environment_ph(name,raw,codes)
    np.testing.assert_array_equal(result,[lo,hi]+[o.get_config('environment:fallback:'+name)]*6)
    np.testing.assert_array_equal(provenance,[1,1,3,3,3,3,3,3])
    assert raw.mask[-1] and np.all(codes==1)


@pytest.mark.parametrize('name,bad',[(T,60.),(S,150.),(P,12.),('pH_sediment',11.)])
def test_profile_only_finite_invalid_is_resolved_locally(name,bad):
    fallback = ChemicalDrift(loglevel=50).get_config('environment:fallback:'+name)
    a = ProfileReader('a',{name:[fallback,fallback]},2,
        {name:[[fallback,fallback],[bad,fallback],[np.nan,fallback]]})
    b = ProfileReader('b',{name:fallback},2)
    o = manager([name],[a,b])
    e,p,m = sample(o,2,[name])
    assert b.calls == [] and not m.any()
    e,p=resolve(o,e,p)
    np.testing.assert_allclose(p[name],fallback)
    assert b.calls == []
    rec = o.get_environment_data_quality_report()['variables'][name]
    # Legacy retrieval extrapolates the missing deepest cell from the middle
    # level. The model qualifies both returned cells without another lookup.
    assert rec['profile_reader_invalid'] == 2
    assert rec['profile_fallback_used'] == 2


@pytest.mark.parametrize('name,bad',[(T,60.),(S,150.),(P,12.),('pH_sediment',11.)])
@pytest.mark.parametrize('kind',['fallback','constant'])
def test_invalid_active_config_is_rejected(name,bad,kind):
    o=ChemicalDrift(loglevel=50)
    o.required_variables={name:o.required_variables[name]}
    o.set_config('environment:'+kind+':'+name,bad)
    with pytest.raises(ValueError,match='Invalid environmental .*'+kind):
        o._validate_environment_ph_config()
        o._validate_nonnegative_environment_config()


@pytest.mark.parametrize('name,prefix', [(P,'seawater_ph'), ('pH_sediment','sediment_ph')])
def test_configured_ph_bounds_unchanged(name,prefix):
    a = ProfileReader('a',{name:[6.,8.5,9.]},3)
    b = ProfileReader('b',{name:8.},3)
    o = manager([name],[a,b])
    o.set_config('chemical:environment:'+prefix+'_min',6.)
    o.set_config('chemical:environment:'+prefix+'_max',8.5)
    e,p,m = sample(o,3)
    e,p = resolve(o,e,p)
    np.testing.assert_allclose(e[name],[6.,8.5,o.get_config('environment:fallback:'+name)])
    assert b.calls == []
    assert not m.any()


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
    # The next independent invalid sample uses the existing pH fallback.
    a._parameter_value_map[P] = np.array([8.,12.,8.5])
    assert o._refresh_poststretch_native_scalar_environment(np.full(3,-1.),**kw) == 1
    np.testing.assert_allclose(o.environment[P],[8.,8.1,8.5])
    assert o.get_environment_data_quality_report()['variables'][P]['reader_invalid']==1


@pytest.mark.parametrize('name,bad',[(T,60.),(S,150.)])
@pytest.mark.parametrize('subset',[False,True])
def test_source_qualified_poststretch_stays_strict(name,bad,subset,monkeypatch):
    from types import SimpleNamespace
    a = ProfileReader('bounded',{name:[10.,11.,12.]},3)
    o = manager([name],[a],consumed=False)
    o.set_config('drift:water_column_stretching',True)
    o.elements = SimpleNamespace(ID=np.arange(3),lon=np.full(3,4.1),
        lat=np.full(3,60.1),z=np.array([-1.,-2.,-1.]))
    o.num_elements_active = lambda:3
    o.time = NOW
    o.environment,o.environment_profiles,_ = sample(o,3)
    o._initialize_data_quality_report()
    original = o.environment[name].copy()
    codes = o.env.last_environment_provenance[name].copy()
    a._parameter_value_map[name] = np.array([10.,bad,12.])
    monkeypatch.setattr(o,'_classify_doc_spm_reader',lambda *args:('3D','controlled'))
    rejected = np.zeros(3,dtype=bool)
    kw={'partitioning_fields':[name],'indices':np.array([1])} if subset else {}
    assert o._refresh_poststretch_native_scalar_environment(
        np.full(3,-1.),rejected=rejected,**kw) == 0
    np.testing.assert_array_equal(rejected,[False,True,False])
    np.testing.assert_array_equal(o.environment[name],original)
    np.testing.assert_array_equal(o.env.last_environment_provenance[name],codes)
    rec = o.get_environment_data_quality_report()['variables'][name]
    assert rec['source_sample_rejected'] == rec['source_sample_invalid_rejected'] == 1


@pytest.mark.parametrize('recovery',['reader','fallback'])
@pytest.mark.parametrize('bad_value',[np.nan,60.])
def test_native_profile_only_gap_in_settling(recovery,bad_value):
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
        # Profile values differ only in the middle layer for particle 1.
        primary = np.full((3,3),10.)
        if bad:
            primary[1,1] = bad_value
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
    b = run(False)
    np.testing.assert_array_equal(a.elements.ID,[0,1,2])
    np.testing.assert_array_equal(a.elements.z,b.elements.z)
    np.testing.assert_array_equal(a.elements.terminal_velocity,b.elements.terminal_velocity)
    assert np.all(a.elements.terminal_velocity < 0.)
    assert np.isclose(a.elements.mass.sum()+a.elements_deactivated.mass.sum(),3.)


@pytest.mark.parametrize('s0', [5., 0.])
@pytest.mark.parametrize('raw,secondary,effective', [
    (-999., False, 5.), (-1., True, 5.), (150., False, 5.),
    (np.nan, False, 5.), (np.nan, True, 20.), (100., False, 100.)],
    ids=['sentinel', 'negative-finite', 'above-range', 'missing-fallback',
         'missing-secondary', 'valid-upper-bound'])
def test_native_metal_salinity_qualified_before_partitioning(s0, raw, secondary, effective):
    """Ordinary retrieval qualifies salinity before either metal adsorption law."""
    def run(value, recover):
        o = ChemicalDrift(loglevel=50, seed=0)
        o.set_config('chemical:compound', 'Copper')
        o.init_chemical_compound('Copper')
        settings = {
            'general:use_auto_landmask': False, 'general:coastline_action': 'none',
            'seed:ocean_only': False, 'chemical:dynamic_partitioning': True,
            'chemical:transformations:degradation': False,
            'chemical:transformations:volatilization': False,
            'chemical:transformations:Kd': 2.5, 'chemical:transformations:S0': s0,
            'chemical:transformations:Dc': 1.1e-5,
            'chemical:sediment:density': 2000., 'chemical:sediment:porosity': .25,
            'chemical:sediment:effective_fraction': .5, 'chemical:sediment:corr_factor': .4,
            'chemical:sediment:mixing_depth': .1, 'chemical:sediment:layer_thickness': 2.,
            'chemical:sediment:enable_deposition': False,
            'chemical:sediment:enable_resuspension': False,
            'chemical:sediment:include_wave_stress': False,
            'chemical:particle_concentration_half_depth': 0.,
            'chemical:environment:data_quality_report': True,
            'drift:water_column_stretching': False, 'drift:vertical_mixing': False,
            'drift:vertical_advection': False, 'environment:fallback:'+S: 5.,
        }
        for k, v in settings.items():
            o.set_config(k, v)
        o.add_reader(ProfileReader('primary_salinity', {S: [0., value, 35.]}, 3))
        if recover:
            o.add_reader(ProfileReader('secondary_salinity', {S: 20.}, 3))
        o.add_reader(Reader({'land_binary_mask': 0., 'sea_surface_height': 0.,
            X: 0., Y: 0., 'x_wind': 0., 'y_wind': 0., T: 10.,
            'sea_floor_depth_below_sea_level': 10., 'spm': 2.,
            'ocean_mixed_layer_thickness': 5., 'active_sediment_layer_thickness': .1,
            'interaction_sediment_layer_thickness': 2.}))
        o.init_species(); o.init_transfer_rates()
        o.seed_elements(lon=[4., 4.1, 4.2], lat=[60.]*3, z=-9., number=3,
            specie=[o.num_lmm]*3, radius=0., mass=100., time=NOW)
        observations = []
        original = o.update_transfer_rates
        def observe(*args, **kwargs):
            original(*args, **kwargs)
            if not observations:
                observations.append((o.environment[S].copy(),
                    o.env.last_environment_provenance[S].copy(),
                    o.elements.transfer_rates1D[:, [o.num_prev, o.num_srev]].copy()))
        o.update_transfer_rates = observe
        o.run(steps=1, time_step=60, time_step_output=60)
        assert o.time == o.expected_end_time
        np.testing.assert_array_equal(o.elements.ID, [0, 1, 2])
        assert o.num_elements_deactivated() == 0
        np.testing.assert_array_equal(o.elements.mass, [100., 100., 100.])
        assert len(observations) == 1
        return o, observations[0]

    o, (salinity, codes, rates) = run(raw, secondary)
    expected = np.array([0., effective, 35.])
    np.testing.assert_array_equal(salinity, expected)
    substituted = not np.isfinite(raw) or raw < 0. or raw > 100.
    fallback = substituted and not (secondary and np.isnan(raw))
    np.testing.assert_array_equal(codes, [o.env.PROVENANCE_READER,
        o.env.PROVENANCE_FALLBACK if fallback else o.env.PROVENANCE_READER,
        o.env.PROVENANCE_READER])
    # Independent Kd and carrier laws; units: SPM 2 g/m3 = .002 kg/m3.
    kd = 2.5*s0/(s0+expected) if s0 else np.full(3, 2.5)
    # Bed factor: .1 m * 2000 kg/m3 * .75 * .5 * .4 / 2 m = 15 kg/m3.
    np.testing.assert_allclose(rates, 1.1e-5*kd[:, None]*[.002, 15.],
                               rtol=5e-6, atol=1e-14)
    report = o.get_environment_data_quality_report()['variables'][S]
    assert (report['fallback_used'] > 0) == fallback
    if np.isfinite(raw) and substituted:
        assert report['invalid_substitutions'] > 0
    reference, (_, _, ref_rates) = run(effective, False)
    np.testing.assert_array_equal(rates, ref_rates)
    for name in ('ID', 'specie', 'mass', 'lon', 'lat', 'z', 'status', 'transfer_rates1D'):
        np.testing.assert_array_equal(getattr(o.elements, name), getattr(reference.elements, name))
