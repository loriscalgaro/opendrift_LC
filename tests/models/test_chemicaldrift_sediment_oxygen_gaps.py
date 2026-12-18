"""Local sediment oxygen input rejection, with strict numerical kernels."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from opendrift.models.chemicaldrift import ChemicalDrift

S = 'chemical:sediment:'
T = 'chemical:transformations:'
O2 = 'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water'
PERM = 'sea_floor_permeability'
ALPHA = 'sediment_bioirrigation_alpha0'
FLUX = 'benthic_oxygen_flux'
DBL = 'diffusive_boundary_layer_thickness'


def fixture(**overrides):
    """Actual oxygen and degradation methods; replace only the lifecycle boundary."""
    o = object.__new__(ChemicalDrift)
    cfg = {S+k: v for k, v in dict(
        oxygen_model='ZERO_ORDER_DBL', oxygen_demand_mode='VOLUMETRIC_RATE',
        oxygen_porewater_transport='MOLECULAR', oxygen_bioirrigation_mode='NONE',
        oxygen_permeability=-1., oxygen_permeability_threshold=1e-12,
        oxygen_dispersion_alpha=1000., oxygen_bioirrigation_alpha0=-1.,
        oxygen_bioirrigation_depth_scale=.05, oxygen_molecular_diffusivity=2e-9,
        oxygen_dbl_thickness=.001, benthic_oxygen_flux=9e-5,
        oxygen_consumption_rate=.03, mixing_depth=.01, porosity=.6,
        save_oxygen_diagnostics=False).items()}
    cfg.update({T+k: v for k, v in dict(
        degradation=True, degradation_mode='SingleRateConstants',
        Biodegradation=True, Photodegradation=False, Hydrolysis=False,
        k_Photo=0., k_DecayMax_water=.054, k_Anaerobic_water=.0162,
        sediment_aerobic_rate_mode='DIRECT', k_DecayMax_sediment=.054,
        save_degradation_diagnostics=False, Save_single_degr_mass=True,
        mass_checks=True, Tref_kWt=10., DeltaH_kWt=0., Tref_kSt=10., DeltaH_kSt=0.,
        HalfSatO_w=.5, HalfSatO_s=8., T_Max_bio=50., T_Opt_bio=22., T_Adp_bio=2.,
        Max_Accl_bio=2., Dec_Accl_bio=.5, Q10_bio=2., pH_min_bio=5.,
        pH_max_bio=8.5).items()})
    cfg.update(overrides)
    o.get_config = cfg.__getitem__
    o.cfg = cfg
    n = 6
    o.num_lmm, o.num_srev, o.num_sburied = 0, 2, 3
    # The same field deficiency occurs on active sediment, water, buried and dry rows.
    o.elements = SimpleNamespace(ID=np.arange(10, 16),
        specie=np.array([2, 2, 0, 3, 2, 2]), status=np.zeros(n, dtype=int),
        mass=np.ones(n))
    for name in o._CHECKPOINT_MASS_FIELDS[1:]:
        setattr(o.elements, name, np.zeros(n))
    o.time_step = timedelta(seconds=60)
    o.num_elements_active = lambda: len(o.elements.ID)
    o._confirmed_dry_sediment_mask = lambda **kw: o.elements.ID == 14
    o.environment = SimpleNamespace(sea_water_temperature=np.full(n, 10.),
        sea_water_ph_reported_on_total_scale=np.full(n, 8.1),
        pH_sediment=np.full(n, 6.9))
    o._seabed_environment_values = {
        PERM: np.full(n, 3e-11), ALPHA: np.zeros(n),
        FLUX: np.full(n, 9e-5), DBL: np.full(n, .001)}
    o._sediment_bottom_water_values = {O2: np.full(n, 225.)}
    o._seabed_environment_provenance = {k: np.ones(n, dtype=np.uint8)
        for k in o._seabed_environment_values}
    o._sediment_bottom_water_provenance = {O2: np.ones(n, dtype=np.uint8)}
    o.env = SimpleNamespace(PROVENANCE_READER=1, PROVENANCE_CONSTANT=2,
        PROVENANCE_FALLBACK=3, PROVENANCE_HARD_MISSING=4)
    o._has_reader_variable = lambda name: (
        name in o._seabed_environment_values or name in o._sediment_bottom_water_values)
    o._environment_data_quality = {'variables': {}, 'virtual_outcomes': {}}
    o.removed = []
    o.compute_bottom_shear_stress = lambda idx, current_only: {
        'tau_current': np.full(len(idx), .2), 'rho': np.full(len(idx), 1025.)}
    def remove(mask, reason):
        keep = ~np.asarray(mask, dtype=bool)
        assert keep.shape == (o.num_elements_active(),)
        o.removed.extend((int(i), reason, float(m)) for i, m in
                         zip(o.elements.ID[~keep], o.elements.mass[~keep]))
        for obj in (o.elements, o.environment):
            for k, v in vars(obj).items():
                setattr(obj, k, v[keep])
        for cache in (o._seabed_environment_values, o._seabed_environment_provenance,
                      o._sediment_bottom_water_values, o._sediment_bottom_water_provenance):
            for k in cache:
                cache[k] = cache[k][keep]
        return keep
    o._deactivate_particle_local = remove
    o.deactivate_elements = lambda mask, reason: pytest.fail('Unexpected terminal mass loss') if np.any(mask) else None
    return o


def map_case(name, fallback):
    if name == PERM:
        return {S+'oxygen_porewater_transport': 'PERMEABILITY_DISPERSION',
                S+'oxygen_permeability': fallback}
    return {S+'oxygen_bioirrigation_mode': 'RADI_GAUSSIAN',
            S+'oxygen_bioirrigation_alpha0': fallback}


@pytest.mark.parametrize('name, valid_fallback', [(PERM, 3e-11), (ALPHA, 0.)])
@pytest.mark.parametrize('use_fallback', [False, True])
def test_map_gaps_local_in_actual_degradation(name, valid_fallback, use_fallback):
    config = map_case(name, valid_fallback if use_fallback else -1.)
    o = fixture(**config)
    # Reference: exact same model with the missing row recovered by a reader.
    reference = fixture(**config)
    o._seabed_environment_values[name][[1, 2, 3, 4]] = np.nan
    o.degradation()
    reference.degradation()
    ids = [10, 11, 12, 13, 14, 15] if use_fallback else [10, 12, 13, 14, 15]
    np.testing.assert_array_equal(o.elements.ID, ids)
    assert o.removed == ([] if use_fallback else [(11, 'missing_data', 1.)])
    take = np.isin(reference.elements.ID, ids)
    np.testing.assert_allclose(o.elements.mass, reference.elements.mass[take], rtol=2e-14, atol=2e-14)
    assert o.elements.mass[o.elements.ID == 14] == 1.  # dry sediment
    assert sum(o.elements.mass + o.elements.mass_degraded) + sum(r[2] for r in o.removed) == pytest.approx(6.)
    assert o.elements.mass[o.elements.ID == 12] < 1.  # water keeps degrading
    assert o.elements.mass[o.elements.ID == 13] < 1.  # buried sediment anaerobic rate


@pytest.mark.parametrize('name', [PERM, ALPHA])
def test_missing_map_keeps_source_requirement(name):
    o = fixture(**map_case(name, -1.))
    del o._seabed_environment_values[name]
    with pytest.raises(ValueError, match='requires'):
        o._remove_unavailable_sediment_oxygen_inputs(np.array([0, 1, 5]))
    assert not o.removed


def test_permeability_and_bioirrigation_gaps_union():
    o = fixture(**(map_case(PERM, -1.) | map_case(ALPHA, -1.)))
    o._seabed_environment_values[PERM][1] = 0.
    o._seabed_environment_values[ALPHA][[1, 5]] = np.nan
    o._seabed_environment_values[ALPHA][0] = -o._SED_BIOIRRIGATION_RATE_ZERO_ATOL_S_1 / 2
    o.degradation()
    assert o.removed == [(11, 'missing_data', 1.), (15, 'missing_data', 1.)]
    assert o._environment_data_quality['virtual_outcomes'][PERM]['hard_missing'] == 1
    assert o._environment_data_quality['virtual_outcomes'][ALPHA]['hard_missing'] == 2


@pytest.mark.parametrize('name', [O2, DBL, FLUX])
def test_dbl_capacity_local_and_survivor_oxygen(name):
    o = fixture(**{S+'oxygen_demand_mode': 'BENTHIC_FLUX', S+'mixing_depth': 0.})
    if name == O2:
        o._sediment_bottom_water_values[O2][1] = 0.
    else:
        o._seabed_environment_values[name][1] = .01 if name == DBL else .001
    with pytest.raises(ValueError, match='exceeds DBL transport capacity'):
        o._sediment_oxygen_zero_order_dbl(np.array([0, 1, 5]))
    keep = o._remove_unavailable_sediment_oxygen_inputs(np.array([0, 1, 5]))
    np.testing.assert_array_equal(keep, [True, False, True, True, True, True])
    assert o.removed == [(11, 'missing_data', 1.)]
    # Independent surface-limit oracle: C_s = C_b - F*delta/D0.
    expected = 225. - 9e-5 * .001 / 2e-9
    np.testing.assert_allclose(o.calculate_active_sediment_oxygen(np.array([0, 4])), expected)
    assert o._environment_data_quality['virtual_outcomes']['sediment_oxygen_dbl_capacity']['unresolved'] == 1


def test_dbl_capacity_rejection_before_mass_calculation():
    cfg = {S+'oxygen_demand_mode': 'BENTHIC_FLUX'}
    o, ref = fixture(**cfg), fixture(**cfg)
    o._seabed_environment_values[FLUX][[1, 2, 3, 4]] = .001
    o.degradation()
    ref.degradation()
    assert o.removed == [(11, 'missing_data', 1.)]
    np.testing.assert_allclose(o.elements.mass, ref.elements.mass[[0, 2, 3, 4, 5]], atol=2e-14, rtol=2e-14)
    assert sum(o.elements.mass + o.elements.mass_degraded) + 1. == pytest.approx(6.)


def test_dbl_capacity_uniform_constant_configuration_is_fatal():
    o = fixture(**{S+'oxygen_demand_mode': 'BENTHIC_FLUX', S+'benthic_oxygen_flux': .001})
    o._seabed_environment_values.clear()
    o._seabed_environment_provenance.clear()
    o._sediment_bottom_water_provenance[O2][:] = 2  # explicit constant
    with pytest.raises(ValueError, match='exceeds DBL transport capacity'):
        o.degradation()
    assert not o.removed
    np.testing.assert_array_equal(o.elements.mass, 1.)


def test_dbl_capacity_provenance_corruption_is_fatal():
    o = fixture(**{S+'oxygen_demand_mode': 'BENTHIC_FLUX'})
    o._seabed_environment_values[FLUX][1] = .001
    o._seabed_environment_provenance[FLUX] = np.ones(3)
    with pytest.raises(RuntimeError, match='provenance misaligned'):
        o.degradation()
    assert not o.removed


def test_dbl_capacity_exact_boundary_and_zero_oxygen():
    o = fixture(**{S+'oxygen_demand_mode': 'BENTHIC_FLUX'})
    o._seabed_environment_values[FLUX][0] = 225. * 2e-9 / .001
    o._seabed_environment_values[FLUX][1] = 0.
    o._sediment_bottom_water_values[O2][1] = 0.
    assert np.all(o._remove_unavailable_sediment_oxygen_inputs(np.array([0, 1])))
    np.testing.assert_allclose(o.calculate_active_sediment_oxygen(np.array([0, 1])), [0., 0.], atol=1e-10)


def test_disabled_biodegradation_rates_do_not_consume_oxygen_maps():
    o = fixture(**(map_case(PERM, -1.) | {T+'k_DecayMax_water': 0.,
        T+'k_DecayMax_sediment': 0., T+'k_Anaerobic_water': 0.}))
    o._seabed_environment_values[PERM][:] = np.nan
    o.degradation()
    assert not o.removed
    np.testing.assert_array_equal(o.elements.mass, 1.)


@pytest.mark.parametrize('name, valid_fallback', [(PERM, 3e-11), (ALPHA, 0.)])
@pytest.mark.parametrize('enabled', [False, True])
def test_report_does_not_credit_disabled_config_fallback(name, valid_fallback, enabled):
    o = fixture(**map_case(name, valid_fallback if enabled else -1.))
    rec = {'unresolved': 0, 'config_fallback': 0, 'fallback_used': 0}
    o._environment_data_quality['variables'][name] = rec
    o._data_quality_resolution_counts(name, fallback_count=2, invalid_count=1)
    assert rec == ({'unresolved': 0, 'config_fallback': 3, 'fallback_used': 3} if enabled else
                   {'unresolved': 3, 'config_fallback': 0, 'fallback_used': 0})


@pytest.mark.parametrize('name, recovery', [(PERM, 'none'), (PERM, 'reader'),
    (PERM, 'config'), (ALPHA, 'none'), (ALPHA, 'reader'), (ALPHA, 'config'), (FLUX, 'none')])
def test_native_sediment_oxygen_run(name, recovery):
    """Full reader retrieval, degradation, lifecycle, and chemical mass ledger."""
    from opendrift.readers.reader_constant import Reader
    from opendrift.readers.reader_constant_2d import Reader as GridReader
    o = ChemicalDrift(loglevel=30, seed=0)
    settings = {'general:use_auto_landmask': False, 'chemical:transfer_setup': 'organics',
        'chemical:species:Sediment_reversible': True, 'chemical:dynamic_partitioning': False,
        T+'degradation': True, T+'degradation_mode': 'SingleRateConstants',
        T+'Biodegradation': True, T+'Photodegradation': False, T+'Hydrolysis': False,
        T+'volatilization': False, T+'k_DecayMax_water': .054,
        T+'k_Anaerobic_water': .0162, T+'sediment_aerobic_rate_mode': 'DIRECT',
        T+'k_DecayMax_sediment': .054, T+'mass_checks': True,
        'drift:vertical_mixing': False, 'drift:vertical_advection': False,
        'drift:water_column_stretching': False, S+'enable_deposition': False,
        S+'enable_resuspension': False, S+'oxygen_model': 'ZERO_ORDER_DBL',
        S+'oxygen_demand_mode': 'VOLUMETRIC_RATE', S+'include_wave_stress': False}
    if name == FLUX:
        settings[S+'oxygen_demand_mode'] = 'BENTHIC_FLUX'
    else:
        settings.update(map_case(name, (3e-11 if name == PERM else 0.) if recovery == 'config' else -1.))
    if name == PERM:
        settings[S+'current_stress_source'] = 'DIRECT'
    for k, v in settings.items():
        o.set_config(k, v)
    base = {'land_binary_mask': 0., 'sea_water_salinity': 34., 'sea_water_temperature': 10.,
        'sea_surface_height': 0., 'x_wind': 0., 'y_wind': 0., 'x_sea_water_velocity': 0.,
        'y_sea_water_velocity': 0., 'sea_floor_depth_below_sea_level': 10., O2: 225.,
        'sea_water_ph_reported_on_total_scale': 8.1, 'pH_sediment': 6.9}
    if name == PERM:
        base['sea_floor_current_stress'] = .2
    base_reader = Reader(base)
    base_reader.name = 'physical_fields'
    o.add_reader(base_reader)
    if name == FLUX:
        x = np.linspace(4., 4.4, 5)
        y = np.linspace(59.9, 60.3, 5)
        grid = np.tile([9e-5, 9e-5, 9e-5, .001, .001], (5, 1))
        o.add_reader(GridReader(x, y, {FLUX: grid}))
        lon = [4.1, 4.3, 4.3]
    else:
        value = 3e-11 if name == PERM else 0.
        primary = Reader({'element_ID': np.arange(3), name: [value, np.nan, np.nan]})
        primary.name = 'oxygen_map'
        o.add_reader(primary)
        if recovery == 'reader':
            secondary = Reader({name: value})
            secondary.name = 'oxygen_map_secondary'
            o.add_reader(secondary)
        lon = [4.1, 4.1, 4.1]
    o.init_species()
    o.init_transfer_rates()
    o.seed_elements(lon=lon, lat=[60.1] * len(lon), z=[-10., -10., -1.], number=3,
                    specie=[o.num_srev, o.num_srev, o.num_lmm], moving=[0, 0, 1],
                    radius=0., mass=1., time=datetime(2023, 6, 1))
    o.run(steps=3, time_step=60, time_step_output=60)
    assert o.time == o.expected_end_time
    keep_all = recovery != 'none'
    np.testing.assert_array_equal(o.elements.ID, [0, 1, 2] if keep_all else [0, 2])
    if not keep_all:
        np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
        assert o.status_categories[int(o.elements_deactivated.status[0])] == 'missing_data'
    total = sum(np.sum(np.asarray(p.mass, dtype=float) + np.asarray(p.mass_degraded, dtype=float))
                for p in (o.elements, o.elements_deactivated) if len(p))
    assert total == pytest.approx(3., abs=1e-6)
