"""Local bed-stress rejection without changing the configured stress physics."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from opendrift.models.chemicaldrift import ChemicalDrift


S = 'chemical:sediment:'


def _fixture(**overrides):
    """Use actual stress and exchange methods with a small aligned environment."""
    o = object.__new__(ChemicalDrift)
    config = {S + k: v for k, v in {
        'enable_deposition': True, 'enable_resuspension': True,
        'resuspension_probability_model': 'TIMESTEP_DEPENDENT',
        'current_stress_source': 'CALCULATED', 'stress_param_mode': 'GRAIN_D50',
        'include_wave_stress': False, 'wave_stress_source': 'CALCULATED',
        'include_other_stress': False, 'shear_stress_combination': 'sum',
        'layer_thickness': 1., 'bottom_layer_thickness': 1., 'roughness_length': .001,
        'd50': .0002, 'manning_n': .02, 'chezy_C': 65., 'nikuradse_ks': .02,
        'bulk_hydraulic_radius': 0., 'cd_min': 0., 'cd_max': .2,
        'calculated_wave_formulation': 'SOULSBY_TP', 'wave_spectrum_family': 'TOTAL',
        'wave_depth_convention': 'MEAN_SEA_LEVEL', 'wave_height_convention': 'RMS_EQUIVALENT',
        'wave_roughness_mode': 'GRAIN_D50', 'jonswap_gamma': 3.3,
        'use_critstress_heterogeneity': False, 'save_bed_interaction': False,
        'resuspension_depth': .1, 'resuspension_depth_uncert': 0.,
    }.items()}
    config.update({'drift:water_column_stretching': False,
                   'chemical:transformations:degradation': False})
    config.update({S + k: v for k, v in overrides.items()})
    o.get_config = config.__getitem__
    n = 6
    o.num_lmm, o.num_prev, o.num_srev = 0, 1, 2
    o.elements = SimpleNamespace(ID=np.arange(n), status=np.zeros(n, dtype=int),
        specie=np.array([2, 2, 1, 1, 0, 1], dtype=int),
        z=np.array([-10., -10., -9.9, -1., -1., -9.9]),
        moving=np.array([0, 0, 1, 1, 1, 1], dtype=int),
        terminal_velocity=np.full(n, -.001), critstress_factor=np.ones(n),
        mass=np.ones(n))
    o.num_elements_active = lambda: len(o.elements.ID)
    values = {
        'sea_floor_depth_below_sea_level': 10., 'sea_surface_height': 0.,
        'sea_water_temperature': 10., 'sea_water_salinity': 34.,
        'bottom_layer_thickness': 1., 'interaction_sediment_layer_thickness': 1.,
        'x_bottom_sea_water_velocity': .2, 'y_bottom_sea_water_velocity': 0.,
        'x_depth_averaged_sea_water_velocity': .3,
        'y_depth_averaged_sea_water_velocity': 0.,
        'sea_floor_current_stress': .2, 'sea_floor_wave_stress': .3,
        'x_sea_floor_other_stress': .1, 'y_sea_floor_other_stress': 0.,
        'land_binary_mask': 0.,
    }
    for family in ('TOTAL', 'WIND_SEA'):
        prefix = 'sea_surface_wave_' if family == 'TOTAL' else 'sea_surface_wind_wave_'
        values.update({prefix + 'significant_height': .8,
                       prefix + 'period_at_variance_spectral_density_maximum': 6.,
                       prefix + 'mean_period_from_variance_spectral_density_second_frequency_moment': 5.,
                       prefix + 'to_direction': 90., prefix + 'from_direction': 270.})
    o.environment = SimpleNamespace(**{k: np.full(n, v) for k, v in values.items()})
    codes = {k: np.ones(n, dtype=np.uint8) for k in values}
    o.env = SimpleNamespace(PROVENANCE_READER=1, PROVENANCE_CONSTANT=2,
        PROVENANCE_FALLBACK=3, PROVENANCE_HARD_MISSING=4,
        last_environment_provenance=codes)
    o.env.get_last_environment_provenance = lambda name, copy=False: codes.get(name)
    o._has_reader_variable = lambda name: hasattr(o.environment, name)
    o._confirmed_dry_sediment_mask = lambda **kw: np.zeros(o.num_elements_active(), dtype=bool)
    o._direct_current_stress_reader_available = True
    o._other_stress_source_available = bool(config[S+'include_other_stress'])
    o.removed = []
    o._environment_data_quality = None
    # Replace only the bookkeeping boundary, not the eligibility, validation,
    # stress calculation or exchange decisions.
    def remove(mask, reason):
        mask = np.asarray(mask, dtype=bool)
        assert mask.shape == (o.num_elements_active(),)
        o.removed.extend((int(i), reason) for i in o.elements.ID[mask])
        keep = ~mask
        for obj in (o.elements, o.environment):
            for k, v in vars(obj).items():
                setattr(obj, k, v[keep])
        for k, v in codes.items():
            codes[k] = v[keep]
        return keep
    o._deactivate_particle_local = remove
    return o


def _gap(o, name, rows, *, value=np.nan, code=3):
    getattr(o.environment, name)[rows] = value
    o.env.last_environment_provenance[name][rows] = code


@pytest.mark.parametrize('mode', ['LOG_Z0', 'GRAIN_D50', 'MANNING', 'CHEZY', 'WHITE_COLEBROOK'])
def test_calculated_velocity_is_local(mode):
    o = _fixture(stress_param_mode=mode)
    name = ('x_bottom_sea_water_velocity' if mode in ('LOG_Z0', 'GRAIN_D50')
            else 'x_depth_averaged_sea_water_velocity')
    _gap(o, name, [1, 3, 4])
    _gap(o, name, [5], value=0.)  # finite fallback is not an observed calm current
    getattr(o.environment, name)[0] = 0.  # genuine zero remains valid
    o._remove_unavailable_direct_stress_for_exchange(True, True)
    assert o.removed == [(1, 'missing_data'), (5, 'missing_data')]
    np.testing.assert_array_equal(o.elements.ID, [0, 2, 3, 4])
    stress = o.compute_bottom_shear_stress(idx=np.array([0, 1]))
    assert stress['tau_current'][0] == 0.
    assert stress['tau_current'][1] > 0.


@pytest.mark.parametrize('family', ['TOTAL', 'WIND_SEA'])
@pytest.mark.parametrize('formulation', ['SOULSBY_TP', 'JONSWAP_MADSEN_TM02'])
def test_wave_height_period_and_bathymetry_are_local(family, formulation):
    o = _fixture(include_wave_stress=True, wave_spectrum_family=family,
                 calculated_wave_formulation=formulation)
    f = o._resolved_wave_forcing_names()
    _gap(o, f['height'], [1, 3, 4], value=0., code=4)
    _gap(o, f['period'], [2])
    _gap(o, 'sea_floor_depth_below_sea_level', [5], value=10.)
    # The same numerical depth is supplied by the reader for row zero.
    o._remove_unavailable_direct_stress_for_exchange(True, True)
    assert o.removed == [(1, 'missing_data'), (2, 'missing_data'), (5, 'missing_data')]
    np.testing.assert_array_equal(o.elements.ID, [0, 3, 4])
    result = o.compute_bottom_shear_stress(idx=np.array([0]))
    assert result['tau_current'][0] > 0.
    assert result['tau_wave'][0] > 0.
    assert np.isfinite(result['tau_effective'][0])


@pytest.mark.parametrize('family', ['TOTAL', 'WIND_SEA'])
@pytest.mark.parametrize('formulation', ['SOULSBY_TP', 'JONSWAP_MADSEN_TM02'])
def test_zero_height_fallback_is_local_calm(family, formulation):
    o = _fixture(include_wave_stress=True, wave_spectrum_family=family,
                 calculated_wave_formulation=formulation)
    f = o._resolved_wave_forcing_names()
    height = f['height']
    assert ChemicalDrift.required_variables[height]['fallback'] == 0.0
    assert ChemicalDrift.ENVIRONMENT_DATA_QUALITY_POLICIES[height]['policy'] == 'DEFAULT'
    _gap(o, height, [1, 3, 4], value=0.)
    _gap(o, f['period'], [1, 3, 4])
    # Positive fallback is not an authorized substitute. Hard-missing zero
    # is covered separately by test_wave_height_period_and_bathymetry_are_local.
    _gap(o, height, [5], value=.8)
    o._remove_unavailable_direct_stress_for_exchange(True, True)
    assert o.removed == [(5, 'missing_data')]
    result = o.compute_bottom_shear_stress(idx=np.array([0, 1]))
    assert result['tau_wave'][0] > 0.
    assert result['tau_wave'][1] == 0.
    assert result['tau_current'][1] > 0.
    assert o.env.last_environment_provenance[height][1] == o.env.PROVENANCE_FALLBACK


def test_wave_height_fallback_quality_accounting():
    o = _fixture(include_wave_stress=True)
    name = o._resolved_wave_forcing_names()['height']
    rec = dict(default_fallback=0, fallback_used=0, hard_missing=0)
    o._environment_data_quality = {'variables': {name: rec}}
    o._data_quality_resolution_counts(name, fallback_count=2, invalid_count=1)
    assert rec == dict(default_fallback=2, fallback_used=2, hard_missing=1)


def test_period_not_required_in_calm_or_dry_water():
    o = _fixture(include_wave_stress=True)
    f = o._resolved_wave_forcing_names()
    getattr(o.environment, f['height'])[1] = 0.
    o.environment.sea_floor_depth_below_sea_level[2] = -1.
    _gap(o, f['height'], [2], code=4)
    _gap(o, f['period'], [1, 2])
    result = o._wave_stress_from_surface(rho=np.full(3, 1025.), idx=np.arange(3))
    assert result['tau_wave'][0] > 0.
    np.testing.assert_array_equal(result['tau_wave'][1:], [0., 0.])


def test_oxygen_dispersion_requires_only_current():
    o = _fixture(include_wave_stress=True)
    f = o._resolved_wave_forcing_names()
    _gap(o, f['height'], list(range(6)), code=4)
    _gap(o, 'x_bottom_sea_water_velocity', [1, 2, 3, 4, 5])
    o._remove_unavailable_direct_stress_for_exchange(False, False, sediment_oxygen=True)
    assert o.removed == [(1, 'missing_data')]
    assert o.compute_bottom_shear_stress(idx=np.array([0]), current_only=True)['tau_current'][0] > 0.


def test_legacy_and_direct_do_not_require_calculated_forcing():
    for config in ({'resuspension_probability_model': 'LEGACY'},
                   {'current_stress_source': 'DIRECT', 'wave_stress_source': 'DIRECT'}):
        o = _fixture(include_wave_stress=True, **config)
        for field in ('x_bottom_sea_water_velocity', 'sea_surface_wave_significant_height',
                      'sea_surface_wave_period_at_variance_spectral_density_maximum'):
            _gap(o, field, list(range(6)), code=4)
        o._remove_unavailable_direct_stress_for_exchange(True, True)
        assert not o.removed
        if config.get('current_stress_source') == 'DIRECT':
            stress = o.compute_bottom_shear_stress(idx=np.array([0]))
            assert stress['tau_effective'][0] == pytest.approx(.5)


def _certain_exchange(o):
    """Force hits to expose survivor/index errors; stress calculation is unmodified."""
    o.time_step = timedelta(seconds=30)
    o.ntransformations = np.zeros((3, 3), dtype=int)
    o._deposition_stress_factor = lambda idx, **kw: (np.ones(idx.size), np.ones(idx.size))
    o._deposition_probability_from_factor = lambda alpha_d, **kw: np.ones(alpha_d.size)
    o.get_resuspension_critstress = lambda idx: np.ones(idx.size)
    o.resuspension_probability = lambda idx, **kw: np.ones(idx.size)
    o.update_chemical_diameter = lambda **kw: None


@pytest.mark.parametrize('formulation', ['SOULSBY_TP', 'JONSWAP_MADSEN_TM02'])
def test_directional_exchange_retains_snapshot_indices(formulation):
    o = _fixture(include_wave_stress=True, shear_stress_combination='SOULSBY_CLARKE',
                 calculated_wave_formulation=formulation)
    f = o._resolved_wave_forcing_names()
    _gap(o, f['to_direction'], [1, 3, 4, 5], value=0.)
    _gap(o, f['from_direction'], [1, 3, 4, 5])
    # A missing to-bearing with a valid from-bearing is recoverable.
    _gap(o, f['to_direction'], [2])
    with pytest.raises(ValueError, match='needs finite wave and current directions'):
        o.compute_bottom_shear_stress(idx=np.array([0, 1]))
    _certain_exchange(o)
    o.bed_exchange()
    assert o.removed == [(1, 'missing_data'), (5, 'missing_data')]
    np.testing.assert_array_equal(o.elements.ID, [0, 2, 3, 4])
    np.testing.assert_array_equal(o.elements.specie, [1, 2, 1, 0])
    assert o.ntransformations[1, 2] == o.ntransformations[2, 1] == 1
    assert o.elements.mass.sum() == 4.


def test_other_vector_requires_current_direction_only_where_active():
    o = _fixture(current_stress_source='DIRECT', include_other_stress=True,
                 shear_stress_combination='SOULSBY_CLARKE')
    _gap(o, 'x_bottom_sea_water_velocity', [1, 2, 5])
    o.environment.x_sea_floor_other_stress[2] = 0.  # no directional addition
    o.environment.sea_floor_current_stress[5] = 0.  # other-only has its own bearing
    _certain_exchange(o)
    o.bed_exchange()
    assert o.removed == [(1, 'missing_data')]
    np.testing.assert_array_equal(o.elements.ID, [0, 2, 3, 4, 5])


@pytest.mark.parametrize('combo', ['sum', 'max', 'rss', 'SOULSBY_CLARKE'])
def test_missing_direction_does_not_reject_inactive_wave(combo):
    o = _fixture(include_wave_stress=True, shear_stress_combination=combo)
    f = o._resolved_wave_forcing_names()
    _gap(o, f['to_direction'], [0, 1, 2, 5])
    _gap(o, f['from_direction'], [0, 1, 2, 5])
    if combo == 'SOULSBY_CLARKE':
        getattr(o.environment, f['height'])[:] = 0.
    _certain_exchange(o)
    o.bed_exchange()
    assert not o.removed


def test_structural_errors_and_strict_standalone_checks():
    o = _fixture(include_wave_stress=True)
    f = o._resolved_wave_forcing_names()
    _gap(o, f['period'], [1])
    with pytest.raises(ValueError, match='finite, positive'):
        o.compute_bottom_shear_stress(idx=np.array([0, 1]))
    del o.env.last_environment_provenance['sea_floor_depth_below_sea_level']
    with pytest.raises(RuntimeError, match='fallback provenance'):
        o._remove_unavailable_direct_stress_for_exchange(True, True)
    o = _fixture()
    del o.environment.x_bottom_sea_water_velocity
    with pytest.raises(ValueError, match='requires a source'):
        o._remove_unavailable_direct_stress_for_exchange(True, True)
    o = _fixture()
    o.environment.x_bottom_sea_water_velocity = np.ones(3)
    with pytest.raises(ValueError, match='one value per active element'):
        o._remove_unavailable_direct_stress_for_exchange(True, True)


def test_aggregate_mask_defers_only_proven_stress_gap():
    o = _fixture(include_wave_stress=True)
    f = o._resolved_wave_forcing_names()
    o.required_variables = {f['height']: {}, 'sea_water_temperature': {}}
    o.store_message = lambda *a: None
    retired = []
    o.deactivate_elements = lambda mask, reason: retired.extend(o.elements.ID[mask].tolist())
    # Row 1: wave-only hard gap. Row 3: additional unrelated missing input.
    # Row 4: a missing flag with no proved stress gap must remain fatal locally.
    _gap(o, f['height'], [1, 3], value=0., code=4)
    _gap(o, 'sea_water_temperature', [3], code=4)
    missing = np.array([False, True, False, True, True, False])
    o.report_missing_variables(missing)
    assert retired == [3, 4]


@pytest.mark.parametrize('field,recover', [('velocity', False), ('height', False),
                                            ('height', True), ('height_no_fallback', False),
                                            ('period', False),
                                            ('direction', False)])
def test_native_stress_gap_run(field, recover):
    """Exercise the full reader chain, bed eligibility and terminal mass ledger."""
    from opendrift.readers.reader_constant import Reader
    o = ChemicalDrift(loglevel=30, seed=0)
    settings = {'general:use_auto_landmask': False, 'chemical:transfer_setup': '137Cs_rev',
        'chemical:dynamic_partitioning': False, 'chemical:transformations:degradation': False,
        'chemical:transformations:volatilization': False, 'drift:vertical_mixing': False,
        'drift:vertical_advection': False, 'drift:water_column_stretching': False,
        S+'enable_deposition': False, S+'enable_resuspension': True,
        S+'resuspension_probability_model': 'TIMESTEP_DEPENDENT', S+'stress_param_mode': 'GRAIN_D50',
        S+'current_stress_source': 'CALCULATED', S+'include_wave_stress': True,
        S+'wave_stress_source': 'CALCULATED', S+'shear_stress_combination': 'SOULSBY_CLARKE',
        S+'resuspension_critstress_mode': 'USER', S+'resuspension_critstress': 1e5,
        S+'use_critstress_heterogeneity': False}
    for key, value in settings.items():
        o.set_config(key, value)
    for var, value in {'land_binary_mask': 0, 'sea_water_salinity': 34,
                       'sea_water_temperature': 10, 'sea_surface_height': 0,
                       'x_wind': 0, 'y_wind': 0, 'x_sea_water_velocity': 0,
                       'y_sea_water_velocity': 0, 'sea_floor_depth_below_sea_level': 10,
                       'spm': 5, 'doc': 1}.items():
        # Only constants actually registered for this model are needed.
        if 'environment:constant:' + var in o._config:
            o.set_config('environment:constant:' + var, value)
    f = o._resolved_wave_forcing_names()
    if field == 'height_no_fallback':
        o.set_config('environment:fallback:' + f['height'], None)
    fields = {'x_bottom_sea_water_velocity': .2, 'y_bottom_sea_water_velocity': 0.,
              f['height']: .8, f['period']: 6., f['to_direction']: 90.}
    bad_name = {'velocity': 'x_bottom_sea_water_velocity', 'height': f['height'],
                'height_no_fallback': f['height'], 'period': f['period'],
                'direction': f['to_direction']}[field]
    data = {k: np.full(4, v) for k, v in fields.items()}
    data[bad_name][[1, 3]] = np.nan  # one sediment and one dissolved row
    primary = Reader({'element_ID': np.arange(4), **data})
    primary.name = 'primary_stress'
    o.add_reader(primary)
    if recover:
        secondary = Reader({bad_name: fields[bad_name]})
        secondary.name = 'secondary_stress'
        o.add_reader(secondary)
    o.init_species()
    o.init_transfer_rates()
    o.seed_elements(lon=4., lat=60., z=[-10., -10., -1., -1.], number=4,
                    specie=[o.num_srev, o.num_srev, o.num_lmm, o.num_lmm],
                    moving=[0, 0, 1, 1], radius=0., mass=1., time=datetime(2023, 6, 1))
    o.run(steps=3, time_step=60, time_step_output=60)
    assert o.time == o.expected_end_time
    keep_all = recover or field == 'height'
    np.testing.assert_array_equal(o.elements.ID, [0, 1, 2, 3] if keep_all else [0, 2, 3])
    if not keep_all:
        np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
        assert o.status_categories[int(o.elements_deactivated.status[0])] == 'missing_data'
    assert sum(np.asarray(p.mass, dtype=float).sum()
               for p in (o.elements, o.elements_deactivated) if len(p)) == pytest.approx(4., abs=1e-6)


@pytest.mark.parametrize('family', ['TOTAL', 'WIND_SEA'])
def test_wave_validation_reads_provenance_once(family):
    o = _fixture(include_wave_stress=True, wave_spectrum_family=family)
    f = o._resolved_wave_forcing_names()
    _gap(o, f['height'], [1], value=0.)
    _gap(o, f['height'], [2], value=0., code=4)
    _gap(o, 'sea_floor_depth_below_sea_level', [3], value=10.)
    getter = o.env.get_last_environment_provenance
    calls = []

    def read(name, **kwargs):
        calls.append(name)
        return getter(name, **kwargs)

    o.env.get_last_environment_provenance = read
    rejected = np.zeros(6, dtype=bool)
    _, _, active, _ = o._calculated_wave_inputs(np.arange(6), rejected=rejected)
    np.testing.assert_array_equal(rejected, [False, False, True, True, False, False])
    np.testing.assert_array_equal(active, [True, False, False, False, True, True])
    assert calls.count(f['height']) == 1
    assert calls.count('sea_floor_depth_below_sea_level') == 1


def test_combined_mask_recovery_and_deferral():
    o = _fixture(include_wave_stress=True)
    f = o._resolved_wave_forcing_names()
    height = f['height']
    o.required_variables = {height: {}, 'sea_water_temperature': {}}
    # 0 recovered; 1 deferred; 2 both; 3 unrelated missing; 4 unproved; 5 valid.
    o._nonnegative_recovered_missing = np.array([True, False, True, True, False, False])
    _gap(o, height, [1, 2, 3], code=4)
    _gap(o, 'sea_water_temperature', [3], code=4)
    original = np.array([True, True, True, True, True, False])
    np.testing.assert_array_equal(o._resolved_nonnegative_missing_mask(original),
                                  [False, True, True, True, True, False])
    np.testing.assert_array_equal(o._resolved_nonnegative_missing_mask(original, deferred={height}),
                                  [False, False, False, True, True, False])
    np.testing.assert_array_equal(original, [True, True, True, True, True, False])


@pytest.mark.parametrize('malformed', ['shape', 'absent', 'unknown_code'])
def test_consolidated_mask_never_clears_unqualified_field(malformed):
    o = _fixture(include_wave_stress=True)
    height = o._resolved_wave_forcing_names()['height']
    o.required_variables = {height: {}, 'sea_water_temperature': {}}
    _gap(o, height, [1], code=4)
    o._nonnegative_recovered_missing = np.array([False, True, False, False, False, False])
    if malformed == 'shape':
        o.env.last_environment_provenance['sea_water_temperature'] = np.ones(3)
    elif malformed == 'absent':
        del o.env.last_environment_provenance['sea_water_temperature']
    else:
        o.env.last_environment_provenance['sea_water_temperature'][1] = 99
    missing = np.array([False, True, False, False, False, False])
    np.testing.assert_array_equal(o._resolved_nonnegative_missing_mask(missing, deferred={height}), missing)


def _report_stress_quality(o, names, abort=-1.):
    """Initialize the ordinary report and scan the current test environment."""
    o.required_variables = {name: ChemicalDrift.required_variables[name] for name in names}
    get_config = o.get_config
    settings = {'chemical:environment:data_quality_report': True,
                'chemical:environment:data_quality_warn_fraction': 0.,
                'chemical:environment:data_quality_abort_fraction': abort,
                'chemical:environment:data_quality_log_level': 'OFF',
                'chemical:environment:data_quality_json': None}
    o.get_config = lambda name: settings[name] if name in settings else get_config(name)
    o.env.last_environment_source_available = dict.fromkeys(names, True)
    o.env.get_last_environment_provenance = lambda name, profiles=False, copy=False: (
        None if profiles else o.env.last_environment_provenance.get(name))
    o.time = datetime(2023, 6, 1)
    report = o._initialize_data_quality_report()
    o._data_quality_scan_step()
    return report


def test_conditional_report_disjoint_overlapping_and_promoted_ids():
    o = _fixture(include_wave_stress=True)
    name = o._resolved_wave_forcing_names()['period']
    o.elements.ID = np.array([10, 20, 30, 40, 50, 60])
    _gap(o, name, [0, 1, 2, 3, 4])
    rec = _report_stress_quality(o, [name])['variables'][name]
    assert rec['conditional_problem'] == 5
    o._data_quality_note_conditional(name, [0, 1], [True, False])
    o._data_quality_note_conditional(name, [2, 3], [True, True])
    assert (rec['hard_missing'], rec['conditional_unused']) == (3, 1)
    o._data_quality_note_conditional(name, [1, 2, 5], [True, False, True])
    assert (rec['hard_missing'], rec['conditional_unused']) == (4, 0)
    # Remove an earlier particle and re-evaluate rows after compaction.
    o._deactivate_particle_local(np.array([True, False, False, False, False, False]), 'missing_data')
    o._data_quality_note_conditional(name, [0, 1, 3], [True, True, False])
    assert (rec['hard_missing'], rec['conditional_unused']) == (4, 1)
    o._finalize_data_quality_report()
    assert (rec['hard_missing'], rec['conditional_unused'], rec['unresolved']) == (4, 1, 0)


def test_conditional_report_resets_only_at_new_scan():
    o = _fixture(include_wave_stress=True)
    name = o._resolved_wave_forcing_names()['period']
    _gap(o, name, [1])
    rec = _report_stress_quality(o, [name])['variables'][name]
    o._data_quality_note_conditional(name, [1], True)
    o._data_quality_scan_step()  # repeated scan key
    o._data_quality_note_conditional(name, [1], True)
    assert (rec['conditional_problem'], rec['hard_missing']) == (1, 1)
    o.time += timedelta(seconds=60)
    o._data_quality_scan_step()
    o._data_quality_note_conditional(name, [1], True)
    assert (rec['conditional_problem'], rec['hard_missing']) == (2, 2)


def test_conditional_reporting_preserves_abort_threshold():
    o = _fixture(include_wave_stress=True)
    name = o._resolved_wave_forcing_names()['period']
    _gap(o, name, [1])
    with pytest.raises(RuntimeError, match='Data-quality abort'):
        _report_stress_quality(o, [name], abort=0.)


@pytest.mark.parametrize('family', ['TOTAL', 'WIND_SEA'])
def test_direction_report_alternative_and_unresolved_physical_requirement(family):
    o = _fixture(include_wave_stress=True, shear_stress_combination='SOULSBY_CLARKE',
                 wave_spectrum_family=family)
    f = o._resolved_wave_forcing_names()
    to, fr = f['to_direction'], f['from_direction']
    _gap(o, to, [0, 1, 3, 4])
    _gap(o, fr, [1, 2, 3, 4])
    getattr(o.environment, f['height'])[4] = 0.  # missing bearings in calm water
    report = _report_stress_quality(o, [to, fr])
    for idx in (np.array([0, 1, 2]), np.array([1, 3, 4])):
        rejected = np.zeros(idx.size, dtype=bool)
        o.compute_bottom_shear_stress(idx=idx, direction_rejected=rejected)
        np.testing.assert_array_equal(rejected, np.isin(idx, [1, 3]))
    assert report['virtual_outcomes']['soulsby_clarke_direction']['hard_missing'] == 2
    for name in (to, fr):
        rec = report['variables'][name]
        assert (rec['hard_missing'], rec['conditional_unused']) == (2, 2)
    o._finalize_data_quality_report()
    assert report['summary']['virtual_hard_missing'] == 2


def test_missing_current_direction_is_not_a_wave_field_deficiency():
    o = _fixture(current_stress_source='DIRECT', include_wave_stress=True,
                 shear_stress_combination='SOULSBY_CLARKE')
    f = o._resolved_wave_forcing_names()
    to, fr = f['to_direction'], f['from_direction']
    _gap(o, to, [1])  # the from-bearing remains valid
    _gap(o, 'x_bottom_sea_water_velocity', [1])
    _gap(o, 'x_depth_averaged_sea_water_velocity', [1])
    report = _report_stress_quality(o, [to, fr])
    rejected = np.zeros(1, dtype=bool)
    o.compute_bottom_shear_stress(idx=np.array([1]), direction_rejected=rejected)
    assert rejected[0]
    assert report['variables'][to]['hard_missing'] == 0
    assert report['variables'][to]['conditional_unused'] == 1
    assert report['virtual_outcomes']['soulsby_clarke_direction']['hard_missing'] == 1


def test_wave_direction_required_for_other_vector_is_promoted_once():
    o = _fixture(include_wave_stress=True, include_other_stress=True,
                 shear_stress_combination='SOULSBY_CLARKE')
    f = o._resolved_wave_forcing_names()
    to, fr = f['to_direction'], f['from_direction']
    _gap(o, to, [1]); _gap(o, fr, [1])
    o.environment.x_bottom_sea_water_velocity[1] = 0.
    report = _report_stress_quality(o, [to, fr])
    for _ in range(2):
        rejected = np.zeros(1, dtype=bool)
        o.compute_bottom_shear_stress(idx=np.array([1]), direction_rejected=rejected)
        assert rejected[0]
    assert 'soulsby_clarke_direction' not in report['virtual_outcomes']
    assert report['virtual_outcomes']['soulsby_clarke_other_stress_direction']['hard_missing'] == 1
    for name in (to, fr):
        rec = report['variables'][name]
        assert (rec['hard_missing'], rec['conditional_unused']) == (1, 0)
