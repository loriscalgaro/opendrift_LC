"""Particle-local geometry rejection, with strict source checks retained."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.readers.reader_constant import Reader


class GeometryFixture:
    """Small controlled boundary for the actual model methods and survivor masks."""
    _water_column_geometry_rejections = ChemicalDrift._water_column_geometry_rejections
    _remove_unavailable_water_column_geometry = ChemicalDrift._remove_unavailable_water_column_geometry
    _instantaneous_water_depth = ChemicalDrift._instantaneous_water_depth
    _refresh_sediment_sampling_environment = ChemicalDrift._refresh_sediment_sampling_environment
    _environment_range_bounds = ChemicalDrift._environment_range_bounds
    _environment_range_valid_mask = ChemicalDrift._environment_range_valid_mask
    _note_nonnegative_source_rejection = ChemicalDrift._note_nonnegative_source_rejection
    ENVIRONMENT_DATA_QUALITY_POLICIES = ChemicalDrift.ENVIRONMENT_DATA_QUALITY_POLICIES
    _SEABED_2D_VARIABLES = ()
    _SEDIMENT_BOTTOM_WATER_DRIVERS = ('sea_water_temperature',)
    _NONNEGATIVE_ENVIRONMENT = ()
    num_srev = 2
    num_lmm = 0
    required_variables = {'sea_water_temperature': {}}

    def __init__(self, *, stretching=False):
        self.stretching = stretching
        self.elements = SimpleNamespace(ID=np.array([10, 20, 30, 40]),
                                        status=np.zeros(4, dtype=int),
                                        specie=np.array([2, 0, 2, 2]),
                                        z=np.array([-10., -1., -10., -10.]))
        self.fields = {'sea_floor_depth_below_sea_level': np.full(4, 10.),
                       'sea_surface_height': np.zeros(4)}
        self.fallback = {name: np.zeros(4, dtype=bool) for name in self.fields}
        self.dry = np.zeros(4, dtype=bool)
        self.removed = []
        self.marked = []
        self.sampled = []
        self._seabed_environment_values = {}
        self._seabed_environment_provenance = {}
        self._sediment_bottom_water_values = {}
        self._sediment_bottom_water_provenance = {}

    def num_elements_active(self):
        return len(self.elements.ID)

    def get_config(self, name):
        assert name == 'drift:water_column_stretching'
        return self.stretching

    def _env_array(self, name, fallback=None, idx=None):
        v = self.fields[name]
        return v if idx is None else v[idx]

    def _environment_fallback_used_mask(self, name, idx=None):
        v = self.fallback[name]
        return v if idx is None or v is None else v[idx]

    def _confirmed_dry_sediment_mask(self, **kwargs):
        return self.dry.copy()

    def _deactivate_particle_local(self, bad, reason):
        keep = ~bad & (self.elements.status == 0)
        self.removed.extend((int(i), reason) for i in self.elements.ID[bad])
        for name, v in vars(self.elements).items():
            setattr(self.elements, name, v[keep])
        self.dry = self.dry[keep]
        for mapping in (self.fields, self.fallback,
                        self._seabed_environment_values, self._seabed_environment_provenance,
                        self._sediment_bottom_water_values, self._sediment_bottom_water_provenance):
            for key, val in mapping.items():
                mapping[key] = val[keep]
        return keep

    def deactivate_elements(self, bad, reason):
        self.marked.extend((int(i), reason) for i in self.elements.ID[bad])
        self.elements.status[bad] = {'missing_data': 1, 'invalid_geometry': 2}[reason]

    def _ensure_seabed_sources_current(self):
        pass

    def _has_reader_variable(self, name):
        return name == 'sea_water_temperature'

    def _sample_environment_isolated(self, names, z, indices=None):
        self.sampled.extend(self.elements.ID[indices].tolist())
        assert np.all(np.asarray(z) < 0.)
        v = np.full(self.num_elements_active(), np.nan)
        v[indices] = 12.
        return {name: v.copy() for name in names}, {
            name: np.isfinite(v).astype(np.uint8) for name in names}


def test_one_bad_water_level_is_local():
    m = GeometryFixture()
    m.fallback['sea_surface_height'][2] = True
    m.fields['sea_surface_height'][3] = -11.
    kept = m._remove_unavailable_water_column_geometry()
    np.testing.assert_array_equal(kept, [True, True, False, False])
    assert m.removed == [(30, 'missing_data'), (40, 'invalid_geometry')]
    np.testing.assert_array_equal(m.elements.ID, [10, 20])
    np.testing.assert_array_equal(m._instantaneous_water_depth(
        require_physical_bathymetry=True, require_surface_height=True), [10., 10.])


def test_selection_does_not_remove_unrelated_species():
    m = GeometryFixture()
    m.fallback['sea_surface_height'][:] = True
    kept = m._remove_unavailable_water_column_geometry(m.elements.specie == m.num_lmm)
    np.testing.assert_array_equal(kept, [True, False, True, True])
    assert m.removed == [(20, 'missing_data')]


def test_classification_leaves_native_buffer_indices_unchanged():
    m = GeometryFixture(stretching=True)
    m.fallback['sea_surface_height'][2] = True
    m.fields['sea_surface_height'][3] = -11.
    m.dry[3] = True
    missing, invalid = m._water_column_geometry_rejections(m.elements.specie == m.num_srev)
    np.testing.assert_array_equal(missing, [False, False, True, False])
    assert not invalid.any()
    np.testing.assert_array_equal(m.elements.ID, [10, 20, 30, 40])
    assert m.removed == []


@pytest.mark.parametrize('deferred', [False, True])
@pytest.mark.parametrize('stretching', [False, True])
def test_sediment_bottom_water_keeps_qualified_rows(deferred, stretching):
    m = GeometryFixture(stretching=stretching)
    m.fallback['sea_floor_depth_below_sea_level'][0] = True
    m.fallback['sea_surface_height'][2] = True
    expected = [40] if stretching else [30, 40]
    if deferred:
        rejected = np.zeros(4, dtype=bool)
        m._refresh_sediment_sampling_environment(
            partitioning_fields=('sea_water_temperature',),
            indices=np.arange(4), rejected=rejected)
        assert m.removed == []
        np.testing.assert_array_equal(rejected, [True, False, stretching, False])
        np.testing.assert_array_equal(m.elements.ID, [10, 20, 30, 40])
    else:
        m._refresh_sediment_sampling_environment()
        assert m.removed == ([(10, 'missing_data'), (30, 'missing_data')]
                             if stretching else [(10, 'missing_data')])
    assert m.sampled == expected
    assert len(m._sediment_bottom_water_values['sea_water_temperature']) == m.num_elements_active()


def test_deferred_invalid_geometry_is_marked_without_removal():
    m = GeometryFixture()
    m.fields['sea_surface_height'][2] = -11.
    rejected = np.zeros(4, dtype=bool)
    m._refresh_sediment_sampling_environment(
        partitioning_fields=('sea_water_temperature',),
        indices=np.arange(4), rejected=rejected)
    assert m.marked == [(30, 'invalid_geometry')]
    assert m.removed == []
    np.testing.assert_array_equal(rejected, [False, False, True, False])
    assert m.sampled == [10, 40]


@pytest.mark.parametrize('name,bad', [('sea_water_temperature', 60.),
                                      ('sea_water_salinity', 150.)])
@pytest.mark.parametrize('deferred', [False, True])
def test_invalid_bounded_bottom_water_sample_is_local(name, bad, deferred):
    m = GeometryFixture()
    m.required_variables = {name: {}}
    m._SEDIMENT_BOTTOM_WATER_DRIVERS = (name,)
    m._has_reader_variable = lambda field: field == name
    def sample(names, z, indices=None):
        values = np.full(m.num_elements_active(), np.nan)
        values[indices] = 12.
        values[2] = bad
        return {name: values}, {name: np.isfinite(values).astype(np.uint8)}
    m._sample_environment_isolated = sample
    if deferred:
        rejected = np.zeros(4, dtype=bool)
        m._refresh_sediment_sampling_environment(
            partitioning_fields=(name,), indices=np.arange(4), rejected=rejected)
        np.testing.assert_array_equal(rejected, [False, False, True, False])
        assert m.removed == []
    else:
        m._refresh_sediment_sampling_environment()
        assert m.removed == [(30, 'missing_data')]
        np.testing.assert_array_equal(m.elements.ID, [10, 20, 40])


def test_unresolved_nan_is_local():
    m = GeometryFixture()
    m.fields['sea_surface_height'][1] = np.nan
    m._remove_unavailable_water_column_geometry()
    assert m.removed == [(20, 'missing_data')]
    np.testing.assert_array_equal(m.elements.ID, [10, 30, 40])


@pytest.mark.parametrize('fallback', [False, True])
def test_prebuffer_marks_bad_sediment_before_strict_anchoring(monkeypatch, fallback):
    # Exercise the actual ChemicalDrift buffer and anchoring methods while
    # controlling the external BaseModel serialization boundary.
    m = GeometryFixture(stretching=True)
    m.fallback['sea_surface_height'][2] = fallback
    o = object.__new__(ChemicalDrift)
    o.elements = m.elements
    o.elements.lon = np.zeros(4)
    o.elements.lat = np.zeros(4)
    o.elements.moving = np.ones(4, dtype=int)
    o.elements.mass = np.ones(4)
    o.elements.mass_degraded = np.zeros(4)
    o.elements.mass_volatilized = np.zeros(4)
    o.elements_deactivated = []
    o.environment = SimpleNamespace()
    o.time = datetime(2023, 1, 1)
    o.num_srev = m.num_srev
    o.num_elements_active = m.num_elements_active
    o.get_config = m.get_config
    o._env_array = m._env_array
    o._environment_fallback_used_mask = m._environment_fallback_used_mask
    o._confirmed_dry_sediment_mask = m._confirmed_dry_sediment_mask
    o.deactivate_elements = m.deactivate_elements
    def states(*args, **kwargs):
        result = (np.array([1, 1, -1, 1]), {})
        return result + (np.ones(4, dtype=bool),) if kwargs.get('return_geometry') else result
    o._temporary_dry_coastline_states = states
    observed = []

    def native_buffer(self, final=False, retire=False):
        observed.append((self.elements.ID.copy(), self.elements.status.copy()))

    monkeypatch.setattr(
        next(cls for cls in ChemicalDrift.__mro__[1:]
             if 'state_to_buffer' in cls.__dict__),
        'state_to_buffer', native_buffer)
    o.state_to_buffer()
    assert m.marked == [(30, 'missing_data')]
    assert m.removed == []
    assert len(observed) == 1
    np.testing.assert_array_equal(observed[0][0], [10, 20, 30, 40])
    np.testing.assert_array_equal(observed[0][1], [0, 0, 1, 0])
    assert o._exact_mass_ledger_rows[-1][-1] == 0.


def test_missing_provenance_is_still_a_structural_error():
    m = GeometryFixture()
    m.fallback['sea_surface_height'] = None
    with pytest.raises(RuntimeError, match='geometry/provenance'):
        m._remove_unavailable_water_column_geometry()
    assert m.removed == []


def test_strict_depth_helper_is_not_relaxed():
    m = GeometryFixture()
    m.fallback['sea_surface_height'][0] = True
    with pytest.raises(ValueError, match='fallback-derived'):
        m._instantaneous_water_depth(require_surface_height=True)


@pytest.mark.parametrize('stretching', [False, True])
@pytest.mark.parametrize('recover', [False, True])
def test_native_mercury_mixed_water_level(recover, stretching):
    """Fallback elevation is usable without stretching; otherwise reject only the affected row."""
    n = 3
    o = ChemicalDrift(loglevel=30, seed=0)
    o.set_config('general:use_auto_landmask', False)
    o.set_config('chemical:compound', 'Mercury')
    o.init_chemical_compound('Mercury')
    o.set_config('chemical:dynamic_partitioning', False)
    o.set_config('chemical:transformations:volatilization', True)
    o.set_config('drift:vertical_mixing', False)
    o.set_config('drift:vertical_advection', False)
    o.set_config('drift:water_column_stretching', stretching)
    for var, value in {'land_binary_mask': 0, 'sea_water_salinity': 35,
                       'sea_water_temperature': 10, 'sea_ice_area_fraction': 0,
                       'ocean_mixed_layer_thickness': 20, 'x_wind': 7, 'y_wind': 0,
                       'x_sea_water_velocity': 0, 'y_sea_water_velocity': 0,
                       'sea_floor_depth_below_sea_level': 1000, 'spm': 5}.items():
        o.set_config('environment:constant:' + var, value)
    o.set_config('environment:fallback:sea_surface_height', 0.)
    primary = Reader({'element_ID': np.arange(n),
                      'sea_surface_height': np.array([0., np.nan, 0.])})
    primary.name = 'primary_water_level'
    o.add_reader(primary)
    if recover:
        secondary = Reader({'sea_surface_height': 0.})
        secondary.name = 'secondary_water_level'
        o.add_reader(secondary)
    o.set_config('seed:LMM_fraction', 1)
    o.set_config('seed:particle_fraction', 0)
    t0 = datetime(2023, 6, 1)
    o.seed_elements(lon=4, lat=60, z=-1, number=n, radius=0, mass=1., time=t0)
    o.run(steps=3, time_step=3600, time_step_output=3600)
    assert o.time == o.expected_end_time
    rejected = stretching and not recover
    assert o.num_elements_active() == n - int(rejected)
    np.testing.assert_array_equal(o.elements.ID, [0, 2] if rejected else [0, 1, 2])
    if rejected:
        np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
        assert o.status_categories[int(o.elements_deactivated.status[0])] == 'missing_data'
        np.testing.assert_array_equal(o.elements_deactivated.mass, [1.])
        np.testing.assert_array_equal(o.elements_deactivated.mass_volatilized, [0.])
    else:
        assert o.num_elements_deactivated() == 0
    # With no chemical mass sink other than volatilization, remaining plus
    # removed inventory and cumulative volatilized mass close the ledger.
    total = sum(np.asarray(pool.mass, dtype=float).sum() +
                np.asarray(pool.mass_volatilized, dtype=float).sum()
                for pool in (o.elements, o.elements_deactivated) if len(pool))
    assert total == pytest.approx(float(n), abs=1e-6)
    assert np.all(o.elements.mass_volatilized > 0.)
    # All surviving rows see identical zero elevation and the same rate.
    np.testing.assert_allclose(o.elements.mass_volatilized,
                               o.elements.mass_volatilized[0], rtol=0., atol=1e-10)


def test_debug_logging_after_local_geometry_exhaustion(caplog):
    """Complete local rejection must not cause an empty-array debug reduction."""
    t0 = datetime(2023, 6, 1)

    class DepthReader(Reader):
        def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
            values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
            if time >= t0 + timedelta(hours=2) and 'sea_floor_depth_below_sea_level' in values:
                values['sea_floor_depth_below_sea_level'][:] = np.nan
            return values

    o = ChemicalDrift(loglevel=10, seed=0)
    o.set_config('general:use_auto_landmask', False)
    o.set_config('chemical:compound', 'Mercury')
    o.init_chemical_compound('Mercury')
    o.set_config('chemical:dynamic_partitioning', False)
    o.set_config('chemical:transformations:volatilization', True)
    o.set_config('drift:vertical_mixing', False)
    o.set_config('drift:vertical_advection', False)
    o.set_config('drift:water_column_stretching', False)
    o.set_config('seed:LMM_fraction', 1)
    o.set_config('seed:particle_fraction', 0)
    for var, value in {'land_binary_mask': 0, 'sea_water_salinity': 35,
                       'sea_water_temperature': 10, 'sea_surface_height': 0,
                       'ocean_mixed_layer_thickness': 20, 'x_wind': 7, 'y_wind': 0,
                       'x_sea_water_velocity': 0, 'y_sea_water_velocity': 0,
                       'spm': 5}.items():
        o.set_config('environment:constant:' + var, value)
    o.add_reader(DepthReader({'sea_floor_depth_below_sea_level': 1000.}))
    o.seed_elements(lon=4, lat=60, z=-1, number=2, radius=0, mass=1., time=t0)
    from opendrift.errors import MissingDataExhaustionError
    with pytest.raises(MissingDataExhaustionError):
        o.run(steps=4, time_step=3600, time_step_output=3600)
    assert o.num_elements_active() == 0
    np.testing.assert_array_equal(o.elements_deactivated.ID, [0, 1])
    assert np.all(o.elements_deactivated.status == o.status_categories.index('missing_data'))
    np.testing.assert_allclose(o.elements_deactivated.mass + o.elements_deactivated.mass_volatilized,
                               1., rtol=0., atol=1e-6)
    assert o.time == t0 + timedelta(hours=3)
    assert 'missing_data_exhaustion' in caplog.text
    assert 'zero-size array to reduction operation' not in caplog.text
    assert 'arrays used as indices must be of integer' not in caplog.text
    assert not o.env.discarded_readers
    assert all(reader.number_of_fails == 0 for reader in o.env.readers.values())
