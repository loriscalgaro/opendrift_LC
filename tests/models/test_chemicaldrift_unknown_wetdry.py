"""Local UNKNOWN wet/dry rejection and native terminal-slot integrity."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.models.basemodel.environment import Environment

H = 'sea_floor_depth_below_sea_level'
ETA = 'sea_surface_height'
STATE = 'wetdry_state'
FIELDS = (H, ETA, STATE)


def fixture(*, states=(1, -1, 0, -1), provenance=1):
    """Use actual model classification, status and terminal-record methods.

    Only the external sample and element-store compaction are controlled.
    """
    o = object.__new__(ChemicalDrift)
    o.num_srev, o.num_lmm = 2, 0
    ids = np.array([10, 20, 30, 40])
    fields = dict(ID=ids.copy(), status=np.zeros(4, dtype=int),
                  specie=np.array([2, 2, 2, 0]), moving=np.ones(4, dtype=int),
                  lon=np.full(4, 4.), lat=np.full(4, 60.),
                  z=np.array([-8., -8., -3., -1.]),
                  mass=np.array([2., 3., 5., 7.]),
                  mass_degraded=np.zeros(4), mass_volatilized=np.zeros(4))
    o.elements = SimpleNamespace(**fields, variables=dict.fromkeys(fields))
    o.num_elements_active = lambda: len(o.elements.ID)
    o.num_elements_scheduled = lambda: 0
    o.get_config = lambda name: {'drift:water_column_stretching': True}[name]
    o.status_categories = ['active', 'missing_data', 'invalid_geometry']
    o.time = datetime(2026, 1, 1)
    o.time_step = timedelta(seconds=60)
    times = np.array([o.time, o.time + o.time_step], dtype='datetime64[ns]')
    o.result = xr.Dataset({name: (('trajectory', 'time'), np.full((4, 2), np.nan))
                           for name in ('status', 'mass', 'z', 'specie')},
                          coords={'trajectory': ids, 'time': times})
    o.environment = np.rec.fromarrays([np.full(4, 10.), np.zeros(4),
                                      np.array(states, dtype=float)], names=FIELDS)
    o.environment_profiles = {'z': np.array([0., -10.]),
                              'sea_water_temperature': np.full((2, 4), 10.)}
    o.environment_previous = xr.Dataset(coords={'trajectory': ids})
    o._sediment_bottom_water_values = {'sea_water_temperature': np.arange(4.)}
    o.env = object.__new__(Environment)
    mgr = o.env
    mgr.priority_list = {name: ['source'] for name in FIELDS}
    mgr.last_environment_provenance = {name: np.full(4, provenance, dtype=np.uint8)
                                       for name in FIELDS}
    mgr.last_environment_profile_provenance = {
        'sea_water_temperature': np.ones((2, 4), dtype=np.uint8)}
    mgr.last_environment_provenance_sources = {name: ('source',) for name in FIELDS}
    mgr.last_environment_source_available = dict.fromkeys(FIELDS, True)
    mgr.last_environment_provenance_time = o.time
    o._env_array = lambda name, fallback=None, idx=None: (
        o.environment[name] if idx is None else o.environment[name][idx])
    o.removed = []
    def remove():
        keep = o.elements.status == 0
        o.removed.extend(zip(o.elements.ID[~keep], o.elements.mass[~keep]))
        for name in o.elements.variables:
            setattr(o.elements, name, getattr(o.elements, name)[keep])
        o.environment = o.environment[keep]
        mgr.filter_last_environment_provenance(keep)
        for name in o.environment_profiles:
            if name != 'z':
                o.environment_profiles[name] = o.environment_profiles[name][:, keep]
    o.remove_deactivated_elements = remove
    def sample(names, time, **kwargs):
        assert set(names) == set(FIELDS)
        # Return fresh arrays and fresh provenance, as the real manager does.
        values = o.environment.copy()
        values[H] = 12.
        mgr.last_environment_provenance = {
            name: np.full(len(values), provenance, dtype=np.uint8) for name in names}
        mgr.last_environment_profile_provenance = {}
        mgr.last_environment_provenance_time = time
        return values, None, np.zeros(len(values), dtype=bool)
    mgr.get_environment = sample
    return o


def test_update_unknown_wetdry_removes_only_affected_sediment():
    o = fixture()
    assert o._anchor_sediment_to_instantaneous_bed() == 1
    np.testing.assert_array_equal(o.elements.ID, [10, 30, 40])
    np.testing.assert_array_equal(o.elements.z, [-10., -3., -1.])
    np.testing.assert_array_equal(o.elements.moving, [0, 0, 1])
    assert o.removed == [(20, 3.)]
    np.testing.assert_array_equal(o.environment_previous.trajectory, [10, 30, 40])
    np.testing.assert_array_equal(o._sediment_bottom_water_values['sea_water_temperature'], [0., 2., 3.])
    assert o.environment_profiles['sea_water_temperature'].shape == (2, 3)
    assert o.result.status.sel(trajectory=20).isel(time=1).item() == 1
    assert o.result.mass.sel(trajectory=20).isel(time=1).item() == 3.
    assert o.elements.mass.sum() + sum(m for _, m in o.removed) == 17.


def test_buffer_unknown_wetdry_marks_without_compaction():
    o = fixture()
    assert o._anchor_sediment_to_instantaneous_bed(defer_removal=True) == 1
    np.testing.assert_array_equal(o.elements.ID, [10, 20, 30, 40])
    np.testing.assert_array_equal(o.elements.status, [0, 1, 0, 0])
    np.testing.assert_array_equal(o.elements.z, [-10., -8., -3., -1.])
    np.testing.assert_array_equal(o.elements.moving, [0, 0, 0, 1])
    assert not o.removed


def test_final_unknown_wetdry_preserves_terminal_mass_and_slot():
    o = fixture()
    o.time += o.time_step
    o._qualify_final_checkpoint_geometry()
    assert o._anchor_sediment_to_instantaneous_bed() == 1
    np.testing.assert_array_equal(o.elements.ID, [10, 30, 40])
    np.testing.assert_array_equal(o.elements.z, [-12., -3., -1.])
    assert o.result.status.sel(trajectory=20, time=o.time).item() == 1
    assert o.result.mass.sel(trajectory=20, time=o.time).item() == 3.
    assert o.result.status.sel(trajectory=20).isel(time=0).isnull().item()
    assert o.elements.mass.sum() + sum(m for _, m in o.removed) == 17.


def test_incomplete_final_interval_remains_fatal_before_removal():
    o = fixture()
    o.time += timedelta(seconds=30)
    with pytest.raises(RuntimeError, match='native output slot'):
        o._qualify_final_checkpoint_geometry()
    np.testing.assert_array_equal(o.elements.ID, [10, 20, 30, 40])
    np.testing.assert_array_equal(o.elements.status, 0)
    assert not o.removed
    assert o.result.status.isnull().all().item()


@pytest.mark.parametrize('final', [False, True])
def test_unverified_geometry_remains_fatal(final):
    # A missing physical source must not be reclassified as a local UNKNOWN.
    o = fixture(provenance=Environment.PROVENANCE_CONSTANT)
    with pytest.raises(ValueError, match='Unknown wet/dry geometry'):
        if final:
            o._qualify_final_checkpoint_geometry()
        else:
            o._anchor_sediment_to_instantaneous_bed()
    assert not o.removed
    np.testing.assert_array_equal(o.elements.status, 0)


def test_all_selected_sediment_unknown():
    o = fixture(states=(-1, -1, -1, -1))
    o.elements.specie[:] = o.num_srev
    assert o._anchor_sediment_to_instantaneous_bed() == 0
    assert o.num_elements_active() == 0
    assert sum(m for _, m in o.removed) == 17.
    np.testing.assert_array_equal(o.result.status.isel(time=1), 1.)


def test_valid_wet_and_dry_states_unchanged():
    o = fixture(states=(1, 1, 0, 1))
    assert o._anchor_sediment_to_instantaneous_bed() == 2
    np.testing.assert_array_equal(o.elements.z, [-10., -10., -3., -1.])
    np.testing.assert_array_equal(o.elements.moving, [0, 0, 0, 1])
    assert not o.removed


def test_misaligned_provenance_remains_fatal():
    o = fixture()
    o.env.last_environment_provenance[STATE] = np.ones(3, dtype=np.uint8)
    with pytest.raises(RuntimeError, match='provenance misaligned'):
        o._anchor_sediment_to_instantaneous_bed()
    assert not o.removed


def test_update_realigns_transport_depths_after_deposition():
    """The real update orchestrator must filter the original depth snapshot."""
    o = fixture()
    o.elements.specie[1] = o.num_lmm  # UNKNOWN is not a sediment state yet.
    cfg = {'drift:water_column_stretching': True,
           'chemical:transfer_setup': 'metals',
           'chemical:transformations:volatilization': False,
           'chemical:dynamic_partitioning': False,
           'drift:vertical_mixing': True, 'drift:vertical_advection': False,
           'general:seafloor_action': 'none'}
    o.get_config = cfg.__getitem__
    o.nspecies, o.name_species = 3, ['dissolved', 'particle', 'sediment']
    o.expected_end_time = o.time + 5*o.time_step
    o._handle_temporary_dry_coastline = lambda **kw: np.ones(o.num_elements_active(), dtype=bool)
    o._oxygen_permeability_dispersion_active = lambda: False
    for name in ('_ensure_doc_spm_reader_dimensions_current', '_ensure_seabed_sources_current',
                 'water_column_stretching', '_validate_active_water_column_bounds',
                 '_refresh_poststretch_native_scalar_environment',
                 '_refresh_poststretch_native_doc_spm', '_refresh_sediment_sampling_environment',
                 '_resolve_new_sediment_diameter', '_apply_mapped_fOC_to_new_elements',
                 'update_terminal_velocity', 'vertical_mixing', 'advect_ocean_current',
                 '_refresh_postadvection_geometry_at_new_position'):
        setattr(o, name, lambda *args, **kwargs: None)
    def deposit():
        o.elements.specie[o.elements.ID == 20] = o.num_srev
    o.bed_exchange = deposit
    seen = []
    def transport(previous_z):
        seen.append((o.elements.ID.copy(), previous_z.copy()))
    o._refresh_postmix_native_transport_at_current_depth = transport
    o.update()
    assert o.removed == [(20, 3.)]
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0][0], [10, 30, 40])
    np.testing.assert_array_equal(seen[0][1], [-10., -3., -1.])
