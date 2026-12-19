"""Final-time landmask gaps use normal particle-local retirement."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.models.oceandrift import OceanDrift
from opendrift.readers.reader_constant import Reader

T0 = datetime(2023, 6, 1)


class FinalMask(Reader):
    def __init__(self, gap):
        super().__init__({'land_binary_mask': 0.})
        self.gap = gap
        self.name = 'final_gap' if gap else 'final_complete'

    def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
        values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
        if self.gap and time == T0 + timedelta(hours=3) and 'land_binary_mask' in values:
            values['land_binary_mask'][np.asarray(x) > 4.5] = np.nan
        return values


@pytest.mark.parametrize('model,stretching', [(OceanDrift, False),
                         (ChemicalDrift, False), (ChemicalDrift, True)])
@pytest.mark.parametrize('action', ['stranding', 'previous'])
@pytest.mark.parametrize('recovery', ['missing', 'fallback', 'reader'])
@pytest.mark.parametrize('mode', ['normal', 'canonical', 'intermediate'])
def test_final_landmask_gap(model, stretching, action, recovery, mode):
    o = model(loglevel=50, seed=0)
    for key, value in {'general:use_auto_landmask': False,
                       'general:coastline_action': action,
                       'seed:ocean_only': False, 'drift:vertical_mixing': False,
                       'drift:vertical_advection': False}.items():
        o.set_config(key, value)
    kwargs = {}
    if model is ChemicalDrift:
        o.set_config('chemical:compound', 'Mercury')
        o.init_chemical_compound('Mercury')
        for key, value in {'chemical:dynamic_partitioning': False,
                           'chemical:transformations:volatilization': False,
                           'chemical:sediment:enable_deposition': False,
                           'chemical:sediment:enable_resuspension': False,
                           'seed:LMM_fraction': 1, 'seed:particle_fraction': 0,
                           'drift:water_column_stretching': stretching}.items():
            o.set_config(key, value)
        kwargs['mass'] = [1., 2.]
    for name, value in {'x_sea_water_velocity': 0., 'y_sea_water_velocity': 0.,
                        'sea_floor_depth_below_sea_level': 100.,
                        'sea_surface_height': 0., 'sea_water_temperature': 10.,
                        'sea_water_salinity': 35., 'spm': 5.}.items():
        if name in o.required_variables:
            o.set_config('environment:constant:' + name, value)
    o.set_config('environment:fallback:land_binary_mask', 0. if recovery == 'fallback' else None)
    o.add_reader(FinalMask(True))
    if recovery == 'reader':
        o.add_reader(FinalMask(False))
    o.seed_elements(lon=[4., 5.], lat=[60., 60.], z=-1., radius=0,
                    number=2, time=T0, **kwargs)
    o.run(steps=3, time_step=3600, time_step_output=3600,
          canonical_final_checkpoint=(mode == 'canonical'),
          intermediate_simulation=(mode != 'normal'),
          stop_on_error=True)
    assert o.time == o.expected_end_time
    # Non-stretching ChemicalDrift defers an intermediate coastline phase;
    # stretching also qualifies mandatory geometry at its checkpoint.
    checked = (mode == 'normal' or stretching or
               (model is OceanDrift and mode == 'canonical'))
    missing = recovery == 'missing' and checked
    np.testing.assert_array_equal(o.elements.ID, [0] if missing else [0, 1])
    np.testing.assert_array_equal(o.result.status.sel(trajectory=1).isel(time=slice(0, -1)), [0, 0, 0])
    if missing:
        np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
        status = o.status_categories.index('missing_data')
        np.testing.assert_array_equal(o.elements_deactivated.status, [status])
        assert o.result.status.sel(trajectory=1).isel(time=-1).item() == status
        assert o.elements_deactivated.lon[0] == 5.
        assert o.elements_deactivated.lat[0] == 60.
    else:
        assert o.num_elements_deactivated() == 0
        assert o.result.status.sel(trajectory=1).isel(time=-1).item() == 0
    if model is ChemicalDrift:
        for pool in (o.elements, o.elements_deactivated):
            if len(pool):
                np.testing.assert_array_equal(pool.mass, np.asarray(pool.ID) + 1.)
                np.testing.assert_array_equal(pool.specie, np.full(len(pool), o.num_lmm))
        np.testing.assert_array_equal(o.result.mass.isel(time=-1), [1., 2.])
        if stretching:
            state = o._read_stranded_restart_sidecar(o.result, -1)
            assert state['initial'] == 3.
            assert state['fields']['mass'] == (2. if missing else 0.)
            assert len(state['records']) == int(missing)
            if missing:
                record = state['records'][0]
                assert record['id'] == 1 and record['reason'] == 'missing_data'
                assert record['specie'] == o.num_lmm
                assert float.fromhex(record['fields']['mass']) == 2.
            if mode == 'canonical':
                live = o.result.sel(trajectory=o.elements.ID)
                exact = o._read_exact_restart_mass_state(live, -1)
                np.testing.assert_array_equal(exact['identifiers'], o.elements.ID)
                np.testing.assert_array_equal(exact['fields']['mass'], o.elements.mass)


@pytest.mark.parametrize('mode', ['normal', 'canonical'])
def test_confirmed_dry_sediment_does_not_require_final_static_mask(mode):
    class DryGeometry(Reader):
        def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
            v = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
            if 'wetdry_state' in v and time == T0 + timedelta(hours=3):
                v['wetdry_state'][np.asarray(x) > 5.5] = 0.
            return v

    o = ChemicalDrift(loglevel=50, seed=0)
    o.set_config('chemical:compound', 'Mercury')
    o.init_chemical_compound('Mercury')
    for key, value in {'general:use_auto_landmask': False,
                       'general:coastline_action': 'stranding',
                       'seed:ocean_only': False, 'drift:vertical_mixing': False,
                       'drift:vertical_advection': False,
                       'drift:water_column_stretching': True,
                       'chemical:dynamic_partitioning': False,
                       'chemical:transformations:volatilization': False,
                       'chemical:sediment:enable_deposition': False,
                       'chemical:sediment:enable_resuspension': False}.items():
        o.set_config(key, value)
    for name, value in {'x_sea_water_velocity': 0., 'y_sea_water_velocity': 0.,
                        'sea_water_temperature': 10., 'sea_water_salinity': 35.,
                        'spm': 5.}.items():
        o.set_config('environment:constant:' + name, value)
    o.add_reader(DryGeometry({'sea_floor_depth_below_sea_level': 100.,
                              'sea_surface_height': 0., 'wetdry_state': 1.}))
    o.add_reader(FinalMask(True))
    o.init_species()
    o.init_transfer_rates()
    o.seed_elements(lon=[4., 5., 6.], lat=[60.]*3, z=[-1., -1., -100.],
                    number=3, time=T0, radius=0, mass=[1., 2., 3.],
                    specie=[o.num_lmm, o.num_lmm, o.num_srev], moving=[1, 1, 0])
    o.run(steps=3, time_step=3600, time_step_output=3600,
          canonical_final_checkpoint=(mode == 'canonical'),
          intermediate_simulation=(mode == 'canonical'), stop_on_error=True)
    assert o.time == o.expected_end_time
    np.testing.assert_array_equal(o.elements.ID, [0, 2])
    np.testing.assert_array_equal(o.elements.mass, [1., 3.])
    np.testing.assert_array_equal(o.elements.specie, [o.num_lmm, o.num_srev])
    assert o.elements.moving[1] == 0 and o.elements.z[1] == -100.
    np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
    assert o.status_categories[int(o.elements_deactivated.status[0])] == 'missing_data'
    assert o.result.status.sel(trajectory=2).isel(time=-1).item() == 0
    assert o.result.status.sel(trajectory=1).isel(time=-1).item() == o.elements_deactivated.status[0]
    state = o._read_stranded_restart_sidecar(o.result, -1)
    assert state['initial'] == 6. and state['fields']['mass'] == 2.
