"""Intermediate currents require reader data or an authorized fallback."""
from datetime import datetime, timedelta

import numpy as np
import pytest
from pyproj import Geod

from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.models.oceandrift import OceanDrift
from opendrift.readers.reader_constant import Reader

T0 = datetime(2023, 6, 1)


class StageGap(Reader):
    def __init__(self, stage, component):
        super().__init__({'x_sea_water_velocity': .01, 'y_sea_water_velocity': 0.})
        self.name = 'stage_current'
        self.stage, self.component = stage, component
        self.half = self.end = 0
        self.samples = []

    def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
        values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
        if 'x_sea_water_velocity' not in values:
            return values
        stage = 0
        if time == T0 + timedelta(minutes=30):
            self.half += 1
            stage = 1 + self.half
        elif time == T0 + timedelta(hours=1):
            self.end += 1
            stage = 4 if self.end == 1 else 0
        self.samples.append((stage, np.asarray(x).copy()))
        if stage == self.stage and stage != 0:
            values[self.component][np.asarray(x) > 4.5] = np.nan
        return values


def make_model(model, scheme, fallback, reader, recover=False):
    o = model(loglevel=50, seed=0)
    if model is ChemicalDrift:
        o.set_config('chemical:compound', 'Mercury')
        o.init_chemical_compound('Mercury')
        for k, v in {'chemical:dynamic_partitioning': False,
                     'chemical:transformations:volatilization': False,
                     'chemical:sediment:enable_deposition': False,
                     'chemical:sediment:enable_resuspension': False,
                     'seed:LMM_fraction': 1, 'seed:particle_fraction': 0}.items():
            o.set_config(k, v)
    for k, v in {'general:use_auto_landmask': False, 'general:coastline_action': 'none',
                 'seed:ocean_only': False, 'drift:vertical_mixing': False,
                 'drift:vertical_advection': False, 'drift:water_column_stretching': False,
                 'drift:advection_scheme': scheme}.items():
        o.set_config(k, v)
    constants = {'land_binary_mask': 0, 'sea_water_temperature': 10.,
                 'sea_water_salinity': 35., 'sea_floor_depth_below_sea_level': 100.,
                 'sea_surface_height': 0., 'ocean_mixed_layer_thickness': 20.,
                 'spm': 5., 'x_wind': 0., 'y_wind': 0.}
    for name, value in constants.items():
        if name in o.required_variables:
            o.set_config('environment:constant:' + name, value)
    for name in ('x_sea_water_velocity', 'y_sea_water_velocity'):
        o.set_config('environment:fallback:' + name, fallback)
    o.add_reader(reader)
    if recover:
        secondary = Reader({'x_sea_water_velocity': .01, 'y_sea_water_velocity': 0.})
        secondary.name = 'secondary_current'
        o.add_reader(secondary)
    return o


@pytest.mark.parametrize('model', [ChemicalDrift, OceanDrift])
@pytest.mark.parametrize('scheme,stage,weight', [
    ('runge-kutta', 2, 1.), ('runge-kutta4', 2, 2/6),
    ('runge-kutta4', 3, 2/6), ('runge-kutta4', 4, 1/6),
])
@pytest.mark.parametrize('policy', ['missing', 'fallback', 'secondary'])
def test_stage_current_gap(model, scheme, stage, weight, policy):
    reader = StageGap(stage, 'x_sea_water_velocity')
    fallback = 0. if policy == 'fallback' else None
    o = make_model(model, scheme, fallback, reader, recover=policy == 'secondary')
    kwargs = {'mass': 1.} if model is ChemicalDrift else {}
    o.seed_elements(lon=[4., 5.], lat=[60., 60.], z=-1., number=2,
                    radius=0, time=T0, **kwargs)
    o.run(steps=3, time_step=3600, time_step_output=3600)
    assert o.time == o.expected_end_time
    rejected = policy == 'missing'
    np.testing.assert_array_equal(o.elements.ID, [0] if rejected else [0, 1])
    geod = Geod(ellps='WGS84')
    lon, lat = np.array([4., 5.]), np.array([60., 60.])
    for step in range(3):
        distance = 36. * (1.-weight) if step == 0 and policy == 'fallback' else 36.
        lon, lat, _ = geod.fwd(lon, lat, [90., 90.], [36., distance])
    np.testing.assert_allclose(o.elements.lon, lon[:len(o.elements)], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(o.elements.lat, lat[:len(o.elements)], atol=1e-8, rtol=0.)
    if rejected:
        np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
        status = o.status_categories.index('missing_data')
        np.testing.assert_array_equal(o.elements_deactivated.status, [status])
        np.testing.assert_allclose(o.elements_deactivated.lon, [5.], atol=1e-10, rtol=0.)
        np.testing.assert_allclose(o.elements_deactivated.lat, [60.], atol=1e-10, rtol=0.)
        assert o.result.status.sel(trajectory=1).isel(time=1).item() == status
        if scheme == 'runge-kutta4':
            for k, positions in reader.samples:
                if stage < k <= 4:
                    assert np.all(positions < 4.5)
    else:
        assert o.num_elements_deactivated() == 0
    if model is ChemicalDrift:
        for pool in (o.elements, o.elements_deactivated):
            if len(pool):
                np.testing.assert_array_equal(pool.mass, np.ones(len(pool)))
                np.testing.assert_array_equal(pool.specie, np.full(len(pool), o.num_lmm))
    assert not o.env.discarded_readers


@pytest.mark.parametrize('scheme', ['runge-kutta', 'runge-kutta4'])
def test_y_current_gap_and_nonadvecting_particles(scheme):
    reader = StageGap(2, 'y_sea_water_velocity')
    o = make_model(OceanDrift, scheme, None, reader)
    o.seed_elements(lon=[4., 5., 6., 7.], lat=[60.]*4, z=-1., number=4,
                    radius=0, time=T0, current_drift_factor=[1., 1., 0., 1.],
                    moving=[1, 1, 1, 0])
    o.run(steps=3, time_step=3600, time_step_output=3600)
    assert o.time == o.expected_end_time
    np.testing.assert_array_equal(o.elements.ID, [0, 2, 3])
    np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
    np.testing.assert_allclose(o.elements.lon[1:], [6., 7.], atol=1e-10, rtol=0.)
    np.testing.assert_allclose(o.elements.lat[1:], [60., 60.], atol=1e-10, rtol=0.)
    assert o.elements_deactivated.status[0] == o.status_categories.index('missing_data')


@pytest.mark.parametrize('model', [ChemicalDrift, OceanDrift])
def test_all_intermediate_currents_missing_with_future_release(model):
    reader = StageGap(2, 'x_sea_water_velocity')
    o = make_model(model, 'runge-kutta4', None, reader)
    kwargs = {'mass': 1.} if model is ChemicalDrift else {}
    o.seed_elements(lon=[5., 6.], lat=[60., 60.], z=-1., number=2,
                    radius=0, time=T0, **kwargs)
    o.seed_elements(lon=4., lat=60., z=-1., number=1, radius=0,
                    time=T0 + timedelta(hours=2), **kwargs)
    o.run(steps=4, time_step=3600, time_step_output=3600)
    assert o.time == o.expected_end_time
    assert reader.half == 1  # No subsequent intermediate query for an empty cohort.
    np.testing.assert_array_equal(o.elements.ID, [2])
    np.testing.assert_array_equal(o.elements_deactivated.ID, [0, 1])
    status = o.status_categories.index('missing_data')
    np.testing.assert_array_equal(o.elements_deactivated.status, [status, status])
    np.testing.assert_allclose(o.elements_deactivated.lon, [5., 6.], atol=1e-10, rtol=0.)
    np.testing.assert_array_equal(o.result.status.sel(trajectory=[0, 1]).isel(time=1),
                                  [status, status])
    if model is ChemicalDrift:
        np.testing.assert_array_equal(o.elements.mass, [1.])
        np.testing.assert_array_equal(o.elements_deactivated.mass, [1., 1.])
