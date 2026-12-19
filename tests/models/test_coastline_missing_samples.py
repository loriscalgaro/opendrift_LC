"""A missing supplied-landmask sample must not abort other trajectories."""
from datetime import datetime

import numpy as np
import pytest
from pyproj import Geod

from opendrift.models.basemodel import coastline_crossing
from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.models.oceandrift import OceanDrift
from opendrift.readers.reader_constant import Reader

T0 = datetime(2023, 6, 1)


class Coast(Reader):
    def __init__(self, gap):
        super().__init__({'land_binary_mask': 0.})
        self.gap = gap
        self.name = 'coast_gap' if gap else 'coast_complete'

    def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
        values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
        if 'land_binary_mask' in values:
            x, y = np.asarray(x), np.asarray(y)
            mask = (x >= 4.05).astype(float)
            if self.gap:
                mask[(y > 60.5) & (x > 4.02) & (x < 4.04)] = np.nan
            values['land_binary_mask'] = mask
        return values


@pytest.mark.parametrize('model,stretching', [(OceanDrift, False),
                         (ChemicalDrift, False), (ChemicalDrift, True)])
@pytest.mark.parametrize('action', ['stranding', 'previous'])
@pytest.mark.parametrize('recovery', ['missing', 'reader', 'fallback'])
def test_local_coastline_gap(model, stretching, action, recovery):
    o = model(loglevel=50, seed=0)
    for key, value in {'general:use_auto_landmask': False,
                       'general:coastline_action': action,
                       'general:coastline_crossing_use_supplied_landmask': True,
                       'general:coastline_approximation_precision': .002,
                       'seed:ocean_only': False,
                       'drift:vertical_mixing': False,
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
        kwargs['mass'] = [1., 2., 3.]
    for name, value in {'x_sea_water_velocity': 1., 'y_sea_water_velocity': 0.,
                        'sea_floor_depth_below_sea_level': 100.,
                        'sea_surface_height': 0., 'sea_water_temperature': 10.,
                        'sea_water_salinity': 35., 'spm': 5.}.items():
        if name in o.required_variables and not (stretching and name in (
                'sea_floor_depth_below_sea_level', 'sea_surface_height')):
            o.set_config('environment:constant:' + name, value)
    if stretching:
        class WetGeometry(Reader):
            pass
        o.add_reader(WetGeometry({'sea_floor_depth_below_sea_level': 100.,
                                  'sea_surface_height': 0.}))
    o.set_config('environment:fallback:land_binary_mask', 0. if recovery == 'fallback' else None)
    o.add_reader(Coast(True))
    if recovery == 'reader':
        o.add_reader(Coast(False))
    o.seed_elements(lon=[4., 4., 3.], lat=[60., 61., 60.], z=-1.,
                    radius=0, number=3, time=T0, **kwargs)
    o.run(steps=2, time_step=3600, time_step_output=3600, stop_on_error=True)
    assert o.time == o.expected_end_time
    expected_active = ([2] if action == 'stranding' else
                       [0, 2] if recovery == 'missing' else [0, 1, 2])
    np.testing.assert_array_equal(o.elements.ID, expected_active)
    retired = dict(zip(o.elements_deactivated.ID, o.elements_deactivated.status))
    if recovery == 'missing':
        assert o.status_categories[int(retired[1])] == 'missing_data'
        i = np.flatnonzero(o.elements_deactivated.ID == 1)[0]
        assert o.elements_deactivated.lon[i] == 4.
        assert o.elements_deactivated.lat[i] == 61.
        assert o.result.status.sel(trajectory=1).isel(time=1).item() == retired[1]
    if action == 'stranding':
        assert o.status_categories[int(retired[0])] == 'stranded'
        if recovery != 'missing':
            assert o.status_categories[int(retired[1])] == 'stranded'
        assert all(o.elements_deactivated.lon[np.isin(o.elements_deactivated.ID, [0])] >= 4.05)
    else:
        assert np.all(o.elements.lon[np.isin(o.elements.ID, [0, 1])] < 4.05)
    geod = Geod(ellps='WGS84')
    lon, lat = 3., 60.
    for _ in range(2):
        lon, lat, _ = geod.fwd(lon, lat, 90., 3600.)
    i = np.flatnonzero(o.elements.ID == 2)[0]
    np.testing.assert_allclose([o.elements.lon[i], o.elements.lat[i]], [lon, lat], atol=1e-8, rtol=0.)
    if model is ChemicalDrift:
        for pool in (o.elements, o.elements_deactivated):
            if len(pool):
                np.testing.assert_array_equal(pool.mass, np.asarray(pool.ID) + 1.)
                np.testing.assert_array_equal(pool.specie, np.full(len(pool), o.num_lmm))


@pytest.mark.parametrize('allow_missing', [False, True])
@pytest.mark.parametrize('response', ['shape', 'size', 'nonbinary', 'no_land'])
def test_structural_crossing_errors_remain_fatal(response, allow_missing):
    def provider(x, y):
        if response == 'shape':
            return np.ones((len(x), 1))
        if response == 'size':
            return np.ones(len(x) - 1)
        return np.full(len(x), 2. if response == 'nonbinary' else 0.)
    with pytest.raises(ValueError):
        coastline_crossing([0.], [0.], [1.], [0.], .25, mask_provider=provider,
                           allow_missing=allow_missing)


def test_missing_direct_crossing_remains_explicit():
    with pytest.raises(ValueError):
        coastline_crossing([0.], [0.], [1.], [0.], .25,
                           mask_provider=lambda x, y: np.full(len(x), np.nan))


@pytest.mark.parametrize('land_side', [True, False])
def test_masked_crossing_in_bounded_batches(land_side):
    calls = []
    def provider(x, y):
        calls.append(len(x))
        # Finite underlying payload in a masked cell must not be trusted.
        return np.ma.array((x >= .5).astype(float),
                           mask=(y == 0.) & (x > .2) & (x < .3))
    lon, lat = coastline_crossing([0., 0.], [0., 1.], [1., 1.], [0., 1.],
                                 1.e-5, land_side=land_side, mask_provider=provider,
                                 allow_missing=True)
    assert np.isnan(lon[0]) and np.isnan(lat[0])
    expected = .5 if land_side else .49999
    np.testing.assert_allclose(lon[1], expected, atol=1e-12, rtol=0.)
    assert lat[1] == 1.
    assert len(calls) >= 4 and max(calls) <= 100000
