"""Post-transport elevation follows the configured geometry requirement."""
from datetime import datetime

import numpy as np
import pytest
from pyproj import Geod

from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.readers.reader_constant import Reader


@pytest.mark.parametrize('stretching,fallback,recover,field,rejected', [
    (False, 0., False, 'sea_surface_height', False),
    (False, None, False, 'sea_surface_height', True),
    (False, 0., True, 'sea_surface_height', False),
    (True, 0., False, 'sea_surface_height', True),
    (True, 0., True, 'sea_surface_height', False),
    (False, 10000., False, 'sea_floor_depth_below_sea_level', True),
])
def test_moving_mercury_geometry(stretching, fallback, recover, field, rejected):
    """The gap is encountered only after the first horizontal move."""
    class Gap(Reader):
        def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
            values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
            if field in values:
                values[field][np.asarray(x) > 5.0003] = np.nan
            return values

    t0 = datetime(2023, 6, 1)
    o = ChemicalDrift(loglevel=50, seed=0)
    o.set_config('chemical:compound', 'Mercury')
    o.init_chemical_compound('Mercury')
    for key, value in {
        'general:use_auto_landmask': False, 'general:coastline_action': 'none',
        'seed:ocean_only': False, 'chemical:dynamic_partitioning': False,
        'chemical:transformations:volatilization': True,
        'chemical:sediment:enable_deposition': False,
        'chemical:sediment:enable_resuspension': False,
        'drift:vertical_mixing': False, 'drift:vertical_advection': False,
        'drift:water_column_stretching': stretching,
        'seed:LMM_fraction': 1, 'seed:particle_fraction': 0,
    }.items():
        o.set_config(key, value)
    constants = {'land_binary_mask': 0, 'sea_water_salinity': 35.,
                 'sea_water_temperature': 10., 'sea_ice_area_fraction': 0.,
                 'ocean_mixed_layer_thickness': 20., 'x_wind': 7., 'y_wind': 0.,
                 'x_sea_water_velocity': .01, 'y_sea_water_velocity': 0.,
                 'sea_floor_depth_below_sea_level': 100., 'sea_surface_height': 0.,
                 'spm': 5.}
    actual = constants.pop(field)
    for name, value in constants.items():
        o.set_config('environment:constant:' + name, value)
    o.set_config('environment:fallback:' + field, fallback)
    primary = Gap({field: actual}); primary.name = 'primary_geometry'
    o.add_reader(primary)
    if recover:
        secondary = Reader({field: actual}); secondary.name = 'secondary_geometry'
        o.add_reader(secondary)
    o.seed_elements(lon=[4., 5.], lat=[60., 60.], z=-1., number=2,
                    mass=1., radius=0, time=t0)
    o.run(steps=3, time_step=3600, time_step_output=3600)
    assert o.time == o.expected_end_time
    np.testing.assert_array_equal(o.elements.ID, [0] if rejected else [0, 1])
    geod = Geod(ellps='WGS84')
    lon, lat = np.array([4., 5.]), np.array([60., 60.])
    for _ in range(3):
        lon, lat, _ = geod.fwd(lon, lat, [90., 90.], [36., 36.])
    np.testing.assert_allclose(o.elements.lon, lon[:len(o.elements)], atol=1e-8, rtol=0.)
    np.testing.assert_allclose(o.elements.lat, lat[:len(o.elements)], atol=1e-8, rtol=0.)
    assert np.all(o.elements.mass_volatilized > 0.)
    if rejected:
        np.testing.assert_array_equal(o.elements_deactivated.ID, [1])
        status = o.status_categories.index('missing_data')
        np.testing.assert_array_equal(o.elements_deactivated.status, [status])
        assert o.result.status.sel(trajectory=1).isel(time=1).item() == status
        assert o.elements_deactivated.mass_volatilized[0] > 0.
    else:
        assert o.num_elements_deactivated() == 0
        np.testing.assert_allclose(o.elements.mass_volatilized,
                                   o.elements.mass_volatilized[0], atol=1e-10, rtol=0.)
    for pool in (o.elements, o.elements_deactivated):
        if len(pool):
            np.testing.assert_array_equal(pool.specie, np.full(len(pool), o.num_lmm))
            np.testing.assert_allclose(pool.mass + pool.mass_volatilized,
                                       1., atol=1e-6, rtol=0.)
