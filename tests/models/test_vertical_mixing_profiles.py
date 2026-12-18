"""Numerical and source-selection checks for reader-profile vertical mixing."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from opendrift.models.oceandrift import (
    OceanDrift, _log_pchip_profiles, _eval_log_pchip,
)


@pytest.mark.parametrize('values', [[0., 0., 0., 0.], [.02, .02, .02, .02],
                                    [.02, .004, .0001, .001], [0., 0., .01, .01]])
def test_profile_values_and_gradient(values):
    d = np.array([2., 5., 12., 30.])
    values = np.asarray(values)
    x, c = _log_pchip_profiles(d, values[:, None])
    q = np.array([-1., 2., 3., 5., 7., 12., 23., 30., 50.])
    K, D = _eval_log_pchip(x, c, np.zeros(len(q), dtype=int), q)
    # Independent SciPy evaluation, not the production coefficient evaluator.
    p = PchipInterpolator(d, np.log1p(values / 1e-12))
    qc = np.clip(q, d[0], d[-1])
    expected = 1e-12 * np.expm1(p(qc))
    gradient = 1e-12 * np.exp(p(qc)) * p.derivative()(qc)
    top = qc < d[1]
    slope = (values[1] - values[0]) / (d[1] - d[0])
    expected[top] = values[0] + slope * (qc[top] - d[0])
    gradient[top] = slope
    gradient[(q < d[0]) | (q >= d[-1])] = 0.
    np.testing.assert_allclose(K, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(D, gradient, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(K[[1, 3, 5, 7]], values, rtol=1e-12, atol=1e-15)
    # Away from knots, check the derivative by independent central differences.
    interior = np.array([3., 7., 23.])
    cols = np.zeros(len(interior), dtype=int)
    left, _ = _eval_log_pchip(x, c, cols, interior - 1e-4)
    right, _ = _eval_log_pchip(x, c, cols, interior + 1e-4)
    _, derivative = _eval_log_pchip(x, c, cols, interior)
    np.testing.assert_allclose(derivative, (right - left) / 2e-4,
                               rtol=1e-6, atol=1e-12)
    if not values.any():
        assert np.all(K == 0.) and np.all(D == 0.)


@pytest.mark.parametrize('value', [0., .013])
def test_single_level_profile(value):
    x, c = _log_pchip_profiles(np.array([7.]), np.array([[value]]))
    K, D = _eval_log_pchip(x, c, np.zeros(4, dtype=int), np.array([0., 7., 7.5, 40.]))
    np.testing.assert_allclose(K, value, rtol=1e-14, atol=0.)
    np.testing.assert_array_equal(D, 0.)


@pytest.mark.parametrize('depth, values', [([0., 2.], [.01, -.01]),
                                            ([0., 0.], [.01, .02])])
def test_invalid_profile(depth, values):
    with pytest.raises(ValueError):
        _log_pchip_profiles(np.asarray(depth), np.asarray(values)[:, None])


def _model(depth, K, z, fallback='none', constant=.001, mode='environment',
           model_class=OceanDrift):
    o = model_class(loglevel=50, seed=0)
    # Register the fallback used by the T/S tests on plain OceanDrift.
    o._add_config({
        'environment:fallback:sea_water_salinity': {
            'type': 'float', 'min': 0., 'max': None, 'units': '1',
            'default': 34., 'level': 2,
            'description': 'Salinity fallback for the T/S test fixture',
        },
    }, overwrite=False)
    o.set_config('drift:vertical_mixing', True)
    o.set_config('drift:vertical_mixing_at_surface', True)
    o.set_config('vertical_mixing:timestep', 1.)
    o.set_config('vertical_mixing:diffusivitymodel', mode)
    o.set_config('vertical_mixing:diffusivitymodel_fallback', fallback)
    o.set_config('environment:fallback:ocean_vertical_diffusivity', constant)
    z = np.asarray(z, dtype=float)
    n = len(z)
    o.elements = o.ElementType(lon=np.full(n, 4.), lat=np.full(n, 60.), z=z,
                               terminal_velocity=np.zeros(n), moving=np.ones(n, dtype=int))
    o.time_step = timedelta(seconds=1)
    o.environment = SimpleNamespace(sea_floor_depth_below_sea_level=np.full(n, 100.),
                                    sea_surface_height=np.zeros(n),
                                    ocean_mixed_layer_thickness=np.full(n, 50.),
                                    x_wind=np.full(n, 5.), y_wind=np.zeros(n))
    o.environment_profiles = {'z': -np.asarray(depth, dtype=float),
                              'ocean_vertical_diffusivity': np.asarray(K, dtype=float)}
    return o


@pytest.mark.parametrize('fallback', ['none', 'windspeed_Sundby1983'])
def test_mixed_source_coverage_and_column_alignment(fallback, monkeypatch):
    from opendrift.models.chemicaldrift import ChemicalDrift
    # Interleaved real reader, uncovered and constant-provider columns. The
    # first supplied reader value equals the configured fallback exactly.
    K = np.array([[.001, .001, .008, .001, 0., np.nan],
                  [.001, .001, np.nan, .001, 0., np.nan],
                  [.001, .001, .008, .001, 0., np.nan]])
    o = _model([0., 4., 12.], K, np.full(6, -6.), fallback, model_class=ChemicalDrift)
    codes = np.full(K.shape, o.env.PROVENANCE_FALLBACK, dtype=int)
    codes[:, [0, 2, 5]] = o.env.PROVENANCE_READER
    codes[:, 4] = o.env.PROVENANCE_CONSTANT
    o.env.last_environment_profile_provenance = {'ocean_vertical_diffusivity': codes}
    np.testing.assert_array_equal(o._vertical_diffusivity_source_coverage(),
                                  [True, False, True, False, True, False])
    # Isolate turbulent motion from chemical buoyancy; exercise the real LC hook.
    monkeypatch.setattr(o, 'update_terminal_velocity', lambda **kw: None)
    monkeypatch.setattr(np.random, 'random', lambda n: np.full(n, .75))
    missing = .001 if fallback == 'none' else .00761 + .000226 * 25
    expected_K = np.array([.001, missing, .008, missing, 0., missing])
    o.vertical_mixing()
    np.testing.assert_allclose(o.elements.z, -6. + .5*np.sqrt(6.*expected_K), atol=1e-12)


def test_no_reader_preserves_legacy_default(monkeypatch):
    o = _model([0., 4., 12.], np.full((3, 2), .001), [-6., -6.])
    calls = []
    original = o.get_diffusivity_profile
    def capture(model, depths):
        calls.append(model)
        return original(model, depths)
    monkeypatch.setattr(o, 'get_diffusivity_profile', capture)
    o.vertical_mixing()
    assert calls == ['windspeed_Large1994']


def test_single_level_constant_zero(monkeypatch):
    o = _model([3.], np.zeros((1, 2)), [-4., -8.], constant=0., mode='constant')
    monkeypatch.setattr(np.random, 'random', lambda n: np.ones(n))
    o.vertical_mixing()
    np.testing.assert_array_equal(o.elements.z, [-4., -8.])


@pytest.mark.parametrize('depth', [[0., 4., 12.], [12., 4., 0.], [4.]])
def test_ts_index_independent_of_diffusivity_grid(depth, monkeypatch):
    o = _model(depth, np.full((len(depth), 2), .001), [-2., -20.], constant=.001,
               mode='constant')
    o.set_config('vertical_mixing:TSprofiles', True)
    o.required_variables['sea_water_salinity'] = {'fallback': 34.}
    o.environment_profiles['sea_water_temperature'] = np.tile(20. - np.array(depth)[:, None], (1, 2))
    o.environment_profiles['sea_water_salinity'] = np.full((len(depth), 2), 34.)
    captured = []
    def terminal(Tprofiles, Sprofiles, z_index):
        assert callable(z_index)
        zi = z_index(-o.elements.z)
        levels = np.arange(len(depth))
        captured.append([np.interp(zi[i], levels, Tprofiles[:, i]) for i in range(2)])
        np.testing.assert_array_equal(Sprofiles, 34.)
    monkeypatch.setattr(o, 'update_terminal_velocity', terminal)
    o.vertical_mixing()
    expected = [16., 16.] if len(depth) == 1 else [18., 8.]
    np.testing.assert_allclose(captured, [expected], atol=1e-12)


def test_variable_ts_independent_of_diffusivity_grid(monkeypatch):
    depth = np.array([0., 4., 12.])
    o = _model(depth, np.full((3, 2), .01), [-2., -20.], constant=.001)
    o.set_config('vertical_mixing:TSprofiles', True)
    o.required_variables['sea_water_salinity'] = {'fallback': 34.}
    o.environment_profiles['sea_water_temperature'] = np.tile(20. - depth[:, None], (1, 2))
    o.environment_profiles['sea_water_salinity'] = np.tile(34. + .1*depth[:, None], (1, 2))
    captured = []
    def terminal(Tprofiles, Sprofiles, z_index):
        zi = z_index(-o.elements.z)
        levels = np.arange(len(depth))
        captured.append([np.interp(zi[i], levels, Tprofiles[:, i]) for i in range(2)])
        np.testing.assert_allclose([np.interp(zi[i], levels, Sprofiles[:, i]) for i in range(2)],
                                   [34.2, 35.2])
    monkeypatch.setattr(o, 'update_terminal_velocity', terminal)
    o.vertical_mixing()
    np.testing.assert_allclose(captured, [[18., 8.]], atol=1e-12)


def test_gradient_sign_and_immobile_particle(monkeypatch):
    o = _model([0., 10., 20.], np.tile(np.array([.01, .03, .03])[:, None], (1, 2)), [-5., -5.])
    o.elements.moving[:] = [1, 0]
    monkeypatch.setattr(np.random, 'random', lambda n: np.full(n, .5))
    o.vertical_mixing()
    np.testing.assert_allclose(o.elements.z, [-5.002, -5.], atol=1e-12)


def test_constant_diffusivity_random_walk_variance():
    n = 20000
    o = _model([0., 20.], np.full((2, n), .01), np.full(n, -30.), constant=.01,
               mode='constant')
    o.vertical_mixing()
    delta = o.elements.z + 30.
    # Uniform random increments have variance 2*K*dt; no boundary is reached.
    assert abs(delta.mean()) < 5*np.sqrt(.02/n)
    assert abs(delta.var() - .02) < .001


def test_all_missing_reader_profiles_use_existing_default(monkeypatch):
    o = _model([0., 4., 12.], np.full((3, 2), np.nan), [-6., -6.])
    calls = []
    original = o.get_diffusivity_profile
    def capture(model, depths):
        calls.append(model)
        return original(model, depths)
    monkeypatch.setattr(o, 'get_diffusivity_profile', capture)
    o.vertical_mixing()
    assert calls == ['windspeed_Large1994']
    assert np.all(np.isfinite(o.elements.z))


def test_masked_reader_value_is_not_interpolated(monkeypatch):
    o = _model([0., 4., 12.], np.array([[.008], [1.], [.008]]), [-6.])
    o.environment_profiles['ocean_vertical_diffusivity'] = np.ma.array(
        [[.008], [1.], [.008]], mask=[[False], [True], [False]])
    monkeypatch.setattr(np.random, 'random', lambda n: np.full(n, .75))
    o.vertical_mixing()
    np.testing.assert_allclose(o.elements.z, [-6. + .5*np.sqrt(6*.008)], atol=1e-12)
