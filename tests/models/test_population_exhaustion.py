"""Distinguish data-loss exhaustion from legitimate early retirement."""
from datetime import timedelta

import numpy as np
import pytest

from opendrift.errors import MissingDataExhaustionError
from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.models.oceandrift import OceanDrift
from opendrift.readers.reader_constant import Reader
from tests.models.test_runge_kutta_missing_currents import T0, make_model, StageGap
from tests.models.test_seafloor_missing_geometry import H, Geometry, model as geometry_model


class CurrentGap(Reader):
    def __init__(self, step, direction=1, staggered=False):
        super().__init__({'x_sea_water_velocity': 0., 'y_sea_water_velocity': 0.})
        self.step, self.direction, self.staggered = step, direction, staggered

    def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
        values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
        if 'x_sea_water_velocity' in values:
            if self.direction * (time-T0).total_seconds() >= self.step*3600:
                values['x_sea_water_velocity'][:] = np.nan
            elif self.staggered:
                values['x_sea_water_velocity'][np.asarray(x) > 4.5] = np.nan
        return values


def seed(o, cls, **kw):
    mass = {'mass': [1., 2.]} if cls is ChemicalDrift else {}
    o.seed_elements(lon=[4., 5.], lat=[60., 60.], time=T0, number=2,
                    radius=0, z=-1., **mass, **kw)


def run_missing(o, **kwargs):
    with pytest.raises(MissingDataExhaustionError, match='All remaining particles'):
        o.run(**kwargs)


def check_result(o, cls, end, reason='missing_data'):
    assert o.time == end
    assert o.time != o.expected_end_time
    expected_reason = 'missing_data_exhaustion' if reason == 'missing_data' else 'population_exhausted'
    assert o.result.attrs['termination_reason'] == expected_reason
    assert o.result.attrs['requested_end_time'] == str(o.expected_end_time)
    if cls is ChemicalDrift:
        assert o.get_environment_data_quality_report()['status'] == (
            'FAILED' if reason == 'missing_data' else 'EARLY_TERMINATION')
    assert o.result.attrs['time_coverage_end'] == str(end)
    assert o.result.time.values[-1] == np.datetime64(end)
    assert o.num_elements_active() == o.num_elements_scheduled() == 0
    np.testing.assert_array_equal(np.sort(o.elements_deactivated.ID), [0, 1])
    code = o.status_categories.index(reason)
    np.testing.assert_array_equal(o.elements_deactivated.status, [code, code])
    for i in [0, 1]:
        status = o.result.status.sel(trajectory=i).values
        assert np.count_nonzero(status == code) == 1
    if cls is ChemicalDrift:
        np.testing.assert_array_equal(np.sort(o.elements_deactivated.mass), [1., 2.])
        np.testing.assert_array_equal(o.elements_deactivated.specie, [o.num_lmm]*2)
        masses = [1., 2.] if o.time_step.total_seconds() > 0 else [2., 1.]
        for i, mass in enumerate(masses):
            terminal = o.result.status.sel(trajectory=i) == code
            assert o.result.mass.sel(trajectory=i).where(terminal, drop=True).item() == mass


@pytest.mark.parametrize('cls', [ChemicalDrift, OceanDrift])
@pytest.mark.parametrize('step', [0, 1, 3])
@pytest.mark.parametrize('strict', [False, True])
def test_all_currents_unavailable(cls, step, strict):
    o = make_model(cls, 'euler', None, CurrentGap(step))
    seed(o, cls)
    run_missing(o, steps=6, time_step=3600, time_step_output=7200, stop_on_error=strict)
    check_result(o, cls, T0 + timedelta(hours=step))
    assert o.steps_calculation == step


@pytest.mark.parametrize('cls', [ChemicalDrift, OceanDrift])
@pytest.mark.parametrize('direction', [1, -1])
@pytest.mark.parametrize('buffered', [False, True])
def test_offgrid_exhaustion_preserves_distinct_records(cls, direction, buffered, tmp_path):
    o = make_model(cls, 'euler', None, CurrentGap(1, direction, staggered=True))
    seed(o, cls)
    kw = {'outfile': str(tmp_path/'result.nc'), 'export_buffer_length': 1} if buffered else {}
    run_missing(o, steps=6, time_step=direction*3600, time_step_output=7200,
          stop_on_error=True, **kw)
    end = T0 + direction*timedelta(hours=1)
    check_result(o, cls, end)
    np.testing.assert_array_equal(o.result.time.values, [np.datetime64(T0), np.datetime64(end)])
    code = o.status_categories.index('missing_data')
    first, last = (1, 0) if direction > 0 else (0, 1)
    assert o.result.status.sel(trajectory=first).isel(time=0).item() == code
    assert np.isnan(o.result.status.sel(trajectory=first).isel(time=1).item())
    assert o.result.status.sel(trajectory=last).isel(time=1).item() == code
    if buffered:
        o.result.close()


@pytest.mark.parametrize('buffered', [False, True])
@pytest.mark.parametrize('step', [0, 2])
def test_exhaustion_at_flushed_output_time(step, buffered, tmp_path):
    o = make_model(OceanDrift, 'euler', None, CurrentGap(step))
    seed(o, OceanDrift)
    kw = {'outfile': str(tmp_path/'result.nc'), 'export_buffer_length': 1} if buffered else {}
    run_missing(o, steps=6, time_step=3600, time_step_output=7200, stop_on_error=True, **kw)
    check_result(o, OceanDrift, T0+timedelta(hours=step))
    assert o.result.sizes['time'] == step//2+1
    if buffered:
        o.result.close()


@pytest.mark.parametrize('cls', [ChemicalDrift, OceanDrift])
def test_complete_rk_cohort_exhaustion(cls):
    o = make_model(cls, 'runge-kutta4', None, StageGap(2, 'x_sea_water_velocity'))
    kw = {'mass': [1., 2.]} if cls is ChemicalDrift else {}
    o.seed_elements(lon=[5., 6.], lat=[60., 60.], time=T0, z=-1., radius=0, **kw)
    run_missing(o, steps=6, time_step=3600, time_step_output=7200, stop_on_error=True)
    check_result(o, cls, T0+timedelta(hours=1))
    np.testing.assert_array_equal(o.elements_deactivated.lon, [5., 6.])


@pytest.mark.parametrize('step', [0, 1, 3])
def test_canonical_all_inactive(step):
    o = geometry_model(ChemicalDrift, True, H)
    o.set_config('environment:constant:x_sea_water_velocity', None)
    o.set_config('environment:constant:y_sea_water_velocity', None)
    o.set_config('environment:fallback:x_sea_water_velocity', None)
    o.add_reader(Geometry(H, gap=False))
    o.add_reader(CurrentGap(step))
    seed(o, ChemicalDrift)
    run_missing(o, steps=6, time_step=3600, time_step_output=7200, stop_on_error=True,
          intermediate_simulation=True, canonical_final_checkpoint=True)
    check_result(o, ChemicalDrift, T0+timedelta(hours=step))
    assert o.result.attrs['checkpoint_exact_all_inactive'] == 1
    state = o._read_stranded_restart_sidecar(o.result, -1)
    assert state['initial'] == state['fields']['mass'] == 3.
    assert sorted(r['id'] for r in state['records']) == [0, 1]
    np.testing.assert_array_equal(o.result.mass_ledger_exact_remaining_ug, 3.)
    np.testing.assert_array_equal(o.result.mass_ledger_exact_residual_ug, 0.)


@pytest.mark.parametrize('buffered', [False, True])
def test_all_seafloor_rejected_is_failed_terminal_result(buffered, tmp_path):
    o = geometry_model(ChemicalDrift, True, H)
    o.set_config('environment:fallback:' + H, None)
    o.add_reader(Geometry(H))
    o.seed_elements(lon=[5.,6.], lat=[60.,60.], time=T0, z='seafloor', mass=[1.,2.], radius=0)
    kw = {'outfile': str(tmp_path/'result.nc'), 'export_buffer_length': 1} if buffered else {}
    run_missing(o, steps=4, time_step=3600, time_step_output=7200, stop_on_error=True, **kw)
    check_result(o, ChemicalDrift, T0)
    assert np.all(np.isnan(o.elements_deactivated.z))
    assert o.steps_calculation == 0
    if buffered:
        o.result.close()


@pytest.mark.parametrize('strict', [False, True])
def test_actual_exception_is_not_population_exhaustion(strict):
    o = make_model(OceanDrift, 'euler', None, CurrentGap(10))
    seed(o, OceanDrift)
    def fail():
        raise RuntimeError('deliberate structural error')
    o.update = fail
    with pytest.raises(SystemExit if strict else ValueError):
        o.run(steps=4, time_step=3600, time_step_output=7200, stop_on_error=strict)
    assert o.num_elements_active() == 2
    assert 'termination_reason' not in o.result.attrs


@pytest.mark.parametrize('cls', [ChemicalDrift, OceanDrift])
@pytest.mark.parametrize('age', [3600, 7200])
@pytest.mark.parametrize('buffered', [False, True])
def test_complete_age_retirement(cls, age, buffered, tmp_path):
    o = make_model(cls, 'euler', None, CurrentGap(10))
    o.set_config('drift:max_age_seconds', age)
    seed(o, cls)
    kw = {'outfile': str(tmp_path/'result.nc'), 'export_buffer_length': 1} if buffered else {}
    o.run(steps=6, time_step=3600, time_step_output=7200, stop_on_error=True, **kw)
    check_result(o, cls, T0+timedelta(seconds=age-3600), reason='retired')
    np.testing.assert_array_equal(o.elements_deactivated.age_seconds, [age, age])
    if buffered:
        o.result.close()


@pytest.mark.parametrize('cls', [ChemicalDrift, OceanDrift])
def test_first_step_stranding(cls):
    o = make_model(cls, 'euler', None, CurrentGap(10))
    o.set_config('general:coastline_action', 'stranding')
    o.set_config('environment:constant:land_binary_mask', 1)
    seed(o, cls)
    o.run(steps=6, time_step=3600, time_step_output=7200, stop_on_error=True)
    check_result(o, cls, T0, reason='stranded')


def test_structural_error_after_removal_is_not_exhaustion():
    o = make_model(OceanDrift, 'euler', None, CurrentGap(10))
    seed(o, OceanDrift)
    def fail():
        o.deactivate_elements(np.ones(2,dtype=bool), reason='missing_data')
        o.remove_deactivated_elements()
        raise RuntimeError('deliberate structural error after retirement')
    o.update = fail
    with pytest.raises(SystemExit):
        o.run(steps=6, time_step=3600, time_step_output=7200, stop_on_error=True)
    assert o.num_elements_deactivated() == 2
    assert 'termination_reason' not in o.result.attrs


def test_backward_complete_local_chemical_retirement():
    o = geometry_model(ChemicalDrift, False, H)
    o.set_config('chemical:transformations:volatilization', True)
    o.set_config('environment:fallback:' + H, 10000.)
    o.add_reader(Geometry(H))
    o.seed_elements(lon=[5.,6.], lat=[60.,60.], time=T0, z=-1., mass=[1.,2.], radius=0)
    run_missing(o, steps=6, time_step=-3600, time_step_output=7200, stop_on_error=True)
    check_result(o, ChemicalDrift, T0-timedelta(hours=1))


def test_lost_population_is_a_structural_error():
    o = make_model(OceanDrift, 'euler', None, CurrentGap(10))
    seed(o, OceanDrift)
    def lose_population():
        o.elements = o.ElementType()
        o.environment = o.environment[:0]
    o.update = lose_population
    with pytest.raises(RuntimeError, match='incomplete inactive inventory'):
        o.run(steps=6, time_step=3600, time_step_output=7200, stop_on_error=True)
    assert 'termination_reason' not in o.result.attrs


@pytest.mark.parametrize('cls', [ChemicalDrift, OceanDrift])
def test_future_release_after_complete_retirement(cls):
    o = make_model(cls, 'euler', None, CurrentGap(10))
    o.set_config('drift:max_age_seconds', 7200)
    kw = {'mass': 1.} if cls is ChemicalDrift else {}
    o.seed_elements(lon=4., lat=60., time=T0, z=-1., number=1, **kw)
    o.seed_elements(lon=5., lat=60., time=T0+timedelta(hours=3), z=-1., number=1, **kw)
    o.run(steps=6, time_step=3600, time_step_output=3600, stop_on_error=True)
    assert o.time == T0+timedelta(hours=4)
    assert o.result.attrs['termination_reason'] == 'population_exhausted'
    code = o.status_categories.index('retired')
    np.testing.assert_array_equal(o.elements_deactivated.ID, [0,1])
    np.testing.assert_array_equal(o.elements_deactivated.status, [code,code])
    assert o.result.status.sel(trajectory=0).isel(time=1).item() == code
    assert o.result.status.sel(trajectory=1).isel(time=4).item() == code
    assert np.count_nonzero(o.result.status.values == code) == 2


@pytest.mark.parametrize('cls', [ChemicalDrift, OceanDrift])
def test_valid_run_reaches_requested_end(cls):
    o = make_model(cls, 'euler', 0., CurrentGap(0))
    seed(o, cls)
    o.run(steps=4, time_step=3600, time_step_output=7200, stop_on_error=True)
    assert o.time == o.expected_end_time
    assert 'termination_reason' not in o.result.attrs
    assert o.num_elements_deactivated() == 0
    np.testing.assert_array_equal(o.elements.ID, [0,1])
    np.testing.assert_array_equal(o.elements.lon, [4.,5.])


class FinalGap(Reader):
    def __init__(self, field, value):
        super().__init__({field: value})
        self.field = field

    def get_variables(self, requestedVariables, time=None, x=None, y=None, z=None):
        values = super().get_variables(requestedVariables, time=time, x=x, y=y, z=z)
        if self.field in values and time == T0 + timedelta(hours=3):
            values[self.field][:] = np.nan
        return values


@pytest.mark.parametrize('cls,stretching,field,mode', [
    (cls, stretching, field, mode)
    for cls, stretching, field in [
        (OceanDrift, False, 'land_binary_mask'),
        (ChemicalDrift, False, 'land_binary_mask'),
        (ChemicalDrift, True, 'land_binary_mask'),
        (ChemicalDrift, True, H),
        (ChemicalDrift, True, 'sea_surface_height')]
    for mode in ('normal', 'buffered', 'canonical')
    # Non-stretching ChemicalDrift intentionally defers intermediate coastline.
    if not (cls is ChemicalDrift and not stretching and mode == 'canonical')])
def test_final_time_missing_data_exhaustion(cls, stretching, field, mode, tmp_path):
    canonical = mode == 'canonical'
    o = geometry_model(cls, stretching, field)
    o.set_config('general:coastline_action', 'stranding')
    o.set_config('environment:fallback:' + field, None)
    value = 100. if field == H else 0.
    o.add_reader(FinalGap(field, value))
    seed(o, cls)
    kw = {'outfile': str(tmp_path/'result.nc'), 'export_buffer_length': 1} if mode == 'buffered' else {}
    run_missing(o, steps=3, time_step=3600, time_step_output=3600,
                stop_on_error=True, intermediate_simulation=canonical,
                canonical_final_checkpoint=canonical, **kw)
    assert o.time == o.expected_end_time == T0 + timedelta(hours=3)
    assert o.result.attrs['termination_reason'] == 'missing_data_exhaustion'
    assert o.result.attrs['requested_end_time'] == str(o.expected_end_time)
    assert o.result.attrs['time_coverage_end'] == str(o.time)
    assert o.num_elements_active() == o.num_elements_scheduled() == 0
    np.testing.assert_array_equal(np.sort(o.elements_deactivated.ID), [0, 1])
    code = o.status_categories.index('missing_data')
    np.testing.assert_array_equal(o.result.status.isel(time=-1), [code, code])
    if cls is ChemicalDrift:
        assert o.get_environment_data_quality_report()['status'] == 'FAILED'
        np.testing.assert_array_equal(o.elements_deactivated.mass, [1., 2.])
        if stretching and mode != 'buffered':
            state = o._read_stranded_restart_sidecar(o.result, -1)
            assert state['initial'] == state['fields']['mass'] == 3.
            if canonical:
                assert o.result.attrs['checkpoint_exact_all_inactive'] == 1
    if mode == 'buffered':
        o.result.close()


@pytest.mark.parametrize('cls', [ChemicalDrift, OceanDrift])
def test_last_survivors_missing_after_legitimate_retirement(cls):
    o = make_model(cls, 'euler', None, CurrentGap(3))
    o.set_config('drift:max_age_seconds', 7200)
    kw = {'mass': 1.} if cls is ChemicalDrift else {}
    o.seed_elements(lon=4., lat=60., time=T0, z=-1., number=1, **kw)
    o.seed_elements(lon=5., lat=60., time=T0+timedelta(hours=3), z=-1., number=1, **kw)
    run_missing(o, steps=6, time_step=3600, time_step_output=3600, stop_on_error=True)
    assert o.time == T0 + timedelta(hours=3)
    assert o.result.attrs['termination_reason'] == 'missing_data_exhaustion'
    assert [o.status_categories[int(i)] for i in o.elements_deactivated.status] == ['retired', 'missing_data']
    if cls is ChemicalDrift:
        np.testing.assert_array_equal(o.elements_deactivated.mass, [1., 1.])
        assert o.get_environment_data_quality_report()['status'] == 'FAILED'


def test_early_exhaustion_is_explicitly_signaled():
    o = make_model(ChemicalDrift, 'euler', None, CurrentGap(10))
    o.set_config('drift:max_age_seconds', 7200)
    seed(o, ChemicalDrift)
    o.run(steps=6, time_step=3600, time_step_output=3600, stop_on_error=True)
    assert 'population_exhausted: stopped at' in o.get_messages()
    check_result(o, ChemicalDrift, T0+timedelta(hours=1), reason='retired')


def test_returned_partial_result_after_unrelated_error_is_failed():
    o = make_model(ChemicalDrift, 'euler', None, CurrentGap(10))
    seed(o, ChemicalDrift)
    update = o.update
    def fail_late():
        if o.steps_calculation == 2:
            raise RuntimeError('deliberate late numerical failure')
        update()
    o.update = fail_late
    o.run(steps=6, time_step=3600, time_step_output=3600, stop_on_error=False)
    assert o.time == T0 + timedelta(hours=2)
    assert o.num_elements_active() == 2
    assert 'termination_reason' not in o.result.attrs
    assert o.get_environment_data_quality_report()['status'] == 'FAILED'
