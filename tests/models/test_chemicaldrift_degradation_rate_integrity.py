"""Degradation rate integrity must not depend on optional bookkeeping."""
import numpy as np
import pytest

from tests.models.test_chemicaldrift_sediment_oxygen_gaps import fixture, T


@pytest.mark.parametrize('save, checks', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('invalid', [np.nan, np.inf, -np.inf, -1.0])
@pytest.mark.parametrize('mechanism', ['water_bio', 'sediment_bio', 'water_hydro',
                                       'sediment_hydro', 'overall_water', 'overall_sediment'])
def test_invalid_rate_fails_before_mass_update(mechanism, invalid, save, checks):
    overall = mechanism.startswith('overall')
    bio = mechanism.endswith('_bio')
    hydro = mechanism.endswith('_hydro')
    o = fixture(**{T+'Save_single_degr_mass': save, T+'mass_checks': checks,
                   T+'degradation_mode': 'OverallRateConstants' if overall else 'SingleRateConstants',
                   T+'Biodegradation': bio, T+'Hydrolysis': hydro,
                   T+'DeltaH_kWt': 1., T+'DeltaH_kSt': 2.,
                   T+'k_Acid': 0., T+'k_Base': 0., T+'k_Hydr_Uncat': .01,
                   T+'t12_W_tot': 24., T+'t12_S_tot': 24.,
                   T+'ssrev_slow_deg_factor': .5})
    water = 'water' in mechanism
    bad_enthalpy = 1. if water else 2.
    o.tempcorr = lambda kind, dh, temp, ref: np.full_like(temp, invalid if dh == bad_enthalpy else 1.)
    if mechanism == 'water_bio':
        o.calc_TCorr = lambda *args: np.full_like(args[-1], invalid)
    before = {name: getattr(o.elements, name).copy() for name in o._CHECKPOINT_MASS_FIELDS}
    with np.errstate(all='ignore'), pytest.raises(ValueError, match='rate.*(non-finite|>= 0)'):
        o.degradation()
    for name, old in before.items():
        np.testing.assert_array_equal(getattr(o.elements, name), old)
    assert o.removed == []


@pytest.mark.parametrize('save', [False, True])
def test_combined_rate_overflow_fails_before_mass_update(save):
    o = fixture(**{T+'Save_single_degr_mass': save, T+'mass_checks': False,
                   T+'Hydrolysis': True, T+'k_Acid': 0., T+'k_Base': 0., T+'k_Hydr_Uncat': .01})
    o.calc_DO_biodegradation_rate = lambda **kw: np.full_like(kw['Ox'], 1e308)
    o.calc_pHCorr = lambda *args: np.ones_like(args[-1])
    o.calc_TCorr = lambda *args: np.ones_like(args[-1])
    o.calc_k_hydro_water = lambda *args: np.full_like(args[-1], 1e308)
    before = o.elements.mass.copy()
    with np.errstate(over='ignore'), pytest.raises(ValueError, match='Water combined degradation rate.*non-finite'):
        o.degradation()
    np.testing.assert_array_equal(o.elements.mass, before)
    np.testing.assert_array_equal(o.elements.mass_degraded, np.zeros_like(before))


@pytest.mark.parametrize('phase', ['water', 'sed'])
def test_signed_hydrolysis_cancellation_is_preserved(phase):
    o = fixture()
    fn = getattr(o, 'calc_k_hydro_' + phase)
    np.testing.assert_array_equal(fn(-1., 0., 0., np.array([5., 8.])), [0., 0.])
    np.testing.assert_allclose(fn(0., 0., .01, np.array([5., 8.])), [.01, .01])


@pytest.mark.parametrize('invalid', [np.nan, np.inf, -1.])
@pytest.mark.parametrize('save', [False, True])
def test_invalid_photodegradation_rate(invalid, save):
    from opendrift.models.chemicaldrift import ChemicalDrift
    defaults = ChemicalDrift(loglevel=50)
    keys = ('RadDistr', 'RadDistr0_ml', 'RadDistr0_bml', 'WaterExt', 'ExtCoeffDOM',
            'ExtCoeffSPM', 'ExtCoeffPHY', 'C2PHYC', 'AveSolar', 'solar_input_unit')
    cfg = {T+k: defaults.get_config(T+k) for k in keys}
    cfg.update({T+'Save_single_degr_mass': save, T+'mass_checks': False,
                T+'Photodegradation': True, T+'Biodegradation': False, T+'k_Photo': .01})
    o = fixture(**cfg)
    # Supply valid optical factors; test the actual final rate calculation.
    o._photolysis_alpha = lambda idx, **kw: np.ones(len(idx))
    o._spm_g_m3 = o._doc_mmolkg = lambda idx: np.zeros(len(idx))
    o._effective_mld_for_generated_profile = lambda depth, **kw: depth
    o._z_array = lambda idx: np.full(len(idx), -1.)
    o.calc_LightFactor = lambda **kw: np.ones_like(kw['Depth'])
    o.calc_ScreeningFactor = lambda *args, **kw: np.ones_like(args[-2])
    o.tempcorr = lambda kind, dh, temp, ref: np.full_like(temp, invalid)
    before = o.elements.mass.copy()
    with pytest.raises(ValueError, match='Water photodegradation rate.*(non-finite|>= 0)'):
        o.degradation()
    np.testing.assert_array_equal(o.elements.mass, before)


@pytest.mark.parametrize('phase', ['water', 'sed'])
def test_nonfinite_raw_hydrolysis_cannot_be_clipped(phase):
    o = fixture()
    fn = getattr(o, 'calc_k_hydro_' + phase)
    # Force overflow in the signed sum before its physical nonnegative constraint.
    with np.errstate(over='ignore'), pytest.raises(ValueError, match='hydrolysis rate.*non-finite'):
        fn(1.7e308, 0., 1.7e308, np.array([0.]))
