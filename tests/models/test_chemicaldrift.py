#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# This file is part of OpenDrift.
#
# OpenDrift is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, version 2
#
# OpenDrift is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with OpenDrift.  If not, see <https://www.gnu.org/licenses/>.
#
# Copyright 2015, Knut-Frode Dagestad, MET Norway

from datetime import datetime, timedelta
import numpy as np
import xarray as xr
import opendrift
from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.readers.reader_constant import Reader as ConstantReader

"""Tests for ChemicalDrift module."""

def _organic_run(*, ntraj, mass, days, step_days, spm, config, wind=0., mld=1000.):
    """Constant deep-water experiment, with explicit physical carrier inputs."""
    o = ChemicalDrift(loglevel=50, seed=0)
    settings = {
        'seed:LMM_fraction': 1.,
        'seed:particle_fraction': 0.,
        'chemical:transfer_setup': 'organics',
        'chemical:dynamic_partitioning': True,
        'chemical:transformations:dissociation': 'nondiss',
        'chemical:transformations:KOC_sed': -1.,
        'chemical:transformations:DeltaH_KOC_Sed': 0.,
        'chemical:transformations:Setchenow': 0.,
        'chemical:transformations:slow_coeff_ads': 0.,
        'chemical:transformations:slow_coeff_des': 0.,
        'chemical:transformations:degradation': False,
        'chemical:transformations:volatilization': False,
        'chemical:particle_diameter': 5e-6,
        'chemical:particle_diameter_uncertainty': 0.,
        'drift:vertical_mixing': False,
        'drift:vertical_advection': False,
        'drift:water_column_stretching': False,
        'general:use_auto_landmask': False,
        'environment:fallback:sea_surface_height': 0.,
    }
    settings.update(config)
    for key, value in settings.items():
        o.set_config(key, value)
    # No elevation reader: the zero-elevation fallback is permitted in this
    # non-stretching water column. The deep, homogeneous mixed layer prevents
    # settling of physical SPM carriers from introducing sediment exchange or
    # a depth-dependent SPM concentration into the rate experiment.
    o.add_reader(ConstantReader({
        'land_binary_mask': 0, 'sea_floor_depth_below_sea_level': 5000.,
        'sea_water_temperature': 10., 'sea_water_salinity': 34.,
        'spm': spm, 'doc': 0., 'ocean_mixed_layer_thickness': mld,
        'x_sea_water_velocity': 0., 'y_sea_water_velocity': 0.,
        'x_wind': wind, 'y_wind': 0.,
    }))
    o.seed_elements(lon=-49.5, lat=25., time=datetime(2015, 1, 1),
                    z=np.linspace(-1., -10., ntraj), number=ntraj,
                    radius=0., mass=mass)
    o.run(duration=timedelta(days=days), time_step=timedelta(days=step_days),
          time_step_output=timedelta(days=step_days))
    assert o.time == o.expected_end_time
    assert o.num_elements_active() == ntraj
    assert o.num_elements_deactivated() == 0
    assert np.all(o.result.z.values > -mld)
    return o


def test_chemicaldrift_partitioning_organics():
    """Five fOC/KOW scenarios with a continuous-time two-state rate oracle."""
    from scipy.stats import binom

    # Preserve the two fOC and three LogKOW variations, with the original
    # default value on the other axis. Use a larger ensemble to distinguish
    # stochastic sampling from a biased transition algorithm.
    scenarios = [(0.01, 3.361), (0.05, 3.361),
                 (0.05, 4.), (0.05, 6.618), (0.05, 7.)]
    ntraj = 2000
    k_ads = 33.3 / 3600.  # L/(kg s)
    a = k_ads * 80.e-6    # 80 g/m3 -> 80e-6 kg/L, LMM -> SPM [1/s]
    for foc, logkow in scenarios:
        o = _organic_run(ntraj=ntraj, mass=1000., days=200, step_days=100,
                         spm=80., config={
                             'chemical:transformations:fOC_SPM': foc,
                             'chemical:transformations:LogKOW': logkow,
                         })
        # Park and Clough KOC correlation, in L/kg OC; no temperature or
        # salinity correction in this controlled scenario. DOC and slow
        # sorption rates are zero, so the water network has just LMM and SPM.
        kd = 2.62 * 10.**(0.82 * logkow) * foc  # L/kg SPM
        b = k_ads / kd                         # SPM -> LMM [1/s]
        species = o.result.specie.transpose('trajectory', 'time').values
        assert species.shape == (ntraj, 3)
        assert np.all(species[:, 0] == o.num_lmm)
        assert np.all(np.isin(species, [o.num_lmm, o.num_prev]))
        # Solve dp/dt = a(1-p)-bp, p(0)=0. Unlike the original one-event
        # update, a continuous-time path may desorb and readsorb within dt.
        # The ensemble count has a binomial marginal distribution. The
        # fixed central 99.99% interval is set by the analytical probability,
        # not by a reference run or its random seed.
        for column, day in enumerate((100, 200), start=1):
            probability = a / (a + b) * (-np.expm1(-(a + b) * day * 86400.))
            lo, hi = binom.interval(0.9999, ntraj, probability)
            observed = np.count_nonzero(species[:, column] == o.num_prev)
            assert lo <= observed <= hi, (foc, logkow, day, observed, lo, hi)
        np.testing.assert_array_equal(o.result.mass.values, 1000.)
        # Check the rates themselves as well, including low-probability cases
        # where a correct binomial interval can contain zero sorbed elements.
        o.update_transfer_rates()
        dissolved = o.elements.specie == o.num_lmm
        sorbed = o.elements.specie == o.num_prev
        np.testing.assert_allclose(o.elements.transfer_rates1D[dissolved, o.num_prev],
                                   a, rtol=3e-6, atol=0.)
        if np.any(sorbed):
            np.testing.assert_allclose(o.elements.transfer_rates1D[sorbed, o.num_lmm],
                                       b, rtol=3e-6, atol=0.)


def test_chemicaldrift_degradation():
    """Two original half-lives, with an independent split-step mass oracle."""
    initial_mass = 1000.
    # The configured half-life is at 25 C, but the water is 10 C. Evaluate
    # the Arrhenius correction independently, using absolute temperatures.
    temperature_factor = np.exp(-50000. / 8.3145 * (1. / 283.15 - 1. / 298.15))
    balance_atol = 3. * np.finfo(np.float32).eps * initial_mass
    final_mass = []
    for half_life in (500., 1000.):
        o = _organic_run(ntraj=200, mass=initial_mass, days=200, step_days=100,
                         spm=0.1, config={
                             'chemical:transformations:LogKOW': 2.,
                             'chemical:transformations:fOC_SPM': 0.1,
                             'chemical:transformations:degradation': True,
                             'chemical:transformations:degradation_mode': 'OverallRateConstants',
                             'chemical:transformations:mass_checks': True,
                             'chemical:transformations:t12_W_tot': half_life,
                             'chemical:transformations:Tref_kWt': 25.,
                             'chemical:transformations:DeltaH_kWt': 50000.,
                         })
        species = o.result.specie.transpose('trajectory', 'time').values
        mass = o.result.mass.transpose('trajectory', 'time').values
        degraded = o.result.mass_degraded.transpose('trajectory', 'time').values
        assert species.shape == mass.shape == degraded.shape == (200, 3)
        assert np.all(species[:, 0] == o.num_lmm)
        assert np.all(np.isin(species, [o.num_lmm, o.num_prev]))
        # The physical operator split degrades LMM/DOM before the chemical
        # transition step. SPM-bound mass is protected during that interval.
        # Condition on the measured phase at the start of each interval, not
        # on measured residual or degraded mass. This makes the reference
        # independent of the particular stochastic partitioning path.
        remaining_fraction = 2.**(-2400. * temperature_factor / half_life)
        expected = np.full((200, 3), initial_mass)
        for column in (1, 2):
            water = np.isin(species[:, column-1], [o.num_lmm, o.num_humcol])
            expected[:, column] = expected[:, column-1] * np.where(water, remaining_fraction, 1.)
        np.testing.assert_allclose(mass, expected, rtol=2e-6, atol=0.)
        np.testing.assert_allclose(degraded, initial_mass - expected,
                                   rtol=2e-6, atol=balance_atol)
        np.testing.assert_allclose(mass.astype(float) + degraded.astype(float),
                                   initial_mass, rtol=0., atol=balance_atol)
        final_mass.append(mass[:, -1].sum(dtype=float))
    assert final_mass[1] > final_mass[0]


def test_chemicaldrift_volatilization():
    """Explicit neutral synthetic organic chemical; analytical two-film loss."""
    # Henry is in atm m3/mol at 10 C; no temperature correction is needed.
    # Keep both original wind speeds, isolate the volatilization mechanism
    # from partitioning, and keep the original two days and two particles.
    molwt, henry, temperature, salinity, mixed_layer = 128.1705, 0.001, 10., 34., 50.
    losses = []
    for wind in (5., 10.):
        o = _organic_run(ntraj=2, mass=1., days=2, step_days=1, spm=0.1,
                         wind=wind, mld=mixed_layer, config={
                             'chemical:dynamic_partitioning': False,
                             'chemical:transformations:volatilization': True,
                             'chemical:transformations:volatile_fraction': 1.,
                             'chemical:transformations:volatilization_sea_ice': False,
                             'chemical:transformations:MolWt': molwt,
                             'chemical:transformations:Henry': henry,
                             'chemical:transformations:Tref_Henry': temperature,
                             'chemical:transformations:DeltaH_Henry': 0.,
                         })
        # Independently evaluate the Schwarzenbach two-film expression.
        # k_water and k_air are in cm/s; the dimensionless Henry factor
        # scales the air-side resistance to its water-concentration basis.
        k_water = (9.e-4 + 7.2e-6 * wind**3) * (44.009 / molwt)**0.25
        sc = 0.62
        k_air_water = 0.1 + wind * np.sqrt(6.1 + 0.63 * wind) / (
            13.3 * np.sqrt(sc) + 1. / np.sqrt(6.1e-4 + 6.3e-5 * wind)
            - 5. + 1.25 * np.log(sc))
        k_air = k_air_water * (18.015 / molwt)**(1. / 3.)
        dimensionless_henry = henry * (1. + 0.01143 * salinity) / (
            8.206e-5 * (temperature + 273.15))
        # Two conductances in series, then cm/s -> m/s -> 1/s.
        gas_conductance = k_air * dimensionless_henry
        k = 0.01 * k_water * gas_conductance / (
            (k_water + gas_conductance) * mixed_layer)
        times = np.arange(3) * 86400.
        expected = np.broadcast_to(np.exp(-k * times), (2, 3))
        mass = o.result.mass.transpose('trajectory', 'time').values
        volatilized = o.result.mass_volatilized.transpose('trajectory', 'time').values
        assert np.all(o.result.specie.values == o.num_lmm)
        np.testing.assert_allclose(mass, expected, rtol=2e-6, atol=0.)
        np.testing.assert_allclose(volatilized, 1. - expected,
                                   rtol=2e-6, atol=3. * np.finfo(np.float32).eps)
        np.testing.assert_allclose(mass.astype(float) + volatilized.astype(float),
                                   1., rtol=0., atol=3. * np.finfo(np.float32).eps)
        losses.append(volatilized[:, -1].sum(dtype=float))
    assert 0. < losses[0] < losses[1]


def test_chemicaldrift_write_concentration_map(tmp_path):

    o = ChemicalDrift(loglevel=0, seed=0)

    mixed_layer = ConstantReader({'ocean_mixed_layer_thickness': 40})
    u = ConstantReader({'x_sea_water_velocity' : 0})
    v = ConstantReader({'y_sea_water_velocity' : 0})
    o.add_reader([u,v,mixed_layer])

    o.set_config('environment:constant:land_binary_mask',0)
    o.set_config('general:use_auto_landmask', False)
    o.set_config("environment:constant:horizontal_diffusivity", 10)
    o.set_config("seed:LMM_fraction",1)
    o.set_config("seed:particle_fraction",0)
    o.set_config("chemical:dynamic_partitioning", False)
    o.init_chemical_compound("Copper")

    # Seeding 500 lagrangian elements each representign 2mg og target chemical

    time = datetime(1976, 4, 14, 0, 0)

    ntraj=500
    mass=2e3
    import numpy as np
    iniz=np.random.rand(ntraj) * -10. # seeding the chemicals in the upper 10m

    o.seed_elements(0., 0., z=iniz, radius=2000,number=ntraj,time=time, mass=mass) 

    # Running model
    #
    # if we want to test that it works also after saving the output file and reloading
    #
    # o.run(steps=10, time_step=1800, time_step_output=1800, outfile="tmp_test_chemicaldrift_output.nc",export_buffer_length=5)
    # del(o)
    # import opendrift
    # o=opendrift.open("tmp_test_chemicaldrift_output.nc")

    o.run(steps=10, time_step=60*60*24, time_step_output=60*60*24)

    # Define the grid
    lat = np.linspace(-2., 2., 100)
    lon = np.linspace(-2., 2., 200)

    # Create constant depth data (e.g., 1500 meters everywhere)
    depth = np.full((len(lat), len(lon)), 1500.0)

    # Create the dataset
    ds_depth = xr.Dataset(
        {
            "sea_floor_depth_below_sea_level": (["lat", "lon"], depth)
        },
        coords={
            "lat": lat,
            "lon": lon,
        },
    )

    # Add attributes
    ds_depth["sea_floor_depth_below_sea_level"].attrs["units"] = "m"
    ds_depth["sea_floor_depth_below_sea_level"].attrs["standard_name"] = "sea_floor_depth_below_sea_level"

    bathymetry_file = str(tmp_path / "bathymetry.nc")
    ds_depth.to_netcdf(bathymetry_file)
    
    concentration_file = str(tmp_path / "concentration.nc")
    o.write_netcdf_chemical_density_map(concentration_file, pixelsize_m=1000.,
                                             zlevels=None,
                                             mass_unit='ug', weight='mass',
                                             horizontal_smoothing=False,
                                             smoothing_cells=1,
                                             time_avg_conc=True,
                                             deltat=24, # hours
                                             llcrnrlon=-1., llcrnrlat=-1.,
                                             urcrnrlon=1., urcrnrlat=1.,
                                             reader_sea_depth=bathymetry_file)
    
    # All mass remains in the dissolved phase of this closed experiment.
    assert o.result.sizes['time'] == 11
    assert o.result.sizes['trajectory'] == ntraj
    np.testing.assert_array_equal(o.result.specie.values, o.num_lmm)
    np.testing.assert_array_equal(o.result.mass.values, mass)
    expected_mass = ntraj * mass
    with xr.open_dataset(concentration_file) as ds:
        np.testing.assert_array_equal(ds.avg_time.values, o.result.time.values)
        assert ds.concentration_avg.attrs['units_water'] == 'ug m-3'
        assert ds.volume.attrs['units'] == 'm3'
        conc = ds.concentration_avg
        wet = np.isfinite(ds.volume) & (ds.volume > 0)
        assert bool(wet.any())
        assert bool((np.isfinite(conc) | ~wet).all())
        assert not bool(((conc > 0) & ~wet).any())
        assert not bool((conc < 0).any())
        assert not bool((conc.sel(specie=ds.specie != o.num_lmm) > 0).any())

        # Integer cell masses (<= 1e6 ug) are exactly representable in float32.
        # The histogram is divided by the same stored float32 volume, then
        # averaged over a single snapshot. Allow two float32 epsilons for
        # rounding; reconstruct and sum in float64 rather than requiring exact
        # equality after a floating-point division and multiplication.
        reconstructed = (conc.astype('float64') * ds.volume.astype('float64')).sum(
            dim=('specie', 'depth', 'y', 'x'), skipna=True)
        np.testing.assert_allclose(reconstructed.values, expected_mass,
                                   rtol=2 * np.finfo(np.float32).eps, atol=0.)

        # Preserve the original diffusion check at every output time.
        cells = (conc.sel(specie=o.num_lmm).isel(depth=0) > 0).sum(dim=('y', 'x'))
        assert np.all(np.diff(cells.values) > 0)


def _metal_run(compound, salinity=35, sea_ice=0, partitioning=True, steps=1, **config):
    """ One-hour steps of dissolved elements of a metal in constant conditions. """
    o = ChemicalDrift(loglevel=50, seed=0)
    o.set_config('general:use_auto_landmask', False)
    o.set_config('chemical:compound', compound)
    o.init_chemical_compound(compound)
    o.set_config('chemical:dynamic_partitioning', partitioning)
    o.set_config('drift:vertical_mixing', False)
    for key, value in config.items():
        o.set_config('chemical:transformations:' + key, value)
    for var, value in {'land_binary_mask': 0, 'sea_water_salinity': salinity,
                       'sea_water_temperature': 10, 'sea_ice_area_fraction': sea_ice,
                       'ocean_mixed_layer_thickness': 20, 'x_wind': 7, 'y_wind': 0,
                       'x_sea_water_velocity': 0, 'y_sea_water_velocity': 0,
                       'sea_floor_depth_below_sea_level': 1000, 'spm': 5}.items():
        o.set_config('environment:constant:' + var, value)
    o.set_config('seed:LMM_fraction', 1)
    o.set_config('seed:particle_fraction', 0)
    o.seed_elements(lon=4, lat=60, z=-1, number=100, radius=0, mass=1.,
                    time=datetime(2023, 6, 1))
    o.run(steps=steps, time_step=3600, time_step_output=3600)
    return o


def test_chemicaldrift_metals_kd_salinity():
    """ Metal Kd decreases with salinity: Kd0*S0/(S0+S); S0 = 0 means no salinity dependency. """

    def sorption_rate(compound, salinity):
        o = _metal_run(compound, salinity=salinity)
        lmm = o.elements.specie == o.num_lmm
        return o.elements.transfer_rates1D[lmm, o.num_prev].mean()

    S0 = 17.  # Copper
    assert np.isclose(sorption_rate('Copper', 35) / sorption_rate('Copper', 0), S0 / (S0 + 35))

    # Mercury: S0 = 0
    assert np.isclose(sorption_rate('Mercury', 35), sorption_rate('Mercury', 0))


def test_chemicaldrift_metals_volatilization():
    """ Only the volatile fraction of dissolved mercury volatilizes, through the open water. """

    def volatilized(compound, **kwargs):
        o = _metal_run(compound, partitioning=False, volatilization=True, **kwargs)
        return o.result.mass_volatilized.isel(time=-1).sum().values

    hg = volatilized('Mercury')                                 # volatile_fraction 0.1
    assert hg > 0
    assert np.isclose(volatilized('Mercury', volatile_fraction=0.2) / hg, 2, rtol=1e-3)
    assert np.isclose(volatilized('Mercury', volatilization_sea_ice=True, sea_ice=0.5) / hg,
                      0.5, rtol=1e-3)
    assert volatilized('Mercury', volatilization_sea_ice=True, sea_ice=1) == 0
    assert volatilized('Copper') == 0                           # volatile_fraction 0

    o = _metal_run('Mercury', partitioning=False, volatilization=True, steps=3)
    assert np.allclose(o.result.mass + o.result.mass_volatilized, 1)


def test_chemicaldrift_seed_cone():
    """Seeding methods that lock the config before calling seed_elements (here seed_cone) work as the first
    seeding: the species set up from chemical:transfer_setup at that point must not raise WrongMode"""
    for setup in ('organics', 'metals', '137Cs_rev'):
        o = ChemicalDrift(loglevel=50)
        o.add_reader(ConstantReader({'x_sea_water_velocity': 0, 'y_sea_water_velocity': 0}))
        o.set_config('chemical:transfer_setup', setup)
        o.seed_cone(lon=[4, 4.2], lat=[60, 60.1], radius=[100, 500], number=50, time=datetime(2023, 1, 1))
        assert o.num_elements_scheduled() == 50
        assert o.get_config('chemical:species:Sediment_reversible')
