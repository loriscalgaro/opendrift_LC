# -*- coding: utf-8 -*-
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
# Copyright 2020, Manuel Aghito, MET Norway

"""
ChemicalDrift is an OpenDrift module for drift and fate of chemicals.
The development of ChemicalDrift was supported by the Horizon 2020 project EMERGE.
Manuel Aghito. Norwegian Meteorological Institute. 2021.
The initial version is based on Radionuclides module by Magne Simonsen
"""

import numpy as np
import json
import os
import logging; logger = logging.getLogger(__name__)

from opendrift.models.physics_methods import seawater_dynamic_viscosity
from opendrift.models.oceandrift import OceanDrift, Lagrangian3DArray
from opendrift.models.basemodel import Mode
from opendrift.models.basemodel.environment import (
    ENVIRONMENT_RANGES, environment_range_bounds, environment_range_valid)
from opendrift.models.chemicaldrift_postprocess import ChemicalDriftPostProcessMixin
from opendrift.config import CONFIG_LEVEL_ESSENTIAL, CONFIG_LEVEL_BASIC, CONFIG_LEVEL_ADVANCED
import pyproj
from datetime import datetime, timezone


class Chemical(Lagrangian3DArray):
    """Container for Chemical element variable definitions."""

    BASE_CHEMICAL_VARIABLES = [
        ('diameter', {'dtype': np.float32, 'units': 'm', 'default': 0.}),
        ('density', {'dtype': np.float32, 'units': 'kg/m^3', 'default': 2650.}),
        ('critstress_factor', {'dtype': np.float32, 'units': '', 'default': 1.0}),
        ('f_OC', {'dtype': np.float32, 'units': '', 'default': 0.01}),
        ('specie', {'dtype': np.int32, 'units': '', 'default': 0}),
        # Particle masses and cumulative chemical sinks are stored in ug; diagnostic rates have separate
        # units.
        ('mass', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 1e3}),
        ('mass_degraded', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_degraded_water', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_degraded_sediment', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_volatilized', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
    ]
    SINGLE_DEGRADATION_VARIABLES = [
        ('mass_photodegraded', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_biodegraded', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_biodegraded_water', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_biodegraded_sediment', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_hydrolyzed', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_hydrolyzed_water', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
        ('mass_hydrolyzed_sediment', {'dtype': np.float32, 'units': 'ug', 'seed': True, 'default': 0}),
    ]
    SINGLE_DEGRADATION_VARIABLE_NAMES = (
    'mass_photodegraded',
    'mass_biodegraded', 'mass_biodegraded_water', 'mass_biodegraded_sediment',
    'mass_hydrolyzed', 'mass_hydrolyzed_water', 'mass_hydrolyzed_sediment',
        )

    # Optional instantaneous degradation diagnostics. The concrete subset is
    # selected from enabled SingleRateConstants processes before seeding.
    DEGRADATION_DIAGNOSTIC_DEFINITIONS = {
        # Shared dimensionless Arrhenius multipliers used by active degradation
        # pathways. These are instantaneous process factors, not cumulative state.
        'degr_arrhenius_factor_water': {
            'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'degr_arrhenius_factor_sediment': {
            'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        # Photolysis optical state/factors and final first-order water rate.
        'photo_extinction_coefficient': {
            'dtype': np.float32, 'units': '1/m', 'seed': True, 'default': np.nan},
        'photo_light_factor': {
            'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'photo_screening_factor': {
            'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'k_photo_water': {
            'dtype': np.float32, 'units': '1/h', 'seed': True, 'default': np.nan},
        # Hydrolysis rates before and after the compartment Arrhenius factor.
        # The pre-temperature rates are already pH-combined and non-negative
        # because they are exact outputs of calc_k_hydro_water/sed().
        'k_hydro_water_pretemp': {
            'dtype': np.float32, 'units': '1/h', 'seed': True, 'default': np.nan},
        'k_hydro_water': {
            'dtype': np.float32, 'units': '1/h', 'seed': True, 'default': np.nan},
        'k_hydro_sediment_pretemp': {
            'dtype': np.float32, 'units': '1/h', 'seed': True, 'default': np.nan},
        'k_hydro_sediment': {
            'dtype': np.float32, 'units': '1/h', 'seed': True, 'default': np.nan},
        # Water biodegradation process-state diagnostics: Monod oxygen
        # interpolation, oxygen-interpolated rate, pH/T factors, and final rate.
        'bio_oxygen_weight_water': {
            'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'k_bio_water_oxygen': {
            'dtype': np.float32, 'units': '1/h', 'seed': True, 'default': np.nan},
        'bio_pH_factor_water': {
            'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'bio_temperature_factor_water': {
            'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'k_bio_water': {
            'dtype': np.float32, 'units': '1/h', 'seed': True, 'default': np.nan},
    }
    DEGRADATION_DIAGNOSTIC_SHARED_WATER = ('degr_arrhenius_factor_water',)
    DEGRADATION_DIAGNOSTIC_SHARED_SEDIMENT = ('degr_arrhenius_factor_sediment',)
    DEGRADATION_DIAGNOSTIC_PHOTOLYSIS = (
        'photo_extinction_coefficient', 'photo_light_factor',
        'photo_screening_factor', 'k_photo_water',
    )
    DEGRADATION_DIAGNOSTIC_HYDROLYSIS_WATER = (
        'k_hydro_water_pretemp', 'k_hydro_water',
    )
    DEGRADATION_DIAGNOSTIC_HYDROLYSIS_SEDIMENT = (
        'k_hydro_sediment_pretemp', 'k_hydro_sediment',
    )
    DEGRADATION_DIAGNOSTIC_BIODEGRADATION_WATER = (
        'bio_oxygen_weight_water', 'k_bio_water_oxygen',
        'bio_pH_factor_water', 'bio_temperature_factor_water',
        'k_bio_water',
    )

    @classmethod
    def degradation_diagnostic_variable_names(
            cls, photodegradation=False, biodegradation=False, hydrolysis=False):
        """Return the exact instantaneous degradation diagnostic schema."""
        photodegradation = bool(photodegradation)
        biodegradation = bool(biodegradation)
        hydrolysis = bool(hydrolysis)

        names = []
        if photodegradation or hydrolysis:
            names.extend(cls.DEGRADATION_DIAGNOSTIC_SHARED_WATER)
        if hydrolysis or biodegradation:
            names.extend(cls.DEGRADATION_DIAGNOSTIC_SHARED_SEDIMENT)
        if photodegradation:
            names.extend(cls.DEGRADATION_DIAGNOSTIC_PHOTOLYSIS)
        if hydrolysis:
            names.extend(cls.DEGRADATION_DIAGNOSTIC_HYDROLYSIS_WATER)
            names.extend(cls.DEGRADATION_DIAGNOSTIC_HYDROLYSIS_SEDIMENT)
        if biodegradation:
            names.extend(cls.DEGRADATION_DIAGNOSTIC_BIODEGRADATION_WATER)

        if len(names) != len(set(names)):
            raise RuntimeError(
                'Duplicate instantaneous degradation diagnostic variable in schema.'
            )
        missing = [
            name for name in names
            if name not in cls.DEGRADATION_DIAGNOSTIC_DEFINITIONS
        ]
        if missing:
            raise RuntimeError(
                'Missing instantaneous degradation diagnostic definition(s): '
                + ', '.join(missing)
            )
        return tuple(names)

    @classmethod
    def degradation_diagnostic_variables(
            cls, photodegradation=False, biodegradation=False, hydrolysis=False):
        """Return Lagrangian variable definitions for the selected schema."""
        names = cls.degradation_diagnostic_variable_names(
            photodegradation, biodegradation, hydrolysis
        )
        return [
            (name, dict(cls.DEGRADATION_DIAGNOSTIC_DEFINITIONS[name]))
            for name in names
        ]

    @classmethod
    def degradation_diagnostic_schema_key(
            cls, photodegradation=False, biodegradation=False, hydrolysis=False):
        """Return only configuration components that alter this output schema."""
        cls.degradation_diagnostic_variable_names(
            photodegradation, biodegradation, hydrolysis
        )
        return (bool(photodegradation), bool(biodegradation), bool(hydrolysis))

    BED_INTERACTION_VARIABLES = [
        ('tau_bx', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_by', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_current', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_effective', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_effective_x', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_effective_y', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('ustar_effective', {'dtype': np.float32, 'units': 'm/s', 'seed': True, 'default': np.nan}),
        ('rho', {'dtype': np.float32, 'units': 'kg/m3', 'seed': True, 'default': np.nan}),
        ('Cd', {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan}),
        ('speed', {'dtype': np.float32, 'units': 'm/s', 'seed': True, 'default': np.nan}),
        ('z_ref', {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan}),
        ('z0', {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan}),
        ('tau_wave', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_other_x', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_other_y', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_other', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('wave_orbital_velocity', {'dtype': np.float32, 'units': 'm/s', 'seed': True, 'default': np.nan}),
        ('wave_excursion', {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan}),
        ('wave_number', {'dtype': np.float32, 'units': '1/m', 'seed': True, 'default': np.nan}),
        ('wave_friction_factor', {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan}),
        ('wave_z0', {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan}),
        ('wave_water_depth', {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan}),
        ('wave_spectral_orbital_velocity', {'dtype': np.float32, 'units': 'm/s', 'seed': True, 'default': np.nan}),
        ('wave_spectral_angular_frequency', {'dtype': np.float32, 'units': 's-1', 'seed': True, 'default': np.nan}),
        ('wave_spectral_representative_period', {'dtype': np.float32, 'units': 's', 'seed': True, 'default': np.nan}),
        ('wave_spectral_representative_excursion', {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan}),
        ('wave_madsen_x', {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan}),
        ('p_res', {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan}),
        ('p_dep', {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan}),
        ('tau_cr_res', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('tau_cr_dep', {'dtype': np.float32, 'units': 'Pa', 'seed': True, 'default': np.nan}),
        ('deposition_stress_factor', {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan}),
    ]
    BED_INTERACTION_VARIABLE_NAMES = (
        'tau_bx','tau_by',
        'tau_current', 'tau_effective',
        'tau_effective_x', 'tau_effective_y',
        'ustar_effective',
        'rho', 'Cd',
        'speed', 'z_ref',
        'z0','tau_wave',
        'tau_other_x', 'tau_other_y', 'tau_other',
        'wave_orbital_velocity', 'wave_excursion', 'wave_number',
        'wave_friction_factor', 'wave_z0', 'wave_water_depth',
        'wave_spectral_orbital_velocity', 'wave_spectral_angular_frequency',
        'wave_spectral_representative_period',
        'wave_spectral_representative_excursion', 'wave_madsen_x',
        'p_res', 'p_dep',
        'tau_cr_res', 'tau_cr_dep', 'deposition_stress_factor',
            )

    LEGACY_BED_INTERACTION_VARIABLE_NAMES = ('speed', 'p_res', 'p_dep')

    # Optional sediment-oxygen diagnostics. Only the subset required by the
    # selected oxygen model is added to the element type when requested.
    SEDIMENT_OXYGEN_DIAGNOSTIC_DEFINITIONS = {
        'sed_o2_used': {'dtype': np.float32, 'units': 'mmol/m3', 'seed': True, 'default': np.nan},
        'sed_o2_biodegradation_weight': {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'sed_o2_bottom': {'dtype': np.float32, 'units': 'mmol/m3', 'seed': True, 'default': np.nan},
        'sed_o2_active_layer_thickness': {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan},
        'sed_o2_porosity': {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'sed_o2_diffusivity': {'dtype': np.float32, 'units': 'm2/s', 'seed': True, 'default': np.nan},
        'sed_o2_diffusivity_molecular': {'dtype': np.float32, 'units': 'm2/s', 'seed': True, 'default': np.nan},
        'sed_o2_permeability': {'dtype': np.float32, 'units': 'm2', 'seed': True, 'default': np.nan},
        'sed_o2_dispersion_factor': {'dtype': np.float32, 'units': '1', 'seed': True, 'default': np.nan},
        'sed_o2_ustar': {'dtype': np.float32, 'units': 'm/s', 'seed': True, 'default': np.nan},
        'sed_o2_bioirrigation_alpha0': {'dtype': np.float32, 'units': 's-1', 'seed': True, 'default': np.nan},
        'sed_o2_bioirrigation_depth_scale': {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan},
        'sed_o2_bioirrigation_flux': {'dtype': np.float32, 'units': 'mmol O2 m-2 s-1', 'seed': True, 'default': np.nan},
        'sed_o2_total_oxygen_uptake': {'dtype': np.float32, 'units': 'mmol O2 m-2 s-1', 'seed': True, 'default': np.nan},
        'sed_o2_dbl_thickness': {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan},
        'sed_o2_k_bl': {'dtype': np.float32, 'units': 'm/s', 'seed': True, 'default': np.nan},
        'sed_o2_surface': {'dtype': np.float32, 'units': 'mmol/m3', 'seed': True, 'default': np.nan},
        'sed_o2_penetration_depth': {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan},
        'sed_o2_consumption_rate': {'dtype': np.float32, 'units': 'mmol O2 m-3 s-1', 'seed': True, 'default': np.nan},
        'sed_o2_flux': {'dtype': np.float32, 'units': 'mmol O2 m-2 s-1', 'seed': True, 'default': np.nan},
        'sed_o2_R_upper': {'dtype': np.float32, 'units': 'mmol O2 m-3 s-1', 'seed': True, 'default': np.nan},
        'sed_o2_R_lower': {'dtype': np.float32, 'units': 'mmol O2 m-3 s-1', 'seed': True, 'default': np.nan},
        'sed_o2_transition_depth': {'dtype': np.float32, 'units': 'm', 'seed': True, 'default': np.nan},
    }

    @classmethod
    def sediment_oxygen_diagnostic_variable_names(
            cls, oxygen_model, oxygen_demand_mode='VOLUMETRIC_RATE',
            porewater_transport='MOLECULAR', bioirrigation_mode='NONE'):
        """Return the exact diagnostic schema for one sediment-O2 setup."""
        common = ['sed_o2_used', 'sed_o2_biodegradation_weight', 'sed_o2_bottom']
        geometry = ['sed_o2_active_layer_thickness']
        transport = ['sed_o2_porosity', 'sed_o2_diffusivity']
        dispersion = [
            'sed_o2_diffusivity_molecular', 'sed_o2_permeability',
            'sed_o2_dispersion_factor', 'sed_o2_ustar',
        ]
        bioirrigation = [
            'sed_o2_bioirrigation_alpha0',
            'sed_o2_bioirrigation_depth_scale',
            'sed_o2_bioirrigation_flux',
            'sed_o2_total_oxygen_uptake',
        ]
        penetration = ['sed_o2_penetration_depth']
        flux = ['sed_o2_flux']
        dbl = ['sed_o2_dbl_thickness', 'sed_o2_k_bl', 'sed_o2_surface']

        if porewater_transport not in ('MOLECULAR', 'PERMEABILITY_DISPERSION'):
            raise ValueError(
                f'Unknown sediment oxygen porewater transport: {porewater_transport!r}'
            )
        if bioirrigation_mode not in ('NONE', 'RADI_GAUSSIAN'):
            raise ValueError(
                f'Unknown sediment oxygen bioirrigation mode: {bioirrigation_mode!r}'
            )

        if oxygen_model == 'FIXED_FRACTION':
            names = common
        elif oxygen_model == 'PRESCRIBED_OPD':
            names = common + geometry + penetration
        elif oxygen_model in ('ZERO_ORDER', 'ZERO_ORDER_DBL'):
            if oxygen_demand_mode not in ('VOLUMETRIC_RATE', 'BENTHIC_FLUX'):
                raise ValueError(
                    'Unknown sediment oxygen demand mode: '
                    f'{oxygen_demand_mode!r}'
                )
            names = common + geometry + transport
            if porewater_transport == 'PERMEABILITY_DISPERSION':
                names += dispersion
            if bioirrigation_mode != 'NONE':
                names += bioirrigation
            if oxygen_model == 'ZERO_ORDER_DBL':
                names += dbl
            names += penetration
            if oxygen_demand_mode == 'VOLUMETRIC_RATE':
                names += ['sed_o2_consumption_rate']
            names += flux
        elif oxygen_model == 'TWO_LAYER_DBL':
            names = common + geometry + transport
            if porewater_transport == 'PERMEABILITY_DISPERSION':
                names += dispersion
            if bioirrigation_mode != 'NONE':
                names += bioirrigation
            names += (
                dbl + penetration + flux
                + ['sed_o2_R_upper', 'sed_o2_R_lower',
                   'sed_o2_transition_depth']
            )
        else:
            raise ValueError(
                f'Unknown sediment oxygen model: {oxygen_model!r}'
            )

        # Preserve deterministic NetCDF variable order and reject accidental
        # duplicate names in future edits.
        if len(names) != len(set(names)):
            raise RuntimeError(
                'Duplicate sediment-oxygen diagnostic variable in schema.'
            )
        return tuple(names)

    @classmethod
    def sediment_oxygen_diagnostic_variables(
            cls, oxygen_model, oxygen_demand_mode='VOLUMETRIC_RATE',
            porewater_transport='MOLECULAR', bioirrigation_mode='NONE'):
        """Return Lagrangian variable definitions for the selected schema."""
        names = cls.sediment_oxygen_diagnostic_variable_names(
            oxygen_model, oxygen_demand_mode, porewater_transport,
            bioirrigation_mode,
        )
        return [
            (name, dict(cls.SEDIMENT_OXYGEN_DIAGNOSTIC_DEFINITIONS[name]))
            for name in names
        ]

    @classmethod
    def sediment_oxygen_diagnostic_schema_key(
            cls, oxygen_model, oxygen_demand_mode='VOLUMETRIC_RATE',
            porewater_transport='MOLECULAR', bioirrigation_mode='NONE'):
        """Return the configuration components that change output schema."""
        # Validation is delegated to the schema builder.
        cls.sediment_oxygen_diagnostic_variable_names(
            oxygen_model, oxygen_demand_mode, porewater_transport,
            bioirrigation_mode,
        )
        if oxygen_model in ('ZERO_ORDER', 'ZERO_ORDER_DBL'):
            return (oxygen_model, oxygen_demand_mode, porewater_transport,
                    bioirrigation_mode)
        if oxygen_model == 'TWO_LAYER_DBL':
            return (oxygen_model, porewater_transport, bioirrigation_mode)
        return (oxygen_model,)

    @classmethod
    def make_element_type(
        cls,
        save_single_degr_mass=False,
        save_degradation_diagnostics=False,
        degradation_photodegradation=False,
        degradation_biodegradation=False,
        degradation_hydrolysis=False,
        save_bed_interaction=False,
        legacy_bed_interaction=False,
        save_sediment_oxygen_diagnostics=False,
        sediment_oxygen_model='FIXED_FRACTION',
        sediment_oxygen_demand_mode='VOLUMETRIC_RATE',
        sediment_oxygen_porewater_transport='MOLECULAR',
        sediment_oxygen_bioirrigation_mode='NONE',
    ):
        """
        Build a concrete Lagrangian3DArray element type from the active
        optional-output settings.
        Must be called before seeding, because element arrays are allocated
        when particles are seeded.
        """
        variables = list(cls.BASE_CHEMICAL_VARIABLES)
        if save_single_degr_mass:
            variables.extend(cls.SINGLE_DEGRADATION_VARIABLES)
        if save_degradation_diagnostics:
            variables.extend(cls.degradation_diagnostic_variables(
                degradation_photodegradation,
                degradation_biodegradation,
                degradation_hydrolysis,
            ))
        if save_bed_interaction:
            if legacy_bed_interaction:
                names = cls.LEGACY_BED_INTERACTION_VARIABLE_NAMES
                variables.extend((name, dict(spec)) for name, spec in cls.BED_INTERACTION_VARIABLES
                    if name in names)
            else:
                variables.extend(cls.BED_INTERACTION_VARIABLES)
        if save_sediment_oxygen_diagnostics:
            variables.extend(cls.sediment_oxygen_diagnostic_variables(
                sediment_oxygen_model,
                sediment_oxygen_demand_mode,
                sediment_oxygen_porewater_transport,
                sediment_oxygen_bioirrigation_mode,
            ))
        class ChemicalElement(Lagrangian3DArray):
            """Concrete Chemical element type for this run configuration."""
            pass
        ChemicalElement.variables = Lagrangian3DArray.add_variables(variables)
        return ChemicalElement



class ChemicalDrift(ChemicalDriftPostProcessMixin, OceanDrift):
    """Chemical particle trajectory model based on the OpenDrift framework.
        Developed at MET Norway

        Generic module for particles that are subject to vertical turbulent
        mixing with the possibility for positive or negative buoyancy

        Particles could be e.g. oil droplets, plankton, or sediments

        Chemical functionality include interactions with solid matter
        (particles and sediments) through transformation processes, implemented
        with stochastic approach for dynamic partitioning.

        Under construction.
    """
    ###########################################################################
    # Class metadata, element type, and required-variable groups
    ###########################################################################

    ElementType = Chemical.make_element_type(
        save_single_degr_mass=False,
        save_degradation_diagnostics=False,
        save_bed_interaction=False,
        legacy_bed_interaction=False,
        save_sediment_oxygen_diagnostics=False,
    )

    required_variables = {}

    # Finite framework sentinels used to carry reader gaps through OpenDrift
    # until ChemicalDrift can apply its variable-specific fallback policy.
    # These are missing-data markers only; they are unrelated to the numerical
    # near-zero tolerances defined below.
    _ENV_NEGATIVE_SENTINEL = -1.0
    _ENV_NONPOSITIVE_SENTINEL = 0.0
    _ENV_SIGNED_VECTOR_SENTINEL = float(np.float32(9.969209968386869e36))

    BASE_REQUIRED_VARIABLES = {
        # Hydrodynamics
        'x_sea_water_velocity': {'fallback': None},                            # m/s
        'y_sea_water_velocity': {'fallback': None},                            # m/s
        'upward_sea_water_velocity': {'fallback': 0},                          # m/s
        'sea_surface_height': {'fallback': 0},                                 # m
        'x_wind': {'fallback': 0},                                             # m/s
        'y_wind': {'fallback': 0},                                             # m/s
        'ocean_vertical_diffusivity': {'fallback': 0.0001, 'profiles': True},  # m2/s
        'horizontal_diffusivity': {'fallback': 0, 'important': False},         # m2/s
        'land_binary_mask': {'fallback': None},                                # unitless, 0/1 or bool
        'wetdry_state': {'fallback': -1, 'important': False},                 # optional 1 WET, 0 DRY, -1 UNKNOWN
        'sea_floor_depth_below_sea_level': {'fallback': 10000},                # m, positive downward
        # Needed by terminal velocity and many temperature/salinity corrections
        'sea_water_temperature': {'fallback': 10, 'profiles': True},           # degC
        'sea_water_salinity': {'fallback': 34, 'profiles': True},              # PSU
    }
    PARTITIONING_REQUIRED_VARIABLES = {
        # Dynamic partitioning / carrier concentrations
        'doc': {'fallback': 0.0},                                              # mmol C/kg
        'spm': {'fallback': 1},                                                # g/m3
        # Organic-carbon fractions
        'f_OC_spm': {'fallback': _ENV_NEGATIVE_SENTINEL},                                        # gOC/g
        'f_OC_sed': {'fallback': _ENV_NEGATIVE_SENTINEL},                                        # gOC/g
        # pH fields used for pH-dependent sorption/speciation corrections
        'sea_water_ph_reported_on_total_scale': {'fallback': 8.1, 'profiles': True,}, # pH units, dimensionless
        'pH_sediment': {'fallback': 6.9, 'profiles': False,},                         # pH units, dimensionless
        # Needed by _spm_g_m3() and _doc_mmolkg() when vertical reader levels  are not supplied.
        'ocean_mixed_layer_thickness': {'fallback': 50,'important': False,},   # m
    }
    SEDIMENT_EXCHANGE_REQUIRED_VARIABLES = {
        # Sediment-layer geometry
        'active_sediment_layer_thickness': {'fallback': _ENV_NEGATIVE_SENTINEL},                    # m
        'interaction_sediment_layer_thickness': {'fallback': 0},               # m
        # Needed to check sediment exchange by adsorption/desorption.
        'ocean_mixed_layer_thickness': {'fallback': 50,'important': False,},   # m
        # Local organic-carbon fractions used when updating f_OC after particle/sediment transitions.
        'f_OC_spm': {'fallback': _ENV_NEGATIVE_SENTINEL},                                        # gOC/g
        'f_OC_sed': {'fallback': _ENV_NEGATIVE_SENTINEL},                                        # gOC/g
    }
    DIRECT_CURRENT_STRESS_REQUIRED_VARIABLES = {
        # Explicit DIRECT hydro-model current bed stress
        'sea_floor_current_stress': {'fallback': -1.0, 'important': False},    # Pa
        # Finite negative fallback is used as physically invalid sentinel and is therefore rejected explicitly by
        # _direct_current_stress_array() at runtime
    }
    SEDIMENT_BOTTOM_VELOCITY_REQUIRED_VARIABLES = {
    # Needed by LOG_Z0 and GRAIN_D50 fallback stress modes
    'x_bottom_sea_water_velocity': {'fallback': _ENV_SIGNED_VECTOR_SENTINEL, 'important': False,},       # m/s
    'y_bottom_sea_water_velocity': {'fallback': _ENV_SIGNED_VECTOR_SENTINEL, 'important': False,},       # m/s
    'bottom_layer_thickness': {'fallback': 0.0, 'important': False,},          # m
    }
    SEDIMENT_LOG_Z0_REQUIRED_VARIABLES = {
        # Roughness for the LOG_Z0 current law and LOG_Z0 wave friction.
        'sea_floor_roughness_length': {'fallback': 0.0, 'important': False,},  # m
    }
    SEDIMENT_GRAIN_D50_REQUIRED_VARIABLES = {
        # Needed by GRAIN_D50 mode if a mapped bed grain size is available.
        # In USER critical-stress mode, mapped d50 is rejected
        'sea_floor_d50': {'fallback': 0, 'important': False,},                 # m
    }
    SEDIMENT_BULK_FLOW_REQUIRED_VARIABLES = {
        # Needed by MANNING, CHEZY, WHITE_COLEBROOK modes
        'x_depth_averaged_sea_water_velocity': {'fallback': _ENV_SIGNED_VECTOR_SENTINEL, 'important': False,},  # m/s
        'y_depth_averaged_sea_water_velocity': {'fallback': _ENV_SIGNED_VECTOR_SENTINEL, 'important': False,},  # m/s
        'hydraulic_radius': {'fallback': 0, 'important': False,},                     # m
    }
    SEDIMENT_RESUSPENSION_REQUIRED_VARIABLES = {
        # Optional mapped cohesive erodibility
        'sea_floor_erodibility_Kd': {'fallback': _ENV_NEGATIVE_SENTINEL, 'important': False,},       # kg m-2 s-1 Pa-1
        # Optional mapped critical shear stress
        'sea_floor_resuspension_critstress': {'fallback': 0, 'important': False,}, # Pa
    }
    OTHER_STRESS_REQUIRED_VARIABLES = {
        # Optional externally supplied directional bed-stress contribution.
        # Components are signed; the large finite sentinel is outside the
        # physical range but preserves negative stresses as valid values.
        'x_sea_floor_other_stress': {
            'fallback': _ENV_SIGNED_VECTOR_SENTINEL, 'important': False,},  # Pa
        'y_sea_floor_other_stress': {
            'fallback': _ENV_SIGNED_VECTOR_SENTINEL, 'important': False,},  # Pa
    }
    # Calculated-wave forcing is split into two CF spectrum families.  The
    # selected family is resolved once per run; Hs, period, and (when needed)
    # direction are never mixed across TOTAL and WIND_SEA.
    WAVE_STRESS_REQUIRED_VARIABLES = {
        # TOTAL sea: wind sea + swell.
        'sea_surface_wave_significant_height': {'fallback': 0.0},
    }
    SOULSBY_TP_REQUIRED_VARIABLES = {
        'sea_surface_wave_period_at_variance_spectral_density_maximum': {
            'fallback': _ENV_NONPOSITIVE_SENTINEL, 'important': False},
    }
    JONSWAP_MADSEN_TM02_REQUIRED_VARIABLES = {
        # Exact CF second-frequency-moment mean period; never relabelled as Tp.
        'sea_surface_wave_mean_period_from_variance_spectral_density_second_frequency_moment': {
            'fallback': _ENV_NONPOSITIVE_SENTINEL, 'important': False},
    }
    WAVE_DIRECTION_REQUIRED_VARIABLES = {
        'sea_surface_wave_to_direction': {
            'fallback': _ENV_NEGATIVE_SENTINEL, 'important': False},
        'sea_surface_wave_from_direction': {
            'fallback': _ENV_NEGATIVE_SENTINEL, 'important': False},
    }

    WIND_WAVE_STRESS_REQUIRED_VARIABLES = {
        # WIND_SEA only: excludes swell by CF definition.
        'sea_surface_wind_wave_significant_height': {'fallback': 0.0},
    }
    WIND_SOULSBY_TP_REQUIRED_VARIABLES = {
        'sea_surface_wind_wave_period_at_variance_spectral_density_maximum': {
            'fallback': _ENV_NONPOSITIVE_SENTINEL, 'important': False},
    }
    WIND_JONSWAP_MADSEN_TM02_REQUIRED_VARIABLES = {
        'sea_surface_wind_wave_mean_period_from_variance_spectral_density_second_frequency_moment': {
            'fallback': _ENV_NONPOSITIVE_SENTINEL, 'important': False},
    }
    WIND_WAVE_DIRECTION_REQUIRED_VARIABLES = {
        'sea_surface_wind_wave_to_direction': {
            'fallback': _ENV_NEGATIVE_SENTINEL, 'important': False},
        'sea_surface_wind_wave_from_direction': {
            'fallback': _ENV_NEGATIVE_SENTINEL, 'important': False},
    }
    DIRECT_WAVE_STRESS_REQUIRED_VARIABLES = {
        # Wave-only stress amplitude [Pa], not total wave-current stress.
        'sea_floor_wave_stress': {'fallback': _ENV_NEGATIVE_SENTINEL},
    }
    VOLATILIZATION_REQUIRED_VARIABLES = {
        'ocean_mixed_layer_thickness': {'fallback': 50,'important': False,},          # m
        'sea_water_ph_reported_on_total_scale': {'fallback': 8.1, 'profiles': True,}, # pH units
    }
    SEA_ICE_REQUIRED_VARIABLES = {
        'sea_ice_area_fraction': {'fallback': 0, 'important': False},  # fraction, 0..1
    }
    HYDROLYSIS_REQUIRED_VARIABLES = {
        'sea_water_ph_reported_on_total_scale': {'fallback': 8.1, 'profiles': True,}, # pH units, dimensionless
        'pH_sediment': {'fallback': 6.9, 'profiles': False,},                         # pH units, dimensionless
    }
    BIODEGRADATION_REQUIRED_VARIABLES = {
        # Dissolved oxygen used for biodegradation oxygen correction
        'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water': {
            'fallback': 225, 'profiles': True,},                               # mmol/m3
        'sea_water_ph_reported_on_total_scale': {'fallback': 8.1, 'profiles': True,}, # pH units, dimensionless
        'pH_sediment': {'fallback': 6.9, 'profiles': False,},                         # pH units, dimensionless
    }
    # Optional mapped sediment-oxygen fields used only by the selected
    # sediment oxygen model. Finite out-of-domain sentinels carry local reader
    # gaps through OpenDrift; ChemicalDrift decodes them before applying the
    # established map -> config or map -> derived fallback rules.
    SEDIMENT_OXYGEN_GEOMETRY_REQUIRED_VARIABLES = {
        'active_sediment_layer_thickness': {'fallback': _ENV_NEGATIVE_SENTINEL,
            'important': False, 'profiles': False,},  # m
    }

    SEDIMENT_OXYGEN_OPD_REQUIRED_VARIABLES = {
        'sediment_oxygen_penetration_depth': {'fallback': _ENV_NEGATIVE_SENTINEL,
            'important': False,'profiles': False,},  # m
    }

    SEDIMENT_OXYGEN_TRANSPORT_REQUIRED_VARIABLES = {
        'sea_floor_porosity': {'fallback': _ENV_NONPOSITIVE_SENTINEL,
            'important': False,'profiles': False,},  # 1, m3 pore water / m3 bulk sediment
        'sediment_oxygen_diffusivity': {'fallback': _ENV_NONPOSITIVE_SENTINEL,
            'important': False, 'profiles': False,},  # m2/s, effective molecular pore-water diffusivity
    }

    SEDIMENT_OXYGEN_PERMEABILITY_REQUIRED_VARIABLES = {
        'sea_floor_permeability': {'fallback': _ENV_NONPOSITIVE_SENTINEL,
            'important': False, 'profiles': False,},  # m2
    }

    SEDIMENT_OXYGEN_BIOIRRIGATION_REQUIRED_VARIABLES = {
        'sediment_bioirrigation_alpha0': {'fallback': _ENV_NEGATIVE_SENTINEL,
            'important': False, 'profiles': False,},  # s-1
        'sediment_bioirrigation_depth_scale': {'fallback': _ENV_NONPOSITIVE_SENTINEL,
            'important': False, 'profiles': False,},  # m
    }

    SEDIMENT_OXYGEN_VOLUMETRIC_REQUIRED_VARIABLES = {
        'sediment_oxygen_consumption_rate': {'fallback': _ENV_NEGATIVE_SENTINEL,
            'important': False, 'profiles': False,},  # mmol O2 m-3 bulk sediment s-1
    }

    SEDIMENT_OXYGEN_FLUX_REQUIRED_VARIABLES = {
        'benthic_oxygen_flux': {'fallback': _ENV_NEGATIVE_SENTINEL,
            'important': False, 'profiles': False,},  # mmol O2 m-2 s-1, positive into sediment
    }

    SEDIMENT_OXYGEN_DBL_REQUIRED_VARIABLES = {
        'diffusive_boundary_layer_thickness': {'fallback': _ENV_NONPOSITIVE_SENTINEL,
            'important': False, 'profiles': False,},  # m
    }

    SEDIMENT_OXYGEN_TWO_LAYER_REQUIRED_VARIABLES = {
        'sediment_oxygen_consumption_rate_upper': {'fallback': _ENV_NEGATIVE_SENTINEL,
            'important': False, 'profiles': False,},  # mmol O2 m-3 bulk sediment s-1
        'sediment_oxygen_consumption_rate_lower': {'fallback': _ENV_NEGATIVE_SENTINEL,
            'important': False, 'profiles': False,},  # mmol O2 m-3 bulk sediment s-1
        'sediment_oxygen_reactivity_transition_depth': {'fallback': _ENV_NEGATIVE_SENTINEL,
            'important': False, 'profiles': False,},  # m
    }

    PHOTODEGRADATION_REQUIRED_VARIABLES = {
        # Light and water-column attenuation fields
        'solar_irradiance': {'fallback': 241,'important': False,},             # W/m2, or Ly/day if chemical:transformations:solar_input_unit = 'Ly_day'
        'mole_concentration_of_phytoplankton_expressed_as_carbon_in_sea_water': {
            'fallback': 0, 'profiles': True,},                                 # mmol C/m3
        'ocean_mixed_layer_thickness': {'fallback': 50,'important': False,},   # m
        'doc': {'fallback': 0.0},                                              # mmol C/kg
        'spm': {'fallback': 1},                                                # g/m3
    }

    # Class-level superset of all environmental variables that can be required.
    # OpenDrift registers environment:fallback:* configuration keys during
    # BaseModel/OceanDrift construction from the class-level required_variables.
    # The runtime subset is still rebuilt later in prepare_run().
    required_variables = {}
    for _required_group in (
        BASE_REQUIRED_VARIABLES,
        PARTITIONING_REQUIRED_VARIABLES,
        SEDIMENT_EXCHANGE_REQUIRED_VARIABLES,
        DIRECT_CURRENT_STRESS_REQUIRED_VARIABLES,
        SEDIMENT_BOTTOM_VELOCITY_REQUIRED_VARIABLES,
        SEDIMENT_LOG_Z0_REQUIRED_VARIABLES,
        SEDIMENT_GRAIN_D50_REQUIRED_VARIABLES,
        SEDIMENT_BULK_FLOW_REQUIRED_VARIABLES,
        SEDIMENT_RESUSPENSION_REQUIRED_VARIABLES,
        OTHER_STRESS_REQUIRED_VARIABLES,
        WAVE_STRESS_REQUIRED_VARIABLES,
        SOULSBY_TP_REQUIRED_VARIABLES,
        JONSWAP_MADSEN_TM02_REQUIRED_VARIABLES,
        WAVE_DIRECTION_REQUIRED_VARIABLES,
        WIND_WAVE_STRESS_REQUIRED_VARIABLES,
        WIND_SOULSBY_TP_REQUIRED_VARIABLES,
        WIND_JONSWAP_MADSEN_TM02_REQUIRED_VARIABLES,
        WIND_WAVE_DIRECTION_REQUIRED_VARIABLES,
        DIRECT_WAVE_STRESS_REQUIRED_VARIABLES,
        VOLATILIZATION_REQUIRED_VARIABLES,
        SEA_ICE_REQUIRED_VARIABLES,
        HYDROLYSIS_REQUIRED_VARIABLES,
        BIODEGRADATION_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_GEOMETRY_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_OPD_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_TRANSPORT_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_PERMEABILITY_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_BIOIRRIGATION_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_VOLUMETRIC_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_FLUX_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_DBL_REQUIRED_VARIABLES,
        SEDIMENT_OXYGEN_TWO_LAYER_REQUIRED_VARIABLES,
        PHOTODEGRADATION_REQUIRED_VARIABLES,
    ):
        required_variables.update(_required_group)
    del _required_group

    # ChemicalDrift-owned missing-data policy metadata. Physical fallback
    # formulas remain in the existing helper functions; this registry only
    # defines how framework-level reader gaps are carried to those helpers.
    ENVIRONMENT_INPUT_POLICIES = {
        'f_OC_spm': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'POSITIVE_FRACTION', 'config_key': 'chemical:transformations:fOC_SPM',
            'zero_is_physical': False},
        'f_OC_sed': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'POSITIVE_FRACTION', 'config_key': 'chemical:transformations:fOC_sed',
            'zero_is_physical': False},
        'sea_floor_erodibility_Kd': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:erodibility_Kd',
            'zero_is_physical': True},
        'sea_floor_current_stress': {'policy': 'LOCAL_REJECT', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'zero_is_physical': True},
        'sea_floor_wave_stress': {'policy': 'LOCAL_REJECT', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'zero_is_physical': True},
        'x_bottom_sea_water_velocity': {'policy': 'CONDITIONAL', 'sentinel': _ENV_SIGNED_VECTOR_SENTINEL,
            'domain': 'SIGNED', 'zero_is_physical': True},
        'y_bottom_sea_water_velocity': {'policy': 'CONDITIONAL', 'sentinel': _ENV_SIGNED_VECTOR_SENTINEL,
            'domain': 'SIGNED', 'zero_is_physical': True},
        'x_depth_averaged_sea_water_velocity': {'policy': 'CONDITIONAL', 'sentinel': _ENV_SIGNED_VECTOR_SENTINEL,
            'domain': 'SIGNED', 'zero_is_physical': True},
        'y_depth_averaged_sea_water_velocity': {'policy': 'CONDITIONAL', 'sentinel': _ENV_SIGNED_VECTOR_SENTINEL,
            'domain': 'SIGNED', 'zero_is_physical': True},
        'sea_surface_wave_period_at_variance_spectral_density_maximum': {
            'policy': 'CONDITIONAL', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'zero_is_physical': False},
        'sea_surface_wave_mean_period_from_variance_spectral_density_second_frequency_moment': {
            'policy': 'CONDITIONAL', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'zero_is_physical': False},
        'sea_surface_wave_to_direction': {'policy': 'CONDITIONAL', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'BEARING', 'zero_is_physical': True},
        'sea_surface_wave_from_direction': {'policy': 'CONDITIONAL', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'BEARING', 'zero_is_physical': True},
        'sea_surface_wind_wave_period_at_variance_spectral_density_maximum': {
            'policy': 'CONDITIONAL', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'zero_is_physical': False},
        'sea_surface_wind_wave_mean_period_from_variance_spectral_density_second_frequency_moment': {
            'policy': 'CONDITIONAL', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'zero_is_physical': False},
        'sea_surface_wind_wave_to_direction': {
            'policy': 'CONDITIONAL', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'BEARING', 'zero_is_physical': True},
        'sea_surface_wind_wave_from_direction': {
            'policy': 'CONDITIONAL', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'BEARING', 'zero_is_physical': True},
        'x_sea_floor_other_stress': {
            'policy': 'LOCAL_REJECT', 'sentinel': _ENV_SIGNED_VECTOR_SENTINEL,
            'domain': 'SIGNED', 'zero_is_physical': True},
        'y_sea_floor_other_stress': {
            'policy': 'LOCAL_REJECT', 'sentinel': _ENV_SIGNED_VECTOR_SENTINEL,
            'domain': 'SIGNED', 'zero_is_physical': True},
        'active_sediment_layer_thickness': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:mixing_depth',
            'zero_is_physical': True},
        'interaction_sediment_layer_thickness': {'policy': 'CONFIG', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:layer_thickness',
            'zero_is_physical': False},
        'bottom_layer_thickness': {'policy': 'CONFIG', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:bottom_layer_thickness',
            'zero_is_physical': False},
        'sea_floor_roughness_length': {'policy': 'CONFIG', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:roughness_length',
            'zero_is_physical': False},
        'sea_floor_d50': {'policy': 'CONFIG', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:d50',
            'zero_is_physical': False},
        'hydraulic_radius': {'policy': 'DERIVED', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:bulk_hydraulic_radius',
            'resolution': 'CONFIG_THEN_DERIVED', 'zero_is_physical': False},
        'sea_floor_resuspension_critstress': {'policy': 'DERIVED', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'resolution': 'MODE_DEPENDENT',
            'zero_is_physical': False},
        'sediment_oxygen_penetration_depth': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:oxygen_penetration_depth',
            'zero_is_physical': True},
        'sea_floor_porosity': {'policy': 'CONFIG', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:porosity',
            'zero_is_physical': False},
        'sediment_oxygen_diffusivity': {'policy': 'DERIVED', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'zero_is_physical': False},
        'sea_floor_permeability': {'policy': 'CONFIG', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:oxygen_permeability',
            'zero_is_physical': False},
        'sediment_bioirrigation_alpha0': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:oxygen_bioirrigation_alpha0',
            'zero_is_physical': True},
        'sediment_bioirrigation_depth_scale': {'policy': 'CONFIG', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:oxygen_bioirrigation_depth_scale',
            'zero_is_physical': False},
        'sediment_oxygen_consumption_rate': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:oxygen_consumption_rate',
            'zero_is_physical': True},
        'benthic_oxygen_flux': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:benthic_oxygen_flux',
            'zero_is_physical': True},
        'diffusive_boundary_layer_thickness': {'policy': 'CONFIG', 'sentinel': _ENV_NONPOSITIVE_SENTINEL,
            'domain': 'GT_ZERO', 'config_key': 'chemical:sediment:oxygen_dbl_thickness',
            'zero_is_physical': False},
        'sediment_oxygen_consumption_rate_upper': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:oxygen_consumption_rate_upper',
            'zero_is_physical': True},
        'sediment_oxygen_consumption_rate_lower': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:oxygen_consumption_rate_lower',
            'zero_is_physical': True},
        'sediment_oxygen_reactivity_transition_depth': {'policy': 'CONFIG', 'sentinel': _ENV_NEGATIVE_SENTINEL,
            'domain': 'GE_ZERO', 'config_key': 'chemical:sediment:oxygen_reactivity_transition_depth',
            'zero_is_physical': True},
    }

    # Reporting policy is intentionally separate from the sentinel transport
    # policy above. Older ChemicalDrift variables keep their established finite
    # physical defaults; Environment provenance tells the report whether a value
    # came from a source or from that default.
    ENVIRONMENT_DATA_QUALITY_POLICIES = {}
    for _dq_name, _dq_policy in ENVIRONMENT_INPUT_POLICIES.items():
        _dq_copy = dict(_dq_policy)
        _dq_copy['mechanism'] = 'SENTINEL'
        _dq_copy.setdefault('warn_on_fallback', True)
        ENVIRONMENT_DATA_QUALITY_POLICIES[_dq_name] = _dq_copy
    del _dq_name, _dq_policy, _dq_copy

    ENVIRONMENT_DATA_QUALITY_POLICIES.update({
        'x_sea_water_velocity': {
            'policy': 'HARD', 'domain': 'SIGNED', 'fallback': None,
            'zero_is_physical': True, 'mechanism': 'NONE',
            'warn_on_fallback': True},
        'y_sea_water_velocity': {
            'policy': 'HARD', 'domain': 'SIGNED', 'fallback': None,
            'zero_is_physical': True, 'mechanism': 'NONE',
            'warn_on_fallback': True},
        'upward_sea_water_velocity': {
            'policy': 'DEFAULT', 'domain': 'SIGNED', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'sea_surface_height': {
            'policy': 'DEFAULT', 'domain': 'FINITE', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'x_wind': {
            'policy': 'DEFAULT', 'domain': 'SIGNED', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'y_wind': {
            'policy': 'DEFAULT', 'domain': 'SIGNED', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'ocean_vertical_diffusivity': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 0.0001,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'horizontal_diffusivity': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'land_binary_mask': {
            'policy': 'HARD', 'domain': 'FINITE', 'fallback': None,
            'zero_is_physical': True, 'mechanism': 'NONE',
            'warn_on_fallback': True},
        'wetdry_state': {
            'policy': 'DEFAULT', 'domain': 'FINITE', 'fallback': -1,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'sea_floor_depth_below_sea_level': {
            'policy': 'DEFAULT', 'domain': 'SIGNED', 'fallback': 10000.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'resolution': 'GENERIC_DEFAULT_WAVE_SOURCE_REQUIRED',
            'warn_on_fallback': False},
        'sea_water_temperature': {
            'policy': 'DEFAULT', 'domain': 'ENVIRONMENT_RANGE', 'fallback': 10.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'sea_water_salinity': {
            'policy': 'DEFAULT', 'domain': 'ENVIRONMENT_RANGE', 'fallback': 34.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'doc': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'spm': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 1.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'sea_water_ph_reported_on_total_scale': {
            'policy': 'DEFAULT', 'domain': 'ENVIRONMENT_PH', 'fallback': 8.1,
            'ph_config_prefix': 'chemical:environment:seawater_ph',
            'zero_is_physical': False, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'pH_sediment': {
            'policy': 'DEFAULT', 'domain': 'ENVIRONMENT_PH', 'fallback': 6.9,
            'ph_config_prefix': 'chemical:environment:sediment_ph',
            'zero_is_physical': False, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'sea_ice_area_fraction': {
            'policy': 'DEFAULT', 'domain': 'UNIT_INTERVAL', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'ocean_mixed_layer_thickness': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 50.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 225.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'solar_irradiance': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 241.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'mole_concentration_of_phytoplankton_expressed_as_carbon_in_sea_water': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'warn_on_fallback': False},
        'sea_surface_wave_significant_height': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'source_required_pre_run': True, 'warn_on_fallback': True},
        'sea_surface_wind_wave_significant_height': {
            'policy': 'DEFAULT', 'domain': 'GE_ZERO', 'fallback': 0.0,
            'zero_is_physical': True, 'mechanism': 'FRAMEWORK_DEFAULT',
            'source_required_pre_run': True, 'warn_on_fallback': True},
    })

    # No source for this optional contribution means that the contribution is
    # not provided. If a source exists, local gaps remain strict errors.
    for _other_stress_name in (
            'x_sea_floor_other_stress', 'y_sea_floor_other_stress'):
        ENVIRONMENT_DATA_QUALITY_POLICIES[_other_stress_name] = dict(
            ENVIRONMENT_INPUT_POLICIES[_other_stress_name],
            policy='OPTIONAL_SOURCE_LOCAL_REJECT',
            mechanism='SENTINEL',
            warn_on_fallback=True,
        )
    del _other_stress_name

    # The conditional local semantics do not weaken the pre-run source
    # requirement for calculated-wave period or SOULSBY_CLARKE direction.
    ENVIRONMENT_DATA_QUALITY_POLICIES[
        'sea_surface_wave_period_at_variance_spectral_density_maximum'
    ]['source_required_pre_run'] = True
    ENVIRONMENT_DATA_QUALITY_POLICIES[
        'sea_surface_wave_mean_period_from_variance_spectral_density_second_frequency_moment'
    ]['source_required_pre_run'] = True
    ENVIRONMENT_DATA_QUALITY_POLICIES[
        'sea_surface_wave_to_direction'
    ]['source_required_pre_run'] = True
    ENVIRONMENT_DATA_QUALITY_POLICIES[
        'sea_surface_wave_from_direction'
    ]['source_required_pre_run'] = True
    ENVIRONMENT_DATA_QUALITY_POLICIES[
        'sea_surface_wind_wave_period_at_variance_spectral_density_maximum'
    ]['source_required_pre_run'] = True
    ENVIRONMENT_DATA_QUALITY_POLICIES[
        'sea_surface_wind_wave_mean_period_from_variance_spectral_density_second_frequency_moment'
    ]['source_required_pre_run'] = True
    ENVIRONMENT_DATA_QUALITY_POLICIES[
        'sea_surface_wind_wave_to_direction'
    ]['source_required_pre_run'] = True
    ENVIRONMENT_DATA_QUALITY_POLICIES[
        'sea_surface_wind_wave_from_direction'
    ]['source_required_pre_run'] = True

    # Absolute numerical-zero tolerances for physical quantities where exact
    # zero is a valid state. These are deliberately unit-specific and are used
    # with rtol=0 semantics; they are not generic model tolerances.
    _BED_STRESS_ZERO_ATOL_PA = 1.0e-12
    _WAVE_HEIGHT_ZERO_ATOL_M = 1.0e-12
    _WAVE_BEARING_BOUNDARY_ATOL_DEG = 1.0e-10
    # Fixed numerical policy for the TM02-native standard-JONSWAP branch.
    _JONSWAP_X_MIN = 0.02
    _JONSWAP_X_MAX = 100.0
    _JONSWAP_SPECTRAL_POINTS = 512
    _JONSWAP_SIGMA_LOW = 0.07
    _JONSWAP_SIGMA_HIGH = 0.09
    _WAVE_SPECTRAL_BATCH_SIZE = 2048
    # Tanaka & Thu (1994) full-range wave friction factor (waves alone).
    # The smooth-turbulent law (their Eq. 17) is stated effective for
    # 1e5 <= Ra <= 1e7.  Below 1e5 the term is dropped (the flow is laminar
    # below Ra = 2.5e5 by the paper's own criterion; the term contributes at
    # most ~0.09 % of f_w at Ra = 1e5).  Above 1e7 the run is stopped wherever
    # the smooth term still contributes more than this relative fraction.
    _TT_SMOOTH_RA_MIN = 1.0e5
    _TT_SMOOTH_RA_MAX = 1.0e7
    _TT_SMOOTH_CONTRIBUTION_RTOL = 1.0e-6
    # The rough-turbulent law (their Eq. 10) has no stated range.  It is used
    # only for a_r/k_s >= 0.2, the lowest a/k covered by rough oscillatory-flow
    # friction formulas (Dixen et al., 2008, 0.2 < a/k < 4; Myrhaug et al.,
    # 2024, recommended for a/k > 0.2).  Below it, the term is dropped where,
    # evaluated at the a/k = 0.2 edge, it contributes no more than the same
    # relative fraction of f_w; otherwise the run is stopped.
    _TT_ROUGH_A_KS_MIN = 0.2
    _TT_ROUGH_CONTRIBUTION_RTOL = 1.0e-6
    _SED_O2_CONC_ZERO_ATOL_MMOL_M3 = 1.0e-12
    _SED_LENGTH_ZERO_ATOL_M = 1.0e-12
    _SED_O2_RATE_ZERO_ATOL_MMOL_M3_S = 1.0e-18
    _SED_O2_FLUX_ZERO_ATOL_MMOL_M2_S = 1.0e-18
    _SED_BIOIRRIGATION_RATE_ZERO_ATOL_S_1 = 1.0e-18

    ###########################################################################
    # Set-up and OpenDrift lifecycle
    ###########################################################################
    def __init__(self, *args, **kwargs):
        # Calling general constructor of parent class
        super(ChemicalDrift, self).__init__(*args, **kwargs)

        self._add_config(
            {
            'chemical:transfer_setup': {'type': 'enum',
                'enum': ['Sandnesfj_Al','metals', '137Cs_rev', 'custom', 'organics'], 'default': 'custom',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Define partitioning scheme'},
            'chemical:dynamic_partitioning': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle dynamic partitioning'},
            'chemical:slowly_fraction': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_ADVANCED, 'description': ''},
            'chemical:irreversible_fraction': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_ADVANCED, 'description': ''},
            'chemical:dissolved_diameter': {'type': 'float', 'default': 0,
                'min': 0, 'max': 100e-6, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Effective diameter assigned to dissolved elements.'},
            'chemical:particle_diameter': {'type': 'float', 'default': 5e-6,
                'min': 0, 'max': 100e-6, 'units': 'm',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Median diameter of sediment/SPM carrier particles, used as the median of the log-normal particle-diameter distribution.'},
            'chemical:doc_particle_diameter': {'type': 'float', 'default': 5e-6,
                'min': 0, 'max': 100e-6, 'units': 'm',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Median diameter of DOC/DOM aggregates in marine water, used as the median of the log-normal DOC-aggregate diameter distribution.'}, # https://doi.org/10.1038/246170a0
            'chemical:particle_concentration_half_depth': {'type': 'float', 'default': 20,
                'min': 0, 'max': 100, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ''},
            'chemical:doc_concentration_half_depth': {'type': 'float', 'default': 1000, # TODO: check better
                'min': 0, 'max': 3000, 'units': 'm',                                    # Vertical conc drops more slowly slower than for SPM
                'level': CONFIG_LEVEL_ADVANCED, 'description': ''},                     # example: 10.3389/fmars.2017.00436. lower limit around 40 umol/L
            'chemical:particle_diameter_uncertainty': {'type': 'float', 'default': 0.35,# https://www.hec.usace.army.mil/confluence/rasdocs/d2sd/ras2dsedtr/latest/model-description/water-and-sediment-properties/sediment-properties
                'min': 0, 'max': 5, 'units': '',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Log-space standard deviation sigma_ln of the particle-diameter distribution, used in a log-normal sampling around chemical:particle_diameter interpreted as the median diameter.'},
            'chemical:doc_particle_diameter_uncertainty': {'type': 'float', 'default': 0.70, # https://doi.org/10.1038/35248
                'min': 0, 'max': 5, 'units': '',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Log-space standard deviation sigma_ln of the DOC-aggregate diameter distribution, used in a log-normal sampling around chemical:doc_particle_diameter interpreted as the median diameter.'},
            'seed:LMM_fraction': {'type': 'float','default': .1,
                'min': 0, 'max': 1, 'units': '',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Fraction of dissolved elements at seeding'},
            'seed:particle_fraction': {'type': 'float','default': 0.9,
                'min': 0, 'max': 1, 'units': '',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Fraction of SPM elements at seeding'},
            # Species
            'chemical:species:LMM': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle LMM specie'},
            'chemical:species:LMMcation': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle LMMcation specie'},
            'chemical:species:LMManion': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle LMManion specie'},
            'chemical:species:Colloid': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle Colloid specie'},
            'chemical:species:Humic_colloid': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Toggle Humic_colloid specie'},
            'chemical:species:Polymer': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Toggle Polymer specie'},
            'chemical:species:Particle_reversible': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle Particle_reversible specie'},
            'chemical:species:Particle_slowly_reversible': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle Particle_slowly_reversible specie'},
            'chemical:species:Particle_irreversible': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Toggle Particle_irreversible specie'},
            'chemical:species:Sediment_reversible': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle Sediment_reversible specie'},
            'chemical:species:Sediment_slowly_reversible': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle Sediment_slowly_reversible specie'},
            'chemical:species:Sediment_buried': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle Sediment_buried specie'},
            'chemical:species:Sediment_irreversible': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Toggle Sediment_irreversible specie'},
            # Transformations
            'chemical:transformations:Kd': {'type': 'float', 'default': 2.0,
                'min': 0, 'max': 1e9, 'units': 'm3/kg',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Water/sediment partitioning coefficient for metals'},
            'chemical:transformations:irreversible_rate': {'type': 'float', 'default': 0.0,
                'min': 0, 'max': 1e6, 'units': 's-1',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': 'First-order transfer rate from reversible to irreversible particle/sediment pools.'},
            'chemical:transformations:S0': {'type': 'float', 'default': 0.0,
                'min': 0, 'max': 100, 'units': 'PSU',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Salinity scale in metal Kd(S) = Kd(0) * S0 / (S0 + S); zero disables the correction.'},
            'chemical:transformations:Dc': {'type': 'float', 'default': 1.16e-5,                 # Simonsen 2019
                'min': 0, 'max': 1e6, 'units': 's-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'First-order metal desorption rate [s-1]; metal adsorption uses Dc * Kd [m3/kg] * carrier concentration [kg/m3].'},
            'chemical:transformations:slow_coeff': {'type': 'float', 'default': 0,     # 1.2e-7, # Simonsen 2019
                'min': 0, 'max': 1e6, 'units': 's-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'First-order transfer rate [s-1] from reversible to slowly reversible particle and sediment fractions in the metals scheme.'},
            'chemical:transformations:slow_coeff_des': {'type': 'float', 'default': 0, # 2.77e-7 1/s (up to 1.11e-6 1/s) # doi.org/10.1021/es960300+ Cornelissen et al. (1997) # doi.org/10.1897/06-104R.1 Birdwell et al. (2007)
                'min': 0, 'max': 1e6, 'units': 's-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'First-order desorption rate [s-1] from slowly reversible organic particle and sediment fractions.'},
            'chemical:transformations:slow_coeff_ads': {'type': 'float', 'default': 0, # 1.88e-7 1/s (up to 7.43e-6 1/s) (40% of chem in slow fraction) # doi:10.1016/j.chemosphere.2005.02.092 Dunnivant et al. (2005)
                'min': 0, 'max': 1e6, 'units': 's-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'First-order adsorption rate [s-1] into slowly reversible organic particle and sediment fractions.'},
            'chemical:transformations:volatilization': {'type': 'bool', 'default': False,
                'description': 'Chemical is evaporated.',
                'level': CONFIG_LEVEL_BASIC},
            'chemical:transformations:volatilization_sea_ice': {'type': 'bool', 'default': False,
                'description': 'Scale volatilization rate by the open-water fraction (1 - sea_ice_area_fraction). Missing ice defaults to open water.',
                'level': CONFIG_LEVEL_ADVANCED},
            'chemical:transformations:volatile_fraction': {'type': 'float', 'default': 1.0,
                'min': 0.0, 'max': 1.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Fixed fraction of dissolved mass in the volatile form; multiplies the volatilization rate.'},
            'chemical:transformations:degradation': {'type': 'bool', 'default': False,
                'description': 'Chemical mass is degraded.',
                'level': CONFIG_LEVEL_BASIC},
            'chemical:transformations:degradation_mode': {'type': 'enum',
                'enum': ['OverallRateConstants', 'SingleRateConstants'], 'default': 'OverallRateConstants',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Select degradation mode'},
            'chemical:transformations:mass_checks': {'type': 'bool', 'default': False,
                'description': 'Check consistency of degraded mass across mechanisms and wat/sed.',
                'level': CONFIG_LEVEL_BASIC},
            # Sorption/desorption
            'chemical:transformations:dissociation': {'type': 'enum',
                'enum': ['nondiss','acid', 'base', 'amphoteric'], 'default': 'nondiss',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Select dissociation mode'},
            'chemical:transformations:LogKOW': {'type': 'float', 'default': 3.361,           # Naphthalene
                'min': -3, 'max': 10, 'units': '',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Log10 of Octanol/Water partitioning coefficient'},
            'chemical:transformations:TrefKOW': {'type': 'float', 'default': 25.,            # Naphthalene
                'min': -3, 'max': 30, 'units': 'C',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Reference temperature of KOW'},
            'chemical:transformations:DeltaH_KOC_Sed': {'type': 'float', 'default': -21036., # Naphthalene
                'min': -100000., 'max': 100000., 'units': 'J/mol',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Enthalpy of sorption to sediments'},
            'chemical:transformations:DeltaH_KOC_DOM': {'type': 'float', 'default': -25900., # Naphthalene
                'min': -100000., 'max': 100000., 'units': 'J/mol',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Enthalpy of sorption to DOM'},
            'chemical:transformations:Setchenow': {'type': 'float', 'default': 0.2503,       # Naphthalene
                'min': -2, 'max': 1, 'units': 'L/mol',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Setchenow constant of organic chemicals'},
            'chemical:transformations:pKa_acid': {'type': 'float', 'default': -1,
                'min': -1, 'max': 14, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'pKa of chemical'},
            'chemical:transformations:pKa_base': {'type': 'float', 'default': -1,
                'min': -1, 'max': 14, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED, 'description': "pKa of chemical's conjugated acid"},
            'chemical:transformations:KOC_DOM': {'type': 'float', 'default': -1,
                'min': -1, 'max': 10000000000, 'units': 'L/KgOC',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'DOM Organic carbon/Water partitioning coefficient'},
            'chemical:transformations:KOC_sed': {'type': 'float', 'default': -1,
                'min': -1, 'max': 10000000000, 'units': 'L/KgOC',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'SPM/sed Organic carbon/Water partitioning coefficient'},
            'chemical:transformations:KOC_sed_acid': {'type': 'float', 'default': -1,
                'min': -1, 'max': 10000000000, 'units': 'L/KgOC',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'SPM/sed Organic carbon/Water partitioning coefficient for acid anionic species'},
            'chemical:transformations:KOC_sed_base': {'type': 'float', 'default': -1,
                'min': -1, 'max': 10000000000, 'units': 'L/KgOC',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'SPM/sed Organic carbon/Water partitioning coefficient for base cationic species'},
            'chemical:transformations:KOC_DOM_acid': {'type': 'float', 'default': -1,
                'min': -1, 'max': 10000000000, 'units': 'L/KgOC',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'DOM Organic carbon/Water partitioning coefficient for acid anionic species'},
            'chemical:transformations:KOC_DOM_base': {'type': 'float', 'default': -1,
                'min': -1, 'max': 10000000000, 'units': 'L/KgOC',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'DOM Organic carbon/Water partitioning coefficient for base cationic species'},
            'chemical:transformations:fOC_SPM': {'type': 'float', 'default': 0.05,
                'min': 0.01, 'max': 0.1, 'units': 'gOC/g',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Organic carbon fraction of SPM'},
            'chemical:transformations:fOC_sed': {'type': 'float', 'default': 0.05,
                'min': 0.01, 'max': 0.1, 'units': 'gOC/g',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Organic carbon fraction of sediments'},
            'chemical:transformations:aggregation_rate': {'type': 'float', 'default': 0,
                'min': 0, 'max': 1, 'units': 's-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Aggregation rate of DOM in marine water'},
            'chemical:transformations:doc_input_unit': {'type': 'enum','enum': ['mmol_C_kg', 'mol_C_m3'],
                'default': 'mmol_C_kg', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Units of environment.doc. DOC is internally converted to mmol C/kg before use in partitioning and photolysis.'},
            # Degradation in water column
            'chemical:transformations:t12_W_tot': {'type': 'float', 'default': 224.08,       # Naphthalene
                'min': 1, 'max': None, 'units': 'hours',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Half life in water, total'},
            'chemical:transformations:Tref_kWt': {'type': 'float', 'default': 25.,           # Naphthalene
                'min': -3, 'max': 30, 'units': '°C',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Reference temperature of t12_W_tot'},
            'chemical:transformations:DeltaH_kWt': {'type': 'float', 'default': 50000.,      # Generic
                'min': -100000., 'max': 100000., 'units': 'J/mol',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Enthalpy of t12_W_tot'},
            # Degradation in sediment layer
            'chemical:transformations:t12_S_tot': {'type': 'float', 'default': 5012.4,       # Naphthalene
                'min': 1, 'max': None, 'units': 'hours',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Half life in sediments, total'},
            'chemical:transformations:ssrev_slow_deg_factor': {'type': 'float', 'default': 1, # No slow degradation
                'min': 0, 'max': 1, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Correction factor for slower degradation in buried sediments'},
            'chemical:transformations:Tref_kSt': {'type': 'float', 'default': 25.,            # Naphthalene
                'min': -3, 'max': 30, 'units': '°C',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Reference temperature of t12_S_tot'},
            'chemical:transformations:DeltaH_kSt': {'type': 'float', 'default': 50000.,       # Generic
                'min': -100000., 'max': 100000., 'units': 'J/mol',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Enthalpy of t12_S_tot'},
            # Volatilization
            'chemical:transformations:MolWt': {'type': 'float', 'default': 128.1705,          # Naphthalene
                'min': 50, 'max': 1000, 'units': 'g/mol',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Molecular weight'},
            'chemical:transformations:Henry': {'type': 'float', 'default': -1,
                'min': None, 'max': None, 'units': 'atm m3 mol-1',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Henry air-water constant [atm m3/mol]; configured value uses Tref_Henry for temperature correction, while a derived value uses Tref_Vpress and Tref_Solub separately.'},
            'chemical:transformations:DeltaH_Henry': {'type': 'float','default': 47000.,    # 8–93 kJ mol https://doi.org/10.1016/S0045-6535(00)00505-1
                'min': 0., 'max': 100000.,'units': 'J/mol', 'level': CONFIG_LEVEL_ESSENTIAL,
                'description': 'Enthalpy of air-water volatilization used for temperature correction of Henry constant' },
            # Vapour pressure
            'chemical:transformations:Vpress': {'type': 'float', 'default': -1,
                'min': None, 'max': None, 'units': 'Pa',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Vapour pressure'},
            'chemical:transformations:Tref_Vpress': {'type': 'float', 'default': 25.,       # Naphthalene
                'min': None, 'max': None, 'units': '°C',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Vapour pressure ref temp'},
            'chemical:transformations:DeltaH_Vpress': {'type': 'float', 'default': 55925.,  # Naphthalene
                'min': -100000., 'max': 150000., 'units': 'J/mol',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Enthalpy of volatilization'},
            # Solubility
            'chemical:transformations:Solub': {'type': 'float', 'default': -1,
                'min': None, 'max': None, 'units': 'g/m3',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Solubility'},
            'chemical:transformations:Tref_Solub': {'type': 'float', 'default': 25.,        # Naphthalene
                'min': None, 'max': None, 'units': '°C',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Solubility ref temp'},
            'chemical:transformations:DeltaH_Solub': {'type': 'float', 'default': 25300.,   # Naphthalene
                'min': -100000., 'max': 100000., 'units': 'J/mol',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Enthalpy of solubilization'},
            'chemical:transformations:Tref_Henry': {'type': 'float', 'default': 25.,        # Naphthalene
                'min': None, 'max': None, 'units': '°C',
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Henry constant ref temp'},
            # Sedimentation/Resuspension
            'chemical:sediment:mixing_depth': {'type': 'float', 'default': 0.03,
                'min': 0, 'max': 100, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Height of sediments active layer'},
            'chemical:sediment:density': {'type': 'float', 'default': 2600,
                'min': 0, 'max': 10000, 'units': 'kg/m3',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Density of sediments'},
            'chemical:sediment:effective_fraction': {'type': 'float', 'default': 0.9,
                'min': 0, 'max': 1, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Fraction of effective sediments acting as sorbents'},
            'chemical:sediment:corr_factor': {'type': 'float', 'default': 0.1,
                'min': 0, 'max': 10, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Correction factor for ads/des-orption from sediments'},
            'chemical:sediment:porosity': {'type': 'float', 'default': 0.6,
                'min': 0, 'max': 1, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Fraction of sediment volume made of water, adimensional'},
            'chemical:sediment:layer_thickness': {'type': 'float', 'default': 1,
                'min': 0, 'max': 100, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Thickness of seabed interaction layer'},
            'chemical:sediment:desorption_depth': {'type': 'float', 'default': 1,
                'min': 0, 'max': 100, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Distance from seabed where desorbed elements are moved'},
            'chemical:sediment:desorption_depth_uncert': {'type': 'float', 'default': 0.5,
                'min': 0, 'max': 100, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ''},
            'chemical:sediment:resuspension_depth': {'type': 'float', 'default': 1,
                'min': 0, 'max': 100, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Distance from seabed where resuspended elements are moved'},
            'chemical:sediment:resuspension_depth_uncert': {'type': 'float', 'default': 0.5,
                'min': 0, 'max': 100, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ''},
            'chemical:sediment:burial_rate': {'type': 'float', 'default': 0.0003,   # Parnis, J.M. Mackay, D. (2020) # doi.org/10.1201/9780367809829
                'min': 0, 'max': 10, 'units': 'm/year',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Rate of sediment burial'},
            'chemical:sediment:buried_leaking_rate': {'type': 'float', 'default': 0,
                'min': 0, 'max': 10, 'units': 's-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Rate of resuspension of buried sediments'},
            'chemical:sediment:buried_leak_to_ssrev_fraction': {'type': 'float', 'default': 0.0,
                'min': 0, 'max': 1, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Fraction of buried-sediment leaking that returns to Sediment slowly reversible (rest goes to Sediment reversible).'},
            'chemical:compound': {'type': 'str', 'default': '', 'min_length': 0, 'max_length': 256,
                'level': CONFIG_LEVEL_ESSENTIAL, 'description': 'Name of modelled chemical' },
            'chemical:environment:seawater_ph_min': {'type': 'float', 'default': 5.0,
                'min': 0.0, 'max': 14.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Inclusive environmental seawater pH minimum; invalid reader values use the configured environment fallback.'},
            'chemical:environment:seawater_ph_max': {'type': 'float', 'default': 10.5,
                'min': 0.0, 'max': 14.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Inclusive environmental seawater pH maximum; invalid reader values use the configured environment fallback.'},
            'chemical:environment:sediment_ph_min': {'type': 'float', 'default': 4.0,
                'min': 0.0, 'max': 14.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Inclusive environmental sediment pH minimum; invalid reader values use the configured environment fallback.'},
            'chemical:environment:sediment_ph_max': {'type': 'float', 'default': 10.0,
                'min': 0.0, 'max': 14.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Inclusive environmental sediment pH maximum; invalid reader values use the configured environment fallback.'},
            # Environment input data-quality reporting. Reporting is observational
            # by default and does not alter the physics or fallback policy.
            'chemical:environment:data_quality_report': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Collect aggregate reader/fallback data-quality statistics for active ChemicalDrift environmental inputs.'},
            'chemical:environment:data_quality_log_level': {'type': 'enum',
                'enum': ['OFF', 'SUMMARY', 'WARNING'], 'default': 'SUMMARY',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Logging level for the aggregate ChemicalDrift environmental data-quality report.'},
            'chemical:environment:data_quality_warn_fraction': {'type': 'float', 'default': 0.05,
                'min': 0.0, 'max': 1.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Warn when missing/invalid input fraction for a policy-managed variable exceeds this fraction in one timestep.'},
            'chemical:environment:data_quality_abort_fraction': {'type': 'float', 'default': -1.0,
                'min': -1.0, 'max': 1.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Optional per-timestep missing/invalid fraction that aborts the run; negative disables aborts.'},
            'chemical:environment:data_quality_json': {'type': 'str', 'default': '',
                'min_length': 0, 'max_length': 4096, 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Optional JSON output path for the aggregate environmental data-quality report; empty disables file output.'},
            # Bed shear stress / roughness
            'chemical:sediment:stress_param_mode': {'type': 'enum',
                'enum': ['LOG_Z0', 'MANNING', 'CHEZY', 'WHITE_COLEBROOK', 'GRAIN_D50'],
                'default': 'LOG_Z0', 'level': CONFIG_LEVEL_ESSENTIAL,
                'description': 'Calculated-current bed-stress parameterization. Used only when chemical:sediment:current_stress_source=CALCULATED.'},
            'chemical:sediment:current_stress_source': {'type': 'enum',
                'enum': ['CALCULATED', 'DIRECT'], 'default': 'CALCULATED',
                'level': CONFIG_LEVEL_BASIC,
                'description':
                    'CALCULATED derives current-only bed stress using stress_param_mode, '
                    'even if a reader also advertises sea_floor_current_stress. '
                    'DIRECT requires a reader supplying sea_floor_current_stress; '
                    'an absent source or invalid local value is an error, with no '
                    'automatic switch to CALCULATED.'},
            'chemical:sediment:roughness_length': {'type': 'float', 'default': -1.0,
                'min': -1.0, 'max': 10, 'units': 'm', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Uniform fallback bottom roughness length z0 [m]. Used only when sea_floor_roughness_length is not supplied by a reader, or to replace invalid reader values. Must be > 0 when used.'},
            'chemical:sediment:bottom_layer_thickness': {'type': 'float', 'default': 1.0,
                'min': 0, 'max': 100, 'units': 'm', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Fallback bottom layer thickness if environment.bottom_layer_thickness is unavailable. For LOG_Z0, the reference height is taken as 0.5*bottom_layer_thickness.'},
            'chemical:sediment:bulk_hydraulic_radius': {'type': 'float', 'default': 0.0,
                'min': 0, 'max': 1e6, 'units': 'm', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Fallback hydraulic radius for MANNING/CHEZY/WHITE_COLEBROOK. If <= 0, use sea-floor depth as approximation.'},
            'chemical:sediment:manning_n': {'type': 'float', 'default': 0.02,
                'min': 0, 'max': 1, 'units': 's m-1/3', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Manning n for MANNING mode, used with depth-averaged velocity and hydraulic radius/depth.'},
            'chemical:sediment:chezy_C': {'type': 'float', 'default': 65.0,
                'min': 1e-6, 'max': 1e4, 'units': 'm1/2 s-1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Chezy coefficient for CHEZY mode, used with depth-averaged velocity and hydraulic radius/depth.'},
            'chemical:sediment:nikuradse_ks': {'type': 'float', 'default': 0.02,
                'min': 1e-8, 'max': 10, 'units': 'm', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Nikuradse roughness for WHITE_COLEBROOK mode, used with depth-averaged velocity and hydraulic radius/depth.'},
            'chemical:sediment:d50': {'type': 'float', 'default': 2.0e-4,
                'min': 1e-8, 'max': 1, 'units': 'm', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Median bed grain size used as the fallback for mapped sea_floor_d50, GRAIN_D50 roughness, wave roughness, and acquisition of a new sediment carrier.'},
            'chemical:sediment:cd_min': {'type': 'float', 'default': 0.0,
                'min': 0, 'max': 1, 'units': '', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Lower bound for drag coefficient.'},
            'chemical:sediment:cd_max': {'type': 'float', 'default': 0.2,
                'min': 0, 'max': 10, 'units': '', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Upper bound for drag coefficient.'},
            'chemical:sediment:include_wave_stress': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Include wave bed stress from the selected CALCULATED or DIRECT source.'},
            'chemical:sediment:wave_stress_source': {'type': 'enum',
                'enum': ['CALCULATED', 'DIRECT'], 'default': 'CALCULATED',
                'level': CONFIG_LEVEL_BASIC,
                'description':
                    'CALCULATED derives wave-only bed stress from the selected calculated_wave_formulation and explicit wave forcing. '
                    'Supplied wave forcing is authoritative: Hs=0 is retained as a valid calm-wave state and is not replaced by a wind-derived estimate; '
                    'wave direction 0 degrees is retained as a valid geographic bearing. DIRECT uses reader-supplied sea_floor_wave_stress: a finite '
                    'non-negative wave-only stress amplitude in Pa. Sources are mutually exclusive.'},
            'chemical:sediment:calculated_wave_formulation': {'type': 'enum',
                'enum': ['SOULSBY_TP', 'JONSWAP_MADSEN_TM02'],
                'default': 'SOULSBY_TP', 'level': CONFIG_LEVEL_ADVANCED,
                'description':
                    'Calculated-wave physics. SOULSBY_TP is the existing peak-period formulation and remains the default. '
                    'JONSWAP_MADSEN_TM02 reconstructs a standard JONSWAP spectrum from Hs and the CF second-moment mean period Tm02, '
                    'forms the Madsen (1994) representative near-bed wave (u_br, omega_r), and applies the Tanaka & Thu (1994) '
                    'full-range (laminar, smooth, transitional, rough) wave friction factor; it requires sea-water temperature and '
                    'salinity for the kinematic viscosity.'},
            'chemical:sediment:wave_spectrum_family': {'type': 'enum',
                'enum': ['TOTAL', 'WIND_SEA'], 'default': 'TOTAL',
                'level': CONFIG_LEVEL_BASIC,
                'description':
                    'CF spectrum family for CALCULATED wave forcing and for wave direction used by SOULSBY_CLARKE. '
                    'TOTAL requires sea_surface_wave_* Hs/period/direction variables (wind sea + swell). '
                    'WIND_SEA requires the corresponding sea_surface_wind_wave_* variables (wind sea only). '
                    'Hs and period are resolved as one atomic family and are never cross-coupled.'},
            'chemical:sediment:jonswap_gamma': {'type': 'float', 'default': 3.3,
                'min': 1.0, 'max': 7.0, 'units': '', 'level': CONFIG_LEVEL_ADVANCED,
                'description':
                    'JONSWAP peak-enhancement factor for JONSWAP_MADSEN_TM02. The physical implementation enforces the source-supported domain 1 <= gamma < 7.'},
            'chemical:sediment:calm_wave_wind_warning_threshold': {
                'type': 'float', 'default': 5.0, 'min': -1.0, 'max': 100.0,
                'units': 'm/s', 'level': CONFIG_LEVEL_ADVANCED,
                'description':
                    'For CALCULATED wave stress, emit a one-time forcing-consistency warning when explicitly supplied Hs=0 coincides with local wind speed '
                    'above this threshold. The supplied Hs remains authoritative and is never replaced. Set a negative value to disable the warning.'},
            'chemical:sediment:wave_height_convention': {'type': 'enum',
                'enum': ['RMS_EQUIVALENT', 'SIGNIFICANT_HEIGHT'],
                'default': 'RMS_EQUIVALENT', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Representative regular-wave height: Hs/sqrt(2) for RMS_EQUIVALENT, or Hs for SIGNIFICANT_HEIGHT. Both use the supplied peak period.'},
            'chemical:sediment:wave_depth_convention': {'type': 'enum',
                'enum': ['MEAN_SEA_LEVEL', 'INSTANTANEOUS'],
                'default': 'MEAN_SEA_LEVEL', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'MEAN_SEA_LEVEL adds sea_surface_height to bathymetry; INSTANTANEOUS uses the supplied depth directly. Missing surface elevation defaults to zero.'},
            'chemical:sediment:wave_roughness_mode': {'type': 'enum',
                'enum': ['CURRENT_MODE', 'LOG_Z0', 'GRAIN_D50', 'NIKURADSE'],
                'default': 'CURRENT_MODE', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Wave roughness source. CURRENT_MODE follows the current-stress mode; LOG_Z0 uses mapped/configured z0; GRAIN_D50 uses ks=2.5*d50; NIKURADSE uses configured nikuradse_ks.'},
            'chemical:sediment:include_other_stress': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Include the optional directional other bed-stress forcing from signed x_sea_floor_other_stress and y_sea_floor_other_stress components in Pa. Both components must be supplied together; neither component means that the optional contribution is absent, while a partial pair or any local missing component is rejected.'},
            'chemical:sediment:shear_stress_combination': {'type': 'enum',
                'enum': ['sum', 'max', 'rss', 'SOULSBY_CLARKE'], 'default': 'sum',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': 'sum/max/rss preserve their established scalar current-wave magnitude heuristics while using the signed x/y other-stress vector to determine the combined diagnostic direction. SOULSBY_CLARKE is the legacy name for the simplified Soulsby wave-current peak formulation evaluated over both wave half-cycles; the directional other stress is vector-added to that wave-current resultant.'},
            'chemical:sediment:use_critstress_heterogeneity': {
                'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Apply persistent sub-grid heterogeneity factor to resuspension critical stress.'},
            'chemical:sediment:critstress_heterogeneity_lnsigma': {
                'type': 'float', 'default': 0.15, 'min': 0.0, 'max': 2.0, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Log-space standard deviation of the persistent multiplicative heterogeneity factor for resuspension critical stress.'},
            # Probabilistic exchange scheme
            'chemical:sediment:save_bed_interaction': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC, 'description': 'Toggle save of sediment probabilistic exchange scheme arrays'},
            'chemical:sediment:erodibility_Kd': {'type': 'float', 'default': 1.0e-4,
                'min': 0.0, 'max': 1.0, 'units': 'kg m-2 s-1 Pa-1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Cohesive excess-stress erosion slope Kd used in E = Kd * max(tau - tau_cr, 0). Used as a uniform fallback when no sea_floor_erodibility_Kd reader is supplied; a mapped erodibility field is preferred when available.'},
            'chemical:sediment:noncohesive_resuspension_timescale': {'type': 'float', 'default': 3600.0,
                'min': 1e-6, 'max': 1e9, 'units': 's', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Characteristic timescale for noncohesive excess-shear pickup probability.'},
            'chemical:sediment:noncohesive_excess_shear_exponent': {'type': 'float', 'default': 1.0,
                'min': 0.1, 'max': 10.0, 'units': '', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Exponent for noncohesive excess-shear pickup probability.'},
            'chemical:sediment:resuspension_critvel': {'type': 'float',
                'default': 0.15, 'min': 0.0, 'max': 2.0, 'units': 'm/s', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Current speed threshold for binary LEGACY sediment resuspension.'},
            'chemical:sediment:resuspension_probability_model': {'type': 'enum',
                'enum': ['LEGACY', 'INSTANTANEOUS_EXCESS_SHEAR', 'TIMESTEP_DEPENDENT'],
                'default': 'TIMESTEP_DEPENDENT',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Shared deposition/resuspension selector. LEGACY uses certain deposition in the interaction layer and a binary current-speed resuspension threshold (no bed stress). The other two options retain the existing stress-based deposition and resuspension.'},
            'chemical:sediment:exchange_scheme': {'type': 'enum',
                'enum': ['EXCESS_SHEAR_PROBABILITY'],'default': 'EXCESS_SHEAR_PROBABILITY',
                'level': CONFIG_LEVEL_ESSENTIAL,
                'description': 'Probabilistic sediment exchange scheme.'},
            'chemical:sediment:enable_deposition': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Enable suspended-to-bed deposition probability.'},
            'chemical:sediment:enable_resuspension': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Enable bed-to-suspended resuspension probability.'},
            'chemical:sediment:exchange_branch': {'type': 'enum',
                'enum': ['AUTO', 'NONCOHESIVE', 'COHESIVE'], 'default': 'COHESIVE',
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Shared deposition/resuspension branch. AUTO classifies the transported element by its authoritative diameter.'},
            'chemical:sediment:cohesive_diameter_threshold': {'type': 'float', 'default': 6.25e-5,
                'min': 1e-9, 'max': 1.0, 'units': 'm', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Operational AUTO boundary between cohesive and noncohesive carrier sizes. Diameter equal to the threshold is NONCOHESIVE.'},
            'chemical:sediment:deposition_model_cohesive': {'type': 'enum',
                'enum': ['KRONE_USER', 'KRONE_SETTLING', 'CONTINUOUS'], 'default': 'KRONE_USER',
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Cohesive deposition stress/capture model.'},
            'chemical:sediment:deposition_model_noncohesive': {'type': 'enum',
                'enum': ['GESSLER_USER', 'GESSLER_SHIELDS', 'CONTINUOUS'], 'default': 'GESSLER_USER',
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Noncohesive deposition stress/capture model.'},
            'chemical:sediment:deposition_critstress_cohesive': {'type': 'float', 'default': 0.05,
                'min': 0.0, 'max': 1e6, 'units': 'Pa', 'level': CONFIG_LEVEL_ESSENTIAL,
                'description': 'User cohesive Krone deposition threshold [Pa]. Must be finite and > 0 when KRONE_USER is active.'},
            'chemical:sediment:deposition_critstress_noncohesive': {'type': 'float', 'default': 0.05,
                'min': 0.0, 'max': 1e6, 'units': 'Pa', 'level': CONFIG_LEVEL_ESSENTIAL,
                'description': 'User noncohesive Gessler 50-percent deposition reference stress [Pa]. Must be finite and > 0 when GESSLER_USER is active.'},
            'chemical:sediment:gessler_sigma': {'type': 'float', 'default': 0.57,
                'min': 1e-6, 'max': 10.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Relative critical-stress standard deviation used by the Gessler deposition probability model.'},
            'chemical:sediment:deposition_shields_method': {'type': 'enum',
                'enum': ['soulsby_whitehouse', 'van_rijn'],
                'default': 'soulsby_whitehouse', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Shields/mobility relation used to derive noncohesive Gessler reference stress from element diameter.'},
            'chemical:sediment:resuspension_critstress': {'type': 'float', 'default': 0.5,
                'min': 0, 'max': 1e6, 'units': 'Pa', 'level': CONFIG_LEVEL_ESSENTIAL,
                'description': 'Critical shear stress for resuspension/erosion. Valid mapped sea_floor_resuspension_critstress values override this threshold only when use_mapped_resuspension_critstress is enabled.'},
            'chemical:sediment:resuspension_critustar': {'type': 'float', 'default': -1.0,
                'min': -1.0, 'max': 100.0, 'units': 'm/s', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Critical shear velocity for resuspension. If >= 0, override resuspension_critstress using tau_cr = rho * ustar^2. If < 0, use resuspension_critstress directly.'},
            'chemical:sediment:resuspension_critstress_mode': {'type': 'enum',
                'enum': ['USER', 'FROM_DIAMETER'], 'default': 'USER',
                'level': CONFIG_LEVEL_BASIC,
                'description': 'Use prescribed resuspension stress or calculate it from authoritative element diameter.'},
            'chemical:sediment:use_mapped_resuspension_critstress': {'type': 'bool',
                'default': False, 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Allow valid sea_floor_resuspension_critstress map values to override the selected resuspension critical-stress calculation.'},
            'chemical:sediment:resuspension_critstress_method': {'type': 'enum',
                'enum': ['soulsby_whitehouse', 'van_rijn'],
                'default': 'soulsby_whitehouse', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Noncohesive method used when computing resuspension_critstress from element diameter.'},
            'chemical:sediment:critstress_rho_s': {'type': 'float', 'default': 2650.0,
                'min': 1000.0, 'max': 10000.0, 'units': 'kg/m3', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Sediment density used in diameter-based critical stress calculation.'},
            'chemical:sediment:critstress_nu': {'type': 'float', 'default': 1.004e-6,
                'min': 1e-8, 'max': 1e-3, 'units': 'm2/s', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Kinematic viscosity used in diameter-based critical stress calculation.'},
            'chemical:sediment:critstress_owen_rho_d': {'type': 'float', 'default': -1.0,
                'min': -1.0, 'max': 1e6, 'units': 'kg/m3', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Dry bulk sediment density rho_d [kg dry sediment/m3 bulk sediment] used in the cohesive Owen stress relation tau_ce = a * rho_d**b.'},
            'chemical:sediment:critstress_owen_a': {'type': 'float', 'default': -1.0,
                'min': -1.0, 'max': 1e6, 'units': '', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Empirical coefficient a in tau_ce [Pa] = a * rho_d**b; units of a are Pa*(m3/kg)**b and depend on the configured exponent b (rho_d in kg/m3).'},
            'chemical:sediment:critstress_owen_b': {'type': 'float', 'default': -1.0,
                'min': -1.0, 'max': 10.0, 'units': '1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Dimensionless exponent b in the cohesive Owen stress relation tau_ce = a * rho_d**b.'},
            # Single process degradation
            #  main implementation from AQUATOX https://www.epa.gov/sites/default/files/2014-03/documents/technical-documentation-3-1.pdf
            'chemical:transformations:Save_single_degr_mass': {'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Toggle save of mass degraded by single mechanism'},
            'chemical:transformations:save_degradation_diagnostics': {
                'type': 'bool', 'default': False,
                'level': CONFIG_LEVEL_BASIC,
                'description': ('Save optional per-element instantaneous degradation factors '
                    'and effective process rates for enabled single-rate degradation pathways.')},
            'chemical:transformations:Photodegradation': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Toggle photodegradation'},
            'chemical:transformations:Biodegradation': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Toggle biodegradation'},
            'chemical:transformations:Hydrolysis': {'type': 'bool', 'default': True,
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Toggle hydrolysis'},
            # Biodegradation
            'chemical:transformations:k_DecayMax_water': {'type': 'float', 'default': 0,          # Default for no aerobic biodegradation
                'min': 0, 'max': None, 'units': '1/hours',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Maximum first-order aerobic biodegradation rate constant in water.'},
            'chemical:transformations:sediment_aerobic_rate_mode': {'type': 'enum',
                'enum': ['WATER_MULTIPLIER', 'DIRECT'], 'default': 'WATER_MULTIPLIER',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Resolve the aerobic sediment biodegradation endpoint either as a multiplier of '
                    'k_DecayMax_water or from k_DecayMax_sediment directly.')},
            'chemical:transformations:sediment_aerobic_rate_multiplier': {'type': 'float', 'default': 4.0,
                'min': 0.0, 'max': None, 'units': '', 'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Multiplier applied to k_DecayMax_water when sediment_aerobic_rate_mode '
                    'is WATER_MULTIPLIER. The default preserves the AQUATOX-derived factor used previously.')},
            'chemical:transformations:k_DecayMax_sediment': {'type': 'float', 'default': 0.0,
                'min': 0.0, 'max': None, 'units': '1/hours', 'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Direct maximum first-order aerobic biodegradation rate constant in sediment. '
                    'Used only when sediment_aerobic_rate_mode is DIRECT.')},
            'chemical:transformations:k_Anaerobic_water': {'type': 'float', 'default': 0,         # Default for no anaerobic biodegradation
                'min': 0, 'max': None, 'units': '1/hours',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Maximum first-order anaerobic biodegradation rate constant used in water and sediment.'},
            'chemical:transformations:HalfSatO_w': {'type': 'float', 'default': 0.5,              # Default from AQUATOX
                'min': 0.01, 'max': None, 'units': 'g/m3',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Water-column dissolved-oxygen half-saturation constant for biodegradation.'},
            'chemical:transformations:HalfSatO_s': {'type': 'float', 'default': 8.0,              # AQUATOX sedimented detritus default
                'min': 0.01, 'max': None, 'units': 'g/m3',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Sediment dissolved-oxygen half-saturation constant for biodegradation.'},
            'chemical:transformations:T_Max_bio': {'type': 'float', 'default': 50,                # Default from AQUATOX
                'min': 1, 'max': None, 'units': 'C',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ' Maximum temperature at which biodegradation process will occur'},
            'chemical:transformations:T_Opt_bio': {'type': 'float', 'default': 22,                # Default from AQUATOX
                 'min': 1, 'max': None, 'units': 'C',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Optimal temperature for biodegradation'},
            'chemical:transformations:T_Adp_bio': {'type': 'float', 'default': 2,                 # Default from AQUATOX
                 'min': 0.1, 'max': None, 'units': 'C',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': '“adaptation” temperature below which there is no acclimation for biobegradation'},
            'chemical:transformations:Max_Accl_bio': {'type': 'float', 'default': 2,              # Default from AQUATOX
                 'min': 0.1, 'max': None, 'units': 'C',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Maximum acclimation allowed for biodegratation'},
            'chemical:transformations:Dec_Accl_bio': {'type': 'float', 'default': 0.5,            # Default from AQUATOX
                 'min': 0.1, 'max': None, 'units': '1/degC',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Biodegradation acclimation coefficient [1/degC]; Dec_Accl_bio * abs(T - T_Adp_bio) is a dimensionless exponent with T in degC.'},
            'chemical:transformations:Q10_bio': {'type': 'float', 'default': 2,                   # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Slope or rate of change per 10°C temperature change for biodegradation'},
            'chemical:transformations:pH_min_bio': {'type': 'float', 'default': 5,                # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Minimum pH below which limitation on biodegradation rate occurs'},
            'chemical:transformations:pH_max_bio': {'type': 'float', 'default': 8.5,              # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Maximum pH over which limitation on biodegradation rate occurs'},
            # Sediment oxygen used for sediment biodegradation
            'chemical:sediment:oxygen_model': {'type': 'enum',
                'enum': ['FIXED_FRACTION', 'PRESCRIBED_OPD', 'ZERO_ORDER',
                    'ZERO_ORDER_DBL', 'TWO_LAYER_DBL',],
                'default': 'FIXED_FRACTION', 'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Reduced-order model used to estimate dissolved oxygen in '
                    'the active sediment layer for biodegradation. Buried sediment '
                    'is handled separately and forced to zero oxygen.'),},
            'chemical:sediment:save_oxygen_diagnostics': {'type': 'bool',
                'default': False, 'level': CONFIG_LEVEL_BASIC,
                'description': ('Save mode-specific per-element sediment-oxygen diagnostic '
                    'arrays. Only variables required by the selected oxygen model '
                    'and oxygen-demand mode are added to the output schema.'),},
            'chemical:sediment:oxygen_active_fraction': {'type': 'float',
                'default': 1.0, 'min': 0.0, 'max': 1.0, 'units': '',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Fraction of bottom-water dissolved oxygen assigned to active '
                    'sediment in FIXED_FRACTION mode.'),},
            'chemical:sediment:oxygen_penetration_depth': {
                'type': 'float', 'default': 0.003, 'min': 0.0, 'max': 100.0,
                'units': 'm', 'level': CONFIG_LEVEL_ADVANCED, 'description': (
                'Uniform fallback oxygen penetration depth used in PRESCRIBED_OPD mode when no valid '
                'sediment_oxygen_penetration_depth map is supplied.'),},
            'chemical:sediment:oxygen_demand_mode': {'type': 'enum', 'enum': ['VOLUMETRIC_RATE', 'BENTHIC_FLUX'],
                'default': 'VOLUMETRIC_RATE', 'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Oxygen-demand input used by ZERO_ORDER and ZERO_ORDER_DBL: '
                    'volumetric sediment oxygen consumption or benthic oxygen flux.'),},
            'chemical:sediment:oxygen_consumption_rate': {'type': 'float',
                'default': 0.03, 'min': 0.0, 'max': None, 'units': 'mmol O2 m-3 s-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ('Uniform fallback zero-order oxygen consumption rate per bulk '
                    'sediment volume when no valid sediment_oxygen_consumption_rate map is supplied.'),},
            'chemical:sediment:benthic_oxygen_flux': {'type': 'float', 'default': 9.0e-5,
                'min': 0.0, 'max': None, 'units': 'mmol O2 m-2 s-1', 'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Uniform fallback benthic oxygen flux, positive into sediment, '
                    'when no valid benthic_oxygen_flux map is supplied.'),},
            'chemical:sediment:oxygen_molecular_diffusivity': {'type': 'float', 'default': 2.0e-9,
                'min': 1.0e-12, 'max': 1.0e-7,
                'units': 'm2/s', 'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Molecular diffusivity of dissolved oxygen in free water used '
                    'to derive sediment diffusivity when no valid sediment_oxygen_diffusivity map is supplied.'),},
            'chemical:sediment:oxygen_porewater_transport': {'type': 'enum',
                'enum': ['MOLECULAR', 'PERMEABILITY_DISPERSION'], 'default': 'MOLECULAR',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Porewater oxygen transport mode. PERMEABILITY_DISPERSION enhances '
                    'effective sediment diffusivity above a permeability threshold using current shear velocity.')},
            'chemical:sediment:oxygen_permeability': {'type': 'float', 'default': -1.0,
                'min': -1.0, 'max': None, 'units': 'm2', 'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Uniform fallback sediment permeability for PERMEABILITY_DISPERSION. '
                    'A negative value requires a valid sea_floor_permeability map.')},
            'chemical:sediment:oxygen_permeability_threshold': {'type': 'float', 'default': 1.0e-12,
                'min': 1.0e-20, 'max': None, 'units': 'm2', 'level': CONFIG_LEVEL_ADVANCED,
                'description': 'Permeability threshold above which porewater dispersion is applied.'},
            'chemical:sediment:oxygen_dispersion_alpha': {'type': 'float', 'default': 1000.0,
                'min': 0.0, 'max': None, 'units': 's/m', 'level': CONFIG_LEVEL_ADVANCED,
                'description': ('SI empirical dispersion coefficient. 1000 s/m corresponds to '
                    'alpha=1 s/mm when shear velocity is expressed in mm/s.')},
            'chemical:sediment:oxygen_bioirrigation_mode': {'type': 'enum',
                'enum': ['NONE', 'RADI_GAUSSIAN'], 'default': 'NONE',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Optional non-local porewater exchange with bottom water. '
                    'RADI_GAUSSIAN uses alpha(z)=alpha0*exp(-(z/lambda_i)^2).')},
            'chemical:sediment:oxygen_bioirrigation_alpha0': {'type': 'float',
                'default': -1.0, 'min': -1.0, 'max': None, 'units': 's-1',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Uniform surface bioirrigation coefficient. A negative value '
                    'requires sediment_bioirrigation_alpha0 from a reader when bioirrigation is enabled.')},
            'chemical:sediment:oxygen_bioirrigation_depth_scale': {'type': 'float',
                'default': 0.05, 'min': 1.0e-6, 'max': 100.0, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED,
                'description': ('Characteristic bioirrigation depth lambda_i for the Gaussian '
                    'RADI/Archer profile; mapped sediment_bioirrigation_depth_scale is preferred.')},
            'chemical:sediment:oxygen_dbl_thickness': {'type': 'float',
                'default': 0.001, 'min': 1.0e-6, 'max': 0.1, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ('Uniform fallback diffusive boundary-layer thickness used in '
                    'DBL modes when no valid diffusive_boundary_layer_thickness map is supplied.'),},
            'chemical:sediment:oxygen_consumption_rate_upper': {'type': 'float',
                'default': 0.03, 'min': 0.0, 'max': None, 'units': 'mmol O2 m-3 s-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ('Uniform fallback zero-order oxygen consumption rate in the '
                    'upper reactive sediment layer for TWO_LAYER_DBL.'),},
            'chemical:sediment:oxygen_consumption_rate_lower': {'type': 'float',
                'default': 0.03, 'min': 0.0, 'max': None, 'units': 'mmol O2 m-3 s-1',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ('Uniform fallback zero-order oxygen consumption rate in the '
                'lower reactive sediment layer for TWO_LAYER_DBL. Equal upper/lower defaults reduce the model to the one-layer case.'),},
            'chemical:sediment:oxygen_reactivity_transition_depth': {'type': 'float',
                'default': 0.001, 'min': 0.0, 'max': 100.0, 'units': 'm',
                'level': CONFIG_LEVEL_ADVANCED, 'description': ('Uniform fallback depth of the upper/lower reactivity transition '
                    'for TWO_LAYER_DBL when no valid map is supplied.'),},
            # Hydrolysis
            # Based on the approach reported by Mabey, W., & Mill, T. (1978) https://doi.org/10.1063/1.555572 (Figure 1)
            'chemical:transformations:k_Acid': {'type': 'float', 'default': 0,        # Default: no acid catalyzed hydrolysis
                 'min': None, 'max': None, 'units': 'L/mol*h',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'acid-catalyzed pseudo-second-order coefficient'},
            'chemical:transformations:k_Base': {'type': 'float', 'default': 0,        # Default: no base catalyzed hydrolysis
                 'min': None, 'max': None, 'units': 'L/mol*h',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'base-catalyzed pseudo-second-order coefficient'},
            'chemical:transformations:k_Hydr_Uncat': {'type': 'float', 'default': 0,  # Default: no hydrolysis
                 'min': 0, 'max': None, 'units': '1/hours',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Measured first-order hydrolysis rate at pH 7'},
            # Photolysis
            'chemical:transformations:solar_input_unit': { 'type': 'enum', 'enum': ['W_m2', 'Ly_day'], 'default': 'W_m2',
                'level': CONFIG_LEVEL_ADVANCED, 'description': 'Unit of environment.solar_irradiance. AQUATOX photolysis uses Ly/day; W/m2 is converted using 1 Ly/day = 0.4843 W/m2.'},
            'chemical:transformations:k_Photo': {'type': 'float', 'default': 0,            # Default: no photolysis
                 'min': 0, 'max': None, 'units': '1/hours',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Measured first-order photolysis rate'},
            'chemical:transformations:RadDistr': {'type': 'float', 'default': 1.6,         # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Radiance distribution function, which is the ratio of the average pathlength to the depth'},
            'chemical:transformations:RadDistr0_ml': {'type': 'float', 'default': 1.2,     # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Standard radiance distribution function in the Mixed Layer'},
            'chemical:transformations:RadDistr0_bml': {'type': 'float', 'default': 1.6,    # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Standard radiance distribution function below the Mixed Layer'},
            'chemical:transformations:WaterExt': {'type': 'float', 'default': 0.02,        # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '1/m',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Extinction coefficient of light in the water with depht due to water'},
            'chemical:transformations:ExtCoeffDOM': {'type': 'float', 'default': 0.03,    # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '1/(m*g/m3)',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Extinction coefficient of light in the water with depht due to DOM'},
            'chemical:transformations:ExtCoeffSPM': {'type': 'float', 'default': 0.17,     # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '1/(m*g/m3)',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Extinction coefficient of light in the water with depht due to SPM'},
            'chemical:transformations:ExtCoeffPHY': {'type': 'float', 'default': 0.099,    # Default from AQUATOX
                 'min': 0, 'max': None, 'units': '1/(m*g/m3)',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Extinction coefficient of light in the water with depht due to blue-gree phytoplankton'},
            'chemical:transformations:C2PHYC': {'type': 'float', 'default': 0.44,          # Default from https://doi.org/10.1007/BF00006636
                 'min': 0, 'max': None, 'units': 'g_Carbon/g_Biomass',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Phytoplankton carbon mass fraction [g carbon/g phytoplankton biomass] used to convert carbon concentration into biomass concentration.'},
            'chemical:transformations:AveSolar': {'type': 'float', 'default': 500,         # Default from AQUATOX
                 'min': 0, 'max': None, 'units': 'Ly/day',
                 'level': CONFIG_LEVEL_ADVANCED, 'description': 'Average light intensity for late spring or early summer, corresponding to time when photolytic half-life is often measured'},
            })

        self._set_config_default('drift:vertical_mixing', True)
        self._set_config_default('drift:vertical_mixing_at_surface', True)
        self._set_config_default('drift:vertical_advection_at_surface', True)
        self._sync_required_variables_from_config()

    def _oxygen_permeability_dispersion_active(self):
        """Return True when runtime biodegradation uses permeability dispersion."""
        return bool(
            self.get_config('chemical:transformations:degradation')
            and self.get_config('chemical:transformations:degradation_mode') == 'SingleRateConstants'
            and self.get_config('chemical:transformations:Biodegradation')
            and self.get_config('chemical:sediment:oxygen_model') in (
                'ZERO_ORDER', 'ZERO_ORDER_DBL', 'TWO_LAYER_DBL'
            )
            and self.get_config('chemical:sediment:oxygen_porewater_transport')
                == 'PERMEABILITY_DISPERSION'
        )

    def _oxygen_bioirrigation_active(self):
        """Return True when sediment biodegradation uses numerical bioirrigation."""
        return bool(
            self.get_config('chemical:transformations:degradation')
            and self.get_config('chemical:transformations:degradation_mode')
                == 'SingleRateConstants'
            and self.get_config('chemical:transformations:Biodegradation')
            and self.get_config('chemical:sediment:oxygen_bioirrigation_mode')
                != 'NONE'
        )

    # Model-owned physical sampling domains. This registry is
    # deliberately independent of reader identity, native layer indices and
    # the OpenDrift ``profiles`` request hint. A single sediment active layer
    # owns spatially 2-D properties; genuine porewater sediment 3-D modelling
    # would require a separately declared sediment vertical coordinate.
    _SEABED_2D_VARIABLES = frozenset((
        'pH_sediment', 'f_OC_sed', 'foc_sed',
        'active_sediment_layer_thickness',
        'interaction_sediment_layer_thickness',
        'sea_floor_porosity', 'sea_floor_permeability',
        'sediment_oxygen_penetration_depth',
        'sediment_oxygen_diffusivity',
        'sediment_bioirrigation_alpha0', 'sediment_bioirrigation_depth_scale',
        'sediment_oxygen_consumption_rate', 'benthic_oxygen_flux',
        'diffusive_boundary_layer_thickness',
        'sediment_oxygen_consumption_rate_upper',
        'sediment_oxygen_consumption_rate_lower',
        'sediment_oxygen_reactivity_transition_depth',
        'sea_floor_roughness_length', 'sea_floor_d50',
        'sea_floor_erodibility_Kd', 'sea_floor_resuspension_critstress',
    ))
    _SEDIMENT_BOTTOM_WATER_DRIVERS = frozenset((
        'sea_water_temperature', 'sea_water_salinity',
        'sea_water_ph_reported_on_total_scale',
        'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water',
    ))
    _SEABED_SOURCE_VERTICAL_DIMS = frozenset((
        'z', 'depth', 'lev', 'level', 'levels', 'sigma', 's_rho',
        's_w', 'nlevels', 'nz', 'layer', 'layers', 'depthu', 'depthv',
    ))

    @classmethod
    def chemicaldrift_sampling_domain(cls, name, *, sediment_process=False):
        """Physical meaning belongs to ChemicalDrift, not the attached reader."""
        if name in cls._SEABED_2D_VARIABLES:
            return 'SEABED_2D'
        if sediment_process and name in cls._SEDIMENT_BOTTOM_WATER_DRIVERS:
            return 'BOTTOM_WATER_3D'
        return 'WATER_COLUMN_3D'

    @classmethod
    def _seabed_source_dimension(cls, reader, name):
        """Read per-variable dimensions from generic xarray/netCDF metadata.

        No reader class, vertical-index convention or interpolation
        implementation is hard-coded here. Uninspectable sources fail closed.
        Single-level water-column variables remain water-column variables.
        """
        params = getattr(reader, '_parameter_value_map', None)
        if isinstance(params, dict) and name in params:
            return '2D_CONSTANT', 'explicit constant reader'
        arrays = getattr(reader, 'array_dict', None)
        if isinstance(arrays, dict) and name in arrays:
            if np.asarray(arrays[name]).ndim == 2:
                return '2D_ARRAY', 'explicit structured 2-D array reader'
            return 'UNKNOWN', 'array reader source is not genuinely 2-D'
        explicit = getattr(reader, 'chemicaldrift_seabed_2d_variables', None)
        if explicit is not None and name in explicit:
            return '2D_DECLARED', 'explicit reader-provided 2-D semantic contract'
        ds = getattr(reader, 'Dataset', None)
        if ds is None:
            ds = getattr(reader, 'dataset', None)
        variables = getattr(ds, 'variables', None)
        mapping = getattr(reader, 'variable_mapping', None)
        native = mapping.get(name, name) if isinstance(mapping, dict) else name
        if variables is None or native not in variables:
            return 'UNKNOWN', f'no verifiable source metadata for {name}'
        field = variables[native]
        dims = tuple(getattr(field, 'dims',
                      getattr(field, 'dimensions', ())))
        vertical = set(cls._SEABED_SOURCE_VERTICAL_DIMS)
        axes = getattr(reader, 'dimensions', None) or {}
        if isinstance(axes, dict) and isinstance(axes.get('z'), str):
            vertical.add(axes['z'].lower())
        for coord in variables:
            item = variables[coord]
            cdims = tuple(getattr(item, 'dims',
                           getattr(item, 'dimensions', ())))
            attrs = getattr(item, 'attrs', None) or {}
            if not attrs and hasattr(item, 'getncattr'):
                attrs = {k: item.getncattr(k)
                         for k in ('axis', 'standard_name')
                         if k in item.ncattrs()}
            if (len(cdims) == 1 and
                    (attrs.get('axis') == 'Z' or
                     attrs.get('standard_name') in (
                         'depth', 'height', 'altitude',
                         'ocean_sigma_coordinate', 'ocean_s_coordinate'))):
                vertical.add(str(cdims[0]).lower())
        if any(str(dim).lower() in vertical for dim in dims):
            return '3D', f'{native}: vertical dimension in {dims}'
        # No vertical dimension: time, node, latitude, longitude and horizontal
        # structured indices are valid, including time-dependent maps.
        if not dims:
            return 'UNKNOWN', f'{native}: no declared source dimensions'
        return '2D', f'{native}: horizontal/time dimensions {dims}'

    def _seabed_reader_signature(self):
        mgr = self.env
        return tuple(sorted(
            (v, rname, id(mgr.readers.get(rname)))
            for v in self._SEABED_2D_VARIABLES
            for rname in mgr.priority_list.get(v, ())))

    def _validate_seabed_sources(self):
        """Validate each attached sediment source before physics and on change."""
        report = {}
        for name in sorted(self._SEABED_2D_VARIABLES & self.required_variables.keys()):
            for reader_name in self.env.priority_list.get(name, ()):
                reader = self.env.readers.get(reader_name)
                if reader is None:
                    raise RuntimeError(f'Seabed reader {reader_name} missing')
                kind, explanation = self._seabed_source_dimension(reader, name)
                if kind not in ('2D', '2D_CONSTANT', '2D_ARRAY', '2D_DECLARED'):
                    raise ValueError(f'Two-dimensional seabed sampling rejects '
                        f'{name} from {reader_name}: {kind}, {explanation}')
                report[(name, reader_name)] = explanation
        self._seabed_source_signature = self._seabed_reader_signature()
        self._seabed_source_admission = report
        return report

    def _ensure_seabed_sources_current(self):
        if getattr(self, '_seabed_source_signature', None) != self._seabed_reader_signature():
            return self._validate_seabed_sources()
        return self._seabed_source_admission

    def _sample_environment_isolated(self, names, z, indices=None, *,
                                     sample_time=None, allow_constant=False):
        """Model-level sampling at the requested time, with untouched manager provenance.

        This is an independent lookup; it never writes `elements.z` or overwrites
        environment fields used by water-column particles.
        """
        mgr = self.env
        n = int(self.num_elements_active())
        indices = (np.arange(n, dtype=np.int64) if indices is None
                   else np.asarray(indices, dtype=np.int64).ravel())
        if (np.any(indices < 0) or np.any(indices >= n) or
                np.unique(indices).size != indices.size):
            raise ValueError('Invalid environmental sample particle indices')
        z = np.asarray(z, dtype=float)
        if z.shape != (indices.size,) or np.any(~np.isfinite(z)):
            raise ValueError('Invalid environmental sampling depths')
        keys = ('last_environment_provenance',
                'last_environment_profile_provenance',
                'last_environment_provenance_sources',
                'last_environment_source_available', 'last_environment_invalid')
        original = {k: dict(getattr(mgr, k, {})) for k in keys}
        original_time = getattr(mgr, 'last_environment_provenance_time', None)
        try:
            env, profiles, missing = mgr.get_environment(
                list(names), self.time if sample_time is None else sample_time,
                lon=np.asarray(self.elements.lon, dtype=float)[indices],
                lat=np.asarray(self.elements.lat, dtype=float)[indices], z=z,
                element_ID=np.asarray(self.elements.ID)[indices])
            provenance = mgr.get_last_environment_provenance(copy=True)
            result = {}
            source_provenance = {}
            missing = np.broadcast_to(np.asarray(missing, dtype=bool),
                                      (indices.size,))
            for name in names:
                value = np.ma.asarray(env[name], dtype=float).filled(np.nan)
                codes = provenance.get(name)
                if (value.shape != (indices.size,) or codes is None or
                        np.shape(codes) != (indices.size,)):
                    raise RuntimeError(f'Environmental sample or provenance missing for {name}')
                codes = np.asarray(codes, dtype=np.uint8)
                # Missing reader data cannot be converted into invented physical
                # sediment or bottom-water values. The existing policy-level
                # fallback is applied only by the ChemicalDrift caller, except
                # environmental pH which is resolved here using the same policy.
                value = np.asarray(value, dtype=float)
                ranked = tuple(mgr.priority_list.get(name, ()))
                only_constant = bool(ranked) and all(
                    getattr(mgr.readers.get(rid), '_parameter_value_map', None)
                    is not None for rid in ranked)
                good = (codes == mgr.PROVENANCE_READER)
                if only_constant or allow_constant:
                    good = good | (codes == mgr.PROVENANCE_CONSTANT)
                if name in ('sea_water_ph_reported_on_total_scale', 'pH_sediment'):
                    self._data_quality_scan_step(ph_sample=(name, value, codes,
                        (getattr(mgr, 'last_environment_invalid', None) or {}).get((name, False))))
                    value, codes = self._resolve_environment_ph(name, value, codes)
                else:
                    value[~good | missing] = np.nan
                sampled = np.full(n, np.nan, dtype=float)
                sampled[indices] = value
                result[name] = sampled
                full_codes = np.zeros(n, dtype=np.uint8)
                full_codes[indices] = codes
                source_provenance[name] = full_codes
            return result, source_provenance
        finally:
            for key, val in original.items():
                setattr(mgr, key, val)
            mgr.last_environment_provenance_time = original_time

    def _refresh_sediment_sampling_environment(self, *, partitioning_fields=None, indices=None, rejected=None):
        """Build per-step caches, or refresh selected partitioning bottom-water rows.

        Internal partitioning calls supply fields, indices and a rejection mask;
        ordinary no-argument calls retain full cache initialization/removal.
        """
        # The partitioning call is at fixed horizontal position and time:
        # retain its already-qualified two-dimensional seabed samples.
        if partitioning_fields is None:
            self._ensure_seabed_sources_current()
        n = int(self.num_elements_active())
        if partitioning_fields is None:
            self._seabed_environment_values = {}
            self._seabed_environment_provenance = {}
        if indices is None:
            self._sediment_bottom_water_values = {}
            self._sediment_bottom_water_provenance = {}
        if not n:
            return
        if partitioning_fields is None:
            seabed = sorted(v for v in self._SEABED_2D_VARIABLES
                            if v in self.required_variables and
                            self._has_reader_variable(v))
            if seabed:
                (self._seabed_environment_values,
                 self._seabed_environment_provenance) = self._sample_environment_isolated(
                    seabed, np.asarray(self.elements.z, dtype=float).copy())
        # Sediment states only: a bottom-water sample must never replace the
        # ordinary water-column environment for other chemical species.
        sedids = [getattr(self, attr) for attr in (
            'num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
            if hasattr(self, attr)]
        sediment_mask = (np.isin(self.elements.specie, sedids) &
                         ~self._confirmed_dry_sediment_mask(cached=True))
        subset = indices is not None
        if subset:
            indices = np.asarray(indices, dtype=np.int64).ravel()
            indices = indices[sediment_mask[indices]]
            sediment_mask = np.zeros(n, dtype=bool)
            sediment_mask[indices] = True
        else:
            indices = np.flatnonzero(sediment_mask)
        if not indices.size:
            return
        drivers = sorted(v for v in self._SEDIMENT_BOTTOM_WATER_DRIVERS
                         if (partitioning_fields is None or v in partitioning_fields)
                         and v in self.required_variables and
                         self._has_reader_variable(v))
        if not drivers:
            return
        if rejected is None:
            kept = self._remove_unavailable_water_column_geometry(
                sediment_mask, require_surface_height=bool(
                    self.get_config('drift:water_column_stretching')))
            sediment_mask = sediment_mask[kept]
            n = int(self.num_elements_active())
        else:
            # A partitioning subset owns fixed-size rate and rejection arrays.
            # Defer removal until its caller has finished processing those rows.
            missing, invalid = self._water_column_geometry_rejections(
                sediment_mask, require_surface_height=bool(
                    self.get_config('drift:water_column_stretching')))
            if np.any(invalid):
                self.deactivate_elements(invalid, reason='invalid_geometry')
            rejected |= missing | invalid
            sediment_mask &= ~rejected
        indices = np.flatnonzero(sediment_mask)
        if not indices.size:
            return
        depth = np.asarray(self._instantaneous_water_depth(
            idx=indices, require_physical_bathymetry=True), dtype=float)
        # Epsilon is strictly inside the wet water column and never crosses
        # into the sediment; it is not an arbitrary source-layer index.
        dz = np.minimum(1.e-5, depth * 0.1)
        # ChemicalDrift requests depths relative to the instantaneous sea
        # surface: the wet bed is at -(bathymetry + eta) = -depth. Each reader
        # handles its own native vertical coordinates. Do not move elements.z.
        zbottom = -depth + dz
        if np.any(zbottom <= -depth):
            zbottom = np.nextafter(-depth, np.inf)
        if np.any(zbottom >= 0.0):
            raise ValueError('Bottom-water sampling position is outside the wet column')
        bottom, bottom_provenance = self._sample_environment_isolated(
            drivers, zbottom, indices=indices)
        bad_particles = np.zeros(n, dtype=bool)
        for name, values in bottom.items():
            if np.shape(values) != (n,):
                raise RuntimeError(f'Bottom-water sample shape mismatch for {name}')
            reject = sediment_mask & ~np.isfinite(values)
            if name in self._NONNEGATIVE_ENVIRONMENT:
                reject |= sediment_mask & self._nonnegative_invalid(values)
                self._note_nonnegative_source_rejection(name, values, reject)
            bad_particles |= reject
        if subset:
            for target, sampled in ((self._sediment_bottom_water_values, bottom),
                                    (self._sediment_bottom_water_provenance, bottom_provenance)):
                for name, values in sampled.items():
                    if name in target:
                        target[name][indices] = values[indices]
                    else:
                        target[name] = values
        else:
            self._sediment_bottom_water_values = bottom
            self._sediment_bottom_water_provenance = bottom_provenance
        if np.any(bad_particles):
            if rejected is not None:
                rejected |= bad_particles
            else:
                self._deactivate_particle_local(bad_particles, reason='missing_data')

    def _sediment_bottom_water_array(self, name, fallback=None, idx=None):
        """Use a separate bottom-water sample only for sediment chemistry."""
        if self.chemicaldrift_sampling_domain(name, sediment_process=True) != 'BOTTOM_WATER_3D':
            raise ValueError(f'{name} is not a bottom-water driver')
        cache = getattr(self, '_sediment_bottom_water_values', {})
        if name in cache:
            a = cache[name]
            return a if idx is None else a[np.asarray(idx, dtype=np.int64).ravel()]
        if self._has_reader_variable(name):
            raise RuntimeError(f'Missing valid bottom-water sample: {name}')
        # Explicitly absent reader: preserve the historic model config fallback.
        return self._env_array(name, fallback, idx=idx)

    def _build_required_variables(self):
        """
        Build required_variables from active configuration.

        Called in prepare_run(), after user configs have been set and before
        super().prepare_run() prepares/interpolates environment readers.
        """
        req = dict(self.BASE_REQUIRED_VARIABLES)
        # OpenDrift allocates the previous-environment buffer from these
        # metadata BEFORE prepare_run().  ChemicalDrift rebuilds the registry
        # before super().run(), so retaining eta must be decided here.  Keep
        # the historic vertical-advection history path independently of the
        # (default-disabled) water-column-stretching switch.
        eta_history_required = (
            bool(self.get_config('drift:water_column_stretching')) or
            bool(self.get_config('drift:vertical_advection'))
        )
        req['sea_surface_height'] = dict(req['sea_surface_height'])
        if eta_history_required:
            req['sea_surface_height']['store_previous'] = True

        # Native OpenDrift vertical_mixing() uses ocean_mixed_layer_thickness
        # unconditionally, even with 3D eddy diffusivity from the environment.
        # Require it ONLY when mixing is enabled; preserve its existing policy.
        if bool(self.get_config('drift:vertical_mixing')):
            req['ocean_mixed_layer_thickness'] = {
                'fallback': 50, 'important': False}

        dynamic_partitioning = bool(
            self.get_config('chemical:dynamic_partitioning')
        )
        degradation_enabled = bool(
            self.get_config('chemical:transformations:degradation')
        )
        degradation_mode = self.get_config(
            'chemical:transformations:degradation_mode'
        )
        volatilization_enabled = bool(
            self.get_config('chemical:transformations:volatilization')
        )
        do_dep = bool(
            self.get_config('chemical:sediment:enable_deposition')
        )
        do_res = bool(
            self.get_config('chemical:sediment:enable_resuspension')
        )
        sediment_exchange_enabled = do_dep or do_res
        legacy_exchange = self._legacy_sediment_exchange()
        include_wave_stress = bool(
            self.get_config('chemical:sediment:include_wave_stress')
        )
        include_other_stress = bool(
            self.get_config('chemical:sediment:include_other_stress')
        )
        stress_mode = self.get_config('chemical:sediment:stress_param_mode')
        oxygen_dispersion_active = self._oxygen_permeability_dispersion_active()
        oxygen_bioirrigation_active = self._oxygen_bioirrigation_active()
        resuspension_critstress_mode = self._resolved_resuspension_critstress_mode()
        exchange_branch = self._resolved_exchange_branch_config()
        # Dynamic partitioning needs SPM/DOC, fOC, pH, and mixed-layer depth.
        if dynamic_partitioning:
            req.update(self.PARTITIONING_REQUIRED_VARIABLES)

            # Dissolved <-> reversible-sediment partitioning also uses the local
            # interaction and active-layer geometry in update_transfer_rates().
            # Request those fields even when deposition/resuspension are disabled;
            # otherwise they are absent from self.environment and a physical zero
            # active-layer thickness silently collapses the LMM->sediment rate.
            transfer_setup = self.get_config('chemical:transfer_setup')
            sediment_partitioning_active = (
                transfer_setup in ('organics', 'metals', '137Cs_rev', 'custom')
                and bool(self.get_config('chemical:species:Sediment_reversible'))
            )
            if sediment_partitioning_active:
                req.update(self.SEDIMENT_EXCHANGE_REQUIRED_VARIABLES)
        # Single-rate degradation may need extra environmental fields.
        if degradation_enabled and degradation_mode == 'SingleRateConstants':
            if bool(self.get_config('chemical:transformations:Biodegradation')):
                req.update(self.BIODEGRADATION_REQUIRED_VARIABLES)

                sediment_oxygen_model = self.get_config('chemical:sediment:oxygen_model')

                if sediment_oxygen_model == 'PRESCRIBED_OPD':
                    req.update(self.SEDIMENT_OXYGEN_GEOMETRY_REQUIRED_VARIABLES)
                    req.update(self.SEDIMENT_OXYGEN_OPD_REQUIRED_VARIABLES)

                elif sediment_oxygen_model in ('ZERO_ORDER', 'ZERO_ORDER_DBL'):
                    req.update(self.SEDIMENT_OXYGEN_GEOMETRY_REQUIRED_VARIABLES)
                    req.update(self.SEDIMENT_OXYGEN_TRANSPORT_REQUIRED_VARIABLES)
                    if oxygen_dispersion_active:
                        req.update(self.SEDIMENT_OXYGEN_PERMEABILITY_REQUIRED_VARIABLES)
                    if oxygen_bioirrigation_active:
                        req.update(self.SEDIMENT_OXYGEN_BIOIRRIGATION_REQUIRED_VARIABLES)

                    oxygen_demand_mode = self.get_config('chemical:sediment:oxygen_demand_mode')
                    if oxygen_demand_mode == 'VOLUMETRIC_RATE':
                        req.update(self.SEDIMENT_OXYGEN_VOLUMETRIC_REQUIRED_VARIABLES)
                    else:
                        req.update(self.SEDIMENT_OXYGEN_FLUX_REQUIRED_VARIABLES)

                    if sediment_oxygen_model == 'ZERO_ORDER_DBL':
                        req.update(self.SEDIMENT_OXYGEN_DBL_REQUIRED_VARIABLES)

                elif sediment_oxygen_model == 'TWO_LAYER_DBL':
                    req.update(self.SEDIMENT_OXYGEN_GEOMETRY_REQUIRED_VARIABLES)
                    req.update(self.SEDIMENT_OXYGEN_TRANSPORT_REQUIRED_VARIABLES)
                    if oxygen_dispersion_active:
                        req.update(self.SEDIMENT_OXYGEN_PERMEABILITY_REQUIRED_VARIABLES)
                    if oxygen_bioirrigation_active:
                        req.update(self.SEDIMENT_OXYGEN_BIOIRRIGATION_REQUIRED_VARIABLES)
                    req.update(self.SEDIMENT_OXYGEN_DBL_REQUIRED_VARIABLES)
                    req.update(self.SEDIMENT_OXYGEN_TWO_LAYER_REQUIRED_VARIABLES)
            if bool(self.get_config('chemical:transformations:Photodegradation')):
                req.update(self.PHOTODEGRADATION_REQUIRED_VARIABLES)
            if bool(self.get_config('chemical:transformations:Hydrolysis')):
                req.update(self.HYDROLYSIS_REQUIRED_VARIABLES)
        # Permeability-driven O2 dispersion needs current shear even when
        # deposition and resuspension are both disabled. Request only the
        # EXPLICITLY selected current-stress source; presence of a reader's
        # sea_floor_current_stress field cannot override CALCULATED mode.
        if oxygen_dispersion_active:
            if self._current_stress_source() == 'DIRECT':
                req.update(self.DIRECT_CURRENT_STRESS_REQUIRED_VARIABLES)
            else:
                if stress_mode in ('LOG_Z0', 'GRAIN_D50'):
                    req.update(self.SEDIMENT_BOTTOM_VELOCITY_REQUIRED_VARIABLES)
                if stress_mode == 'LOG_Z0':
                    req.update(self.SEDIMENT_LOG_Z0_REQUIRED_VARIABLES)
                if stress_mode == 'GRAIN_D50':
                    req.update(self.SEDIMENT_GRAIN_D50_REQUIRED_VARIABLES)
                if stress_mode in ('MANNING', 'CHEZY', 'WHITE_COLEBROOK'):
                    req.update(self.SEDIMENT_BULK_FLOW_REQUIRED_VARIABLES)

        if volatilization_enabled:
            req.update(self.VOLATILIZATION_REQUIRED_VARIABLES)
            if self.get_config('chemical:transformations:volatilization_sea_ice'):
                req.update(self.SEA_ICE_REQUIRED_VARIABLES)
        if sediment_exchange_enabled:
            req.update(self.SEDIMENT_EXCHANGE_REQUIRED_VARIABLES)
            # Bed grain size can be used for sediment-carrier acquisition even
            # when critical stress/roughness is not being calculated.
            req.update(self.SEDIMENT_GRAIN_D50_REQUIRED_VARIABLES)
            if legacy_exchange:
                return req

            # Current stress is an explicit configuration choice. Only DIRECT
            # requests sea_floor_current_stress; CALCULATED never loads it as
            # current-stress forcing, even if a reader advertises that field.
            # Missing DIRECT reader capability is rejected before this registry
            # is constructed by _resolve_current_stress_source().
            if self._current_stress_source() == 'DIRECT':
                req.update(self.DIRECT_CURRENT_STRESS_REQUIRED_VARIABLES)

            if stress_mode in ('LOG_Z0', 'GRAIN_D50'):
                req.update(self.SEDIMENT_BOTTOM_VELOCITY_REQUIRED_VARIABLES)
            if stress_mode == 'LOG_Z0':
                req.update(self.SEDIMENT_LOG_Z0_REQUIRED_VARIABLES)
            if stress_mode == 'GRAIN_D50':
                req.update(self.SEDIMENT_GRAIN_D50_REQUIRED_VARIABLES)
            if stress_mode in ('MANNING', 'CHEZY', 'WHITE_COLEBROOK'):
                req.update(self.SEDIMENT_BULK_FLOW_REQUIRED_VARIABLES)

            # WHITE_COLEBROOK uses configured nikuradse_ks for z0 internally, so no
            # sea_floor_roughness_length reader is needed unless wave stress needs
            # reader z0 through another mode.
            # Bed median grain size is an environmental input in every exchange
            # mode. It is needed for local sediment-carrier acquisition and may also
            # be needed by GRAIN_D50 roughness. USER threshold mode never suppresses it.
            req.update(self.SEDIMENT_GRAIN_D50_REQUIRED_VARIABLES)

            if do_res:
                req.update(self.SEDIMENT_RESUSPENSION_REQUIRED_VARIABLES)

            combo = self.get_config(
                'chemical:sediment:shear_stress_combination')

            if include_other_stress:
                req.update(self.OTHER_STRESS_REQUIRED_VARIABLES)
            if include_wave_stress:
                source = self._wave_stress_source()

                if source == 'CALCULATED':
                    forcing = self._resolved_wave_forcing_names()
                    if forcing['family'] == 'TOTAL':
                        req.update(self.WAVE_STRESS_REQUIRED_VARIABLES)
                        if forcing['formulation'] == 'SOULSBY_TP':
                            req.update(self.SOULSBY_TP_REQUIRED_VARIABLES)
                        else:  # JONSWAP_MADSEN_TM02
                            req.update(self.JONSWAP_MADSEN_TM02_REQUIRED_VARIABLES)
                    else:  # WIND_SEA
                        req.update(self.WIND_WAVE_STRESS_REQUIRED_VARIABLES)
                        if forcing['formulation'] == 'SOULSBY_TP':
                            req.update(self.WIND_SOULSBY_TP_REQUIRED_VARIABLES)
                        else:  # JONSWAP_MADSEN_TM02
                            req.update(self.WIND_JONSWAP_MADSEN_TM02_REQUIRED_VARIABLES)

                    wave_roughness = self._resolved_wave_roughness_mode()
                    if wave_roughness == 'LOG_Z0':
                        req.update(self.SEDIMENT_LOG_Z0_REQUIRED_VARIABLES)
                    elif wave_roughness == 'GRAIN_D50':
                        req.update(self.SEDIMENT_GRAIN_D50_REQUIRED_VARIABLES)

                else:  # DIRECT
                    req.update(self.DIRECT_WAVE_STRESS_REQUIRED_VARIABLES)
                    # Bathymetry/roughness may still be needed by current stress
                    # and sediment exchange, but are not required by DIRECT waves.

            if combo == 'SOULSBY_CLARKE' and (
                    include_wave_stress or include_other_stress):
                if include_wave_stress:
                    # Direction follows the same CF spectrum family as Hs/period;
                    # either "to" or "from" direction is sufficient.
                    forcing = self._resolved_wave_forcing_names()
                    direction_group = (
                        self.WAVE_DIRECTION_REQUIRED_VARIABLES
                        if forcing['family'] == 'TOTAL'
                        else self.WIND_WAVE_DIRECTION_REQUIRED_VARIABLES
                    )
                    for name, spec in direction_group.items():
                        if self._has_explicit_environment_source(name):
                            req[name] = dict(spec)
                # A direct scalar current stress needs a current direction whenever
                # SOULSBY_CLARKE combines it with an active wave or other vector.
                req.update(self.SEDIMENT_BOTTOM_VELOCITY_REQUIRED_VARIABLES)
                req.update(self.SEDIMENT_BULK_FLOW_REQUIRED_VARIABLES)

        return req

    @classmethod
    def _validate_required_variable_policy_declarations(cls):
        """Reject duplicate required-variable fallback declarations that diverge."""
        groups = (
            cls.BASE_REQUIRED_VARIABLES, cls.PARTITIONING_REQUIRED_VARIABLES,
            cls.SEDIMENT_EXCHANGE_REQUIRED_VARIABLES,
            cls.DIRECT_CURRENT_STRESS_REQUIRED_VARIABLES,
            cls.SEDIMENT_BOTTOM_VELOCITY_REQUIRED_VARIABLES,
            cls.SEDIMENT_LOG_Z0_REQUIRED_VARIABLES,
            cls.SEDIMENT_GRAIN_D50_REQUIRED_VARIABLES,
            cls.SEDIMENT_BULK_FLOW_REQUIRED_VARIABLES,
            cls.SEDIMENT_RESUSPENSION_REQUIRED_VARIABLES,
            cls.OTHER_STRESS_REQUIRED_VARIABLES, cls.WAVE_STRESS_REQUIRED_VARIABLES,
            cls.SOULSBY_TP_REQUIRED_VARIABLES,
            cls.JONSWAP_MADSEN_TM02_REQUIRED_VARIABLES,
            cls.WAVE_DIRECTION_REQUIRED_VARIABLES,
            cls.WIND_WAVE_STRESS_REQUIRED_VARIABLES,
            cls.WIND_SOULSBY_TP_REQUIRED_VARIABLES,
            cls.WIND_JONSWAP_MADSEN_TM02_REQUIRED_VARIABLES,
            cls.WIND_WAVE_DIRECTION_REQUIRED_VARIABLES,
            cls.DIRECT_WAVE_STRESS_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_GEOMETRY_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_OPD_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_TRANSPORT_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_PERMEABILITY_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_BIOIRRIGATION_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_VOLUMETRIC_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_FLUX_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_DBL_REQUIRED_VARIABLES,
            cls.SEDIMENT_OXYGEN_TWO_LAYER_REQUIRED_VARIABLES,
        )
        seen = {}
        for group in groups:
            for name, spec in group.items():
                if name not in cls.ENVIRONMENT_INPUT_POLICIES:
                    continue
                fallback = spec.get('fallback')
                if name in seen and fallback != seen[name]:
                    raise RuntimeError(
                        f'Conflicting required-variable fallback declarations for {name}: '
                        f'{seen[name]!r} versus {fallback!r}.')
                seen[name] = fallback
        for name, policy in cls.ENVIRONMENT_INPUT_POLICIES.items():
            if name in seen and seen[name] != policy['sentinel']:
                raise RuntimeError(
                    f'Required-variable fallback for {name}={seen[name]!r} does not '
                    f'match policy sentinel {policy["sentinel"]!r}.')
        return True

    def _sync_policy_environment_fallbacks(self, req):
        """Synchronize actual OpenDrift fallback config with active policy sentinels.

        ``Environment`` owns the fallback configuration and shares the simulation
        config dictionary. Calling ``self.env.set_config`` remains valid after
        seeding, unlike the simulation-level set_config method. Policy-managed
        environment fallbacks are implementation sentinels, not user physical
        defaults; physical defaults belong to the documented ``chemical:*`` keys.
        """
        if not hasattr(self, 'env'):
            return
        for name, spec in req.items():
            policy = self.ENVIRONMENT_INPUT_POLICIES.get(name)
            if policy is None:
                continue
            expected = float(policy['sentinel'])
            declared = spec.get('fallback')
            if declared != expected:
                raise RuntimeError(
                    f'Active required-variable fallback for {name}={declared!r} '
                    f'does not match policy sentinel {expected!r}.')
            key = f'environment:fallback:{name}'
            try:
                current = self.env.get_config(key)
            except (KeyError, ValueError) as exc:
                raise RuntimeError(f'Missing OpenDrift fallback config key {key!r}.') from exc
            if current is not None and float(current) != expected:
                config_key = policy.get('config_key')
                guidance = (f'; set {config_key} for the physical fallback'
                            if config_key else '')
                raise ValueError(
                    f'{key} is policy-managed and must remain the internal sentinel '
                    f'{expected!r}, got {current!r}{guidance}.')
            self.env.set_config(key, expected)

    def _validate_runtime_fallback_parity(self, req):
        if not hasattr(self, 'env'):
            return True
        for name, spec in req.items():
            policy = self.ENVIRONMENT_INPUT_POLICIES.get(name)
            if policy is None:
                continue
            expected = float(policy['sentinel'])
            actual = self.env.get_config(f'environment:fallback:{name}')
            envspec = self.env.required_variables.get(name, {})
            if spec.get('fallback') != expected or envspec.get('fallback') != expected:
                raise RuntimeError(f'Required-variable fallback parity failed for {name}.')
            if actual is None or float(actual) != expected:
                raise RuntimeError(f'OpenDrift environment fallback parity failed for {name}.')
        return True

    def _sync_required_variables_from_config(self):
        """
        Synchronize the configuration-dependent ChemicalDrift environmental
        requirements with OpenDrift's Environment object.

        ChemicalDrift keeps a class-level superset of environmental variables so
        OpenDrift can register all environment:constant:* and
        environment:fallback:* configuration keys during construction.

        Runtime configuration selects the actual subset. Because readers may have
        been added before this subset is finalized, rebuild the relevant parts of
        Environment.priority_list from the readers already attached to the model.
        """
        self._validate_environment_input_policies()
        self._validate_environment_data_quality_policies()
        self._validate_required_variable_policy_declarations()
        req = self._build_required_variables()
        for name in req:
            prefix = self.ENVIRONMENT_DATA_QUALITY_POLICIES[name].get('ph_config_prefix')
            if prefix is not None:
                # The shared environment manager resolves the existing pH
                # limits before choosing between providers and fallbacks.
                req[name] = dict(req[name], valid_range=(prefix + '_min', prefix + '_max'))

        self.required_variables = req

        if not hasattr(self, 'env'):
            return req

        self.env.required_variables = req
        self._sync_policy_environment_fallbacks(req)
        self._validate_runtime_fallback_parity(req)

        # Keep profile/desired-variable metadata synchronized.
        self.env.required_profiles = [
            name for name, spec in req.items()
            if spec.get('profiles', False) is True
        ]

        self.env.desired_variables = [
            name for name, spec in req.items()
            if spec.get('important', True) is False
        ]

        self.required_profiles = list(self.env.required_profiles)
        self.desired_variables = list(self.env.desired_variables)

        # Remove priority entries that are no longer required.
        for variable in list(self.env.priority_list):
            if variable not in req:
                del self.env.priority_list[variable]

        # Re-register already attached non-lazy readers for variables that have
        # become required after configuration changes.
        for reader_name, reader in self.env.readers.items():
            if getattr(reader, 'is_lazy', False):
                continue

            reader_variables = set(getattr(reader, 'variables', []))

            for variable in req:
                if variable not in reader_variables:
                    continue

                if variable not in self.env.priority_list:
                    self.env.priority_list[variable] = [reader_name]
                elif reader_name not in self.env.priority_list[variable]:
                    self.env.priority_list[variable].append(reader_name)

        return req

    @staticmethod
    def _chemical_element_array_length(elements_obj):
        """Best-effort length of an OpenDrift element array.

        Empty element buffers are created during model initialization using the
        class-level ElementType. When optional Chemical variables are enabled
        later from configuration, these empty buffers must be rebuilt with the
        new concrete ElementType before delayed/scheduled particles are moved
        into them.
        """
        if elements_obj is None:
            return 0
        try:
            return len(elements_obj)
        except Exception:
            pass
        try:
            return int(len(elements_obj.lon))
        except Exception:
            return 0

    def _chemical_sync_element_buffer(self, attr_name, required_names):
        """Rebuild an empty element buffer if it lacks optional variables.

        This keeps self.elements and self.elements_scheduled consistent with
        self.ElementType after optional output settings are read from
        configuration. Non-empty buffers are never silently rebuilt, because
        that would drop already seeded particles.
        """
        elements_obj = getattr(self, attr_name, None)
        if elements_obj is None:
            return

        missing = [name for name in required_names if not hasattr(elements_obj, name)]
        if not missing:
            return

        n = self._chemical_element_array_length(elements_obj)
        if n == 0:
            setattr(self, attr_name, self.ElementType())
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    'Rebuilt empty Chemical element buffer %s with optional variables: %s',
                    attr_name, ', '.join(required_names)
                )
            return

        raise RuntimeError(
            f"Chemical element buffer '{attr_name}' already contains {n} element(s) "
            f"but is missing required optional variable(s): {missing}. "
            'Set chemical:transformations:Save_single_degr_mass, '
            'chemical:transformations:save_degradation_diagnostics, '
            'chemical:sediment:save_bed_interaction, and '
            'chemical:sediment:save_oxygen_diagnostics before any seeding, '
            'or restart the model.'
        )

    def _validate_degradation_diagnostics_config(self):
        """Reject instantaneous degradation diagnostics that cannot populate."""
        if not bool(self.get_config(
                'chemical:transformations:save_degradation_diagnostics')):
            return

        transfer_setup = self.get_config('chemical:transfer_setup')
        if transfer_setup not in ('organics', 'custom'):
            raise ValueError(
                'chemical:transformations:save_degradation_diagnostics=True '
                "requires chemical:transfer_setup to be 'organics' or 'custom', "
                'because degradation() is otherwise not called by ChemicalDrift.update().'
            )
        if not bool(self.get_config('chemical:transformations:degradation')):
            raise ValueError(
                'chemical:transformations:save_degradation_diagnostics=True '
                'requires chemical:transformations:degradation=True.'
            )
        if self.get_config(
                'chemical:transformations:degradation_mode'
                ) != 'SingleRateConstants':
            raise ValueError(
                'chemical:transformations:save_degradation_diagnostics=True '
                "requires chemical:transformations:degradation_mode='SingleRateConstants'."
            )

        photo = bool(self.get_config('chemical:transformations:Photodegradation'))
        bio = bool(self.get_config('chemical:transformations:Biodegradation'))
        hydro = bool(self.get_config('chemical:transformations:Hydrolysis'))
        if not (photo or bio or hydro):
            raise ValueError(
                'chemical:transformations:save_degradation_diagnostics=True '
                'requires at least one of Photodegradation, Biodegradation, or '
                'Hydrolysis to be enabled.'
            )
        Chemical.degradation_diagnostic_schema_key(photo, bio, hydro)

    def _validate_sediment_oxygen_diagnostics_config(self):
        """Reject diagnostic configurations that would never be populated."""
        if not bool(self.get_config('chemical:sediment:save_oxygen_diagnostics')):
            return

        transfer_setup = self.get_config('chemical:transfer_setup')
        if transfer_setup not in ('organics', 'custom'):
            raise ValueError(
                'chemical:sediment:save_oxygen_diagnostics=True requires '
                "chemical:transfer_setup to be 'organics' or 'custom', because "
                'degradation() is otherwise not called by ChemicalDrift.update().'
            )

        if not bool(self.get_config('chemical:transformations:degradation')):
            raise ValueError(
                'chemical:sediment:save_oxygen_diagnostics=True requires '
                'chemical:transformations:degradation=True.'
            )
        if self.get_config('chemical:transformations:degradation_mode') != 'SingleRateConstants':
            raise ValueError(
                'chemical:sediment:save_oxygen_diagnostics=True requires '
                "chemical:transformations:degradation_mode='SingleRateConstants'."
            )
        if not bool(self.get_config('chemical:transformations:Biodegradation')):
            raise ValueError(
                'chemical:sediment:save_oxygen_diagnostics=True requires '
                'chemical:transformations:Biodegradation=True.'
            )

        k_aer = float(self._resolved_sediment_aerobic_biodegradation_rate())
        k_ana = float(self.get_config(
            'chemical:transformations:k_Anaerobic_water'
        ))
        if k_aer <= 0.0 and k_ana <= 0.0:
            raise ValueError(
                'chemical:sediment:save_oxygen_diagnostics=True requires at '
                'least one positive biodegradation endpoint rate so the '
                'sediment-oxygen calculation is actually evaluated.'
            )

        # Also validate the model/demand selector combination before seeding.
        Chemical.sediment_oxygen_diagnostic_schema_key(
            self.get_config('chemical:sediment:oxygen_model'),
            self.get_config('chemical:sediment:oxygen_demand_mode'),
            self.get_config('chemical:sediment:oxygen_porewater_transport'),
            self.get_config('chemical:sediment:oxygen_bioirrigation_mode'),
        )

    def _validate_sediment_oxygen_transport_config(self):
        """Validate active sediment-O2 transport choices before runtime."""
        if not bool(self.get_config('chemical:transformations:degradation')):
            return
        if self.get_config(
                'chemical:transformations:degradation_mode'
                ) != 'SingleRateConstants':
            return
        if not bool(self.get_config('chemical:transformations:Biodegradation')):
            return

        model = self.get_config('chemical:sediment:oxygen_model')
        transport = self.get_config('chemical:sediment:oxygen_porewater_transport')
        bio_mode = self.get_config('chemical:sediment:oxygen_bioirrigation_mode')

        if transport not in ('MOLECULAR', 'PERMEABILITY_DISPERSION'):
            raise ValueError(
                'Unknown chemical:sediment:oxygen_porewater_transport: '
                f'{transport!r}'
            )
        if bio_mode not in ('NONE', 'RADI_GAUSSIAN'):
            raise ValueError(
                'Unknown chemical:sediment:oxygen_bioirrigation_mode: '
                f'{bio_mode!r}'
            )

        mechanistic = model in ('ZERO_ORDER', 'ZERO_ORDER_DBL', 'TWO_LAYER_DBL')
        if transport == 'PERMEABILITY_DISPERSION' and not mechanistic:
            raise ValueError(
                'PERMEABILITY_DISPERSION requires a mechanistic sediment-O2 '
                'model: ZERO_ORDER, ZERO_ORDER_DBL, or TWO_LAYER_DBL. '
                f'Got {model!r}.'
            )
        if bio_mode != 'NONE' and not mechanistic:
            raise ValueError(
                'Bioirrigation requires ZERO_ORDER, ZERO_ORDER_DBL, or '
                f'TWO_LAYER_DBL. Got {model!r}.'
            )
        if (bio_mode != 'NONE' and model in ('ZERO_ORDER', 'ZERO_ORDER_DBL')
                and self.get_config('chemical:sediment:oxygen_demand_mode')
                != 'VOLUMETRIC_RATE'):
            raise ValueError(
                'Bioirrigation with ZERO_ORDER or ZERO_ORDER_DBL requires '
                "chemical:sediment:oxygen_demand_mode='VOLUMETRIC_RATE'."
            )

        if transport == 'PERMEABILITY_DISPERSION':
            self._validate_scalar_param(
                'chemical:sediment:oxygen_permeability_threshold',
                self.get_config('chemical:sediment:oxygen_permeability_threshold'),
                gt=0.0,
            )
            self._validate_scalar_param(
                'chemical:sediment:oxygen_dispersion_alpha',
                self.get_config('chemical:sediment:oxygen_dispersion_alpha'),
                ge=0.0,
            )
            fallback = float(self.get_config('chemical:sediment:oxygen_permeability'))
            has_map = self._has_reader_variable('sea_floor_permeability')
            if not (np.isfinite(fallback) and fallback > 0.0) and not has_map:
                raise ValueError(
                    'PERMEABILITY_DISPERSION requires either a positive '
                    'chemical:sediment:oxygen_permeability fallback or a reader '
                    'that supplies sea_floor_permeability.'
                )

        if bio_mode != 'NONE':
            self._validate_scalar_param(
                'chemical:sediment:oxygen_bioirrigation_depth_scale',
                self.get_config('chemical:sediment:oxygen_bioirrigation_depth_scale'),
                gt=0.0,
            )
            alpha0 = float(self.get_config(
                'chemical:sediment:oxygen_bioirrigation_alpha0'
            ))
            has_alpha_map = self._has_reader_variable(
                'sediment_bioirrigation_alpha0'
            )
            if not (np.isfinite(alpha0) and alpha0 >= 0.0) and not has_alpha_map:
                raise ValueError(
                    'Enabled bioirrigation requires a non-negative '
                    'chemical:sediment:oxygen_bioirrigation_alpha0 or a reader '
                    'that supplies sediment_bioirrigation_alpha0.'
                )

    def _configure_element_type_from_config(self):
        save_single = bool(
            self.get_config('chemical:transformations:Save_single_degr_mass')
        )
        save_deg_diag = bool(
            self.get_config('chemical:transformations:save_degradation_diagnostics')
        )
        save_bed = bool(
            self.get_config('chemical:sediment:save_bed_interaction')
        )
        save_o2 = bool(
            self.get_config('chemical:sediment:save_oxygen_diagnostics')
        )
        legacy_bed = save_bed and self._legacy_sediment_exchange()

        degradation_photo = bool(
            self.get_config('chemical:transformations:Photodegradation')
        )
        degradation_bio = bool(
            self.get_config('chemical:transformations:Biodegradation')
        )
        degradation_hydro = bool(
            self.get_config('chemical:transformations:Hydrolysis')
        )

        oxygen_model = self.get_config('chemical:sediment:oxygen_model')
        oxygen_demand_mode = self.get_config(
            'chemical:sediment:oxygen_demand_mode'
        )
        oxygen_porewater_transport = self.get_config(
            'chemical:sediment:oxygen_porewater_transport'
        )
        oxygen_bioirrigation_mode = self.get_config(
            'chemical:sediment:oxygen_bioirrigation_mode'
        )

        if save_deg_diag:
            self._validate_degradation_diagnostics_config()
            degradation_schema_key = Chemical.degradation_diagnostic_schema_key(
                degradation_photo, degradation_bio, degradation_hydro
            )
            degradation_names = Chemical.degradation_diagnostic_variable_names(
                degradation_photo, degradation_bio, degradation_hydro
            )
        else:
            degradation_schema_key = None
            degradation_names = ()

        if save_o2:
            self._validate_sediment_oxygen_diagnostics_config()
            o2_schema_key = Chemical.sediment_oxygen_diagnostic_schema_key(
                oxygen_model, oxygen_demand_mode, oxygen_porewater_transport,
                oxygen_bioirrigation_mode,
            )
            o2_names = Chemical.sediment_oxygen_diagnostic_variable_names(
                oxygen_model, oxygen_demand_mode, oxygen_porewater_transport,
                oxygen_bioirrigation_mode,
            )
        else:
            o2_schema_key = None
            o2_names = ()

        # Only configuration changes that alter the concrete element schema
        # participate in this key. For example, oxygen_demand_mode does not
        # change the schema for FIXED_FRACTION, PRESCRIBED_OPD, or TWO_LAYER_DBL.
        key = (save_single, degradation_schema_key, save_bed, legacy_bed, o2_schema_key)

        required_names = []
        if save_single:
            required_names.extend(Chemical.SINGLE_DEGRADATION_VARIABLE_NAMES)
        if save_deg_diag:
            required_names.extend(degradation_names)
        if save_bed:
            required_names.extend(
                Chemical.LEGACY_BED_INTERACTION_VARIABLE_NAMES if legacy_bed
                else Chemical.BED_INTERACTION_VARIABLE_NAMES
            )
        if save_o2:
            required_names.extend(o2_names)

        if getattr(self, '_chemical_element_type_key', None) != key:
            if hasattr(self, 'elements') and self.num_elements_active() > 0:
                raise RuntimeError(
                    'Cannot change optional Chemical element variables after seeding. '
                    'Set chemical:transformations:Save_single_degr_mass, '
                    'chemical:transformations:save_degradation_diagnostics, '
                    'chemical:sediment:save_bed_interaction, '
                    'chemical:sediment:save_oxygen_diagnostics, oxygen_model, and '
                    'oxygen_demand_mode/oxygen_porewater_transport/'
                    'oxygen_bioirrigation_mode before '
                    'seed_elements().'
                )

            self.ElementType = Chemical.make_element_type(
                save_single_degr_mass=save_single,
                save_degradation_diagnostics=save_deg_diag,
                degradation_photodegradation=degradation_photo,
                degradation_biodegradation=degradation_bio,
                degradation_hydrolysis=degradation_hydro,
                save_bed_interaction=save_bed,
                legacy_bed_interaction=legacy_bed,
                save_sediment_oxygen_diagnostics=save_o2,
                sediment_oxygen_model=oxygen_model,
                sediment_oxygen_demand_mode=oxygen_demand_mode,
                sediment_oxygen_porewater_transport=oxygen_porewater_transport,
                sediment_oxygen_bioirrigation_mode=oxygen_bioirrigation_mode,
            )
            self._chemical_element_type_key = key

        # Important: OpenDrift may already have created empty active/scheduled
        # element arrays from the class-level default ElementType before runtime
        # configuration is applied. Rebuild only empty buffers so that delayed
        # release can move scheduled elements without AttributeError.
        if required_names:
            self._chemical_sync_element_buffer('elements', required_names)
            self._chemical_sync_element_buffer('elements_scheduled', required_names)
            self._chemical_sync_element_buffer('elements_deactivated', required_names)

    def _finalize_configuration(self):
        """Finalize species and dependent environmental requirements before seeding."""
        super()._finalize_configuration()
        self._configure_species()
        self._sync_required_variables_from_config()

    def _configure_species(self):
        """Resolve species toggles and derived flags while configuration is writable.

        For predefined transfer_setup values, species toggles are reset to a consistent
        state to avoid stale/leftover activated species from previous runs or manual
        configuration changes that are not compatible with the selected scheme.

        For transfer_setup == 'custom', species toggles must be set manually.
        """
        transfer_setup = self.get_config('chemical:transfer_setup')

        # Reset derived convenience flags
        self.set_config('chemical:slowly_fraction', False)
        self.set_config('chemical:irreversible_fraction', False)

        all_species_keys = [
            'LMM', 'LMMcation', 'LMManion',
            'Colloid', 'Humic_colloid', 'Polymer',
            'Particle_reversible', 'Particle_slowly_reversible', 'Particle_irreversible',
            'Sediment_reversible', 'Sediment_slowly_reversible', 'Sediment_buried', 'Sediment_irreversible',
        ]

        if transfer_setup != 'custom':
            # Preserve user choice for optional irreversible pools where supported
            keep_particle_irrev = self.get_config('chemical:species:Particle_irreversible')
            keep_sediment_irrev = self.get_config('chemical:species:Sediment_irreversible')

            # Reset all known species toggles first (prevents stale state)
            for key in all_species_keys:
                self.set_config(f'chemical:species:{key}', False)

            if transfer_setup == 'metals':
                self.set_config('chemical:species:LMM', True)
                self.set_config('chemical:species:Particle_reversible', True)
                self.set_config('chemical:species:Particle_slowly_reversible', True)
                self.set_config('chemical:species:Sediment_reversible', True)
                self.set_config('chemical:species:Sediment_slowly_reversible', True)
                self.set_config('chemical:species:Sediment_buried', True)

                # Optional irreversible pools (only if user enabled them)
                if keep_particle_irrev:
                    self.set_config('chemical:species:Particle_irreversible', True)
                if keep_sediment_irrev:
                    self.set_config('chemical:species:Sediment_irreversible', True)

            elif transfer_setup == '137Cs_rev':
                self.set_config('chemical:species:LMM', True)
                self.set_config('chemical:species:Particle_reversible', True)
                self.set_config('chemical:species:Sediment_reversible', True)

            elif transfer_setup == 'Sandnesfj_Al':
                self.set_config('chemical:species:LMMcation', True)
                self.set_config('chemical:species:LMManion', True)
                self.set_config('chemical:species:Humic_colloid', True)
                self.set_config('chemical:species:Polymer', True)
                self.set_config('chemical:species:Particle_reversible', True)
                self.set_config('chemical:species:Sediment_reversible', True)

            elif transfer_setup == 'organics':
                self.set_config('chemical:species:LMM', True)
                self.set_config('chemical:species:Humic_colloid', True)
                self.set_config('chemical:species:Particle_reversible', True)
                self.set_config('chemical:species:Particle_slowly_reversible', True)
                self.set_config('chemical:species:Sediment_reversible', True)
                self.set_config('chemical:species:Sediment_slowly_reversible', True)
                self.set_config('chemical:species:Sediment_buried', True)

                # Optional irreversible pools (only if user enabled them)
                if keep_particle_irrev:
                    self.set_config('chemical:species:Particle_irreversible', True)
                if keep_sediment_irrev:
                    self.set_config('chemical:species:Sediment_irreversible', True)

            else:
                logger.error('No valid transfer_setup {}'.format(transfer_setup))
        else:
            # Custom setup: species must be set manually by the user
            pass

        # Derived convenience flags (always recomputed to avoid stale state)
        self.set_config(
            'chemical:slowly_fraction',
            bool(self.get_config('chemical:species:Sediment_slowly_reversible') and
                 self.get_config('chemical:species:Particle_slowly_reversible')))
        self.set_config(
            'chemical:irreversible_fraction',
            bool(self.get_config('chemical:species:Sediment_irreversible') and
                 self.get_config('chemical:species:Particle_irreversible')))

    def init_species(self):
        """Build the ordered species list from the active configuration."""
        if self.mode is Mode.Config:
            self._configure_species()

        # Build species list in fixed order
        self.name_species=[]
        if self.get_config('chemical:species:LMM'):
            self.name_species.append('LMM')
        if self.get_config('chemical:species:LMMcation'):
            self.name_species.append('LMMcation')
        if self.get_config('chemical:species:LMManion'):
            self.name_species.append('LMManion')
        if self.get_config('chemical:species:Colloid'):
            self.name_species.append('Colloid')
        if self.get_config('chemical:species:Humic_colloid'):
            self.name_species.append('Humic colloid')
        if self.get_config('chemical:species:Polymer'):
            self.name_species.append('Polymer')
        if self.get_config('chemical:species:Particle_reversible'):
            self.name_species.append('Particle reversible')
        if self.get_config('chemical:species:Particle_slowly_reversible'):
            self.name_species.append('Particle slowly reversible')
        if self.get_config('chemical:species:Particle_irreversible'):
            self.name_species.append('Particle irreversible')
        if self.get_config('chemical:species:Sediment_reversible'):
            self.name_species.append('Sediment reversible')
        if self.get_config('chemical:species:Sediment_slowly_reversible'):
            self.name_species.append('Sediment slowly reversible')
        if self.get_config('chemical:species:Sediment_buried'):
            self.name_species.append('Sediment buried')
        if self.get_config('chemical:species:Sediment_irreversible'):
            self.name_species.append('Sediment irreversible')

        self.nspecies      = len(self.name_species)
        if self.nspecies == 0:
            raise ValueError("No active species configured for chemical:transfer_setup='custom'.")

    def _build_transition_destination_cache(self):
        """
        Cache possible destination species for each source species.

        This assumes update_transfer_rates() modifies rates for existing transitions
        but does not create entirely new destination columns that are zero in
        self.transfer_rates. That matches the intended structure: init_transfer_rates()
        defines the topology, update_transfer_rates() applies local corrections.
        """
        rates = np.asarray(self.transfer_rates)

        if rates.ndim == 3:
            # Sandnesfj_Al: shape = salinity_bin x source x destination
            nonzero = np.any(rates != 0.0, axis=0)   # source x destination
        else:
            nonzero = rates != 0.0                   # source x destination

        self._transition_destinations = [
            np.flatnonzero(nonzero[src]).astype(np.int32)
            for src in range(self.nspecies)
        ]

    def init_transfer_rates(self):
        ''' Initialize the background species-to-species transfer-rate matrix.
        This routine builds self.transfer_rates as the baseline transition-rate tensor
        used by update_transfer_rates() and update_partitioning().

        1) Clear any stale cached species indices from previous setups.
        2) Allocate:
               transfer_rates[i, j]      = background rate from species i to species j [1/s]
               ntransformations[i, j]    = cumulative realized transitions i -> j
        3) Populate the matrix according to chemical:transfer_setup:
               - 'organics'
               - 'metals'
               - '137Cs_rev'
               - 'custom'
               - 'Sandnesfj_Al'
        4) Enforce zero diagonals so self-transitions are impossible:
               transfer_rates[i, i] = 0

        Organics setup
        --------------
        For organics, the matrix represents reversible exchange among:
            dissolved (LMM), humic colloid / DOM, suspended particles, sediments,
            slowly reversible pools, buried sediment, and optional irreversible pools.
        Main steps are:
        1) Build phase-specific partition coefficients
           - KOC_sed, KOC_SPM, KOC_DOM [L/kgOC]
           - optionally pH-dependent using speciation-weighted KOC
           - convert to:
                 Kd_sed = KOC_sed * fOC_sed
                 Kd_SPM = KOC_SPM * fOC_SPM
                 Kd_DOM = KOC_DOM * Org2C
        2) Compute adsorption/desorption constants
           - adsorption: k_ads = 33.3 / 3600     [L kg-1 s-1]
           - desorption: k_des = k_ads / Kd      [1/s]
        3) Apply background temperature and salinity normalization
           - background matrix entries are stored at representative Tref/Sref conditions
           - local corrections are later applied in update_transfer_rates()
        4) Fill matrix entries such as:
           - dissolved -> DOM: k12 = k_ads * concDOM
           - DOM -> dissolved: k21 = k_des_DOM / TcorrDOM / Scorr
           - dissolved -> SPM: k13 = k_ads * concSPM
           - SPM -> dissolved: k31 = k_des_SPM / TcorrSed / Scorr
           - dissolved -> sediment: k14 = (k_ads * 1e-3) * sed_L * sed_dens * (1-poro) * sed_phi / sed_H
           - sediment -> dissolved: k41 = k_des_sed * sed_phi / TcorrSed / Scorr
        5) Add optional slowly reversible and buried-sediment exchanges
           - reversible <-> slowly reversible
           - active sediment -> buried sediment
           - buried sediment -> active sediment pools

        Metals / 137Cs / custom / Sandnesfj_Al
        --------------------------------------
        These setups use fixed empirical transfer schemes specific to each model family.
        Typical forms are:
            dissolved -> particle  ~ Dc * Kd * concSPM
            particle  -> dissolved ~ Dc
            dissolved -> sediment  ~ Dc * Kd * sediment_inventory / layer_thickness
            sediment  -> dissolved ~ Dc * sediment_correction
        The Sandnesfj_Al setup stores a salinity-binned 3D rate tensor:
            transfer_rates[salinity_bin, i, j]
        '''
        transfer_setup=self.get_config('chemical:transfer_setup')
        irreversible_rate = self.get_config('chemical:transformations:irreversible_rate')
        logger.info( 'transfer setup: %s' % transfer_setup)
        # Clear any stale species indices from previous runs / setups
        for _attr in (
            'num_lmm', 'num_lmmcation', 'num_lmmanion',
            'num_col', 'num_humcol', 'num_polymer',
            'num_prev', 'num_psrev', 'num_pirrev',
            'num_srev', 'num_ssrev', 'num_sirrev',
            'num_sburied',
        ):
            if hasattr(self, _attr):
                delattr(self, _attr)

        self.transfer_rates = np.zeros((self.nspecies, self.nspecies), dtype=np.float32,)
        self.ntransformations = np.zeros((self.nspecies, self.nspecies), dtype=np.int64,)

        if transfer_setup == 'organics':
            self.num_lmm    = self.specie_name2num('LMM')
            self.num_humcol = self.specie_name2num('Humic colloid')
            self.num_prev   = self.specie_name2num('Particle reversible')
            self.num_srev   = self.specie_name2num('Sediment reversible')
            if self.get_config('chemical:species:Particle_slowly_reversible'):
                self.num_psrev  = self.specie_name2num('Particle slowly reversible')
            self.num_ssrev  = self.specie_name2num('Sediment slowly reversible')
            if self.get_config('chemical:species:Sediment_buried'):
                self.num_sburied = self.specie_name2num('Sediment buried')
            # Optional irreversible compartments (if enabled)
            if self.get_config('chemical:species:Sediment_irreversible'):
                self.num_sirrev = self.specie_name2num('Sediment irreversible')
            if self.get_config('chemical:species:Particle_irreversible'):
                self.num_pirrev = self.specie_name2num('Particle irreversible')

            # Values from EMERGE-Aquatox
            Org2C      = 0.526  # kgOC/KgOM
            #Kd         = self.get_config('chemical:transformations:Kd')
            KOW        = 10**self.get_config('chemical:transformations:LogKOW')
            KOWTref    = self.get_config('chemical:transformations:TrefKOW')
            DH_KOC_Sed = self.get_config('chemical:transformations:DeltaH_KOC_Sed')
            DH_KOC_DOM = self.get_config('chemical:transformations:DeltaH_KOC_DOM')
            Setchenow  = self.get_config('chemical:transformations:Setchenow')

            diss       = self.get_config('chemical:transformations:dissociation')
            pKa_acid   = self.get_config('chemical:transformations:pKa_acid')
            pKa_base   = self.get_config('chemical:transformations:pKa_base')
            if diss in ["acid", "amphoteric"] and pKa_acid < 0:
                raise ValueError("pKa_acid must be positive")
            if diss in ["base", "amphoteric"] and pKa_base < 0:
                raise ValueError("pKa_base must be positive")
            if diss == "amphoteric" and abs(pKa_acid - pKa_base) < 2:
                raise ValueError("pKa_base and pKa_acid must differ of at least two units")

            # NOTE: pKa_base is pKa of conjugate acid BH+ (base speciation: BH+ <-> B + H+)
            # representative pH for background (updated later per-particle in update_transfer_rates)
            pH_water   = 8.1
            pH_sed     = 6.9

            fOC_SPM    = self.get_config('chemical:transformations:fOC_SPM')       # typical values from 0.01 to 0.1 gOC/g
            fOC_sed    = self.get_config('chemical:transformations:fOC_sed')       # typical values from 0.01 to 0.1 gOC/g

            # environmental / sediment constants
            # Values from Simonsen et al (2019a)
            slow_coeff_ads = self.get_config('chemical:transformations:slow_coeff_ads')
            slow_coeff_des = self.get_config('chemical:transformations:slow_coeff_des')
            # Reference SPM is kg/m3 here (50e-3 kg/m3 = 50 g/m3).
            concSPM     = 50.e-3                                                # available SPM (kg/m3)
            sed_L       = self.get_config('chemical:sediment:mixing_depth')     # sediment mixing depth (m)
            sed_dens    = self.get_config('chemical:sediment:density')          # default particle density (kg/m3)
            sed_phi     = self.get_config('chemical:sediment:corr_factor')      # sediment correction factor
            sed_poro    = self.get_config('chemical:sediment:porosity')         # sediment porosity
            sed_H       = self.get_config('chemical:sediment:layer_thickness')  # thickness of seabed interaction layer (m)
            sed_burial  = self.get_config('chemical:sediment:burial_rate')      # sediment burial rate (m/y)
            sed_leaking_rate = self.get_config( 'chemical:sediment:buried_leaking_rate')
            # Org2C is kg C/kg DOM (dimensionless); this converts kg C/m3 to kg DOM/m3.
            concDOM   = 1.e-3 / Org2C    # concentration of available dissolved organic matter (kg/m3)
                                         # rough initial estimate for coastal waters, doi: 10.1002/lom3.10118

            if diss == "nondiss":
                # direct KOC inputs or fallback estimates

                KOC_sed = self.get_config("chemical:transformations:KOC_sed")
                if KOC_sed < 0:
                    # Empirical prefactor 2.62 has units L/kg_OC; Kow is dimensionless.
                    KOC_sed = 2.62 * KOW ** 0.82     # (L/kgOC), Park and Clough, 2014
                    #KOC_Sed    = 1.26 * kOW**0.81   # (L/KgOC), Ragas et al., 2019

                KOC_SPM = KOC_sed

                KOC_DOM = self.get_config("chemical:transformations:KOC_DOM")
                if KOC_DOM < 0:
                    # Empirical prefactor 2.88 has units L/kg_OC; result is KOC_DOM [L/kg_OC].
                    KOC_DOM = 2.88 * KOW ** 0.67  # (L/kgOC), Park and Clough, 2014
            else:
                # Sediment KOC components (L/kgOC)
                # (Franco et al., 2008) https://doi.org/10.1897/07-583.1 (Table 3)
                KOC_sed_n = self.get_config("chemical:transformations:KOC_sed")
                if KOC_sed_n < 0:
                    if diss == 'acid':
                        KOC_sed_n = 10 ** ((0.54 * np.log10(KOW)) + 1.11)
                    elif diss == 'base':
                        KOC_sed_n = 10 ** ((0.37 * np.log10(KOW)) + 1.70)
                    elif diss == 'amphoteric':
                        KOC_sed_n = 10 ** ((0.50 * np.log10(KOW)) + 1.13)

                # Automatic ionic KOC is evaluated only for species present in this mode.
                KOC_sed_acid = self.get_config("chemical:transformations:KOC_sed_acid")
                if KOC_sed_acid < 0:
                    if diss in ("acid", "amphoteric"):
                        KOC_sed_acid = 10 ** (0.11 * np.log10(KOW) + 1.54)
                    else:
                        KOC_sed_acid = 0.0  # Absent species: no empirical coefficient required.

                KOC_sed_base = self.get_config("chemical:transformations:KOC_sed_base")
                if KOC_sed_base < 0:
                    if diss in ("base", "amphoteric"):
                        KOC_sed_base = 10.0 ** ((pKa_base ** 0.65) * ((KOW / (KOW + 1.0)) ** 0.14)) # Franco et al. (2008)  https://doi.org/10.1897/07-583.1
                    else:
                        KOC_sed_base = 0.0  # Absent species: no empirical coefficient required.

                # DOM KOC components (L/kgOC)
                # Kd_DOM = KOC_DOM * Org2C,
                KOC_DOM_n = self.get_config("chemical:transformations:KOC_DOM")
                if KOC_DOM_n < 0:
                    # Empirical 0.08 is a unit-bearing fit factor; Kow is dimensionless and Org2C is kg
                    # C/kg DOM.
                    KOC_DOM_n = (0.08 * KOW) / Org2C   # from DOC to DOM, Burkhard L.P. (2000) https://doi.org/10.1021/es001269l
                    # KOC_DOM_n   = 2.88 * KOW**0.67   # (L/KgOC), Park and Clough, 2014

                KOC_DOM_acid = self.get_config("chemical:transformations:KOC_DOM_acid")
                if KOC_DOM_acid < 0:
                    if diss in ("acid", "amphoteric"):
                        KOC_DOM_acid = (0.08 * 10 ** (np.log10(KOW) - 3.5)) / Org2C  # KOC_DOC/Org2C, Trapp, S., Horobin, R.W., (2005) https://doi.org/ 10.1007/s00249-005-0472-1
                    else:
                        KOC_DOM_acid = 0.0  # Absent species: no empirical coefficient required.

                KOC_DOM_base = self.get_config("chemical:transformations:KOC_DOM_base")
                if KOC_DOM_base < 0:
                    if diss in ("base", "amphoteric"):
                        KOC_DOM_base = (0.08 * 10 ** (np.log10(KOW) - 3.5)) / Org2C  # KOC_DOC/Org2C, Trapp, S., Horobin, R.W., (2005) https://doi.org/ 10.1007/s00249-005-0472-1
                    else:
                        KOC_DOM_base = 0.0  # Absent species: no empirical coefficient required.

                # Background KOC for each phase at representative pH
                # SPM uses sediment KOC components by assumption.
                KOC_SPM = self.koc_updated(KOC_sed_n, KOC_sed_acid, KOC_sed_base,
                                       pH=pH_water, diss=diss, pKa_acid=pKa_acid, pKa_base=pKa_base)

                KOC_DOM = self.koc_updated(KOC_DOM_n, KOC_DOM_acid, KOC_DOM_base,
                                       pH=pH_water, diss=diss, pKa_acid=pKa_acid, pKa_base=pKa_base)

                KOC_sed = self.koc_updated(KOC_sed_n, KOC_sed_acid, KOC_sed_base,
                                       pH=pH_sed, diss=diss, pKa_acid=pKa_acid, pKa_base=pKa_base)



            # Convert to Kd (L/kg) using fOC (sed/SPM) and Org2C (DOM)
            #KOM_sed = KOC_sed * Org2C #  L/KgOC * KgOC/KgOM = L/KgOM
            #KOM_SPM = KOC_sed * Org2C #  L/KgOC * KgOC/KgOM = L/KgOM
            #KOM_DOM = KOC_DOM * Org2C #  L/KgOC * KgOC/KgOM = L/KgOM

            # to be calculated separately for sed, SPM, dom (different KOC, pH, fOC)
            # fOC_sed is kg organic C/kg dry sediment; Kd_sed is L/kg dry sediment.
            self.Kd_sed = Kd_sed = KOC_sed * fOC_sed    # L/KgOC * KgOC/KG = L/Kg
            # fOC_SPM is kg C/kg SPM; Kd_SPM is L/kg SPM.
            self.Kd_SPM = Kd_SPM = KOC_SPM * fOC_SPM    # L/KgOC * KgOC/KG = L/Kg
            # Org2C is kg C/kg DOM; Kd_DOM is L/kg DOM.
            self.Kd_DOM = Kd_DOM = KOC_DOM * Org2C      # L/KgOC * KgOC/KgOM * 1KgOM/Kg = L/Kg (=KOM_DOM)
            # TODO Use setconfig() to store these?

            logger.info("transfer setup: %s", transfer_setup)
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug('Partitioning coefficients (Tref,freshwater)')
                logger.debug("KOC_sed: %s L/KgOC", KOC_sed)
                logger.debug("KOC_SPM: %s L/KgOC", KOC_SPM)
                logger.debug("KOC_DOM: %s L/KgOC", KOC_DOM)
                logger.debug("Kd_sed: %s L/Kg", Kd_sed)
                logger.debug("Kd_SPM: %s L/Kg", Kd_SPM)
                logger.debug("Kd_DOM: %s L/Kg", Kd_DOM)

            # Base adsorption/desorption rates and background corrections
            # From Karickhoff and Morris 1985
            # 33.3 is in L/(kg sorbent h); dividing by 3600 gives L/(kg sorbent s).
            k_ads = 33.3 / (60*60) # L/(Kg*s) = 33 L/(kgOM*h)

            # k_des [s^-1] = k_ads [L/(kg s)] / Kd [L/kg]; carrier masses must match.
            k_des_sed = k_ads / Kd_sed # 1/s
            k_des_SPM = k_ads / Kd_SPM # 1/s
            k_des_DOM = k_ads / Kd_DOM # 1/s

            # Default corrections, assuming temperature 25 salinity 35
            TcorrSed = self.tempcorr("Arrhenius",DH_KOC_Sed,25,KOWTref)
            TcorrDOM = self.tempcorr("Arrhenius",DH_KOC_DOM,25,KOWTref)
            Scorr    = self.salinitycorr(Setchenow,KOWTref,35)

            # Convert kg/m3 to kg/L by multiplying 1e-3, matching k_ads in L/(kg s).
            concSPM = concSPM * 1e-3 # (Kg/L)
            # Convert kg DOM/m3 to kg DOM/L before applying k_ads [L/(kg DOM s)].
            concDOM = concDOM * 1e-3 # (Kg/L)

            self.k_ads = k_ads
            self.k21_0 = k_des_DOM
            self.k31_0 = k_des_SPM
            self.k41_0 = k_des_sed * sed_phi
            self.k64_0 = slow_coeff_des
            self.k53_0 = slow_coeff_des
            # self.k46_0 = slow_coeff_ads
            # self.k35_0 = slow_coeff_ads

            # TODO Use setconfig() to store these?

            # Fill transfer matrix (background at Tref, Sref)
            #   Dissolved  <->  Humic colloid
            # k12 [s^-1] = k_ads [L/(kg DOM s)] * C_DOM [kg DOM/L].
            self.transfer_rates[self.num_lmm,self.num_humcol] = k_ads * concDOM             # k12
            self.transfer_rates[self.num_humcol,self.num_lmm] = k_des_DOM / TcorrDOM / Scorr# k21

            #   Dissolved  <->  Particle reversible
            self.transfer_rates[self.num_lmm,self.num_prev] = k_ads * concSPM               # k13
            self.transfer_rates[self.num_prev,self.num_lmm] = k_des_SPM / TcorrSed / Scorr  # k31

            #   Dissolved  <->  Sediment reversible
            # Convert k_ads from L/(kg s) to m3/(kg s) with 1e-3 m3/L; sediment volume correction yields
            # s^-1.
            self.transfer_rates[self.num_lmm,self.num_srev] = \
                (k_ads *1e-3) * sed_L * sed_dens * (1.-sed_poro) * sed_phi / sed_H          # k14 # *1e-3, from L to m3, so k14 is 1/s
            self.transfer_rates[self.num_srev,self.num_lmm] = \
                k_des_sed * sed_phi / TcorrSed / Scorr                                      # k41

            #   Sediment reversible  <->  Sediment slowly reversible
            self.transfer_rates[self.num_srev,self.num_ssrev] = slow_coeff_ads                     # k46
            self.transfer_rates[self.num_ssrev,self.num_srev] = slow_coeff_des / TcorrSed / Scorr  # k64

            #   Particle reversible  <->  Particle slowly reversible
            if hasattr(self, 'num_psrev'):
                self.transfer_rates[self.num_prev,self.num_psrev] = slow_coeff_ads                     # k35
                self.transfer_rates[self.num_psrev,self.num_prev] = slow_coeff_des / TcorrSed / Scorr  # k53

            #   Reversible -> irreversible
            if hasattr(self, 'num_pirrev'):
                self.transfer_rates[self.num_prev, self.num_pirrev] = irreversible_rate
            if hasattr(self, 'num_sirrev'):
                self.transfer_rates[self.num_srev, self.num_sirrev] = irreversible_rate

            # Burial/leaking using dedicated sediment buried species
            # (m/y) / m / (s/y) = 1/s
            if hasattr(self, 'num_sburied'):
                # Sediment burial [m/year] / active depth [m] / 31556926 [s/year] => s^-1.
                burial_rate = sed_burial / sed_L / 31556926.0
                self.transfer_rates[self.num_srev, self.num_sburied] = burial_rate             # k47
                self.transfer_rates[self.num_ssrev, self.num_sburied] = burial_rate            # k57
                # Also bury irreversible sediment pool if present
                if hasattr(self, 'num_sirrev'):
                    self.transfer_rates[self.num_sirrev, self.num_sburied] = burial_rate

                leak_frac_to_ssrev = self.get_config('chemical:sediment:buried_leak_to_ssrev_fraction')
                leak_frac_to_ssrev = np.clip(leak_frac_to_ssrev, 0.0, 1.0)
                self.transfer_rates[self.num_sburied, self.num_srev] = sed_leaking_rate * (1.0 - leak_frac_to_ssrev)  # k74
                self.transfer_rates[self.num_sburied, self.num_ssrev] = sed_leaking_rate * leak_frac_to_ssrev         # k75

            #   Humic colloid   <->  Particle reversible (aggregation of DOC)
            self.transfer_rates[self.num_humcol,self.num_prev] = self.get_config('chemical:transformations:aggregation_rate')
            self.transfer_rates[self.num_prev,self.num_humcol] = 0

        elif transfer_setup == 'metals':    # renamed from radionuclides Bokna_137Cs

            self.num_lmm    = self.specie_name2num('LMM')
            self.num_prev   = self.specie_name2num('Particle reversible')
            self.num_srev   = self.specie_name2num('Sediment reversible')
            self.num_psrev  = self.specie_name2num('Particle slowly reversible')
            self.num_ssrev  = self.specie_name2num('Sediment slowly reversible')
            if self.get_config('chemical:species:Sediment_buried'):
                self.num_sburied = self.specie_name2num('Sediment buried')
            # Optional irreversible compartments (if enabled)
            if self.get_config('chemical:species:Sediment_irreversible'):
                self.num_sirrev = self.specie_name2num('Sediment irreversible')
            if self.get_config('chemical:species:Particle_irreversible'):
                self.num_pirrev = self.specie_name2num('Particle irreversible')

            # Values from Simonsen et al (2019a)
            Kd         = self.get_config('chemical:transformations:Kd')          # (m3/Kg)
            Dc         = self.get_config('chemical:transformations:Dc')          # (1/s)
            slow_coeff = self.get_config('chemical:transformations:slow_coeff')
            # Metal Kd is m3/kg: use C_SPM in kg/m3, not kg/L.
            concSPM    = 1.e-3   # concentration of available suspended particulate matter (kg/m3)
            sed_L = self.get_config('chemical:sediment:mixing_depth')            # sediment mixing depth (m)
            sed_dens =  self.get_config('chemical:sediment:density')             # default particle density (kg/m3)
            sed_f           =  self.get_config('chemical:sediment:effective_fraction')      # fraction of effective sorbents
            sed_phi         =  self.get_config('chemical:sediment:corr_factor')   # sediment correction factor
            sed_poro        =  self.get_config('chemical:sediment:porosity')      # sediment porosity
            sed_H =  self.get_config('chemical:sediment:layer_thickness')         # thickness of seabed interaction layer (m)

            #self.k_ads = Dc * Kd * 1e3 # L/(Kg*s)
            # Metal Dc [s^-1], Kd [m3/kg], C_SPM [kg/m3] => rate [s^-1].
            self.transfer_rates[self.num_lmm,self.num_prev] = Dc * Kd * concSPM
            self.transfer_rates[self.num_prev,self.num_lmm] = Dc
            self.transfer_rates[self.num_lmm,self.num_srev] = \
                Dc * Kd * sed_L * sed_dens * (1.-sed_poro) * sed_f * sed_phi / sed_H
            self.transfer_rates[self.num_srev,self.num_lmm] = Dc * sed_phi

            # Slow reversible sediment partitioning
            self.transfer_rates[self.num_srev, self.num_ssrev] = slow_coeff
            self.transfer_rates[self.num_ssrev, self.num_srev] = slow_coeff * 0.1

            #   Reversible -> irreversible
            if hasattr(self, 'num_pirrev'):
                self.transfer_rates[self.num_prev, self.num_pirrev] = irreversible_rate
            if hasattr(self, 'num_sirrev'):
                self.transfer_rates[self.num_srev, self.num_sirrev] = irreversible_rate

            # Burial/leaking to/from buried-sediment species
            if hasattr(self, 'num_sburied'):
                sed_burial = self.get_config('chemical:sediment:burial_rate')
                sed_leaking_rate = self.get_config('chemical:sediment:buried_leaking_rate')
                burial_rate = sed_burial / sed_L / 31556926.0
                self.transfer_rates[self.num_srev, self.num_sburied] = burial_rate
                self.transfer_rates[self.num_ssrev, self.num_sburied] = burial_rate
                # Also bury irreversible sediment pool if present
                if hasattr(self, 'num_sirrev'):
                    self.transfer_rates[self.num_sirrev, self.num_sburied] = burial_rate

                leak_frac_to_ssrev = self.get_config('chemical:sediment:buried_leak_to_ssrev_fraction')
                leak_frac_to_ssrev = np.clip(leak_frac_to_ssrev, 0.0, 1.0)
                self.transfer_rates[self.num_sburied, self.num_srev] = sed_leaking_rate * (1.0 - leak_frac_to_ssrev)
                self.transfer_rates[self.num_sburied, self.num_ssrev] = sed_leaking_rate * leak_frac_to_ssrev

            self.transfer_rates[self.num_prev,self.num_psrev] = slow_coeff
            self.transfer_rates[self.num_psrev,self.num_prev] = slow_coeff*.1

        elif transfer_setup == '137Cs_rev':

            self.num_lmm    = self.specie_name2num('LMM')
            self.num_prev   = self.specie_name2num('Particle reversible')
            self.num_srev   = self.specie_name2num('Sediment reversible')

            # Simpler version of Values from Simonsen et al (2019a)
            # Only consider the reversible fraction
            Kd         = self.get_config('chemical:transformations:Kd')
            Dc         = self.get_config('chemical:transformations:Dc')
            concSPM    = 1.e-3   # concentration of available suspended particulate matter (kg/m3)
            sed_L           = self.get_config('chemical:sediment:mixing_depth')# sediment mixing depth (m)
            sed_dens        = self.get_config('chemical:sediment:density')     # default particle density (kg/m3)
            sed_f           = self.get_config('chemical:sediment:effective_fraction') # fraction of effective sorbents
            sed_phi         = self.get_config('chemical:sediment:corr_factor') # sediment correction factor
            sed_poro        = self.get_config('chemical:sediment:porosity')    # sediment porosity
            sed_H =  self.get_config('chemical:sediment:layer_thickness')      # thickness of seabed interaction layer (m)

            self.transfer_rates[self.num_lmm,self.num_prev] = Dc * Kd * concSPM
            self.transfer_rates[self.num_prev,self.num_lmm] = Dc
            self.transfer_rates[self.num_lmm,self.num_srev] = \
                Dc * Kd * sed_L * sed_dens * (1.-sed_poro) * sed_f * sed_phi / sed_H
            self.transfer_rates[self.num_srev,self.num_lmm] = Dc * sed_phi

        elif transfer_setup=='custom':
        # Set transfer rates for the custom species configuration.
            if not self.get_config('chemical:species:LMM'):
                raise ValueError("custom transfer_setup currently requires chemical:species:LMM = True")

            self.num_lmm   = self.specie_name2num('LMM')
            if self.get_config('chemical:species:Colloid'):
                self.num_col = self.specie_name2num('Colloid')
            if self.get_config('chemical:species:Particle_reversible'):
                self.num_prev  = self.specie_name2num('Particle reversible')
            if self.get_config('chemical:species:Sediment_reversible'):
                self.num_srev  = self.specie_name2num('Sediment reversible')
            # Index optional species if present (independent toggles)
            if self.get_config('chemical:species:Particle_slowly_reversible'):
                self.num_psrev  = self.specie_name2num('Particle slowly reversible')
            if self.get_config('chemical:species:Sediment_slowly_reversible'):
                self.num_ssrev  = self.specie_name2num('Sediment slowly reversible')
            if self.get_config('chemical:species:Particle_irreversible'):
                self.num_pirrev  = self.specie_name2num('Particle irreversible')
            if self.get_config('chemical:species:Sediment_irreversible'):
                self.num_sirrev  = self.specie_name2num('Sediment irreversible')
            if self.get_config('chemical:species:Sediment_buried'):
                self.num_sburied = self.specie_name2num('Sediment buried')

            if self.get_config('chemical:species:Particle_reversible'):
                self.transfer_rates[self.num_lmm,self.num_prev] = 5.e-6
                self.transfer_rates[self.num_prev,self.num_lmm] = \
                    self.get_config('chemical:transformations:Dc')
            if self.get_config('chemical:species:Sediment_reversible'):
                self.transfer_rates[self.num_lmm,self.num_srev] = 1.e-5
                self.transfer_rates[self.num_srev,self.num_lmm] = \
                    self.get_config('chemical:transformations:Dc') * self.get_config('chemical:sediment:corr_factor')

            # Slow reversible partitioning
            if hasattr(self, 'num_psrev'):
                self.transfer_rates[self.num_prev, self.num_psrev] = 2.e-6
                self.transfer_rates[self.num_psrev, self.num_prev] = 2.e-7
            if hasattr(self, 'num_ssrev'):
                self.transfer_rates[self.num_srev, self.num_ssrev] = 2.e-6
                self.transfer_rates[self.num_ssrev, self.num_srev] = 2.e-7

            #   Reversible -> irreversible
            if hasattr(self, 'num_pirrev'):
                self.transfer_rates[self.num_prev, self.num_pirrev] = irreversible_rate
            if hasattr(self, 'num_sirrev'):
                self.transfer_rates[self.num_srev, self.num_sirrev] = irreversible_rate

            # Burial/leaking using dedicated buried-sediment species (optional for custom setup)
            if hasattr(self, 'num_sburied'):
                sed_L = self.get_config('chemical:sediment:mixing_depth')  # m
                sed_burial = self.get_config('chemical:sediment:burial_rate')  # m/y
                sed_leaking_rate = self.get_config('chemical:sediment:buried_leaking_rate')  # 1/s
                if sed_L > 0:
                    burial_rate = sed_burial / sed_L / 31556926.0  # 1/s
                    # Bury from all sediment pools present (srev, ssrev, sirrev)
                    if hasattr(self, 'num_srev'):
                        self.transfer_rates[self.num_srev, self.num_sburied] = burial_rate
                    if hasattr(self, 'num_ssrev'):
                        self.transfer_rates[self.num_ssrev, self.num_sburied] = burial_rate
                    if hasattr(self, 'num_sirrev'):
                        self.transfer_rates[self.num_sirrev, self.num_sburied] = burial_rate

                    leak_frac_to_ssrev = self.get_config('chemical:sediment:buried_leak_to_ssrev_fraction')
                    leak_frac_to_ssrev = np.clip(leak_frac_to_ssrev, 0.0, 1.0)

                    # Leak back only to srev and (if present) ssrev
                    if hasattr(self, 'num_srev'):
                        if hasattr(self, 'num_ssrev'):
                            self.transfer_rates[self.num_sburied, self.num_srev] = sed_leaking_rate * (1.0 - leak_frac_to_ssrev)
                            self.transfer_rates[self.num_sburied, self.num_ssrev] = sed_leaking_rate * leak_frac_to_ssrev
                        else:
                            self.transfer_rates[self.num_sburied, self.num_srev] = sed_leaking_rate

        elif transfer_setup=='Sandnesfj_Al':
            # Use values from Simonsen et al (2019b)
            self.num_lmmanion    = self.specie_name2num('LMManion')
            self.num_lmmcation   = self.specie_name2num('LMMcation')
            self.num_humcol      = self.specie_name2num('Humic colloid')
            self.num_polymer     = self.specie_name2num('Polymer')
            self.num_prev        = self.specie_name2num('Particle reversible')
            self.num_srev        = self.specie_name2num('Sediment reversible')

            Dc         = self.get_config('chemical:transformations:Dc')

            # Empirical factors multiplying Dc are dimensionless; literal transfer rates and Dc are in
            # s^-1.
            self.salinity_intervals = [0,1,10,20]

            # Resize transfer rates array
            self.transfer_rates = np.zeros([len(self.salinity_intervals),self.transfer_rates.shape[0],self.transfer_rates.shape[1]])

            # Salinity interval 0-1 psu
            self.transfer_rates[0,self.num_lmmcation, self.num_humcol]    = 1.2e-5
            self.transfer_rates[0,self.num_lmmcation, self.num_prev]      = 4.e-6
            self.transfer_rates[0,self.num_humcol,    self.num_lmmcation] = .3*Dc
            self.transfer_rates[0,self.num_humcol,    self.num_prev]      = 2.e-6
            self.transfer_rates[0,self.num_prev,      self.num_lmmcation] = .3*Dc
            self.transfer_rates[0,self.num_srev,      self.num_lmmcation] = .03*Dc

            # Salinity interval 1-10 psu
            self.transfer_rates[1,self.num_lmmcation, self.num_humcol]    = 1.e-5
            self.transfer_rates[1,self.num_lmmcation, self.num_prev]      = 3.e-6
            self.transfer_rates[1,self.num_lmmcation, self.num_polymer]   = 1.2e-4
            self.transfer_rates[1,self.num_humcol,    self.num_lmmcation] = 7.*Dc
            self.transfer_rates[1,self.num_humcol,    self.num_prev]      = 4.e-6
            self.transfer_rates[1,self.num_prev,      self.num_lmmcation] = .5*Dc
            self.transfer_rates[1,self.num_srev,      self.num_lmmcation] = .05*Dc
            self.transfer_rates[1,self.num_lmmanion,  self.num_polymer]   = 5.e-6
            self.transfer_rates[1,self.num_polymer,   self.num_lmmanion]  = 12.*Dc
            self.transfer_rates[1,self.num_polymer,   self.num_prev]      = 2.4e-5

            # Salinity interval 10-20 psu
            self.transfer_rates[2,self.num_lmmcation, self.num_humcol]    = 8.e-6
            self.transfer_rates[2,self.num_lmmcation, self.num_prev]      = 2.e-6
            self.transfer_rates[2,self.num_lmmcation, self.num_polymer]   = 1.4e-4
            self.transfer_rates[2,self.num_humcol,    self.num_lmmcation] = 7.*Dc
            self.transfer_rates[2,self.num_humcol,    self.num_prev]      = 6.e-6
            self.transfer_rates[2,self.num_prev,      self.num_lmmcation] = .6*Dc
            self.transfer_rates[2,self.num_srev,      self.num_lmmcation] = .06*Dc
            self.transfer_rates[2,self.num_lmmanion,  self.num_polymer]   = 5.e-6
            self.transfer_rates[2,self.num_polymer,   self.num_lmmanion]  = 12.*Dc
            self.transfer_rates[2,self.num_polymer,   self.num_prev]      = 6.e-5

            # Salinity interval >20 psu
            self.transfer_rates[3,self.num_lmmcation, self.num_humcol]    = 6.e-6
            self.transfer_rates[3,self.num_lmmcation, self.num_prev]      = 1.8e-6
            self.transfer_rates[3,self.num_lmmcation, self.num_polymer]   = 1.5e-4
            self.transfer_rates[3,self.num_humcol,    self.num_lmmcation] = 7.*Dc
            self.transfer_rates[3,self.num_humcol,    self.num_prev]      = 1.e-5
            self.transfer_rates[3,self.num_prev,      self.num_lmmcation] = .8*Dc
            self.transfer_rates[3,self.num_srev,      self.num_lmmcation] = .08*Dc
            self.transfer_rates[3,self.num_lmmanion,  self.num_polymer]   = 5.e-6
            self.transfer_rates[3,self.num_polymer,   self.num_lmmanion]  = 12.*Dc
            self.transfer_rates[3,self.num_polymer,   self.num_prev]      = 8.e-5

        else:
            logger.error('No transfer setup available')

        # Set diagonal to 0. (not possible to transform to present specie)
        if len(self.transfer_rates.shape) == 3:
            for ii in range(self.transfer_rates.shape[0]):
                np.fill_diagonal(self.transfer_rates[ii,:,:],0.)
        else:
            np.fill_diagonal(self.transfer_rates,0.)

        self._build_transition_destination_cache()

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug('nspecies: %s' % self.nspecies)
            logger.debug("Transfer rates:\n%s", self.transfer_rates)

    def _store_model_state_for_export(self):
        """Store ChemicalDrift model-level state using collision-safe dimensions.
          * ordinary transfer matrices keep the historical
            (specie_0, specie_1) dimensions for backward compatibility;
          * Sandnesfj_Al uses a dedicated salinity_interval axis, preventing
            the 4-bin salinity dimension from colliding with nspecies;
          * ntransformations always uses (specie_0, specie_1).
        """
        nspecies = int(self.nspecies)

        transfer_rates = np.asarray(self.transfer_rates)
        if transfer_rates.ndim == 2:
            expected = (nspecies, nspecies)
            if transfer_rates.shape != expected:
                raise ValueError(
                    'transfer_rates has incompatible shape for export: '
                    f'{transfer_rates.shape}; expected {expected}.')
            self.result['transfer_rates'] = (
                ('specie_0', 'specie_1'), transfer_rates)

        elif transfer_rates.ndim == 3:
            if transfer_rates.shape[-2:] != (nspecies, nspecies):
                raise ValueError(
                    '3-D transfer_rates must end with the two species axes. '
                    f'Got shape {transfer_rates.shape} for nspecies={nspecies}.')
            if not hasattr(self, 'salinity_intervals'):
                raise ValueError(
                    '3-D transfer_rates requires self.salinity_intervals for '
                    'an unambiguous model-state export.')

            salinity_intervals = np.asarray(
                self.salinity_intervals, dtype=np.float32).ravel()
            if salinity_intervals.size != transfer_rates.shape[0]:
                raise ValueError(
                    'salinity_intervals length does not match the leading '
                    'transfer_rates dimension: '
                    f'{salinity_intervals.size} != {transfer_rates.shape[0]}.')

            # A coordinate named like the dimension is interpreted by xarray
            # as the coordinate for that dimension.
            self.result['salinity_interval'] = (
                ('salinity_interval',), salinity_intervals)
            self.result['transfer_rates'] = (
                ('salinity_interval', 'specie_0', 'specie_1'),
                transfer_rates)
        else:
            raise ValueError(
                'transfer_rates must be a 2-D species matrix or a 3-D '
                'salinity-by-species matrix. '
                f'Got ndim={transfer_rates.ndim}.')

        ntransformations = np.asarray(self.ntransformations)
        expected = (nspecies, nspecies)
        if ntransformations.shape != expected:
            raise ValueError(
                'ntransformations has incompatible shape for export: '
                f'{ntransformations.shape}; expected {expected}.')
        self.result['ntransformations'] = (
            ('specie_0', 'specie_1'), ntransformations)

        self.result['nspecies'] = self.nspecies
        self.result['name_species'] = self.name_species

        # Species-index attributes are scalar model state. Keep their existing
        # names and values so downstream readers remain backward compatible.
        for var_name in sorted(k for k in vars(self) if k.startswith('num_')):
            self.result[var_name] = getattr(self, var_name)

        # Branch-aware exchange provenance. Store these as dataset attributes when
        # possible so they remain model-level metadata rather than element state.
        attrs = getattr(self.result, 'attrs', None)
        if attrs is not None:
            forcing = self._resolved_wave_forcing_names()
            migration = getattr(self, '_legacy_restart_migration_provenance', None)
            if migration is not None:
                attrs['chemical_restart_migration'] = json.dumps(
                    migration, sort_keys=True)
            attrs.update({
                'chemical_element_size_state': 'diameter_only',
                'chemical_current_stress_source': self._current_stress_source(),
                'chemical_wave_stress_source': self._wave_stress_source(),
                'chemical_wave_spectrum_family': forcing['family'],
                'chemical_wave_height_variable': forcing['height'],
                'chemical_wave_period_variable': forcing['period'],
                'chemical_wave_to_direction_variable': forcing['to_direction'],
                'chemical_wave_from_direction_variable': forcing['from_direction'],
                'chemical_exchange_branch': self._resolved_exchange_branch_config(),
                'chemical_resuspension_probability_model': self.get_config(
                    'chemical:sediment:resuspension_probability_model'),
                'chemical_cohesive_diameter_threshold_m': float(self.get_config('chemical:sediment:cohesive_diameter_threshold')),
                'chemical_resuspension_critstress_mode': self._resolved_resuspension_critstress_mode(),
                'chemical_deposition_model_cohesive': self.get_config('chemical:sediment:deposition_model_cohesive'),
                'chemical_deposition_model_noncohesive': self.get_config('chemical:sediment:deposition_model_noncohesive'),
                'chemical_gessler_sigma': float(self.get_config('chemical:sediment:gessler_sigma')),
                'chemical_deposition_shields_method': self.get_config('chemical:sediment:deposition_shields_method'),
                'chemical_cohesive_settling_threshold_source': 'Krestenitis et al. (2007), Eq. 17',
                'chemical_cohesive_settling_threshold_upstream_attribution': 'Pohlmann & Puls (1994), as attributed by Krestenitis et al. (2007)',
            })

    def _resolve_reader_dependent_requirements(self):
        """Finalize reader-dependent environmental requirements for this run.

        OpenDrift allocates the trajectory/output schema before ``prepare_run()``
        is called. Reader-dependent variables therefore have to be promoted into
        ``required_variables`` before entering ``OceanDrift.run()`` if they are
        to be stored in the trajectory NetCDF as well as used by the physics.

        Reader-dependent checks include explicit DIRECT current-bed-stress
        availability and the optional directional other-stress pair. Keeping source
        resolution here makes the pre-run and ``prepare_run()`` paths identical
        and idempotent.
        """
        self._reader_variables = set()
        for _, reader in self.env.readers.items():
            self._reader_variables.update(getattr(reader, 'variables', []))

        self._resolve_current_stress_source()
        self._resolve_other_stress_source()
        return self._sync_required_variables_from_config()

    def run(self, *args, **kwargs):
        """Finalize reader-dependent requirements before OpenDrift builds output.

        ``BaseModel.run()`` creates ``self.result`` from the then-current
        ``required_variables`` before it calls ``prepare_run()``. Resolving the
        explicitly selected DIRECT current-stress source here ensures that
        ``sea_floor_current_stress`` is loaded only for DIRECT mode.
        """
        canonical_checkpoint = bool(kwargs.pop('canonical_final_checkpoint', False))
        self._resolve_reader_dependent_requirements()
        self._validate_environment_ph_config()
        self._validate_nonnegative_environment_config()
        if self._legacy_sediment_exchange():
            export = kwargs.get('export_variables')
            if export is None:
                export = (list(self.ElementType.variables) +
                          list(self.required_variables))
            kwargs['export_variables'] = [
                name for name in export if name != 'critstress_factor'
            ]
        self._initialize_data_quality_report()
        run_status = 'FAILED'
        # Canonical stretching runs retain the exact native state through
        # both uninterrupted and restarted execution. Preserve all fields
        # at float64 in the live seed buffer before the OpenDrift activation.
        if self.get_config('drift:water_column_stretching'):
            scheduled = getattr(self, 'elements_scheduled', None)
            if scheduled is not None:
                for _name in self._CHECKPOINT_MASS_FIELDS:
                    if hasattr(scheduled, _name):
                        setattr(scheduled, _name, np.asarray(
                            getattr(scheduled, _name), dtype=np.float64).copy())
        try:
            result = super(ChemicalDrift, self).run(*args, **kwargs)
            # The in-memory OpenDrift result still carries Python dtype CLASS
            # attributes. They are internal I/O hints, not NetCDF metadata.
            # OpenDrift's native outfile writer removes these attributes and
            # supplies the needed encoding explicitly. Apply the same policy
            # to finished in-memory ChemicalDrift results, allowing standard
            # result.to_netcdf() and disk-based seed_from_file() restarts.
            if getattr(self, 'outfile', None) is None and self.result is not None:
                # Preserve unrounded final state only for canonical interim
                # checkpoints. Native trajectory and environmental variables
                # retain their native values.
                if (self.get_config('drift:water_column_stretching') and
                        kwargs.get('intermediate_simulation', False) and
                        canonical_checkpoint):
                    # Save the random-number state at the active-only restart
                    # boundary so stochastic draws can continue from this
                    # canonical interim checkpoint.
                    self._append_numpy_random_checkpoint(self.result)
                    # Native trajectory output retains deactivated rows, while
                    # the canonical high-precision state is defined only for
                    # live particles. Keep every native trajectory row intact.
                    age_terminal = np.asarray(self.result['age_seconds'].isel(time=-1).values)
                    status_terminal = np.asarray(self.result['status'].isel(time=-1).values)
                    active = np.isfinite(age_terminal) & (age_terminal >= 0) & (status_terminal == 0)
                    if np.any(active):
                        # Preserve all native trajectory records, but use only
                        # the exact surviving Lagrangian state for activation.
                        # An entirely-active *current* generation may still
                        # carry stranded mass from preceding generations.
                        live_ds = (self.result if np.all(active) else
                                   self.result.isel(trajectory=np.flatnonzero(active)).copy(deep=True))
                        live_ids = np.asarray(self.elements.ID, dtype=np.int64)
                        if not np.array_equal(np.asarray(live_ds.trajectory.values,
                                                         dtype=np.int64), live_ids):
                            raise ValueError('Canonical live-state identity mismatch')
                        core_fields = ('mass', 'mass_degraded', 'mass_volatilized')
                        live_initial = sum(float(np.sum(
                            np.asarray(getattr(self.elements, key), dtype=np.float64)))
                            for key in core_fields)
                        inert = self._get_stranded_restart_state()
                        inert_mass = sum(float(inert['fields'][key]) for key in core_fields)
                        original_initial = self._checkpoint_initial_mass_ug
                        if (original_initial is None or not np.isfinite(original_initial)
                                or abs(live_initial + inert_mass - original_initial) > 1e-5):
                            raise ValueError('Canonical combined inventory violates original baseline')
                        self._append_exact_restart_position_sidecars(live_ds)
                        try:
                            # The canonical *active* sidecar's baseline excludes
                            # inert particles. The independent stranded sidecar
                            # and full result ledger retain ORIGINAL baseline.
                            self._checkpoint_initial_mass_ug = live_initial
                            self._append_exact_restart_mass_sidecars(live_ds)
                        finally:
                            self._checkpoint_initial_mass_ug = original_initial
                        if live_ds is not self.result:
                            for field in live_ds.data_vars:
                                if field.startswith('checkpoint_exact_'):
                                    self.result[field] = live_ds[field]
                            self.result.attrs.update({
                                key: value for key, value in live_ds.attrs.items()
                                if key.startswith('checkpoint_mass_')})
                            self.result.attrs['checkpoint_exact_active_only'] = 1
                    else:
                        # A fully stranded run has no state to reactivate; the
                        # canonical inert sidecar is written separately below.
                        self.result.attrs['checkpoint_exact_all_inactive'] = 1
                if self.get_config('drift:water_column_stretching'):
                    self._append_exact_mass_ledger(self.result)
                    self._append_stranded_restart_sidecar(self.result)
                self._prepare_result_for_netcdf_serialization(self.result)
            run_status = 'COMPLETED'
            return result
        finally:
            try:
                self._finalize_data_quality_report(status=run_status)
            except Exception as exc:
                # Reporting must never hide the model's primary result/error.
                logger.warning('Could not finalize environment data-quality report: %s', exc)

    def _qualify_final_checkpoint_geometry(self):
        """Qualify only final-position geometry; retain earlier nongeometry samples."""
        n = int(self.num_elements_active())
        if n == 0:
            return
        names = ('sea_floor_depth_below_sea_level', 'sea_surface_height')
        mgr = self.env
        lon, lat, z, ids = (np.asarray(getattr(self.elements, k))
                            for k in ('lon', 'lat', 'z', 'ID'))
        if any(a.shape != (n,) for a in (lon, lat, z, ids)):
            raise RuntimeError('Final buffer geometry: particle dimensions invalid')
        if not all(np.all(np.isfinite(a)) for a in (lon, lat, z)):
            raise ValueError('Final buffer geometry: nonfinite particle coordinate')
        for name in names:
            if not hasattr(self.environment, name) or not mgr.priority_list.get(name):
                raise RuntimeError('Final buffer geometry: missing source for ' + name)
        fields = list(names) + [k for k in ('wetdry_state', 'land_binary_mask')
                                if hasattr(self.environment, k) and mgr.priority_list.get(k)]
        attrs = ('last_environment_provenance', 'last_environment_profile_provenance',
                 'last_environment_provenance_sources', 'last_environment_source_available', 'last_environment_invalid')
        prior = {a: dict(getattr(mgr, a, {})) for a in attrs}
        prior_time = mgr.last_environment_provenance_time
        try:
            values, _, missing = mgr.get_environment(fields, self.time, lon=lon, lat=lat,
                                                      z=z, element_ID=ids)
            sampled = {a: dict(getattr(mgr, a, {})) for a in attrs}
        finally:
            for a, v in prior.items():
                setattr(mgr, a, v)
            mgr.last_environment_provenance_time = prior_time
        accepted = {}
        local_missing = np.zeros(n, dtype=bool)
        for name in fields:
            v = np.ma.asarray(values[name], dtype=float).filled(np.nan)
            c = np.asarray(sampled[attrs[0]].get(name, ()), dtype=np.uint8)
            if v.shape != (n,) or c.shape != (n,) or np.shape(getattr(self.environment, name)) != (n,):
                raise RuntimeError('Final buffer geometry: invalid source shape ' + name)
            if name in names:
                local_missing |= ~np.isfinite(v) | ~np.isin(
                    c, (mgr.PROVENANCE_READER, mgr.PROVENANCE_CONSTANT))
            accepted[name] = v
        for name, v in accepted.items():
            getattr(self.environment, name)[:] = v
            for a in (attrs[0], attrs[2], attrs[3]):
                if name in sampled[a]:
                    prior[a][name] = sampled[a][name]
        # A single manager timestamp cannot describe mixed-time fields. Do not
        # label earlier retained fields as final-time observations.
        if prior_time != self.time:
            mgr.last_environment_provenance_time = None
        drysed = self._confirmed_dry_sediment_mask(cached=True) & (self.elements.status == 0)
        h, eta = (accepted[k] for k in names)
        states, _, geometry_verified = self._temporary_dry_coastline_states(
            lon, lat, z, ids, cached=True, return_geometry=True)
        sediment_codes = [getattr(self, k) for k in ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
                          if hasattr(self, k)]
        active_sediment = np.isin(self.elements.specie, sediment_codes) & (self.elements.status == 0)
        unknown = active_sediment & ~local_missing & (states < 0)
        if np.any(unknown & ~geometry_verified):
            raise ValueError('Unknown wet/dry geometry for sediment anchoring')
        # Verified h/eta with UNKNOWN wet/dry is a local unavailable state,
        # not a reason to discard the other trajectories.
        local_missing |= unknown
        invalid = (~local_missing & ((h + eta <= 0.) | (states == 0)) & ~drysed)
        result = getattr(self, 'result', None)
        if (result is not None and np.any(local_missing | invalid) and
                np.datetime64(self.time) not in result.time.values and
                (np.any((self.elements.status == 0) & ~(local_missing | invalid)) or
                 self.num_elements_scheduled() != 0)):
            raise RuntimeError('Final terminal event lacks a native output slot in an incomplete interval')
        if np.any(local_missing):
            kept = self._deactivate_particle_local(local_missing, reason='missing_data', event_time=self.time)
            invalid = invalid[kept]
        if np.any(invalid):
            self._deactivate_particle_local(invalid, reason='invalid_geometry', event_time=self.time)

    def release_elements(self):
        """Account for newly released chemical inventory before any processes."""
        if not self.get_config('drift:water_column_stretching'):
            return super().release_elements()
        before = self.num_elements_active()
        super().release_elements()
        after = self.num_elements_active()
        if after == before:
            return
        prior = getattr(self, '_checkpoint_initial_mass_ug', None)
        # The authenticated checkpoint inventory already includes the initial
        # restored particles. Later releases are new inventory, not a restart.
        if prior is not None and self.steps_calculation == 0:
            return
        # The native release appends the activated elements in scheduled order.
        # Count their original inventory, never the evolving ledger residual.
        released = sum(float(np.sum(np.broadcast_to(
            np.asarray(getattr(self.elements, name), dtype=np.float64),
            (after,))[before:], dtype=np.float64))
            for name in ('mass', 'mass_degraded', 'mass_volatilized'))
        self._checkpoint_initial_mass_ug = (
            (0.0 if prior is None else prior) + released)

    def state_to_buffer(self, final=False, retire=False):
        """Keep saved sediment state co-located with the instantaneous seabed.

        OpenDrift normally serializes the present frame before ChemicalDrift's
        chemical update. In a deepening tidal column, the last-update bed
        position is stale at that boundary. Use the existing strictly sourced
        ChemicalDrift bed anchoring immediately before serialization, without
        changing any particle lon/lat, chemistry, mass, RNG or reader values.
        This is opt-in: the original non-stretching execution remains untouched.
        Missing local geometry is marked before anchoring; structural errors raise.
        """
        if (self.get_config('drift:water_column_stretching') and
                self.num_elements_active() > 0 and
                getattr(self, 'environment', None) is not None):
            if final:
                self._qualify_final_checkpoint_geometry()
            else:
                # Native buffering records terminal status before removal.
                # Do not remove particles here: previous-state arrays still
                # belong to the preceding update.
                sediment_codes = [getattr(self, key) for key in
                                  ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
                                  if hasattr(self, key)]
                missing, invalid = self._water_column_geometry_rejections(
                    np.isin(self.elements.specie, sediment_codes))
                if np.any(missing):
                    self.deactivate_elements(missing, reason='missing_data')
                if np.any(invalid):
                    self.deactivate_elements(invalid, reason='invalid_geometry')
            self._anchor_sediment_to_instantaneous_bed(defer_removal=not final)
        # Capture the live, *unrounded* mass budget at the same pre-update
        # instant as the trajectory frame.  It is NOT reconstructed from
        # float32 trajectory output.
        if self.get_config('drift:water_column_stretching'):
            mass_names = ('mass', 'mass_degraded', 'mass_volatilized')
            expected = getattr(self, '_exact_mass_restart_expected', None)
            if self.num_elements_active() and expected is not None:
                # OpenDrift intentionally renumbers active elements from zero.
                # Verify their *ordered physical state*, never legacy IDs.
                nactive = self.num_elements_active()
                native = np.asarray(self.elements.ID, dtype=np.int64)
                if (native.shape != (nactive,) or
                        len(np.unique(native)) != nactive or
                        any(np.asarray(getattr(self.elements, k)).dtype != np.float64 or
                            not np.array_equal(np.asarray(getattr(self.elements, k),
                                                          dtype=np.float64), v)
                            for k, v in expected['fields'].items())):
                    raise RuntimeError('Canonical active mass state changed at activation')
                self._exact_mass_restart_expected = None

            # Particle-local deactivation is not a chemical sink. Include
            # every inert category in the existing exact mass inventory.
            pools = []
            if self.num_elements_active():
                pools.append((self.elements, None))
            deactivated = getattr(self, 'elements_deactivated', None)
            categories = tuple(getattr(self, 'status_categories', ()))
            if deactivated is not None and len(deactivated):
                valid = np.isin(np.asarray(deactivated.status, dtype=np.int64),
                    [categories.index(k) for k in self._INERT_PARTICLE_REASONS
                     if k in categories])
                if np.any(valid):
                    pools.append((deactivated, valid))
            totals = [0.0, 0.0, 0.0]
            carried = getattr(self, '_checkpoint_carried_stranded', None)
            if carried is not None:
                # One inert aggregate from earlier checkpoints.  New stranded
                # elements (if any) are counted below, exactly once.
                for i, name in enumerate(mass_names):
                    totals[i] += float(carried['fields'][name])
            for pool, mask in pools:
                if not all(hasattr(pool, name) for name in mass_names):
                    raise RuntimeError('Missing active or inactive chemical mass state')
                for i, name in enumerate(mass_names):
                    vals = np.asarray(getattr(pool, name), dtype=np.float64)
                    if mask is not None:
                        vals = vals[mask]
                    if not np.all(np.isfinite(vals)):
                        raise ValueError('Nonfinite active/inactive chemical mass ledger')
                    totals[i] += float(np.sum(vals, dtype=np.float64))
            prior = getattr(self, '_checkpoint_initial_mass_ug', None)
            if prior is None:
                prior = float(sum(totals))
                self._checkpoint_initial_mass_ug = prior
            row = (prior, *totals, float(sum(totals) - prior))
            if not hasattr(self, '_exact_mass_ledger_rows'):
                self._exact_mass_ledger_rows = []
                self._exact_mass_ledger_times = []
            # On an early stop OpenDrift may buffer a failed source time, then
            # repeat that same output time during final cleanup. Do not append
            # a duplicate exact-mass frame for the same physical output time.
            # The last-buffered values are authoritative for that timestamp.
            stamp = self.time
            if self._exact_mass_ledger_times and self._exact_mass_ledger_times[-1] == stamp:
                self._exact_mass_ledger_rows[-1] = row
            else:
                self._exact_mass_ledger_times.append(stamp)
                self._exact_mass_ledger_rows.append(row)
        return super().state_to_buffer(final=final, retire=retire)

    _CHECKPOINT_MASS_FIELDS = (
        'mass', 'mass_degraded', 'mass_degraded_water',
        'mass_degraded_sediment', 'mass_volatilized',
        'mass_photodegraded', 'mass_biodegraded',
        'mass_biodegraded_water', 'mass_biodegraded_sediment',
        'mass_hydrolyzed', 'mass_hydrolyzed_water',
        'mass_hydrolyzed_sediment')

    @staticmethod
    def _mass_restart_digest(identifiers, fields, initial):
        import hashlib
        h = hashlib.sha256()
        h.update(b'ChemicalDrift.mass_checkpoint.v1\x00')
        h.update(np.asarray(identifiers, dtype='<i8').tobytes())
        for key in sorted(fields):
            h.update(key.encode('ascii') + b'\x00')
            h.update(np.asarray(fields[key], dtype='<f8').tobytes())
        h.update(np.asarray([initial], dtype='<f8').tobytes())
        return h.hexdigest()

    def _append_exact_mass_ledger(self, dataset):
        rows = getattr(self, '_exact_mass_ledger_rows', None)
        if rows is None:
            raise RuntimeError('Missing live exact mass ledger before output')
        times = getattr(self, '_exact_mass_ledger_times', None)
        if times is None or len(times) != len(rows):
            raise RuntimeError('Exact mass ledger rows/timestamps differ')
        # The live ledger records every calculation step. Attach only exact
        # snapshots for the actual native output times (including early stops).
        stamps = np.asarray(times, dtype='datetime64[ns]')
        output = np.asarray(dataset.time.values)
        if (stamps.ndim != 1 or output.ndim != 1 or not output.size or
                not np.issubdtype(output.dtype, np.datetime64) or
                np.any(np.isnat(stamps)) or np.any(np.isnat(output))):
            raise RuntimeError('Invalid exact mass ledger/output timestamps')
        if len(stamps) > 1 and not (np.all(stamps[1:] > stamps[:-1]) or
                                    np.all(stamps[1:] < stamps[:-1])):
            raise RuntimeError('Duplicate or unordered exact mass ledger timestamps')
        positions = {stamp: i for i, stamp in enumerate(stamps)}
        indices = np.asarray([positions.get(stamp, -1) for stamp in
                              output.astype('datetime64[ns]')], dtype=np.int64)
        if np.any(indices < 0):
            raise RuntimeError('Missing exact mass ledger snapshot for output time')
        if np.any(np.diff(indices) <= 0):
            raise RuntimeError('Duplicate or unordered exact mass ledger output times')
        a = np.asarray(rows, dtype=np.float64)
        if a.shape != (len(stamps), 5):
            raise RuntimeError('Invalid exact mass ledger row shape')
        a = a[indices]
        names = ('initial', 'remaining', 'degraded', 'volatilized', 'residual')
        for i, name in enumerate(names):
            key = 'mass_ledger_exact_' + name + '_ug'
            dataset[key] = (('time',), a[:, i].copy())
            dataset[key].attrs.update({'units': 'ug',
                'role': 'unrounded model mass-conservation evidence',
                'precision': 'float64'})

    _STRANDED_RESTART_FIELDS = ('mass', 'mass_degraded', 'mass_volatilized')
    # Inactive particles retain their remaining mass and cumulative sinks.
    # Chemical retirement is terminal, not a further mass transfer.
    _INERT_PARTICLE_REASONS = frozenset((
        'stranded', 'missing_data', 'outside', 'invalid_geometry',
        'seafloor', 'seeded_on_land', 'retired', 'deactivated', 'removed'))


    @staticmethod
    def _numpy_random_digest(raw, pos, has_gauss, cached_gaussian):
        """Authenticate the exact MT19937 continuation state (not a seed)."""
        import hashlib
        h = hashlib.sha256(b'ChemicalDrift.numpy_global_rng.checkpoint.v1\x00')
        h.update(raw)
        h.update(np.asarray([pos, has_gauss], dtype='<i8').tobytes())
        h.update(np.asarray([cached_gaussian], dtype='<f8').tobytes())
        return h.hexdigest()

    def _append_numpy_random_checkpoint(self, ds):
        """Write the global NumPy RandomState only for a canonical checkpoint.

        Single-model, single-process continuity contract; no changes to the
        chemical random mechanism or element identity.  Does not certify other
        independent random generators used by optional physics libraries.
        """
        algorithm, words, pos, has_gauss, cached = np.random.get_state()
        words = np.asarray(words, dtype='<u4')
        if algorithm != 'MT19937' or words.shape != (624,):
            raise RuntimeError('Unsupported native NumPy RNG checkpoint state')
        raw = words.tobytes()
        ds.attrs['checkpoint_rng_schema_version'] = 1
        ds.attrs['checkpoint_rng_mt19937_u32_hex'] = raw.hex()
        ds.attrs['checkpoint_rng_mt19937_pos'] = int(pos)
        ds.attrs['checkpoint_rng_has_gauss'] = int(has_gauss)
        ds.attrs['checkpoint_rng_cached_gaussian'] = float(cached)
        ds.attrs['checkpoint_rng_sha256'] = self._numpy_random_digest(
            raw, int(pos), int(has_gauss), float(cached))
        ds.attrs['checkpoint_rng_role'] = (
            'canonical terminal checkpoint NumPy global RNG state;'
            ' see inactive checkpoint sidecar for original inactive IDs')

    def _read_numpy_random_checkpoint(self, ds, trajectory_time_index):
        """Validate a complete canonical terminal RNG sidecar, or return None."""
        attrs = ds.attrs
        names = ('checkpoint_rng_schema_version', 'checkpoint_rng_mt19937_u32_hex',
                 'checkpoint_rng_mt19937_pos', 'checkpoint_rng_has_gauss',
                 'checkpoint_rng_cached_gaussian', 'checkpoint_rng_sha256')
        if not any(name.startswith('checkpoint_rng_') for name in attrs):
            # Older checkpoints remain readable, but cannot prove exact
            # stochastic restart equivalence without an external state receipt.
            return None
        if not all(name in attrs for name in names):
            raise ValueError('Incomplete NumPy RNG restart sidecar')
        if int(attrs['checkpoint_rng_schema_version']) != 1:
            raise ValueError('Unrecognized NumPy RNG restart sidecar schema')
        ntime = int(ds.sizes.get('time', 0))
        tindex = int(trajectory_time_index)
        if tindex < 0:
            tindex += ntime
        if tindex != ntime - 1 or ntime < 2:
            raise ValueError('NumPy RNG sidecar is terminal-checkpoint only')
        raw = bytes.fromhex(str(attrs['checkpoint_rng_mt19937_u32_hex']))
        if len(raw) != 2496:
            raise ValueError('Incorrect NumPy MT19937 state length')
        pos = int(attrs['checkpoint_rng_mt19937_pos'])
        has_gauss = int(attrs['checkpoint_rng_has_gauss'])
        cached = float(attrs['checkpoint_rng_cached_gaussian'])
        if pos < 0 or pos > 624 or has_gauss not in (0, 1) or not np.isfinite(cached):
            raise ValueError('Invalid NumPy RNG state metadata')
        expected = self._numpy_random_digest(raw, pos, has_gauss, cached)
        import hmac
        if not hmac.compare_digest(str(attrs['checkpoint_rng_sha256']), expected):
            raise ValueError('NumPy RNG checkpoint integrity mismatch')
        return ('MT19937', np.frombuffer(raw, dtype='<u4').astype(np.uint32, copy=True),
                pos, has_gauss, cached)

    def _get_stranded_restart_state(self):
        """Return one inert inventory, retaining each inactive ID/status/sink."""
        data = {name: np.float64(0) for name in self._STRANDED_RESTART_FIELDS}
        carried = getattr(self, '_checkpoint_carried_stranded', None)
        records = list(carried.get('records', [])) if carried is not None else []
        if carried is not None:
            for name in data:
                data[name] += np.float64(carried['fields'][name])
        deactivated = getattr(self, 'elements_deactivated', None)
        categories = tuple(getattr(self, 'status_categories', ()))
        generation = int(getattr(self, '_checkpoint_inactive_generation', 0))
        if deactivated is not None and len(deactivated):
            status = np.asarray(deactivated.status, dtype=np.int64)
            inactive = np.isin(status, [categories.index(k) for k in
                self._INERT_PARTICLE_REASONS if k in categories])
            for name in data:
                values = np.asarray(getattr(deactivated, name), dtype=np.float64)
                data[name] += np.sum(values[inactive], dtype=np.float64)
            # Each record preserves its original ID/status/species/mass/sinks.
            # Standard trajectory output already contains the same status, and
            # this annotation survives active-only canonical restarts.
            needed = [name for name in self._CHECKPOINT_MASS_FIELDS
                      if name in deactivated.variables]
            for i in np.flatnonzero(inactive):
                records.append({
                    'generation': generation,
                    'id': int(np.asarray(deactivated.ID)[i]),
                    'reason': categories[int(status[i])],
                    'specie': int(np.asarray(deactivated.specie)[i]),
                    'fields': {k: float(np.asarray(getattr(deactivated, k),
                                      dtype=np.float64)[i]).hex() for k in needed}})
        if any(not np.isfinite(value) or value < 0 for value in data.values()):
            raise ValueError('Invalid aggregated inactive chemical inventory')
        return {'fields': data, 'records': records}

    @staticmethod
    def _inactive_restart_digest(fields, initial, records_json):
        import hashlib
        h = hashlib.sha256(b'ChemicalDrift.inactive_checkpoint.current\x00')
        for name in ('mass', 'mass_degraded', 'mass_volatilized'):
            h.update(name.encode('ascii') + b'\x00')
            h.update(np.asarray([fields[name]], dtype='<f8').tobytes())
        h.update(np.asarray([initial], dtype='<f8').tobytes())
        h.update(records_json.encode('utf-8'))
        return h.hexdigest()

    def _append_stranded_restart_sidecar(self, dataset):
        """Write the sole current inactive-inventory checkpoint representation."""
        state = self._get_stranded_restart_state()
        aggregate, records = state['fields'], state['records']
        initial = float(self._checkpoint_initial_mass_ug)
        if not np.isfinite(initial) or initial < 0:
            raise ValueError('Invalid initial inventory in inactive checkpoint')
        payload = json.dumps(records, sort_keys=True, separators=(',', ':'))
        for name, value in aggregate.items():
            dataset['checkpoint_stranded_aggregate_' + name + '_ug'] = (
                (), np.float64(value))
        dataset.attrs['checkpoint_stranded_schema_version'] = 3
        dataset.attrs['checkpoint_stranded_records_json'] = payload
        dataset.attrs['checkpoint_stranded_initial_mass_ug'] = initial
        dataset.attrs['checkpoint_stranded_sha256'] = self._inactive_restart_digest(
            aggregate, initial, payload)
        dataset.attrs['checkpoint_stranded_role'] = (
            'inert chemical inventory with original IDs, statuses and sinks')

    def _read_stranded_restart_sidecar(self, dataset, trajectory_time_index):
        """Read the inactive-state inventory, or recognize older output without a sidecar."""
        attrs = dataset.attrs
        has_sidecar = ('checkpoint_stranded_schema_version' in attrs or
                       any(n.startswith('checkpoint_stranded_')
                           for n in dataset.variables))
        if not has_sidecar:
            # Older ChemicalDrift output has no exact checkpoint sidecars. A current
            # canonical output missing this mandatory payload is incomplete.
            if ('checkpoint_mass_schema_version' in attrs or
                    'checkpoint_exact_lon64' in dataset or
                    'chemical_element_size_state' in attrs):
                raise ValueError('Current checkpoint missing inactive inventory sidecar')
            if (not all(name in dataset for name in ('name_species','nspecies')) or
                    'config_chemical:transfer_setup' not in attrs):
                raise ValueError('Unrecognized ChemicalDrift output without checkpoint sidecars')
            return None
        nt = int(dataset.sizes['time'])
        idx = trajectory_time_index if trajectory_time_index >= 0 else nt + trajectory_time_index
        if idx != nt - 1:
            raise ValueError('Inactive inventory sidecar applies to terminal output only')
        if int(attrs.get('checkpoint_stranded_schema_version', -1)) != 3:
            raise ValueError('Unsupported inactive inventory schema version; expected version 3')
        initial = float(attrs['checkpoint_stranded_initial_mass_ug'])
        if not np.isfinite(initial) or initial < 0:
            raise ValueError('Invalid inactive inventory initial mass')
        fields = {}
        for name in self._STRANDED_RESTART_FIELDS:
            key = 'checkpoint_stranded_aggregate_' + name + '_ug'
            if key not in dataset or dataset[key].dtype != np.dtype('float64'):
                raise ValueError('Incomplete inactive inventory aggregate: ' + key)
            item = np.asarray(dataset[key].values)
            if item.shape != () or not np.isfinite(item.item()) or item.item() < 0:
                raise ValueError('Invalid inactive aggregate value: ' + key)
            fields[name] = np.float64(item.item())
        payload = attrs.get('checkpoint_stranded_records_json')
        if not isinstance(payload, str):
            raise ValueError('Missing inactive checkpoint identity/status')
        records = json.loads(payload)
        if not isinstance(records, list):
            raise ValueError('Invalid inactive checkpoint identity/status')
        identities = set()
        recorded = {name: np.float64(0) for name in self._STRANDED_RESTART_FIELDS}
        for record in records:
            if (not isinstance(record, dict) or
                    record.get('reason') not in self._INERT_PARTICLE_REASONS or
                    not isinstance(record.get('generation'), int) or
                    not isinstance(record.get('id'), int) or
                    not isinstance(record.get('specie'), int) or
                    record['generation'] < 0 or record['id'] < 0 or
                    not isinstance(record.get('fields'), dict)):
                raise ValueError('Invalid inactive record identity/status')
            identity = (record['generation'], record['id'])
            if identity in identities:
                raise ValueError('Duplicate inactive checkpoint particle ID')
            identities.add(identity)
            for key, encoded in record['fields'].items():
                if key not in self._CHECKPOINT_MASS_FIELDS or not isinstance(encoded, str):
                    raise ValueError('Invalid inactive chemical mass field')
                value = float.fromhex(encoded)
                if not np.isfinite(value) or value < 0:
                    raise ValueError('Invalid inactive mass/sink value')
                if key in recorded:
                    recorded[key] += np.float64(value)
            if not all(k in record['fields'] for k in self._STRANDED_RESTART_FIELDS):
                raise ValueError('Incomplete inactive chemical mass record')
        if any(abs(recorded[k] - fields[k]) > 1e-6 for k in recorded):
            raise ValueError('Inactive records disagree with mass aggregate')
        if self._inactive_restart_digest(fields, initial, payload) != attrs.get(
                'checkpoint_stranded_sha256'):
            raise ValueError('Inactive restart SHA-256 integrity mismatch')
        ledger_fields = ('mass_ledger_exact_remaining_ug',
                         'mass_ledger_exact_degraded_ug',
                         'mass_ledger_exact_volatilized_ug')
        if not all(k in dataset for k in ledger_fields):
            raise ValueError('Inactive checkpoint incomplete exact mass ledger')
        expected = sum(float(dataset[k].isel(time=idx).values)
                       for k in ledger_fields)
        if not np.isfinite(expected) or abs(expected - initial) > 1e-5:
            raise ValueError('Inactive checkpoint and exact ledger disagree')
        return {'fields': fields, 'initial': initial, 'records': records}

    def _append_exact_restart_mass_sidecars(self, dataset):
        """Attach ordered terminal particle mass arrays and integrity metadata in place.

        Mass fields are stored as float64 micrograms, with particle IDs, the
        initial mass baseline and a digest. Reject inconsistent mass balance.
        """
        # Attach a versioned terminal-only canonical restart payload.
        trajectory = np.asarray(dataset.trajectory.values, dtype=np.int64)
        identifiers = np.asarray(self.elements.ID, dtype=np.int64)
        if not np.array_equal(trajectory, identifiers):
            raise ValueError('Mass checkpoint identifiers not ordered/complete')
        fields = {}
        active_fields = [n for n in self._CHECKPOINT_MASS_FIELDS
                         if n in self.elements.variables]
        if not all(n in active_fields for n in ('mass', 'mass_degraded',
                                               'mass_volatilized')):
            raise ValueError('Checkpoint missing required mass fields')
        for name in active_fields:
            raw = np.asarray(getattr(self.elements, name))
            if raw.shape != trajectory.shape or not np.all(np.isfinite(raw)):
                raise ValueError('Invalid canonical mass array: '+name)
            fields[name] = np.asarray(raw, dtype=np.float64).copy()
        initial = getattr(self, '_checkpoint_initial_mass_ug', None)
        if initial is None or not np.isfinite(initial):
            raise ValueError('Original mass baseline not recorded')
        budget = sum(float(np.sum(fields[n], dtype=np.float64))
                     for n in ('mass', 'mass_degraded', 'mass_volatilized'))
        if abs(budget - initial) > 1e-5:
            raise ValueError('Unrounded canonical mass balance exceeds limit')
        for name, a in fields.items():
            sidecar = 'checkpoint_exact_' + name + '64'
            dataset[sidecar] = (('trajectory',), a)
            dataset[sidecar].attrs.update({'units': 'ug',
                'role': 'canonical restart-only exact chemical particle state',
                'precision': 'float64'})
        dataset['checkpoint_exact_mass_ID64'] = (('trajectory',), identifiers)
        dataset.attrs['checkpoint_mass_schema_version'] = 1
        dataset.attrs['checkpoint_mass_fields_json'] = json.dumps(active_fields)
        dataset.attrs['checkpoint_mass_initial_ug'] = float(initial)
        dataset.attrs['checkpoint_mass_sha256'] = self._mass_restart_digest(
            identifiers, fields, float(initial))

    def _read_exact_restart_mass_state(self, dataset, trajectory_time_index):
        # Authenticate saved exact values; reject partial or altered payloads.
        has_version = 'checkpoint_mass_schema_version' in dataset.attrs
        has_any = any(n.startswith('checkpoint_exact_mass') for n in dataset.variables)
        canonical_coords = 'checkpoint_exact_lon64' in dataset.variables
        if not (has_version or has_any):
            if canonical_coords:
                raise ValueError('Canonical checkpoint missing exact mass payload')
            return None
        if not has_version:
            raise ValueError('Incomplete exact mass checkpoint metadata')
        if int(dataset.attrs['checkpoint_mass_schema_version']) != 1:
            raise ValueError('Unsupported exact mass checkpoint version')
        tcount = int(dataset.sizes['time'])
        tindex = trajectory_time_index if trajectory_time_index >= 0 else tcount + trajectory_time_index
        if tindex != tcount - 1:
            raise ValueError('Exact mass checkpoint is valid at terminal time only')
        names = json.loads(dataset.attrs['checkpoint_mass_fields_json'])
        if (not isinstance(names, list) or len(names) != len(set(names)) or
                not set(('mass','mass_degraded','mass_volatilized')).issubset(names) or
                not set(names).issubset(self._CHECKPOINT_MASS_FIELDS)):
            raise ValueError('Invalid mass checkpoint field schema')
        identifiers = np.asarray(dataset.trajectory.values, dtype=np.int64)
        saved_ids = np.asarray(dataset['checkpoint_exact_mass_ID64'].values, dtype=np.int64)
        if not np.array_equal(identifiers, saved_ids):
            raise ValueError('Mass checkpoint particle identifiers do not match')
        fields = {}
        for name in names:
            key = 'checkpoint_exact_' + name + '64'
            if key not in dataset:
                raise ValueError('Incomplete mass checkpoint: '+name)
            data = dataset[key]
            if data.dtype != np.dtype('float64'):
                raise ValueError('Mass checkpoint not stored as float64: '+name)
            vals = np.asarray(data.values, dtype=np.float64)
            if vals.shape != identifiers.shape or not np.all(np.isfinite(vals)):
                raise ValueError('Invalid exact mass checkpoint: '+name)
            fields[name] = vals.copy()
        initial = float(dataset.attrs['checkpoint_mass_initial_ug'])
        if not np.isfinite(initial):
            raise ValueError('Missing original inventory')
        digest = self._mass_restart_digest(identifiers, fields, initial)
        if digest != dataset.attrs['checkpoint_mass_sha256']:
            raise ValueError('Mass checkpoint digest mismatch')
        age = np.asarray(dataset['age_seconds'].isel(time=tindex).values)
        status = np.asarray(dataset['status'].isel(time=tindex).values)
        active = np.isfinite(age) & (age >= 0) & (status == 0)
        if np.sum(active) != identifiers.size:
            raise ValueError('Canonical mass checkpoint is not complete active set')
        budget = sum(float(np.sum(fields[n], dtype=np.float64))
                     for n in ('mass','mass_degraded','mass_volatilized'))
        if abs(budget-initial) > 1e-5:
            raise ValueError('Mass checkpoint violates original inventory budget')
        return {'identifiers': identifiers, 'fields': fields, 'initial': initial}

    def _append_exact_restart_position_sidecars(self, dataset):
        """Copy physical final-state 64-bit positions into checkpoint metadata."""
        trajectory = np.asarray(dataset.trajectory.values, dtype=np.int64)
        active_ids = np.asarray(self.elements.ID, dtype=np.int64)
        if (trajectory.size != active_ids.size or
                not np.array_equal(trajectory, active_ids)):
            raise RuntimeError('Exact restart sidecar requires full ordered active state')
        lon = np.asarray(self.elements.lon, dtype=np.float64).copy()
        lat = np.asarray(self.elements.lat, dtype=np.float64).copy()
        if lon.shape != trajectory.shape or lat.shape != trajectory.shape:
            raise ValueError('Exact restart coordinate size mismatch')
        if np.any(~np.isfinite(lon)) or np.any(~np.isfinite(lat)):
            raise ValueError('Exact restart coordinates must be finite')
        dataset['checkpoint_exact_lon64'] = (('trajectory',), lon)
        dataset['checkpoint_exact_lat64'] = (('trajectory',), lat)
        dataset['checkpoint_exact_lon64'].attrs['role'] = 'restart-only physical model position'
        dataset['checkpoint_exact_lat64'].attrs['role'] = 'restart-only physical model position'

    @staticmethod
    def _prepare_result_for_netcdf_serialization(dataset):
        """Convert internal dtype hints to NetCDF encoding, not attributes.

        Match the existing OpenDrift io_netcdf.write_buffer convention at the
        *completed-result boundary* only. Preserve data, dimensions, masks,
        other metadata, coordinates and all process-specific mass ledgers.
        This must never run in the middle of OpenDrift's output buffer cycle.
        """
        for name in dataset.variables:
            variable = dataset[name]
            if 'dtype' not in variable.attrs:
                continue
            dtype = np.dtype(variable.attrs['dtype'])
            if name == 'trajectory':
                variable.encoding.setdefault('dtype', dtype)
                variable.encoding.setdefault('_FillValue', None)
            elif name == 'time':
                variable.encoding.setdefault('dtype', dtype)
                variable.encoding.setdefault('units',
                    'seconds since 1970-01-01 00:00:00')
                variable.encoding.setdefault('_FillValue', None)
            elif np.issubdtype(dtype, np.integer):
                variable.encoding.setdefault('dtype', dtype)
                variable.encoding.setdefault('_FillValue', np.iinfo(dtype).max)
            # Float metadata hints are only in-memory buffer instructions;
            # the actual float32 data and untouched variable encoding govern
            # file storage in exactly the way the standard writer does.
            variable.attrs.pop('dtype')
        return dataset

    @staticmethod
    def _classify_doc_spm_reader(reader, variable):
        """Return (2D|3D|UNKNOWN, provenance) for the actual variable, not grid.

        CF NetCDF readers may retain a global z coordinate when their requested
        DOC/SPM variable is 2D. A dataset variable's dimensions take precedence
        over generic reader.z metadata. Unknown native formats fail closed.
        """
        dataset = getattr(reader, 'Dataset', None)
        mapping = getattr(reader, 'variable_mapping', None)
        if dataset is not None:
            native = mapping.get(variable) if isinstance(mapping, dict) else variable
            if native is None or native not in dataset.variables:
                return 'UNKNOWN', f'cannot resolve {variable} data variable in reader dataset'
            data = dataset[native]
            dims = tuple(data.dims)
            dimensions = getattr(reader, 'dimensions', {}) or {}
            vertdims = set()
            axis_z = dimensions.get('z')
            if isinstance(axis_z, str):
                vertdims.add(axis_z)
            for key in ('z', 'depth', 'lev', 'level', 'sigma', 's_rho', 's_w'):
                if key in dataset.variables and len(dataset[key].dims) == 1:
                    axis = dataset[key]
                    if (key in ('z','depth','sigma','s_rho','s_w') or
                        axis.attrs.get('axis') == 'Z' or
                        axis.attrs.get('standard_name') in ('depth',
                            'ocean_sigma_coordinate', 'ocean_s_coordinate')):
                        vertdims.add(axis.dims[0])
            # Detect vertical dimensions named by common CF metadata even when
            # the associated coordinate is absent or multidimensional.
            for dim in dims:
                if dim in vertdims:
                    continue
                if dim.lower() in ('z','depth','sigma','s_rho','s_w','lev','level'):
                    return 'UNKNOWN', f'vertical data dimension {dim} lacks verifiable coordinate'
            vertical = [dim for dim in dims if dim in vertdims]
            if not vertical:
                return '2D', f'{native}: no vertical dimension; dims={dims}'
            if len(vertical) != 1:
                return 'UNKNOWN', f'{native}: multiple vertical dimensions {vertical}'
            dim = vertical[0]
            size = int(data.sizes[dim])
            if size == 1:
                return '2D', f'{native}: only one usable vertical level ({dim})'
            if size < 1:
                return 'UNKNOWN', f'{native}: zero vertical levels ({dim})'
            z = getattr(reader, 'z', None)
            sigma = getattr(reader, 'sigma', None)
            if z is not None and axis_z == dim:
                levels = np.asarray(z, dtype=float)
                if levels.ndim == 1 and levels.size == size and np.all(np.isfinite(levels)):
                    return '3D', f'{native}: native fixed-z interpolation on {dim} ({size} levels)'
                return 'UNKNOWN', f'{native}: unsupported fixed-z axis or nonfinite levels'
            if sigma is not None and np.asarray(sigma).size > 1:
                # A specialized native reader must explicitly support sigma
                # interpolation; dimension count alone cannot demonstrate it.
                if getattr(reader, 'supports_native_sigma_interpolation', False) is True:
                    return '3D', f'{native}: explicit native sigma interpolation ({dim})'
                return 'UNKNOWN', f'{native}: native sigma interpolation not attested'
            return 'UNKNOWN', f'{native}: 3D dimension {dim} without supported native vertical interpolation'
        # Native netCDF4-backed readers may expose lowercase `dataset` rather
        # than xarray `Dataset`. The explicit native layer-bottom metadata
        # identifies this supported path. Inspect the mapped variable's
        # dimensions, not the reader-wide z coordinate.
        native_ds = getattr(reader, 'dataset', None)
        if (native_ds is not None and hasattr(native_ds, 'variables')
                and isinstance(mapping, dict)
                and hasattr(reader, 'native_level_bottoms_m')):
            native = mapping.get(variable)
            if native is None or native not in native_ds.variables:
                return 'UNKNOWN', f'{variable}: missing SHYFEM native mapping'
            data = native_ds.variables[native]
            axes = tuple(getattr(data, 'dimensions', ()))
            vertical = [axis for axis in axes if axis in ('level', 'levels')]
            if not vertical:
                if any(axis.lower() in ('z', 'depth', 'sigma', 's_rho', 's_w')
                       for axis in axes):
                    return 'UNKNOWN', f'{native}: unknown native vertical axis'
                return '2D', f'{native}: native SHYFEM dimensions {axes}'
            if len(vertical) != 1:
                return 'UNKNOWN', f'{native}: multiple native vertical axes'
            z = np.asarray(getattr(reader, 'z', []), dtype=float)
            bottoms = np.asarray(reader.native_level_bottoms_m, dtype=float)
            nlevels = len(native_ds.dimensions[vertical[0]])
            if (nlevels < 2 or z.shape != (nlevels,)
                    or bottoms.shape != (nlevels,)
                    or not np.all(np.isfinite(z))
                    or not np.all(np.isfinite(bottoms))
                    or np.any(np.diff(bottoms) <= 0)):
                return 'UNKNOWN', f'{native}: unqualified native SHYFEM levels'
            return '3D', f'{native}: {nlevels} authentic native SHYFEM levels'
        # Scalar/element-constant OpenDrift readers have no vertical levels.
        if hasattr(reader, '_parameter_value_map') and variable in reader._parameter_value_map:
            return '2D', f'{variable}: OpenDrift constant reader'
        return 'UNKNOWN', f'{variable}: no inspectable variable-specific vertical metadata'

    def _doc_spm_reader_signature(self):
        """Detect reader insertion, removal, reprioritization and replacement."""
        records = []
        for var in ('spm', 'doc'):
            for name in self.env.priority_list.get(var, ()):
                reader = self.env.readers.get(name)
                records.append((var, name, id(reader),
                    tuple(getattr(reader, 'variables', ())) if reader is not None else (),
                    tuple(getattr(reader, 'Dataset', {}).sizes.items())
                       if reader is not None and hasattr(reader, 'Dataset') else ()))
        return tuple(records)

    # 2D/3D preflight does not check concentration units; validate source units separately.
    def _validate_doc_spm_reader_dimensions(self):
        """Preflight-only dimension contract; never infer unknown 3D or mix 2D/3D."""
        details = {}
        for var, flag in (('spm', 'SPM_vertical_levels_given'),
                          ('doc', 'DOC_vertical_levels_given')):
            sources = []
            for name in self.env.priority_list.get(var, ()):
                reader = self.env.readers.get(name)
                if reader is None:
                    raise ValueError(f'{var} prioritized reader {name} is not registered')
                kind, why = self._classify_doc_spm_reader(reader, var)
                sources.append((name, kind, why))
            kinds = {item[1] for item in sources}
            if 'UNKNOWN' in kinds or len(kinds) > 1:
                diagnostic = '; '.join(f'{name}: {kind} ({reason})'
                    for name, kind, reason in sources)
                raise ValueError(f'Invalid {var} reader vertical dimensionality: '
                    f'{diagnostic}. Mixed 2D/3D or UNKNOWN readers are unsupported; '
                    'configure homogeneous known reader dimensionality before simulation')
            setattr(self, flag, kinds == {'3D'})
            details[var] = tuple(sources)
        self._doc_spm_reader_dimensions = details
        self._doc_spm_reader_validated_signature = self._doc_spm_reader_signature()
        return details

    def _ensure_doc_spm_reader_dimensions_current(self):
        """Fail before further simulation physics if readers changed since preflight."""
        if getattr(self, '_doc_spm_reader_validated_signature', None) != self._doc_spm_reader_signature():
            return self._validate_doc_spm_reader_dimensions()
        return self._doc_spm_reader_dimensions

    def prepare_run(self):
        self._configure_element_type_from_config()
        if not hasattr(self, "name_species"):
            self.init_species()
        if not hasattr(self, "transfer_rates"):
            self.init_transfer_rates()

        # Normally already resolved immediately before OceanDrift.run() creates
        # the trajectory/output schema. Repeat the same idempotent resolution
        # here for calls that enter prepare_run() directly.
        self._resolve_reader_dependent_requirements()
        self._validate_environment_ph_config()
        self._validate_nonnegative_environment_config()
        self._validate_sediment_oxygen_transport_config()

        logger.info('Required variables for this run:')
        for name in sorted(self.required_variables):
            logger.info('  %s', name)

        logger.info("Number of species: %s", self.nspecies)
        for i,sp in enumerate(self.name_species):
            logger.info("%3s %s", i, sp)

        logger.info("transfer setup: %s", self.get_config('chemical:transfer_setup'))
        logger.info("nspecies: %s", self.nspecies)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Transfer rates:\n%s", self.transfer_rates)

        # Validate dimensionality separately for DOC and SPM
        # before any simulation chemistry/transport takes place.
        self._validate_doc_spm_reader_dimensions()
        self._validate_seabed_sources()

        # A CF reader may cache a z-subset on first sampling. For reader-
        # supplied 3D SPM/DOC, the default verticalbuffer=1 can preserve an
        # incomplete cached column after an element changes depth. Fetch the
        # complete fixed-z profile for these specific reader instances.
        # Do not affect readers without a fixed z axis or other variables.
        for value in self.env.readers.values():
            if not ({'spm', 'doc'} & set(getattr(value, 'variables', []))):
                continue
            if not hasattr(value, 'z') or not hasattr(value, 'verticalbuffer'):
                continue
            levels = np.asarray(value.z)
            if levels.ndim != 1 or levels.size <= 1:
                continue
            if not np.all(np.isfinite(levels)):
                raise ValueError('3D SPM/DOC reader z levels must be finite')
            value.verticalbuffer = max(int(value.verticalbuffer), int(levels.size) + 1)

        if (not self._legacy_sediment_exchange() and
                self.get_config('chemical:sediment:include_wave_stress') and
                (self.get_config('chemical:sediment:enable_deposition') or
                 self.get_config('chemical:sediment:enable_resuspension'))):
            self._validate_wave_stress_source()

        self._validate_deposition_configuration()

        # Model-level ChemicalDrift state is exported separately from element
        # trajectories using semantic/collision-safe dimensions.
        self._store_model_state_for_export()

        super(ChemicalDrift, self).prepare_run()

    def _infer_seed_element_count(self, args, kwargs):
        """Infer ChemicalDrift seed cardinality without overriding OpenDrift semantics.

        Explicit ``number`` remains authoritative. Otherwise, lon/lat arrays,
        number_per_point, time-series releases (>2 times), or per-element
        Chemical properties can determine the cardinality. Two-element time
        arrays are intentionally treated as start/end intervals, matching
        OpenDrift rather than as two particles.

        Returns
        -------
        (num_elements, inject_number)
            ``inject_number`` is True only when ChemicalDrift inferred the
            count from per-element properties but the parent OpenDrift seeder
            would otherwise fall back to seed:number.
        """
        def _non_scalar_size(value):
            if value is None or isinstance(value, (str, bytes)) or np.isscalar(value):
                return None
            try:
                arr = np.asarray(value)
            except Exception:
                return None
            if arr.ndim == 0:
                return None
            return int(arr.size)

        lon = kwargs.get('lon', args[0] if len(args) > 0 else None)
        lat = kwargs.get('lat', args[1] if len(args) > 1 else None)
        time = kwargs.get('time', args[2] if len(args) > 2 else None)

        lon_n = _non_scalar_size(lon)
        lat_n = _non_scalar_size(lat)
        if lon_n is not None and lat_n is not None and lon_n != lat_n:
            raise ValueError(
                f"'lon' length ({lon_n}) must equal 'lat' length ({lat_n}).")

        point_count = lon_n if lon_n is not None else lat_n
        if point_count is not None and point_count < 1:
            raise ValueError('Seeding coordinates must contain at least one point.')

        explicit_number = kwargs.get('number', None)
        number_per_point = kwargs.get('number_per_point', None)

        if explicit_number is not None and number_per_point is not None:
            raise ValueError(
                "'number' and 'number_per_point' cannot both be supplied.")

        if explicit_number is not None:
            num_elements = int(explicit_number)
            if num_elements < 1:
                raise ValueError("'number' must be >= 1.")
            if point_count is not None and point_count > 1:
                if num_elements % point_count != 0:
                    raise ValueError(
                        f"Coordinate length ({point_count}) must divide number "
                        f"of elements ({num_elements}).")
            inject_number = False

        elif number_per_point is not None:
            npp = int(number_per_point)
            if npp < 1:
                raise ValueError("'number_per_point' must be >= 1.")
            if point_count is None or point_count <= 1:
                raise ValueError(
                    "'number_per_point' requires array-like lon/lat with more "
                    "than one seeding point.")
            num_elements = point_count * npp
            inject_number = False  # parent OpenDrift handles this expansion

        else:
            # OpenDrift interprets >2 times as a release time series. Exactly
            # two times mean start/end of a continuous release and therefore do
            # not determine particle count.
            time_n = _non_scalar_size(time)
            time_series_count = time_n if time_n is not None and time_n > 2 else None

            coordinate_count = point_count if point_count is not None else None

            property_sizes = {}
            element_names = set(getattr(self.ElementType, 'variables', {}).keys())
            for name in element_names:
                if name in ('lon', 'lat') or name not in kwargs:
                    continue
                size = _non_scalar_size(kwargs[name])
                if size is not None:
                    property_sizes[name] = size

            inferred_candidates = {}
            if coordinate_count is not None:
                inferred_candidates['coordinates'] = coordinate_count
            if time_series_count is not None:
                inferred_candidates['time'] = time_series_count
            inferred_candidates.update(property_sizes)

            unique_sizes = sorted(set(inferred_candidates.values()))
            if len(unique_sizes) > 1:
                detail = ', '.join(
                    f'{name}={size}' for name, size in sorted(inferred_candidates.items()))
                raise ValueError(
                    'Inconsistent per-element seed-array lengths: ' + detail)

            if unique_sizes:
                num_elements = unique_sizes[0]
                if num_elements < 1:
                    raise ValueError('Per-element seed arrays cannot be empty.')

                # Parent OpenDrift automatically infers count from coordinate
                # arrays of length >1 and from time arrays of length >2. It does
                # not infer count from arbitrary element-property arrays.
                parent_can_infer = (
                    (coordinate_count is not None and coordinate_count > 1)
                    or (time_series_count is not None)
                )
                inject_number = not parent_can_infer
            else:
                num_elements = int(self.get_config('seed:number'))
                inject_number = False

        # Per-element properties must match the total number of elements after
        # any point replication implied by explicit number/number_per_point.
        element_names = set(getattr(self.ElementType, 'variables', {}).keys())
        for name in sorted(element_names):
            if name in ('lon', 'lat') or name not in kwargs:
                continue
            size = _non_scalar_size(kwargs[name])
            if size is not None and size != num_elements:
                raise ValueError(
                    f"'{name}' length ({size}) must equal number of elements "
                    f"({num_elements}).")

        return num_elements, inject_number

    def _prepare_restart_lifecycle(self):
        """Prepare ChemicalDrift restart state before OpenDrift freezes config.

        OpenDrift advances from Config to Ready before its restart seeders run.
        Predefined ChemicalDrift transfer setups may call set_config() while
        initializing species, so all such preparation must happen while the
        model is still in Config mode.
        """
        mode_name = getattr(getattr(self, 'mode', None), 'name', None)

        if mode_name == 'Config':
            self._configure_element_type_from_config()
            self._sync_required_variables_from_config()
            if not hasattr(self, 'name_species'):
                self.init_species()
            if not hasattr(self, 'transfer_rates'):
                self.init_transfer_rates()
            return

        # If the model is already Ready, configuration is frozen. We can only
        # proceed when species and transfer state were prepared earlier.
        missing = [
            name for name in ('name_species', 'nspecies', 'transfer_rates',
                              'ntransformations')
            if not hasattr(self, name)
        ]
        if missing:
            raise RuntimeError(
                'ChemicalDrift restart reached OpenDrift Ready mode before '
                'Chemical model state was initialized. Missing: '
                + ', '.join(missing)
                + '. Call seed_from_file/seed_from_dataset on a newly configured '
                  'ChemicalDrift instance, before any other seeding operation.')

        # Reapplying an unchanged schema is safe and verifies that the concrete
        # optional ElementType still matches the frozen configuration.
        self._configure_element_type_from_config()

    @staticmethod
    def _restart_dataset_string_list(value):
        """Return a robust list of strings from an xarray/NumPy value."""
        raw = getattr(value, 'values', value)
        arr = np.asarray(raw)

        # Older NetCDF encodings may expose a 2-D S1/U1 character array.
        if arr.ndim == 2 and arr.dtype.kind in ('S', 'U'):
            out = []
            for row in arr:
                chars = []
                for item in row.tolist():
                    if isinstance(item, bytes):
                        item = item.decode('utf-8', errors='replace')
                    chars.append(str(item))
                out.append(''.join(chars).rstrip('\x00 ').strip())
            return out

        out = []
        for item in arr.ravel().tolist():
            if isinstance(item, bytes):
                item = item.decode('utf-8', errors='replace')
            out.append(str(item))
        return out

    def _prepare_legacy_restart(self, ds, keep_properties):
        """Validate historical ChemicalDrift provenance; return dataset and mapping.

        This is a narrow migration for authenticated ChemicalDrift V1.0 chemical
        semantics, not a general schema/version translator. Missing scientific
        state is an incompatibility, not permission to invent it.
        """
        if not keep_properties:
            if 'name_species' in ds:
                names = self._restart_dataset_string_list(ds['name_species'])
                if names != list(self.name_species):
                    logger.warning(
                        'ChemicalDrift V1.0 species detected; keep_properties=False '
                        'releases new particles under the current species model. '
                        'This is NOT a restart or a species-state migration.')
            return ds, None

        if 'specie' not in ds:
            return ds, None  # Parent handles ordinary/nonchemical datasets.
        if 'diameter' not in ds:
            raise ValueError(
                'INCOMPATIBLE_LEGACY_RESTART: required per-element state '
                'variable diameter is missing. Required *element data*: the '
                'original diameter variable with its saved per-particle values, '
                'not a global metadata attribute or a fabricated default. '
                'If the original values are unavailable, keep_properties=True '
                'is incompatible. keep_properties=False starts a NEW simulation, '
                'not an exact restart.')

        source_names = (self._restart_dataset_string_list(ds['name_species'])
                        if 'name_species' in ds else None)
        current_names = list(self.name_species)
        legacy_marked = ('chemical_element_size_state' not in ds.attrs)
        if source_names == current_names and not legacy_marked:
            return ds, None  # Preserve the modern checkpoint contract.

        def incompatible(reason):
            # Keep the first-line reason stable for callers, but tell the user
            # which *original* NetCDF metadata is needed to assess a repaired
            # ChemicalDrift V1.0 file. State values must never be invented as metadata.
            raise ValueError(
                'INCOMPATIBLE_LEGACY_RESTART: ' + reason +
                '\nManual repair requirements (use verified original-run values, '
                'not inferred defaults):'
                '\n  - NetCDF variable name_species: ordered historical species names '
                '(including the original meaning of slowly reversible sediment).'
                '\n  - NetCDF scalar variable nspecies: the length of name_species.'
                '\n  - NetCDF global attribute config_chemical:transfer_setup: '
                "'organics' or 'metals', matching the restart configuration; "
                'the original organics sediment-to-slow transfer must verify '
                'burial semantics.'
                '\n  - Optional source num_* scalar index variables, if present: '
                'zero-based positions in name_species, not new-model indices.'
                '\n  - NetCDF variables transfer_rates and ntransformations: '
                'original finite nonnegative [nspecies, nspecies] matrices '
                '(respectively historical rates and realized transition counts).'
                '\nRequired authentic particle state (not repairable by adding '
                'metadata attributes): specie, diameter, density, mass, '
                'mass_degraded, mass_degraded_water, mass_degraded_sediment, '
                'mass_volatilized, age_seconds and status. Also preserve '
                'process breakdowns when historical degraded mass is nonzero; '
                'per-element f_OC, or authentic matching V1.0 fOC_SPM/fOC_sed '
                'configuration for homogeneous organics partitioning; '
                'critstress_factor when heterogeneous critical stress is on.'
                '\nMissing historical inactive-mass carry or canonical exact '
                'mass/coordinate/RNG/sea-level sidecars cannot be recreated '
                'from metadata. A file remains incompatible if its original '
                'physics or required state cannot be authenticated.'
                '\nAlternative: keep_properties=False starts a NEW simulation; '
                'it is not an exact historical continuation.')

        if source_names is None:
            incompatible('source name_species is missing; saved specie indices '
                         'cannot be interpreted safely.')
        if len(source_names) != len(set(source_names)):
            incompatible('source name_species contains duplicates.')
        if any(name not in current_names and name != 'Sediment slowly reversible'
               for name in source_names):
            incompatible('unrecognized source species: ' + repr(source_names))
        if 'nspecies' not in ds or int(np.asarray(ds['nspecies']).item()) != len(source_names):
            incompatible('nspecies is missing or inconsistent with name_species.')

        config_key = 'config_chemical:transfer_setup'
        setup = ds.attrs.get(config_key)
        current_setup = self.get_config('chemical:transfer_setup')
        if not isinstance(setup, str) or setup not in ('organics', 'metals'):
            incompatible('source chemical transfer setup is missing or unsupported '
                         '(required attribute: ' + config_key + ').')
        if setup != current_setup:
            incompatible(f'source transfer setup {setup!r} differs from '
                         f'configured {current_setup!r}.')

        old_burial = (setup == 'organics' and
                      'Sediment slowly reversible' in source_names and
                      'Sediment buried' not in source_names)
        if setup == 'organics' and not old_burial and source_names != current_names:
            incompatible('organics burial compartment cannot be identified '
                         'unambiguously from the old species schema.')
        if setup == 'metals' and 'Sediment buried' in source_names:
            incompatible('unexpected buried compartment in ChemicalDrift V1.0 metals schema.')
        # Validate original num_* indices before replacing them with the new
        # species indexing. A corrupted old index must not be silently ignored.
        source_index_names = {
            'num_lmm':'LMM', 'num_lmmcation':'LMMcation',
            'num_lmmanion':'LMManion', 'num_col':'Colloid',
            'num_humcol':'Humic colloid', 'num_polymer':'Polymer',
            'num_prev':'Particle reversible',
            'num_psrev':'Particle slowly reversible',
            'num_pirrev':'Particle irreversible',
            'num_srev':'Sediment reversible',
            'num_ssrev':'Sediment slowly reversible',
            'num_sirrev':'Sediment irreversible',
        }
        for field, species_name in source_index_names.items():
            if field not in ds:
                continue
            raw = np.asarray(ds[field].values)
            if (raw.size != 1 or species_name not in source_names
                    or int(raw.item()) != source_names.index(species_name)):
                incompatible(f'corrupt or ambiguous historical index {field}.')

        mapping = {}
        for i, name in enumerate(source_names):
            destination = ('Sediment buried' if old_burial and
                           name == 'Sediment slowly reversible' else name)
            if destination not in current_names:
                incompatible(f'current chemical setup lacks required {destination!r}.')
            mapping[i] = current_names.index(destination)
        if len(set(mapping.values())) != len(mapping):
            incompatible('ambiguous many-to-one species mapping.')

        # A ChemicalDrift V1.0 trajectory is not necessarily an authenticated chemical
        # checkpoint. Require full transition matrices and explicit historical
        # counters; never manufacture missing historical transitions.
        for name in ('transfer_rates', 'ntransformations', 'diameter', 'density',
                     'mass', 'mass_degraded', 'mass_degraded_water',
                     'mass_degraded_sediment', 'mass_volatilized', 'age_seconds',
                     'status'):
            if name not in ds:
                incompatible(f'required source state {name!r} is missing.')
        old_rates = np.asarray(ds['transfer_rates'].values)
        old_counts = np.asarray(ds['ntransformations'].values)
        n = len(source_names)
        if (old_rates.shape != (n, n) or old_counts.shape != (n, n)
                or not np.all(np.isfinite(old_rates)) or np.any(old_rates < 0)
                or not np.all(np.isfinite(old_counts)) or np.any(old_counts < 0)):
            incompatible('historical transition matrices are missing, invalid, '
                         'or cannot be verified against the species schema.')
        if old_burial:
            src_sed = source_names.index('Sediment reversible') if 'Sediment reversible' in source_names else None
            src_buried = source_names.index('Sediment slowly reversible')
            if src_sed is None or old_rates[src_sed, src_buried] <= 0:
                incompatible('old slowly reversible sediment cannot be verified '
                             'as the organics burial compartment from source rates.')

        if ('critstress_factor' not in ds and not self._legacy_sediment_exchange()
                and self.get_config('chemical:sediment:use_critstress_heterogeneity')):
            incompatible('critstress_factor is missing with heterogeneous '
                         'critical-stress physics enabled.')
        # V1.0 organics stored homogeneous fOC as run configuration, not as an
        # element field. Reconstruct only when both authenticated fractions are
        # the same; no sediment/SPM map is needed for this homogeneous contract.
        legacy_uniform_foc = None
        if ('f_OC' not in ds and setup == 'organics' and
                self.get_config('chemical:dynamic_partitioning')):
            spm_key = 'config_chemical:transformations:fOC_SPM'
            sed_key = 'config_chemical:transformations:fOC_sed'
            try:
                spm_foc = float(ds.attrs[spm_key])
                sed_foc = float(ds.attrs[sed_key])
            except (KeyError, ValueError, TypeError, OverflowError):
                incompatible('V1.0 homogeneous f_OC cannot be reconstructed: '
                             'original fOC_SPM and fOC_sed configuration '
                             'attributes must both be present and numeric.')
            if (not np.isfinite(spm_foc) or not np.isfinite(sed_foc)
                    or not (0.0 < spm_foc <= 1.0)
                    or not (0.0 < sed_foc <= 1.0)):
                incompatible('V1.0 homogeneous f_OC attributes must be finite '
                             'physical fractions in (0, 1].')
            if not np.isclose(spm_foc, sed_foc, rtol=0.0, atol=1e-12):
                incompatible('V1.0 fOC_SPM and fOC_sed differ; one uniform '
                             'element f_OC cannot preserve the source physics.')
            # The current model uses these config constants at subsequent phase changes when
            # no spatial map is supplied. Require matching current settings
            # rather than silently changing a caller's configured chemistry.
            for key, source_value in (
                    ('chemical:transformations:fOC_SPM', spm_foc),
                    ('chemical:transformations:fOC_sed', sed_foc)):
                current_value = float(self.get_config(key))
                if not np.isclose(current_value, source_value,
                                  rtol=0.0, atol=1e-12):
                    incompatible('Configured ' + key + ' differs from authentic ChemicalDrift V1.0 '
                                 'configuration; set it to the original '
                                 'source value to continue without maps.')
            legacy_uniform_foc = spm_foc
        # Historical process-resolved sinks cannot be recovered from a total.
        # If historical total degraded mass is nonzero, require its breakdown.
        absent = [name for name in Chemical.SINGLE_DEGRADATION_VARIABLE_NAMES
                  if name not in ds]
        if absent and np.any(np.asarray(ds['mass_degraded'].values) != 0):
            incompatible('historical degraded mass is nonzero but process '
                         'breakdown is unavailable: ' + ', '.join(absent))
        # A legacy file cannot provide authenticated float64/RNG/eta sidecars.
        if self.get_config('drift:water_column_stretching'):
            incompatible('canonical exact-stretching restart requires authentic '
                         'mass, coordinate, RNG, and sea-level checkpoint sidecars '
                         'which the ChemicalDrift V1.0 migration cannot reconstruct.')
        # Historical inactive mass must never disappear from conservation.
        status = np.asarray(ds['status'].values)
        if np.any(~np.isfinite(status)) or np.any(status != 0):
            incompatible('historical deactivated/unknown elements are present '
                         'without an authenticated inert-mass carry ledger.')

        # Absent new properties may only default when their controlling physics
        # is disabled. Optional instantaneous diagnostics are not historical
        # mass and are recalculated by the model when enabled.
        migrated = ds.copy(deep=True)
        if 'critstress_factor' not in ds:
            migrated['critstress_factor'] = ds['mass'] * 0 + 1.0
        if 'f_OC' not in ds:
            migrated['f_OC'] = (ds['mass'] * 0 + legacy_uniform_foc
                                if legacy_uniform_foc is not None
                                else ds['mass'] * 0 + 0.01)
        for name in absent:
            if name in self.ElementType.variables:
                migrated[name] = ds['mass'] * 0
        remapped = np.asarray(ds['specie'].values)
        if np.any(~np.isfinite(remapped)) or np.any(remapped < 0) or np.any(remapped >= n):
            incompatible('element species indices are invalid for source schema.')
        mapped = np.array([mapping[int(i)] for i in remapped.flat], dtype=np.int32).reshape(remapped.shape)
        migrated['specie'] = (ds['specie'].dims, mapped)

        new_counts = np.zeros((len(current_names), len(current_names)), dtype=np.int64)
        for i in range(n):
            for j in range(n):
                new_counts[mapping[i], mapping[j]] = int(old_counts[i, j])
        migrated_state = {'source_names': source_names,
                          'mapping': mapping, 'counts': new_counts,
                          'setup': setup}
        self._legacy_restart_migration_provenance = {
            'source_species': source_names,
            'target_species': current_names,
            'source_to_target_indices': {str(k): int(v)
                                         for k, v in mapping.items()},
            'source_transfer_setup': setup,
            'historical_organics_burial_remapped': bool(old_burial),
            'historical_rates_not_restored': True,
            'legacy_uniform_f_OC_from_source_config': legacy_uniform_foc,
            'legacy_f_OC_needs_maps': False if legacy_uniform_foc is not None else None,
            'exact_historical_continuation': False,
        }
        logger.warning(
            'ChemicalDrift V1.0 migration: species indices remapped %s; '
            'organics Sediment slowly reversible used as burial=%s. '
            'Current chemical transfer rates apply after migration; this is '
            'not bit-exact historical-physics continuation. Missing inactive '
            'history/RNG/instantaneous diagnostics cannot be reconstructed. '
            'New safe-default fields: %s.', mapping, old_burial,
            sorted(set(migrated.data_vars) - set(ds.data_vars)))
        return migrated, migrated_state

    def _capture_restart_model_state(self, ds, trajectory_time_index, keep_properties):
        """Capture run-level ChemicalDrift state before parent reseeding.

        Older ChemicalDrift files may not contain model-level metadata. Such
        files remain usable: element properties are still restored by OpenDrift
        and missing run-level history stays freshly initialized with a warning.
        """
        if not keep_properties:
            # keep_properties=False is ordinary reseeding, not an exact restart.
            return None

        time_size = int(ds.sizes.get('time', 0)) if hasattr(ds, 'sizes') else 0
        state = {
            'trajectory_time_index': trajectory_time_index,
            'time_size': time_size,
            'restore_ntransformations': True,
        }

        for name in ('nspecies', 'name_species', 'transfer_rates',
                     'ntransformations', 'salinity_interval'):
            if name in ds:
                value = ds[name]
                if name == 'name_species':
                    state[name] = self._restart_dataset_string_list(value)
                else:
                    state[name] = np.asarray(value.values).copy()

        # Accept an alternate/legacy plural spelling if encountered.
        if 'salinity_interval' not in state and 'salinity_intervals' in ds:
            state['salinity_interval'] = np.asarray(
                ds['salinity_intervals'].values).copy()

        # Preserve any exported species-index mapping for later compatibility
        # validation. These are run-level scalars, not element properties.
        state['num_indices'] = {}
        for name in ds.variables:
            if not str(name).startswith('num_'):
                continue
            value = np.asarray(ds[name].values)
            if value.size == 1:
                state['num_indices'][str(name)] = int(value.reshape(-1)[0])

        model_state_names = (
            'nspecies', 'name_species', 'transfer_rates', 'ntransformations')
        if not any(name in state for name in model_state_names):
            logger.warning(
                'Restart source contains no ChemicalDrift run-level model-state '
                'metadata. Element properties can still be restored, but exact '
                'global history (e.g. ntransformations) is unavailable.')

        # ntransformations is exported as run-level final metadata, without a
        # time axis. Restoring it from a non-final trajectory record would copy
        # transitions that occurred after the selected restart time. Keep the
        # newly initialized counter in that case and warn explicitly.
        if 'ntransformations' in state and time_size > 0:
            try:
                selected = int(trajectory_time_index)
            except Exception:
                selected = -1
            if selected < 0:
                selected = time_size + selected
            if selected != time_size - 1:
                state['restore_ntransformations'] = False
                logger.warning(
                    'Restart requested from non-final time index %s. '
                    'ntransformations is stored only as final run-level metadata, '
                    'so it will not be restored for this branch restart.',
                    trajectory_time_index)

        if ('transfer_rates' in state
                and np.asarray(state['transfer_rates']).ndim == 3
                and 'salinity_interval' not in state):
            logger.warning(
                'Restart source has 3-D salinity-dependent transfer_rates but no '
                'exported salinity_interval coordinate. Compatibility will be '
                'checked from transfer-rate shape/values; current configured '
                'salinity intervals will be retained.')

        return state

    def _validate_restart_model_state(self, state):
        """Validate source model-state metadata against the configured model.

        The restart must not silently reinterpret species indices or transfer
        matrices produced by a chemically incompatible simulation.
        """
        if not state:
            return

        if 'nspecies' in state:
            source = np.asarray(state['nspecies'])
            if source.size != 1:
                raise ValueError(
                    'Restart metadata nspecies must be scalar; got shape '
                    f'{source.shape}.')
            source_nspecies = int(source.reshape(-1)[0])
            if source_nspecies != int(self.nspecies):
                raise ValueError(
                    'ChemicalDrift restart species-count mismatch: source '
                    f'nspecies={source_nspecies}, current nspecies={self.nspecies}.')

        if 'name_species' in state:
            source_names = list(state['name_species'])
            current_names = [str(v) for v in self.name_species]
            if source_names != current_names:
                raise ValueError(
                    'ChemicalDrift restart species ordering mismatch. '
                    f'Source={source_names}; current={current_names}.')

        if 'transfer_rates' in state:
            source_rates = np.asarray(state['transfer_rates'])
            current_rates = np.asarray(self.transfer_rates)
            if source_rates.shape != current_rates.shape:
                raise ValueError(
                    'ChemicalDrift restart transfer_rates shape mismatch: '
                    f'source={source_rates.shape}, current={current_rates.shape}.')
            if not np.allclose(
                    source_rates, current_rates, rtol=1e-6, atol=1e-12,
                    equal_nan=True):
                raise ValueError(
                    'ChemicalDrift restart transfer_rates differ from the '
                    'currently configured model. Use the same chemical setup '
                    'as the source simulation for an exact restart.')

        if 'ntransformations' in state:
            source_counts = np.asarray(state['ntransformations'])
            expected = (int(self.nspecies), int(self.nspecies))
            if source_counts.shape != expected:
                raise ValueError(
                    'ChemicalDrift restart ntransformations shape mismatch: '
                    f'source={source_counts.shape}, expected={expected}.')

        if 'salinity_interval' in state:
            source_salinity = np.asarray(
                state['salinity_interval'], dtype=float).ravel()
            if not hasattr(self, 'salinity_intervals'):
                raise ValueError(
                    'Restart source contains salinity-dependent transfer rates, '
                    'but the current ChemicalDrift setup has no salinity_intervals.')
            current_salinity = np.asarray(
                self.salinity_intervals, dtype=float).ravel()
            if (source_salinity.shape != current_salinity.shape
                    or not np.allclose(source_salinity, current_salinity,
                                       rtol=0.0, atol=0.0)):
                raise ValueError(
                    'ChemicalDrift restart salinity intervals differ from the '
                    f'current setup: source={source_salinity.tolist()}, '
                    f'current={current_salinity.tolist()}.')

        for name, source_index in state.get('num_indices', {}).items():
            if not hasattr(self, name):
                raise ValueError(
                    'ChemicalDrift restart species-index metadata is '
                    f'incompatible: source contains {name}={source_index}, '
                    'but the current setup has no such index.')
            current_index = int(getattr(self, name))
            if int(source_index) != current_index:
                raise ValueError(
                    'ChemicalDrift restart species-index mismatch for '
                    f'{name}: source={source_index}, current={current_index}.')

    def _restore_restart_model_state(self, state):
        """Restore captured run-level ChemicalDrift state after reseeding."""
        if not state:
            return

        if 'transfer_rates' in state:
            source_rates = np.asarray(state['transfer_rates'])
            target_dtype = np.asarray(self.transfer_rates).dtype
            self.transfer_rates = source_rates.astype(target_dtype, copy=True)
            self._build_transition_destination_cache()

        if ('ntransformations' in state
                and state.get('restore_ntransformations', True)):
            self.ntransformations = np.asarray(
                state['ntransformations'], dtype=np.int64).copy()

        if 'salinity_interval' in state:
            self.salinity_intervals = np.asarray(
                state['salinity_interval'], dtype=float).ravel().tolist()

    def seed_from_dataset(self, ds, trajectory_time_index=-1, time=None,
                          keep_properties=True, **kwargs):
        """Restart only with verified species semantics and element state.

        Unsupported V1.0 configurations fail explicitly; restart requires
        authentic per-element values and an unambiguous species schema.
        """
        self._prepare_restart_lifecycle()

        ds_for_seed, legacy_state = self._prepare_legacy_restart(
            ds, keep_properties)
        # Canonical active-only checkpoints retain only currently active state.
        canonical_active_only = int(ds_for_seed.attrs.get('checkpoint_exact_active_only', 0)) == 1
        current_inventory = (keep_properties and self.get_config('drift:water_column_stretching')
                             and 'checkpoint_stranded_schema_version' in ds_for_seed.attrs)
        if canonical_active_only or current_inventory:
            total_frames = int(ds_for_seed.sizes.get('time', 0))
            tindex = (trajectory_time_index if trajectory_time_index >= 0
                      else total_frames + trajectory_time_index)
            if tindex != total_frames - 1:
                raise ValueError('Canonical active-only checkpoint is terminal-only')
            age = np.asarray(ds_for_seed['age_seconds'].isel(time=tindex).values)
            status = np.asarray(ds_for_seed['status'].isel(time=tindex).values)
            active = np.isfinite(age) & (age >= 0) & (status == 0)
            if not np.any(active):
                raise ValueError('Checkpoint contains no active particles to restart')
            if canonical_active_only and np.all(active):
                raise ValueError('Invalid canonical active-only trajectory layout')
            if not np.all(active):
                ds_for_seed = ds_for_seed.isel(trajectory=np.flatnonzero(active)).copy(deep=True)

        # Preserve the *actual* final double-precision Lagrangian position
        # through the canonical restart.  OpenDrift stores trajectory lon/lat
        # as float32; barycentric bathymetry can change by >1e-5 m if those
        # coordinates are rounded before restoring the restart state.  These
        # optional sidecars are exact copied model output, never synthetic
        # coordinates or altered reader values.  Older files remain readable.
        sidecars = ('checkpoint_exact_lon64', 'checkpoint_exact_lat64')
        if (keep_properties and self.get_config('drift:water_column_stretching')
                and all(k in ds_for_seed for k in sidecars)):
            total_frames = int(ds_for_seed.sizes.get('time', 0))
            tindex = (trajectory_time_index if trajectory_time_index >= 0
                      else total_frames + trajectory_time_index)
            if tindex != total_frames - 1:
                raise ValueError('Exact coordinate sidecars apply to terminal checkpoint only')
            ds_for_seed = ds_for_seed.copy(deep=True)
            for name, sidecar in zip(('lon', 'lat'), sidecars):
                exact = np.asarray(ds_for_seed[sidecar].values, dtype=np.float64)
                if (exact.ndim != 1 or exact.shape[0] != ds_for_seed.sizes['trajectory']
                        or np.any(~np.isfinite(exact))):
                    raise ValueError('Invalid exact trajectory coordinate sidecar')
                ds_for_seed[name] = ds_for_seed[name].astype(np.float64)
                ds_for_seed[name].values[:,tindex] = exact
        elif (keep_properties and self.get_config('drift:water_column_stretching')
                and any(k in ds_for_seed for k in sidecars)):
            raise ValueError('Incomplete exact trajectory coordinate sidecar pair')

        stranded_carry = None
        if keep_properties and self.get_config('drift:water_column_stretching'):
            stranded_carry = self._read_stranded_restart_sidecar(ds_for_seed, trajectory_time_index)
        exact_mass = None
        if keep_properties and self.get_config('drift:water_column_stretching'):
            exact_mass = self._read_exact_restart_mass_state(
                ds_for_seed, trajectory_time_index)

        restart_state = self._capture_restart_model_state(
            ds_for_seed, trajectory_time_index, keep_properties)
        if legacy_state is not None:
            # Historical rates document the source mapping but the intended
            # migration adopts the new model's explicitly configured physics.
            # Do not overwrite the current transition tensor with old rates.
            restart_state['name_species'] = list(self.name_species)
            restart_state['nspecies'] = np.asarray(self.nspecies)
            restart_state['transfer_rates'] = np.asarray(self.transfer_rates).copy()
            restart_state['ntransformations'] = legacy_state['counts']
            restart_state['num_indices'] = {}  # Mapping already verified above.
        self._validate_restart_model_state(restart_state)

        # Preserve authentic preceding sea-surface elevation across restart.
        # The first resumed step starts at an existing checkpoint, not a new
        # simulation origin.  Reuse the preceding saved output frame, never a
        # guessed eta=0 or an unverified resampled value. Missing history is
        # a restart error, not permission to invent a value.
        restart_previous_eta = None
        if keep_properties and self.get_config('drift:water_column_stretching'):
            if ('sea_surface_height' not in ds_for_seed or
                    'age_seconds' not in ds_for_seed):
                raise ValueError('Water-column-stretching restart requires saved sea-surface elevation and particle ages')
            total_frames = int(ds_for_seed.sizes.get('time', 0))
            tindex = (trajectory_time_index if trajectory_time_index >= 0
                      else total_frames + trajectory_time_index)
            if not 1 <= tindex < total_frames:
                raise ValueError('Water-column-stretching restart requires an authentic preceding output frame')
            active = np.asarray(ds_for_seed['age_seconds'].isel(time=tindex).values) >= 0
            restart_previous_eta = np.ma.asarray(
                ds_for_seed['sea_surface_height'].isel(time=tindex-1).values,
                dtype=float).filled(np.nan)[active].copy()
            if (not restart_previous_eta.size or
                    np.any(~np.isfinite(restart_previous_eta))):
                raise ValueError('Restart previous sea-surface elevation samples are missing or invalid')

        # Saved sediment-carrier diameter is persistent Lagrangian state.
        # This flag applies only while OpenDrift copies an existing checkpoint;
        # new seeding resolves sediment size using local bed-grain inputs.
        self._restoring_checkpoint_carriers = bool(keep_properties)
        try:
            super(ChemicalDrift, self).seed_from_dataset(
                ds_for_seed,
                trajectory_time_index=trajectory_time_index,
                time=time,
                keep_properties=keep_properties,
                **kwargs)
        finally:
            self._restoring_checkpoint_carriers = False

        self._restore_restart_model_state(restart_state)
        # Source-qualified wet-column restart must retain the original
        # floating-point coordinates through the OpenDrift new-seed scheduler,
        # whose default lon/lat storage is single precision.  The inputs are
        # the actual canonical trajectory terminal state, never a guess.
        if (keep_properties and self.get_config('drift:water_column_stretching')
                and all(name in ds_for_seed for name in sidecars)):
            active = (np.asarray(ds_for_seed['age_seconds']
                     .isel(time=tindex).values) >= 0)
            for name, sidecar in zip(('lon', 'lat'), sidecars):
                saved = np.asarray(ds_for_seed[sidecar].values,
                                   dtype=np.float64)[active].copy()
                if (saved.size != self.num_elements_scheduled() or
                        np.any(~np.isfinite(saved))):
                    raise ValueError('Exact checkpoint position misaligned')
                setattr(self.elements_scheduled, name, saved)
                if not np.array_equal(getattr(self.elements_scheduled, name), saved):
                    raise RuntimeError('Checkpoint position lost precision during seeding')
        if exact_mass is not None:
            if self.num_elements_scheduled() != len(exact_mass['identifiers']):
                raise ValueError('Mass checkpoint scheduled-particle count mismatch')
            new_ids = np.asarray(self.elements_scheduled.ID, dtype=np.int64)
            prior_ids = np.asarray(ds_for_seed.trajectory.values, dtype=np.int64)
            if not np.array_equal(prior_ids, exact_mass['identifiers']):
                raise ValueError('Mass checkpoint active-source IDs mismatch')
            # The checkpoint's own trajectory IDs authenticate saved *row
            # order*. Native restored IDs are deliberately renumbered and
            # need not equal them; no cross-restart ID mapping is retained.
            if len(np.unique(new_ids)) != len(new_ids):
                raise ValueError('Non-unique native restarted active IDs')
            for name, full in exact_mass['fields'].items():
                # Reassign *after* scheduler coercion.  LagrangianArray's
                # constructor intentionally builds float32 output elements.
                setattr(self.elements_scheduled, name, full.copy())
                restored = getattr(self.elements_scheduled, name)
                if restored.dtype != np.float64 or not np.array_equal(restored,full):
                    raise RuntimeError('Mass state lost exact precision: '+name)
            self._checkpoint_initial_mass_ug = exact_mass['initial']
            self._exact_mass_restart_expected = exact_mass
        if stranded_carry is not None:
            # Historical stranded particles are an inert mass aggregate only.
            self._checkpoint_carried_stranded = stranded_carry
            self._checkpoint_initial_mass_ug = stranded_carry['initial']
            self._checkpoint_inactive_generation = (
                max((r['generation'] for r in stranded_carry.get('records', ())),
                    default=-1) + 1)
        if restart_previous_eta is not None:
            if restart_previous_eta.size != self.num_elements_scheduled():
                raise ValueError('Saved sea-surface elevation count differs from restarted particles')
            self._restart_previous_sea_surface_height = restart_previous_eta
        # Restore only after the parent has completed native active-only
        # seeding.  This preserves the genuine next stochastic event stream;
        # renumbering the active elements remains OpenDrift's intended policy.
        if keep_properties and self.get_config('drift:water_column_stretching'):
            rng_checkpoint = self._read_numpy_random_checkpoint(
                ds_for_seed, trajectory_time_index)
            if rng_checkpoint is not None:
                np.random.set_state(rng_checkpoint)

    def update_previous_state(self):
        """Preserve authentic preceding sea-surface elevation for the first resumed step."""
        super(ChemicalDrift, self).update_previous_state()
        saved_eta = getattr(self, '_restart_previous_sea_surface_height', None)
        if saved_eta is None:
            return
        previous = getattr(self, 'environment_previous', None)
        if previous is None or 'sea_surface_height' not in previous:
            raise RuntimeError('Restart previous-environment buffer is missing')
        saved_eta = np.asarray(saved_eta, dtype=float)
        if (saved_eta.size != self.num_elements_active() or
                np.any(~np.isfinite(saved_eta))):
            raise ValueError('Restart sea-surface elevation history is invalid or misaligned')
        self.environment_previous = previous.copy(deep=True)
        self.environment_previous['sea_surface_height'].values[:] = saved_eta
        self._restart_first_step_with_saved_elevation = True
        self._restart_previous_sea_surface_height = None

    def seed_from_file(self, filename, trajectory_time_index=-1, time=None,
                       keep_properties=True, **kwargs):
        """Prepare ChemicalDrift while Config is mutable, then delegate file I/O."""
        self._prepare_restart_lifecycle()
        return super(ChemicalDrift, self).seed_from_file(
            filename,
            trajectory_time_index=trajectory_time_index,
            time=time,
            keep_properties=keep_properties,
            **kwargs)

    def seed_elements(self, *args, **kwargs):
        import numpy as np

        self._configure_element_type_from_config()
        # OpenDrift finalizes the environment when super().seed_elements()
        # is entered, so synchronize the active required-variable subset first.
        self._sync_required_variables_from_config()

        if hasattr(self, 'name_species') is False:
            self.init_species()
            self.init_transfer_rates()

        # Infer the particle count from OpenDrift coordinate/time semantics
        # before falling back to seed:number, including multi-particle restart
        # calls from seed_from_dataset() and seed_from_file().
        num_elements, inject_number = self._infer_seed_element_count(args, kwargs)
        if inject_number and 'number' not in kwargs:
            # Only inject when OpenDrift cannot infer the same count from its
            # own coordinate/time semantics (e.g. scalar coordinates plus a
            # per-element Chemical property array).
            kwargs['number'] = num_elements

        def _as_per_element_int_array(x, n, name):
            if x is None or np.isscalar(x):
                return None
            try:
                arr = np.asarray(x, dtype=int).ravel()
            except Exception as e:
                raise ValueError(f"Could not convert '{name}' to an int array: {e}")
            if arr.size != n:
                raise ValueError(
                    f"'{name}' length ({arr.size}) must equal number of elements ({n}).")
            return arr

        def _as_per_element_array(x, n, name):
            if x is None or np.isscalar(x):
                return None
            try:
                arr = np.asarray(x, dtype=float).ravel()
            except Exception as e:
                raise ValueError(f"Could not convert '{name}' to a float array: {e}")
            if arr.size != n:
                raise ValueError(
                    f"'{name}' length ({arr.size}) must equal number of elements ({n}).")
            return arr

        def _default_foc_from_specie(specie_arr):
            specie_arr = np.asarray(specie_arr, dtype=int).ravel()

            foc_spm = float(self.get_config('chemical:transformations:fOC_SPM'))
            foc_sed = float(self.get_config('chemical:transformations:fOC_sed'))

            if not np.isfinite(foc_spm) or not 0.0 < foc_spm <= 1.0:
                raise ValueError(
                    f"chemical:transformations:fOC_SPM must satisfy 0 < fOC <= 1, got {foc_spm}")
            if not np.isfinite(foc_sed) or not 0.0 < foc_sed <= 1.0:
                raise ValueError(
                    f"chemical:transformations:fOC_sed must satisfy 0 < fOC <= 1, got {foc_sed}")

            name_to_idx = {name: i for i, name in enumerate(self.name_species)}
            sediment_like_names = {
                "Sediment reversible",
                "Sediment slowly reversible",
                "Sediment buried",
                "Sediment irreversible",
            }
            sediment_like_idx = {name_to_idx[n] for n in sediment_like_names if n in name_to_idx}

            # Default for all non-sediment species in the water column
            foc_default = np.full(specie_arr.size, foc_spm, dtype=float)

            # Sediment species use sediment OC fraction
            if sediment_like_idx:
                sedmask = np.isin(specie_arr, list(sediment_like_idx))
                foc_default[sedmask] = foc_sed

            return foc_default

        def _default_critstress_from_specie(specie_arr):
            specie_arr = np.asarray(specie_arr, dtype=int).ravel()
            crit_default = np.ones(specie_arr.size, dtype=float)

            if (not self._legacy_sediment_exchange() and
                    self.get_config('chemical:sediment:use_critstress_heterogeneity')):
                name_to_idx = {name: i for i, name in enumerate(self.name_species)}
                sediment_like_names = {
                    "Sediment reversible",
                    "Sediment slowly reversible",
                    "Sediment buried",
                    "Sediment irreversible",
                }
                sediment_like_idx = {name_to_idx[n] for n in sediment_like_names if n in name_to_idx}

                if sediment_like_idx:
                    sedmask = np.isin(specie_arr, list(sediment_like_idx))
                    nsed = int(np.sum(sedmask))
                    if nsed > 0:
                        crit_default[sedmask] = self._sample_critstress_factor(nsed)

            return crit_default

        # Speciation handling
        if 'specie' in kwargs and kwargs['specie'] is not None:
            sp = kwargs['specie']

            if np.isscalar(sp):
                init_specie = np.full(num_elements, int(sp), dtype=int)
            else:
                init_specie = _as_per_element_int_array(sp, num_elements, "specie")
        else:
            # Ensure specie key doesn't accidentally influence downstream logic
            kwargs.pop('specie', None)

            # Config-driven initial partitioning
            particle_frac = kwargs.get('particle_fraction', self.get_config('seed:particle_fraction'))
            lmm_frac = kwargs.get('LMM_fraction', self.get_config('seed:LMM_fraction'))

            if not np.isclose(lmm_frac + particle_frac, 1.0, rtol=0, atol=1e-12):
                logger.error('Fraction does not sum up to 1: %s' % str(lmm_frac + particle_frac))
                logger.error('LMM fraction: %s ' % str(lmm_frac))
                logger.error('Particle fraction %s ' % str(particle_frac))
                raise ValueError(
                    'Illegal specie fraction combination : ' + str(lmm_frac) + ' ' + str(particle_frac))

            transfer_setup = self.get_config('chemical:transfer_setup')
            dissolved_idx = None
            particle_idx = None

            if lmm_frac > 0:
                if transfer_setup == 'Sandnesfj_Al':
                    if not hasattr(self, 'num_lmmcation'):
                        raise ValueError(
                            "Default seeding requires 'num_lmmcation' when "
                            "seed:LMM_fraction > 0 for transfer_setup='Sandnesfj_Al'. "
                            "Enable chemical:species:LMMcation or pass 'specie' explicitly.")
                    dissolved_idx = self.num_lmmcation
                else:
                    if not hasattr(self, 'num_lmm'):
                        raise ValueError(
                            "Default seeding requires 'num_lmm' when seed:LMM_fraction > 0. "
                            "Enable chemical:species:LMM or pass 'specie' explicitly.")
                    dissolved_idx = self.num_lmm

            if particle_frac > 0:
                if not hasattr(self, 'num_prev'):
                    raise ValueError(
                        "Default seeding requires 'num_prev' when seed:particle_fraction > 0. "
                        "Enable chemical:species:Particle_reversible or pass 'specie' explicitly.")
                particle_idx = self.num_prev

            init_specie = np.empty(num_elements, dtype=int)

            if lmm_frac == 1.0:
                init_specie[:] = dissolved_idx
            elif particle_frac == 1.0:
                init_specie[:] = particle_idx
            else:
                dissolved = np.random.rand(num_elements) < lmm_frac
                init_specie[dissolved] = dissolved_idx
                init_specie[~dissolved] = particle_idx

        if np.any(init_specie < 0) or np.any(init_specie >= len(self.name_species)):
            bad = init_specie[(init_specie < 0) | (init_specie >= len(self.name_species))][:5]
            raise ValueError(
                f"'specie' contains out-of-range indices. "
                f"Valid range is 0..{len(self.name_species)-1}. Examples: {bad.tolist()}")

        kwargs['specie'] = init_specie

        if logger.isEnabledFor(logging.DEBUG):
            counts = np.bincount(
                np.asarray(init_specie, dtype=np.int64),
                minlength=len(self.name_species),
            )
            logger.debug("Initial partitioning:")
            for i, sp_name in enumerate(self.name_species):
                logger.debug("%9s %3s %-24s", int(counts[i]), i, sp_name)

        # Diameter assignment: single authoritative Lagrangian size state.
        diam_in = kwargs.get('diameter', None)
        diam_arr = _as_per_element_array(diam_in, num_elements, 'diameter')
        dia_part = float(self.get_config('chemical:particle_diameter'))
        sigma_part_ln = float(self.get_config('chemical:particle_diameter_uncertainty'))

        init_diam = np.zeros(num_elements, dtype=float)
        name_to_idx = {name: i for i, name in enumerate(self.name_species)}
        particle_names = {
            'Particle reversible', 'Particle slowly reversible', 'Particle irreversible',
        }
        sediment_names = {
            'Sediment reversible', 'Sediment slowly reversible',
            'Sediment buried', 'Sediment irreversible',
        }
        doclike_names = {'Humic colloid', 'Polymer'}
        dissolved_names = {'LMM', 'LMMcation', 'LMManion', 'Colloid'}
        particle_idx = {name_to_idx[n] for n in particle_names if n in name_to_idx}
        sediment_idx = {name_to_idx[n] for n in sediment_names if n in name_to_idx}
        doclike_idx = {name_to_idx[n] for n in doclike_names if n in name_to_idx}
        dissolved_idx = {name_to_idx[n] for n in dissolved_names if n in name_to_idx}

        if particle_idx:
            mask_part = np.isin(init_specie, list(particle_idx))
            n_part = int(mask_part.sum())
            if n_part:
                if diam_arr is not None:
                    vals = np.asarray(diam_arr[mask_part], dtype=float).copy()
                    bad = (~np.isfinite(vals)) | (vals <= 0.0)
                    if np.any(bad):
                        vals[bad] = self._sample_lognormal_diameter(
                            median_diameter=dia_part,
                            sigma_ln=sigma_part_ln,
                            n=int(np.sum(bad)))
                    init_diam[mask_part] = vals
                else:
                    median = float(diam_in) if (diam_in is not None and np.isscalar(diam_in)) else dia_part
                    if not np.isfinite(median) or median <= 0.0:
                        raise ValueError('Particle seed diameter/median must be finite and > 0')
                    init_diam[mask_part] = self._sample_lognormal_diameter(
                        median_diameter=median,
                        sigma_ln=sigma_part_ln,
                        n=n_part)

        if sediment_idx:
            mask_sed = np.isin(init_specie, list(sediment_idx))
            if getattr(self, '_restoring_checkpoint_carriers', False):
                if diam_arr is None:
                    raise ValueError('Checkpoint missing persisted sediment diameter')
                saved = np.asarray(diam_arr[mask_sed], dtype=float)
                if np.any(~np.isfinite(saved) | (saved <= 0.0)):
                    raise ValueError('Invalid persisted sediment carrier diameter')
                init_diam[mask_sed] = saved
            else:
                # Fresh seeds retain the local bed-d50 resolution policy.
                init_diam[mask_sed] = -1.0

        # LMM/ionic dissolved/colloid and unaggregated DOC-like states are hard zero.
        if dissolved_idx:
            init_diam[np.isin(init_specie, list(dissolved_idx))] = 0.0
        if doclike_idx:
            init_diam[np.isin(init_specie, list(doclike_idx))] = 0.0

        kwargs['diameter'] = init_diam

        # f_OC assignment (respect explicit per-element values, but never keep <= 0)
        foc_in = kwargs.get("f_OC", None)
        foc_default = _default_foc_from_specie(init_specie)
        foc_arr = _as_per_element_array(foc_in, num_elements, "f_OC")

        if foc_arr is not None:
            foc_arr = np.asarray(foc_arr, dtype=float).copy()
            bad = (~np.isfinite(foc_arr)) | (foc_arr <= 0.0) | (foc_arr > 1.0)
            if np.any(bad):
                logger.warning(
                    "Replacing %s invalid f_OC values during seeding "
                    "with species-based defaults (fOC_SPM / fOC_sed).",
                    int(np.sum(bad)))
                foc_arr[bad] = foc_default[bad]
            kwargs["f_OC"] = foc_arr

        elif foc_in is not None and np.isscalar(foc_in):
            foc_scalar = float(foc_in)
            if (not np.isfinite(foc_scalar)) or not 0.0 < foc_scalar <= 1.0:
                logger.warning(
                    "Received scalar f_OC=%s during seeding; replacing with "
                    "species-based defaults (fOC_SPM / fOC_sed).",
                    foc_scalar)
                kwargs["f_OC"] = foc_default
            else:
                kwargs["f_OC"] = np.full(num_elements, foc_scalar, dtype=float)

        else:
            kwargs["f_OC"] = foc_default

        # Internal critical-stress factor has no role in LEGACY exchange.
        if self._legacy_sediment_exchange():
            kwargs['critstress_factor'] = np.ones(num_elements, dtype=float)
            super(ChemicalDrift, self).seed_elements(*args, **kwargs)
            return

        # critstress_factor assignment (respect explicit per-element values)
        crit_in = kwargs.get("critstress_factor", None)
        crit_default = _default_critstress_from_specie(init_specie)
        crit_arr = _as_per_element_array(crit_in, num_elements, "critstress_factor")

        if crit_arr is not None:
            crit_arr = np.asarray(crit_arr, dtype=float).copy()
            bad = (~np.isfinite(crit_arr)) | (crit_arr <= 0.0)
            if np.any(bad):
                logger.warning(
                    "Replacing %s non-positive/non-finite critstress_factor values during seeding "
                    "with 1.0 / sampled heterogeneity defaults.",
                    int(np.sum(bad)))
                crit_arr[bad] = crit_default[bad]
            kwargs["critstress_factor"] = crit_arr

        elif crit_in is not None and np.isscalar(crit_in):
            crit_scalar = float(crit_in)
            if (not np.isfinite(crit_scalar)) or (crit_scalar <= 0.0):
                logger.warning(
                    "Received scalar critstress_factor=%s during seeding; replacing with defaults.",
                    crit_scalar)
                kwargs["critstress_factor"] = crit_default
            else:
                kwargs["critstress_factor"] = np.full(num_elements, crit_scalar, dtype=float)

        else:
            kwargs["critstress_factor"] = crit_default

        super(ChemicalDrift, self).seed_elements(*args, **kwargs)

    ###########################################################################
    # Common helpers
    ###########################################################################

    def specie_num2name(self,num):
        return self.name_species[num]

    def specie_name2num(self,name):
        num = self.name_species.index(name)
        return num

    def _dbg_arr(self, name, arr, idx=None, max_items=20):
        '''
        Print an array for debug
        '''
        import numpy as np

        a = np.asarray(arr)
        if idx is not None:
            a = a[idx]

        flat = a.ravel()
        n = flat.size
        if n == 0:
            print(f"[DEBUG {name}: shape={a.shape}, n=0, sample=[]")
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(f"[DEBUG {name}: shape={a.shape}, n=0, sample=[]")
            return

        finite = np.isfinite(flat)
        if finite.any():
            vmin = np.nanmin(flat[finite])
            vmax = np.nanmax(flat[finite])
        else:
            vmin = "all_nonfinite"
            vmax = "all_nonfinite"

        head = flat[:max_items]
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"[DEBUG {name}: shape={a.shape}, n={n}, min={vmin}, max={vmax}, sample={head}")
        print(f"[DEBUG {name}: shape={a.shape}, n={n}, min={vmin}, max={vmax}, sample={head}")

    @staticmethod
    def _canonicalize_numerical_zero(value, *, atol):
        """Map only finite values inside an absolute zero band to exact zero.

        This helper deliberately performs no sign or domain validation. Callers
        retain their existing physical validation after canonicalization, so a
        materially negative value remains invalid. ``atol`` is absolute and
        quantity-specific; no relative tolerance is applied.
        """
        atol = float(atol)
        if not np.isfinite(atol) or atol < 0.0:
            raise ValueError(f"Numerical-zero atol must be finite and >= 0, got {atol}")
        arr = np.asarray(value, dtype=float).copy()
        finite = np.isfinite(arr)
        arr[finite & (np.abs(arr) <= atol)] = 0.0
        return arr

    @classmethod
    def _environment_input_policy(cls, name):
        """Return immutable-style metadata for a policy-managed environment field."""
        policy = cls.ENVIRONMENT_INPUT_POLICIES.get(name)
        return None if policy is None else dict(policy)

    @classmethod
    def _environment_missing_sentinel(cls, name):
        policy = cls.ENVIRONMENT_INPUT_POLICIES.get(name)
        return None if policy is None else float(policy['sentinel'])

    @classmethod
    def _policy_missing_mask(cls, name, values):
        """Return cells that represent an unresolved framework/reader gap.

        Exact finite sentinel equality is intentional. No magnitude or near-zero
        heuristic is used here, so missing-data handling cannot weaken the
        quantity-specific numerical-zero rules.
        """
        arr = np.asarray(values, dtype=float)
        policy = cls.ENVIRONMENT_INPUT_POLICIES.get(name)
        missing = ~np.isfinite(arr)
        if policy is not None:
            sentinel = float(policy['sentinel'])
            missing |= (arr == sentinel)
        return missing

    @classmethod
    def _decode_policy_missing(cls, name, values):
        arr = np.asarray(values, dtype=float).copy()
        missing = cls._policy_missing_mask(name, arr)
        if np.any(missing):
            arr[missing] = np.nan
        return arr

    @classmethod
    def _validate_environment_input_policies(cls):
        """Validate environment-policy categories, domains and missing-value sentinels."""
        allowed_policy = {'HARD', 'CONFIG', 'DERIVED', 'CONDITIONAL', 'LOCAL_REJECT'}
        allowed_domain = {'GT_ZERO', 'GE_ZERO', 'BEARING', 'SIGNED',
                          'POSITIVE_FRACTION'}
        for name, spec in cls.ENVIRONMENT_INPUT_POLICIES.items():
            if spec.get('policy') not in allowed_policy:
                raise RuntimeError(f'Invalid environment policy for {name}: {spec.get("policy")!r}')
            domain = spec.get('domain')
            if domain not in allowed_domain:
                raise RuntimeError(f'Invalid environment domain for {name}: {domain!r}')
            sentinel = float(spec.get('sentinel'))
            if not np.isfinite(sentinel):
                raise RuntimeError(f'Environment sentinel for {name} must be finite.')
            if domain in ('GT_ZERO', 'POSITIVE_FRACTION') and sentinel > 0.0:
                raise RuntimeError(f'Environment sentinel for {name} collides with valid >0 domain.')
            if domain == 'GE_ZERO' and sentinel >= 0.0:
                raise RuntimeError(f'Environment sentinel for {name} collides with valid >=0 domain.')
            if domain == 'BEARING' and 0.0 <= sentinel <= 360.0:
                raise RuntimeError(f'Environment sentinel for {name} collides with bearing domain.')
            if domain == 'SIGNED' and sentinel != cls._ENV_SIGNED_VECTOR_SENTINEL:
                raise RuntimeError(f'Signed-vector sentinel mismatch for {name}.')
        return True

    @classmethod
    def _validate_environment_data_quality_policies(cls):
        """Validate complete reporting coverage without changing physics."""
        declared = set(cls.required_variables)
        covered = set(cls.ENVIRONMENT_DATA_QUALITY_POLICIES)
        missing = sorted(declared - covered)
        extra = sorted(covered - declared)
        if missing or extra:
            raise RuntimeError(
                'Environment data-quality policy coverage mismatch; '
                f'missing={missing}, extra={extra}.')
        allowed_policy = {
            'HARD', 'DEFAULT', 'CONFIG', 'DERIVED', 'CONDITIONAL',
            'LOCAL_REJECT', 'OPTIONAL_SOURCE_LOCAL_REJECT'}
        allowed_domain = {'FINITE', 'GT_ZERO', 'GE_ZERO', 'BEARING', 'SIGNED',
                          'UNIT_INTERVAL', 'ENVIRONMENT_PH', 'ENVIRONMENT_RANGE', 'POSITIVE_FRACTION'}
        for name, spec in cls.ENVIRONMENT_DATA_QUALITY_POLICIES.items():
            if spec.get('policy') not in allowed_policy:
                raise RuntimeError(
                    f'Invalid data-quality policy for {name}: '
                    f'{spec.get("policy")!r}')
            if spec.get('domain') not in allowed_domain:
                raise RuntimeError(
                    f'Invalid data-quality domain for {name}: '
                    f'{spec.get("domain")!r}')
            if spec.get('mechanism') == 'SENTINEL':
                sentinel_policy = cls.ENVIRONMENT_INPUT_POLICIES.get(name)
                if sentinel_policy is None:
                    raise RuntimeError(
                        f'Sentinel reporting policy for {name} has no input policy.')
                if float(spec['sentinel']) != float(sentinel_policy['sentinel']):
                    raise RuntimeError(
                        f'Report/input sentinel mismatch for {name}.')
        return True

    def _data_quality_enabled(self):
        try:
            return bool(self.get_config('chemical:environment:data_quality_report'))
        except (KeyError, ValueError, AttributeError):
            return False

    def _data_quality_time_string(self):
        value = getattr(self, 'time', None)
        if value is None:
            return None
        try:
            return value.isoformat()
        except AttributeError:
            return str(value)

    def _data_quality_config_value(self, policy):
        key = policy.get('config_key')
        if not key:
            return None
        try:
            value = self.get_config(key)
        except (KeyError, ValueError, AttributeError):
            return None
        if isinstance(value, np.generic):
            value = value.item()
        return value

    def _initialize_data_quality_report(self):
        """Initialize bounded-memory environment-input quality accounting."""
        if not self._data_quality_enabled():
            self._environment_data_quality = None
            self._data_quality_last_scan_key = None
            return None

        self._validate_environment_data_quality_policies()
        variables = {}
        active = getattr(self, 'required_variables', {}) or {}
        for name in sorted(active):
            policy = self.ENVIRONMENT_DATA_QUALITY_POLICIES[name]
            sentinel = policy.get('sentinel')
            variables[name] = {
                'policy': policy['policy'],
                'domain': policy['domain'],
                'mechanism': policy.get('mechanism'),
                'sentinel': None if sentinel is None else float(sentinel),
                'zero_is_physical': bool(policy.get('zero_is_physical', False)),
                'config_key': policy.get('config_key'),
                'config_value': self._data_quality_config_value(policy),
                'default_value': policy.get('fallback'),
                'resolution': policy.get('resolution', policy['policy']),
                'source_required_pre_run': bool(
                    policy.get('source_required_pre_run', False)),
                'warn_on_fallback': bool(policy.get('warn_on_fallback', True)),
                'evaluated': 0,
                'reader_valid': 0,
                'constant_valid': 0,
                'reader_valid_zero': 0,
                'reader_missing': 0,
                'reader_invalid': 0,
                'no_reader_evaluated': 0,
                'fallback_used': 0,
                'default_fallback': 0,
                'config_fallback': 0,
                'derived_fallback': 0,
                'mode_dependent_fallback': 0,
                'source_gap_fallback': 0,
                'no_source_fallback': 0,
                'optional_not_provided': 0,
                'conditional_problem': 0,
                'conditional_unused': 0,
                'hard_missing': 0,
                'unresolved': 0,
                'profile_evaluated': 0,
                'profile_reader_valid': 0,
                'profile_constant_valid': 0,
                'profile_fallback_used': 0,
                'profile_hard_missing': 0,
                'steps_evaluated': 0,
                'steps_with_problem': 0,
                'max_problem_fraction': 0.0,
                'warning_steps': 0,
                'first_problem_time': None,
                'last_problem_time': None,
                'shape_errors': 0,
                'first_warning_time': None,
                'last_warning_time': None,
            }
            if policy['domain'] == 'ENVIRONMENT_PH':
                variables[name].update(
                    environmental_ph_limits=list(self._environment_ph_bounds(name)),
                    effective_fallback=self._environment_ph_fallback(name),
                    ph_resample_batches=0, ph_resample_evaluated=0,
                    ph_resample_warning_batches=0,
                    profile_reader_invalid=0, profile_reader_missing=0)
            elif policy['domain'] == 'ENVIRONMENT_RANGE':
                variables[name]['environmental_limits'] = list(ENVIRONMENT_RANGES[name])
        self._environment_data_quality = {
            'schema_version': 2,
            'status': 'RUNNING',
            'start_model_time': self._data_quality_time_string(),
            'end_model_time': None,
            'variables': variables,
            'source_relationships': {
                'wave_spectrum_family': {
                    'family': self._wave_spectrum_family(),
                    'height_variable': self._resolved_wave_forcing_names()['height'],
                    'period_variable': self._resolved_wave_forcing_names()['period'],
                    'to_direction_variable': self._resolved_wave_forcing_names()['to_direction'],
                    'from_direction_variable': self._resolved_wave_forcing_names()['from_direction'],
                    'Hs_period_atomic': True,
                    'cross_family_pairing_allowed': False,
                },
                'directional_other_stress_pair': {
                    'members': [
                        'x_sea_floor_other_stress',
                        'y_sea_floor_other_stress',
                    ],
                    'atomic': True,
                    'missing_partner_is_error': True,
                    'status': getattr(
                        self, '_other_stress_source_pair_status',
                        'NOT_EVALUATED'),
                },
            },
            'virtual_outcomes': {},
            'summary': {},
            'warnings': [],
        }
        self._data_quality_last_scan_key = None
        self._data_quality_conditional_seen = {}
        self._data_quality_finalized = False
        return self._environment_data_quality

    def _data_quality_raw_array(self, name, idx=None):
        """Return raw environment values without decoding policy sentinels."""
        if idx is None:
            try:
                n = int(self.num_elements_active())
            except Exception:
                n = 0
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
            n = idx.size

        env = getattr(self, 'environment', None)
        raw = getattr(env, name, None) if env is not None else None
        if raw is None:
            return np.full(n, np.nan, dtype=float), False

        arr = np.ma.asarray(raw, dtype=float).filled(np.nan)
        if arr.ndim == 0 or arr.size == 1:
            return np.full(n, float(arr.reshape(-1)[0]), dtype=float), True

        try:
            total = int(self.num_elements_active())
        except Exception:
            total = arr.size
        if arr.ndim != 1 or arr.size != total:
            return np.full(n, np.nan, dtype=float), False
        if idx is None:
            return np.asarray(arr, dtype=float).copy(), True
        return np.asarray(arr, dtype=float)[idx].copy(), True

    def _environment_provenance_array(self, name, idx=None):
        """Return current-step Environment provenance aligned with elements."""
        manager = getattr(self, 'env', None)
        getter = getattr(manager, 'get_last_environment_provenance', None)
        if getter is None:
            return None
        values = getter(name, copy=False)
        if values is None:
            return None
        values = np.asarray(values, dtype=np.uint8)
        try:
            n = int(self.num_elements_active())
        except Exception:
            n = values.size
        if values.ndim != 1 or values.size != n:
            return None
        if idx is None:
            return values
        idx = np.asarray(idx, dtype=np.int64).ravel()
        return values[idx]

    def _environment_source_available(self, name):
        manager = getattr(self, 'env', None)
        mapping = getattr(manager, 'last_environment_source_available', None)
        if isinstance(mapping, dict) and name in mapping:
            return bool(mapping[name])
        return self._has_explicit_environment_source(name)

    def _environment_fallback_used_mask(self, name, idx=None):
        """Return cells filled by OpenDrift fallback, or None if unavailable."""
        provenance = self._environment_provenance_array(name, idx=idx)
        manager = getattr(self, 'env', None)
        fallback_code = getattr(manager, 'PROVENANCE_FALLBACK', None)
        if provenance is None or fallback_code is None:
            return None
        return provenance == fallback_code

    def _data_quality_normalize_values(self, name, values):
        """Apply only the same quantity-specific numerical-zero normalization used by physics."""
        out = np.asarray(values, dtype=float).copy()
        zero_atol = {
            'sea_floor_current_stress': self._BED_STRESS_ZERO_ATOL_PA,
            'sea_floor_wave_stress': self._BED_STRESS_ZERO_ATOL_PA,
            'x_sea_floor_other_stress': self._BED_STRESS_ZERO_ATOL_PA,
            'y_sea_floor_other_stress': self._BED_STRESS_ZERO_ATOL_PA,
            'sea_floor_resuspension_critstress': self._BED_STRESS_ZERO_ATOL_PA,
            'active_sediment_layer_thickness': self._SED_LENGTH_ZERO_ATOL_M,
            'sediment_oxygen_penetration_depth': self._SED_LENGTH_ZERO_ATOL_M,
            'sediment_oxygen_reactivity_transition_depth': self._SED_LENGTH_ZERO_ATOL_M,
            'sediment_oxygen_consumption_rate': self._SED_O2_RATE_ZERO_ATOL_MMOL_M3_S,
            'sediment_oxygen_consumption_rate_upper': self._SED_O2_RATE_ZERO_ATOL_MMOL_M3_S,
            'sediment_oxygen_consumption_rate_lower': self._SED_O2_RATE_ZERO_ATOL_MMOL_M3_S,
            'benthic_oxygen_flux': self._SED_O2_FLUX_ZERO_ATOL_MMOL_M2_S,
            'sediment_bioirrigation_alpha0': self._SED_BIOIRRIGATION_RATE_ZERO_ATOL_S_1,
        }.get(name)
        if zero_atol is not None:
            sentinel_mask = self._policy_missing_mask(name, out)
            candidate = ~sentinel_mask
            if np.any(candidate):
                out[candidate] = self._canonicalize_numerical_zero(
                    out[candidate], atol=zero_atol)
        if name in (
                'sea_surface_wave_to_direction', 'sea_surface_wave_from_direction',
                'sea_surface_wind_wave_to_direction',
                'sea_surface_wind_wave_from_direction'):
            missing = self._policy_missing_mask(name, out)
            finite = np.isfinite(out) & ~missing
            atol = self._WAVE_BEARING_BOUNDARY_ATOL_DEG
            low = finite & (out < 0.0) & (out >= -atol)
            high = finite & (out > 360.0) & (out <= 360.0 + atol)
            out[low] = 0.0
            out[high] = 360.0
        return out

    # Only ordinary fallback-enabled environmental inputs. Sediment maps,
    # directional quantities and special wave/ice contracts are not included.
    _NONNEGATIVE_ENVIRONMENT = frozenset((
        'doc', 'spm', 'sea_water_salinity', 'ocean_mixed_layer_thickness',
        'solar_irradiance', 'ocean_vertical_diffusivity', 'horizontal_diffusivity',
        'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water',
        'mole_concentration_of_phytoplankton_expressed_as_carbon_in_sea_water'))

    def _validate_nonnegative_environment_config(self):
        for name in sorted(self._NONNEGATIVE_ENVIRONMENT & self.required_variables.keys()):
            for kind in ('fallback', 'constant'):
                value = self.get_config(f'environment:{kind}:{name}')
                if kind == 'constant' and value is None:
                    continue
                if value is None or not np.isfinite(value) or value < 0.0:
                    raise ValueError(f'Invalid environmental {kind} for {name}: {value}')

    @staticmethod
    def _nonnegative_invalid(values):
        raw = np.ma.asarray(values)
        data = np.asarray(raw.data)
        bad = ~np.isfinite(data) | (data < 0.0)
        if raw.mask is not np.ma.nomask:
            bad |= raw.mask
        return bad

    def _resolve_nonnegative_environment(self, name, values, codes=None):
        """Ordinary retrieval only; do not use for source-qualified samples."""
        bad = self._nonnegative_invalid(values)
        if not np.any(bad):
            return values, codes
        fallback = self.get_config(f'environment:fallback:{name}')
        if fallback is None or not np.isfinite(fallback) or fallback < 0.0:
            raise ValueError(f'Invalid environmental fallback for {name}: {fallback}')
        raw = np.ma.asarray(values)
        resolved = np.asarray(raw.data, dtype=float).copy()
        resolved[bad] = fallback
        if codes is not None:
            codes = np.asarray(codes, dtype=np.uint8).copy()
            if codes.shape != resolved.shape:
                raise RuntimeError(f'{name} values/provenance misaligned')
            codes[bad] = self.env.PROVENANCE_FALLBACK
        return resolved, codes

    def _note_nonnegative_resolution(self, name, raw, codes, *, profile=False):
        """Record actual model-level substitutions, not numerical fallback equality."""
        report = getattr(self, '_environment_data_quality', None)
        if not report or name not in report['variables']:
            return
        rec = report['variables'][name]
        bad = self._nonnegative_invalid(raw)
        key = 'profile_invalid_substitutions' if profile else 'invalid_substitutions'
        rec[key] = rec.get(key, 0) + int(np.count_nonzero(bad))
        if profile:
            return  # The existing raw profile scan counts resolved provenance.
        if codes is not None:
            bad &= np.asarray(codes) != self.env.PROVENANCE_FALLBACK
        count = int(np.count_nonzero(bad))
        fallback = self.get_config(f'environment:fallback:{name}')
        key = ('default_fallback' if fallback == self.ENVIRONMENT_DATA_QUALITY_POLICIES[name]['fallback']
               else 'config_fallback')
        rec[key] += count
        rec['fallback_used'] += count

    def _resolve_current_nonnegative_environment(self):
        """Resolve scalar and returned profile cells, preserving valid arrays."""
        self._nonnegative_recovered_missing = None
        manager = getattr(self, 'env', None)
        environment = getattr(self, 'environment', None)
        profiles = getattr(self, 'environment_profiles', None)
        for name in sorted(self._NONNEGATIVE_ENVIRONMENT & self.required_variables.keys()):
            if not hasattr(environment, name):
                continue
            raw = getattr(environment, name)
            bad = self._nonnegative_invalid(raw)
            if name == 'sea_water_salinity' and np.any(bad):
                # Preserve the approved strict, selected dissolved-metal Kd domain.
                if (self.get_config('chemical:transfer_setup') == 'metals' and
                        self.get_config('chemical:dynamic_partitioning') and
                        self.get_config('chemical:transformations:S0') > 0):
                    selected = np.asarray(self.elements.specie) == self.num_lmm
                    self._validate_array_param('Metal Kd correction salinity',
                        np.ma.asarray(raw, dtype=float).filled(np.nan)[selected], ge=0.0)
            for source, provenance, profile in (
                (environment, getattr(manager, 'last_environment_provenance', {}), False),
                (profiles, getattr(manager, 'last_environment_profile_provenance', {}), True)):
                if profile and (source is None or name not in source):
                    continue
                raw = source[name] if profile else getattr(source, name)
                codes = provenance.get(name)
                resolved, updated = self._resolve_nonnegative_environment(name, raw, codes)
                if resolved is raw:
                    continue
                if not profile and isinstance(environment, np.recarray):
                    dtype = environment.dtype.fields[name][0]
                    if np.issubdtype(dtype, np.floating) and np.any(resolved > np.finfo(dtype).max):
                        raise ValueError(f'Environmental fallback for {name} is not representable in {dtype}')
                self._note_nonnegative_resolution(name, raw, codes, profile=profile)
                if profile:
                    source[name] = resolved
                else:
                    missing = ~np.isfinite(np.ma.asarray(raw, dtype=float).filled(np.nan))
                    if np.any(missing):
                        prior = self._nonnegative_recovered_missing
                        self._nonnegative_recovered_missing = missing if prior is None else prior | missing
                    setattr(source, name, resolved)
                if updated is not None:
                    provenance[name] = updated

    def _resolved_nonnegative_missing_mask(self, missing, *, deferred=()):
        """Clear only aggregate flags proved recovered or safe to defer.

        Nonnegative fallback recovery and process-specific deferral both need
        aligned, qualified values for every unrelated required field.
        A deferred hard gap must be handled by its process eligibility check.
        """
        missing = np.asarray(missing, dtype=bool).copy()
        if not np.any(missing):
            return missing
        recovered = getattr(self, '_nonnegative_recovered_missing', None)
        recovered = (np.asarray(recovered, dtype=bool)
                     if np.shape(recovered) == missing.shape else np.zeros_like(missing))
        if not deferred and not np.any(missing & recovered):
            return missing
        qualified = missing.copy()
        deferred_gap = np.zeros_like(missing)
        manager = self.env
        for name in self.required_variables:
            values = np.ma.asarray(getattr(self.environment, name, None), dtype=float).filled(np.nan)
            codes = self._environment_provenance_array(name)
            if codes is None or codes.shape != missing.shape or values.shape != missing.shape:
                return missing
            resolved = np.isfinite(values) & np.isin(codes, (
                manager.PROVENANCE_READER, manager.PROVENANCE_CONSTANT,
                manager.PROVENANCE_FALLBACK))
            if name in deferred:
                gap = codes == manager.PROVENANCE_HARD_MISSING
                deferred_gap |= gap
                resolved |= gap
            qualified &= resolved
        missing[qualified & (recovered | deferred_gap)] = False
        return missing

    def _note_nonnegative_source_rejection(self, name, values, reject):
        """Keep strict sampled-source failures separate from ordinary fallbacks."""
        if name not in self._NONNEGATIVE_ENVIRONMENT:
            return
        report = getattr(self, '_environment_data_quality', None)
        if not report or name not in report['variables']:
            return
        rec = report['variables'][name]
        rec['source_sample_rejected'] = rec.get('source_sample_rejected', 0) + int(np.count_nonzero(reject))
        invalid = self._nonnegative_invalid(values)
        rec['source_sample_invalid_rejected'] = rec.get('source_sample_invalid_rejected', 0) + int(np.count_nonzero(reject & invalid))

    def _vertical_diffusivity_source_coverage(self):
        """Identify supplied profile columns independently of fallback equality.

        OceanDrift's legacy numeric availability test cannot distinguish a
        supplied zero from the configured zero fallback. Return None if no
        provenance is available, preserving the inherited legacy behavior.
        """
        name = 'ocean_vertical_diffusivity'
        manager = self.env
        codes = getattr(manager, 'last_environment_profile_provenance', {}).get(name)
        if codes is None:
            return None
        profile = self.environment_profiles[name]
        codes = np.asarray(codes)
        if codes.shape != np.shape(profile):
            raise RuntimeError(f'{name} profile/provenance misaligned')
        supplied = (codes == manager.PROVENANCE_READER) | (codes == manager.PROVENANCE_CONSTANT)
        return np.any(supplied & ~self._nonnegative_invalid(profile), axis=0)

    def _environment_ph_bounds(self, name):
        prefix = self.ENVIRONMENT_DATA_QUALITY_POLICIES[name]['ph_config_prefix']
        try:
            return environment_range_bounds((prefix + '_min', prefix + '_max'), self.get_config)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'Invalid environmental pH limits for {name}') from exc

    def _environment_ph_valid_mask(self, name, data):
        return environment_range_valid(data, self._environment_ph_bounds(name))

    def _environment_ph_fallback(self, name):
        return self.get_config(f'environment:fallback:{name}')

    def _validate_environment_ph_config(self):
        """Reject invalid bounded environmental configurations before sampling."""
        for name in self.required_variables:
            is_ph = self.ENVIRONMENT_DATA_QUALITY_POLICIES.get(name, {}).get('domain') == 'ENVIRONMENT_PH'
            if is_ph:
                lo, hi = self._environment_ph_bounds(name)
                if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi <= 14):
                    raise ValueError(f'Invalid environmental pH limits for {name}: {lo}, {hi}')
            elif name in ENVIRONMENT_RANGES:
                lo, hi = ENVIRONMENT_RANGES[name]
            else:
                continue
            for kind in ('fallback', 'constant'):
                value = self.get_config(f'environment:{kind}:{name}')
                if value is None and (kind == 'constant' or name == 'sea_water_temperature'):
                    continue
                if value is None or not environment_range_valid(value, (lo, hi)):
                    label = 'pH ' if is_ph else ''
                    raise ValueError(f'Invalid environmental {label}{kind} for {name}: {value}')

    def _resolve_environment_ph(self, name, values, codes=None):
        """Resolve retrieved environmental pH, without querying any reader.

        Use the same environmental domain as reporting; do not modify the
        supplied array or the mathematical reaction helpers.
        """
        raw = np.ma.asarray(values)
        data = np.asarray(raw.data)
        bad = ~self._environment_ph_valid_mask(name, data)
        if raw.mask is not np.ma.nomask:
            bad |= raw.mask
        if not np.any(bad):
            return values, codes
        fallback = self._environment_ph_fallback(name)
        if fallback is None or not self._environment_ph_valid_mask(name, fallback):
            raise ValueError(f'Invalid environmental pH fallback for {name}: {fallback}')
        resolved = np.asarray(data, dtype=float).copy()
        resolved[bad] = fallback
        if codes is not None:
            codes = np.asarray(codes, dtype=np.uint8).copy()
            codes[bad] = self.env.PROVENANCE_FALLBACK
        return resolved, codes

    def _resolve_current_environment_ph(self):
        """Resolve ordinary samples and diagnostic profiles after the raw scan."""
        for name in ('sea_water_ph_reported_on_total_scale', 'pH_sediment'):
            if (name not in getattr(self, 'required_variables', {}) or
                    not hasattr(getattr(self, 'environment', None), name)):
                continue
            manager = self.env
            raw = getattr(self.environment, name)
            provenance = manager.last_environment_provenance
            values, codes = self._resolve_environment_ph(name, raw, provenance.get(name))
            if values is not raw:
                setattr(self.environment, name, values)
                if codes is not None:
                    provenance[name] = codes
            profiles = getattr(self, 'environment_profiles', None)
            if profiles is not None and name in profiles:
                provenance = manager.last_environment_profile_provenance
                raw = profiles[name]
                values, codes = self._resolve_environment_ph(name, raw, provenance.get(name))
                if values is not raw:
                    profiles[name] = values
                    if codes is not None:
                        provenance[name] = codes

    def _data_quality_masks(self, name, values):
        raw = np.asarray(values, dtype=float)
        policy = self.ENVIRONMENT_DATA_QUALITY_POLICIES[name]
        input_policy = self.ENVIRONMENT_INPUT_POLICIES.get(name)
        missing = ~np.isfinite(raw)
        if input_policy is not None:
            missing |= self._policy_missing_mask(name, raw)
        values = self._data_quality_normalize_values(name, raw)
        candidate = ~missing & np.isfinite(values)
        domain = policy['domain']
        if domain in ('FINITE', 'SIGNED'):
            valid = candidate
        elif domain == 'GT_ZERO':
            valid = candidate & (values > 0.0)
        elif domain == 'GE_ZERO':
            valid = candidate & (values >= 0.0)
        elif domain == 'POSITIVE_FRACTION':
            valid = candidate & (values > 0.0) & (values <= 1.0)
        elif domain == 'BEARING':
            valid = candidate & (values >= 0.0) & (values <= 360.0)
        elif domain == 'UNIT_INTERVAL':
            valid = candidate & (values >= 0.0) & (values <= 1.0)
        elif domain == 'ENVIRONMENT_PH':
            valid = candidate & self._environment_ph_valid_mask(name, values)
        elif domain == 'ENVIRONMENT_RANGE':
            valid = candidate & environment_range_valid(values, ENVIRONMENT_RANGES[name])
        else:
            valid = np.zeros(values.shape, dtype=bool)
        invalid = ~missing & ~valid
        physical_zero = (
            valid & bool(policy.get('zero_is_physical', False)) & (values == 0.0)
        )
        return missing, invalid, valid, physical_zero

    def _data_quality_resolution_counts(
            self, name, fallback_count=0, invalid_count=0, source_available=True):
        fallback_count = int(fallback_count)
        invalid_count = int(invalid_count)
        if fallback_count <= 0 and invalid_count <= 0:
            return
        report = getattr(self, '_environment_data_quality', None)
        if not report or name not in report['variables']:
            return
        rec = report['variables'][name]
        policy = self.ENVIRONMENT_DATA_QUALITY_POLICIES[name]
        policy_name = policy['policy']
        mode = policy.get('resolution', policy_name)

        if policy_name == 'OPTIONAL_SOURCE_LOCAL_REJECT' and not source_available:
            rec['optional_not_provided'] += fallback_count
            return

        total = fallback_count + invalid_count
        if policy_name == 'DEFAULT':
            if policy['domain'] == 'ENVIRONMENT_PH':
                key = ('default_fallback' if self._environment_ph_fallback(name)
                       == policy['fallback'] else 'config_fallback')
                rec[key] += total
                rec['fallback_used'] += total
            elif policy['domain'] == 'ENVIRONMENT_RANGE':
                key = ('default_fallback' if self.get_config(f'environment:fallback:{name}')
                       == policy['fallback'] else 'config_fallback')
                rec[key] += fallback_count
                rec['fallback_used'] += fallback_count
                rec['hard_missing'] += invalid_count
            else:
                key = 'default_fallback'
                if name in self._NONNEGATIVE_ENVIRONMENT:
                    try:
                        fallback = self.get_config(f'environment:fallback:{name}')
                    except (KeyError, ValueError, AttributeError):
                        fallback = policy['fallback']
                    if fallback != policy['fallback']:
                        key = 'config_fallback'
                rec[key] += fallback_count
                rec['fallback_used'] += fallback_count
                if policy.get('source_required_pre_run', False):
                    # Mandatory wave inputs can still have unresolved local gaps.
                    rec['hard_missing'] += invalid_count
        elif policy_name == 'CONFIG' or mode == 'CONFIG':
            if name in ('sea_floor_permeability', 'sediment_bioirrigation_alpha0'):
                value = float(self.get_config(policy['config_key']))
                if (not np.isfinite(value) or value < 0.0 or
                        (name == 'sea_floor_permeability' and value == 0.0)):
                    # A disabled fallback is not a resolved observation.
                    rec['unresolved'] += total
                    return
            rec['config_fallback'] += total
            rec['fallback_used'] += total
        elif mode == 'CONFIG_THEN_DERIVED':
            value = self._data_quality_config_value(policy)
            try:
                use_config = np.isfinite(float(value)) and float(value) > 0.0
            except (TypeError, ValueError):
                use_config = False
            key = 'config_fallback' if use_config else 'derived_fallback'
            rec[key] += total
            rec['fallback_used'] += total
        elif mode == 'MODE_DEPENDENT':
            rec['mode_dependent_fallback'] += total
            rec['fallback_used'] += total
        elif policy_name == 'DERIVED' or mode == 'DERIVED':
            rec['derived_fallback'] += total
            rec['fallback_used'] += total
        elif policy_name in ('HARD', 'LOCAL_REJECT',
                             'OPTIONAL_SOURCE_LOCAL_REJECT'):
            rec['hard_missing'] += total
        elif policy_name == 'CONDITIONAL':
            rec['conditional_problem'] += total

    def _data_quality_scan_step(self, *, ph_sample=None):
        """Scan raw ordinary inputs once, or one independently retrieved pH sample."""
        if not self._data_quality_enabled():
            return
        if getattr(self, '_environment_data_quality', None) is None:
            self._initialize_data_quality_report()
        report = getattr(self, '_environment_data_quality', None)
        if not report:
            return
        n = int(self.num_elements_active())
        scan_key = (self._data_quality_time_string(), n)
        if ph_sample is None:
            if scan_key == getattr(self, '_data_quality_last_scan_key', None):
                return
            self._data_quality_last_scan_key = scan_key
            self._data_quality_conditional_seen = {}
        now = self._data_quality_time_string()
        warn_fraction = float(self.get_config(
            'chemical:environment:data_quality_warn_fraction'))
        abort_fraction = float(self.get_config(
            'chemical:environment:data_quality_abort_fraction'))
        log_mode = self.get_config('chemical:environment:data_quality_log_level')

        manager = getattr(self, 'env', None)
        reader_code = getattr(manager, 'PROVENANCE_READER', None)
        constant_code = getattr(manager, 'PROVENANCE_CONSTANT', None)
        fallback_code = getattr(manager, 'PROVENANCE_FALLBACK', None)
        hard_code = getattr(manager, 'PROVENANCE_HARD_MISSING', None)

        for name, rec in report['variables'].items():
            if ph_sample is None:
                raw, shape_ok = self._data_quality_raw_array(name)
                if not shape_ok:
                    rec['shape_errors'] += 1
                provenance = self._environment_provenance_array(name)
            else:
                sample_name, raw, provenance = ph_sample[:3]
                if name != sample_name:
                    continue
                raw = np.ma.asarray(raw, dtype=float).filled(np.nan)
                rec['ph_resample_batches'] += 1
                rec['ph_resample_evaluated'] += int(raw.size)
            is_ph = rec['domain'] == 'ENVIRONMENT_PH'
            is_range = rec['domain'] == 'ENVIRONMENT_RANGE'
            resolved_domain = is_ph or is_range or name in self._NONNEGATIVE_ENVIRONMENT
            rejected = (ph_sample[3] if ph_sample is not None and len(ph_sample) > 3 else
                        (getattr(manager, 'last_environment_invalid', None) or {}).get((name, False)))
            if rejected is None:
                rejected = False
            elif np.shape(rejected) != raw.shape:
                raise RuntimeError(f'{name} source rejection mask misaligned')
            rejected_count = int(np.count_nonzero(rejected))
            missing, invalid, valid, physical_zero = self._data_quality_masks(name, raw)
            source_available = self._environment_source_available(name)

            if provenance is not None and all(
                    code is not None for code in
                    (reader_code, constant_code, fallback_code, hard_code)):
                from_reader = provenance == reader_code
                from_constant = provenance == constant_code
                from_fallback = provenance == fallback_code
                hard_missing = provenance == hard_code
                supplied = from_reader | from_constant
                supplied_valid = supplied & valid
                supplied_invalid = supplied & invalid
                supplied_missing = supplied & missing if resolved_domain else False
                supplied_missing_count = int(np.count_nonzero(supplied_missing)) if resolved_domain else 0
                fallback_count = int(np.count_nonzero(from_fallback))
                hard_count = int(np.count_nonzero(hard_missing))
                invalid_count = int(np.count_nonzero(supplied_invalid))

                rec['reader_valid'] += int(np.count_nonzero(from_reader & valid))
                rec['constant_valid'] += int(np.count_nonzero(from_constant & valid))
                rec['reader_valid_zero'] += int(np.count_nonzero(
                    supplied_valid & physical_zero))
                rec['reader_invalid'] += invalid_count + rejected_count
                if source_available:
                    rec['reader_missing'] += fallback_count + hard_count + supplied_missing_count - rejected_count
                    rec['source_gap_fallback'] += fallback_count + supplied_missing_count - int(np.count_nonzero(rejected & from_fallback))
                else:
                    rec['no_reader_evaluated'] += int(raw.size)
                    rec['no_source_fallback'] += fallback_count

                self._data_quality_resolution_counts(
                    name, fallback_count=fallback_count,
                    invalid_count=invalid_count + hard_count + supplied_missing_count,
                    source_available=source_available)

                policy = self.ENVIRONMENT_DATA_QUALITY_POLICIES[name]
                optional_absent = (
                    policy['policy'] == 'OPTIONAL_SOURCE_LOCAL_REJECT'
                    and not source_available)
                if optional_absent:
                    problem = supplied_invalid
                else:
                    problem = supplied_invalid | supplied_missing | from_fallback | hard_missing
                warning_problem = supplied_invalid | supplied_missing | hard_missing | rejected
                if bool(policy.get('warn_on_fallback', True)) and not optional_absent:
                    warning_problem |= from_fallback
            else:
                # Backward-compatible fallback for lightweight test doubles or
                # older Environment objects without provenance support. Sentinel
                # policies remain unambiguous; fixed defaults cannot be inferred
                # from numerical equality and are therefore not fabricated.
                input_policy = self.ENVIRONMENT_INPUT_POLICIES.get(name)
                problem = missing | invalid
                warning_problem = problem.copy()
                rec['reader_valid'] += int(np.count_nonzero(valid))
                rec['reader_valid_zero'] += int(np.count_nonzero(physical_zero))
                rec['reader_missing'] += int(np.count_nonzero(missing))
                rec['reader_invalid'] += int(np.count_nonzero(invalid))
                if not source_available:
                    rec['no_reader_evaluated'] += int(raw.size)
                if input_policy is not None or is_ph:
                    self._data_quality_resolution_counts(
                        name, fallback_count=int(np.count_nonzero(missing)),
                        invalid_count=int(np.count_nonzero(invalid)),
                        source_available=source_available)

            count = raw.size
            nproblem = int(np.count_nonzero(problem))
            rec['evaluated'] += int(count)
            if ph_sample is None:
                rec['steps_evaluated'] += 1
            if nproblem:
                if ph_sample is None:
                    rec['steps_with_problem'] += 1
                fraction = (nproblem / count) if count else 0.0
                rec['max_problem_fraction'] = max(
                    float(rec['max_problem_fraction']), float(fraction))
                if rec['first_problem_time'] is None:
                    rec['first_problem_time'] = now
                rec['last_problem_time'] = now

            warning_count = int(np.count_nonzero(warning_problem))
            warning_fraction = (warning_count / count) if count else 0.0
            if warning_count and warning_fraction > warn_fraction:
                warning = (
                    f'{name}: reportable missing/invalid fraction '
                    f'{warning_fraction:.3%} exceeds warning threshold '
                    f'{warn_fraction:.3%} at {now}.')
                warning_key = ('warning_steps' if ph_sample is None
                               else 'ph_resample_warning_batches')
                if rec['warning_steps'] == 0 and rec.get('ph_resample_warning_batches', 0) == 0:
                    rec['first_warning_time'] = now
                    report['warnings'].append(warning)
                rec[warning_key] += 1
                rec['last_warning_time'] = now
                if log_mode == 'WARNING':
                    logger.warning('Data quality: %s', warning)
            if abort_fraction >= 0.0 and warning_fraction > abort_fraction:
                raise RuntimeError(
                    f'Data-quality abort: {name} reportable missing/invalid '
                    f'fraction {warning_fraction:.3%} exceeds configured '
                    f'threshold {abort_fraction:.3%}.')

            # Profile provenance is reported separately so depth levels do not
            # distort element-level fallback fractions.
            profile_getter = getattr(manager, 'get_last_environment_provenance', None)
            if profile_getter is not None and ph_sample is None:
                profile = profile_getter(name, profiles=True, copy=False)
                if profile is not None:
                    profile = np.asarray(profile, dtype=np.uint8)
                    if resolved_domain:
                        raw_profile = (getattr(self, 'environment_profiles', None) or {}).get(name)
                        if raw_profile is not None:
                            raw_profile = np.ma.asarray(raw_profile, dtype=float).filled(np.nan)
                            pm, pi, pv, _ = self._data_quality_masks(name, raw_profile)
                            if raw_profile.shape != profile.shape:
                                raise RuntimeError(f'{name} profile/provenance misaligned')
                            supplied_profile = (profile == reader_code) | (profile == constant_code)
                            rejected_profile = (getattr(manager, 'last_environment_invalid', None) or {}).get((name, True))
                            if rejected_profile is not None and np.shape(rejected_profile) != profile.shape:
                                raise RuntimeError(f'{name} profile rejection mask misaligned')
                            rec['profile_reader_invalid'] = rec.get('profile_reader_invalid', 0) + int(np.count_nonzero(supplied_profile & pi)) + (0 if rejected_profile is None else int(np.count_nonzero(rejected_profile)))
                            rec['profile_reader_missing'] = rec.get('profile_reader_missing', 0) + int(np.count_nonzero(supplied_profile & pm))
                            profile = profile.copy()
                            profile[~pv & ((profile != hard_code) if is_range else True)] = fallback_code
                    rec['profile_evaluated'] += int(profile.size)
                    if reader_code is not None:
                        rec['profile_reader_valid'] += int(np.count_nonzero(
                            profile == reader_code))
                    if constant_code is not None:
                        rec['profile_constant_valid'] += int(np.count_nonzero(
                            profile == constant_code))
                    if fallback_code is not None:
                        rec['profile_fallback_used'] += int(np.count_nonzero(
                            profile == fallback_code))
                    if hard_code is not None:
                        rec['profile_hard_missing'] += int(np.count_nonzero(
                            profile == hard_code))

    def _data_quality_note_conditional(self, name, idx, required_mask):
        """Resolve conditional gaps for one field without changing its physics."""
        report = getattr(self, '_environment_data_quality', None)
        if not report or name not in report['variables']:
            return
        idx = np.asarray(idx, dtype=np.int64).ravel()
        required = np.broadcast_to(np.asarray(required_mask, dtype=bool), (idx.size,))
        raw, _ = self._data_quality_raw_array(name, idx=idx)
        missing, invalid, _, _ = self._data_quality_masks(name, raw)
        problem = missing | invalid
        provenance = self._environment_provenance_array(name, idx=idx)
        manager = getattr(self, 'env', None)
        if provenance is not None and manager is not None:
            fallback_code = getattr(manager, 'PROVENANCE_FALLBACK', None)
            hard_code = getattr(manager, 'PROVENANCE_HARD_MISSING', None)
            if fallback_code is not None:
                problem |= provenance == fallback_code
            if hard_code is not None:
                problem |= provenance == hard_code
        if not np.any(problem):
            return
        # Particle IDs survive compaction; track only problematic observations.
        ids = np.asarray(self.elements.ID)[idx]
        seen = getattr(self, '_data_quality_conditional_seen', {})
        self._data_quality_conditional_seen = seen
        hard, unused = seen.setdefault(name, (set(), set()))
        required_ids = set(ids[problem & required].tolist())
        unused_ids = set(ids[problem & ~required].tolist())
        new_hard = required_ids - hard
        promoted = new_hard & unused
        new_unused = unused_ids - hard - unused - required_ids
        rec = report['variables'][name]
        rec['hard_missing'] += len(new_hard)
        rec['conditional_unused'] += len(new_unused) - len(promoted)
        hard.update(new_hard)
        unused.difference_update(promoted)
        unused.update(new_unused)

    def _data_quality_note_virtual(self, name, outcome, count, *, idx=None):
        report = getattr(self, '_environment_data_quality', None)
        if not report or count <= 0:
            return
        if idx is not None:
            # The same unresolved physical direction may be evaluated more than once.
            seen = getattr(self, '_data_quality_conditional_seen', {})
            self._data_quality_conditional_seen = seen
            ids = set(np.asarray(self.elements.ID)[idx].tolist())
            recorded = seen.setdefault(('virtual', name, outcome), set())
            count = len(ids - recorded)
            recorded.update(ids)
            if not count:
                return
        rec = report['virtual_outcomes'].setdefault(name, {
            'conditional_unused': 0, 'hard_missing': 0, 'unresolved': 0})
        if outcome not in rec:
            rec[outcome] = 0
        rec[outcome] += int(count)

    def _finalize_data_quality_report(self, status='COMPLETED'):
        report = getattr(self, '_environment_data_quality', None)
        if not report or getattr(self, '_data_quality_finalized', False):
            return report
        self._data_quality_finalized = True
        report['status'] = str(status)
        report['end_model_time'] = self._data_quality_time_string()
        pair_meta = report.get('source_relationships', {}).get(
            'directional_other_stress_pair')
        if pair_meta is not None:
            pair_meta['status'] = getattr(
                self, '_other_stress_source_pair_status', pair_meta['status'])

        # A successful run proves that any still-pending conditional gap did not
        # become a hard requirement. Failed/incomplete runs retain it as unresolved.
        for rec in report['variables'].values():
            if rec['policy'] == 'CONDITIONAL':
                accounted = rec['conditional_unused'] + rec['hard_missing']
                pending = max(0, rec['conditional_problem'] - accounted)
                if status == 'COMPLETED':
                    rec['conditional_unused'] += pending
                else:
                    rec['unresolved'] += pending

        for rec in report['variables'].values():
            evaluated = int(rec.get('evaluated', 0))
            denom = float(evaluated) if evaluated else 1.0
            rec['reader_valid_fraction'] = (
                float(rec.get('reader_valid', 0)) / denom if evaluated else 0.0)
            rec['source_valid_fraction'] = (
                float(rec.get('reader_valid', 0) + rec.get('constant_valid', 0))
                / denom if evaluated else 0.0)
            rec['problem_fraction'] = (
                float(rec.get('reader_missing', 0) + rec.get('reader_invalid', 0))
                / denom if evaluated else 0.0)
            rec['fallback_fraction'] = (
                float(rec.get('fallback_used', 0)) / denom if evaluated else 0.0)
            rec['default_fallback_fraction'] = (
                float(rec.get('default_fallback', 0)) / denom if evaluated else 0.0)
            rec['optional_not_provided_fraction'] = (
                float(rec.get('optional_not_provided', 0)) / denom
                if evaluated else 0.0)

        total = {
            key: int(sum(rec.get(key, 0) for rec in report['variables'].values()))
            for key in (
                'evaluated', 'reader_valid', 'constant_valid',
                'reader_valid_zero', 'reader_missing', 'reader_invalid',
                'fallback_used', 'default_fallback', 'config_fallback',
                'derived_fallback', 'mode_dependent_fallback',
                'optional_not_provided', 'conditional_unused',
                'hard_missing', 'unresolved', 'profile_evaluated',
                'profile_reader_valid', 'profile_constant_valid',
                'profile_fallback_used', 'profile_hard_missing')
        }
        threshold_warning = any(
            int(rec.get('warning_steps', 0)) > 0 or
            int(rec.get('ph_resample_warning_batches', 0)) > 0
            for rec in report['variables'].values())
        virtual_hard_missing = int(sum(
            rec.get('hard_missing', 0)
            for rec in report.get('virtual_outcomes', {}).values()))
        virtual_unresolved = int(sum(
            rec.get('unresolved', 0)
            for rec in report.get('virtual_outcomes', {}).values()))
        total['virtual_hard_missing'] = virtual_hard_missing
        total['virtual_unresolved'] = virtual_unresolved
        hard = (
            total['hard_missing'] + total['unresolved']
            + virtual_hard_missing + virtual_unresolved
        )
        overall = 'CRITICAL' if hard else ('WARNING' if threshold_warning else 'OK')
        total['overall_quality'] = overall
        report['summary'] = total

        log_mode = self.get_config('chemical:environment:data_quality_log_level')
        if log_mode != 'OFF':
            logger.info(
                'Environment data quality: %s; evaluated=%d, reader_valid=%d, '
                'constant_valid=%d, reader_missing=%d, reader_invalid=%d, '
                'fallback_used=%d, default_fallback=%d, optional_not_provided=%d, '
                'conditional_unused=%d, hard_missing=%d, unresolved=%d, '
                'virtual_hard_missing=%d, virtual_unresolved=%d',
                overall, total['evaluated'], total['reader_valid'],
                total['constant_valid'], total['reader_missing'],
                total['reader_invalid'], total['fallback_used'],
                total['default_fallback'], total['optional_not_provided'],
                total['conditional_unused'], total['hard_missing'],
                total['unresolved'], total['virtual_hard_missing'],
                total['virtual_unresolved'])
            if log_mode == 'SUMMARY':
                for name, rec in sorted(report['variables'].items()):
                    logger.info(
                        '  data-quality %-55s source_valid=%6.2f%% problem=%6.2f%% '
                        'fallback=%6.2f%% hard=%d unresolved=%d',
                        name, 100.0 * rec['source_valid_fraction'],
                        100.0 * rec['problem_fraction'],
                        100.0 * rec['fallback_fraction'],
                        rec['hard_missing'], rec['unresolved'])

        path = self.get_config('chemical:environment:data_quality_json')
        if path:
            try:
                with open(path, 'w', encoding='utf-8') as handle:
                    json.dump(report, handle, indent=2, sort_keys=True)
            except Exception as exc:
                logger.warning('Could not write environment data-quality JSON %r: %s', path, exc)
        return report

    def get_environment_data_quality_report(self):
        """Return a detached JSON-compatible copy of the current aggregate report."""
        report = getattr(self, '_environment_data_quality', None)
        if report is None:
            return None
        return json.loads(json.dumps(report, default=str))

    @staticmethod
    def _validate_scalar_param(name, value, *, finite=True, gt=None, ge=None, lt=None, le=None):
        x = float(value)
        if finite and not np.isfinite(x):
            raise ValueError(f"{name} must be finite, got {value}")
        if gt is not None and not (x > gt):
            raise ValueError(f"{name} must be > {gt}, got {x}")
        if ge is not None and not (x >= ge):
            raise ValueError(f"{name} must be >= {ge}, got {x}")
        if lt is not None and not (x < lt):
            raise ValueError(f"{name} must be < {lt}, got {x}")
        if le is not None and not (x <= le):
            raise ValueError(f"{name} must be <= {le}, got {x}")
        return x

    @staticmethod
    def _validate_array_param(name, value, *, finite=True, ge=None, gt=None, le=None, lt=None):
        arr = np.asarray(value, dtype=float)
        if finite and not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} contains non-finite values")
        if gt is not None and np.any(arr <= gt):
            raise ValueError(f"{name} must be > {gt} everywhere")
        if ge is not None and np.any(arr < ge):
            raise ValueError(f"{name} must be >= {ge} everywhere")
        if lt is not None and np.any(arr >= lt):
            raise ValueError(f"{name} must be < {lt} everywhere")
        if le is not None and np.any(arr > le):
            raise ValueError(f"{name} must be <= {le} everywhere")
        return arr

    def _has_reader_variable(self, name):
        """
        Return True if an environment variable is actually provided by at least
        one currently attached reader.

        The cached set is refreshed from attached readers so that readers added
        after model construction are also detected.
        """
        reader_vars = set(getattr(self, '_reader_variables', set()) or set())

        env = getattr(self, 'env', None)
        if env is not None:
            for _, reader in getattr(env, 'readers', {}).items():
                reader_vars.update(getattr(reader, 'variables', []))

        self._reader_variables = reader_vars
        return name in reader_vars

    def _has_explicit_environment_source(self, name):
        """Return True for an attached reader or an explicit environment constant.

        OpenDrift materializes ``environment:constant:<name>`` as a constant reader
        during environment finalization. ChemicalDrift also needs to recognize such
        constants before that lifecycle step, because zero is a valid explicit value
        for wave height and direction.
        """
        if self._has_reader_variable(name):
            return True

        try:
            constant = self.get_config(f'environment:constant:{name}')
        except (KeyError, ValueError):
            return False

        return constant is not None

    def _optional_env_array(self, name, idx=None):
        """
        Return an environment array only if the variable is truly supplied by a reader.
        1) If the variable is not present in any reader:
               return None
        2) Otherwise:
               return _env_array(name, fallback=None, idx=idx)
        This prevents silent use of fallback values when the caller needs to know
        whether a field is genuinely available.
        """
        if not self._has_reader_variable(name):
            return None
        return self._env_array(name, fallback=None, idx=idx)

    # Environment values are consumed in the declared native unit; this helper does not convert units.
    def _env_array(self, name, fallback=None, idx=None):
        """Return an environment variable as a float array.
        1) Read:
               val = self.environment.<name>
        2) If missing, use fallback
        3) Convert to ndarray(dtype=float)
        4) If idx is None:
               - scalar values are broadcast to all active elements
               - arrays are returned as-is
        5) If idx is provided:
               - scalar values are broadcast to len(idx)
               - arrays are indexed by idx
        """
        # Determine requested output length early, so we can still return a sensible
        # fallback even when self.environment does not yet exist (e.g. during seeding).
        if idx is None:
            try:
                n = int(self.num_elements_active())
            except Exception:
                n = 0
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
            n = idx.size

        env = getattr(self, 'environment', None)
        val = getattr(env, name, None) if env is not None else None
        if name in self._SEABED_2D_VARIABLES:
            mapped = getattr(self, '_seabed_environment_values', {})
            if name in mapped:
                val = mapped[name]

        if val is None:
            val = fallback
        if val is None:
            return None

        arr = np.asarray(val, dtype=float)

        if idx is None:
            if arr.ndim == 0:
                out = np.full(n, float(arr), dtype=float)
            else:
                out = arr
        elif arr.ndim == 0:
            out = np.full(idx.size, float(arr), dtype=float)
        else:
            out = arr[idx]

        return self._decode_policy_missing(name, out)

    # Instantaneous water depth [m] = bathymetry [m] + sea-surface elevation [m].
    def _instantaneous_water_depth(
            self, idx=None, *, depth_convention='MEAN_SEA_LEVEL',
            require_physical_bathymetry=False,
            require_surface_height=False):
        """Return instantaneous water-column thickness, in metres, at active particles.

        With the model's normal mean-sea-level bathymetry convention:
            H = sea_floor_depth_below_sea_level + sea_surface_height.
        ``INSTANTANEOUS`` is an EXPLICIT alternate input convention: the
        supplied depth already represents H and eta MUST NOT be added again.
        This option is reserved for callers whose source provenance proves
        that convention; it is not inferred from numerical values.

        ``idx`` selects active-element indices in the same order as _env_array.
        Environment fields must be current-time and co-located; this method
        performs no time interpolation or reader coordinate conversion.

        The default fallbacks (10000 m bathymetry, 0 m elevation) preserve
        legacy geometry when the corresponding reader variables are absent.
        Callers that require physical data can set the strict flags, which
        reject missing provenance or OpenDrift fallback-used cells.
        Non-finite bathymetry and nonpositive H are rejected; dry
        cells are not silently converted to wet ones. Complete wet/dry
        transitions are outside this geometry helper and require a separate
        wet/dry state and particle-boundary policy.
        """
        if depth_convention not in ('MEAN_SEA_LEVEL', 'INSTANTANEOUS'):
            raise ValueError(
                'depth_convention must be MEAN_SEA_LEVEL or INSTANTANEOUS')

        if idx is None:
            n = int(self.num_elements_active())
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
            n = idx.size

        def _aligned(name, fallback):
            raw = self._env_array(name, fallback, idx=idx)
            if raw is None:
                raise ValueError(f'{name} is unavailable')
            arr = np.asarray(raw, dtype=float)
            if arr.ndim != 1 or arr.size != n:
                raise ValueError(
                    f'{name} must match {n} selected active elements; '
                    f'got shape {arr.shape}')
            return arr

        def _require_reader_data(name):
            used = self._environment_fallback_used_mask(name, idx=idx)
            if used is None:
                raise RuntimeError(
                    f'{name} requires verified environment fallback provenance')
            used = np.asarray(used, dtype=bool)
            if used.ndim != 1 or used.size != n:
                raise ValueError(f'{name} fallback provenance shape mismatch')
            if np.any(used):
                raise ValueError(f'{name} contains fallback-derived cell(s)')

        bathy = _aligned('sea_floor_depth_below_sea_level', 10000.0)
        if require_physical_bathymetry:
            _require_reader_data('sea_floor_depth_below_sea_level')
        if np.any(~np.isfinite(bathy)):
            raise ValueError('Nonfinite bathymetry/depth')

        if depth_convention == 'INSTANTANEOUS':
            if require_surface_height:
                raise ValueError(
                    'require_surface_height is incompatible with '
                    'INSTANTANEOUS depth convention')
            depth = bathy.copy()
        else:
            eta = _aligned('sea_surface_height', 0.0)
            if require_surface_height:
                _require_reader_data('sea_surface_height')
            if np.any(~np.isfinite(eta)):
                raise ValueError('Nonfinite sea-surface elevation')
            depth = bathy + eta

        if np.any(~np.isfinite(depth) | (depth <= 0.0)):
            raise ValueError('Nonfinite or nonpositive instantaneous water depth')
        return depth

    def _sea_surface_height_history_pair(self, idx=None):
        """Return (eta_old, eta_new), or None for disabled/initial stretching.

        OpenDrift stores the previous sample before transport. Reuse only a
        qualified co-located observation. Otherwise sample the preceding time at
        the current position, including the first resumed step. New releases
        have no previous water column. This accessor does not move particles.
        """
        if not self.get_config('drift:water_column_stretching'):
            return None
        # Even if an uninitialized buffer contains numerical zeros, there is
        # no physically sampled previous sea level on the first update.
        if (int(getattr(self, 'steps_calculation', 0)) == 0 and not
                getattr(self, '_restart_first_step_with_saved_elevation', False)):
            return None

        previous = getattr(self, 'environment_previous', None)
        if previous is None or 'sea_surface_height' not in previous:
            raise RuntimeError('Missing previous sea-surface elevation after first step')
        prev = np.asarray(previous['sea_surface_height'], dtype=float).reshape(-1)
        if idx is None:
            n = int(self.num_elements_active())
        else:
            idx = np.asarray(idx, dtype=np.int64).reshape(-1)
            n = idx.size
            if np.any(idx < 0) or np.any(idx >= prev.size):
                raise ValueError('Previous sea-surface elevation index out of range')
            prev = prev[idx]
        current = self._env_array('sea_surface_height', 0.0, idx=idx)
        if current is None:
            raise RuntimeError('Current sea-surface elevation unavailable')
        current = np.asarray(current, dtype=float).reshape(-1)
        if prev.size != n or current.size != n:
            raise ValueError('Sea-surface height history must align with active elements')
        prev = prev.copy()
        selected = (np.arange(n, dtype=np.int64) if idx is None else idx)
        ids = np.asarray(self.elements.ID)[selected]
        sediment_codes = [getattr(self, key) for key in
                          ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
                          if hasattr(self, key)]
        suspended = ~np.isin(np.asarray(self.elements.specie)[selected], sediment_codes)
        resumed = (int(self.steps_calculation) == 0 and
                   getattr(self, '_restart_first_step_with_saved_elevation', False))
        refresh = suspended.copy()
        if not resumed:
            # Reuse the qualified post-transport sample at the exact position.
            # This also avoids a backward reader lookup across a file boundary.
            cached = getattr(self, '_stretching_previous_geometry', None)
            lon = np.asarray(self.elements.lon)[selected]
            lat = np.asarray(self.elements.lat)[selected]
            if cached is not None and cached[0] == self.time - self.time_step:
                _, old_ids, old_lon, old_lat, old_eta = cached
                _, i, j = np.intersect1d(ids, old_ids, assume_unique=True,
                                         return_indices=True)
                match = suspended[i] & (lon[i] == old_lon[j]) & (lat[i] == old_lat[j])
                prev[i[match]] = old_eta[j[match]]
                refresh[i[match]] = False
            # The base lifecycle deliberately uses present eta for new releases.
            new_ids = getattr(self, 'newly_seeded_IDs', None)
            if new_ids is not None:
                fresh = np.isin(ids, new_ids)
                prev[fresh] = current[fresh]
                refresh &= ~fresh
        if np.any(refresh):
            sample_idx = selected[refresh]
            values, _ = self._sample_environment_isolated(
                ['sea_surface_height'], np.zeros(sample_idx.size), indices=sample_idx,
                sample_time=self.time - self.time_step, allow_constant=True)
            # Missing or fallback-only previous geometry is NaN, and the
            # existing stretching path removes only the affected particle.
            prev[refresh] = values['sea_surface_height'][sample_idx]
        return prev, current.copy()

    # Multiply signed particle depth [m] by dimensionless water-depth ratio H_new/H_old.
    def water_column_stretching(self):
        """Stretch eligible suspended particles using exact instantaneous depths.

        Previous and current elevations refer to the current element position.
        Bathymetry is sampled ONCE at that position, so bathymetry-gradient changes alone
        cannot generate spurious stretching.  Sediment anchoring is handled separately; this method
        does not move sediment-bound particles.

        Fail closed if vertical advection could also contain an uncorrected
        surface-elevation displacement. The configuration flag alone does not
        establish coupled physical validity; verify the supplied vertical velocity convention.
        """
        if not self.get_config('drift:water_column_stretching'):
            return
        if self.num_elements_active() == 0:
            return
        history = self._sea_surface_height_history_pair()
        if history is None:  # First update has no sampled previous eta.
            return
        if (self.get_config('drift:vertical_advection') and
                self.get_config('drift:vertical_advection_correction', None) is not True):
            raise RuntimeError(
                'Water-column stretching with vertical advection requires '
                'drift:vertical_advection_correction=True to avoid possible '
                'double-counting of elevation-driven velocity')

        eta_old, eta_new = history
        drysed = self._confirmed_dry_sediment_mask(cached=True)
        species = np.asarray(self.elements.specie, dtype=int)
        sed_species = [getattr(self, key) for key in
                       ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
                       if hasattr(self, key)]
        suspended = ~np.isin(species, sed_species)
        # Every wet particle needs a valid current elevation; only particles
        # actually being stretched require the previous elevation.
        missing = ((~np.isfinite(eta_new) & ~drysed) |
                   (~np.isfinite(eta_old) & suspended))
        if np.any(missing):
            keep = self._deactivate_particle_local(missing, reason='missing_data')
            eta_old, eta_new, drysed, suspended = (eta_old[keep], eta_new[keep],
                                                 drysed[keep], suspended[keep])
        if not self.num_elements_active():
            return
        # Strict source-qualified geometry remains mandatory for every particle
        # that requires a wet water column. Confirmed dry sediment is not a
        # water column: leave its unused working depths undefined, not invented.
        h_new = np.full(self.num_elements_active(), np.nan, dtype=float)
        wet_idx = np.flatnonzero(~drysed)
        if wet_idx.size:
            h_new[wet_idx] = self._instantaneous_water_depth(
                idx=wet_idx, require_physical_bathymetry=True,
                require_surface_height=True)
        h_old = h_new - eta_new + eta_old
        z_old = np.asarray(self.elements.z, dtype=float)
        if z_old.shape != h_new.shape or suspended.shape != z_old.shape:
            raise ValueError('Particle depth, species and water column have different shapes')
        # Sediment is re-anchored by its own wet-bed routine; only actually
        # stretched suspended particles require positive previous depth.
        bad = suspended & (~np.isfinite(h_old) | (h_old <= 0.))
        tol = 1e-6 * np.maximum(h_old, 1.0)
        bad |= suspended & (~np.isfinite(z_old) |
                            (z_old > tol) | (z_old < -h_old - tol))
        if np.any(bad):
            kept = self._deactivate_particle_local(bad, reason='invalid_geometry')
            h_old, h_new = h_old[kept], h_new[kept]
            z_old, suspended = z_old[kept], suspended[kept]
        if not np.any(suspended):
            return
        updated = z_old[suspended] * (h_new[suspended] / h_old[suspended])
        if np.any(~np.isfinite(updated)):
            raise ValueError('Nonfinite stretched particle depth after validated geometry')
        # Only floating-point overshoots are trimmed, as in the prior code.
        updated = np.minimum(0.0, np.maximum(-h_new[suspended], updated))
        self.elements.z[suspended] = updated

    def _refresh_poststretch_native_doc_spm(self, previous_z, *, partitioning_fields=None, indices=None, rejected=None):
        """Refresh native 3D DOC/SPM after water-column stretching changes particle depth.

        Call the Environment manager (never a specific reader) so the normal
        reader priority and fallback decisions remain authoritative. The
        2D/procedural profile path is intentionally untouched. Missing native
        values and mixed 2D/3D reader configurations fail closed pending the
        dedicated reader-integrity validation, rather than inventing data.
        Indexed partitioning calls share the real model's arrays; the rejection
        mask defers native removal to the end of the SSA refresh.
        """
        if previous_z is None or (partitioning_fields is None and
                not self.get_config('drift:water_column_stretching')):
            return 0
        n = int(self.num_elements_active())
        if not n:
            return 0
        current_z = np.asarray(self.elements.z)
        previous_z = np.asarray(previous_z)
        if previous_z.shape != (n,) or current_z.shape != (n,):
            raise ValueError('Post-stretch native concentration refresh requires aligned z arrays')
        rows = slice(None) if indices is None else np.asarray(indices, dtype=np.int64).ravel()
        current_z = np.asarray(current_z[rows], dtype=float)
        previous_z = np.asarray(previous_z[rows], dtype=float)
        count = current_z.size
        changed = np.abs(current_z - previous_z) > (1e-12 * np.maximum(1.0, np.abs(previous_z)))
        if not np.any(changed):
            return 0

        fields = [v for v, flag in (('spm', 'SPM_vertical_levels_given'),
                                    ('doc', 'DOC_vertical_levels_given'))
                  if getattr(self, flag, False) and
                  (partitioning_fields is None or v in partitioning_fields)]
        if not fields:
            return 0
        manager = self.env
        # A validated homogeneous reader configuration replaces the legacy
        # mixed-reader runtime ambiguity check. Check again after mutation.
        self._ensure_doc_spm_reader_dimensions_current()

        attrs = ('last_environment_provenance',
                 'last_environment_profile_provenance',
                 'last_environment_provenance_sources',
                 'last_environment_source_available', 'last_environment_invalid')
        snapshots = {key: dict(getattr(manager, key, {})) for key in attrs}
        provenance_time = getattr(manager, 'last_environment_provenance_time', None)
        # A partial get_environment call replaces all diagnostic provenance.
        # Restore all unaffected variables and preserve the original time.
        try:
            fresh, _profiles, missing = manager.get_environment(
                fields, self.time,
                lon=np.asarray(self.elements.lon if indices is None else self.elements.lon[rows], dtype=float),
                lat=np.asarray(self.elements.lat if indices is None else self.elements.lat[rows], dtype=float),
                z=current_z,
                element_ID=np.asarray(self.elements.ID if indices is None else self.elements.ID[rows]))
            if len(fresh) != count:
                raise RuntimeError('Post-stretch Environment sample count mismatch')
            missing = np.broadcast_to(np.asarray(missing, dtype=bool), (count,))
            fresh_provenance = manager.get_last_environment_provenance(copy=True)
            updates = {}
            bad_particles = np.zeros(count, dtype=bool)
            for var in fields:
                arr = np.ma.asarray(fresh[var], dtype=float).filled(np.nan)
                if arr.shape != (count,):
                    raise RuntimeError(f'Post-stretch {var} shape mismatch')
                codes = fresh_provenance.get(var)
                if codes is None or np.asarray(codes).shape != (count,):
                    raise RuntimeError(f'Post-stretch {var} provenance missing or misaligned')
                codes = np.asarray(codes, dtype=np.uint8)
                reject = changed & (missing | self._nonnegative_invalid(arr) |
                    (codes != manager.PROVENANCE_READER))
                self._note_nonnegative_source_rejection(var, arr, reject)
                bad_particles |= reject
                original = np.ma.asarray(getattr(self.environment, var))
                if original.shape != (n,):
                    raise RuntimeError(f'Existing {var} does not align with particle array')
                merged = original[rows].astype(float, copy=True)
                refreshed = changed & ~reject
                merged[refreshed] = arr[refreshed]
                old_codes = snapshots['last_environment_provenance'].get(var)
                if old_codes is None or np.asarray(old_codes).shape != (n,):
                    raise RuntimeError(f'Existing {var} provenance missing or misaligned')
                merged_codes = np.asarray(old_codes)[rows].astype(np.uint8, copy=True)
                merged_codes[refreshed] = codes[refreshed]
                updates[var] = (merged, merged_codes)
            for var, (values, codes) in updates.items():
                getattr(self.environment, var)[rows] = values
                if indices is None:
                    snapshots['last_environment_provenance'][var] = codes
                else:
                    snapshots['last_environment_provenance'][var][rows] = codes
        finally:
            for key, val in snapshots.items():
                setattr(manager, key, val)
            manager.last_environment_provenance_time = provenance_time
        if np.any(bad_particles):
            if rejected is not None:
                # SSA defers native removal until this refresh completes.
                rejected[rows] |= bad_particles
            else:
                invalid = np.zeros(n, dtype=bool)
                invalid[rows] = bad_particles
                self._deactivate_particle_local(invalid, reason='missing_data')
        return int(np.count_nonzero(changed & ~bad_particles))

    def _refresh_poststretch_native_scalar_environment(self, previous_z, *, partitioning_fields=None, indices=None, rejected=None):
        """Refresh ONLY verified native depth-dependent scalar providers.

        Poststretch stage is before chemical processing and particle advection.
        The existing DOC/SPM profile-specific refresh remains separate. Unknown
        or mixed reader dimensions fail closed rather than silently replacing
        reader values. Actual 2D/constant/fallback data are not resampled.
        This does not fix later horizontal-advection bathymetry or the generic
        reader invalid-depth behavior (reserved for other tasks).
        Indexed partitioning calls update only requested rows; the caller
        applies the accumulated native rejection mask before continuing SSA.
        """
        if previous_z is None or (partitioning_fields is None and
                not self.get_config('drift:water_column_stretching')):
            return 0
        n = int(self.num_elements_active())
        if n == 0:
            return 0
        current_z = np.asarray(self.elements.z)
        previous_z = np.asarray(previous_z)
        if current_z.shape != (n,) or previous_z.shape != (n,):
            raise ValueError('Post-stretch scalar refresh has misaligned particle depths')
        rows = slice(None) if indices is None else np.asarray(indices, dtype=np.int64).ravel()
        current_z = np.asarray(current_z[rows], dtype=float)
        previous_z = np.asarray(previous_z[rows], dtype=float)
        count = current_z.size
        changed = np.abs(current_z - previous_z) > (
            1e-12 * np.maximum(1.0, np.abs(previous_z)))
        if not np.any(changed):
            return 0

        candidates = (
            'sea_water_temperature', 'sea_water_salinity',
            'x_sea_water_velocity', 'y_sea_water_velocity',
            'upward_sea_water_velocity', 'ocean_vertical_diffusivity',
            'horizontal_diffusivity', 'sea_water_ph_reported_on_total_scale',
            'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water',
            'mole_concentration_of_phytoplankton_expressed_as_carbon_in_sea_water',
            'f_OC_spm')
        if partitioning_fields is not None:
            candidates = partitioning_fields
        manager = self.env
        fields = []
        dimensional_provenance = {}
        for name in candidates:
            if not hasattr(self.environment, name):
                continue
            readers = tuple(manager.priority_list.get(name, ()))
            if not readers:
                # No actual native source: preserve existing fallback exactly.
                continue
            sources = []
            for reader_name in readers:
                reader = manager.readers.get(reader_name)
                if reader is None:
                    raise RuntimeError(f'Missing prioritized {name} reader {reader_name}')
                kind, why = self._classify_doc_spm_reader(reader, name)
                sources.append((reader_name, kind, why))
            kinds = {kind for _, kind, _ in sources}
            if 'UNKNOWN' in kinds or len(kinds) > 1:
                raise RuntimeError(f'Unqualified post-stretch scalar {name} reader '
                    f'dimensionality: {sources!r}')
            dimensional_provenance[name] = tuple(sources)
            if kinds == {'3D'}:
                fields.append(name)
            # 2D remains an exact no-change field.
        if not fields:
            if indices is None:
                self._last_scalar_source_classification = dimensional_provenance
            return 0

        # Do not reject a source solely by nominal reader.z levels/midpoints. Dispatch
        # original particle coordinates to each native reader; it resolves
        # water-side boundary sampling and reports missing/valid provenance.
        # Atomic refresh below still rejects missing/nonfinite/fallback values
        # except pH, whose approved local fallback policy is applied after retrieval.
        if np.any(~np.isfinite(current_z[changed])):
            raise ValueError('Nonfinite post-stretch particle depth')

        attrs = ('last_environment_provenance',
                 'last_environment_profile_provenance',
                 'last_environment_provenance_sources',
                 'last_environment_source_available', 'last_environment_invalid')
        snapshots = {key: dict(getattr(manager, key, {})) for key in attrs}
        provenance_time = getattr(manager, 'last_environment_provenance_time', None)
        updates = {}
        bad_particles = np.zeros(count, dtype=bool)
        try:
            fresh, _profiles, missing = manager.get_environment(
                fields, self.time,
                lon=np.asarray(self.elements.lon if indices is None else self.elements.lon[rows], dtype=float),
                lat=np.asarray(self.elements.lat if indices is None else self.elements.lat[rows], dtype=float),
                z=current_z,
                element_ID=np.asarray(self.elements.ID if indices is None else self.elements.ID[rows]))
            if len(fresh) != count:
                raise RuntimeError('Post-stretch scalar sample count mismatch')
            missing = np.broadcast_to(np.asarray(missing, dtype=bool), (count,))
            fresh_provenance = manager.get_last_environment_provenance(copy=True)
            for name in fields:
                arr = np.ma.asarray(fresh[name], dtype=float).filled(np.nan)
                codes = fresh_provenance.get(name)
                if (arr.shape != (count,) or codes is None or
                        np.asarray(codes).shape != (count,)):
                    raise RuntimeError(f'Post-stretch {name} values/provenance misaligned')
                codes = np.asarray(codes, dtype=np.uint8)
                if name == 'sea_water_ph_reported_on_total_scale':
                    invalid = (getattr(manager, 'last_environment_invalid', None) or {}).get((name, False))
                    self._data_quality_scan_step(ph_sample=(name, arr[changed], codes[changed],
                        None if invalid is None else invalid[changed]))
                    arr, codes = self._resolve_environment_ph(name, arr, codes)
                    reject = changed & ~np.isfinite(arr)
                else:
                    reject = changed & (missing | ~np.isfinite(arr) |
                                        (codes != manager.PROVENANCE_READER))
                    if name in self._NONNEGATIVE_ENVIRONMENT:
                        reject |= changed & self._nonnegative_invalid(arr)
                        self._note_nonnegative_source_rejection(name, arr, reject)
                bad_particles |= reject
                old = np.ma.asarray(getattr(self.environment, name))
                old_codes = snapshots['last_environment_provenance'].get(name)
                if (old.shape != (n,) or old_codes is None or
                        np.asarray(old_codes).shape != (n,)):
                    raise RuntimeError(f'Original {name} values/provenance misaligned')
                merged = old[rows].astype(float, copy=True)
                refreshed = changed & ~reject
                merged[refreshed] = arr[refreshed]
                merged_codes = np.asarray(old_codes)[rows].astype(np.uint8, copy=True)
                merged_codes[refreshed] = codes[refreshed]
                updates[name] = (merged, merged_codes)
                if name in ENVIRONMENT_RANGES or name == 'sea_water_ph_reported_on_total_scale':
                    old_invalid = snapshots['last_environment_invalid'].get((name, False))
                    new_invalid = (getattr(manager, 'last_environment_invalid', None) or {}).get((name, False))
                    if old_invalid is not None or new_invalid is not None:
                        old_invalid = np.zeros(n, dtype=bool) if old_invalid is None else old_invalid.copy()
                        new_invalid = np.zeros(count, dtype=bool) if new_invalid is None else new_invalid
                        target = np.flatnonzero(refreshed) if indices is None else rows[refreshed]
                        old_invalid[target] = new_invalid[refreshed]
                        snapshots['last_environment_invalid'][name, False] = old_invalid
        finally:
            for key, val in snapshots.items():
                setattr(manager, key, val)
            manager.last_environment_provenance_time = provenance_time
        # Atomic application: no partial scalar mutations if any input is bad.
        for name, (values, codes) in updates.items():
            getattr(self.environment, name)[rows] = values
            if indices is None:
                snapshots['last_environment_provenance'][name] = codes
            else:
                snapshots['last_environment_provenance'][name][rows] = codes
        manager.last_environment_provenance = snapshots['last_environment_provenance']
        if indices is None:
            self._last_scalar_source_classification = dimensional_provenance
        if np.any(bad_particles):
            if rejected is not None:
                # SSA defers native removal until this refresh completes.
                rejected[rows] |= bad_particles
            else:
                invalid = np.zeros(n, dtype=bool)
                invalid[rows] = bad_particles
                self._deactivate_particle_local(invalid, reason='missing_data')
        return len(updates) * int(np.count_nonzero(changed & ~bad_particles))

    def _anchor_sediment_to_instantaneous_bed(self, *, defer_removal=False):
        """Anchor all current bed-bound states to the current instantaneous seabed.

        Runs only for explicit transient-water-level opt-in, preserving the
        original disabled/default source behavior. A suspended particle (even
        one resuspended this step) is never touched. All sediment states,
        including buried, are represented at z=-H in this model.

        Reader-supplied H is calculated from current, co-located h and eta;
        fallback or dry values fail closed rather than quietly fabricating
        a seabed. A source-confirmed UNKNOWN wet/dry state is locally rejected.
        During native buffering, mark status without compacting the arrays.
        This helper does not change mass, chemistry or kinetics.
        """
        if not self.get_config('drift:water_column_stretching'):
            return 0
        n = int(self.num_elements_active())
        if not n:
            return 0
        sediment_codes = [getattr(self, key) for key in
                          ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
                          if hasattr(self, key)]
        if not sediment_codes:
            return 0
        specie = np.asarray(self.elements.specie, dtype=int)
        depth = np.asarray(self.elements.z)
        moving = np.asarray(self.elements.moving)
        if specie.shape != (n,) or depth.shape != (n,) or moving.shape != (n,):
            raise ValueError('Sediment anchoring requires aligned active arrays')
        idx = np.flatnonzero(
            np.isin(specie, sediment_codes)
            & (np.asarray(self.elements.status) == 0))
        if not idx.size:
            return 0
        # Only source-confirmed DRY sediment may retain its last z.
        # No reader call is needed for this classification: use the already
        # sampled, source-qualified environmental fields at the current step.
        state, _, geometry_verified = self._temporary_dry_coastline_states(
            self.elements.lon, self.elements.lat, self.elements.z,
            self.elements.ID, cached=True, return_geometry=True)
        unknown = idx[state[idx] < 0]
        if unknown.size:
            if np.any(~geometry_verified[unknown]):
                raise ValueError('Unknown wet/dry geometry for sediment anchoring')
            missing = np.zeros(n, dtype=bool)
            missing[unknown] = True
            if defer_removal:
                self.deactivate_elements(missing, reason='missing_data')
            else:
                kept = self._deactivate_particle_local(missing, reason='missing_data')
                state = state[kept]
                specie = np.asarray(self.elements.specie, dtype=int)
            idx = np.flatnonzero(np.isin(specie, sediment_codes) &
                                 (np.asarray(self.elements.status) == 0))
        wet_idx = idx[state[idx] == 1]
        if wet_idx.size:
            H = np.asarray(self._instantaneous_water_depth(
                idx=wet_idx, require_physical_bathymetry=True,
                require_surface_height=True), dtype=float)
            if H.shape != (wet_idx.size,) or np.any(~np.isfinite(H) | (H <= 0.0)):
                raise ValueError('Invalid instantaneous seabed depth for wet sediment states')
            # Validation precedes mutation; exposed sediment retains its z.
            self.elements.z[wet_idx] = -H
        self.elements.moving[idx] = 0
        return int(wet_idx.size)

    @staticmethod
    def _water_column_seabed_eligibility(z, H, *, role, interaction_thickness=None):
        """Use one instantaneous seabed boundary with role-specific eligibility.

        z: native particle depth (positive upward, sea level zero).
        H: source-qualified instantaneous wet depth h + eta (positive).
        The particle z storage in this model is float32, even when an update
        converts z0 to float64. Half one float32 ULP of |H| permits bed
        anchoring rounding, rather than an arbitrary depth-scaled allowance.
        This tests proximity, not the wet/dry state; dry cells are handled by
        the native shoreline logic and by the source-time H validation.

        Roles: suspended (lower wet-column bound), anchored (sediment on bed),
        deposition (suspended, within a finite near-bed interaction layer).
        Caller retains the distinct upper-surface validation and process gates.
        """
        z = np.asarray(z, dtype=float)
        H = np.asarray(H, dtype=float)
        if z.shape != H.shape or np.any(~np.isfinite(z)) or \
                np.any(~np.isfinite(H) | (H <= 0.0)):
            raise ValueError('Invalid instantaneous seabed-boundary inputs')
        with np.errstate(over='ignore', invalid='ignore'):
            H32 = np.asarray(np.abs(H), dtype=np.float32)
            tol = 0.5 * np.asarray(np.spacing(H32), dtype=float)
        if np.any(~np.isfinite(tol) | (tol <= 0.0)):
            raise ValueError('Seabed-boundary floating-point precision cannot be resolved')
        distance_above_bed = z + H
        if role == 'suspended':
            return distance_above_bed >= -tol
        if role == 'anchored':
            return np.abs(distance_above_bed) <= tol
        if role == 'deposition':
            layer = np.asarray(interaction_thickness, dtype=float)
            if layer.shape != H.shape or np.any(~np.isfinite(layer) | (layer <= 0.0)):
                raise ValueError('Invalid near-bed interaction layer')
            return (distance_above_bed >= -tol) & (distance_above_bed <= layer)
        raise ValueError('Unknown instantaneous seabed-boundary role')

    def _validate_active_water_column_bounds(self):
        """Fail closed on invalid wet-column positions without changing particles.

        This geometric pre/postcondition applies only to opt-in transient
        stretching. A physically dry/rewetted particle is NOT reactivated,
        moved to the surface, deleted or assigned a synthetic positive depth.
        Such transitions require a separately approved dynamical policy.
        """
        if not self.get_config('drift:water_column_stretching'):
            return 0
        n = int(self.num_elements_active())
        if n == 0:
            return 0
        z = np.asarray(self.elements.z, dtype=float)
        species = np.asarray(self.elements.specie, dtype=int)
        moving = np.asarray(self.elements.moving)
        if z.shape != (n,) or species.shape != (n,) or moving.shape != (n,):
            raise ValueError('Water-column particle arrays must align with active elements')
        drysed = self._confirmed_dry_sediment_mask(cached=True)
        wetidx = np.flatnonzero(~drysed)
        H = np.full(n, np.nan, dtype=float)
        if wetidx.size:
            H[wetidx] = np.asarray(self._instantaneous_water_depth(
                idx=wetidx, require_physical_bathymetry=True,
                require_surface_height=True), dtype=float)
        surface_tol = 1e-6 * np.maximum(H, 1.0)
        codes = [getattr(self, name) for name in
                 ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
                 if hasattr(self, name)]
        sediment = np.isin(species, codes)
        suspended = ~sediment
        bad = ~np.isfinite(z)
        # Evaluate only finite particle positions, preserving the original
        # seabed-boundary precision test and strict role-specific conditions.
        valid_susp = suspended & ~bad
        valid_sed = sediment & ~drysed & ~bad
        bad[drysed] |= moving[drysed] != 0
        if np.any(valid_susp):
            okay = self._water_column_seabed_eligibility(
                z[valid_susp], H[valid_susp], role='suspended')
            bad[valid_susp] = ~okay | (z[valid_susp] > surface_tol[valid_susp])
        if np.any(valid_sed):
            okay = self._water_column_seabed_eligibility(
                z[valid_sed], H[valid_sed], role='anchored')
            bad[valid_sed] = ~okay | (moving[valid_sed] != 0)
        if np.any(bad):
            self._deactivate_particle_local(bad, reason='invalid_geometry')
        return int(self.num_elements_active())

    def _sanitize_positive_with_fallback(self, values, fallback):
        """Return finite positive values, replacing non-finite or <=0 with fallback."""
        values = np.asarray(values, dtype=float)
        out = values.copy()
        invalid = (~np.isfinite(out)) | (out <= 0.0)
        if np.any(invalid):
            out[invalid] = fallback
        return out

    def _z_array(self, idx=None):
        """
        Return element depths z as a float array.
        If idx is None:
            returns all active-element z values
        else:
            returns z[idx]
        """
        if idx is None:
            return np.asarray(self.elements.z, dtype=float)
        idx = np.asarray(idx, dtype=np.int64).ravel()
        return np.asarray(self.elements.z[idx], dtype=float)

    # Profile exponential is dimensionless; never change input concentration units.
    def _apply_halfdepth_profile(self, values, z, mld, half_depth):
        """
        Apply an exponential half-depth profile below the mixed layer.

        For elements deeper than the mixed layer:
            values(z) = values(z_mld) * exp(-(z + mld) * ln(0.5) / half_depth)
        Since z is negative downward in OpenDrift coordinates, the expression:
            -(z + mld)
        is the depth below the mixed-layer base.
        """
        values = np.asarray(values, dtype=float).copy()
        if half_depth <= 0:
            return values

        lower_mld = z < -mld
        if np.any(lower_mld):
            values[lower_mld] *= np.exp( -(z[lower_mld] + mld[lower_mld]) * np.log(0.5) / half_depth)
        return values

    def _effective_mld_for_generated_profile(self, mld, idx=None):
        """Cap internally synthesized SPM/DOC MLD by strict instantaneous H.

        Retain the original profile when water-column stretching is disabled.
        Reader-supplied vertical concentration profiles bypass this helper.
        """
        if not self.get_config('drift:water_column_stretching'):
            return mld
        H = np.asarray(self._instantaneous_water_depth(
            idx=idx, require_physical_bathymetry=True,
            require_surface_height=True), dtype=float)
        mld = np.asarray(mld, dtype=float)
        if mld.ndim != 1 or mld.shape != H.shape:
            raise ValueError('SPM/DOC MLD shape must match instantaneous water depth')
        if np.any(~np.isfinite(mld) | (mld < 0.0)):
            raise ValueError('SPM/DOC mixed-layer depth must be finite and nonnegative')
        if np.any(~np.isfinite(H) | (H <= 0.0)):
            raise ValueError('SPM/DOC instantaneous water depth must be positive and finite')
        return np.minimum(mld, H)

    def _spm_g_m3(self, idx=None):
        """
        Return local suspended particulate matter concentration [g/m3].
        1) Start from environment.spm
        2) If no SPM vertical levels are provided by the reader:
               apply an exponential half-depth profile below the mixed layer
        3) Otherwise:
               use the reader-provided vertical structure directly
        """
        # REQUIRED reader/fallback unit: g SPM/m3 seawater; no normalization occurs here.
        conc_spm = self._env_array('spm', 1.0, idx=idx)
        if not self.SPM_vertical_levels_given:
            z = self._z_array(idx)
            mld = self._env_array('ocean_mixed_layer_thickness', 50.0, idx=idx)
            mld = self._effective_mld_for_generated_profile(mld, idx=idx)
            conc_spm = self._apply_halfdepth_profile(conc_spm, z, mld,
                float(self.get_config('chemical:particle_concentration_half_depth')),)
        return conc_spm

    def _doc_mmolkg(self, idx=None):
        """
        Return local dissolved organic carbon concentration [mmol C / kg].
        1) Start from environment.doc
        2) If no DOC vertical levels are provided by the reader:
               apply an exponential half-depth profile below the mixed layer
        3) Otherwise:
               use the reader-provided vertical structure directly
        """
        conc_doc = self._env_array('doc', 0.0, idx=idx)
        conc_doc = self._env_array('doc', 0.0, idx=idx)

        # DOC reader units follow doc_input_unit (mmol C/kg seawater or mol C/m3); output is mmol C/kg
        # seawater.
        unit = self.get_config('chemical:transformations:doc_input_unit')
        if unit == 'mol_C_m3':
            # mol C/m3 * 1000 mmol/mol / rho(T,S) [kg seawater/m3]
            # => mmol C/kg seawater, using density for the selected elements.
            T = self._env_array('sea_water_temperature', 10.0, idx=idx)
            S = self._env_array('sea_water_salinity', 34.0, idx=idx)
            rho_w = np.asarray(self.sea_water_density(T=T, S=S), dtype=float)
            if (rho_w.shape != np.asarray(conc_doc).shape or
                    np.any(~np.isfinite(rho_w) | (rho_w <= 0.0))):
                raise ValueError('DOC mol_C_m3 conversion requires positive finite local density [kg/m3]')
            conc_doc = conc_doc * (1000.0 / rho_w)
        elif unit != 'mmol_C_kg':
            raise ValueError(f'Unsupported DOC input unit: {unit}')

        if not self.DOC_vertical_levels_given:
            z = self._z_array(idx)
            mld = self._env_array('ocean_mixed_layer_thickness', 50.0, idx=idx)
            mld = self._effective_mld_for_generated_profile(mld, idx=idx)
            conc_doc = self._apply_halfdepth_profile(conc_doc, z, mld,
                float(self.get_config('chemical:doc_concentration_half_depth')),)
        return conc_doc

    def _sample_lognormal_diameter(self, median_diameter, sigma_ln, n):
        """
        Sample positive diameters from a log-normal distribution.
          - median_diameter is the median (or nominal) diameter [m]
          - sigma_ln is the standard deviation of ln(diameter)
        For sigma_ln <= 0, return a constant array.
        """
        median_diameter = float(median_diameter)
        sigma_ln = float(sigma_ln)

        if median_diameter < 0:
            raise ValueError("median_diameter must be >= 0")
        if sigma_ln < 0:
            raise ValueError("sigma_ln must be >= 0")

        if n <= 0:
            return np.empty(0, dtype=float)

        if median_diameter == 0.0:
            return np.zeros(n, dtype=float)

        if sigma_ln == 0.0:
            return np.full(n, median_diameter, dtype=float)

        return median_diameter * np.exp(np.random.normal(0.0, sigma_ln, n))

    ###########################################################################
    # Physical and chemical correction helpers
    ###########################################################################

    ### General temperature and salinity correction
    def tempcorr(self,mode,DeltaH,T_C,Tref_C):
        """Temperature correction factor for a process rate or partition coefficient.
            1) Arrhenius
               Applies a thermodynamic temperature correction relative to a reference temperature:
                   corr = exp( -(DeltaH / R) * (1/T - 1/Tref) )
            2) Q10
               Applies an empirical factor-of-two-per-10C-type scaling:
                   corr = 2^((T_C - Tref_C)/10)
            where:
                DeltaH: enthalpy-like parameter [J/mol]
                R:      8.3145 [J mol-1 K-1]
                T:      ambient temperature [K]
                Tref:   reference temperature [K]
            """
        if mode == 'Arrhenius':
            # Arrhenius uses absolute K; Q10 uses a temperature difference divided by 10 deg C.
            R = 8.3145 # J/(mol*K)
            T_K = T_C + 273.15
            Tref_K = Tref_C + 273.15
            corr = np.exp(-(DeltaH/R)*(1/T_K - 1/Tref_K))
        elif mode =='Q10':
            corr = 2**((T_C - Tref_C)/10)
        else:
            raise ValueError(f"Unknown tempcorr mode: {mode}")
        return corr

    def salinitycorr(self,Setschenow,Temperature,Salinity):
        """Salinity correction factor using a Setschenow-type relation.
        The correction is based on the salt concentration in seawater and modifies
        a partition coefficient or solubility-related quantity according to:
           Log(Kd_fin)=(Setschenow ∙ ConcSalt)+Log(Kd_T)
           corr = K_final / K_T = 10^(Setschenow * ConcSalt)
        and
           ConcSalt = (Salinity / MWsalt) * rho_sw
        where:
            Salinity:    practical salinity, treated here as g salt / kg seawater [PSU]
            MWsalt:      68.35 g/mol, representative mean molar mass of sea salts
            rho_sw:      seawater density [kg/L]
            Setschenow:  Setschenow constant [L/mol].
            Temperature: Water temperature [C]
        """

        MWsalt = 68.35 # average mass of sea water salt (g/mol) Schwarzenbach Gschwend Imboden Environmental Organic Chemistry
        Dens_sw = self.sea_water_density(T=Temperature, S=Salinity)*1e-3 # (Kg/L)

        # Salinity is approximated as g salt/kg water; rho converts to mol/L for dimensionless Setschenow
        # exponent.
        ConcSalt = (Salinity/MWsalt)*Dens_sw
        corr = 10**(Setschenow*ConcSalt)
        return corr

    ###########################################################################
    # Helpers for partitioning and species transitions
    ###########################################################################

    ### Partitioning coefficients
    # pH and pKa are dimensionless logarithms; returned species fractions are dimensionless.
    def speciation_fractions(self, diss, pH, pKa_acid, pKa_base):
        """
        Return speciation fractions as (phi_neutral, phi_anion, phi_cation).

          - acid: HA (neutral) <-> A- + H+      pKa_acid = pKa(HA)
          - base: BH+ (cation) <-> B + H+       pKa_base = pKa(BH+)  (conjugate-acid pKa)
          - amphoteric: one acidic site + one basic site, ignoring zwitterion:
                phi_neutral corresponds to the uncharged form (e.g. HA/B)
                phi_anion corresponds to deprotonated acid site (A-)
                phi_cation corresponds to protonated base site (BH+)
        """
        pH = np.asarray(pH, dtype=float)

        if diss == "nondiss":
            phi_neutral = np.ones_like(pH)
            phi_anion   = np.zeros_like(pH)
            phi_cation  = np.zeros_like(pH)
            return phi_neutral, phi_anion, phi_cation

        if diss == "acid":
            # HA neutral fraction
            phi_neutral = 1.0 / (1.0 + 10.0 ** (pH - pKa_acid))  # HA
            phi_anion   = 1.0 - phi_neutral                      # A-
            phi_cation  = np.zeros_like(pH)
            return phi_neutral, phi_anion, phi_cation

        if diss == "base":
            # pKa_base is pKa of BH+ (conjugate acid). Protonated/cationic fraction:
            phi_cation  = 1.0 / (1.0 + 10.0 ** (pH - pKa_base))  # BH+
            phi_neutral = 1.0 - phi_cation                       # B
            phi_anion   = np.zeros_like(pH)
            return phi_neutral, phi_anion, phi_cation

        if diss == "amphoteric":
            # Ignoring zwitterion: neutral + anion + cation = 1
            denom = 1.0 + 10.0 ** (pH - pKa_acid) + 10.0 ** (pKa_base - pH)
            phi_neutral = 1.0 / denom
            phi_anion   = phi_neutral * 10.0 ** (pH - pKa_acid)
            phi_cation  = phi_neutral * 10.0 ** (pKa_base - pH)
            return phi_neutral, phi_anion, phi_cation

        raise ValueError(f"Unknown dissociation mode: {diss!r}")

    def koc_correction(self, KOC_initial, KOC_neutral, KOC_anion, KOC_cation,
                      pH, diss, pKa_acid, pKa_base, eps=1e-10):
        """
        Compute a pH-dependent correction factor for KOC based on species fractions.
        The updated organic-carbon partition coefficient is obtained as a
        speciation-weighted average of the phase-specific coefficients:
            KOC_updated = (KOC_neutral * phi_neutral) +(KOC_anion * phi_anion) + (KOC_cation * phi_cation)

        KOC_initial:                        Baseline KOC used as reference.
        KOC_neutral, KOC_anion, KOC_cation: Species-specific KOC values for neutral, anionic, and cationic forms.
        pH:                                 Ambient pH controlling speciation.
        diss:                               Dissociation model {'nondiss', 'acid', 'base', 'amphoteric'}.
        pKa_acid, pKa_base :                Acid/base dissociation constants.
        eps:                                Small positive floor to avoid division by zero.
        """
        phi_neu, phi_an, phi_cat = self.speciation_fractions(diss, pH, pKa_acid, pKa_base)

        KOC_updated = (KOC_neutral * phi_neu) + (KOC_anion * phi_an) + (KOC_cation * phi_cat)
        KOC_initial = np.asarray(KOC_initial, dtype=float)

        return KOC_updated / np.maximum(KOC_initial, eps)

    def calc_KOC_sedcorr(self, KOC_sed_initial, KOC_sed_n, pKa_acid, pKa_base, pH_sed, diss,
                         KOC_sed_acid, KOC_sed_base):
        """
        Correction of KOC in sediments due to pH.

        KOC_sed_n    : neutral form KOC in sediments
        KOC_sed_acid : anionic form KOC (A-)
        KOC_sed_base : cationic form KOC (BH+)
        """
        return self.koc_correction(
            KOC_initial=KOC_sed_initial,
            KOC_neutral=KOC_sed_n,
            KOC_anion=KOC_sed_acid,
            KOC_cation=KOC_sed_base,
            pH=pH_sed,
            diss=diss,
            pKa_acid=pKa_acid,
            pKa_base=pKa_base,
        )

    def calc_KOC_watcorrSPM(self, KOC_SPM_initial, KOC_sed_n, pKa_acid, pKa_base, pH_water_SPM, diss,
                            KOC_sed_acid, KOC_sed_base):
        """
        Correction of KOC for SPM due to water pH (speciation in the water).

        KOC_sed_n: neutral-form KOC for SPM
        KOC_sed_acid: anionic-form KOC for SPM (A-)
        KOC_sed_base: cationic-form KOC for SPM (BH+)
        """
        return self.koc_correction(
            KOC_initial=KOC_SPM_initial,
            KOC_neutral=KOC_sed_n,
            KOC_anion=KOC_sed_acid,
            KOC_cation=KOC_sed_base,
            pH=pH_water_SPM,
            diss=diss,
            pKa_acid=pKa_acid,
            pKa_base=pKa_base,
        )

    def calc_KOC_watcorrDOM(self, KOC_DOM_initial, KOC_DOM_n, pKa_acid, pKa_base, pH_water_DOM, diss,
                            KOC_DOM_acid, KOC_DOM_base):
        """
        Correction of KOC for DOM due to water pH (speciation in the water).

        KOC_DOM_n    : neutral form KOC for DOM
        KOC_DOM_acid : anionic form KOC for DOM (A-)
        KOC_DOM_base : cationic form KOC for DOM (BH+)
        """
        return self.koc_correction(
            KOC_initial=KOC_DOM_initial,
            KOC_neutral=KOC_DOM_n,
            KOC_anion=KOC_DOM_acid,
            KOC_cation=KOC_DOM_base,
            pH=pH_water_DOM,
            diss=diss,
            pKa_acid=pKa_acid,
            pKa_base=pKa_base,
        )

    # All KOC components must share L/kg_OC before speciation weighting.
    def koc_updated(self, KOC_neutral, KOC_anion, KOC_cation, pH, diss, pKa_acid, pKa_base):
        """Return pH-updated KOC = sum_i(KOC_i * phi_i).."""
        phi_neu, phi_an, phi_cat = self.speciation_fractions(diss, pH, pKa_acid, pKa_base)
        return (KOC_neutral * phi_neu) + (KOC_anion * phi_an) + (KOC_cation * phi_cat)

    def _sediment_exchange_water_depth(self, idx):
        """Co-located instantaneous water depth for dissolved/sediment exchange.

        Preserve fallback-compatible sampling if water-column stretching is disabled.
        With water-column stretching, never treat fallback depth or elevation as physical data.
        Sediment layer thickness below the bed is not capped by water depth.
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        strict = bool(self.get_config('drift:water_column_stretching'))
        return np.asarray(self._instantaneous_water_depth(
            idx=idx, require_physical_bathymetry=strict,
            require_surface_height=strict), dtype=float)

    def update_transfer_rates(self, indices=None):
        """
        Update per-element transfer rates from the background matrix using local conditions.
        This routine starts from the baseline rates prepared in init_transfer_rates()
        and then modifies them for each active element based on:
            current species, pH, temperature, salinity,SPM / DOC concentrations
            sediment geometry, element f_OC values

        General workflow
        1) Copy the baseline row for each element:
               transfer_rates1D[e, :] = transfer_rates[current_species[e], :]
        2) Apply transfer_setup-specific environmental corrections
        3) For sediment adsorption:
               zero rates outside the local interaction layer
        4) For burial:
               rescale buried-sediment transfer rates by local active-layer thickness
        """
        # Default calls still replace the full rate matrix. Internal SSA calls
        # update only selected rows, using global indices in the native laws.
        rows = slice(None) if indices is None else np.asarray(indices, dtype=np.int64).ravel()
        if indices is not None and not rows.size:
            return
        select = np.flatnonzero if indices is None else lambda mask: rows[mask]
        transfer_setup = self.get_config('chemical:transfer_setup')

        if transfer_setup == 'Sandnesfj_Al':
            sal = self._validate_array_param('Aluminium salinity',
                self._env_array('sea_water_salinity', 34.0, idx=indices), ge=0.0)
            sali = np.searchsorted(self.salinity_intervals, sal, side='right') - 1
            sali = np.clip(sali, 0, len(self.salinity_intervals) - 1)
            rates = self.transfer_rates[sali, self.elements.specie if indices is None else self.elements.specie[rows], :]
            if indices is None:
                self.elements.transfer_rates1D = rates
            else:
                self.elements.transfer_rates1D[rows] = rates
            return

        if transfer_setup not in ('metals', 'custom', '137Cs_rev', 'organics'):
            raise ValueError(f"Unsupported transfer_setup: {transfer_setup}")

        specie = self.elements.specie if indices is None else self.elements.specie[rows]
        drysed_rates = self._confirmed_dry_sediment_mask(cached=True)[rows]
        rates = self.transfer_rates[specie, :].astype(np.float32, copy=False,)
        if indices is None:
            self.elements.transfer_rates1D = rates
        else:
            self.elements.transfer_rates1D[rows] = rates

        diss = self.get_config('chemical:transformations:dissociation')

        Sed_H_0 = float(self.get_config('chemical:sediment:layer_thickness'))
        Sed_L_0 = float(self.get_config('chemical:sediment:mixing_depth'))

        def _local_sediment_geometry(idx):
            '''
            Returns local sediment geometry:
                Sed_H_int   = interaction-layer thickness [m]
                Sed_L_eff   = active sediment layer thickness [m]
                water_depth = local depth [m]
                mld         = mixed-layer depth [m]
            '''
            idx = np.asarray(idx, dtype=np.int64).ravel()
            if idx.size == 0:
                empty = np.empty(0, dtype=np.float32)
                return empty, empty, empty, empty

            Sed_H_env = self._env_array('interaction_sediment_layer_thickness', 0.0, idx=idx)
            Sed_L_env = self._env_array('active_sediment_layer_thickness', 0.0, idx=idx)
            water_depth = self._sediment_exchange_water_depth(idx)
            mld = self._env_array('ocean_mixed_layer_thickness', 0.0, idx=idx)

            water_depth = np.asarray(water_depth, dtype=np.float32)
            if np.any(~np.isfinite(water_depth) | (water_depth <= 0.0)):
                raise ValueError('Invalid instantaneous exchange water depth')

            mld = np.asarray(mld, dtype=np.float32)
            mld = np.maximum(mld, 0.0)

            # Physical near-bed interaction layer used for geometric cutoff.
            # Use reader-provided interaction thickness when available, otherwise
            # fall back to the configured value, but never let it exceed local depth.
            Sed_H_nominal = np.where(Sed_H_env > 0, Sed_H_env, Sed_H_0).astype(np.float32, copy=False)
            Sed_H_int = np.minimum(Sed_H_nominal, water_depth).astype(np.float32, copy=False)

            # Active sediment layer thickness used in k14 numerator
            Sed_L_eff = np.where(
                np.isfinite(Sed_L_env) & (Sed_L_env >= 0.0),
                Sed_L_env, Sed_L_0).astype(np.float32, copy=False)

            return Sed_H_int, Sed_L_eff, water_depth, mld

        def _local_k14_and_cutoff(idx):
            '''
            computes:
                k14_corr = (Sed_L_eff / H_rate_eff) / (Sed_L_0 / Sed_H_0)
            and the geometric cutoff used to disable dissolved->sediment exchange
            for elements too far above the bed.
            '''
            Sed_H_int, Sed_L_eff, water_depth, mld = _local_sediment_geometry(idx)

            # Keep adsorption restricted to the actual interaction layer
            interaction_cutoff = np.maximum(Sed_H_int, 0.0)

            # Use a separate effective water thickness for the k14 scaling
            # If the water column is fully mixed down to the bed, use full local water depth
            # in the probability/rate calculation, but do not enlarge the geometric cutoff.
            H_rate_eff = Sed_H_int.copy()
            full_mix = (water_depth > 0.0) & (mld >= water_depth)
            H_rate_eff[full_mix] = water_depth[full_mix]

            k14_corr = np.zeros_like(Sed_L_eff, dtype=np.float32)
            if Sed_L_0 > 0 and Sed_H_0 > 0:
                valid = (Sed_L_eff > 0) & (H_rate_eff > 0)
                # Geometry correction is dimensionless; multiplies the precomputed s^-1 transition rate.
                k14_corr[valid] = (
                    (Sed_L_eff[valid] / H_rate_eff[valid]) /
                    (Sed_L_0 / Sed_H_0)
                )

            return k14_corr, interaction_cutoff, Sed_H_int, Sed_L_eff, H_rate_eff, water_depth

        def _local_burial_corr(idx):
            '''
            rescales burial by:
                burial_corr = Sed_L_0 / Sed_L_eff
            '''
            _, Sed_L_eff, _, _ = _local_sediment_geometry(idx)

            burial_corr = np.zeros_like(Sed_L_eff, dtype=np.float32)
            if Sed_L_0 > 0:
                valid = Sed_L_eff > 0
                # Burial correction is ratio of two sediment thicknesses [m/m]; rate remains s^-1.
                burial_corr[valid] = Sed_L_0 / Sed_L_eff[valid]

            return burial_corr

        def _element_foc(idx, fallback):
            """
            Return per-element f_OC for the selected elements.
            Invalid/non-positive values fall back to the provided config value.
            """
            idx = np.asarray(idx, dtype=np.int64).ravel()
            if idx.size == 0:
                return np.empty(0, dtype=np.float32)

            foc = np.asarray(self.elements.f_OC[idx], dtype=float)
            invalid = (~np.isfinite(foc)) | (foc <= 0.0) | (foc > 1.0)
            if np.any(invalid):
                foc = foc.copy()
                foc[invalid] = fallback
            return foc.astype(np.float32, copy=False)

        if transfer_setup == 'organics':
            KOWTref = self.get_config('chemical:transformations:TrefKOW')
            DH_KOC_Sed = self.get_config('chemical:transformations:DeltaH_KOC_Sed')
            DH_KOC_DOM = self.get_config('chemical:transformations:DeltaH_KOC_DOM')
            Setchenow = self.get_config('chemical:transformations:Setchenow')

            idx_DOM = select(specie == self.num_humcol)
            idx_SPM = select(specie == self.num_prev)
            idx_SED = select((specie == self.num_srev) & ~drysed_rates)

            psrev_active = hasattr(self, 'num_psrev') and self.get_config('chemical:species:Particle_slowly_reversible')
            ssrev_active = hasattr(self, 'num_ssrev') and self.get_config('chemical:species:Sediment_slowly_reversible')

            idx_PSREV = select(specie == self.num_psrev) if psrev_active else np.empty(0, dtype=np.int64)
            idx_SSREV = select((specie == self.num_ssrev) & ~drysed_rates) if ssrev_active else np.empty(0, dtype=np.int64)

            if idx_SPM.size and psrev_active:
                self.elements.transfer_rates1D[idx_SPM, self.num_psrev] = self.transfer_rates[self.num_prev, self.num_psrev]
            if idx_SED.size and ssrev_active:
                self.elements.transfer_rates1D[idx_SED, self.num_ssrev] = self.transfer_rates[self.num_srev, self.num_ssrev]

            # Config fallbacks for f_OC if element values are invalid/unset
            fOC_SPM_cfg = float(self.get_config('chemical:transformations:fOC_SPM'))
            fOC_sed_cfg = float(self.get_config('chemical:transformations:fOC_sed'))

            # Needed below for KOC/Kd
            Org2C = 0.526
            KOW = 10 ** self.get_config('chemical:transformations:LogKOW')
            # The numerical eps floor inherits the units of the KOC/Kd value being bounded; it is not
            # unitless.
            eps = 1e-30

            # --- DOM / particle / sediment KOC definitions ---
            if diss == 'nondiss':
                KOC_sed = self.get_config("chemical:transformations:KOC_sed")
                if KOC_sed < 0:
                    KOC_sed = 2.62 * KOW ** 0.82  # L/kgOC

                KOC_SPM = KOC_sed

                KOC_DOM = self.get_config("chemical:transformations:KOC_DOM")
                if KOC_DOM < 0:
                    KOC_DOM = 2.88 * KOW ** 0.67  # L/kgOC

                # DOM -> LMM : unchanged (DOM uses Org2C, not element f_OC)
                if idx_DOM.size:
                    T = self._env_array('sea_water_temperature', 10.0, idx=idx_DOM)
                    S = self._env_array('sea_water_salinity', 34.0, idx=idx_DOM)

                    Kd_DOM = np.maximum(KOC_DOM * Org2C, eps)
                    k_des_DOM = self.k_ads / Kd_DOM

                    self.elements.transfer_rates1D[idx_DOM, self.num_lmm] = (
                        k_des_DOM /
                        self.tempcorr("Arrhenius", DH_KOC_DOM, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

                # Particle reversible -> LMM : per-element f_OC
                if idx_SPM.size:
                    T = self._env_array('sea_water_temperature', 10.0, idx=idx_SPM)
                    S = self._env_array('sea_water_salinity', 34.0, idx=idx_SPM)
                    foc_spm = _element_foc(idx_SPM, fOC_SPM_cfg)

                    Kd_SPM = np.maximum(KOC_SPM * foc_spm, eps)
                    k_des_SPM = self.k_ads / Kd_SPM

                    self.elements.transfer_rates1D[idx_SPM, self.num_lmm] = (
                        k_des_SPM /
                        self.tempcorr("Arrhenius", DH_KOC_Sed, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

                # Sediment reversible -> LMM : per-element f_OC
                if idx_SED.size:
                    T = self._sediment_bottom_water_array('sea_water_temperature', 10.0, idx=idx_SED)
                    S = self._sediment_bottom_water_array('sea_water_salinity', 34.0, idx=idx_SED)
                    foc_sed = _element_foc(idx_SED, fOC_sed_cfg)

                    Kd_sed = np.maximum(KOC_sed * foc_sed, eps)
                    k_des_sed = self.k_ads / Kd_sed

                    self.elements.transfer_rates1D[idx_SED, self.num_lmm] = (
                        k_des_sed /
                        self.tempcorr("Arrhenius", DH_KOC_Sed, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

                # Slowly reversible compartments unchanged
                if idx_PSREV.size:
                    T = self._env_array('sea_water_temperature', 10.0, idx=idx_PSREV)
                    S = self._env_array('sea_water_salinity', 34.0, idx=idx_PSREV)
                    self.elements.transfer_rates1D[idx_PSREV, self.num_prev] = (
                        self.k53_0 /
                        self.tempcorr("Arrhenius", DH_KOC_Sed, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

                if idx_SSREV.size:
                    T = self._sediment_bottom_water_array('sea_water_temperature', 10.0, idx=idx_SSREV)
                    S = self._sediment_bottom_water_array('sea_water_salinity', 34.0, idx=idx_SSREV)
                    self.elements.transfer_rates1D[idx_SSREV, self.num_srev] = (
                        self.k64_0 /
                        self.tempcorr("Arrhenius", DH_KOC_Sed, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

            else:
                pKa_acid = self.get_config('chemical:transformations:pKa_acid')
                if pKa_acid < 0 and diss in ['acid', 'amphoteric']:
                    raise ValueError("pKa_acid must be positive")

                pKa_base = self.get_config('chemical:transformations:pKa_base')
                if pKa_base < 0 and diss in ['base', 'amphoteric']:
                    raise ValueError("pKa_base must be positive")

                KOC_sed_n = self.get_config('chemical:transformations:KOC_sed')
                if KOC_sed_n < 0:
                    if diss == 'acid':
                        KOC_sed_n = 10 ** ((0.54 * np.log10(KOW)) + 1.11)
                    elif diss == 'base':
                        KOC_sed_n = 10 ** ((0.37 * np.log10(KOW)) + 1.70)
                    elif diss == 'amphoteric':
                        KOC_sed_n = 10 ** ((0.50 * np.log10(KOW)) + 1.13)

                KOC_sed_acid = self.get_config('chemical:transformations:KOC_sed_acid')
                if KOC_sed_acid < 0:
                    if diss in ("acid", "amphoteric"):
                        KOC_sed_acid = 10 ** (0.11 * np.log10(KOW) + 1.54)
                    else:
                        KOC_sed_acid = 0.0  # Absent species: no empirical coefficient required.

                KOC_sed_base = self.get_config('chemical:transformations:KOC_sed_base')
                if KOC_sed_base < 0:
                    if diss in ("base", "amphoteric"):
                        KOC_sed_base = 10.0 ** ((pKa_base ** 0.65) * ((KOW / (KOW + 1.0)) ** 0.14))
                    else:
                        KOC_sed_base = 0.0  # Absent species: no empirical coefficient required.

                KOC_DOM_n = self.get_config('chemical:transformations:KOC_DOM')
                if KOC_DOM_n < 0:
                    KOC_DOM_n = (0.08 * KOW) / Org2C

                KOC_DOM_acid = self.get_config('chemical:transformations:KOC_DOM_acid')
                if KOC_DOM_acid < 0:
                    if diss in ("acid", "amphoteric"):
                        KOC_DOM_acid = (0.08 * 10 ** (np.log10(KOW) - 3.5)) / Org2C
                    else:
                        KOC_DOM_acid = 0.0  # Absent species: no empirical coefficient required.

                KOC_DOM_base = self.get_config('chemical:transformations:KOC_DOM_base')
                if KOC_DOM_base < 0:
                    if diss in ("base", "amphoteric"):
                        KOC_DOM_base = (0.08 * 10 ** (np.log10(KOW) - 3.5)) / Org2C
                    else:
                        KOC_DOM_base = 0.0  # Absent species: no empirical coefficient required.

                # DOM -> LMM : unchanged (DOM uses Org2C, not element f_OC)
                if idx_DOM.size:
                    T = self._env_array('sea_water_temperature', 10.0, idx=idx_DOM)
                    S = self._env_array('sea_water_salinity', 34.0, idx=idx_DOM)
                    pH = self._env_array('sea_water_ph_reported_on_total_scale', 8.1, idx=idx_DOM)

                    KOC_DOM_loc = self.koc_updated(
                        KOC_DOM_n, KOC_DOM_acid, KOC_DOM_base,
                        pH=pH, diss=diss, pKa_acid=pKa_acid, pKa_base=pKa_base
                    )
                    Kd_DOM = np.maximum(KOC_DOM_loc * Org2C, eps)
                    k_des_DOM = self.k_ads / Kd_DOM

                    self.elements.transfer_rates1D[idx_DOM, self.num_lmm] = (
                        k_des_DOM /
                        self.tempcorr("Arrhenius", DH_KOC_DOM, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

                # Particle reversible -> LMM : per-element f_OC
                if idx_SPM.size:
                    T = self._env_array('sea_water_temperature', 10.0, idx=idx_SPM)
                    S = self._env_array('sea_water_salinity', 34.0, idx=idx_SPM)
                    pH = self._env_array('sea_water_ph_reported_on_total_scale', 8.1, idx=idx_SPM)
                    foc_spm = _element_foc(idx_SPM, fOC_SPM_cfg)

                    KOC_SPM_loc = self.koc_updated(
                        KOC_sed_n, KOC_sed_acid, KOC_sed_base,
                        pH=pH, diss=diss, pKa_acid=pKa_acid, pKa_base=pKa_base
                    )
                    Kd_SPM = np.maximum(KOC_SPM_loc * foc_spm, eps)
                    k_des_SPM = self.k_ads / Kd_SPM

                    self.elements.transfer_rates1D[idx_SPM, self.num_lmm] = (
                        k_des_SPM /
                        self.tempcorr("Arrhenius", DH_KOC_Sed, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

                # Sediment reversible -> LMM : per-element f_OC
                if idx_SED.size:
                    T = self._sediment_bottom_water_array('sea_water_temperature', 10.0, idx=idx_SED)
                    S = self._sediment_bottom_water_array('sea_water_salinity', 34.0, idx=idx_SED)
                    pH = self._env_array('pH_sediment', 6.9, idx=idx_SED)
                    foc_sed = _element_foc(idx_SED, fOC_sed_cfg)

                    KOC_sed_loc = self.koc_updated(
                        KOC_sed_n, KOC_sed_acid, KOC_sed_base,
                        pH=pH, diss=diss, pKa_acid=pKa_acid, pKa_base=pKa_base
                    )
                    Kd_sed = np.maximum(KOC_sed_loc * foc_sed, eps)
                    k_des_sed = self.k_ads / Kd_sed

                    self.elements.transfer_rates1D[idx_SED, self.num_lmm] = (
                        k_des_sed /
                        self.tempcorr("Arrhenius", DH_KOC_Sed, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

                # Slowly reversible compartments unchanged
                if idx_PSREV.size:
                    T = self._env_array('sea_water_temperature', 10.0, idx=idx_PSREV)
                    S = self._env_array('sea_water_salinity', 34.0, idx=idx_PSREV)
                    self.elements.transfer_rates1D[idx_PSREV, self.num_prev] = (
                        self.k53_0 /
                        self.tempcorr("Arrhenius", DH_KOC_Sed, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

                if idx_SSREV.size:
                    T = self._sediment_bottom_water_array('sea_water_temperature', 10.0, idx=idx_SSREV)
                    S = self._sediment_bottom_water_array('sea_water_salinity', 34.0, idx=idx_SSREV)
                    self.elements.transfer_rates1D[idx_SSREV, self.num_srev] = (
                        self.k64_0 /
                        self.tempcorr("Arrhenius", DH_KOC_Sed, T, KOWTref) /
                        self.salinitycorr(Setchenow, T, S)
                    )

            # Adsorption-side rates remain unchanged in this formulation
            idx_LMM = select(specie == self.num_lmm)
            if idx_LMM.size:
                # Organic adsorption requires kg SPM/L: g/m3 * 1e-6 = kg/L.
                concSPM = self._spm_g_m3(idx_LMM) * 1e-6
                self.elements.transfer_rates1D[idx_LMM, self.num_prev] = self.k_ads * concSPM

                # DOC [mmol C/kg seawater] -> DOM [kg DOM/L seawater].
                # rho(T,S) [kg seawater/m3] -> kg/L via 1e-3 m3/L.
                T = self._env_array('sea_water_temperature', 10.0, idx=idx_LMM)
                S = self._env_array('sea_water_salinity', 34.0, idx=idx_LMM)
                rho_w = np.asarray(self.sea_water_density(T=T, S=S), dtype=float)
                if (rho_w.shape != idx_LMM.shape or
                        np.any(~np.isfinite(rho_w) | (rho_w <= 0.0))):
                    raise ValueError('DOC adsorption requires positive finite local seawater density [kg/m3]')
                # 12e-3 [g C/mmol C] / 0.526 [g C/g DOM] * 1e-3 [kg/g] completes the conversion.
                concDOM = (self._doc_mmolkg(idx_LMM) * 12e-3 *
                           (rho_w * 1e-3) / 0.526 * 1e-3)
                self.elements.transfer_rates1D[idx_LMM, self.num_humcol] = self.k_ads * concDOM

                if hasattr(self, 'num_srev'):
                    k14_corr, interaction_cutoff, _, _, _, water_depth = _local_k14_and_cutoff(idx_LMM)
                    rate_local = self.transfer_rates[self.num_lmm, self.num_srev] * k14_corr
                    Zmin = -water_depth
                    dist_to_seabed = self._z_array(idx_LMM) - Zmin
                    rate_local[(dist_to_seabed < 0.0) | (dist_to_seabed > interaction_cutoff)] = 0.0
                    self.elements.transfer_rates1D[idx_LMM, self.num_srev] = rate_local

        elif transfer_setup == 'metals':
            idx_LMM = select(specie == self.num_lmm)
            if idx_LMM.size:
                # Metal adsorption requires kg SPM/m3: g/m3 * 1e-3 = kg/m3.
                concSPM = self._spm_g_m3(idx_LMM) * 1e-3

                Kd0 = self.get_config('chemical:transformations:Kd')
                S0 = self.get_config('chemical:transformations:S0')
                Dc = self.get_config('chemical:transformations:Dc')

                sed_dens = self.get_config('chemical:sediment:density')
                sed_f = self.get_config('chemical:sediment:effective_fraction')
                sed_phi = self.get_config('chemical:sediment:corr_factor')
                sed_poro = self.get_config('chemical:sediment:porosity')

                salinity = self._env_array('sea_water_salinity', 34.0, idx=idx_LMM)
                if S0 > 0:
                    salinity = self._validate_array_param(
                        'Metal Kd correction salinity', salinity, ge=0.0)
                    # Increasing salinity lowers metal affinity for the solid phase.
                    Kd = Kd0 * S0 / (S0 + salinity)
                else:
                    Kd = np.full(idx_LMM.size, Kd0, dtype=np.float32)

                # Metal Kd [m3/kg] x C_SPM [kg/m3] is dimensionless; Dc supplies s^-1.
                self.elements.transfer_rates1D[idx_LMM, self.num_prev] = Dc * Kd * concSPM

                if hasattr(self, 'num_srev'):
                    k14_corr, interaction_cutoff, Sed_H_int, Sed_L_eff, H_rate_eff, water_depth = _local_k14_and_cutoff(idx_LMM)

                    k14_local = np.zeros_like(Sed_L_eff, dtype=np.float32)
                    valid = (Sed_L_eff > 0) & (H_rate_eff > 0)
                    k14_local[valid] = (
                        Dc * Kd[valid] * Sed_L_eff[valid] * sed_dens *
                        (1.0 - sed_poro) * sed_f * sed_phi / H_rate_eff[valid])

                    Zmin = -water_depth
                    dist_to_seabed = self._z_array(idx_LMM) - Zmin
                    k14_local[(dist_to_seabed < 0.0) | (dist_to_seabed > interaction_cutoff)] = 0.0

                    self.elements.transfer_rates1D[idx_LMM, self.num_srev] = k14_local

        elif transfer_setup in ('137Cs_rev', 'custom'):
            if hasattr(self, 'num_lmm') and hasattr(self, 'num_srev'):
                idx_LMM = select(specie == self.num_lmm)
                if idx_LMM.size:
                    k14_corr, interaction_cutoff, _, _, _, water_depth = _local_k14_and_cutoff(idx_LMM)
                    rate_local = self.transfer_rates[self.num_lmm, self.num_srev] * k14_corr

                    Zmin = -water_depth
                    dist_to_seabed = self._z_array(idx_LMM) - Zmin
                    rate_local[(dist_to_seabed < 0.0) | (dist_to_seabed > interaction_cutoff)] = 0.0

                    self.elements.transfer_rates1D[idx_LMM, self.num_srev] = rate_local

        if hasattr(self, 'num_sburied'):
            # Confirmed dry sediment must not retain background burial rates.
            self.elements.transfer_rates1D[select(drysed_rates), self.num_sburied] = 0.0
            if hasattr(self, 'num_srev'):
                idx = select((specie == self.num_srev) & ~drysed_rates)
                if idx.size:
                    burial_corr = _local_burial_corr(idx)
                    self.elements.transfer_rates1D[idx, self.num_sburied] = (
                        self.transfer_rates[self.num_srev, self.num_sburied] * burial_corr)

            if hasattr(self, 'num_ssrev'):
                idx = select((specie == self.num_ssrev) & ~drysed_rates)
                if idx.size:
                    burial_corr = _local_burial_corr(idx)
                    self.elements.transfer_rates1D[idx, self.num_sburied] = (
                        self.transfer_rates[self.num_ssrev, self.num_sburied] * burial_corr)

            if hasattr(self, 'num_sirrev'):
                idx = select((specie == self.num_sirrev) & ~drysed_rates)
                if idx.size:
                    burial_corr = _local_burial_corr(idx)
                    self.elements.transfer_rates1D[idx, self.num_sburied] = (
                        self.transfer_rates[self.num_sirrev, self.num_sburied] * burial_corr)

    def _compact_transition_arrays(self, changed_idx=None, old_species=None, new_species=None):
        """
        Normalize compact transition inputs.
        Returns only true species changes:
            idx, sp_in, sp_out
        Each returned array has the same length.
        """
        if changed_idx is None and old_species is None and new_species is None:
            return None, None, None

        if changed_idx is not None and old_species is not None and new_species is None:
            raise TypeError(
                "Compact transition methods now expect "
                "changed_idx, old_species, and new_species. "
                "Do not call them with full sp_in, sp_out arrays."
            )

        if changed_idx is None or old_species is None or new_species is None:
            raise ValueError(
                "changed_idx, old_species, and new_species must all be provided."
            )

        idx = np.asarray(changed_idx, dtype=np.int64).ravel()
        sp_in = np.asarray(old_species, dtype=int).ravel()
        sp_out = np.asarray(new_species, dtype=int).ravel()

        if not (idx.size == sp_in.size == sp_out.size):
            raise ValueError(
                "changed_idx, old_species, and new_species must have the same length."
            )

        changed = sp_in != sp_out

        return idx[changed], sp_in[changed], sp_out[changed]

    def _assign_bed_critstress_factor(self, idx):
        '''
        Assign persistent heterogeneity factors for bed critical stress.
        If sub-grid heterogeneity is enabled:
            critstress_factor ~ lognormal(mean=1)
        otherwise:
            critstress_factor = 1
        This factor multiplies the nominal resuspension critical stress and is used to
        represent unresolved spatial variability in bed erodibility.
        '''
        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            return

        if (not self._legacy_sediment_exchange() and
                self.get_config('chemical:sediment:use_critstress_heterogeneity')):
            self.elements.critstress_factor[idx] = self._sample_critstress_factor(idx.size)
        else:
            self.elements.critstress_factor[idx] = 1.0

    def update_chemical_fOC(self, changed_idx=None, old_species=None, new_species=None):
        """
        Update element organic-carbon fractions only for elements that changed species.

        Compact transition input:
            changed_idx : global element indices that changed species
            old_species : species before transition
            new_species : species after transition

        Rules:
          1) Entering particle family from a non-particle family:
                 f_OC <- local particle f_OC
          2) Entering sediment family from a non-sediment family:
                 f_OC <- local sediment f_OC
          3) Transitions within the same family preserve f_OC.
          4) Dissolved / DOM-like species do not receive a new f_OC.
        """
        idx_all, sp_in, sp_out = self._compact_transition_arrays(
            changed_idx=changed_idx,
            old_species=old_species,
            new_species=new_species,
        )

        if idx_all is None or idx_all.size == 0:
            return

        particle_species = []
        if hasattr(self, 'num_prev'):
            particle_species.append(self.num_prev)
        if hasattr(self, 'num_psrev'):
            particle_species.append(self.num_psrev)
        if hasattr(self, 'num_pirrev'):
            particle_species.append(self.num_pirrev)

        sediment_species = []
        if hasattr(self, 'num_srev'):
            sediment_species.append(self.num_srev)
        if hasattr(self, 'num_ssrev'):
            sediment_species.append(self.num_ssrev)
        if hasattr(self, 'num_sirrev'):
            sediment_species.append(self.num_sirrev)
        if hasattr(self, 'num_sburied'):
            sediment_species.append(self.num_sburied)

        def _isin(values, species):
            if len(species) == 0:
                return np.zeros(values.shape, dtype=bool)
            return np.isin(values, species)

        was_particle = _isin(sp_in, particle_species)
        is_particle = _isin(sp_out, particle_species)

        was_sediment = _isin(sp_in, sediment_species)
        is_sediment = _isin(sp_out, sediment_species)

        entered_particle = is_particle & (~was_particle)
        if np.any(entered_particle):
            idx = idx_all[entered_particle]
            self.elements.f_OC[idx] = self._local_particle_fOC(idx)

        entered_sediment = is_sediment & (~was_sediment)
        if np.any(entered_sediment):
            idx = idx_all[entered_sediment]
            self.elements.f_OC[idx] = self._local_sediment_fOC(idx)

    def update_chemical_diameter(self, changed_idx=None, old_species=None, new_species=None):
        """Update the sole persistent carrier-size state after species changes.

        Rules:
          * sediment -> particle and particle -> sediment preserve positive diameter;
          * direct non-particle -> sediment acquires local bed d50;
          * ordinary non-DOC -> particle acquires the SPM diameter distribution;
          * Humic colloid/Polymer -> particle aggregation acquires the DOC-aggregate
            diameter distribution;
          * entering LMM/ionic/colloid/Humic/Polymer resets diameter to zero.
        """
        if changed_idx is None or old_species is None or new_species is None:
            return
        idx_all = np.asarray(changed_idx, dtype=np.int64).ravel()
        sp_in = np.asarray(old_species, dtype=int).ravel()
        sp_out = np.asarray(new_species, dtype=int).ravel()
        if idx_all.size == 0:
            return
        if not (idx_all.size == sp_in.size == sp_out.size):
            raise ValueError('changed_idx, old_species, and new_species must have the same length.')
        changed = sp_in != sp_out
        if not np.any(changed):
            return
        idx_all, sp_in, sp_out = idx_all[changed], sp_in[changed], sp_out[changed]

        dia_part = float(self.get_config('chemical:particle_diameter'))
        dia_doc = float(self.get_config('chemical:doc_particle_diameter'))
        sigma_part_ln = float(self.get_config('chemical:particle_diameter_uncertainty'))
        sigma_doc_ln = float(self.get_config('chemical:doc_particle_diameter_uncertainty'))

        particle_species = [getattr(self, a) for a in ('num_prev','num_psrev','num_pirrev') if hasattr(self,a)]
        sediment_species = [getattr(self, a) for a in ('num_srev','num_ssrev','num_sirrev','num_sburied') if hasattr(self,a)]
        dissolved_species = [getattr(self, a) for a in ('num_lmm','num_lmmanion','num_lmmcation','num_col') if hasattr(self,a)]
        doclike_species = [getattr(self, a) for a in ('num_humcol','num_polymer') if hasattr(self,a)]

        def _isin(values, species):
            return np.isin(values, species) if species else np.zeros(values.shape, dtype=bool)
        def _sample(idx, median, sigma, label):
            idx = np.asarray(idx, dtype=np.int64).ravel()
            if idx.size:
                vals = self._sample_lognormal_diameter(median_diameter=median, sigma_ln=sigma, n=idx.size)
                if np.any(~np.isfinite(vals) | (vals <= 0.0)):
                    raise ValueError(f'{label} carrier diameter must be finite and > 0')
                self.elements.diameter[idx] = vals
        def _assign(idx, values, label):
            idx = np.asarray(idx, dtype=np.int64).ravel()
            if not idx.size:
                return
            arr = np.asarray(values, dtype=float)
            if arr.ndim == 0:
                arr = np.full(idx.size, float(arr), dtype=float)
            else:
                arr = arr.ravel()
            if arr.size != idx.size or np.any(~np.isfinite(arr) | (arr <= 0.0)):
                raise ValueError(f'{label} carrier diameter must be finite and > 0')
            self.elements.diameter[idx] = arr

        was_particle, is_particle = _isin(sp_in, particle_species), _isin(sp_out, particle_species)
        was_sediment, is_sediment = _isin(sp_in, sediment_species), _isin(sp_out, sediment_species)
        is_dissolved = _isin(sp_out, dissolved_species)
        is_doclike = _isin(sp_out, doclike_species)
        was_doclike = _isin(sp_in, doclike_species)

        entered_particle = is_particle & (~was_particle)
        if np.any(entered_particle):
            # Sediment -> particle is resuspension: preserve the sediment carrier size.
            preserved = entered_particle & was_sediment
            if np.any(preserved):
                vals = np.asarray(self.elements.diameter[idx_all[preserved]], dtype=float)
                if np.any(~np.isfinite(vals) | (vals <= 0.0)):
                    raise ValueError('Resuspended sediment requires a resolved positive carrier diameter')

            from_other = entered_particle & (~was_sediment)
            if np.any(from_other):
                aggregate = from_other & was_doclike
                _sample(idx_all[aggregate], dia_doc, sigma_doc_ln, 'DOC aggregate')
                ordinary = from_other & (~was_doclike)
                _sample(idx_all[ordinary], dia_part, sigma_part_ln, 'SPM')

        entered_sediment = is_sediment & (~was_sediment)
        if np.any(entered_sediment):
            deposited = entered_sediment & was_particle
            if np.any(deposited):
                vals = np.asarray(self.elements.diameter[idx_all[deposited]], dtype=float)
                if np.any(~np.isfinite(vals) | (vals <= 0.0)):
                    raise ValueError('Depositing particle requires a positive carrier diameter')
            direct = entered_sediment & (~was_particle)
            if np.any(direct):
                _assign(idx_all[direct], self._local_bed_d50(idx=idx_all[direct]), 'local bed')

        zero_state = is_dissolved | is_doclike
        if np.any(zero_state):
            self.elements.diameter[idx_all[zero_state]] = 0.0



    def sorption_to_sediments(self, changed_idx=None, old_species=None, new_species=None):
        """
        Move newly sorbed dissolved elements onto the seabed.

        Compact transition input:
            changed_idx : global element indices that changed species
            old_species : species before transition
            new_species : species after transition

        If an element transitions:
            LMM / LMMcation -> Sediment reversible

        then:
            z      <- -local_water_depth
            moving <- 0

        Only changed elements are inspected and modified.
        """
        if not hasattr(self, 'num_srev') and not (self.get_config('drift:water_column_stretching') and any(hasattr(self, k) for k in ('num_ssrev', 'num_sirrev', 'num_sburied'))):
            logger.debug(
                "No sediment reversible specie initiated, "
                "sorption_to_sediments was skipped"
            )
            return

        idx_all, sp_in, sp_out = self._compact_transition_arrays(
            changed_idx=changed_idx,
            old_species=old_species,
            new_species=new_species,
        )

        if idx_all is None or idx_all.size == 0:
            return

        # With dynamic water depth, every new sediment-bound species must
        # reach z=-H immediately, not only LMM/LMMcation -> reversible sediment.
        # This covers particulate -> bed and buried/slow/irreversible destinations
        # when present in the configured transition graph. Do not alter legacy.
        if self.get_config('drift:water_column_stretching'):
            bed_codes = [getattr(self, name) for name in
                         ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
                         if hasattr(self, name)]
            entered_bed = np.isin(sp_out, bed_codes) & ~np.isin(sp_in, bed_codes)
            if np.any(entered_bed):
                idx = idx_all[entered_bed]
                depth = np.asarray(self._sediment_exchange_water_depth(idx), dtype=float)
                if depth.shape != (idx.size,) or np.any(~np.isfinite(depth) | (depth <= 0.0)):
                    raise ValueError('Invalid instantaneous sediment sorption depth')
                self.elements.z[idx] = -depth
                self.elements.moving[idx] = 0
            return

        touched_parts = []

        if self.get_config('chemical:species:LMM') and hasattr(self, 'num_lmm'):
            loc = (sp_out == self.num_srev) & (sp_in == self.num_lmm)
            if np.any(loc):
                idx = idx_all[loc]
                depth = self._sediment_exchange_water_depth(idx)

                self.elements.z[idx] = -depth
                self.elements.moving[idx] = 0
                touched_parts.append(idx)

        if self.get_config('chemical:species:LMMcation') and hasattr(self, 'num_lmmcation'):
            loc = (sp_out == self.num_srev) & (sp_in == self.num_lmmcation)
            if np.any(loc):
                idx = idx_all[loc]
                depth = self._sediment_exchange_water_depth(idx)

                self.elements.z[idx] = -depth
                self.elements.moving[idx] = 0
                touched_parts.append(idx)

        # Avoid global O(N) z clipping.
        # Only these touched elements could have been modified here.
        if touched_parts:
            touched = np.concatenate(touched_parts)
            above_surface = self.elements.z[touched] > 0.0

            if np.any(above_surface):
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "Number of sorbed elements lowered down to sea surface: %s",
                        int(np.count_nonzero(above_surface)),
                    )
                self.elements.z[touched[above_surface]] = 0.0

    def desorption_from_sediments(self, changed_idx=None, old_species=None, new_species=None):
        """
        Move newly desorbed sediment elements back into the water column.

        Compact transition input:
            changed_idx : global element indices that changed species
            old_species : species before transition
            new_species : species after transition

        If an element transitions:
            Sediment reversible -> LMM / LMMcation
        then:
            z      <- -local_water_depth + desorption_depth
            moving <- 1

        Optional Gaussian perturbation:
            z <- z + Normal(0, desorption_depth_uncert)
        Only changed elements are inspected and modified.
        """
        if not hasattr(self, 'num_srev') and not (self.get_config('drift:water_column_stretching') and any(hasattr(self, k) for k in ('num_ssrev', 'num_sirrev', 'num_sburied'))):
            logger.debug(
                "No sediment reversible specie initiated, "
                "desorption_from_sediments was skipped"
            )
            return

        idx_all, sp_in, sp_out = self._compact_transition_arrays(
            changed_idx=changed_idx,
            old_species=old_species,
            new_species=new_species,
        )

        if idx_all is None or idx_all.size == 0:
            return

        # All bed -> suspended transitions use one source-qualified depth-bounded
        # release coordinate. Includes particulate daughters of slow/irreversible
        # bed pools where such a transition is explicitly configured; this does
        # not change the transition rates or activate buried sediment species.
        if self.get_config('drift:water_column_stretching'):
            bed_codes = [getattr(self, name) for name in
                         ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied')
                         if hasattr(self, name)]
            left_bed = np.isin(sp_in, bed_codes) & ~np.isin(sp_out, bed_codes)
            if np.any(left_bed):
                idx = idx_all[left_bed]
                depth = np.asarray(self._sediment_exchange_water_depth(idx), dtype=float)
                if depth.shape != (idx.size,) or np.any(~np.isfinite(depth) | (depth <= 0.0)):
                    raise ValueError('Invalid instantaneous sediment release depth')
                release_depth = float(self.get_config('chemical:sediment:desorption_depth'))
                release_std = float(self.get_config('chemical:sediment:desorption_depth_uncert'))
                if not np.isfinite(release_depth) or release_depth < 0.0 or \
                   not np.isfinite(release_std) or release_std < 0.0:
                    raise ValueError('Invalid sediment release depth or uncertainty')
                z_new = -depth + np.minimum(release_depth, depth)
                if release_std > 0.0:
                    z_new = z_new + np.random.normal(0.0, release_std, idx.size)
                z_new = np.minimum(0.0, np.maximum(-depth, z_new))
                if np.any(~np.isfinite(z_new)):
                    raise ValueError('Nonfinite sediment release position')
                self.elements.z[idx] = z_new
                self.elements.moving[idx] = 1
            return

        desorption_depth = float(
            self.get_config('chemical:sediment:desorption_depth')
        )
        std = float(
            self.get_config('chemical:sediment:desorption_depth_uncert')
        )

        def _apply_desorption(idx):
            """
            Apply sediment -> dissolved release for a compact index subset.
            """
            idx = np.asarray(idx, dtype=np.int64).ravel()

            if idx.size == 0:
                return

            depth = self._sediment_exchange_water_depth(idx)
            # In shallow water, do not release above a distance larger than local depth.
            desorption_depth_eff = np.minimum(desorption_depth, depth)
            z_new = -depth + desorption_depth_eff

            if std > 0:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "Adding uncertainty for desorption from sediments: %s m",
                        std,
                    )
                z_new += np.random.normal(0.0, std, idx.size)
            # Keep desorbed elements inside the local water column.
            z_new = np.maximum(z_new, -depth)
            z_new = np.minimum(z_new, 0.0)

            self.elements.z[idx] = z_new
            self.elements.moving[idx] = 1

        if self.get_config('chemical:species:LMM') and hasattr(self, 'num_lmm'):
            loc = (sp_out == self.num_lmm) & (sp_in == self.num_srev)
            if np.any(loc):
                _apply_desorption(idx_all[loc])

        if self.get_config('chemical:species:LMMcation') and hasattr(self, 'num_lmmcation'):
            loc = (sp_out == self.num_lmmcation) & (sp_in == self.num_srev)
            if np.any(loc):
                _apply_desorption(idx_all[loc])

    ###########################################################################
    # Main partitioning function
    ###########################################################################

    def update_partitioning(self):
        """Integrate the native chemical transition network over one timestep.

        Exponential holding times and rate-weighted destinations allow multiple
        chemical events. Time and horizontal position remain fixed for sampling;
        each event retains the native species, property and sediment side effects.
        Ordinary environment and rate rows are restored for the downstream split.
        """
        n = self.num_elements_active()
        if n == 0:
            return
        dt = float(self.time_step.total_seconds())
        if not np.isfinite(dt) or dt < 0:
            raise ValueError('Invalid chemical partitioning interval')
        if dt == 0:
            return
        if not hasattr(self, '_transition_destinations'):
            self._build_transition_destination_cache()

        # Only continuing paths need fresh environmental samples and rates.
        provenance = ('last_environment_provenance',
                      'last_environment_profile_provenance',
                      'last_environment_provenance_sources',
                      'last_environment_source_available', 'last_environment_invalid',
                      'last_environment_provenance_time')
        caches = ('_seabed_environment_values', '_seabed_environment_provenance',
                  '_sediment_bottom_water_values', '_sediment_bottom_water_provenance')
        original_rates = self.elements.transfer_rates1D
        original_environment = self.environment
        original_provenance = {k: getattr(self.env, k, None) for k in provenance}
        original_caches = {k: getattr(self, k, {}) for k in caches}
        original_ids = np.asarray(self.elements.ID).copy()
        self.elements.transfer_rates1D = original_rates.copy()
        self.environment = original_environment.copy()
        for k in (*provenance[:2], 'last_environment_invalid'):
            setattr(self.env, k, {name: value.copy() if k != provenance[1] else value
                                 for name, value in (
                                     (original_provenance[k] or {}) if k == 'last_environment_invalid'
                                     else original_provenance[k]).items()})
        for k, values in original_caches.items():
            setattr(self, k, {name: value.copy() if k in caches[2:] else value
                              for name, value in values.items()})
        remaining = np.full(n, dt, dtype=float)
        try:
            while np.any(remaining > 0):
                K = self.elements.transfer_rates1D
                if K.shape != (n, self.nspecies) or np.any(~np.isfinite(K) | (K < 0)):
                    raise ValueError('Invalid chemical transfer rates')
                species = np.asarray(self.elements.specie)
                eligible = ((remaining > 0) & (self.elements.status == 0) &
                            ~self._confirmed_dry_sediment_mask(cached=True))
                elapsed = remaining.copy()
                changed_idx_parts, old_species_parts, new_species_parts = [], [], []
                for src, dests in enumerate(self._transition_destinations):
                    if not dests.size:
                        continue
                    idx = np.flatnonzero(eligible & (species == src))
                    rates = np.asarray(K[np.ix_(idx, dests)], dtype=float)
                    total = rates.sum(axis=1)
                    positive = total > 0
                    idx, rates, total = idx[positive], rates[positive], total[positive]
                    if not idx.size:
                        continue
                    wait = -np.log1p(-np.random.random(idx.size)) / total
                    if np.any(~np.isfinite(wait) | (wait <= 0)):
                        raise ValueError('Invalid chemical holding time')
                    hit = wait < remaining[idx]
                    idx, rates, total, wait = idx[hit], rates[hit], total[hit], wait[hit]
                    if not idx.size:
                        continue
                    cdf = np.cumsum(rates, axis=1)
                    draw = np.random.random(idx.size) * total
                    pos = np.minimum((cdf <= draw[:, None]).sum(axis=1), dests.size - 1)
                    if np.any(rates[np.arange(idx.size), pos] <= 0):
                        raise ValueError('Zero-rate chemical destination')
                    elapsed[idx] = wait
                    changed_idx_parts.append(idx)
                    old_species_parts.append(np.full(idx.size, src, dtype=np.int32))
                    new_species_parts.append(dests[pos].astype(np.int32, copy=False))
                if not changed_idx_parts:
                    break
                changed_idx = np.concatenate(changed_idx_parts)
                old_species = np.concatenate(old_species_parts)
                new_species = np.concatenate(new_species_parts)
                # Guard floating-point non-progress, rather than truncating paths.
                left = remaining[changed_idx] - elapsed[changed_idx]
                if np.any(left >= remaining[changed_idx]):
                    raise RuntimeError('Chemical partitioning time did not advance')
                remaining -= elapsed
                previous_z = np.asarray(self.elements.z, dtype=float).copy()
                ntr = changed_idx.size
                logger.info("Number of transformations: %s", ntr)

                # Apply new species only to transformed elements.
                self.elements.specie[changed_idx] = new_species

                # Assign bed_critstress_factor to elements that entered the sediment pool.
                bed_species = []
                for attr in ('num_srev', 'num_ssrev', 'num_sirrev', 'num_sburied'):
                    if hasattr(self, attr):
                        bed_species.append(getattr(self, attr))

                if bed_species:
                    entered_bed = np.zeros(ntr, dtype=bool)
                    for bed_sp in bed_species:
                        entered_bed |= (new_species == bed_sp) & (old_species != bed_sp)
                    if np.any(entered_bed):
                        self._assign_bed_critstress_factor(changed_idx[entered_bed])

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("old species: %s", old_species)
                    logger.debug("new species: %s", new_species)

                # Bookkeeping:
                # count transitions iin -> iout among transformed elements.
                #   flat_index = iin * nspecies + iout
                # Counts all pairs in one bincount call.
                flat = old_species.astype(np.int64) * self.nspecies + new_species.astype(np.int64)
                counts = np.bincount(flat, minlength=self.nspecies * self.nspecies)
                self.ntransformations += counts.reshape(self.nspecies, self.nspecies)

                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("Number of transformations total:\n%s", self.ntransformations)

                # Update chemical properties after transformations.
                self.update_chemical_diameter(
                    changed_idx=changed_idx, old_species=old_species,
                    new_species=new_species,)


                self.update_chemical_fOC(
                    changed_idx=changed_idx, old_species=old_species,
                    new_species=new_species,)

                self.sorption_to_sediments(
                    changed_idx=changed_idx, old_species=old_species,
                    new_species=new_species,)

                self.desorption_from_sediments(
                    changed_idx=changed_idx, old_species=old_species,
                    new_species=new_species,
                )
                if np.any(remaining > 0):
                    kept = self._refresh_partitioning_subset(np.sort(changed_idx), previous_z)
                    if kept is not None:
                        remaining = remaining[kept]
                        n = remaining.size
        finally:
            # Native local removal preserves survivor order. Restore only their
            # original ordinary samples; the native terminal ledger is retained.
            live = (slice(None) if self.num_elements_active() == original_ids.size
                    else np.isin(original_ids, self.elements.ID))
            self.elements.transfer_rates1D = original_rates if isinstance(live, slice) else original_rates[live]
            self.environment = original_environment if isinstance(live, slice) else original_environment[live]
            for k, v in original_provenance.items():
                if not isinstance(live, slice) and k in provenance[:2]:
                    v = {name: value[live] if k == provenance[0] else value[:, live]
                         for name, value in v.items()}
                elif not isinstance(live, slice) and k == 'last_environment_invalid':
                    v = {key: value[:, live] if key[1] else value[live]
                         for key, value in (v or {}).items()}
                setattr(self.env, k, v)
            for k, v in original_caches.items():
                setattr(self, k, v if isinstance(live, slice) else
                        {name: value[live] for name, value in v.items()})

    def _refresh_partitioning_subset(self, indices, previous_z):
        """Refresh selected continuing paths directly on the native model."""
        n = self.num_elements_active()
        setup = self.get_config('chemical:transfer_setup')
        scalars = ['f_OC_spm']  # carrier side effects in all native networks
        concentrations = []
        if setup == 'organics':
            scalars[:0] = ['sea_water_temperature', 'sea_water_salinity']
            if self.get_config('chemical:transformations:dissociation') != 'nondiss':
                scalars.append('sea_water_ph_reported_on_total_scale')
            concentrations = ['spm', 'doc']
        elif setup in ('metals', 'Sandnesfj_Al'):
            scalars.insert(0, 'sea_water_salinity')
            if setup == 'metals':
                concentrations = ['spm']
        # Bottom-water T/S enter organic sediment desorption laws only.
        bottom = ('sea_water_temperature', 'sea_water_salinity') if setup == 'organics' else ()
        bed = [getattr(self, k) for k in ('num_srev', 'num_ssrev') if hasattr(self, k)]
        z0 = previous_z[indices]
        changed_depth = np.abs(np.asarray(self.elements.z[indices], dtype=float) - z0) > (
            1e-12 * np.maximum(1.0, np.abs(z0)))
        rejected = np.zeros(n, dtype=bool)
        rows = indices[changed_depth]
        if rows.size:
            self._refresh_poststretch_native_scalar_environment(
                previous_z, partitioning_fields=scalars, indices=rows, rejected=rejected)
            rows = rows[~rejected[rows]]
            if rows.size and concentrations:
                self._refresh_poststretch_native_doc_spm(
                    previous_z, partitioning_fields=concentrations, indices=rows, rejected=rejected)
        if bottom:
            rows = indices[~rejected[indices]]
            rows = rows[np.isin(self.elements.specie[rows], bed) &
                        ~self._confirmed_dry_sediment_mask(cached=True)[rows]]
            # At fixed time and position, keep previously qualified bottom values.
            needed = np.zeros(rows.size, dtype=bool)
            for name in bottom:
                if name in self.required_variables and self._has_reader_variable(name):
                    value = self._sediment_bottom_water_values.get(name)
                    needed |= True if value is None else ~np.isfinite(value[rows])
            rows = rows[needed]
            if rows.size:
                self._refresh_sediment_sampling_environment(
                    partitioning_fields=bottom, indices=rows, rejected=rejected)
        rows = indices[~rejected[indices]]
        if rows.size:
            self.update_transfer_rates(rows)
            rates = self.elements.transfer_rates1D[rows]
            if rates.shape != (rows.size, self.nspecies) or np.any(~np.isfinite(rates) | (rates < 0)):
                raise ValueError('Invalid destination transfer rates')
        if np.any(rejected):
            rates = self.elements.transfer_rates1D
            kept = self._deactivate_particle_local(rejected, reason='missing_data')
            # transfer_rates1D is temporary, not a registered element variable.
            self.elements.transfer_rates1D = rates[kept]
            return kept
        return None

    ###########################################################################
    # Helpers for terminal velocity and particle transport properties
    ###########################################################################

    def update_terminal_velocity(self, Tprofiles=None,
                                 Sprofiles=None, z_index=None):
        """Calculate terminal velocity only for elements that can actually settle/rise.

        according to
        S. Sundby (1983): A one-dimensional model for the vertical
        distribution of pelagic fish eggs in the mixed layer
        Deep Sea Research (30) pp. 645-661

        Method copied from ibm.f90 module of LADIM:
        Vikebo, F., S. Sundby, B. Aadlandsvik and O. Otteraa (2007),
        Fish. Oceanogr. (16) pp. 216-228

        - terminal_velocity is set to zero for all elements first
        - only moving elements with diameter > 0 are evaluated
        - immobile sediment/buried elements and dissolved zero-diameter elements
          do not require temperature, salinity, density, viscosity, or Stokes
          settling calculations

      Sign convention:
        W = (1 / mu) * (1 / 18) * g * d^2 * (rho_water - rho_particle)

        If rho_particle > rho_water, then W is negative, corresponding to
        downward settling in the OpenDrift z convention.
        """
        g = 9.81  # m s-2
        # Always reset first.
        # This prevents stale terminal velocities for elements that became immobile
        # or changed to zero diameter since the previous timestep.
        self.elements.terminal_velocity[:] = 0.0

        # Only particles that are moving and have a nonzero diameter can have
        # nonzero terminal velocity.
        idx = np.flatnonzero(
            (np.asarray(self.elements.moving) != 0) &
            (np.asarray(self.elements.diameter) > 0.0)
        )
        if idx.size == 0:
            return

        # Particle properties that determine settling/rising velocity.
        partsize = np.asarray(self.elements.diameter[idx], dtype=float)
        DENSpart = np.asarray(self.elements.density[idx], dtype=float)

        # Prepare interpolation of temperature and salinity profiles only for the
        # selected elements. This avoids interpolating profiles for sedimented,
        # buried, dissolved, or otherwise non-moving zero-diameter elements.
        profile_ref = Tprofiles if Tprofiles is not None else Sprofiles

        if profile_ref is not None:
            if z_index is None:
                from scipy.interpolate import interp1d
                z_i = range(profile_ref.shape[0])
                z_index = interp1d(
                    -self.environment_profiles['z'],
                    z_i,
                    bounds_error=False,
                )
            zi = z_index(-np.asarray(self.elements.z[idx], dtype=float))
            upper = np.maximum(np.floor(zi).astype(np.int64), 0)
            lower = np.minimum(upper + 1, profile_ref.shape[0] - 1)
            weight_upper = 1.0 - (zi - upper)

        # Temperature at selected element positions.
        # If profiles are not passed, use the already interpolated reader values
        # from self.environment. Otherwise interpolate from the provided profiles.
        if Tprofiles is None:
            T0 = np.asarray(self.environment.sea_water_temperature[idx], dtype=float)
        else:
            T0 = (
                Tprofiles[upper, idx] * weight_upper +
                Tprofiles[lower, idx] * (1.0 - weight_upper)
            )
        # Salinity at selected element positions.
        if Sprofiles is None:
            S0 = np.asarray(self.environment.sea_water_salinity[idx], dtype=float)
        else:
            S0 = (
                Sprofiles[upper, idx] * weight_upper +
                Sprofiles[lower, idx] * (1.0 - weight_upper)
            )
        # Water density and particle-water density difference.
        DENSw = self.sea_water_density(T=T0, S=S0)
        dr = DENSw - DENSpart

        # Dynamic viscosity of seawater.
        # Typical value is around 0.0014 kg m-1 s-1.
        my_w = seawater_dynamic_viscosity(T0, S0)

        # Terminal velocity for low Reynolds numbers / Stokes settling:
        # Stokes velocity [m/s]; negative values indicate sinking for particle density > water.
        W = (1.0 / my_w) * (1.0 / 18.0) * g * partsize**2 * dr
        # Write only selected elements. All others remain zero.
        self.elements.terminal_velocity[idx] = W

    ###########################################################################
    # Helpers for sediment properties and bed maps
    ###########################################################################





    def _local_bed_d50(self, idx=None):
        """Return local bed median grain size d50 [m] as an environmental property.

        Priority is mapped ``sea_floor_d50`` where finite/positive, then positive
        configured ``chemical:sediment:d50``. USER exchange thresholds never
        suppress or reject the map.
        """
        fallback = float(self.get_config('chemical:sediment:d50'))
        if not np.isfinite(fallback) or fallback <= 0.0:
            raise ValueError('chemical:sediment:d50 must be finite and > 0')
        if idx is None:
            try:
                n = self.num_elements_active()
            except Exception:
                n = 0
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
            n = idx.size
        if not hasattr(self, 'environment'):
            return np.full(n, fallback, dtype=float)
        d50 = self._optional_env_array('sea_floor_d50', idx=idx)
        if d50 is None:
            return np.full(n, fallback, dtype=float)
        return self._sanitize_positive_with_fallback(d50, fallback)

    def _local_erodibility_Kd(self, idx=None):
        """
        Return local cohesive excess-stress erosion slope Kd [kg m-2 s-1 Pa-1].

        Priority:
          1) environment.sea_floor_erodibility_Kd if supplied by a reader
          2) config fallback chemical:sediment:erodibility_Kd

        Negative or non-finite mapped values are replaced by the config fallback.
        Zero is allowed and locally disables cohesive erosion.
        """
        fallback = float(self.get_config('chemical:sediment:erodibility_Kd'))
        n = self.num_elements_active() if idx is None else np.asarray(idx, dtype=np.int64).ravel().size
        Kd = self._optional_env_array('sea_floor_erodibility_Kd', idx=idx)
        if Kd is None:
            return np.full(n, fallback, dtype=float)
        out = np.asarray(Kd, dtype=float).copy()
        invalid = (~np.isfinite(out)) | (out < 0.0)
        if np.any(invalid):
            out[invalid] = fallback
        return out

    def _local_resuspension_critstress_map(self, idx=None):
        """
        Return an optional local mapped resuspension critical shear stress [Pa].

        Priority:
          1) environment.sea_floor_resuspension_critstress

        Returns None if no mapped critical-stress reader is available.
        Invalid mapped values (non-finite or <= 0) are left as NaN so the caller can
        fall back element-wise to the configured / computed threshold.
        """
        tau = self._optional_env_array('sea_floor_resuspension_critstress', idx=idx)
        if tau is None:
            return None
        out = np.asarray(tau, dtype=float).copy()
        invalid = (~np.isfinite(out)) | (out <= 0.0)
        if np.any(invalid):
            out[invalid] = np.nan
        return out

    def _element_exchange_diameter(self, idx=None):
        """Return authoritative positive element diameter for grain-size physics.

        A transported element must retain its own diameter; local seabed grain
        size cannot replace missing carrier state.
        """
        if idx is None:
            out = np.asarray(self.elements.diameter, dtype=float)
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
            out = np.asarray(self.elements.diameter[idx], dtype=float)
        out = np.asarray(out, dtype=float).copy()
        if np.any(~np.isfinite(out) | (out <= 0.0)):
            raise ValueError('Grain-size-dependent exchange requires finite positive elements.diameter')
        return out



    def _sanitize_foc(self, values, fallback):
        """
        Return finite local f_OC values, replacing invalid entries with a fallback.
            invalid = non-finite OR outside (0, 1]
            out[invalid] = fallback

        This helper is used to sanitize environmental or per-element organic-carbon
        fractions before using them in Kd = KOC * f_OC calculations.
    """
        self._validate_array_param('Organic-carbon fraction fallback', fallback, gt=0.0, le=1.0)
        values = np.ma.asarray(values, dtype=float).filled(np.nan)
        out = values.copy()
        invalid = (~np.isfinite(out)) | (out <= 0.0) | (out > 1.0)
        if np.any(invalid):
            out[invalid] = fallback
        return out

    def _local_particle_fOC(self, idx=None):
        """
        Return local organic-carbon fraction for particle-bound water-column carriers.
        Priority:
          1) use environment.f_OC_spm if actually provided by a reader
          2) otherwise use config fallback chemical:transformations:fOC_SPM
        Invalid values are sanitized with _sanitize_foc().
        """
        fallback = float(self.get_config('chemical:transformations:fOC_SPM'))
        foc = self._optional_env_array('f_OC_spm', idx=idx)
        if foc is None:
            if idx is None:
                n = self.num_elements_active()
            else:
                n = np.asarray(idx, dtype=np.int64).ravel().size
            return np.full(n, fallback, dtype=float)
        return self._sanitize_foc(foc, fallback)

    def _local_sediment_fOC(self, idx=None):
        """
        Return local organic-carbon fraction for sediment-bound species.
        Priority:
          1) use environment.f_OC_sed if actually provided by a reader
          2) otherwise use config fallback chemical:transformations:fOC_sed
        Invalid values are sanitized with _sanitize_foc().
        """
        fallback = float(self.get_config('chemical:transformations:fOC_sed'))
        foc = self._optional_env_array('f_OC_sed', idx=idx)
        if foc is None:
            if idx is None:
                n = self.num_elements_active()
            else:
                n = np.asarray(idx, dtype=np.int64).ravel().size
            return np.full(n, fallback, dtype=float)
        return self._sanitize_foc(foc, fallback)

    def _assign_fOC_to_elements(self, idx, particle_foc=None, sediment_foc=None):
        """
        Assign per-element f_OC values after seeding or species reassignment (self.elements.f_OC[idx]).
        1) Identify which selected elements belong to a particle family:
               {prev, psrev, pirrev}
        2) Identify which selected elements belong to a sediment family:
               {srev, ssrev, sirrev, sburied}
        3) If particle_foc is provided:
               assign it only to particle-family elements
        4) If sediment_foc is provided:
               assign it only to sediment-family elements
        5) Dissolved / colloidal / non-carrier species are left unchanged
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            return

        specie = np.asarray(self.elements.specie[idx], dtype=int)

        particle_species = []
        if hasattr(self, 'num_prev'):
            particle_species.append(self.num_prev)
        if hasattr(self, 'num_psrev'):
            particle_species.append(self.num_psrev)
        if hasattr(self, 'num_pirrev'):
            particle_species.append(self.num_pirrev)
        sediment_species = []
        if hasattr(self, 'num_srev'):
            sediment_species.append(self.num_srev)
        if hasattr(self, 'num_ssrev'):
            sediment_species.append(self.num_ssrev)
        if hasattr(self, 'num_sirrev'):
            sediment_species.append(self.num_sirrev)
        if hasattr(self, 'num_sburied'):
            sediment_species.append(self.num_sburied)

        if particle_foc is not None and len(particle_species) > 0:
            mask = np.isin(specie, particle_species)
            if np.any(mask):
                pf = self._sanitize_foc(particle_foc, self.get_config('chemical:transformations:fOC_SPM'))
                if pf.ndim == 0:
                    self.elements.f_OC[idx[mask]] = float(pf)
                else:
                    self.elements.f_OC[idx[mask]] = pf[mask]

        if sediment_foc is not None and len(sediment_species) > 0:
            mask = np.isin(specie, sediment_species)
            if np.any(mask):
                sf = self._sanitize_foc(sediment_foc, self.get_config('chemical:transformations:fOC_sed'))
                if sf.ndim == 0:
                    self.elements.f_OC[idx[mask]] = float(sf)
                else:
                    self.elements.f_OC[idx[mask]] = sf[mask]

    ###########################################################################
    # Helpers for bed shear stress and wave/current stress
    ###########################################################################

    def _wave_reader_array(self, name, idx=None):
        """Explicitly supplied field only, preserving masked values as NaN.

        Accept attached-reader fields and explicit ``environment:constant:*``
        values, including exact zero. Generic environment fallbacks are never
        interpreted as supplied wave forcing.
        """
        if not self._has_explicit_environment_source(name):
            return None
        raw = getattr(self.environment, name, None)
        if raw is None:
            return None
        values = np.ma.asarray(raw, dtype=float).filled(np.nan)
        n = self.num_elements_active()
        if values.ndim == 0 or values.size == 1:
            count = n if idx is None else np.asarray(idx).size
            out = np.full(count, float(values.reshape(-1)[0]), dtype=float)
        else:
            if values.ndim != 1 or values.size != n:
                raise ValueError(f'{name} must be scalar or have one value per active element.')
            out = values.copy() if idx is None else values[np.asarray(idx, dtype=np.int64)]
        return self._decode_policy_missing(name, out)

    def _required_wave_environment_array(self, name, idx=None):
        """Return already-loaded wave forcing without re-checking reader availability.

        Reader capability is validated once by _validate_wave_stress_source()
        before the run starts. This helper is therefore only responsible for
        retrieving the values already placed in ``self.environment`` for the
        current timestep and active elements.

        A missing attribute here is an internal lifecycle/environment-loading
        inconsistency, not a reader-availability decision. Masked values are
        preserved as NaN so the calling physics routine can reject invalid local
        values before they enter a calculation.
        """
        raw = getattr(self.environment, name, None)
        if raw is None:
            raise RuntimeError(
                f'Required wave forcing {name!r} was validated before the run, '
                'but is absent from the current environment state.'
            )
        values = np.ma.asarray(raw, dtype=float).filled(np.nan)
        n = self.num_elements_active()
        if values.ndim == 0 or values.size == 1:
            count = n if idx is None else np.asarray(idx).size
            out = np.full(count, float(values.reshape(-1)[0]), dtype=float)
        else:
            if values.ndim != 1 or values.size != n:
                raise ValueError(f'{name} must be scalar or have one value per active element.')
            out = values.copy() if idx is None else values[np.asarray(idx, dtype=np.int64)]
        return self._decode_policy_missing(name, out)

    def _stress_forcing_gap_mask(self, name, idx=None, *,
                                 require_provenance=False, allow_fallback=False):
        """Identify unresolved forcing, allowing only explicitly qualified fallback rows."""
        n = self.num_elements_active() if idx is None else np.asarray(idx).size
        codes = self._environment_provenance_array(name, idx=idx)
        if codes is None:
            manager = getattr(self, 'env', None)
            if name in (getattr(manager, 'last_environment_provenance', None) or {}):
                raise RuntimeError(f'{name} and active provenance are misaligned')
            if require_provenance:
                raise RuntimeError(f'CALCULATED wave stress requires Environment fallback provenance for {name}.')
            return np.zeros(n, dtype=bool)
        if np.shape(codes) != (n,):
            raise RuntimeError(f'{name} and active provenance are misaligned')
        return ((codes == self.env.PROVENANCE_HARD_MISSING) |
                ((codes == self.env.PROVENANCE_FALLBACK) & ~np.asarray(allow_fallback, dtype=bool)))

    def _bottom_velocity_components(self, idx=None):
        """Return bottom-layer velocity components.
        This helper only accepts dedicated bottom-layer velocity fields:
            - x_bottom_sea_water_velocity
            - y_bottom_sea_water_velocity
        No fallback to depth-averaged or full-column velocity is used.
        """
        reader = self._wave_reader_array
        u_b = reader('x_bottom_sea_water_velocity', idx=idx)
        v_b = reader('y_bottom_sea_water_velocity', idx=idx)

        if u_b is None or v_b is None:
            return None, None

        return (np.where(self._stress_forcing_gap_mask('x_bottom_sea_water_velocity', idx),
                         np.nan, u_b),
                np.where(self._stress_forcing_gap_mask('y_bottom_sea_water_velocity', idx),
                         np.nan, v_b))

    def _depth_averaged_velocity_components(self, idx=None):
        """Return depth-averaged velocity components for bulk friction laws.
        This helper reads:
            - x_depth_averaged_sea_water_velocity
            - y_depth_averaged_sea_water_velocity
    """
        reader = self._wave_reader_array
        u_da = reader('x_depth_averaged_sea_water_velocity', idx=idx)
        v_da = reader('y_depth_averaged_sea_water_velocity', idx=idx)

        if u_da is None or v_da is None:
            return None, None

        return (np.where(self._stress_forcing_gap_mask('x_depth_averaged_sea_water_velocity', idx),
                         np.nan, u_da),
                np.where(self._stress_forcing_gap_mask('y_depth_averaged_sea_water_velocity', idx),
                         np.nan, v_da))

    def _hydraulic_radius_array(self, idx=None):
        """Returns hydraulic radius [m] for bulk friction laws: valid reader value, configured value, then depth.

        The priority applies separately to each element. Generic environment
        fallback zeros do not take precedence over bulk_hydraulic_radius.
        compute_bottom_shear_stress retains its existing cap at local depth.
        """
        n = self.num_elements_active() if idx is None else np.asarray(idx).size
        radius = self._wave_reader_array('hydraulic_radius', idx=idx)
        if radius is None:
            radius = np.full(n, np.nan, dtype=float)
        else:
            radius = np.asarray(radius, dtype=float).copy()
        valid = np.isfinite(radius) & (radius > 0.0)
        configured = float(self.get_config('chemical:sediment:bulk_hydraulic_radius'))
        if not np.isfinite(configured):
            raise ValueError('bulk_hydraulic_radius must be finite; use zero to select depth.')
        if configured > 0.0:
            radius[~valid] = configured
        else:
            if self.get_config('drift:water_column_stretching'):
                depth = np.asarray(self._instantaneous_water_depth(
                    idx=idx, require_physical_bathymetry=True,
                    require_surface_height=True), dtype=float)
            else:
                depth = np.asarray(self._env_array(
                    'sea_floor_depth_below_sea_level', 1.0, idx=idx), dtype=float)
            radius[~valid] = depth[~valid]
        if np.any(~np.isfinite(radius)):
            raise ValueError('Hydraulic-radius fallback contains non-finite water depth.')
        return np.maximum(radius, 1e-12)

    def _current_stress_source(self):
        """Return explicitly selected current-stress source (no AUTO mode)."""
        source = self.get_config('chemical:sediment:current_stress_source')
        if source not in ('CALCULATED', 'DIRECT'):
            raise ValueError(f'Unknown current_stress_source: {source!r}')
        return source

    def _resolve_current_stress_source(self):
        """Freeze the explicit current-stress source and check DIRECT capability.

        A reader advertising sea_floor_current_stress never switches a
        CALCULATED run to DIRECT. Explicit DIRECT always requires an attached
        reader, even if no current-stress process is active; an absent source
        is a configuration error. Local invalid/missing DIRECT values still
        raise during physics and never fall back to CALCULATED.
        """
        source = self._current_stress_source()
        current_stress_needed = bool(
            ((not self._legacy_sediment_exchange()) and
             (self.get_config('chemical:sediment:enable_deposition') or
              self.get_config('chemical:sediment:enable_resuspension'))) or
            self._oxygen_permeability_dispersion_active()
        )
        has_reader = self._has_reader_variable('sea_floor_current_stress')
        if source == 'DIRECT' and current_stress_needed and not has_reader:
            raise ValueError(
                "chemical:sediment:current_stress_source='DIRECT' requires "
                "an attached reader supplying sea_floor_current_stress. "
                "No reader advertises that variable; choose CALCULATED or "
                "attach the required direct-stress reader.")

        # This flag is consumed only by the existing direct-stress accessor.
        # It denotes explicit, preflight-validated DIRECT selection, not
        # automatic reader preference.
        self._direct_current_stress_reader_available = (
            source == 'DIRECT' and current_stress_needed and has_reader)
        self._resolved_current_stress_source = source
        if current_stress_needed:
            if source == 'DIRECT':
                logger.info('Current bed-stress source=DIRECT (reader-supplied '
                            'sea_floor_current_stress).')
            else:
                logger.info('Current bed-stress source=CALCULATED (mode=%s); '
                            'reader-supplied direct stress is ignored.',
                            self.get_config('chemical:sediment:stress_param_mode'))
        return source

    def _resolve_other_stress_source(self):
        """Resolve the optional directional other-stress source as one pair.

        The contribution is used only when sediment exchange and
        ``chemical:sediment:include_other_stress`` are enabled. Neither component
        supplied means that the optional contribution is absent. Supplying exactly
        one component is an error because treating the missing partner as zero
        would silently change the supplied stress direction.
        """
        sediment_exchange_enabled = bool(
            self.get_config('chemical:sediment:enable_deposition') or
            self.get_config('chemical:sediment:enable_resuspension')
        )
        needed = bool(
            sediment_exchange_enabled and not self._legacy_sediment_exchange() and
            self.get_config('chemical:sediment:include_other_stress')
        )
        x_name = 'x_sea_floor_other_stress'
        y_name = 'y_sea_floor_other_stress'
        has_x = bool(needed and self._has_explicit_environment_source(x_name))
        has_y = bool(needed and self._has_explicit_environment_source(y_name))

        if not needed:
            self._other_stress_source_pair_status = 'INACTIVE'
        elif has_x != has_y:
            supplied = x_name if has_x else y_name
            missing = y_name if has_x else x_name
            self._other_stress_source_available = False
            self._other_stress_source_pair_status = 'PARTIAL_ERROR'
            self._data_quality_note_virtual(
                'directional_other_stress_pair', 'hard_missing', 1)
            raise ValueError(
                'Directional other bed stress is an atomic x/y forcing pair: '
                f'{supplied!r} is supplied but {missing!r} is missing. Supply both '
                'signed Pa components or neither component.'
            )

        self._other_stress_source_available = bool(has_x and has_y)
        if needed:
            self._other_stress_source_pair_status = (
                'AVAILABLE' if self._other_stress_source_available else 'ABSENT')
            if self._other_stress_source_available:
                logger.info(
                    'Other bed-stress source=DIRECTIONAL (reader/constant supplied '
                    'x_sea_floor_other_stress and y_sea_floor_other_stress).')
            else:
                logger.info(
                    'Other bed-stress source=ABSENT; neither directional component '
                    'is supplied, so the optional contribution is omitted.')
        return self._other_stress_source_available

    def _remove_unavailable_direct_stress_for_exchange(self, do_dep, do_res, sediment_oxygen=False):
        """Remove only particles needing locally unavailable selected bed stress.

        DIRECT and CALCULATED forcing keep their source and structural checks.
        Never replace unavailable stress with zero. Sediment oxygen dispersion
        requests current stress only.
        """
        exchange = bool((do_dep or do_res) and not self._legacy_sediment_exchange())
        use_current = bool(
            (exchange or sediment_oxygen) and
            self._current_stress_source() == 'DIRECT' and
            getattr(self, '_direct_current_stress_reader_available', False))
        use_calculated_current = bool(
            (exchange or sediment_oxygen) and
            self._current_stress_source() == 'CALCULATED')
        use_wave = bool(
            exchange and self.get_config('chemical:sediment:include_wave_stress') and
            self._wave_stress_source() == 'DIRECT')
        use_calculated_wave = bool(
            exchange and self.get_config('chemical:sediment:include_wave_stress') and
            self._wave_stress_source() == 'CALCULATED')
        use_other = bool(
            exchange and self.get_config('chemical:sediment:include_other_stress') and
            getattr(self, '_other_stress_source_available', False))
        if not (use_current or use_wave or use_other or
                use_calculated_current or use_calculated_wave):
            return
        # Check only particles that would actually request bed stress this
        # timestep. In particular, a suspended particle far above the bottom
        # does not need bed shear stress for deposition.
        n = int(self.num_elements_active())
        species = np.asarray(self.elements.specie, dtype=np.int64)
        z = np.asarray(self.elements.z, dtype=float)
        if species.shape != (n,) or z.shape != (n,):
            raise RuntimeError('Bed-exchange particle state and IDs misaligned')
        eligible = np.zeros(n, dtype=bool)
        stretching = self.get_config('drift:water_column_stretching')
        if exchange and do_dep:
            types = [getattr(self, water) for water, bed in
                     (('num_prev', 'num_srev'), ('num_psrev', 'num_ssrev'),
                      ('num_pirrev', 'num_sirrev'))
                     if hasattr(self, water) and hasattr(self, bed)]
            susp = np.flatnonzero(np.isin(species, types))
            if susp.size:
                if stretching:
                    depths = self._sediment_exchange_water_depth(susp)
                else:
                    depths = np.asarray(self._env_array(
                        'sea_floor_depth_below_sea_level',10000.0,idx=susp),dtype=float)
                layer = np.asarray(self._env_array(
                    'interaction_sediment_layer_thickness',0.0,idx=susp),dtype=float)
                fallback_thickness = float(self.get_config('chemical:sediment:layer_thickness'))
                depth_layer = np.minimum(np.where(layer>0.,layer,fallback_thickness),
                                         np.maximum(depths,0.))
                if stretching:
                    near_bed = self._water_column_seabed_eligibility(
                        z[susp],depths,role='deposition',
                        interaction_thickness=depth_layer)
                else:
                    tol = 1e-6*np.maximum(depths,1.0)
                    distance = z[susp]+depths
                    near_bed = (distance>=-tol)&(distance<=np.maximum(depth_layer,1e-12))
                eligible[susp] = near_bed
        drysed = (self._confirmed_dry_sediment_mask(cached=True)
                  if stretching and ((exchange and do_res) or sediment_oxygen)
                  else np.zeros(n, dtype=bool))
        if exchange and do_res:
            types = [getattr(self, bed) for water, bed in
                     (('num_prev', 'num_srev'), ('num_psrev', 'num_ssrev'),
                      ('num_pirrev', 'num_sirrev'))
                     if hasattr(self, water) and hasattr(self, bed)]
            bed = np.flatnonzero(np.isin(species,types))
            if stretching and bed.size:
                bed = bed[~drysed[bed]]
            if bed.size:
                if stretching:
                    depths = self._sediment_exchange_water_depth(bed)
                    on_bed = self._water_column_seabed_eligibility(
                        z[bed],depths,role='anchored')
                else:
                    depths = np.asarray(self._env_array(
                        'sea_floor_depth_below_sea_level',10000.0,idx=bed),dtype=float)
                    on_bed = z[bed]<=-depths
                eligible[bed] = on_bed
        if sediment_oxygen:
            types = [getattr(self, k) for k in
                     ('num_srev', 'num_ssrev', 'num_sirrev') if hasattr(self, k)]
            eligible |= np.isin(species, types) & ~drysed
        if not np.any(eligible):
            return
        invalid = np.zeros(n, dtype=bool)
        names = []
        if use_current:
            names.append('sea_floor_current_stress')
        if use_wave:
            names.append('sea_floor_wave_stress')
        if use_other:
            names.extend(('x_sea_floor_other_stress', 'y_sea_floor_other_stress'))
        for name in names:
            raw = getattr(self.environment, name, None)
            if raw is None:
                raise RuntimeError(f'Resolved stress field {name!r} absent from environment')
            values = np.ma.asarray(raw, dtype=float).filled(np.nan)
            if values.ndim == 0 or values.size == 1:
                tau = np.full(n, float(np.asarray(values).reshape(-1)[0]))
            elif values.ndim == 1 and values.size == n:
                tau = np.asarray(values, dtype=float)
            else:
                raise ValueError(f'{name} and active elements are misaligned')
            tau = self._decode_policy_missing(name, tau)
            tau = self._canonicalize_numerical_zero(
                tau, atol=self._BED_STRESS_ZERO_ATOL_PA)
            bad = ~np.isfinite(tau)
            if name in ('sea_floor_current_stress', 'sea_floor_wave_stress'):
                bad |= tau < 0.
            invalid |= eligible & bad

        idx = np.flatnonzero(eligible & ~invalid)
        if use_calculated_current and idx.size:
            mode = self.get_config('chemical:sediment:stress_param_mode')
            if mode in ('LOG_Z0', 'GRAIN_D50'):
                u, v = self._bottom_velocity_components(idx=idx)
                names = ('x_bottom_sea_water_velocity', 'y_bottom_sea_water_velocity')
            elif mode in ('MANNING', 'CHEZY', 'WHITE_COLEBROOK'):
                u, v = self._depth_averaged_velocity_components(idx=idx)
                names = ('x_depth_averaged_sea_water_velocity',
                         'y_depth_averaged_sea_water_velocity')
            else:
                raise ValueError(f'Unknown stress_param_mode: {mode!r}')
            if u is None or v is None:
                raise ValueError(f'{mode} requires a source for {names[0]} and {names[1]}')
            if np.shape(u) != idx.shape or np.shape(v) != idx.shape:
                raise RuntimeError('Calculated current velocity and active elements misaligned')
            bad = ~np.isfinite(u) | ~np.isfinite(v)
            if np.any(bad):
                for name in names:
                    self._data_quality_note_conditional(name, idx, np.ones(idx.size, dtype=bool))
                invalid[idx[bad]] = True

        idx = np.flatnonzero(eligible & ~invalid)
        if use_calculated_wave and idx.size:
            bad = np.zeros(idx.size, dtype=bool)
            self._calculated_wave_inputs(idx, rejected=bad)
            invalid[idx[bad]] = True
        if np.any(invalid):
            self._deactivate_particle_local(invalid, reason='missing_data')

    def _direct_current_stress_array(self, idx=None):
        """Return current local DIRECT stress values selected in prepare_run().

        This routine does not inspect reader availability.  ``prepare_run()`` has
        already frozen whether DIRECT current stress is available for the run.
        Here we only retrieve the already-loaded local environment values and
        reject missing, non-finite or negative stresses before they enter the
        physics.  Zero is a valid stress magnitude.
        """
        if self._current_stress_source() == 'CALCULATED':
            return None
        if not bool(getattr(self, '_direct_current_stress_reader_available', False)):
            raise RuntimeError(
                'DIRECT current stress must pass reader-availability preflight '
                'before use; call _resolve_current_stress_source() in run().')

        name = 'sea_floor_current_stress'
        raw = getattr(self.environment, name, None)
        if raw is None:
            raise RuntimeError(
                f'Required direct current-stress forcing {name!r} was resolved '
                'from the readers in prepare_run(), but is absent from the '
                'current environment state.')

        values = np.ma.asarray(raw, dtype=float).filled(np.nan)
        n = self.num_elements_active()
        if values.ndim == 0 or values.size == 1:
            count = n if idx is None else np.asarray(idx).size
            tau = np.full(count, float(values.reshape(-1)[0]), dtype=float)
        else:
            if values.ndim != 1 or values.size != n:
                raise ValueError(
                    f'{name} must be scalar or have one value per active element.')
            tau = values.copy() if idx is None else values[np.asarray(idx, dtype=np.int64)]

        tau = self._decode_policy_missing(name, tau)
        tau = self._canonicalize_numerical_zero(
            tau, atol=self._BED_STRESS_ZERO_ATOL_PA)
        invalid = ~np.isfinite(tau) | (tau < 0.0)
        if np.any(invalid):
            raise ValueError(
                f'{name} contains {int(invalid.sum())} invalid stress values; '
                'expected finite, non-negative magnitudes in Pa.')
        return tau

    def _required_other_stress_component_array(self, name, idx=None):
        """Return one loaded signed component of the resolved other-stress pair.

        Source availability is frozen by ``_resolve_other_stress_source()``.
        This helper only aligns the already-loaded environment value with the
        requested elements and decodes the component-specific missing sentinel.
        """
        valid_names = (
            'x_sea_floor_other_stress', 'y_sea_floor_other_stress')
        if name not in valid_names:
            raise ValueError(f'Unknown directional other-stress component: {name!r}')

        raw = getattr(self.environment, name, None)
        if raw is None:
            raise RuntimeError(
                f'Required directional other-stress forcing {name!r} was resolved '
                'before the run, but is absent from the current environment state.')

        values = np.ma.asarray(raw, dtype=float).filled(np.nan)
        n = self.num_elements_active()
        if values.ndim == 0 or values.size == 1:
            count = n if idx is None else np.asarray(idx).size
            out = np.full(count, float(values.reshape(-1)[0]), dtype=float)
        else:
            if values.ndim != 1 or values.size != n:
                raise ValueError(
                    f'{name} must be scalar or have one value per active element.')
            out = values.copy() if idx is None else values[np.asarray(idx, dtype=np.int64)]

        out = self._decode_policy_missing(name, out)
        out = self._canonicalize_numerical_zero(
            out, atol=self._BED_STRESS_ZERO_ATOL_PA)
        invalid = ~np.isfinite(out)
        if np.any(invalid):
            self._data_quality_note_virtual(
                'directional_other_stress_pair', 'hard_missing',
                int(np.count_nonzero(invalid)))
            raise ValueError(
                f'{name} contains {int(np.count_nonzero(invalid))} unresolved '
                'missing or non-finite local value(s); directional other stress '
                'requires finite signed Pa components wherever the supplied pair '
                'is evaluated.')
        return out

    def _other_stress_components(self, idx=None):
        """Return resolved directional other stress as x, y, and magnitude."""
        if not bool(getattr(self, '_other_stress_source_available', False)):
            return None
        tau_x = self._required_other_stress_component_array(
            'x_sea_floor_other_stress', idx=idx)
        tau_y = self._required_other_stress_component_array(
            'y_sea_floor_other_stress', idx=idx)
        tau = np.hypot(tau_x, tau_y)
        return tau_x, tau_y, tau

    def _wave_to_direction_array(self, idx=None):
        """Geographic propagation bearing, clockwise from north; NaN if absent.

        Prefer finite to-directions locally; fill gaps with finite from-directions
        converted by 180 degrees. Never accept the generic environment fallback
        as evidence that a direction field was actually supplied.
        """
        n = self.num_elements_active() if idx is None else np.asarray(idx).size
        direction = np.full(n, np.nan, dtype=float)
        used = []
        forcing = self._resolved_wave_forcing_names()
        for name, offset in ((forcing['to_direction'], 0.0),
                             (forcing['from_direction'], 180.0)):
            values = self._wave_reader_array(name, idx=idx)
            if values is None:
                continue
            values = np.asarray(values, dtype=float).copy()
            # Accept only roundoff-sized excursions immediately outside the
            # physical [0, 360] boundary. Arbitrary finite fill values remain
            # invalid and are never modulo-wrapped into a valid bearing.
            bearing_atol = self._WAVE_BEARING_BOUNDARY_ATOL_DEG
            finite = np.isfinite(values)
            low_boundary = finite & (values < 0.0) & (values >= -bearing_atol)
            high_boundary = finite & (values > 360.0) & (values <= 360.0 + bearing_atol)
            values[low_boundary] = 0.0
            values[high_boundary] = 360.0
            valid = (finite & (values >= 0.0) & (values <= 360.0) &
                     ~self._stress_forcing_gap_mask(name, idx))
            take = ~np.isfinite(direction) & valid
            direction[take] = (values[take] + offset) % 360.0
            if np.any(take):
                used.append(name)
        self._wave_direction_source_name = ','.join(used) if used else None
        self._wave_direction_source_convention = 'to' if used else None
        return direction

    def _bearing_to_unit_vector(self, bearing_deg):
        """
        Convert a geographic bearing (degrees clockwise from north, 'to' direction)
        to unit-vector components (x eastward, y northward).
        """
        theta = np.deg2rad(np.asarray(bearing_deg, dtype=float))
        ex = np.sin(theta)
        ey = np.cos(theta)
        return ex, ey

    def _wave_water_depth(self, idx=None, *, rejected=None):
        """
        Return actual water-column thickness [m] for CALCULATED wave stress.

        The generic ChemicalDrift/OpenDrift bathymetry fallback is retained for
        normal model operation, but it is not valid physical bathymetry for wave
        attenuation when it was inserted as a fallback. CALCULATED wave stress
        therefore rejects missing or fallback-derived bathymetry, but accepts
        finite signed fixed-datum bathymetry when tide creates a wet column. A
        reader value that is numerically equal to the generic fallback is valid.

        A non-positive final water-column thickness after applying sea-surface
        elevation is allowed and represents a locally dry point.

        DIRECT wave stress never calls this routine.
        """
        bathy = self._required_wave_environment_array(
            'sea_floor_depth_below_sea_level',
            idx=idx,)
        bathy = np.asarray(bathy, dtype=float)

        bad = ~np.isfinite(bathy)

        # The generic 10000 m fallback remains valid for ordinary water-column
        # operation. CALCULATED wave attenuation, however, requires physical
        # bathymetry. Use Environment provenance rather than numerical equality
        # so a genuine reader value of exactly 10000 m remains valid.
        bad |= self._stress_forcing_gap_mask(
            'sea_floor_depth_below_sea_level', idx, require_provenance=True)

        if np.any(bad):
            if rejected is None:
                raise ValueError(
                    'CALCULATED wave stress requires valid physical bathymetry; '
                    f'{int(np.count_nonzero(bad))} element(s) contain missing, '
                    'or fallback-derived sea_floor_depth_below_sea_level.')
            rejected |= bad

        mode = self.get_config('chemical:sediment:wave_depth_convention')

        if mode == 'MEAN_SEA_LEVEL':
            eta = self._wave_reader_array('sea_surface_height', idx=idx,)

            if eta is None:
                eta = np.asarray( self._env_array('sea_surface_height',
                        0.0, idx=idx,), dtype=float,)

            if np.any(~np.isfinite(eta)):
                if rejected is None:
                    raise ValueError(
                        'Wave-stress surface elevation contains non-finite values.')
                rejected |= ~np.isfinite(eta)

            depth = bathy + eta

        elif mode == 'INSTANTANEOUS':
            depth = bathy.copy()

        else:
            raise ValueError(
                f'Unknown wave_depth_convention: {mode!r}')

        return depth

    # Dispersion variable omega^2*h/g is dimensionless; returned wave number k is m^-1.
    def _wave_number(self, period, depth):
        """Solve omega**2=g*k*tanh(k*h) for positive period/depth arrays.

        Safeguarded Newton iteration in q=k*h; bisection completes any
        unconverged entries. Relative stopping criteria also cover shallow water.
        """
        period, depth = np.broadcast_arrays(np.asarray(period, dtype=float),
                                            np.asarray(depth, dtype=float))
        if np.any(~np.isfinite(period) | (period <= 0) |
                  ~np.isfinite(depth) | (depth <= 0)):
            raise ValueError('Dispersion requires finite, positive period and depth.')
        x = (2.0 * np.pi / period)**2 * depth / 9.81
        if np.any(~np.isfinite(x) | (x <= 0)):
            raise ValueError('Wave period/depth outside numerical dispersion range.')
        # Small-q series, intermediate smooth estimate and deep-water limit
        # are initial guesses only. Every root must pass the original residual.
        lo = np.maximum(x, np.sqrt(x))
        hi = x + np.sqrt(x)
        q = np.array(x, copy=True)
        shallow = x <= 0.1
        v = x[shallow]
        q[shallow] = np.sqrt(v) * (1.0 + v * (1.0/6.0 + v * (11.0/360.0)))
        middle = (x > 0.1) & (x < 5.0)
        v = x[middle]
        q[middle] = v / np.sqrt(np.tanh(v))
        q = np.clip(q, lo, hi)
        for _ in range(12):
            tq = np.tanh(q)
            residual = q * tq - x
            done = np.abs(residual) <= 1e-12 * x
            if np.all(done):
                return q / depth
            lo = np.where((residual < 0) & ~done, q, lo)
            hi = np.where((residual >= 0) & ~done, q, hi)
            proposal = q - residual / (tq + q * (1.0 - tq*tq))
            proposal = np.where((proposal > lo) & (proposal < hi),
                                proposal, 0.5 * (lo + hi))
            q = np.where(done, q, proposal)
        for _ in range(60):
            residual = q * np.tanh(q) - x
            done = np.abs(residual) <= 1e-12 * x
            if np.all(done):
                return q / depth
            lo = np.where((residual < 0) & ~done, q, lo)
            hi = np.where((residual >= 0) & ~done, q, hi)
            q = np.where(done, q, 0.5 * (lo + hi))
        raise RuntimeError('Wave dispersion solver failed to converge.')

    def _wave_orbital_parameters(self, height, period, depth):
        """Equivalent-wave orbital amplitude and excursion; positive inputs only.

        Retain logarithms for stress evaluation in strongly attenuated waves.
        RMS_EQUIVALENT uses Hs/sqrt(2), a narrow-band approximation at Tp.
        The returned amplitude is not the maximum of a random sea state.
        """
        height, period, depth = np.broadcast_arrays(
            np.asarray(height, dtype=float), np.asarray(period, dtype=float),
            np.asarray(depth, dtype=float))
        if np.any(~np.isfinite(height) | (height <= 0)):
            raise ValueError('Orbital calculation requires finite, positive wave height.')
        mode = self.get_config('chemical:sediment:wave_height_convention')
        if mode == 'RMS_EQUIVALENT':
            scale = np.sqrt(2.0)
        elif mode == 'SIGNIFICANT_HEIGHT':
            scale = 1.0
        else:
            raise ValueError(f'Unknown wave_height_convention: {mode!r}')
        k = self._wave_number(period, depth)
        q = k * depth
        # log(1/sinh(q)) without overflow for large q or cancellation for small q.
        log_transfer = np.log(2.0) - q - np.log(-np.expm1(-2.0*q))
        # Orbital speed u is m/s and excursion a is m; numerical logarithms use these SI reference units.
        log_u = np.log(np.pi) + np.log(height) - np.log(scale) - np.log(period) + log_transfer
        log_a = log_u + np.log(period) - np.log(2.0*np.pi)
        with np.errstate(under='ignore'):
            u = np.exp(log_u)
            a = np.exp(log_a)
        if np.any(~np.isfinite(u) | ~np.isfinite(a)):
            raise ValueError('Wave orbital parameters outside numerical range.')
        return u, a, k, log_u, log_a

    def _soulsby_wave_stress(self, log_u, log_a, ks, rho, nu):
        """Soulsby rough/smooth maximum closure; stress amplitude in Pa.

        Logarithms avoid overflow in f_w*U_w**2 at negligible orbital motion.
        A friction factor beyond float range is reported as NaN in diagnostics;
        stress remains evaluated from its finite logarithm. No empirical cap
        from the old A/z0 clipping is retained.
        """
        log_u, log_a, ks, rho, nu = np.broadcast_arrays(
            np.asarray(log_u, dtype=float), np.asarray(log_a, dtype=float),
            np.asarray(ks, dtype=float), np.asarray(rho, dtype=float),
            np.asarray(nu, dtype=float))
        if np.any(~np.isfinite(log_u) | ~np.isfinite(log_a) |
                  ~np.isfinite(ks) | (ks <= 0) | ~np.isfinite(rho) | (rho <= 0) |
                  ~np.isfinite(nu) | (nu <= 0)):
            raise ValueError('Wave friction requires finite orbital logarithms and positive ks/rho/nu.')
        log_re = log_u + log_a - np.log(nu)
        log_fr = np.log(0.237) - 0.52*(log_a - np.log(ks))
        log_fs = np.where(log_re <= np.log(5e5),
                          np.log(2.0) - 0.5*log_re,
                          np.log(0.0521) - 0.187*log_re)
        log_fw = np.maximum(log_fr, log_fs)
        # Wave friction factor is dimensionless; rho*u^2 has pressure units Pa.
        log_tau = np.log(0.5) + np.log(rho) + log_fw + 2.0*log_u
        if np.any(~np.isfinite(log_tau) | (log_tau > np.log(np.finfo(float).max))):
            raise ValueError('Calculated wave stress exceeds the numerical range.')
        fw = np.full(log_fw.shape, np.nan, dtype=float)
        representable = log_fw <= np.log(np.finfo(float).max)
        with np.errstate(under='ignore'):
            fw[representable] = np.exp(log_fw[representable])
            tau = np.exp(log_tau)
        return tau, fw

    def _jonswap_dimensionless_shape(self, gamma, spectral_points=None):
        """Return standard-JONSWAP x=f/fp grid, shape, I0 and Tm02*fp."""
        gamma = float(gamma)
        if not np.isfinite(gamma) or gamma < 1.0 or gamma >= 7.0:
            raise ValueError(
                'JONSWAP gamma must be finite and satisfy 1 <= gamma < 7.')
        if spectral_points is None:
            spectral_points = self._JONSWAP_SPECTRAL_POINTS
        spectral_points = int(spectral_points)
        if spectral_points < 64:
            raise ValueError('JONSWAP spectral grid requires at least 64 points.')
        x = np.geomspace(
            self._JONSWAP_X_MIN, self._JONSWAP_X_MAX, spectral_points)
        sigma = np.where(
            x <= 1.0, self._JONSWAP_SIGMA_LOW, self._JONSWAP_SIGMA_HIGH)
        peak = np.exp(-0.5 * ((x - 1.0) / sigma)**2)
        log_shape = -5.0*np.log(x) - 1.25*x**-4 + peak*np.log(gamma)
        shape = np.exp(log_shape)
        trapz = getattr(np, 'trapezoid', None) or np.trapz
        i0 = float(trapz(shape, x))
        i2 = float(trapz((x**2)*shape, x))
        if not np.isfinite(i0) or not np.isfinite(i2) or i0 <= 0.0 or i2 <= 0.0:
            raise ValueError('Invalid JONSWAP spectral moments.')
        tm02_fp = float(np.sqrt(i0/i2))
        return x, shape, i0, tm02_fp

    # Ra, zeta and X are dimensionless, while omega is s^-1 and roughness ks is m.
    def _tanaka_thu_wave_stress(self, u_br, omega_r, ks, rho, nu):
        """Return wave-only stress, X, friction factor and Ra (Tanaka & Thu, 1994).

        Full-range friction factor for waves alone (Tanaka and Thu, 1994,
        Eqs. 4, 10, 17, 35, 37-39 with zero current):

            Ra    = u_br a_r / nu,  a_r = u_br / omega_r
            zeta  = a_r / z0 = 30 a_r / ks
            f_L   = 2 Ra**-0.5
            f_S   = exp(-7.94 + 7.35 Ra**-0.0748)
            f_R   = exp(-7.53 + 8.07 zeta**-0.100)
            f1    = exp(-0.0513 (Ra / 2.5e5)**4.65)
            f2    = exp(-0.0101 (Ra / R1)**2.06),  R1 = 0.501 zeta**1.15
            f_w   = f2 [f1 f_L + (1 - f1) f_S] + (1 - f2) f_R

        Each weighted term is evaluated in log space, so terms whose weight is
        zero or negligible cannot overflow.  Neither fit is used outside its
        range: the smooth-turbulent law (stated for 1e5 <= Ra <= 1e7) is
        dropped for Ra < 1e5 and stops the run where Ra > 1e7 and it
        contributes more than _TT_SMOOTH_CONTRIBUTION_RTOL of f_w; the
        rough-turbulent law is used
        only for a_r/k_s >= _TT_ROUGH_A_KS_MIN, and below that it is dropped
        if its contribution, evaluated at the a_r/k_s edge, does not exceed
        _TT_ROUGH_CONTRIBUTION_RTOL of f_w, and otherwise stops the run.
        X = u_br / (ks omega_r) is returned as a descriptive diagnostic only.
        """
        u_br, omega_r, ks, rho, nu = np.broadcast_arrays(
            np.asarray(u_br, dtype=float), np.asarray(omega_r, dtype=float),
            np.asarray(ks, dtype=float), np.asarray(rho, dtype=float),
            np.asarray(nu, dtype=float))
        bad = (
            ~np.isfinite(u_br) | (u_br <= 0.0) |
            ~np.isfinite(omega_r) | (omega_r <= 0.0) |
            ~np.isfinite(ks) | (ks <= 0.0) |
            ~np.isfinite(rho) | (rho <= 0.0) |
            ~np.isfinite(nu) | (nu <= 0.0)
        )
        if np.any(bad):
            raise ValueError(
                'Tanaka-Thu wave friction requires finite positive u_br, omega_r, ks, rho and nu.')
        log_u = np.log(u_br)
        log_a = log_u - np.log(omega_r)
        log_ra = log_u + log_a - np.log(nu)
        log_zeta = log_a - np.log(ks / 30.0)
        with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
            e1 = 0.0513 * np.exp(4.65 * (log_ra - np.log(2.5e5)))
            log_r1 = np.log(0.501) + 1.15 * log_zeta
            e2 = 0.0101 * np.exp(2.06 * (log_ra - log_r1))
            log_f1 = -e1
            log_1mf1 = np.log(-np.expm1(-e1))
            log_f2 = -e2
            log_1mf2 = np.log(-np.expm1(-e2))
            log_fl = np.log(2.0) - 0.5 * log_ra
            smooth_valid = log_ra >= np.log(self._TT_SMOOTH_RA_MIN)
            # Evaluated only for Ra >= 1e5; the edge value below is discarded.
            log_fs = -7.94 + 7.35 * np.exp(
                -0.0748 * np.where(smooth_valid, log_ra, np.log(self._TT_SMOOTH_RA_MIN)))
            log_a_ks = log_a - np.log(ks)
            rough_valid = log_a_ks >= np.log(self._TT_ROUGH_A_KS_MIN)
            # The rough fit is evaluated only inside its range; outside it is
            # evaluated at the a_r/k_s = 0.2 edge, solely to test its weight.
            log_zeta_eval = np.where(
                rough_valid, log_zeta, np.log(30.0 * self._TT_ROUGH_A_KS_MIN))
            log_fr = -7.53 + 8.07 * np.exp(-0.100 * log_zeta_eval)
            log_lam = log_f2 + log_f1 + log_fl
            log_smo = np.where(smooth_valid, log_f2 + log_1mf1 + log_fs, -np.inf)
            log_rough = log_1mf2 + log_fr
            log_lam, log_smo, log_rough = (
                np.where(np.isnan(t), -np.inf, t) for t in (log_lam, log_smo, log_rough))
            log_fw_ls = np.logaddexp(log_lam, log_smo)
            rough_fraction_edge = np.exp(log_rough - log_fw_ls)
        rough_uncovered = (~rough_valid) & (
            rough_fraction_edge > self._TT_ROUGH_CONTRIBUTION_RTOL)
        if np.any(rough_uncovered):
            a_ks_bad = np.exp(log_a_ks[rough_uncovered])
            raise ValueError(
                'JONSWAP_MADSEN_TM02: the Tanaka-Thu rough-turbulent friction law is used '
                'only for a_r/k_s >= 0.2 but would carry weight at a_r/k_s down to '
                f'{float(np.min(a_ks_bad)):.3g} for {int(np.count_nonzero(rough_uncovered))} '
                'active cells (rough flow with sub-roughness excursion; no validated law).')
        with np.errstate(over='ignore', under='ignore', divide='ignore', invalid='ignore'):
            log_rough = np.where(rough_valid, log_rough, -np.inf)
            log_fw = np.logaddexp(log_fw_ls, log_rough)
            smooth_fraction = np.exp(log_smo - log_fw)
        if np.any(~np.isfinite(log_fw)):
            raise ValueError('Invalid Tanaka-Thu wave friction factor.')
        beyond = (log_ra > np.log(self._TT_SMOOTH_RA_MAX)) & (
            smooth_fraction > self._TT_SMOOTH_CONTRIBUTION_RTOL)
        if np.any(beyond):
            ra_bad = np.exp(log_ra[beyond])
            raise ValueError(
                'JONSWAP_MADSEN_TM02: the Tanaka-Thu smooth-turbulent friction law is '
                'stated for 1e5 <= Ra <= 1e7 but would carry weight at Ra up to '
                f'{float(np.max(ra_bad)):.3g} for {int(np.count_nonzero(beyond))} active cells.')
        log_tau = np.log(0.5) + np.log(rho) + log_fw + 2.0 * log_u
        if np.any(~np.isfinite(log_tau) | (log_tau > np.log(np.finfo(float).max))):
            raise ValueError('Invalid JONSWAP_MADSEN_TM02 wave stress.')
        fw = np.full(log_fw.shape, np.nan, dtype=float)
        representable = log_fw <= np.log(np.finfo(float).max)
        with np.errstate(under='ignore', over='ignore'):
            fw[representable] = np.exp(log_fw[representable])
            tau = np.exp(log_tau)
            ra = np.exp(log_ra)
        X = u_br/(ks*omega_r)
        return tau, X, fw, ra

    # Hs [m], Tm02 [s], spectrum variance m0 [m2], u_br [m/s], tau [Pa].
    def _jonswap_madsen_tm02(self, hs, tm02, depth, ks, rho, nu, gamma,
                              spectral_points=None, batch_size=None):
        """Wave-only stress from Hs, Tm02, depth, ks and nu.

        Standard-JONSWAP reconstruction and bed transfer give the Madsen (1994)
        representative near-bed wave (u_br, omega_r); the stress uses the
        Tanaka & Thu (1994) full-range friction factor.  A near-bed velocity
        variance that underflows to exactly zero (no representable near-bed
        wave motion) returns tau_wave = 0 with NaN spectral diagnostics.
        """
        hs, tm02, depth, ks, rho, nu = np.broadcast_arrays(
            np.asarray(hs, dtype=float), np.asarray(tm02, dtype=float),
            np.asarray(depth, dtype=float), np.asarray(ks, dtype=float),
            np.asarray(rho, dtype=float), np.asarray(nu, dtype=float))
        for values, label in ((hs, 'Hs'), (tm02, 'Tm02'), (depth, 'water depth'),
                              (ks, 'Nikuradse roughness ks'), (rho, 'water density'),
                              (nu, 'kinematic viscosity')):
            if np.any(~np.isfinite(values) | (values <= 0.0)):
                raise ValueError(
                    f'JONSWAP_MADSEN_TM02 requires finite {label} > 0 on active cells.')
        x, shape, i0, tm02_fp = self._jonswap_dimensionless_shape(
            gamma, spectral_points=spectral_points)
        trapz = getattr(np, 'trapezoid', None) or np.trapz
        original_shape = hs.shape
        H = hs.reshape(-1)
        T = tm02.reshape(-1)
        D = depth.reshape(-1)
        KS = ks.reshape(-1)
        RHO = rho.reshape(-1)
        NU = nu.reshape(-1)
        n = H.size
        result = {name: np.full(n, np.nan, dtype=float) for name in (
            'u_br', 'omega_r', 'representative_period',
            'representative_excursion', 'madsen_X', 'friction_factor',
            'wave_reynolds_number')}
        result['tau_wave'] = np.zeros(n, dtype=float)
        if batch_size is None:
            batch_size = self._WAVE_SPECTRAL_BATCH_SIZE
        batch_size = max(1, int(batch_size))
        for start in range(0, n, batch_size):
            stop = min(n, start + batch_size)
            sl = slice(start, stop)
            fp = tm02_fp/T[sl]
            f = fp[:, None]*x[None, :]
            omega = 2.0*np.pi*f
            period = 1.0/f
            h2 = D[sl, None]
            k = self._wave_number(period, h2)
            q = k*h2
            del f, period, k
            with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
                log_inv_sinh = np.log(2.0) - q - np.log(-np.expm1(-2.0*q))
                transfer2 = np.exp(2.0*(np.log(omega) + log_inv_sinh))
            if np.any(~np.isfinite(transfer2)):
                raise ValueError(
                    'Non-finite spectral bed-velocity transfer in JONSWAP_MADSEN_TM02.')
            del q, log_inv_sinh
            base = transfer2
            base *= shape[None, :]
            del transfer2
            m0 = (H[sl]/4.0)**2
            velocity_variance = (m0/i0)*trapz(base, x, axis=1)
            if np.any(~np.isfinite(velocity_variance) | (velocity_variance < 0.0)):
                raise ValueError(
                    'Invalid near-bed velocity variance in JONSWAP_MADSEN_TM02.')
            # Exact zero is reached only by floating-point underflow of a
            # vanishing near-bed motion: tau_wave stays exactly zero and the
            # spectral diagnostics stay NaN.
            moving = velocity_variance > 0.0
            if not np.any(moving):
                del base, omega
                continue
            idx = np.arange(start, stop)[moving]
            variance = velocity_variance[moving]
            u_br = np.sqrt(2.0*variance)
            if np.all(moving):
                omega_num = (m0/i0)*trapz(omega*base, x, axis=1)
            else:
                omega_num = (m0[moving]/i0)*trapz(omega[moving]*base[moving], x, axis=1)
            del base, omega
            omega_r = omega_num/variance
            if np.any(~np.isfinite(omega_r) | (omega_r <= 0.0)):
                raise ValueError(
                    'Invalid representative angular frequency in JONSWAP_MADSEN_TM02.')
            tau, X, fw, ra = self._tanaka_thu_wave_stress(
                u_br, omega_r, KS[idx], RHO[idx], NU[idx])
            result['tau_wave'][idx] = tau
            result['u_br'][idx] = u_br
            result['omega_r'][idx] = omega_r
            result['representative_period'][idx] = 2.0*np.pi/omega_r
            result['representative_excursion'][idx] = u_br/omega_r
            result['madsen_X'][idx] = X
            result['friction_factor'][idx] = fw
            result['wave_reynolds_number'][idx] = ra
        return {key: value.reshape(original_shape) for key, value in result.items()}

    def _wave_stress_source(self):
        """Selected source; never fall back between DIRECT and CALCULATED."""
        source = self.get_config('chemical:sediment:wave_stress_source')
        if source not in ('CALCULATED', 'DIRECT'):
            raise ValueError(f'Unknown wave_stress_source: {source!r}')
        return source

    def _calculated_wave_formulation(self):
        """Selected CALCULATED formulation; invalid values never fall back."""
        formulation = self.get_config(
            'chemical:sediment:calculated_wave_formulation')
        if formulation not in ('SOULSBY_TP', 'JONSWAP_MADSEN_TM02'):
            raise ValueError(
                f'Unknown calculated_wave_formulation: {formulation!r}')
        return formulation

    def _wave_spectrum_family(self):
        """Selected CF surface-wave spectrum family for one run."""
        family = self.get_config('chemical:sediment:wave_spectrum_family')
        if family not in ('TOTAL', 'WIND_SEA'):
            raise ValueError(f'Unknown wave_spectrum_family: {family!r}')
        return family

    def _resolved_wave_forcing_names(self):
        """Return one internally consistent CF Hs/period/direction bundle.

        TOTAL and WIND_SEA are separate spectral families.  This helper is the
        only place where calculated-wave standard names are selected, preventing
        accidental combinations such as total-sea Hs with a wind-sea period.
        """
        family = self._wave_spectrum_family()
        formulation = self._calculated_wave_formulation()
        if family == 'TOTAL':
            height = 'sea_surface_wave_significant_height'
            period = (
                'sea_surface_wave_period_at_variance_spectral_density_maximum'
                if formulation == 'SOULSBY_TP' else
                'sea_surface_wave_mean_period_from_variance_spectral_density_second_frequency_moment'
            )
            to_direction = 'sea_surface_wave_to_direction'
            from_direction = 'sea_surface_wave_from_direction'
            opposite_height = 'sea_surface_wind_wave_significant_height'
            opposite_period = (
                'sea_surface_wind_wave_period_at_variance_spectral_density_maximum'
                if formulation == 'SOULSBY_TP' else
                'sea_surface_wind_wave_mean_period_from_variance_spectral_density_second_frequency_moment'
            )
            opposite_family = 'WIND_SEA'
        else:
            height = 'sea_surface_wind_wave_significant_height'
            period = (
                'sea_surface_wind_wave_period_at_variance_spectral_density_maximum'
                if formulation == 'SOULSBY_TP' else
                'sea_surface_wind_wave_mean_period_from_variance_spectral_density_second_frequency_moment'
            )
            to_direction = 'sea_surface_wind_wave_to_direction'
            from_direction = 'sea_surface_wind_wave_from_direction'
            opposite_height = 'sea_surface_wave_significant_height'
            opposite_period = (
                'sea_surface_wave_period_at_variance_spectral_density_maximum'
                if formulation == 'SOULSBY_TP' else
                'sea_surface_wave_mean_period_from_variance_spectral_density_second_frequency_moment'
            )
            opposite_family = 'TOTAL'
        return {
            'family': family, 'formulation': formulation,
            'height': height, 'period': period,
            'to_direction': to_direction, 'from_direction': from_direction,
            'opposite_family': opposite_family,
            'opposite_height': opposite_height, 'opposite_period': opposite_period,
        }

    def _wave_forcing_active(self):
        """Whether wave bed stress can participate in sediment exchange."""
        return (
            bool(self.get_config('chemical:sediment:include_wave_stress'))
            and (
                bool(self.get_config('chemical:sediment:enable_deposition'))
                or bool(self.get_config('chemical:sediment:enable_resuspension'))
            )
        )

    def _warn_calm_wave_with_wind(self):
        """Warn once about Hs=0 with substantial wind; never alter forcing."""
        if getattr(self, '_calm_wave_wind_warning_emitted', False):
            return
        if self._wave_stress_source() != 'CALCULATED':
            return

        threshold = float(self.get_config(
            'chemical:sediment:calm_wave_wind_warning_threshold'))
        if threshold < 0.0:
            return

        forcing = self._resolved_wave_forcing_names()
        height = self._required_wave_environment_array(forcing['height'])
        height = self._canonicalize_numerical_zero(
            height, atol=self._WAVE_HEIGHT_ZERO_ATOL_M)
        x_wind = np.asarray(self._env_array('x_wind', 0.0), dtype=float)
        y_wind = np.asarray(self._env_array('y_wind', 0.0), dtype=float)
        wind_speed = np.hypot(x_wind, y_wind)

        calm_with_wind = (
            np.isfinite(height)
            & (height == 0.0)
            & np.isfinite(wind_speed)
            & (wind_speed > threshold)
        )
        fallback_used = self._environment_fallback_used_mask(forcing['height'])
        if fallback_used is not None:
            calm_with_wind &= ~fallback_used
        if np.any(calm_with_wind):
            self._calm_wave_wind_warning_emitted = True
            logger.warning(
                'CALCULATED wave stress received explicitly supplied Hs=0 for '
                '%d active element(s) while local wind speed exceeds %.3g m/s '
                '(maximum %.3g m/s). The supplied wave field is authoritative: '
                'Hs remains zero and no wind-derived wave height is generated.',
                int(np.count_nonzero(calm_with_wind)),
                threshold,
                float(np.nanmax(wind_speed[calm_with_wind])),
            )

    def calculate_missing_environment_variables(self):
        """Preserve explicit wave forcing against wind-derived substitution.

        OpenDrift generic missing-environment handling may interpret all-zero wave
        fields as missing and derive significant wave height or wave-from direction
        from wind. ChemicalDrift instead treats explicitly supplied wave forcing as
        authoritative:

        * Hs == 0 is a valid supplied calm-wave state;
        * wave direction == 0 degrees is a valid geographic bearing;
        * zero local wind does not imply zero waves, and non-zero wind does not
          authorize replacement of an explicitly supplied zero Hs.

        The parent processing is retained for all other environment variables.
        """
        if not self._wave_forcing_active():
            result = super(
                ChemicalDrift, self
            ).calculate_missing_environment_variables()
            self._data_quality_scan_step()
            self._resolve_current_environment_ph()
            self._resolve_current_nonnegative_environment()
            return result

        protected_names = []
        forcing = self._resolved_wave_forcing_names()
        if self._wave_stress_source() == 'CALCULATED':
            protected_names.extend((forcing['height'], forcing['period']))

        # Direction follows the selected spectrum family and may be needed by
        # SOULSBY_CLARKE for either CALCULATED or DIRECT wave stress.
        protected_names.extend((forcing['to_direction'], forcing['from_direction']))

        protected = {}
        for name in protected_names:
            if not self._has_explicit_environment_source(name):
                continue
            raw = getattr(self.environment, name, None)
            if raw is None:
                continue
            try:
                protected[name] = raw.copy()
            except AttributeError:
                protected[name] = raw

        try:
            result = super(
                ChemicalDrift, self
            ).calculate_missing_environment_variables()
        finally:
            for name, value in protected.items():
                setattr(self.environment, name, value)

        if (
            self._wave_stress_source() == 'CALCULATED'
            and forcing['height'] in protected
        ):
            self._warn_calm_wave_with_wind()

        self._data_quality_scan_step()
        self._resolve_current_environment_ph()
        self._resolve_current_nonnegative_environment()
        return result

    def _validate_wave_stress_source(self):
        """
        Validate wave-reader capability once before the simulation starts.
        Runtime wave-stress routines then deal only with local values: they
        decide which inputs are physically needed for the current elements and
        reject invalid values before those values enter a calculation.
        """
        source = self._wave_stress_source()
        if source == 'DIRECT':
            names = ('sea_floor_wave_stress',)
        else:
            try:
                use_tabularised_stokes = bool(
                    self.get_config('drift:use_tabularised_stokes_drift'))
            except (KeyError, ValueError):
                use_tabularised_stokes = False

            if use_tabularised_stokes:
                raise ValueError(
                    "chemical:sediment:wave_stress_source='CALCULATED' is "
                    "incompatible with drift:use_tabularised_stokes_drift=True. "
                    "CALCULATED wave stress requires explicitly supplied wave "
                    "forcing and does not permit wind-derived Hs replacement."
                )

            forcing = self._resolved_wave_forcing_names()
            names = (forcing['height'], forcing['period'],
                     'sea_floor_depth_below_sea_level')

            has_height = self._has_explicit_environment_source(forcing['height'])
            has_period = self._has_explicit_environment_source(forcing['period'])
            if not (has_height and has_period):
                has_opposite_height = self._has_explicit_environment_source(
                    forcing['opposite_height'])
                has_opposite_period = self._has_explicit_environment_source(
                    forcing['opposite_period'])
                if ((has_height and not has_period and has_opposite_period) or
                        (has_period and not has_height and has_opposite_height)):
                    raise ValueError(
                        'Refusing cross-family calculated wave forcing: Hs and '
                        'period must belong to the same CF spectrum family '
                        '(TOTAL with TOTAL, WIND_SEA with WIND_SEA). Selected '
                        f"family={forcing['family']}; required pair is "
                        f"{forcing['height']} + {forcing['period']}.")
                if (not has_height and not has_period and
                        has_opposite_height and has_opposite_period):
                    raise ValueError(
                        f"wave_spectrum_family={forcing['family']} is selected, "
                        f"but only a complete {forcing['opposite_family']} Hs/period "
                        'pair is available. Select the matching spectrum family '
                        'instead of relabelling or cross-coupling variables.')
        for name in names:
            if not self._has_explicit_environment_source(name):
                raise ValueError(
                    f'{source} wave stress requires an explicit source for {name}; '
                    'attached readers and environment constants are allowed.')
        logger.info('Wave stress source=%s; combination=%s', source,
                    self.get_config('chemical:sediment:shear_stress_combination'))
        if source == 'CALCULATED':
            formulation = self._calculated_wave_formulation()
            forcing = self._resolved_wave_forcing_names()
            logger.info(
                'Wave calculation: family=%s; formulation=%s; Hs=%s; period=%s; '
                'height_convention=%s; depth=%s; roughness=%s',
                forcing['family'], formulation, forcing['height'], forcing['period'],
                self.get_config('chemical:sediment:wave_height_convention'),
                self.get_config('chemical:sediment:wave_depth_convention'),
                self._resolved_wave_roughness_mode())
            if formulation == 'JONSWAP_MADSEN_TM02':
                logger.info('JONSWAP peak enhancement gamma=%s',
                            self.get_config('chemical:sediment:jonswap_gamma'))
        combo = self.get_config(
            'chemical:sediment:shear_stress_combination')

        if combo == 'SOULSBY_CLARKE':
            forcing = self._resolved_wave_forcing_names()
            has_to = self._has_explicit_environment_source(forcing['to_direction'])
            has_from = self._has_explicit_environment_source(forcing['from_direction'])
            if not (has_to or has_from):
                raise ValueError(
                    'SOULSBY_CLARKE requires wave direction from the same CF '
                    f"spectrum family as the selected forcing ({forcing['family']}): "
                    f"supply either {forcing['to_direction']} or "
                    f"{forcing['from_direction']}.")

    def _wave_stress(self, rho, idx=None):
        """Return one wave-stress source and its available diagnostics.

        DIRECT bypasses all wave orbital, roughness, depth and viscosity
        calculations. Reader availability is validated before the run; this
        routine validates only the current local stress values. The input must
        be a wave-only stress amplitude in Pa; a combined wave-current field
        would double-count current stress. Masked, negative or non-finite direct
        values raise an error; zero is valid. Derived diagnostics remain NaN,
        including at zero stress. Direction is handled by
        compute_bottom_shear_stress after source selection.
        """
        if self._wave_stress_source() == 'CALCULATED':
            return self._wave_stress_from_surface(rho=rho, idx=idx)
        if idx is None:
            idx = np.arange(self.num_elements_active(), dtype=np.int64)
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
        n = idx.size
        result = {name: np.full(n, np.nan, dtype=float) for name in
                  ('wave_orbital_velocity', 'wave_excursion', 'wave_number',
                   'wave_friction_factor', 'wave_z0', 'wave_water_depth',
                   'wave_spectral_orbital_velocity',
                   'wave_spectral_angular_frequency',
                   'wave_spectral_representative_period',
                   'wave_spectral_representative_excursion',
                   'wave_madsen_x')}
        if n == 0:
            result['tau_wave'] = np.empty(0, dtype=float)
            return result
        tau = self._required_wave_environment_array('sea_floor_wave_stress', idx=idx)
        tau = self._canonicalize_numerical_zero(
            tau, atol=self._BED_STRESS_ZERO_ATOL_PA)
        bad = ~np.isfinite(tau) | (tau < 0)
        if np.any(bad):
            raise ValueError(
                f'Invalid DIRECT wave stress for {int(bad.sum())} elements: '
                'values must be finite and non-negative [Pa].'
            )
        result['tau_wave'] = tau.copy()
        return result

    def _calculated_wave_inputs(self, idx, *, rejected=None):
        """Validate the actual wave inputs, or collect local gaps before exchange.

        A supplied rejection mask is aligned with idx. It is not a fallback or
        a particle removal operation. Without a mask these checks remain strict.
        """
        depth = (self._wave_water_depth(idx=idx) if rejected is None else
                 self._wave_water_depth(idx=idx, rejected=rejected))
        wet = depth > 0.0
        if rejected is not None:
            wet &= ~rejected
        forcing = self._resolved_wave_forcing_names()
        height = self._required_wave_environment_array(forcing['height'], idx=idx)
        height = self._canonicalize_numerical_zero(
            height, atol=self._WAVE_HEIGHT_ZERO_ATOL_M)
        # A configured calm-water fallback is allowed after reader recovery.
        # Hard-missing values and nonzero fallback heights remain invalid.
        gap = self._stress_forcing_gap_mask(
            forcing['height'], idx, allow_fallback=(height == 0.0))
        bad_height = wet & (~np.isfinite(height) | (height < 0.0) | gap)
        if np.any(bad_height):
            if rejected is None:
                raise ValueError(
                    f'Invalid/missing significant wave height for '
                    f'{int(bad_height.sum())} wet elements.')
            rejected |= bad_height
        active = wet & ~bad_height & (height > 0.0)
        if not np.any(active):
            return depth, height, active, np.empty(0, dtype=float)

        period_name = forcing['period']
        self._data_quality_note_conditional(period_name, idx, active)
        period = self._required_wave_environment_array(period_name, idx=idx[active])
        bad_period = (~np.isfinite(period) | (period <= 0.0) |
                      self._stress_forcing_gap_mask(period_name, idx[active]))
        if np.any(bad_period):
            if rejected is None:
                period_label = ('peak periods' if forcing['formulation'] == 'SOULSBY_TP'
                                else 'Tm02 periods')
                raise ValueError(
                    'Positive waves at wet elements require finite, positive '
                    f'{period_label}; found {int(bad_period.sum())} invalid value(s).')
            bad_idx = np.flatnonzero(active)[bad_period]
            rejected[bad_idx] = True
            active[bad_idx] = False
            period = period[~bad_period]
        return depth, height, active, period

    def _wave_stress_from_surface(self, rho, idx=None):
        """Derive wave-only stress from the selected CALCULATED formulation.

        SOULSBY_TP preserves the existing Hs+Tp equivalent-wave route.
        JONSWAP_MADSEN_TM02 reconstructs a standard JONSWAP spectrum from
        Hs+Tm02, transfers it to the bed, forms the Madsen (1994)
        representative wave and applies the Tanaka & Thu (1994) full-range
        friction factor. Both formulations preserve the existing dry/calm short circuit
        before consuming period or roughness.
        """
        if idx is None:
            idx = np.arange(self.num_elements_active(), dtype=np.int64)
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
        n = idx.size
        result = {name: np.zeros(n, dtype=float) for name in
                  ('tau_wave', 'wave_orbital_velocity', 'wave_excursion', 'wave_number')}
        result.update({name: np.full(n, np.nan, dtype=float) for name in
                       ('wave_friction_factor', 'wave_z0', 'wave_water_depth',
                        'wave_spectral_orbital_velocity',
                        'wave_spectral_angular_frequency',
                        'wave_spectral_representative_period',
                        'wave_spectral_representative_excursion',
                        'wave_madsen_x')})
        if n == 0:
            return result

        depth, height, active, period = self._calculated_wave_inputs(idx)
        result['wave_water_depth'] = depth.copy()
        if not np.any(active):
            return result
        active_idx = idx[active]
        formulation = self._calculated_wave_formulation()
        z0 = self._wave_roughness_length_array(idx=active_idx)
        rho_active = np.broadcast_to(np.asarray(rho, dtype=float), (n,))[active]
        # Kinematic viscosity, used by both calculated formulations.
        temp = self._env_array('sea_water_temperature', 10.0, idx=active_idx)
        salt = self._env_array('sea_water_salinity', 34.0, idx=active_idx)
        nu = np.asarray(
            seawater_dynamic_viscosity(temp, salt), dtype=float) / rho_active

        if formulation == 'SOULSBY_TP':
            u, a, k, log_u, log_a = self._wave_orbital_parameters(
                height[active], period, depth[active])
            tau, fw = self._soulsby_wave_stress(
                log_u, log_a, 30.0*z0, rho_active, nu)
            for name, value in (('tau_wave', tau), ('wave_orbital_velocity', u),
                                ('wave_excursion', a), ('wave_number', k),
                                ('wave_friction_factor', fw), ('wave_z0', z0)):
                result[name][active] = value
            return result

        gamma = float(self.get_config('chemical:sediment:jonswap_gamma'))
        spectral = self._jonswap_madsen_tm02(
            height[active], period, depth[active], 30.0*z0, rho_active, nu, gamma)
        result['tau_wave'][active] = spectral['tau_wave']
        result['wave_friction_factor'][active] = spectral['friction_factor']
        result['wave_z0'][active] = z0
        result['wave_spectral_orbital_velocity'][active] = spectral['u_br']
        result['wave_spectral_angular_frequency'][active] = spectral['omega_r']
        result['wave_spectral_representative_period'][active] = (
            spectral['representative_period'])
        result['wave_spectral_representative_excursion'][active] = (
            spectral['representative_excursion'])
        result['wave_madsen_x'][active] = spectral['madsen_X']
        # These legacy diagnostics are monochromatic quantities. They are not
        # defined by the spectral branch and must not be fabricated.
        result['wave_orbital_velocity'][active] = np.nan
        result['wave_excursion'][active] = np.nan
        result['wave_number'][active] = np.nan
        return result

    def _bottom_roughness_length_array(self, idx=None):
        """
        Return bottom roughness length z0 [m].
        Priority:
          1) reader-provided sea_floor_roughness_length
          2) config chemical:sediment:roughness_length

        Mssing reader returns None instead of the required_variables fallback.
        If reader values are invalid (non-finite or <= 0), they are replaced by the
        config fallback, which must then be finite and > 0.
        """
        eps = 1e-12

        if idx is None:
            n = self.num_elements_active()
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
            n = idx.size

        z0_cfg = float(self.get_config('chemical:sediment:roughness_length'))
        cfg_ok = np.isfinite(z0_cfg) and (z0_cfg > 0.0)

        z0_reader = self._optional_env_array('sea_floor_roughness_length', idx=idx)

        # No reader supplied this variable: use config fallback
        if z0_reader is None:
            if not cfg_ok:
                raise ValueError(
                    "sea_floor_roughness_length is not provided by any reader, and "
                    "chemical:sediment:roughness_length must then be finite and > 0.")
            return np.full(n, z0_cfg, dtype=float)

        # Reader supplied it: validate values, replace bad cells with config fallback
        z0 = np.asarray(z0_reader, dtype=float).copy()
        bad = (~np.isfinite(z0)) | (z0 <= 0.0)

        if np.any(bad):
            if not cfg_ok:
                raise ValueError(
                    f"sea_floor_roughness_length contains {int(np.sum(bad))} invalid values, and "
                    "chemical:sediment:roughness_length must be finite and > 0 to replace them.")
            logger.warning(
                "Replacing %s invalid sea_floor_roughness_length values with "
                "chemical:sediment:roughness_length=%s", int(np.sum(bad)), z0_cfg)
            z0[bad] = z0_cfg

        return np.maximum(z0, eps)

    def _resolved_wave_roughness_mode(self):
        """Resolve CURRENT_MODE independently of whether direct current stress exists."""
        mode = self.get_config('chemical:sediment:wave_roughness_mode')
        if mode == 'CURRENT_MODE':
            current = self.get_config('chemical:sediment:stress_param_mode')
            mode = {'LOG_Z0': 'LOG_Z0', 'MANNING': 'LOG_Z0', 'CHEZY': 'LOG_Z0',
                    'GRAIN_D50': 'GRAIN_D50', 'WHITE_COLEBROOK': 'NIKURADSE'}[current]
        if mode not in ('LOG_Z0', 'GRAIN_D50', 'NIKURADSE'):
            raise ValueError(f'Unknown wave_roughness_mode: {mode!r}')
        return mode

    # Bed roughness z0, grain d50 and Nikuradse ks are all lengths [m].
    def _wave_roughness_length_array(self, idx=None):
        """Positive z0 [m] for wave friction; ks=30*z0, or ks=2.5*d50.

        Reuses the mapped/configured bed-d50 fallback policy independently of exchange threshold mode.
        Current roughness and its z0 diagnostic retain their existing meaning.
        """
        mode = self._resolved_wave_roughness_mode()
        n = self.num_elements_active() if idx is None else np.asarray(idx).size
        if mode == 'LOG_Z0':
            z0 = self._wave_reader_array('sea_floor_roughness_length', idx=idx)
            fallback = float(self.get_config('chemical:sediment:roughness_length'))
            if z0 is None:
                z0 = np.full(n, fallback, dtype=float)
            else:
                bad = ~np.isfinite(z0) | (z0 <= 0)
                if np.any(bad):
                    logger.warning('Replacing %s invalid wave z0 values with configured roughness_length.', int(bad.sum()))
                    z0 = np.where(bad, fallback, z0)
        elif mode == 'GRAIN_D50':
            d50 = self._wave_reader_array('sea_floor_d50', idx=idx)
            fallback = float(self.get_config('chemical:sediment:d50'))
            if d50 is None:
                d50 = np.full(n, fallback, dtype=float)
            else:
                d50 = np.where(np.isfinite(d50) & (d50 > 0), d50, fallback)
            z0 = d50 / 12.0
        else:
            z0 = np.full(n, float(self.get_config('chemical:sediment:nikuradse_ks')) / 30.0)
        z0 = np.asarray(z0, dtype=float)
        if np.any(~np.isfinite(z0) | (z0 <= 0)):
            raise ValueError('Wave friction requires positive, finite roughness z0.')
        return z0

    def compute_bottom_shear_stress(self, idx=None, current_only=False, *,
                                    direction_rejected=None):
        """
        Compute bed shear stress using chemical:sediment:current_stress_source.
          DIRECT: use reader-supplied sea_floor_current_stress, strictly required.
          CALCULATED: ignore that variable even if advertised by a reader;
             - LOG_Z0 / GRAIN_D50 use bottom-layer velocity
               (x/y_bottom_sea_water_velocity) at z_ref = 0.5 * bottom_layer_thickness
             - MANNING / CHEZY / WHITE_COLEBROOK use depth-averaged velocity
               (x/y_depth_averaged_sea_water_velocity) with hydraulic_radius
               (or sea depth as fallback approximation).

        Wave stress uses the selected CALCULATED (default) or DIRECT source.
        When current_only=True, wave and other stresses are excluded. This path
        is used by the sediment-O2 permeability-dispersion parameterization.
        Directional other stress is supplied by the signed Pa components
        x_sea_floor_other_stress and y_sea_floor_other_stress. The pair is
        optional as a whole: neither source means no contribution, while a
        partial pair or a local missing component is rejected.

        sum/max/rss preserve their scalar current-wave magnitude heuristics.
        Their effective x/y diagnostics incorporate the actual other-stress
        vector and are rescaled to the selected heuristic magnitude; max ties
        retain the current-wave base direction. SOULSBY_CLARKE is the legacy
        name for the simplified Soulsby peak formulation, not the full
        Soulsby-Clarke boundary-layer model. It evaluates both +/- wave
        half-cycles and then vector-adds the directional other stress. With a
        materially positive effective stress but no defensible direction,
        diagnostic components are NaN rather than an invented zero vector.
        """
        if idx is None:
            idx = np.arange(self.num_elements_active(), dtype=np.int64)
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()

        current_only = bool(current_only)
        use_wave = bool(self.get_config('chemical:sediment:include_wave_stress')) and not current_only
        use_other = bool(self.get_config('chemical:sediment:include_other_stress')) and not current_only

        n = idx.size
        if direction_rejected is not None and (
                not isinstance(direction_rejected, np.ndarray) or
                direction_rejected.dtype != bool or direction_rejected.shape != (n,)):
            raise ValueError('Directional stress rejection mask is misaligned')
        if n == 0:
            empty = np.empty(0, dtype=float)
            return {
                'tau_bx': empty,
                'tau_by': empty,
                'tau_current': empty,
                'tau_effective': empty,
                'tau_effective_x': empty,
                'tau_effective_y': empty,
                'ustar_effective': empty,
                'rho': empty,
                'Cd': empty,
                'speed': empty,
                'z_ref': empty,
                'z0': empty,
                'tau_wave': empty,
                'tau_other_x': empty,
                'tau_other_y': empty,
                'tau_other': empty,
                'wave_orbital_velocity': empty,
                'wave_excursion': empty,
                'wave_number': empty,
                'wave_friction_factor': empty,
                'wave_z0': empty,
                'wave_water_depth': empty,
            }

        kappa = 0.41
        g = 9.81
        eps = 1e-12
        stress_eps = self._BED_STRESS_ZERO_ATOL_PA

        T = self._env_array('sea_water_temperature', 10.0, idx=idx)
        S = self._env_array('sea_water_salinity', 34.0, idx=idx)
        rho = self.sea_water_density(T=T, S=S)

        # Dynamic water-column stress geometry uses source-qualified H=h+eta.
        # Legacy opt-out retains the original bathymetry-only depth cap.
        if self.get_config('drift:water_column_stretching'):
            depth = np.asarray(self._instantaneous_water_depth(
                idx=idx, require_physical_bathymetry=True,
                require_surface_height=True), dtype=float)
        else:
            depth = np.asarray(
                self._env_array('sea_floor_depth_below_sea_level', 10000.0, idx=idx),
                dtype=float
            )
            depth = np.maximum(depth, 0.0)

        dz_env = self._env_array('bottom_layer_thickness', 0.0, idx=idx)
        # z0_env = self._env_array('sea_floor_roughness_length', 0.0, idx=idx)

        Param_mode = self.get_config('chemical:sediment:stress_param_mode')
        dz_cfg = float(self.get_config('chemical:sediment:bottom_layer_thickness'))
        n_cfg = float(self.get_config('chemical:sediment:manning_n'))
        C_cfg = float(self.get_config('chemical:sediment:chezy_C'))
        ks_cfg = float(self.get_config('chemical:sediment:nikuradse_ks'))
        d50_local = self._local_bed_d50(idx=idx)
        cd_min = float(self.get_config('chemical:sediment:cd_min'))
        cd_max = float(self.get_config('chemical:sediment:cd_max'))

        # Bottom-layer thickness for LOG_Z0 / GRAIN_D50 fallback.
        # Use reader if provided, otherwise config fallback, but never let it exceed local depth.
        dz_bot = np.where(np.asarray(dz_env, dtype=float) > 0.0, dz_env, dz_cfg)
        dz_bot = np.asarray(dz_bot, dtype=float)
        dz_bot = np.minimum(np.maximum(dz_bot, eps), np.maximum(depth, eps))

        z0_default = None

        # The explicitly selected DIRECT path uses source values validated
        # as available at preflight. CALCULATED always returns None here, even
        # when sea_floor_current_stress is advertised by an attached reader.
        tau_c = self._direct_current_stress_array(idx=idx)

        if tau_c is not None:
            if current_only:
                zeros = np.zeros(n, dtype=float)
                nan = np.full(n, np.nan, dtype=float)
                # Friction velocity u_star [m/s] = sqrt(tau_current [Pa] / rho [kg/m3]).
                ustar_current = np.sqrt(
                    np.maximum(tau_c, 0.0) / np.maximum(rho, eps)
                )
                return {
                    'tau_bx': zeros.copy(),
                    'tau_by': zeros.copy(),
                    'tau_current': tau_c,
                    'tau_effective': tau_c.copy(),
                    'tau_effective_x': zeros.copy(),
                    'tau_effective_y': zeros.copy(),
                    'ustar_effective': ustar_current,
                    'rho': rho,
                    'Cd': nan.copy(),
                    'speed': nan.copy(),
                    'z_ref': nan.copy(),
                    'z0': nan.copy(),
                    'tau_wave': zeros.copy(),
                    'tau_other_x': zeros.copy(),
                    'tau_other_y': zeros.copy(),
                    'tau_other': zeros.copy(),
                    'wave_orbital_velocity': nan.copy(),
                    'wave_excursion': nan.copy(),
                    'wave_number': nan.copy(),
                    'wave_friction_factor': nan.copy(),
                    'wave_z0': nan.copy(),
                    'wave_water_depth': nan.copy(),
                }
            # Preserve normal behavior; wave-enabled runs need local validity.
            u_ref, v_ref = self._bottom_velocity_components(idx=idx)
            if u_ref is None or v_ref is None:
                u_ref, v_ref = self._depth_averaged_velocity_components(idx=idx)
            if u_ref is None or v_ref is None:
                u_ref = np.zeros(n, dtype=float)
                v_ref = np.zeros(n, dtype=float)
            if use_wave:
                u_ref = np.asarray(u_ref, dtype=float).copy()
                v_ref = np.asarray(v_ref, dtype=float).copy()
                invalid = ~np.isfinite(u_ref) | ~np.isfinite(v_ref) | (np.hypot(u_ref, v_ref) <= eps)
                u_da, v_da = self._depth_averaged_velocity_components(idx=idx)
                if u_da is not None and v_da is not None:
                    valid_da = np.isfinite(u_da) & np.isfinite(v_da) & (np.hypot(u_da, v_da) > eps)
                    take = invalid & valid_da
                    u_ref[take], v_ref[take] = u_da[take], v_da[take]
                invalid = ~np.isfinite(u_ref) | ~np.isfinite(v_ref)
                u_ref[invalid], v_ref[invalid] = 0.0, 0.0
            speed = np.hypot(u_ref, v_ref)

            tau_bx = np.zeros(n, dtype=float)
            tau_by = np.zeros(n, dtype=float)
            moving = speed > eps
            tau_bx[moving] = tau_c[moving] * u_ref[moving] / speed[moving]
            tau_by[moving] = tau_c[moving] * v_ref[moving] / speed[moving]

            Cd = np.full(n, np.nan, dtype=float)
            Cd[moving] = tau_c[moving] / np.maximum(rho[moving] * speed[moving] ** 2, eps)

            z_ref = 0.5 * dz_bot
            z0 = z0_default

        # Fallback path: compute current bed stress from selected mode
        else:
            if Param_mode in ('LOG_Z0', 'GRAIN_D50'):
                u_b, v_b = self._bottom_velocity_components(idx=idx)
                if u_b is None or v_b is None:
                    raise ValueError(
                        f"{Param_mode} requires x_bottom_sea_water_velocity and "
                        f"y_bottom_sea_water_velocity with current_stress_source=CALCULATED.")

                u_b = np.asarray(u_b, dtype=float)
                v_b = np.asarray(v_b, dtype=float)
                missing_velocity = ~np.isfinite(u_b) | ~np.isfinite(v_b)
                if np.any(missing_velocity):
                    required_here = np.ones(n, dtype=bool)
                    self._data_quality_note_conditional(
                        'x_bottom_sea_water_velocity', idx, required_here)
                    self._data_quality_note_conditional(
                        'y_bottom_sea_water_velocity', idx, required_here)
                    raise ValueError(
                        f"{Param_mode} requires finite x/y bottom-sea-water velocity "
                        f"for every evaluated element; found "
                        f"{int(np.count_nonzero(missing_velocity))} unresolved "
                        "reader value(s).")
                speed = np.hypot(u_b, v_b)
                z_ref = 0.5 * dz_bot

                if Param_mode == 'GRAIN_D50':
                    z0 = np.maximum(np.asarray(d50_local, dtype=float) / 12.0, eps)
                else:
                    z0 = self._bottom_roughness_length_array(idx=idx)

                z0_default = z0.copy()

                # z_ref/z0 is dimensionless; Cd dimensionless; rho*Cd*U^2 gives Pa.
                z_ref_eff = np.maximum(z_ref, 1.01 * z0)
                ratio = np.maximum(z_ref_eff / z0, 1.0 + 1e-6)
                Cd = (kappa / np.log(ratio)) ** 2

                if cd_min > 0.0:
                    Cd = np.maximum(Cd, cd_min)
                if cd_max > 0.0:
                    Cd = np.minimum(Cd, cd_max)

                tau_bx = rho * Cd * speed * u_b
                tau_by = rho * Cd * speed * v_b
                tau_c = rho * Cd * speed ** 2

            elif Param_mode in ('MANNING', 'CHEZY', 'WHITE_COLEBROOK'):
                u_da, v_da = self._depth_averaged_velocity_components(idx=idx)
                if u_da is None or v_da is None:
                    raise ValueError(
                        f"{Param_mode} requires x_depth_averaged_sea_water_velocity and "
                        f"y_depth_averaged_sea_water_velocity with current_stress_source=CALCULATED.")

                u_da = np.asarray(u_da, dtype=float)
                v_da = np.asarray(v_da, dtype=float)
                missing_velocity = ~np.isfinite(u_da) | ~np.isfinite(v_da)
                if np.any(missing_velocity):
                    required_here = np.ones(n, dtype=bool)
                    self._data_quality_note_conditional(
                        'x_depth_averaged_sea_water_velocity', idx, required_here)
                    self._data_quality_note_conditional(
                        'y_depth_averaged_sea_water_velocity', idx, required_here)
                    raise ValueError(
                        f"{Param_mode} requires finite x/y depth-averaged sea-water "
                        f"velocity for every evaluated element; found "
                        f"{int(np.count_nonzero(missing_velocity))} unresolved "
                        "reader value(s).")
                speed = np.hypot(u_da, v_da)

                # Hydraulic radius for MANNING / CHEZY / WHITE_COLEBROOK.
                # Use helper, but never let it exceed local depth.
                Rh = np.asarray(self._hydraulic_radius_array(idx=idx), dtype=float)
                Rh = np.minimum(np.maximum(Rh, eps), np.maximum(depth, eps))

                z_ref = np.full(n, np.nan, dtype=float)
                z0 = np.full(n, np.nan, dtype=float)

                if Param_mode == 'MANNING':
                    # Manning n [s/m^(1/3)], hydraulic radius Rh [m]; Cd is dimensionless.
                    Cd = g * (n_cfg ** 2) / np.maximum(Rh, eps) ** (1.0 / 3.0)

                elif Param_mode == 'CHEZY':
                    # Chezy C must be in m^0.5/s (SI); resulting Cd is dimensionless.
                    Cd = np.full(n, g / max(C_cfg, eps) ** 2, dtype=float)

                elif Param_mode == 'WHITE_COLEBROOK':
                    ks = max(ks_cfg, eps)
                    # White-Colebrook empirical 18 has SI Chezy units m^0.5/s; 12*Rh/ks is dimensionless.
                    Chezy = 18.0 * np.log10(np.maximum(12.0 * Rh / ks, 1.000001))
                    Cd = g / (Chezy ** 2)
                    z0 = np.full(n, ks / 30.0, dtype=float)

                if cd_min > 0.0:
                    Cd = np.maximum(Cd, cd_min)
                if cd_max > 0.0:
                    Cd = np.minimum(Cd, cd_max)

                tau_bx = rho * Cd * speed * u_da
                tau_by = rho * Cd * speed * v_da
                tau_c = rho * Cd * speed ** 2

            else:
                raise ValueError(f"Unknown stress_param_mode: {Param_mode!r}")

        combo = self.get_config('chemical:sediment:shear_stress_combination')

        tau_other_x = np.zeros(n, dtype=float)
        tau_other_y = np.zeros(n, dtype=float)
        tau_other = None
        if use_other:
            other_stress = self._other_stress_components(idx=idx)
            if other_stress is not None:
                tau_other_x, tau_other_y, tau_other = other_stress

        # Defaults: effective = current-only
        tau_eff_x = tau_bx.copy()
        tau_eff_y = tau_by.copy()
        tau_eff = tau_c.copy()

        # Current stress direction is valid only with finite nonzero components.
        ec_x = np.zeros(n, dtype=float)
        ec_y = np.zeros(n, dtype=float)
        tau_vec = np.hypot(tau_bx, tau_by)
        current_active = np.isfinite(tau_c) & (tau_c > stress_eps)
        has_current = (
            current_active & np.isfinite(tau_vec) & (tau_vec > stress_eps)
        )
        ec_x[has_current] = tau_bx[has_current] / tau_vec[has_current]
        ec_y[has_current] = tau_by[has_current] / tau_vec[has_current]

        tau_wave = None
        wave_active = np.zeros(n, dtype=bool)
        ew_x = np.zeros(n, dtype=float)
        ew_y = np.zeros(n, dtype=float)
        has_wave_dir = np.zeros(n, dtype=bool)
        wave = {name: np.full(n, np.nan, dtype=float) for name in
                ('wave_orbital_velocity', 'wave_excursion', 'wave_number',
                 'wave_friction_factor', 'wave_z0', 'wave_water_depth',
                 'wave_spectral_orbital_velocity',
                 'wave_spectral_angular_frequency',
                 'wave_spectral_representative_period',
                 'wave_spectral_representative_excursion',
                 'wave_madsen_x')}
        if use_wave:
            if np.any(~np.isfinite(tau_c)):
                raise ValueError('Current stress contains non-finite values; check current velocity forcing.')
            wave = self._wave_stress(rho=rho, idx=idx)
            tau_wave = wave['tau_wave']
            wave_active = np.isfinite(tau_wave) & (tau_wave > stress_eps)
            wave_to_dir = self._wave_to_direction_array(idx=idx)
            if wave_to_dir is not None:
                has_wave_dir = np.isfinite(wave_to_dir)
                ew_x[has_wave_dir], ew_y[has_wave_dir] = self._bearing_to_unit_vector(
                    wave_to_dir[has_wave_dir])

        def _fallback_direction():
            """Return the established surrogate current/wave direction.

            Priority remains current direction, then the direction of a materially
            active wave. ``known`` is false only where no such direction exists.
            The scalar sum/max/rss semantics continue to use this surrogate for
            their current/wave base contribution.
            """
            dir_x = np.zeros(n, dtype=float)
            dir_y = np.zeros(n, dtype=float)

            use_current_dir = has_current
            dir_x[use_current_dir] = ec_x[use_current_dir]
            dir_y[use_current_dir] = ec_y[use_current_dir]

            active_wave_dir = has_wave_dir & wave_active
            use_wave_dir = (~use_current_dir) & active_wave_dir
            dir_x[use_wave_dir] = ew_x[use_wave_dir]
            dir_y[use_wave_dir] = ew_y[use_wave_dir]
            known = use_current_dir | use_wave_dir
            return dir_x, dir_y, known

        def _scale_direction_to_magnitude(target, seed_x, seed_y, known):
            """Scale a directional seed to a prescribed heuristic magnitude."""
            target = np.asarray(target, dtype=float)
            seed_x = np.asarray(seed_x, dtype=float)
            seed_y = np.asarray(seed_y, dtype=float)
            known = np.asarray(known, dtype=bool)
            out_x = np.zeros(n, dtype=float)
            out_y = np.zeros(n, dtype=float)
            seed_mag = np.hypot(seed_x, seed_y)
            active = np.isfinite(target) & (target > stress_eps)
            usable = (
                active & known & np.isfinite(seed_mag) & (seed_mag > stress_eps)
            )
            if np.any(usable):
                scale = target[usable] / seed_mag[usable]
                out_x[usable] = seed_x[usable] * scale
                out_y[usable] = seed_y[usable] * scale
            unknown = active & ~usable
            out_x[unknown] = np.nan
            out_y[unknown] = np.nan
            return out_x, out_y

        other_active = (
            np.zeros(n, dtype=bool) if tau_other is None
            else np.isfinite(tau_other) & (tau_other > stress_eps)
        )

        if combo == 'SOULSBY_CLARKE':
            if tau_wave is not None:

                # Use one material-activity definition for all directional
                # decisions. Sub-tolerance direct-reader residuals were already
                # canonicalized to exact zero at ingestion.
                both = current_active & wave_active

                missing_direction = both & (~has_wave_dir | ~has_current)
                forcing = self._resolved_wave_forcing_names()
                # Either bearing field can supply the physical wave direction.
                # Missing current direction is not a missing wave observation.
                required_wave = both & ~has_wave_dir
                for name in (forcing['to_direction'], forcing['from_direction']):
                    self._data_quality_note_conditional(name, idx, required_wave)
                if np.any(missing_direction):
                    self._data_quality_note_virtual(
                        'soulsby_clarke_direction', 'hard_missing',
                        int(np.count_nonzero(missing_direction)), idx=idx[missing_direction])
                    if direction_rejected is None:
                        raise ValueError(
                            'SOULSBY_CLARKE needs finite wave and current directions '
                            'where both stresses are materially positive '
                            f'(>{stress_eps:g} Pa). Supply to/from wave direction and '
                            'bottom or depth-averaged current velocity, or select the '
                            'scalar sum/max/rss combination.')
                    direction_rejected |= missing_direction

                total = tau_c + tau_wave
                fraction = np.divide(
                    tau_wave,
                    total,
                    out=np.zeros(n),
                    where=total > 0
                )
                tau_m = tau_c * (1.0 + 1.2 * fraction**3.2)

                # Choose the wave half-cycle that reinforces the current projection.
                dot = ec_x * ew_x + ec_y * ew_y
                sign = np.where(dot < 0, -1.0, 1.0)

                tau_eff_x = tau_m * ec_x + sign * tau_wave * ew_x
                tau_eff_y = tau_m * ec_y + sign * tau_wave * ew_y
                tau_eff = np.hypot(tau_eff_x, tau_eff_y)

                only_current_active = current_active & ~wave_active
                only_wave_active = wave_active & ~current_active
                tau_eff[only_current_active] = tau_c[only_current_active]
                tau_eff[only_wave_active] = tau_wave[only_wave_active]

            if tau_other is not None and np.any(other_active):
                # The supplied other stress is a true signed vector. Add it to
                # the already-resolved Soulsby/current-wave resultant rather than
                # increasing the scalar magnitude in quadrature.
                base_active = np.isfinite(tau_eff) & (tau_eff > stress_eps)
                base_vec_mag = np.hypot(tau_eff_x, tau_eff_y)
                base_direction_missing = base_active & (
                    ~np.isfinite(base_vec_mag) | (base_vec_mag <= stress_eps)
                )
                cannot_add_directionally = other_active & base_direction_missing
                if direction_rejected is not None:
                    cannot_add_directionally &= ~direction_rejected
                if np.any(cannot_add_directionally):
                    if tau_wave is not None:
                        required_wave = cannot_add_directionally & wave_active & ~has_wave_dir
                        for name in (forcing['to_direction'], forcing['from_direction']):
                            self._data_quality_note_conditional(name, idx, required_wave)
                    self._data_quality_note_virtual(
                        'soulsby_clarke_other_stress_direction', 'hard_missing',
                        int(np.count_nonzero(cannot_add_directionally)),
                        idx=idx[cannot_add_directionally])
                    if direction_rejected is None:
                        raise ValueError(
                            'SOULSBY_CLARKE cannot directionally add the supplied '
                            'x/y other bed stress where the materially active '
                            'current/wave resultant has no finite direction. Supply '
                            'the required current/wave direction inputs for those '
                            'elements or use a scalar heuristic combination mode.')
                    direction_rejected |= cannot_add_directionally

                tau_eff_x[other_active] += tau_other_x[other_active]
                tau_eff_y[other_active] += tau_other_y[other_active]
                tau_eff[other_active] = np.hypot(
                    tau_eff_x[other_active], tau_eff_y[other_active])

        elif combo in ('sum', 'max', 'rss'):
            # Preserve the established scalar current/wave heuristic for each
            # mode. The directional other-stress pair participates in the
            # diagnostic/resultant direction instead of being collapsed to an
            # anonymous scalar contribution.
            base_dir_x, base_dir_y, base_dir_known = _fallback_direction()

            if combo == 'sum':
                tau_base = tau_c.copy()
                if tau_wave is not None:
                    tau_base = tau_base + tau_wave
            elif combo == 'max':
                tau_base = tau_c.copy()
                if tau_wave is not None:
                    tau_base = np.maximum(tau_base, tau_wave)
            else:  # rss
                tau_base_sq = tau_c ** 2
                if tau_wave is not None:
                    tau_base_sq = tau_base_sq + tau_wave ** 2
                tau_base = np.sqrt(tau_base_sq)

            base_active = np.isfinite(tau_base) & (tau_base > stress_eps)
            base_seed_x = tau_base * base_dir_x
            base_seed_y = tau_base * base_dir_y
            base_known_for_result = (~base_active) | base_dir_known

            if tau_other is None:
                tau_eff = tau_base
                tau_eff_x, tau_eff_y = _scale_direction_to_magnitude(
                    tau_eff, base_seed_x, base_seed_y, base_known_for_result)
            elif combo == 'sum':
                tau_eff = tau_base + tau_other
                tau_eff_x, tau_eff_y = _scale_direction_to_magnitude(
                    tau_eff,
                    base_seed_x + tau_other_x,
                    base_seed_y + tau_other_y,
                    base_known_for_result)
            elif combo == 'max':
                # Strict greater-than makes ties deterministic: an exact tie
                # retains the established current/wave base direction.
                other_wins = tau_other > tau_base
                tau_eff = np.maximum(tau_base, tau_other)
                seed_x = np.where(other_wins, tau_other_x, base_seed_x)
                seed_y = np.where(other_wins, tau_other_y, base_seed_y)
                direction_known = np.where(
                    other_wins, True, base_known_for_result)
                tau_eff_x, tau_eff_y = _scale_direction_to_magnitude(
                    tau_eff, seed_x, seed_y, direction_known)
            else:  # rss
                tau_eff = np.sqrt(tau_base ** 2 + tau_other ** 2)
                tau_eff_x, tau_eff_y = _scale_direction_to_magnitude(
                    tau_eff,
                    base_seed_x + tau_other_x,
                    base_seed_y + tau_other_y,
                    base_known_for_result)

        else:
            raise ValueError(f"Unknown shear_stress_combination: {combo!r}")

        # Rejected rows are never used by exchange probabilities. Do not expose
        # an invented effective magnitude or vector for these rows.
        if direction_rejected is not None and np.any(direction_rejected):
            tau_eff[direction_rejected] = np.nan
            tau_eff_x[direction_rejected] = np.nan
            tau_eff_y[direction_rejected] = np.nan

        # NaNs distinguish materially active stress with unknown direction
        # from an actual numerical/physical zero-stress state. This applies to
        # every combination mode, including an active directional other stress
        # when waves are disabled.
        effective_active = np.isfinite(tau_eff) & (tau_eff > stress_eps)
        vector_mag = np.hypot(tau_eff_x, tau_eff_y)
        unknown_direction = effective_active & (
            ~np.isfinite(vector_mag) | (vector_mag <= stress_eps)
        )
        tau_eff_x[unknown_direction] = np.nan
        tau_eff_y[unknown_direction] = np.nan

        known_direction = effective_active & ~unknown_direction
        if np.any(known_direction):
            vector_mag = np.hypot(tau_eff_x, tau_eff_y)
            if np.any(~np.isclose(
                    vector_mag[known_direction], tau_eff[known_direction],
                    rtol=1.0e-12, atol=stress_eps)):
                raise RuntimeError(
                    'Effective bed-stress vector components are inconsistent '
                    'with tau_effective after stress combination.')

        ustar_eff = np.sqrt(np.maximum(tau_eff, 0.0) / np.maximum(rho, eps))

        return {
            'tau_bx': tau_bx,                  # current-only x-component
            'tau_by': tau_by,                  # current-only y-component
            'tau_current': tau_c,              # current-only magnitude
            'tau_wave': tau_wave if tau_wave is not None else np.zeros(n, dtype=float),
            'tau_other_x': tau_other_x,
            'tau_other_y': tau_other_y,
            'tau_other': (
                tau_other if tau_other is not None else np.zeros(n, dtype=float)),
            **{name: wave[name] for name in
               ('wave_orbital_velocity', 'wave_excursion', 'wave_number',
                'wave_friction_factor', 'wave_z0', 'wave_water_depth',
                'wave_spectral_orbital_velocity',
                'wave_spectral_angular_frequency',
                'wave_spectral_representative_period',
                'wave_spectral_representative_excursion',
                'wave_madsen_x')},
            'tau_effective': tau_eff,          # combined magnitude
            'tau_effective_x': tau_eff_x,      # combined x-component
            'tau_effective_y': tau_eff_y,      # combined y-component
            'ustar_effective': ustar_eff,
            'rho': rho,
            'Cd': Cd,
            'speed': speed,
            'z_ref': z_ref,
            'z0': z0,
        }

    ###########################################################################
    # Helpers for resuspension thresholds and probabilities
    ###########################################################################

    def _legacy_sediment_exchange(self):
        """One selector governs both deposition and resuspension physics."""
        return (self.get_config('chemical:sediment:resuspension_probability_model')
                == 'LEGACY')

    def _resolved_exchange_branch_config(self):
        """Return the canonical configured exchange branch."""
        return self.get_config('chemical:sediment:exchange_branch')

    def _resolved_resuspension_critstress_mode(self):
        """Return the canonical configured resuspension critical-stress mode."""
        return self.get_config('chemical:sediment:resuspension_critstress_mode')

    def _exchange_branch(self, idx=None):
        """Return shared COHESIVE/NONCOHESIVE exchange branch.

        AUTO classification uses authoritative element diameter. Exact equality to
        the configured boundary is NONCOHESIVE.
        """
        branch_cfg = self._resolved_exchange_branch_config()
        if branch_cfg in ('NONCOHESIVE', 'COHESIVE'):
            return branch_cfg
        if branch_cfg != 'AUTO':
            raise ValueError(f'Unknown exchange_branch: {branch_cfg!r}')
        diameter = self._element_exchange_diameter(idx=idx)
        threshold = float(self.get_config('chemical:sediment:cohesive_diameter_threshold'))
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError('cohesive_diameter_threshold must be finite and > 0')
        branch = np.where(diameter >= threshold, 'NONCOHESIVE', 'COHESIVE')
        return branch if np.asarray(branch).ndim > 0 else str(branch)

    # d50_mm is MILLIMETERS for classification only; convert to meters for hydrodynamic formulas.
    def classify_sediment(self, d50_mm: float) -> str:
        """
        Classify sediment from median grain size d50 [mm].
            d50 < 0.0039     -> clay
            d50 < 0.0625     -> silt
            d50 < 2.0        -> sand
            otherwise        -> gravel
        """
        if d50_mm < 0:
            raise ValueError('d50_mm must be nonnegative')
        if d50_mm < 0.0039:
            return 'clay'
        elif d50_mm < 0.0625:
            return 'silt'
        elif d50_mm < 2.0:
            return 'sand'
        else:
            return 'gravel'

    # This routine requires grain diameter d_m [m], not sediment classification d50_mm [mm].
    def dimensionless_grain_size(self, d_m, rho_s=2650.0, rho_w=1000.0, nu=1.004e-6, g=9.81):
        """
        Compute dimensionless grain size D*.
        Let:
            s = rho_s / rho_w
        Then:
            D* = d * [ g * (s - 1) / nu^2 ]^(1/3)
        where:
            d     = grain diameter [m]
            rho_s = sediment density [kg/m3]
            rho_w = water density [kg/m3]
            nu    = kinematic viscosity [m2/s]
            g     = gravity [m/s2]

        D* is used in empirical Shields-type threshold relations.
        """
        d_m = np.asarray(d_m, dtype=float)
        rho_w = np.asarray(rho_w, dtype=float)
        if np.any(d_m <= 0):
            raise ValueError('d_m must be > 0')
        if np.any(rho_s <= rho_w):
            raise ValueError('rho_s must be > rho_w for sediment in water')
        if nu <= 0:
            raise ValueError('nu must be > 0')
        s = rho_s / rho_w
        return d_m * ((g * (s - 1.0)) / (nu ** 2)) ** (1.0 / 3.0)

    def theta_cr_soulsby_whitehouse(self, d_m, rho_s=2650.0, rho_w=1000.0, nu=1.004e-6, g=9.81):
        """
        Compute critical Shields parameter using the Soulsby-Whitehouse relation.
            theta_cr = 0.30 / (1 + 1.2 * D*)
                     + 0.055 * (1 - exp(-0.02 * D*))

        where D* is the dimensionless grain size.
        This relation gives the threshold dimensionless bed shear stress for
        noncohesive sediment motion.
        """
        D_star = self.dimensionless_grain_size(d_m, rho_s=rho_s, rho_w=rho_w, nu=nu, g=g)
        return 0.30 / (1.0 + 1.2 * D_star) + 0.055 * (1.0 - np.exp(-0.02 * D_star))

    def theta_cr_van_rijn(self, d_m, rho_s=2650.0, rho_w=1000.0, nu=1.004e-6, g=9.81):
        """
        Compute critical Shields parameter using the Van Rijn piecewise relation.
        For D* = dimensionless grain size, with D* >= 1:
            theta = 0.24  * D*^-1.00     for 1 <= D* <= 4
            theta = 0.14  * D*^-0.64     for 4   < D* <= 10
            theta = 0.04  * D*^-0.10     for 10  < D* <= 20
            theta = 0.013 * D*^0.29      for 20  < D* <= 150
            theta = 0.055                for D* > 150
        """
        D_star = self.dimensionless_grain_size(d_m, rho_s=rho_s, rho_w=rho_w, nu=nu, g=g)
        if np.any(~np.isfinite(D_star) | (D_star < 1.0)):
            raise ValueError('Van Rijn critical Shields relation requires finite D* >= 1')
        theta = np.empty_like(D_star, dtype=float)
        m1 = D_star <= 4.0
        m2 = (D_star > 4.0) & (D_star <= 10.0)
        m3 = (D_star > 10.0) & (D_star <= 20.0)
        m4 = (D_star > 20.0) & (D_star <= 150.0)
        m5 = D_star > 150.0
        theta[m1] = 0.24 * D_star[m1] ** -1.0
        theta[m2] = 0.14 * D_star[m2] ** -0.64
        theta[m3] = 0.04 * D_star[m3] ** -0.10
        theta[m4] = 0.013 * D_star[m4] ** 0.29
        theta[m5] = 0.055
        return theta

    # Owen rho_d [kg dry sediment/m3 bulk sediment]; empirical a units Pa*(m3/kg)^b, b dimensionless.
    def tau_ce_owen(self, rho_d, a, b):
        """
        Compute cohesive critical erosion stress [Pa] using an Owen-type dry-density relation.
            tau_ce = a * rho_d^b
        where:
            rho_d = dry bulk density
            a, b  = empirical coefficients
        """
        if rho_d <= 0:
            raise ValueError('rho_d must be > 0')
        return a * (rho_d ** b)

    def get_resuspension_critstress(self, idx=None):
        """Return local resuspension critical shear stress [Pa].

        USER is prescribed threshold physics and is independent of mapped bed d50.
        FROM_DIAMETER uses authoritative transported-element diameter.
        """
        if idx is None:
            n = self.num_elements_active()
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()
            n = idx.size

        mode = self._resolved_resuspension_critstress_mode()
        if mode == 'USER':
            ustar_cr = float(self.get_config('chemical:sediment:resuspension_critustar'))
            if ustar_cr >= 0.0:
                T = self._env_array('sea_water_temperature', 10.0, idx=idx)
                S = self._env_array('sea_water_salinity', 34.0, idx=idx)
                rho_w = self.sea_water_density(T=T, S=S)
                tau_cr = rho_w * (ustar_cr ** 2)
            else:
                tau0 = float(self.get_config('chemical:sediment:resuspension_critstress'))
                if not np.isfinite(tau0) or tau0 <= 0.0:
                    raise ValueError('USER resuspension_critstress must be finite and > 0')
                tau_cr = np.full(n, tau0, dtype=float)
        elif mode == 'FROM_DIAMETER':
            diameter = self._element_exchange_diameter(idx=idx)
            branch = self._exchange_branch(idx=idx)
            branch_arr = np.full(n, branch, dtype='<U12') if isinstance(branch, str) else np.asarray(branch, dtype='<U12').ravel()
            if branch_arr.size != n:
                raise ValueError('Local exchange branch array has wrong size')
            tau_cr = np.zeros(n, dtype=float)
            rho_s = float(self.get_config('chemical:sediment:critstress_rho_s'))
            nu = float(self.get_config('chemical:sediment:critstress_nu'))
            T = self._env_array('sea_water_temperature', 10.0, idx=idx)
            S = self._env_array('sea_water_salinity', 34.0, idx=idx)
            rho_w = np.asarray(self.sea_water_density(T=T, S=S), dtype=float)
            mask_non = branch_arr == 'NONCOHESIVE'
            if np.any(mask_non):
                method = self.get_config('chemical:sediment:resuspension_critstress_method')
                d = diameter[mask_non]
                rw = rho_w[mask_non]
                if method == 'soulsby_whitehouse':
                    theta = self.theta_cr_soulsby_whitehouse(d, rho_s=rho_s, rho_w=rw, nu=nu, g=9.81)
                elif method == 'van_rijn':
                    theta = self.theta_cr_van_rijn(d, rho_s=rho_s, rho_w=rw, nu=nu, g=9.81)
                else:
                    raise ValueError(f'Unknown noncohesive method: {method!r}')
                tau_cr[mask_non] = np.maximum(theta * (rho_s - rw) * 9.81 * d, 0.0)
            mask_coh = branch_arr == 'COHESIVE'
            if np.any(mask_coh):
                rho_d = float(self.get_config('chemical:sediment:critstress_owen_rho_d'))
                a = float(self.get_config('chemical:sediment:critstress_owen_a'))
                b = float(self.get_config('chemical:sediment:critstress_owen_b'))
                if rho_d <= 0 or a <= 0 or b <= 0:
                    raise ValueError('Cohesive resuspension_critstress requires positive critstress_owen_rho_d, critstress_owen_a, and critstress_owen_b')
                tau_cr[mask_coh] = self.tau_ce_owen(rho_d=rho_d, a=a, b=b)
        else:
            raise ValueError(f'Unknown resuspension_critstress_mode: {mode!r}')

        if self.get_config('chemical:sediment:use_mapped_resuspension_critstress'):
            tau_cr_map = self._local_resuspension_critstress_map(idx=idx)
            if tau_cr_map is not None:
                mapped = np.asarray(tau_cr_map, dtype=float)
                if mapped.ndim == 0:
                    mapped = np.full(n, float(mapped), dtype=float)
                elif mapped.size != n:
                    raise ValueError('Local resuspension critical-stress map has wrong size')
                valid = np.isfinite(mapped) & (mapped > 0.0)
                tau_cr = np.where(valid, mapped, tau_cr)

        if self.get_config('chemical:sediment:use_critstress_heterogeneity'):
            eta = np.asarray(self.elements.critstress_factor if idx is None else self.elements.critstress_factor[idx], dtype=float)
            tau_cr = np.asarray(tau_cr, dtype=float) * np.maximum(eta, 1e-12)
        return np.asarray(tau_cr, dtype=float)

    # Deposition reduction depends on dimensionless ratio tau[Pa]/tau_cr_dep[Pa].
    def krone_deposition_reduction(self, tau, tau_cr_dep):
        """
        Krone-type deposition reduction factor.
            alpha_d = max(0, 1 - tau / tau_cr_dep)
        """
        tau = np.asarray(tau, dtype=float)
        tau_cr_dep = np.asarray(tau_cr_dep, dtype=float)
        return np.maximum(0.0, 1.0 - tau / np.maximum(tau_cr_dep, 1e-30))

    def linear_excess_shear_factor(self, tau, tau_cr_res):
        """
        Linear excess-shear factor above the resuspension threshold.
            factor = max(0, tau / tau_cr_res - 1)
        This is the time-independent excess-stress form used by the
        INSTANTANEOUS_EXCESS_SHEAR resuspension model.
        """
        tau = np.asarray(tau, dtype=float)
        tau_cr_res = np.asarray(tau_cr_res, dtype=float)
        return np.maximum(0.0, tau / np.maximum(tau_cr_res, 1e-30) - 1.0)

    def _resolved_user_deposition_threshold(self, branch):
        branch = str(branch).upper()
        if branch == 'COHESIVE':
            key = 'chemical:sediment:deposition_critstress_cohesive'
        elif branch == 'NONCOHESIVE':
            key = 'chemical:sediment:deposition_critstress_noncohesive'
        else:
            raise ValueError(f'Unknown deposition branch: {branch!r}')
        value = float(self.get_config(key))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f'{key} must be finite and > 0')
        return value

    def _validate_deposition_configuration(self):
        if (self._legacy_sediment_exchange() or
                not self.get_config('chemical:sediment:enable_deposition')):
            return
        threshold = float(self.get_config('chemical:sediment:cohesive_diameter_threshold'))
        if not np.isfinite(threshold) or threshold <= 0.0:
            raise ValueError('cohesive_diameter_threshold must be finite and > 0')
        coh = self.get_config('chemical:sediment:deposition_model_cohesive')
        non = self.get_config('chemical:sediment:deposition_model_noncohesive')
        if coh == 'KRONE_USER':
            self._resolved_user_deposition_threshold('COHESIVE')
        elif coh == 'KRONE_SETTLING':
            pass
        elif coh != 'CONTINUOUS':
            raise ValueError(f'Unknown cohesive deposition model: {coh!r}')
        if non == 'GESSLER_USER':
            self._resolved_user_deposition_threshold('NONCOHESIVE')
        elif non == 'GESSLER_SHIELDS':
            method = self.get_config('chemical:sediment:deposition_shields_method')
            if method not in ('soulsby_whitehouse','van_rijn'):
                raise ValueError(f'Unknown deposition Shields method: {method!r}')
        elif non != 'CONTINUOUS':
            raise ValueError(f'Unknown noncohesive deposition model: {non!r}')
        if non.startswith('GESSLER'):
            sigma = float(self.get_config('chemical:sediment:gessler_sigma'))
            if not np.isfinite(sigma) or sigma <= 0.0:
                raise ValueError('chemical:sediment:gessler_sigma must be finite and > 0')

    # Fit uses ws numerical value in m/s (log10(ws/(1 m/s))); returns u_star_cr [m/s].
    def _cohesive_settling_critical_velocity(self, ws):
        """Critical deposition shear velocity from Krestenitis et al. (2007), Eq. 17.

        Krestenitis et al. attribute the relation to Pohlmann & Puls (1994);
        """
        ws = np.asarray(ws, dtype=float)
        if np.any(~np.isfinite(ws) | (ws < 0.0)):
            raise ValueError('Settling-speed magnitude must be finite and >= 0')
        out = np.full(ws.shape, np.nan, dtype=float)
        positive = ws > 0.0
        low = positive & (ws <= 5.0e-5)
        mid = positive & (ws > 5.0e-5) & (ws <= 5.0e-4)
        high = positive & (ws > 5.0e-4)
        out[low] = 0.008
        out[mid] = 0.008 + 0.02 * (np.log10(ws[mid]) + 4.3)
        out[high] = 0.028
        return out

    def _cohesive_deposition_reference_stress(self, idx, ws, rho_w, model):
        ws = np.asarray(ws, dtype=float)
        rho_w = np.asarray(rho_w, dtype=float)
        if rho_w.ndim == 0:
            rho_w = np.full(ws.shape, float(rho_w), dtype=float)
        if rho_w.shape != ws.shape or np.any(~np.isfinite(rho_w) | (rho_w <= 0.0)):
            raise ValueError('KRONE_SETTLING requires finite positive local water density')
        if model == 'KRONE_USER':
            return np.full(ws.shape, self._resolved_user_deposition_threshold('COHESIVE'), dtype=float)
        if model == 'KRONE_SETTLING':
            ustar = self._cohesive_settling_critical_velocity(ws)
            return rho_w * ustar**2
        if model == 'CONTINUOUS':
            return np.full(ws.shape, np.nan, dtype=float)
        raise ValueError(f'Unknown cohesive deposition model: {model!r}')

    def _noncohesive_deposition_reference_stress(self, idx, model):
        idx = np.asarray(idx, dtype=np.int64).ravel()
        n = idx.size
        if model == 'GESSLER_USER':
            return np.full(n, self._resolved_user_deposition_threshold('NONCOHESIVE'), dtype=float)
        if model == 'CONTINUOUS':
            return np.full(n, np.nan, dtype=float)
        if model != 'GESSLER_SHIELDS':
            raise ValueError(f'Unknown noncohesive deposition model: {model!r}')
        d = self._element_exchange_diameter(idx=idx)
        rho_s = float(self.get_config('chemical:sediment:critstress_rho_s'))
        nu = float(self.get_config('chemical:sediment:critstress_nu'))
        T = self._env_array('sea_water_temperature', 10.0, idx=idx)
        S = self._env_array('sea_water_salinity', 34.0, idx=idx)
        rho_w = np.asarray(self.sea_water_density(T=T, S=S), dtype=float)
        if np.any(~np.isfinite(rho_w) | (rho_w <= 0.0)):
            raise ValueError('GESSLER_SHIELDS requires finite positive water density')
        method = self.get_config('chemical:sediment:deposition_shields_method')
        if method == 'soulsby_whitehouse':
            theta = self.theta_cr_soulsby_whitehouse(d, rho_s=rho_s, rho_w=rho_w, nu=nu, g=9.81)
        elif method == 'van_rijn':
            theta = self.theta_cr_van_rijn(d, rho_s=rho_s, rho_w=rho_w, nu=nu, g=9.81)
        else:
            raise ValueError(f'Unknown deposition Shields method: {method!r}')
        tau_ref = np.maximum(theta * (rho_s - rho_w) * 9.81 * d, 0.0)
        if np.any(~np.isfinite(tau_ref) | (tau_ref <= 0.0)):
            raise ValueError('Calculated noncohesive deposition reference stress must be finite and > 0')
        return tau_ref

    # Gaussian argument (tau_ref[Pa]/tau[Pa]-1)/sigma[-] is dimensionless; output is a probability factor.
    def _gessler_deposition_factor(self, tau, tau_ref, sigma):
        tau = np.asarray(tau, dtype=float)
        tau_ref = np.asarray(tau_ref, dtype=float)
        sigma = float(sigma)
        if np.any(~np.isfinite(tau) | (tau < 0.0)):
            raise ValueError('Effective bed stress must be finite and >= 0')
        if np.any(~np.isfinite(tau_ref) | (tau_ref <= 0.0)):
            raise ValueError('Gessler reference stress must be finite and > 0')
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError('Gessler sigma must be finite and > 0')
        out = np.ones(np.broadcast(tau, tau_ref).shape, dtype=float)
        t = np.broadcast_to(tau, out.shape)
        tr = np.broadcast_to(tau_ref, out.shape)
        positive = t > 0.0
        if np.any(positive):
            from scipy.special import ndtr
            y = (tr[positive] / t[positive] - 1.0) / sigma
            out[positive] = ndtr(y)
        return np.clip(out, 0.0, 1.0)

    def _deposition_stress_factor(self, idx, tau, ws, rho_w):
        idx = np.asarray(idx, dtype=np.int64).ravel()
        tau = np.asarray(tau, dtype=float).ravel()
        ws = np.asarray(ws, dtype=float).ravel()
        rho_w = np.asarray(rho_w, dtype=float).ravel()
        n = idx.size
        if not (tau.size == ws.size == rho_w.size == n):
            raise ValueError('Deposition branch inputs must have matching lengths')
        if np.any(~np.isfinite(tau) | (tau < 0.0)):
            raise ValueError('Effective bed stress must be finite and >= 0')
        if np.any(~np.isfinite(ws) | (ws < 0.0)):
            raise ValueError('Settling-speed magnitude must be finite and >= 0')
        branch = self._exchange_branch(idx=idx)
        branch_arr = np.full(n, branch, dtype='<U12') if isinstance(branch, str) else np.asarray(branch, dtype='<U12').ravel()
        if branch_arr.size != n:
            raise ValueError('Exchange branch array has wrong size')
        alpha = np.empty(n, dtype=float)
        tau_cr_dep = np.full(n, np.nan, dtype=float)

        coh = branch_arr == 'COHESIVE'
        if np.any(coh):
            model = self.get_config('chemical:sediment:deposition_model_cohesive')
            ref = self._cohesive_deposition_reference_stress(idx[coh], ws[coh], rho_w[coh], model)
            tau_cr_dep[coh] = ref
            if model == 'CONTINUOUS':
                alpha[coh] = 1.0
            else:
                # ws==0 has zero hazard; avoid interpreting NaN threshold as physics.
                zero_ws = ws[coh] == 0.0
                a = np.ones(np.sum(coh), dtype=float)
                eval_mask = ~zero_ws
                if np.any(eval_mask):
                    a[eval_mask] = self.krone_deposition_reduction(tau[coh][eval_mask], ref[eval_mask])
                alpha[coh] = a

        non = branch_arr == 'NONCOHESIVE'
        if np.any(non):
            model = self.get_config('chemical:sediment:deposition_model_noncohesive')
            ref = self._noncohesive_deposition_reference_stress(idx[non], model)
            tau_cr_dep[non] = ref
            if model == 'CONTINUOUS':
                alpha[non] = 1.0
            else:
                alpha[non] = self._gessler_deposition_factor(
                    tau[non], ref, self.get_config('chemical:sediment:gessler_sigma'))
        unknown = ~(coh | non)
        if np.any(unknown):
            raise ValueError(f'Unknown exchange branch values: {np.unique(branch_arr[unknown]).tolist()}')
        if np.any(~np.isfinite(alpha) | (alpha < 0.0) | (alpha > 1.0)):
            raise ValueError('Deposition stress factor must be finite and within [0, 1]')
        return alpha, tau_cr_dep

    def _deposition_probability_from_factor(self, alpha_d, ws, dt, h_b):
        alpha_d = np.asarray(alpha_d, dtype=float)
        ws = np.asarray(ws, dtype=float)
        h_b = np.asarray(h_b, dtype=float)
        dt = float(dt)
        if np.any(~np.isfinite(alpha_d) | (alpha_d < 0.0) | (alpha_d > 1.0)):
            raise ValueError('Deposition stress factor must be finite and within [0,1]')
        if np.any(~np.isfinite(ws) | (ws < 0.0)):
            raise ValueError('Settling-speed magnitude must be finite and >= 0')
        if np.any(~np.isfinite(h_b) | (h_b <= 0.0)):
            raise ValueError('Interaction-layer thickness must be finite and > 0')
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError('Deposition timestep must be finite and >= 0')
        # ws[m/s]*alpha[-]/h_b[m] => hazard[s^-1]; hazard*dt[s] dimensionless.
        hazard = ws * alpha_d / h_b
        return np.clip(-np.expm1(-hazard * dt), 0.0, 1.0)

    # rho_s[kg/m3]*active depth[m]*solid fraction[-] gives bed mass per area[kg/m2].
    def _local_erodible_mass_per_area(self, idx=None):
        """
        Return the locally erodible bed mass per unit area.
            m_erodible = rho_s * (1 - porosity) * Sed_L_eff * effective_fraction
        where:
            rho_s              = sediment density [kg/m3]
            Sed_L_eff          = active sediment thickness [m]
            effective_fraction = fraction of sorbing / erodible sediment
        This quantity is used to convert cohesive erosion flux [kg m-2 s-1]
        into a resuspension hazard [1/s].
        """
        if idx is None:
            idx = np.arange(self.num_elements_active(), dtype=np.int64)
        else:
            idx = np.asarray(idx, dtype=np.int64).ravel()

        Sed_L_env = self._env_array('active_sediment_layer_thickness', 0.0, idx=idx)
        Sed_L_0 = float(self.get_config('chemical:sediment:mixing_depth'))
        Sed_L_eff = np.where(
            np.isfinite(Sed_L_env) & (Sed_L_env >= 0.0),
            Sed_L_env, Sed_L_0)

        rho_s = float(self.get_config('chemical:sediment:density'))
        poro = float(self.get_config('chemical:sediment:porosity'))
        f_eff = float(self.get_config('chemical:sediment:effective_fraction'))

        m_erodible = (
            rho_s *
            np.maximum(1.0 - poro, 0.0) *
            np.maximum(Sed_L_eff, 0.0) *
            np.maximum(f_eff, 0.0)
        )
        return np.asarray(m_erodible, dtype=float)

    def resuspension_probability(self, tau, tau_cr_res=None, dt=None, idx=None):
        """
        Resuspension probability for a single timestep.

        Two selectable models:
        1) INSTANTANEOUS_EXCESS_SHEAR (LEGACY)
           Reproduces the previous per-update, dt-independent implementation:
               p = max(0, tau/tau_cr - 1)
           then clipped to [0, 1]. This formulation is timestep-refinement
           inconsistent and is retained only for reproducing or comparing
           legacy runs.
        2) TIMESTEP_DEPENDENT
           Uses timestep-dependent pickup/erosion probability:
               NONCOHESIVE:
                   lambda = ((tau/tau_cr) - 1)^n / T_pickup
                   p = 1 - exp(-lambda * dt)
               COHESIVE:
                   E = Kd * max(tau - tau_cr, 0)                 [kg m-2 s-1]
                   lambda = E / m_erodible                       [1/s]
                   p = 1 - exp(-lambda * dt)
               where:
                   m_erodible ~= rho_s * (1-porosity) * mixing_depth * effective_fraction
        """
        tau = np.asarray(tau, dtype=float)
        if np.any(~np.isfinite(tau) | (tau < 0.0)):
            raise ValueError('Effective bed stress must be finite and >= 0')

        if tau_cr_res is None:
            tau_cr_res = self.get_resuspension_critstress()
        tau_cr_res = np.asarray(tau_cr_res, dtype=float)

        prob_model = self.get_config('chemical:sediment:resuspension_probability_model')

        # time-independent formulation
        # Legacy instantaneous probability is per update and intentionally has no dt; do not treat as rate.
        if prob_model == 'INSTANTANEOUS_EXCESS_SHEAR':
            p_res = self.linear_excess_shear_factor(tau, tau_cr_res)
            return np.clip(p_res, 0.0, 1.0)

        # timestep-dependent formulation
        if prob_model != 'TIMESTEP_DEPENDENT':
            raise ValueError(f'Unknown resuspension_probability_model: {prob_model!r}')

        if dt is None:
            dt = self.time_step.total_seconds()
        dt = float(dt)
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError('TIMESTEP_DEPENDENT resuspension timestep must be finite and >= 0')

        branch = self._exchange_branch(idx=idx)
        if isinstance(branch, str):
            branch_arr = np.full(tau.shape, branch, dtype='<U12')
        else:
            branch_arr = np.asarray(branch, dtype='<U12')
            if branch_arr.shape != tau.shape:
                branch_arr = np.asarray(branch_arr).reshape(tau.shape)

        hazard = np.zeros_like(tau, dtype=float)

        mask_coh = branch_arr == 'COHESIVE'
        if np.any(mask_coh):
            Kd = np.asarray(self._local_erodibility_Kd(idx=idx), dtype=float)
            if Kd.ndim == 0:
                Kd = np.full(tau.shape, float(Kd), dtype=float)
            m_erodible = self._local_erodible_mass_per_area(idx=idx)
            m_erodible = np.asarray(m_erodible, dtype=float)
            if m_erodible.ndim == 0:
                m_erodible = np.full(tau.shape, float(m_erodible), dtype=float)
            # Erosion Kd [kg/(m2 s Pa)] is NOT partition Kd [L/kg or m3/kg]; E/M_A gives s^-1.
            erosion_flux = np.maximum(Kd[mask_coh], 0.0) * np.maximum(tau[mask_coh] - tau_cr_res[mask_coh], 0.0)
            hazard[mask_coh] = np.where(
                m_erodible[mask_coh] > 0.0,
                erosion_flux / np.maximum(m_erodible[mask_coh], 1e-30),
                0.0,
            )

        mask_non = branch_arr == 'NONCOHESIVE'
        if np.any(mask_non):
            T_pickup = float(self.get_config('chemical:sediment:noncohesive_resuspension_timescale'))
            expo = float(self.get_config('chemical:sediment:noncohesive_excess_shear_exponent'))

            T_pickup = max(T_pickup, 1e-12)
            expo = max(expo, 1e-12)

            # Noncohesive excess-shear term is dimensionless; dividing by T_pickup[s] gives s^-1.
            excess = np.maximum(tau[mask_non] / np.maximum(tau_cr_res[mask_non], 1e-30) - 1.0, 0.0)
            hazard[mask_non] = (excess ** expo) / T_pickup                   # 1/s

        unknown = ~(mask_coh | mask_non)
        if np.any(unknown):
            raise ValueError(f'Unknown resuspension branch values: {np.unique(branch_arr[unknown]).tolist()}')

        p_res = -np.expm1(-hazard * dt)
        return np.clip(p_res, 0.0, 1.0)

    def _sample_critstress_factor(self, n):
        """
        Sample a persistent multiplicative heterogeneity factor for critical stress.

        If sigma_ln <= 0:
            eta = 1
        Otherwise:
            eta ~ LogNormal(mu_ln, sigma_ln)
        with:
            mu_ln = -0.5 * sigma_ln^2
        so that:
            E[eta] = 1
        This preserves the mean critical stress while introducing sub-grid spatial variability.
        """
        sigma_ln = float(self.get_config('chemical:sediment:critstress_heterogeneity_lnsigma'))
        if sigma_ln <= 0.0:
            return np.ones(n, dtype=np.float32)

        mu_ln = -0.5 * sigma_ln**2   # ensures mean(eta)=1
        return np.random.lognormal(mean=mu_ln, sigma=sigma_ln, size=n).astype(np.float32)

    ###########################################################################
    # Helpers for bed-interaction diagnostics
    ###########################################################################

    def _save_bed_interaction(self):
        return (
            bool(self.get_config('chemical:sediment:save_bed_interaction'))
            and hasattr(self.elements, 'p_dep')
        )

    def _reset_bed_interaction_variables(self):
        """
        Reset dense bed-interaction diagnostics for this timestep.

        This is intentionally O(N) when diagnostics are enabled. If these variables
        are written to output, resetting is required to avoid stale values from the
        previous timestep.
        """
        if not self._save_bed_interaction():
            return
        for name in Chemical.BED_INTERACTION_VARIABLE_NAMES:
            if hasattr(self.elements, name):
                getattr(self.elements, name).fill(np.nan)

    def _store_bed_interaction(
        self,
        idx,
        stress,
        p_dep=None,
        p_res=None,
        tau_cr_res=None,
        tau_cr_dep=None,
        deposition_stress_factor=None,
    ):
        if not self._save_bed_interaction():
            return
        self.elements.tau_bx[idx] = stress['tau_bx']
        self.elements.tau_by[idx] = stress['tau_by']
        self.elements.tau_current[idx] = stress['tau_current']
        self.elements.tau_effective[idx] = stress['tau_effective']
        self.elements.tau_effective_x[idx] = stress['tau_effective_x']
        self.elements.tau_effective_y[idx] = stress['tau_effective_y']
        self.elements.ustar_effective[idx] = stress['ustar_effective']
        self.elements.rho[idx] = stress['rho']
        self.elements.Cd[idx] = stress['Cd']
        self.elements.speed[idx] = stress['speed']
        self.elements.z_ref[idx] = stress['z_ref']
        if stress.get('z0', None) is not None:
            self.elements.z0[idx] = stress['z0']
        self.elements.tau_wave[idx] = stress['tau_wave']
        self.elements.tau_other_x[idx] = stress['tau_other_x']
        self.elements.tau_other_y[idx] = stress['tau_other_y']
        self.elements.tau_other[idx] = stress['tau_other']
        for name in ('wave_orbital_velocity', 'wave_excursion', 'wave_number',
                     'wave_friction_factor', 'wave_z0', 'wave_water_depth',
                     'wave_spectral_orbital_velocity',
                     'wave_spectral_angular_frequency',
                     'wave_spectral_representative_period',
                     'wave_spectral_representative_excursion',
                     'wave_madsen_x'):
            values = np.asarray(stress[name], dtype=float)
            target = getattr(self.elements, name)
            limit = np.finfo(target.dtype).max
            values = np.where(np.isfinite(values) & (np.abs(values) <= limit), values, np.nan)
            target[idx] = values
        if p_dep is not None:
            self.elements.p_dep[idx] = p_dep
        if p_res is not None:
            self.elements.p_res[idx] = p_res
        if tau_cr_res is not None:
            self.elements.tau_cr_res[idx] = tau_cr_res
        if tau_cr_dep is not None:
            self.elements.tau_cr_dep[idx] = tau_cr_dep
        if deposition_stress_factor is not None:
            self.elements.deposition_stress_factor[idx] = deposition_stress_factor

    ###########################################################################
    # Main sediment dynamics functions
    ###########################################################################

    def _empty_bed_update(self):
        """Return empty compact update arrays for bed_exchange()."""
        return (
            np.empty(0, dtype=np.int64),                         # idx
            np.empty(0, dtype=np.asarray(self.elements.specie).dtype),
            np.empty(0, dtype=np.asarray(self.elements.z).dtype),
            np.empty(0, dtype=np.asarray(self.elements.moving).dtype),
            np.empty(0, dtype=np.asarray(self.elements.critstress_factor).dtype),
        )

    def _bed_exchange_stress(self, idx, rejected):
        """Return stress for usable rows without changing the exchange snapshot."""
        if rejected is None:
            return self.compute_bottom_shear_stress(idx=idx), None
        bad = np.zeros(idx.size, dtype=bool)
        stress = self.compute_bottom_shear_stress(idx=idx, direction_rejected=bad)
        if np.any(bad):
            rejected[idx[bad]] = True
            stress = {name: (np.asarray(value)[~bad] if value is not None and
                             np.ndim(value) != 0 else value)
                      for name, value in stress.items()}
        return stress, ~bad

    def deposition(self, specie0, z0, dt, *, rejected=None):
        """
        Helper for bed_exchange().
        Decide suspended -> bed deposition using only the start-of-timestep state.
        Inputs:
          - specie0, z0: frozen initial species and depth arrays
          - dt: timestep [s]
        Eligible initial suspended species:
          - Particle reversible           -> Sediment reversible
          - Particle slowly reversible    -> Sediment slowly reversible
          - Particle irreversible         -> Sediment irreversible

        Only initially suspended elements inside the local near-bed interaction layer
        are considered. Deposition decisions are based only on the initial state, so
        elements newly resuspended later in the same timestep are not eligible here.

        Returns compact update arrays:
            idx, new_specie, new_z, new_moving, new_critstress_factor
        """
        if not self.get_config('chemical:sediment:enable_deposition'):
            return self._empty_bed_update()

        has_rev = hasattr(self, 'num_prev') and hasattr(self, 'num_srev')
        has_slow = hasattr(self, 'num_psrev') and hasattr(self, 'num_ssrev')
        has_irrev = hasattr(self, 'num_pirrev') and hasattr(self, 'num_sirrev')

        if not (has_rev or has_slow or has_irrev):
            logger.debug('No particle elements initiated, deposition was skipped')
            return self._empty_bed_update()

        # Build candidate indices directly instead of creating a full N-sized boolean mask.
        idx_parts = []

        if has_rev:
            idx = np.flatnonzero(specie0 == self.num_prev)
            if idx.size:
                idx_parts.append(idx)

        if has_slow:
            idx = np.flatnonzero(specie0 == self.num_psrev)
            if idx.size:
                idx_parts.append(idx)

        if has_irrev:
            idx = np.flatnonzero(specie0 == self.num_pirrev)
            if idx.size:
                idx_parts.append(idx)

        if not idx_parts:
            logger.debug('No particle elements present, deposition was skipped')
            return self._empty_bed_update()

        idx_susp = np.concatenate(idx_parts)

        z_susp = np.asarray(z0[idx_susp], dtype=float)
        if self.get_config('drift:water_column_stretching'):
            depth_susp = self._sediment_exchange_water_depth(idx_susp)
            Zmin_susp = -depth_susp
        else:
            Zmin_susp = -self._env_array(
                'sea_floor_depth_below_sea_level', 10000.0, idx=idx_susp,
            )
            depth_susp = np.maximum(-np.asarray(Zmin_susp, dtype=float), 0.0)

        # Near-bed interaction thickness.
        h_env = self._env_array(
            'interaction_sediment_layer_thickness',
            0.0,
            idx=idx_susp,
        )
        h_cfg = float(self.get_config('chemical:sediment:layer_thickness'))

        # Use reader value if available, otherwise config fallback.
        h_b_nominal = np.where(h_env > 0.0, h_env, h_cfg)

        # Effective near-bed interaction thickness cannot exceed local depth.
        h_b_susp = np.minimum(h_b_nominal, depth_susp)
        if self.get_config('drift:water_column_stretching'):
            if np.any(~np.isfinite(h_b_susp) | (h_b_susp <= 0.0)):
                raise ValueError('Nonpositive or invalid deposition interaction thickness')
        else:
            h_b_susp = np.maximum(h_b_susp, 1e-12)

        if self.get_config('drift:water_column_stretching'):
            near_bed_local = self._water_column_seabed_eligibility(
                z_susp, depth_susp, role='deposition',
                interaction_thickness=h_b_susp,
            )
        else:
            # Do not change legacy fixed-water-column deposition semantics.
            dist_above_bed = z_susp - Zmin_susp
            bed_roundoff = 1e-6 * np.maximum(depth_susp, 1.0)
            near_bed_local = (dist_above_bed >= -bed_roundoff) & \
                (dist_above_bed <= h_b_susp)

        if not np.any(near_bed_local):
            logger.debug('No particle elements present near seabed, deposition was skipped')
            return self._empty_bed_update()

        idx_dep = idx_susp[near_bed_local]
        Zmin_dep = Zmin_susp[near_bed_local]
        h_b_dep = h_b_susp[near_bed_local]

        if self._legacy_sediment_exchange():
            # Certain deposition for every eligible particle, no stress/settling
            # dependency and no stochastic draw.
            hit_dep_local = np.ones(idx_dep.size, dtype=bool)
            if self._save_bed_interaction():
                self.elements.p_dep[idx_dep] = 1.0
        else:
            stress_dep, keep = self._bed_exchange_stress(idx_dep, rejected)
            if keep is not None and not np.all(keep):
                idx_dep = idx_dep[keep]
                Zmin_dep = Zmin_dep[keep]
                h_b_dep = h_b_dep[keep]
                if not idx_dep.size:
                    return self._empty_bed_update()
            tau_dep = stress_dep['tau_effective']

            # Terminal velocity is signed [m/s]; ws is non-negative downward settling magnitude [m/s].
            ws_dep = np.maximum(
                -np.asarray(self.elements.terminal_velocity[idx_dep], dtype=float), 0.0,
            )
            deposition_stress_factor, tau_cr_dep = self._deposition_stress_factor(
                idx=idx_dep, tau=tau_dep, ws=ws_dep,
                rho_w=np.asarray(stress_dep['rho'], dtype=float),
            )
            p_dep = self._deposition_probability_from_factor(
                alpha_d=deposition_stress_factor, ws=ws_dep, dt=dt, h_b=h_b_dep,
            )
            self._store_bed_interaction(
                idx_dep, stress_dep, p_dep=p_dep, tau_cr_dep=tau_cr_dep,
                deposition_stress_factor=deposition_stress_factor,
            )
            hit_dep_local = np.random.random(idx_dep.size) < p_dep

        if not np.any(hit_dep_local):
            logger.debug('No particle elements hit deposition probability, deposition was skipped')
            return self._empty_bed_update()

        ii = idx_dep[hit_dep_local]
        Zhit = Zmin_dep[hit_dep_local]

        new_specie = np.empty(ii.size, dtype=np.asarray(self.elements.specie).dtype)
        new_z = np.empty(ii.size, dtype=np.asarray(self.elements.z).dtype)
        new_moving = np.empty(ii.size, dtype=np.asarray(self.elements.moving).dtype)
        new_crit = np.empty(
            ii.size,
            dtype=np.asarray(self.elements.critstress_factor).dtype,
        )

        new_z[:] = Zhit
        new_moving[:] = 0

        use_heterogeneity = (not self._legacy_sediment_exchange() and
                             self.get_config(
                                 'chemical:sediment:use_critstress_heterogeneity'))

        if has_rev:
            loc = specie0[ii] == self.num_prev
            if np.any(loc):
                n = np.count_nonzero(loc)
                new_specie[loc] = self.num_srev
                if use_heterogeneity:
                    new_crit[loc] = self._sample_critstress_factor(n)
                else:
                    new_crit[loc] = 1.0
                self.ntransformations[self.num_prev, self.num_srev] += n

        if has_slow:
            loc = specie0[ii] == self.num_psrev
            if np.any(loc):
                n = np.count_nonzero(loc)
                new_specie[loc] = self.num_ssrev
                if use_heterogeneity:
                    new_crit[loc] = self._sample_critstress_factor(n)
                else:
                    new_crit[loc] = 1.0
                self.ntransformations[self.num_psrev, self.num_ssrev] += n

        if has_irrev:
            loc = specie0[ii] == self.num_pirrev
            if np.any(loc):
                n = np.count_nonzero(loc)
                new_specie[loc] = self.num_sirrev
                if use_heterogeneity:
                    new_crit[loc] = self._sample_critstress_factor(n)
                else:
                    new_crit[loc] = 1.0
                self.ntransformations[self.num_pirrev, self.num_sirrev] += n

        return ii, new_specie, new_z, new_moving, new_crit

    def resuspension(self, specie0, z0, dt, *, rejected=None):
        """
        Helper for bed_exchange().
        Decide bed -> suspended resuspension using only the start-of-timestep state.
        Inputs:
          - specie0, z0: frozen initial species and depth arrays
          - dt: timestep [s]
        Eligible initial bed species:
          - Sediment reversible           -> Particle reversible
          - Sediment slowly reversible    -> Particle slowly reversible
          - Sediment irreversible         -> Particle irreversible
        Only initially bed-bound elements are considered. Resuspension decisions are
        based only on the initial state, so elements newly deposited earlier in the
        same timestep are not eligible here.
        Returns compact update arrays:
            idx, new_specie, new_z, new_moving, new_critstress_factor
        """
        if not self.get_config('chemical:sediment:enable_resuspension'):
            return self._empty_bed_update()

        has_rev = hasattr(self, 'num_prev') and hasattr(self, 'num_srev')
        has_slow = hasattr(self, 'num_psrev') and hasattr(self, 'num_ssrev')
        has_irrev = hasattr(self, 'num_pirrev') and hasattr(self, 'num_sirrev')

        if not (has_rev or has_slow or has_irrev):
            logger.debug('No sediment species initiated, resuspension was skipped')
            return self._empty_bed_update()

        # Build candidate indices directly instead of creating a full N-sized boolean mask.
        idx_parts = []
        if has_rev:
            idx = np.flatnonzero(specie0 == self.num_srev)
            if idx.size:
                idx_parts.append(idx)
        if has_slow:
            idx = np.flatnonzero(specie0 == self.num_ssrev)
            if idx.size:
                idx_parts.append(idx)
        if has_irrev:
            idx = np.flatnonzero(specie0 == self.num_sirrev)
            if idx.size:
                idx_parts.append(idx)
        if not idx_parts:
            logger.debug('No sediment elements present, resuspension was skipped')
            return self._empty_bed_update()

        idx_bed = np.concatenate(idx_parts)
        if self.get_config('drift:water_column_stretching'):
            drysed = self._confirmed_dry_sediment_mask(cached=True)
            idx_bed = idx_bed[~drysed[idx_bed]]
        if not idx_bed.size:
            return self._empty_bed_update()

        z_bed = np.asarray(z0[idx_bed], dtype=float)
        if self.get_config('drift:water_column_stretching'):
            H_bed = self._sediment_exchange_water_depth(idx_bed)
            Zmin_bed = -H_bed
            on_bed_local = self._water_column_seabed_eligibility(
                z_bed, H_bed, role='anchored',
            )
        else:
            Zmin_bed = -self._env_array(
                'sea_floor_depth_below_sea_level', 10000.0, idx=idx_bed,
            )
            on_bed_local = z_bed <= Zmin_bed

        if not np.any(on_bed_local):
            return self._empty_bed_update()

        idx_res = idx_bed[on_bed_local]
        Zmin_res = Zmin_bed[on_bed_local]

        if self._legacy_sediment_exchange():
            # ChemicalDrift V1.0 water-column current-speed comparison, including equality.
            u = self._env_array('x_sea_water_velocity', idx=idx_res)
            v = self._env_array('y_sea_water_velocity', idx=idx_res)
            speed = np.hypot(u, v)
            if not np.all(np.isfinite(speed)):
                raise ValueError('LEGACY resuspension requires finite current velocities')
            critvel = float(np.float32(self.get_config(
                'chemical:sediment:resuspension_critvel')))
            hit_res_local = speed >= critvel
            if self._save_bed_interaction():
                self.elements.speed[idx_res] = speed
                self.elements.p_res[idx_res] = hit_res_local.astype(float)
        else:
            stress_res, keep = self._bed_exchange_stress(idx_res, rejected)
            if keep is not None and not np.all(keep):
                idx_res = idx_res[keep]
                Zmin_res = Zmin_res[keep]
                if not idx_res.size:
                    return self._empty_bed_update()
            tau_res = stress_res['tau_effective']
            tau_cr_res = self.get_resuspension_critstress(idx=idx_res)
            p_res = self.resuspension_probability(
                tau=tau_res, tau_cr_res=tau_cr_res, dt=dt, idx=idx_res,
            )
            self._store_bed_interaction(
                idx_res, stress_res, p_res=p_res, tau_cr_res=tau_cr_res,
            )
            hit_res_local = np.random.random(idx_res.size) < p_res

        if not np.any(hit_res_local):
            return self._empty_bed_update()

        ii = idx_res[hit_res_local]
        Zhit = Zmin_res[hit_res_local]

        resuspension_depth = float(
            self.get_config('chemical:sediment:resuspension_depth')
        )
        std = float(
            self.get_config('chemical:sediment:resuspension_depth_uncert')
        )

        new_specie = np.empty(ii.size, dtype=np.asarray(self.elements.specie).dtype)
        new_z = np.empty(ii.size, dtype=np.asarray(self.elements.z).dtype)
        new_moving = np.empty(ii.size, dtype=np.asarray(self.elements.moving).dtype)
        new_crit = np.empty(
            ii.size,
            dtype=np.asarray(self.elements.critstress_factor).dtype,
        )

        new_moving[:] = 1
        new_crit[:] = 1.0

        if has_rev:
            loc = specie0[ii] == self.num_srev
            if np.any(loc):
                n = np.count_nonzero(loc)
                depth_jj = -Zhit[loc]
                depth_jj = np.maximum(depth_jj, 0.0)

                resuspension_depth_eff = np.minimum(
                    resuspension_depth,
                    depth_jj,
                )

                z_tmp = -depth_jj + resuspension_depth_eff

                if std > 0:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            'Adding uncertainty for resuspension from sediments: %s m',
                            std,
                        )
                    z_tmp += np.random.normal(0.0, std, n)

                z_tmp = np.maximum(z_tmp, -depth_jj)
                z_tmp = np.minimum(z_tmp, 0.0)

                new_specie[loc] = self.num_prev
                new_z[loc] = z_tmp
                self.ntransformations[self.num_srev, self.num_prev] += n

        if has_slow:
            loc = specie0[ii] == self.num_ssrev
            if np.any(loc):
                n = np.count_nonzero(loc)
                depth_jj = -Zhit[loc]
                depth_jj = np.maximum(depth_jj, 0.0)

                resuspension_depth_eff = np.minimum(
                    resuspension_depth,
                    depth_jj,
                )

                z_tmp = -depth_jj + resuspension_depth_eff

                if std > 0:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            'Adding uncertainty for resuspension from sediments: %s m',
                            std,
                        )
                    z_tmp += np.random.normal(0.0, std, n)

                z_tmp = np.maximum(z_tmp, -depth_jj)
                z_tmp = np.minimum(z_tmp, 0.0)

                new_specie[loc] = self.num_psrev
                new_z[loc] = z_tmp
                self.ntransformations[self.num_ssrev, self.num_psrev] += n

        if has_irrev:
            loc = specie0[ii] == self.num_sirrev
            if np.any(loc):
                n = np.count_nonzero(loc)
                depth_jj = -Zhit[loc]
                depth_jj = np.maximum(depth_jj, 0.0)

                resuspension_depth_eff = np.minimum(
                    resuspension_depth,
                    depth_jj,
                )

                z_tmp = -depth_jj + resuspension_depth_eff

                if std > 0:
                    if logger.isEnabledFor(logging.DEBUG):
                        logger.debug(
                            'Adding uncertainty for resuspension from sediments: %s m',
                            std,)
                    z_tmp += np.random.normal(0.0, std, n)

                z_tmp = np.maximum(z_tmp, -depth_jj)
                z_tmp = np.minimum(z_tmp, 0.0)

                new_specie[loc] = self.num_pirrev
                new_z[loc] = z_tmp
                self.ntransformations[self.num_sirrev, self.num_pirrev] += n

        return ii, new_specie, new_z, new_moving, new_crit

    def bed_exchange(self):
        """
        Apply probabilistic bed exchange using a single start-of-timestep snapshot.
        Deposition and resuspension are both evaluated from the same initial
        element state at the beginning of the timestep, so an element cannot undergo
        two bed-exchange transitions within one timestep.

        Start-of-step snapshot:
        The following fields are copied once at the beginning of the routine:
            specie, z, moving, critstress_factor
        All eligibility tests and Monte Carlo draws are based on that initial state.
        Updates are accumulated in new output arrays and applied only once at the end.

        Deposition branch:
        Eligible initial suspended species:
            prev -> srev, psrev -> ssrev, pirrev -> sirrev
        Steps:
          1) Select initially suspended elements.
          2) Restrict to elements inside the local near-bed interaction layer:
                 0 <= z - Zmin <= h_b
          3) Compute local effective bed shear stress:
                 tau_b = compute_bottom_shear_stress(...)
          4) Compute local settling speed toward the bed:
                 ws = max(-terminal_velocity, 0)
          5) Compute timestep deposition probability:
                 alpha_D, tau_cr_dep = _deposition_stress_factor(...); p_dep = _deposition_probability_from_factor(...)
          6) Perform a Monte Carlo deposition draw.
          7) For deposited elements:
                 specie <- corresponding sediment species
                 z      <- Zmin
                 moving <- 0
                 critstress_factor <- sampled heterogeneity factor, or 1.0

        Resuspension branch:
        Eligible initial bed species:
            srev -> prev, ssrev -> pssrev, sirrev -> pirrev
        Steps:
          1) Select initially bed-bound elements.
          2) Restrict to elements that are at or below the local seabed:
                 z <= Zmin
          3) Compute local effective bed shear stress:
                 tau_b = compute_bottom_shear_stress(...)
          4) Compute local critical resuspension stress:
                 tau_cr = get_resuspension_critstress(...)
          5) Compute timestep resuspension probability:
                 p_res = resuspension_probability(tau_b, tau_cr, dt)
          6) Perform a Monte Carlo resuspension draw.
          7) For resuspended elements:
                 specie <- corresponding particle species
                 z      <- Zmin + resuspension_depth
                 moving <- 1
                 critstress_factor <- 1.0
          8) Optionally add Gaussian resuspension-depth uncertainty and clip to:
                 -local_depth <= z <= 0

        Additional rules
          - Buried sediment remains immobile.
          - Elements are clipped so they cannot end above the sea surface.
          - f_OC is preserved across deposition and resuspension.
          - Carrier diameter is updated once at the end using initial -> final species.

          - copy only specie0, because it is needed after in-place updates
          - use z0 as a read-only start-of-step view
          - do not create full-size specie_new, z_new, moving_new, or crit_new arrays
          - deposition() and resuspension() return compact updates only for hit elements
          - apply updates directly to self.elements at the end
        """
        # Reset first, before early returns, so disabled/no-hit timesteps
        # do not keep diagnostic values from the previous timestep.
        self._reset_bed_interaction_variables()

        do_dep = self.get_config('chemical:sediment:enable_deposition')
        do_res = self.get_config('chemical:sediment:enable_resuspension')

        if not (do_dep or do_res):
            return

        has_rev = hasattr(self, 'num_prev') and hasattr(self, 'num_srev')
        has_slow = hasattr(self, 'num_psrev') and hasattr(self, 'num_ssrev')
        has_irrev = hasattr(self, 'num_pirrev') and hasattr(self, 'num_sirrev')

        if not (has_rev or has_slow or has_irrev):
            return

        self._remove_unavailable_direct_stress_for_exchange(do_dep, do_res)
        if self.num_elements_active() == 0:
            return
        dt = float(self.time_step.total_seconds())
        # Start-of-step snapshot.
        #
        # specie0 must be copied because self.elements.specie will be updated
        # in place below, while specie0 is still needed for diameter updates.
        specie0 = np.asarray(self.elements.specie, dtype=np.int32).copy()

        # z0 is only read before any in-place z update is applied, so a view is enough.
        # If future code modifies self.elements.z inside deposition/resuspension,
        # change this to .copy().
        z0 = np.asarray(self.elements.z)

        # Directional eligibility depends on the computed stress magnitudes.
        # Defer removal until both compact updates have consumed the snapshot.
        directional = (not self._legacy_sediment_exchange() and
                       self.get_config('chemical:sediment:shear_stress_combination') == 'SOULSBY_CLARKE' and
                       (self.get_config('chemical:sediment:include_wave_stress') or
                        self.get_config('chemical:sediment:include_other_stress')))
        rejected = np.zeros(specie0.size, dtype=bool) if directional else None
        kwargs = {'rejected': rejected} if directional else {}
        # Compute compact updates from the same start-of-step snapshot.
        dep_update = self.deposition(
            specie0=specie0,
            z0=z0,
            dt=dt,
            **kwargs,
        )
        res_update = self.resuspension(
            specie0=specie0,
            z0=z0,
            dt=dt,
            **kwargs,
        )
        updates = [u for u in (dep_update, res_update) if u[0].size > 0]

        # Buried sediment remains immobile.
        # This updates only buried indices rather than making a full moving_new copy.
        if hasattr(self, 'num_sburied'):
            idx_buried = np.flatnonzero(specie0 == self.num_sburied)
            if idx_buried.size:
                self.elements.moving[idx_buried] = 0

        if not updates:
            if rejected is not None and np.any(rejected):
                self._deactivate_particle_local(rejected, reason='missing_data')
            return

        idx_all = np.concatenate([u[0] for u in updates])
        specie_all = np.concatenate([u[1] for u in updates])
        z_all = np.concatenate([u[2] for u in updates])
        moving_all = np.concatenate([u[3] for u in updates])
        crit_all = np.concatenate([u[4] for u in updates])

        # Global surface clip
        z_all = np.minimum(z_all, 0.0)

        old_species_all = specie0[idx_all]
        new_species_all = specie_all

        self.elements.specie[idx_all] = specie_all
        self.elements.z[idx_all] = z_all
        self.elements.moving[idx_all] = moving_all
        self.elements.critstress_factor[idx_all] = crit_all
        self.update_chemical_diameter(
            changed_idx=idx_all,
            old_species=old_species_all,
            new_species=new_species_all,
        )
        if rejected is not None and np.any(rejected):
            self._deactivate_particle_local(rejected, reason='missing_data')

    ###########################################################################
    # Helpers for optional instantaneous degradation diagnostics
    ###########################################################################

    def _save_degradation_diagnostics(self):
        """Return True when an instantaneous degradation schema is allocated."""
        if not bool(self.get_config(
                'chemical:transformations:save_degradation_diagnostics')):
            return False
        return any(
            hasattr(self.elements, name)
            for name in Chemical.DEGRADATION_DIAGNOSTIC_DEFINITIONS
        )

    def _reset_degradation_diagnostics(self):
        """Reset allocated instantaneous degradation diagnostics to NaN."""
        if not self._save_degradation_diagnostics():
            return
        for name in Chemical.DEGRADATION_DIAGNOSTIC_DEFINITIONS:
            if hasattr(self.elements, name):
                getattr(self.elements, name).fill(np.nan)

    def _store_degradation_diagnostics(self, idx, diagnostics):
        """Store compact degradation diagnostics at global element indices."""
        if not self._save_degradation_diagnostics():
            return

        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            return

        for name, values in diagnostics.items():
            if name not in Chemical.DEGRADATION_DIAGNOSTIC_DEFINITIONS:
                raise RuntimeError(
                    f'Unknown instantaneous degradation diagnostic {name!r}.'
                )
            if not hasattr(self.elements, name):
                raise RuntimeError(
                    'Instantaneous degradation diagnostic schema mismatch: '
                    f'calculation produced {name!r}, but that variable is not allocated.'
                )

            values = np.asarray(values, dtype=float)
            if values.ndim == 0:
                values = np.full(idx.size, float(values), dtype=float)
            else:
                values = values.ravel()
                if values.size != idx.size:
                    raise ValueError(
                        f'Degradation diagnostic {name!r} has {values.size} '
                        f'value(s) for {idx.size} element index/indices.'
                    )
            getattr(self.elements, name)[idx] = values

    ###########################################################################
    # Helpers for optional sediment-oxygen diagnostics
    ###########################################################################

    def _save_sediment_oxygen_diagnostics(self):
        """Return True when the selected O2 diagnostic schema is allocated."""
        return (
            bool(self.get_config('chemical:sediment:save_oxygen_diagnostics'))
            and hasattr(self.elements, 'sed_o2_used')
        )

    def _reset_sediment_oxygen_diagnostics(self):
        """Reset allocated sediment-O2 diagnostics to NaN for this timestep."""
        if not self._save_sediment_oxygen_diagnostics():
            return
        for name in Chemical.SEDIMENT_OXYGEN_DIAGNOSTIC_DEFINITIONS:
            if hasattr(self.elements, name):
                getattr(self.elements, name).fill(np.nan)

    def _store_sediment_oxygen_diagnostics(self, idx, diagnostics):
        """Store one compact diagnostic dictionary at global element indices."""
        if not self._save_sediment_oxygen_diagnostics():
            return

        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            return

        for name, values in diagnostics.items():
            if not hasattr(self.elements, name):
                raise RuntimeError(
                    'Sediment-oxygen diagnostic schema mismatch: calculation '
                    f'produced {name!r}, but that variable is not allocated.'
                )

            values = np.asarray(values, dtype=float)
            if values.ndim == 0:
                values = np.full(idx.size, float(values), dtype=float)
            else:
                values = values.ravel()
                if values.size != idx.size:
                    raise ValueError(
                        f'Sediment-oxygen diagnostic {name!r} has {values.size} '
                        f'value(s) for {idx.size} element index/indices.'
                    )

            getattr(self.elements, name)[idx] = values

    ###########################################################################
    # Reduced-order sediment oxygen helpers
    ###########################################################################

    def _sediment_oxygen_map_or_config(self, env_name, config_name, idx, *,
                                       ge=None, gt=None, le=None, lt=None,
                                       zero_atol=None):
        """
        Return a local sediment-O2 input using the model-wide map -> config rule.

        A mapped value is used only when the variable is genuinely supplied by
        a reader and the local value is finite and satisfies the requested
        bounds. Missing/invalid mapped values are replaced element-by-element by
        the configured fallback.

        This helper intentionally uses _optional_env_array(), so OpenDrift
        environment fallbacks are not mistaken for genuine mapped inputs.
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            return np.empty(0, dtype=float)

        fallback = self._validate_scalar_param(
            config_name,
            self.get_config(config_name),
            ge=ge, gt=gt, le=le, lt=lt,
        )
        out = np.full(idx.size, fallback, dtype=float)

        mapped = self._optional_env_array(env_name, idx=idx)
        if mapped is None:
            return out

        mapped = np.asarray(mapped, dtype=float)
        if zero_atol is not None:
            # Only reader-derived values are zero-canonicalized here. The
            # configured fallback above keeps its exact user-specified value.
            mapped = self._canonicalize_numerical_zero(
                mapped, atol=zero_atol)
        valid = np.isfinite(mapped)
        if ge is not None:
            valid &= mapped >= ge
        if gt is not None:
            valid &= mapped > gt
        if le is not None:
            valid &= mapped <= le
        if lt is not None:
            valid &= mapped < lt

        out[valid] = mapped[valid]

        if np.any(~valid):
            logger.debug(
                "%s: replaced %d invalid mapped value(s) with %s",
                env_name, int(np.count_nonzero(~valid)), config_name,
            )
        return out

    # Sediment oxygen boundary C_bottom [mmol O2/m3 water], unlike bulk water kinetics in g O2/m3.
    def _bottom_water_oxygen_for_sediment(self, idx):
        """
        Return bottom-water dissolved O2 for sediment calculations [mmol/m3].

        Values must be finite and non-negative.
        Conversion to g/m3 for the biodegradation O2-rate calculation is deliberately left to the degradation coupling.
        """
        oxygen = self._sediment_bottom_water_array(
            'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water',
            225.0, idx=idx,)
        oxygen = self._canonicalize_numerical_zero(
            oxygen, atol=self._SED_O2_CONC_ZERO_ATOL_MMOL_M3)
        return self._validate_array_param(
            "bottom_water_oxygen", oxygen, ge=0.0)

    def _local_active_sediment_layer_thickness(self, idx):
        """
        Return active sediment-layer thickness H_a [m].

        Priority:
          1) reader-supplied active_sediment_layer_thickness when finite >= 0
          2) chemical:sediment:mixing_depth

        H_a = 0 is allowed. In the averaging helpers it is interpreted as the
        surface-limit case, so the returned active-layer concentration equals
        the sediment-surface concentration.
        """
        return self._sediment_oxygen_map_or_config(
            'active_sediment_layer_thickness',
            'chemical:sediment:mixing_depth',
            idx,
            ge=0.0,
            zero_atol=self._SED_LENGTH_ZERO_ATOL_M,
        )

    def _local_sediment_oxygen_porosity(self, idx):
        """
        Return sediment porosity phi [-].

        Priority:
          1) reader-supplied sea_floor_porosity, requiring 0 < phi <= 1
          2) chemical:sediment:porosity
        """
        return self._sediment_oxygen_map_or_config(
            'sea_floor_porosity',
            'chemical:sediment:porosity',
            idx,
            gt=0.0,
            le=1.0,
        )

    def _local_sediment_permeability(self, idx):
        """Return sediment permeability [m2] for dispersion mode.

        Valid mapped values are preferred. Invalid or missing mapped values use
        chemical:sediment:oxygen_permeability when that fallback is positive.
        A negative configured value is an explicit no-fallback sentinel.
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            return np.empty(0, dtype=float)

        fallback = float(self.get_config('chemical:sediment:oxygen_permeability'))
        fallback_ok = np.isfinite(fallback) and fallback > 0.0
        mapped = self._optional_env_array('sea_floor_permeability', idx=idx)
        if mapped is None:
            if not fallback_ok:
                raise ValueError(
                    'PERMEABILITY_DISPERSION requires positive '
                    'chemical:sediment:oxygen_permeability or a valid '
                    'sea_floor_permeability reader field.'
                )
            return np.full(idx.size, fallback, dtype=float)

        mapped = np.asarray(mapped, dtype=float)
        valid = np.isfinite(mapped) & (mapped > 0.0)
        if np.all(valid):
            return mapped.copy()
        if not fallback_ok:
            raise ValueError(
                'sea_floor_permeability contains invalid values and '
                'chemical:sediment:oxygen_permeability is not a positive fallback.'
            )
        out = mapped.copy()
        out[~valid] = fallback
        return out

    def _remove_unavailable_sediment_oxygen_inputs(self, idx):
        """Reject only active sediment rows lacking a usable oxygen-model input.

        Called before degradation uses particle indices. Keep numerical solvers
        strict and leave buried and dry sediment outside this qualification.
        Return the survivor mask in the original active-element order.
        """
        n = self.num_elements_active()
        idx = np.asarray(idx, dtype=np.int64).ravel()
        bad = np.zeros(n, dtype=bool)
        if not idx.size:
            return ~bad
        # These two configuration fallbacks can explicitly be disabled.
        for enabled, name in (
                (self._oxygen_permeability_dispersion_active(), 'sea_floor_permeability'),
                (self._oxygen_bioirrigation_active(), 'sediment_bioirrigation_alpha0')):
            if not enabled:
                continue
            policy = self.ENVIRONMENT_INPUT_POLICIES[name]
            fallback = float(self.get_config(policy['config_key']))
            positive = policy['domain'] == 'GT_ZERO'
            if np.isfinite(fallback) and (fallback > 0 if positive else fallback >= 0):
                continue
            mapped = self._optional_env_array(name, idx=idx)
            if mapped is None:
                raise ValueError(f'{name} requires a supplied map when its fallback is disabled')
            if mapped.shape != idx.shape:
                raise RuntimeError(f'{name} sediment oxygen inputs misaligned')
            _, _, valid, _ = self._data_quality_masks(name, mapped)
            bad[idx[~valid]] = True
            if np.any(~valid):
                logger.warning('%s: no valid local sediment oxygen input for %d element(s)',
                               name, np.count_nonzero(~valid))
                self._data_quality_note_virtual(
                    name, 'hard_missing', np.count_nonzero(~valid), idx=idx[~valid])

        # Only prescribed flux in ZERO_ORDER_DBL has this capacity constraint.
        # The volumetric-demand models solve for a physically feasible flux.
        idx = idx[~bad[idx]]
        if (idx.size and self.get_config('chemical:sediment:oxygen_model') == 'ZERO_ORDER_DBL'
                and self.get_config('chemical:sediment:oxygen_demand_mode') == 'BENTHIC_FLUX'):
            oxygen = self._bottom_water_oxygen_for_sediment(idx)
            D0 = self._validate_scalar_param(
                'chemical:sediment:oxygen_molecular_diffusivity',
                self.get_config('chemical:sediment:oxygen_molecular_diffusivity'), gt=0.)
            dbl = self._sediment_oxygen_map_or_config(
                'diffusive_boundary_layer_thickness',
                'chemical:sediment:oxygen_dbl_thickness', idx, gt=0.)
            flux = self._sediment_oxygen_map_or_config(
                'benthic_oxygen_flux', 'chemical:sediment:benthic_oxygen_flux',
                idx, ge=0., zero_atol=self._SED_O2_FLUX_ZERO_ATOL_MMOL_M2_S)
            if any(a.shape != idx.shape for a in (oxygen, dbl, flux)):
                raise RuntimeError('Sediment oxygen DBL inputs misaligned')
            capacity = (D0 / dbl) * oxygen
            impossible = flux > capacity + 1.e-12 * np.maximum(1., capacity)
            if np.any(impossible):
                # Do not disguise an inconsistent constant-only configuration
                # as missing environmental data. At least one input actually
                # used by each rejected row must have physical reader provenance.
                reader = np.zeros(idx.size, dtype=bool)
                for name, used, cache_name in (
                        ('mole_concentration_of_dissolved_molecular_oxygen_in_sea_water',
                         oxygen, '_sediment_bottom_water'),
                        ('diffusive_boundary_layer_thickness', dbl, '_seabed_environment'),
                        ('benthic_oxygen_flux', flux, '_seabed_environment')):
                    if not self._has_reader_variable(name):
                        continue
                    cache = getattr(self, cache_name + '_provenance', {})
                    if name in cache:
                        codes = np.asarray(cache[name])
                        if codes.shape != (n,):
                            raise RuntimeError(f'{name} sediment oxygen provenance misaligned')
                        codes = codes[idx]
                    else:
                        codes = self._environment_provenance_array(name, idx=idx)
                    if codes is None or codes.shape != idx.shape:
                        raise RuntimeError(f'{name} sediment oxygen provenance unavailable')
                    if cache_name == '_sediment_bottom_water':
                        supplied = oxygen
                    else:
                        supplied = self._data_quality_normalize_values(
                            name, self._optional_env_array(name, idx=idx))
                    if supplied.shape != idx.shape:
                        raise RuntimeError(f'{name} sediment oxygen inputs misaligned')
                    reader |= (codes == self.env.PROVENANCE_READER) & (supplied == used)
                if np.any(impossible & ~reader):
                    raise ValueError('Benthic oxygen flux exceeds DBL transport capacity '
                                     'without a local reader-derived input.')
                bad[idx[impossible]] = True
                logger.warning('Local benthic oxygen flux exceeds DBL transport capacity '
                               'for %d sediment element(s)', np.count_nonzero(impossible))
                self._data_quality_note_virtual(
                    'sediment_oxygen_dbl_capacity', 'unresolved',
                    np.count_nonzero(impossible), idx=idx[impossible])
        if np.any(bad):
            return self._deactivate_particle_local(bad, reason='missing_data')
        return ~bad

    # Boudreau porosity correction is dimensionless; both diffusivities are m2/s.
    def _local_sediment_oxygen_transport(self, idx, porosity=None):
        """Return molecular/effective sediment O2 transport coefficients.

        MOLECULAR returns the Boudreau-corrected or mapped molecular sediment
        diffusivity. PERMEABILITY_DISPERSION applies the RADIv2/McGinnis-type
        apparent-diffusivity relation above the configured permeability threshold:

            D_eff = D_s * exp(alpha_SI * kappa * u_star)

        where u_star is in m/s and alpha_SI is in s/m. The default alpha_SI=1000
        corresponds to alpha=1 when u_star is expressed in mm/s.
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            empty = np.empty(0, dtype=float)
            return {
                'effective': empty,
                'molecular': empty,
                'permeability': empty,
                'dispersion_factor': empty,
                'ustar': empty,
            }

        if porosity is None:
            porosity = self._local_sediment_oxygen_porosity(idx)
        porosity = self._validate_array_param(
            'sediment_oxygen_porosity', porosity, gt=0.0, le=1.0
        )

        D0 = self._validate_scalar_param(
            'chemical:sediment:oxygen_molecular_diffusivity',
            self.get_config('chemical:sediment:oxygen_molecular_diffusivity'),
            gt=0.0,
        )
        theta2 = 1.0 - np.log(porosity * porosity)
        derived = D0 / theta2

        mapped = self._optional_env_array('sediment_oxygen_diffusivity', idx=idx)
        molecular = derived.copy()
        if mapped is not None:
            mapped = np.asarray(mapped, dtype=float)
            valid = np.isfinite(mapped) & (mapped > 0.0)
            molecular[valid] = mapped[valid]
            if np.any(~valid):
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        'sediment_oxygen_diffusivity: replaced %d invalid mapped '
                        'value(s) with Boudreau-derived D_s',
                        int(np.count_nonzero(~valid)),
                    )

        mode = self.get_config('chemical:sediment:oxygen_porewater_transport')
        if mode == 'MOLECULAR':
            return {
                'effective': molecular,
                'molecular': molecular,
                'permeability': np.full(idx.size, np.nan, dtype=float),
                'dispersion_factor': np.ones(idx.size, dtype=float),
                'ustar': np.full(idx.size, np.nan, dtype=float),
            }
        if mode != 'PERMEABILITY_DISPERSION':
            raise ValueError(
                'Unknown chemical:sediment:oxygen_porewater_transport: '
                f'{mode!r}'
            )

        permeability = self._local_sediment_permeability(idx)
        threshold = self._validate_scalar_param(
            'chemical:sediment:oxygen_permeability_threshold',
            self.get_config('chemical:sediment:oxygen_permeability_threshold'),
            gt=0.0,
        )
        alpha_si = self._validate_scalar_param(
            'chemical:sediment:oxygen_dispersion_alpha',
            self.get_config('chemical:sediment:oxygen_dispersion_alpha'),
            ge=0.0,
        )

        # The empirical relation is current-shear based. Do not include wave or
        # optional directional other bed stress in u_star for this parameterization.
        stress = self.compute_bottom_shear_stress(idx=idx, current_only=True)
        tau_current = self._validate_array_param(
            'oxygen_dispersion_current_stress', stress['tau_current'], ge=0.0
        )
        rho = self._validate_array_param(
            'oxygen_dispersion_water_density', stress['rho'], gt=0.0
        )
        ustar = np.sqrt(tau_current / rho)

        factor = np.ones(idx.size, dtype=float)
        permeable = permeability > threshold
        if np.any(permeable):
            kappa = 0.40
            # Dispersion alpha has units s/m; alpha*kappa*u_star is dimensionless.
            exponent = alpha_si * kappa * ustar[permeable]
            if np.any(~np.isfinite(exponent)) or np.any(exponent > 700.0):
                raise ValueError('Porewater-dispersion exponent is non-finite or too large.')
            factor[permeable] = np.exp(exponent)

        effective = molecular * factor
        if np.any(~np.isfinite(effective)) or np.any(effective <= 0.0):
            raise ValueError('Calculated effective sediment O2 diffusivity is invalid.')

        return {
            'effective': effective,
            'molecular': molecular,
            'permeability': permeability,
            'dispersion_factor': factor,
            'ustar': ustar,
        }

    def _local_sediment_oxygen_diffusivity(self, idx, porosity=None):
        """Return the final sediment O2 diffusivity used by the selected transport mode."""
        return self._local_sediment_oxygen_transport(
            idx, porosity=porosity
        )['effective']

    # Bioirrigation alpha0 is s^-1; depth-decay scale lambda_i is m.
    def _local_sediment_bioirrigation_inputs(self, idx):
        """Return local RADI-style bioirrigation alpha0 [s-1] and depth scale [m]."""
        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            empty = np.empty(0, dtype=float)
            return empty, empty

        alpha_cfg = float(self.get_config(
            'chemical:sediment:oxygen_bioirrigation_alpha0'
        ))
        alpha_cfg_ok = np.isfinite(alpha_cfg) and alpha_cfg >= 0.0
        mapped_alpha = self._optional_env_array(
            'sediment_bioirrigation_alpha0', idx=idx
        )
        if mapped_alpha is None:
            if not alpha_cfg_ok:
                raise ValueError(
                    'Enabled bioirrigation requires non-negative '
                    'chemical:sediment:oxygen_bioirrigation_alpha0 or a valid '
                    'sediment_bioirrigation_alpha0 reader field.'
                )
            alpha0 = np.full(idx.size, alpha_cfg, dtype=float)
        else:
            mapped_alpha = self._canonicalize_numerical_zero(
                mapped_alpha,
                atol=self._SED_BIOIRRIGATION_RATE_ZERO_ATOL_S_1,
            )
            valid = np.isfinite(mapped_alpha) & (mapped_alpha >= 0.0)
            if np.any(~valid) and not alpha_cfg_ok:
                raise ValueError(
                    'sediment_bioirrigation_alpha0 contains invalid values and '
                    'no non-negative configuration fallback is available.'
                )
            alpha0 = mapped_alpha.copy()
            if np.any(~valid):
                alpha0[~valid] = alpha_cfg

        depth_scale = self._sediment_oxygen_map_or_config(
            'sediment_bioirrigation_depth_scale',
            'chemical:sediment:oxygen_bioirrigation_depth_scale',
            idx,
            gt=0.0,
        )
        return alpha0, depth_scale

    @staticmethod
    def _solve_tridiagonal_batch(lower, diagonal, upper, rhs):
        """Solve independent tridiagonal systems stored row-wise."""
        lower = np.asarray(lower, dtype=float).copy()
        diagonal = np.asarray(diagonal, dtype=float).copy()
        upper = np.asarray(upper, dtype=float).copy()
        rhs = np.asarray(rhs, dtype=float).copy()
        if not (lower.shape == diagonal.shape == upper.shape == rhs.shape):
            raise ValueError('Tridiagonal batch arrays must have identical shapes.')
        n_systems, n_grid = diagonal.shape
        if n_grid < 3:
            raise ValueError('Bioirrigation solver requires at least three grid points.')

        tiny = np.finfo(float).tiny
        for j in range(1, n_grid):
            pivot = diagonal[:, j - 1]
            if np.any(~np.isfinite(pivot)) or np.any(np.abs(pivot) <= tiny):
                raise ValueError('Singular tridiagonal system in bioirrigation solver.')
            factor = lower[:, j] / pivot
            diagonal[:, j] -= factor * upper[:, j - 1]
            rhs[:, j] -= factor * rhs[:, j - 1]

        if np.any(~np.isfinite(diagonal[:, -1])) or np.any(
                np.abs(diagonal[:, -1]) <= tiny):
            raise ValueError('Singular tridiagonal system in bioirrigation solver.')
        out = np.empty_like(rhs)
        out[:, -1] = rhs[:, -1] / diagonal[:, -1]
        for j in range(n_grid - 2, -1, -1):
            out[:, j] = (
                rhs[:, j] - upper[:, j] * out[:, j + 1]
            ) / diagonal[:, j]
        if np.any(~np.isfinite(out)):
            raise ValueError('Bioirrigation solver produced non-finite concentrations.')
        return out

    # Reaction R is per BULK sediment volume [mmol O2/(m3 bulk s)]; phi converts porewater terms to bulk
    # basis.
    @classmethod
    def _solve_bioirrigated_oxygen_profiles(
            cls, C_bottom, H_active, porosity, D_s, alpha0, depth_scale,
            R_upper, half_sat_mmol_m3, *, R_lower=None,
            transition_depth=None, k_bl=None, initial_penetration_depth=None):
        """Solve steady 1-D O2 profiles with non-local bioirrigation exchange.

        The porewater equation is

            D_s d2C/dz2 + alpha(z) (C_bottom - C) - R(z)/phi = 0,

        with alpha(z)=alpha0*exp(-(z/lambda_i)^2). A projected active-set
        treatment enforces C >= 0 for zero-order oxygen demand. The surface is
        Dirichlet when k_bl is None and Robin/DBL otherwise. The bottom boundary
        is no-gradient. A quadratic depth grid resolves steep near-surface
        gradients while retaining the irrigation depth range.
        """
        arrays = np.broadcast_arrays(
            np.asarray(C_bottom, dtype=float),
            np.asarray(H_active, dtype=float),
            np.asarray(porosity, dtype=float),
            np.asarray(D_s, dtype=float),
            np.asarray(alpha0, dtype=float),
            np.asarray(depth_scale, dtype=float),
            np.asarray(R_upper, dtype=float),
        )
        C_bottom, H_active, porosity, D_s, alpha0, depth_scale, R_upper = [
            np.asarray(v, dtype=float).ravel() for v in arrays
        ]
        n = C_bottom.size
        if R_lower is None:
            R_lower = R_upper.copy()
            transition_depth = np.zeros(n, dtype=float)
            two_layer = False
        else:
            R_lower = np.broadcast_to(np.asarray(R_lower, dtype=float), (n,)).copy()
            transition_depth = np.broadcast_to(
                np.asarray(transition_depth, dtype=float), (n,)
            ).copy()
            two_layer = True
        if k_bl is not None:
            k_bl = np.broadcast_to(np.asarray(k_bl, dtype=float), (n,)).copy()

        if np.any(C_bottom < 0.0) or np.any(~np.isfinite(C_bottom)):
            raise ValueError('C_bottom must be finite and >= 0.')
        if np.any(H_active < 0.0) or np.any(~np.isfinite(H_active)):
            raise ValueError('H_active must be finite and >= 0.')
        if np.any((porosity <= 0.0) | (porosity > 1.0) | ~np.isfinite(porosity)):
            raise ValueError('porosity must satisfy 0 < phi <= 1.')
        if np.any((D_s <= 0.0) | ~np.isfinite(D_s)):
            raise ValueError('D_s must be finite and > 0.')
        if np.any((alpha0 < 0.0) | ~np.isfinite(alpha0)):
            raise ValueError('alpha0 must be finite and >= 0.')
        if np.any((depth_scale <= 0.0) | ~np.isfinite(depth_scale)):
            raise ValueError('Bioirrigation depth scale must be finite and > 0.')
        if np.any((R_upper < 0.0) | (R_lower < 0.0)):
            raise ValueError('Zero-order oxygen demand must be >= 0.')
        if two_layer and np.any(transition_depth < 0.0):
            raise ValueError('transition_depth must be >= 0.')
        if k_bl is not None and np.any((k_bl <= 0.0) | ~np.isfinite(k_bl)):
            raise ValueError('k_bl must be finite and > 0.')

        if initial_penetration_depth is not None:
            initial_penetration_depth = np.broadcast_to(
                np.asarray(initial_penetration_depth, dtype=float), (n,)
            )
            if np.any(np.isnan(initial_penetration_depth) | (initial_penetration_depth < 0.0)):
                raise ValueError('Initial oxygen penetration must be nonnegative.')

        K = float(half_sat_mmol_m3)
        if not np.isfinite(K) or K <= 0.0:
            raise ValueError('half_sat_mmol_m3 must be finite and > 0.')

        mean_o2 = np.zeros(n, dtype=float)
        mean_weight = np.zeros(n, dtype=float)
        surface = np.zeros(n, dtype=float)
        penetration = np.zeros(n, dtype=float)
        surface_flux = np.zeros(n, dtype=float)
        irrigation_flux = np.zeros(n, dtype=float)

        # 201 nodes are an implementation choice, not a scientific parameter.
        n_grid = 201
        xi = np.linspace(0.0, 1.0, n_grid) ** 2
        chunk_size = 512

        for start in range(0, n, chunk_size):
            stop = min(start + chunk_size, n)
            sl = slice(start, stop)
            m = stop - start
            Cb = C_bottom[sl]
            H = H_active[sl]
            phi = porosity[sl]
            Ds = D_s[sl]
            a0 = alpha0[sl]
            lam = depth_scale[sl]
            R1 = R_upper[sl]
            R2 = R_lower[sl]
            h1 = transition_depth[sl]
            kb = None if k_bl is None else k_bl[sl]

            # A no-irrigation penetration estimate supplies a conservative
            # numerical domain. Four irrigation depth scales resolve >99.999%
            # of the Gaussian exchange profile.
            if two_layer:
                L_est = h1.copy()
                lower_reactive = R2 > 0.0
                L_est[lower_reactive] += np.sqrt(
                    2.0 * phi[lower_reactive] * Ds[lower_reactive]
                    * Cb[lower_reactive] / R2[lower_reactive]
                )
                upper_only = (~lower_reactive) & (R1 > 0.0)
                if np.any(upper_only):
                    L_est[upper_only] = np.maximum(
                        h1[upper_only],
                        np.sqrt(
                            2.0 * phi[upper_only] * Ds[upper_only]
                            * Cb[upper_only] / R1[upper_only]
                        ),
                    )
            else:
                L_est = np.zeros(m, dtype=float)
                reactive = R1 > 0.0
                if np.any(reactive):
                    L_est[reactive] = np.sqrt(
                        2.0 * phi[reactive] * Ds[reactive]
                        * Cb[reactive] / R1[reactive]
                    )

            domain = np.maximum.reduce([
                np.full(m, 0.02, dtype=float),
                1.25 * H,
                4.0 * lam,
                4.0 * L_est + (h1 if two_layer else 0.0),
            ])
            # For a DBL and positive terminal demand, bound the oxic tail
            # by total available oxygen supply. Beyond tail_start, Gaussian
            # irrigation supplies at most half of the terminal bulk demand.
            if kb is not None:
                reactive = R2 > 0.0
                demand = R2[reactive]
                irrigation = phi[reactive] * a0[reactive] * Cb[reactive]
                tail_start = np.maximum(h1[reactive], lam[reactive] * np.sqrt(
                    np.log(np.maximum(1.0, 2.0 * irrigation / demand))))
                supply = (kb[reactive] * Cb[reactive]
                          + 0.5 * np.sqrt(np.pi) * irrigation * lam[reactive])
                tail_bound = tail_start + 2.0 * supply / demand
                # If the upper layer cannot be crossed by a connected oxic
                # region, the first moment of Gaussian supply bounds its tail.
                separated = R1[reactive] * h1[reactive] > supply
                tail_bound[separated] = np.minimum(
                    tail_bound[separated], tail_start[separated]
                    + lam[reactive][separated] * np.sqrt(
                        irrigation[separated] / demand[separated]))
                # Bound the start of a disconnected component by its maximum
                # irrigation budget, then bound its terminal demand moment.
                if np.any(separated):
                    from math import erfc
                    la = lam[reactive][separated]
                    ir = irrigation[separated]
                    rd = demand[separated]
                    ht = h1[reactive][separated]
                    start_min = np.maximum(0.0, ht - 0.5 * np.sqrt(np.pi)
                                           * ir * la / R1[reactive][separated])
                    x = start_min / la
                    gaussian = np.exp(-x**2)
                    subtract = np.sqrt(np.pi) * x * np.array([erfc(v) for v in x])
                    # Roundoff-safe upper moment: use the unshifted moment
                    # if cancellation makes the shifted expression unreliable.
                    moment = gaussian - subtract
                    moment = np.where(moment > np.sqrt(np.finfo(float).eps) * gaussian,
                                      moment + np.finfo(float).eps * (gaussian + subtract),
                                      gaussian)
                    start_max = np.maximum(ht, la * np.sqrt(np.log(
                        np.maximum(1.0, ir / rd))))
                    bound = start_min + np.sqrt((start_max - start_min)**2
                                                + la**2 * ir / rd * moment)
                domain[reactive] = np.minimum(domain[reactive], np.maximum.reduce([
                    np.full(demand.shape, 0.02), 1.25 * H[reactive],
                    4.0 * lam[reactive], 4.0 * tail_bound,
                ]))
                if np.any(separated):
                    # The moment bound is an upper bound, not a front estimate.
                    # Retain physical domain floors; no extra estimate multiplier.
                    limited = np.flatnonzero(reactive)[separated]
                    domain[limited] = np.minimum(domain[limited], np.maximum.reduce([
                        np.full(bound.shape, 0.02), 1.25 * H[limited],
                        4.0 * lam[limited], bound,
                    ]))
            # Avoid pathological domains from vanishingly small demand while
            # never truncating the represented active layer or irrigation zone.
            domain_cap = np.maximum.reduce([
                np.full(m, 20.0, dtype=float),
                2.0 * H,
                8.0 * lam,
            ])
            domain = np.minimum(domain, domain_cap)
            z = domain[:, None] * xi[None, :]
            h_left = z[:, 1:-1] - z[:, :-2]
            h_right = z[:, 2:] - z[:, 1:-1]

            alpha = a0[:, None] * np.exp(-(
                z / lam[:, None]
            ) ** 2)
            if two_layer:
                # Average the bulk demand over each interior dual cell.
                R = np.where(z < h1[:, None], R1[:, None], R2[:, None])
                left = z[:, 1:-1] - 0.5 * h_left
                fraction = np.clip(
                    (h1[:, None] - left) / (0.5 * (h_left + h_right)),
                    0.0, 1.0,
                )
                R[:, 1:-1] = (R2[:, None]
                                + fraction * (R1 - R2)[:, None])
            else:
                R = np.broadcast_to(R1[:, None], z.shape).copy()

            lower_base = np.zeros((m, n_grid), dtype=float)
            diag_base = np.zeros((m, n_grid), dtype=float)
            upper_base = np.zeros((m, n_grid), dtype=float)
            rhs_base = np.zeros((m, n_grid), dtype=float)

            aa = 2.0 * Ds[:, None] / (
                h_left * (h_left + h_right)
            )
            cc = 2.0 * Ds[:, None] / (
                h_right * (h_left + h_right)
            )
            lower_base[:, 1:-1] = aa
            upper_base[:, 1:-1] = cc
            diag_base[:, 1:-1] = -aa - cc - alpha[:, 1:-1]
            rhs_base[:, 1:-1] = (
                R[:, 1:-1] / phi[:, None]
                - alpha[:, 1:-1] * Cb[:, None]
            )

            if kb is None:
                diag_base[:, 0] = 1.0
                rhs_base[:, 0] = Cb
            else:
                h0 = z[:, 1] - z[:, 0]
                conductance = phi * Ds / h0
                diag_base[:, 0] = conductance + kb
                upper_base[:, 0] = -conductance
                rhs_base[:, 0] = kb * Cb

            lower_base[:, -1] = -1.0
            diag_base[:, -1] = 1.0
            rhs_base[:, -1] = 0.0

            # The analytical no-irrigation front is only a starting guess.
            # Local irrigation can support separate oxic regions at depth.
            initial_depth = (L_est if initial_penetration_depth is None
                             else initial_penetration_depth[sl])
            reaction_active = (
                (z[:, 1:-1] <= initial_depth[:, None])
                | (alpha[:, 1:-1] * Cb[:, None] > R[:, 1:-1] / phi[:, None])
            )
            concentration = np.zeros((m, n_grid), dtype=float)
            # With no reaction anywhere and a prescribed/positive Robin
            # surface supply, the unique steady solution is constant Cb.
            no_demand = (R2 == 0.0) & ((R1 == 0.0) | (h1 == 0.0))
            concentration[no_demand] = Cb[no_demand, None]
            reaction_active[no_demand] = True
            pending = np.flatnonzero(~no_demand)
            for _ in range(2 * n_grid):
                if pending.size == 0:
                    break
                lower = lower_base[pending]
                diag = diag_base[pending]
                upper = upper_base[pending]
                rhs = rhs_base[pending]
                active = reaction_active[pending]

                inactive = ~active
                if np.any(inactive):
                    rows, cols0 = np.nonzero(inactive)
                    cols = cols0 + 1
                    lower[rows, cols] = 0.0
                    diag[rows, cols] = 1.0
                    upper[rows, cols] = 0.0
                    rhs[rows, cols] = 0.0

                current = cls._solve_tridiagonal_batch(lower, diag, upper, rhs)
                scale = np.maximum(Cb[pending, None], 1.0)
                negative = active & (current[:, 1:-1] < -1.0e-11 * scale)
                new_active = active.copy()
                new_active[negative] = False
                current = np.maximum(current, 0.0)

                # Reactivate anoxic nodes wherever oxygen supply exceeds demand.
                inactive_now = ~new_active
                if np.any(inactive_now):
                    supply = (
                        aa[pending] * current[:, :-2]
                        + cc[pending] * current[:, 2:]
                        + alpha[pending, 1:-1] * Cb[pending, None]
                    )
                    demand = R[pending, 1:-1] / phi[pending, None]
                    reactivate = inactive_now & (
                        supply > demand + 1.0e-12 * np.maximum(1.0, demand)
                    )
                    new_active[reactivate] = True

                concentration[pending] = current
                reaction_active[pending] = new_active
                pending = pending[np.any(new_active != active, axis=1)]
                if pending.size == 0:
                    break
            else:
                raise RuntimeError(
                    'Bioirrigation oxygen active-set solver did not converge.'
                )

            upper_bound = Cb[:, None] * (1.0 + 1.0e-7) + 1.0e-12
            if np.any(concentration > upper_bound):
                raise ValueError(
                    'Bioirrigation solver produced O2 above bottom-water concentration.'
                )
            concentration = np.minimum(concentration, Cb[:, None])

            for local in range(m):
                zr = z[local]
                cr = concentration[local]
                h = H[local]
                if no_demand[local] or h == 0.0:
                    mean_o2[start + local] = cr[0]
                    mean_weight[start + local] = cr[0] / (K + cr[0])
                else:
                    j = int(np.searchsorted(zr, h, side='right'))
                    j = min(max(j, 1), n_grid - 1)
                    z_use = np.concatenate((zr[:j], [h]))
                    c_h = np.interp(h, zr[j - 1:j + 1], cr[j - 1:j + 1])
                    c_use = np.concatenate((cr[:j], [c_h]))
                    dz_use = np.diff(z_use)
                    mean_o2[start + local] = np.sum(
                        0.5 * (c_use[:-1] + c_use[1:]) * dz_use
                    ) / h
                    w_use = c_use / (K + c_use)
                    mean_weight[start + local] = np.sum(
                        0.5 * (w_use[:-1] + w_use[1:]) * dz_use
                    ) / h

                tol = max(1.0e-10, 1.0e-8 * Cb[local])
                positive = np.flatnonzero(cr > tol)
                if positive.size == 0:
                    penetration[start + local] = 0.0
                elif positive[-1] == n_grid - 1:
                    penetration[start + local] = np.inf
                else:
                    penetration[start + local] = zr[positive[-1] + 1]

            surface[sl] = concentration[:, 0]
            if kb is None:
                h0 = z[:, 1] - z[:, 0]
                surface_flux[sl] = np.maximum(
                    phi * Ds * (concentration[:, 0] - concentration[:, 1]) / h0,
                    0.0,
                )
            else:
                surface_flux[sl] = np.maximum(
                    kb * (Cb - concentration[:, 0]), 0.0
                )

            irrigation_source = (
                phi[:, None] * alpha * (Cb[:, None] - concentration)
            )
            dz_grid = np.diff(z, axis=1)
            irrigation_flux[sl] = np.maximum(
                np.sum(
                    0.5 * (
                        irrigation_source[:, :-1] + irrigation_source[:, 1:]
                    ) * dz_grid,
                    axis=1,
                ),
                0.0,
            )

        return {
            'mean_oxygen': np.clip(mean_o2, 0.0, C_bottom),
            'mean_biodegradation_weight': np.clip(mean_weight, 0.0, 1.0),
            'surface': np.clip(surface, 0.0, C_bottom),
            'penetration_depth': penetration,
            'surface_flux': surface_flux,
            'bioirrigation_flux': irrigation_flux,
            'total_oxygen_uptake': surface_flux + irrigation_flux,
        }

    # Depth integration [mmol/m3]*[m] divided by H[m] preserves mmol/m3.
    @staticmethod
    def _mean_parabolic_sediment_oxygen(C_surface, H_active, L_oxygen):
        """
        Depth-average a zero-order parabolic O2 profile over the active layer.

        Assumed profile:
            C(z) = C_surface * (1 - z/L)^2,       0 <= z <= L
            C(z) = 0,                             z > L

        ChemicalDrift does not track an element's depth inside the active
        sediment layer. The concentration assigned to an active sediment
        element is therefore the layer mean:

            C_active = (1/H) * integral_0^H C(z) dz
        which gives:

            H <= L: C_active = C_surface * [1 - H/L + H^2/(3 L^2)]
            H >  L: C_active = C_surface * L/(3 H)

        The parabolic zero-order diffusion-reaction profile is consistent with
        classical steady sediment O2 models (e.g. Bouldin, 1968) and with the
        uniform-reactivity interpretation discussed by Cai & Sayles (1996).

        Sources:
          Bouldin, D.R. (1968), Journal of Ecology 56, 77-87.
          DOI: 10.2307/2258068
          Cai, W.-J. & Sayles, F.L. (1996), Marine Chemistry 52, 123-131.
          DOI: 10.1016/0304-4203(95)00081-X
        """
        C_surface, H_active, L_oxygen = np.broadcast_arrays(
            np.asarray(C_surface, dtype=float),
            np.asarray(H_active, dtype=float),
            np.asarray(L_oxygen, dtype=float),
        )

        if not np.all(np.isfinite(C_surface)):
            raise ValueError("C_surface contains non-finite values")
        if not np.all(np.isfinite(H_active)):
            raise ValueError("H_active contains non-finite values")
        if np.any(C_surface < 0.0):
            raise ValueError("C_surface must be >= 0")
        if np.any(H_active < 0.0):
            raise ValueError("H_active must be >= 0")
        if np.any(np.isnan(L_oxygen)) or np.any(L_oxygen < 0.0):
            raise ValueError("L_oxygen must be >= 0 or +inf")

        out = np.zeros_like(C_surface, dtype=float)

        # No O2 at the sediment surface, or zero penetration depth -> zero mean.
        usable = (C_surface > 0.0) & (L_oxygen > 0.0)
        if not np.any(usable):
            return out

        # H -> 0 is the sediment-surface limit.
        surface_limit = usable & (H_active == 0.0)
        out[surface_limit] = C_surface[surface_limit]

        finite_layer = usable & (H_active > 0.0)

        within_oxic = finite_layer & (H_active <= L_oxygen)
        if np.any(within_oxic):
            x = H_active[within_oxic] / L_oxygen[within_oxic]
            out[within_oxic] = C_surface[within_oxic] * (
                1.0 - x + x*x / 3.0
            )

        extends_below_oxic = finite_layer & (H_active > L_oxygen)
        if np.any(extends_below_oxic):
            out[extends_below_oxic] = (
                C_surface[extends_below_oxic]
                * L_oxygen[extends_below_oxic]
                / (3.0 * H_active[extends_below_oxic])
            )

        # Protect against tiny floating-point excursions outside physical bounds.
        return np.clip(out, 0.0, C_surface)

    # Monod O2 weight is dimensionless; C and K_half must share mmol O2/m3 units.
    @staticmethod
    def _mean_parabolic_sediment_monod_weight(
            C_surface, H_active, L_oxygen, half_sat_mmol_m3):
        """Return the exact active-layer mean of C/(K+C) for a parabolic O2 profile.

        The oxygen profile is the same zero-order profile used by
        _mean_parabolic_sediment_oxygen(). Oxygen below L is zero. The exact
        integral avoids applying the nonlinear Monod function to the mean O2
        concentration.
        """
        C_surface, H_active, L_oxygen, K = np.broadcast_arrays(
            np.asarray(C_surface, dtype=float),
            np.asarray(H_active, dtype=float),
            np.asarray(L_oxygen, dtype=float),
            np.asarray(half_sat_mmol_m3, dtype=float),
        )
        if np.any(~np.isfinite(C_surface)) or np.any(C_surface < 0.0):
            raise ValueError('C_surface must be finite and >= 0')
        if np.any(~np.isfinite(H_active)) or np.any(H_active < 0.0):
            raise ValueError('H_active must be finite and >= 0')
        if np.any(np.isnan(L_oxygen)) or np.any(L_oxygen < 0.0):
            raise ValueError('L_oxygen must be >= 0 or +inf')
        if np.any(~np.isfinite(K)) or np.any(K <= 0.0):
            raise ValueError('half_sat_mmol_m3 must be finite and > 0')

        # Normalize the profile on the oxic part of the active layer.
        # For C/K above maxfloat, the normalized oxic mean differs from
        # unity by at most pi/(2*sqrt(maxfloat)) (< 1.2e-154).
        # Replacing a zero thickness denominator by the smallest positive
        # float preserves the exact H=0 and L=0 limits after clipping.
        with np.errstate(over='ignore', under='ignore'):
            info = np.finfo(float)
            a = np.minimum(C_surface / K, info.max)
            tiny = info.smallest_subnormal
            fraction = np.minimum(1., L_oxygen / np.maximum(H_active, tiny))
            full = np.all(H_active >= L_oxygen)
            if full:
                w = a
            else:
                r = np.minimum(1., H_active / np.maximum(L_oxygen, tiny))
                u = a * (1.0 - r)
                g = 1.0 + u
                w = a * (r / g)**2
        if np.max(w, initial=0.) <= 1.e-3:
            d = w * (1.0/3.0 + w * (-1.0/5.0 + w * (1.0/7.0 + w * (-1.0/9.0 + w * (1.0/11.0 - w/13.0)))))
        elif np.min(w, initial=np.inf) > 1.e-3:
            q = np.sqrt(w)
            d = 1.0 - np.arctan(q) / q
        else:
            small = w <= 1.e-3
            q = np.sqrt(np.maximum(w, 1.e-3))
            direct = 1.0 - np.arctan(q) / q
            w = np.minimum(w, 1.e-3)
            d = np.where(small, w * (1.0/3.0 + w * (-1.0/5.0 + w * (1.0/7.0 + w * (-1.0/9.0 + w * (1.0/11.0 - w/13.0))))), direct)
        return np.clip(fraction * (d if full else (u + d) / g), 0.0, 1.0)

    # Zero-order penetration L[m] and oxygen uptake F[mmol O2/(m2 s)].
    @staticmethod
    def _zero_order_dbl_surface_depth(C_bottom, porosity, D_s, R_oxygen, k_bl):
        """
        Solve the single-layer zero-order diffusion-reaction model with a DBL.

        Sediment equations:
            C_s = R * L^2 / (2 phi D_s)
            F   = R * L = sqrt(2 phi D_s R C_s)

        DBL transfer equation:
            F = k_bl * (C_bottom - C_s)
            k_bl = D_0 / delta_DBL

        Solving analytically for y = sqrt(C_s):
            B = sqrt(2 phi D_s R)
            y = 2 k_bl C_bottom /
                [sqrt(B^2 + 4 k_bl^2 C_bottom) + B]

        and then:
            C_s = y^2
            L   = sqrt(2 phi D_s C_s / R)

        R = 0 is treated as no sediment O2 consumption:
            C_s = C_bottom, L = +inf, F = 0.

        DBL transport basis:
          Jorgensen & Revsbech (1985), Limnology and Oceanography 30,
          111-122. DOI: 10.4319/lo.1985.30.1.0111
        """
        C_bottom, porosity, D_s, R_oxygen, k_bl = np.broadcast_arrays(
            np.asarray(C_bottom, dtype=float),
            np.asarray(porosity, dtype=float),
            np.asarray(D_s, dtype=float),
            np.asarray(R_oxygen, dtype=float),
            np.asarray(k_bl, dtype=float),
        )

        if np.any(~np.isfinite(C_bottom)) or np.any(C_bottom < 0.0):
            raise ValueError("C_bottom must be finite and >= 0")
        if np.any(~np.isfinite(porosity)) or np.any(porosity <= 0.0) or np.any(porosity > 1.0):
            raise ValueError("porosity must be finite with 0 < porosity <= 1")
        if np.any(~np.isfinite(D_s)) or np.any(D_s <= 0.0):
            raise ValueError("D_s must be finite and > 0")
        if np.any(~np.isfinite(R_oxygen)) or np.any(R_oxygen < 0.0):
            raise ValueError("R_oxygen must be finite and >= 0")
        if np.any(~np.isfinite(k_bl)) or np.any(k_bl <= 0.0):
            raise ValueError("k_bl must be finite and > 0")

        C_surface = np.zeros_like(C_bottom, dtype=float)
        L_oxygen = np.zeros_like(C_bottom, dtype=float)
        oxygen_flux = np.zeros_like(C_bottom, dtype=float)

        no_consumption = (R_oxygen == 0.0)
        C_surface[no_consumption] = C_bottom[no_consumption]
        L_oxygen[no_consumption & (C_bottom > 0.0)] = np.inf
        L_oxygen[no_consumption & (C_bottom == 0.0)] = 0.0

        reacting = (R_oxygen > 0.0) & (C_bottom > 0.0)
        if np.any(reacting):
            B = np.sqrt(
                2.0 * porosity[reacting] * D_s[reacting] * R_oxygen[reacting]
            )
            kb = k_bl[reacting]
            Cb = C_bottom[reacting]

            sqrt_C_surface = (
                2.0 * kb * Cb
                / (np.sqrt(B*B + 4.0*kb*kb*Cb) + B)
            )
            Cs = sqrt_C_surface * sqrt_C_surface
            L = np.sqrt(
                2.0 * porosity[reacting] * D_s[reacting] * Cs
                / R_oxygen[reacting]
            )

            C_surface[reacting] = Cs
            L_oxygen[reacting] = L
            oxygen_flux[reacting] = R_oxygen[reacting] * L

        return C_surface, L_oxygen, oxygen_flux

    def _sediment_oxygen_fixed_fraction(self, idx, return_diagnostics=False):
        """FIXED_FRACTION: C_active = f_active * C_bottom."""
        C_bottom = self._bottom_water_oxygen_for_sediment(idx)
        fraction = self._validate_scalar_param(
            "chemical:sediment:oxygen_active_fraction",
            self.get_config('chemical:sediment:oxygen_active_fraction'),
            ge=0.0,
            le=1.0,
        )
        oxygen = fraction * C_bottom
        if not return_diagnostics:
            return oxygen
        return oxygen, {
            'sed_o2_bottom': C_bottom,
        }

    def _sediment_oxygen_prescribed_opd(self, idx, return_diagnostics=False):
        """
        PRESCRIBED_OPD: use a prescribed/mapped oxygen penetration depth L.

        The active-layer oxygen concentration is the analytical mean of the
        parabolic zero-order profile over H_active.
        """
        C_bottom = self._bottom_water_oxygen_for_sediment(idx)
        H_active = self._local_active_sediment_layer_thickness(idx)
        L_oxygen = self._sediment_oxygen_map_or_config(
            'sediment_oxygen_penetration_depth',
            'chemical:sediment:oxygen_penetration_depth',
            idx,
            ge=0.0,
            zero_atol=self._SED_LENGTH_ZERO_ATOL_M,
        )
        oxygen = self._mean_parabolic_sediment_oxygen(
            C_bottom, H_active, L_oxygen
        )
        if not return_diagnostics:
            return oxygen
        return oxygen, {
            'sed_o2_bottom': C_bottom,
            'sed_o2_active_layer_thickness': H_active,
            'sed_o2_penetration_depth': L_oxygen,
        }

    def _sediment_oxygen_zero_order(self, idx, return_diagnostics=False):
        """
        ZERO_ORDER: calculate oxygen penetration depth dynamically without DBL.

        Volumetric-demand mode uses the steady zero-order equation:
            phi D_s d2C/dz2 = R
            L = sqrt(2 phi D_s C_bottom / R)

        Benthic-flux mode uses:
            L = 2 phi D_s C_bottom / F_O2

        The latter relationship is reported and evaluated for marine sediments
        by Cai & Sayles (1996), DOI: 10.1016/0304-4203(95)00081-X.

        For R = 0 or F_O2 = 0, oxygen is not depleted in this reduced model and
        L is represented as +inf.
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        C_bottom = self._bottom_water_oxygen_for_sediment(idx)
        H_active = self._local_active_sediment_layer_thickness(idx)
        porosity = self._local_sediment_oxygen_porosity(idx)
        transport = self._local_sediment_oxygen_transport(
            idx, porosity=porosity
        )
        D_s = transport['effective']

        L_oxygen = np.full(idx.size, np.inf, dtype=float)
        oxygen_flux = np.zeros(idx.size, dtype=float)
        R_oxygen = None
        demand_mode = self.get_config('chemical:sediment:oxygen_demand_mode')

        if demand_mode == 'VOLUMETRIC_RATE':
            R_oxygen = self._sediment_oxygen_map_or_config(
                'sediment_oxygen_consumption_rate',
                'chemical:sediment:oxygen_consumption_rate',
                idx,
                ge=0.0,
                zero_atol=self._SED_O2_RATE_ZERO_ATOL_MMOL_M3_S,
            )
            reacting = (R_oxygen > 0.0) & (C_bottom > 0.0)
            L_oxygen[C_bottom == 0.0] = 0.0
            if np.any(reacting):
                L_oxygen[reacting] = np.sqrt(
                    2.0 * porosity[reacting] * D_s[reacting]
                    * C_bottom[reacting] / R_oxygen[reacting]
                )
                oxygen_flux[reacting] = (
                    R_oxygen[reacting] * L_oxygen[reacting]
                )

        elif demand_mode == 'BENTHIC_FLUX':
            oxygen_flux = self._sediment_oxygen_map_or_config(
                'benthic_oxygen_flux',
                'chemical:sediment:benthic_oxygen_flux',
                idx,
                ge=0.0,
                zero_atol=self._SED_O2_FLUX_ZERO_ATOL_MMOL_M2_S,
            )
            consuming = (oxygen_flux > 0.0) & (C_bottom > 0.0)
            L_oxygen[(oxygen_flux > 0.0) & (C_bottom == 0.0)] = 0.0
            if np.any(consuming):
                L_oxygen[consuming] = (
                    2.0 * porosity[consuming] * D_s[consuming]
                    * C_bottom[consuming] / oxygen_flux[consuming]
                )
        else:
            raise ValueError(
                f"Unknown chemical:sediment:oxygen_demand_mode: {demand_mode!r}"
            )

        oxygen = self._mean_parabolic_sediment_oxygen(
            C_bottom, H_active, L_oxygen
        )
        if not return_diagnostics:
            return oxygen

        diagnostics = {
            'sed_o2_bottom': C_bottom,
            'sed_o2_active_layer_thickness': H_active,
            'sed_o2_porosity': porosity,
            'sed_o2_diffusivity': D_s,
            'sed_o2_penetration_depth': L_oxygen,
            'sed_o2_flux': oxygen_flux,
        }
        if self.get_config(
                'chemical:sediment:oxygen_porewater_transport'
                ) == 'PERMEABILITY_DISPERSION':
            diagnostics.update({
                'sed_o2_diffusivity_molecular': transport['molecular'],
                'sed_o2_permeability': transport['permeability'],
                'sed_o2_dispersion_factor': transport['dispersion_factor'],
                'sed_o2_ustar': transport['ustar'],
            })
        if demand_mode == 'VOLUMETRIC_RATE':
            diagnostics['sed_o2_consumption_rate'] = R_oxygen
        return oxygen, diagnostics

    def _sediment_oxygen_zero_order_dbl(self, idx, return_diagnostics=False):
        """
        ZERO_ORDER_DBL: single-reactivity sediment plus diffusive boundary layer.

        The DBL is represented as a linear transfer resistance:
            F = k_bl (C_bottom - C_surface)
            k_bl = D_0 / delta_DBL

        Source for the DBL concept and its control on sediment O2 uptake:
          Jorgensen & Revsbech (1985), Limnology and Oceanography 30,
          111-122. DOI: 10.4319/lo.1985.30.1.0111

        In BENTHIC_FLUX mode a prescribed flux greater than k_bl*C_bottom is
        physically incompatible with non-negative C_surface and is rejected.
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        C_bottom = self._bottom_water_oxygen_for_sediment(idx)
        H_active = self._local_active_sediment_layer_thickness(idx)
        porosity = self._local_sediment_oxygen_porosity(idx)
        transport = self._local_sediment_oxygen_transport(
            idx, porosity=porosity
        )
        D_s = transport['effective']

        D0 = self._validate_scalar_param(
            "chemical:sediment:oxygen_molecular_diffusivity",
            self.get_config('chemical:sediment:oxygen_molecular_diffusivity'),
            gt=0.0,
        )
        dbl = self._sediment_oxygen_map_or_config(
            'diffusive_boundary_layer_thickness',
            'chemical:sediment:oxygen_dbl_thickness',
            idx,
            gt=0.0,
        )
        # DBL k_bl=D0[m2/s]/delta[m] => m/s; k_bl*DeltaC[mmol/m3] => mmol/(m2 s).
        k_bl = D0 / dbl

        demand_mode = self.get_config('chemical:sediment:oxygen_demand_mode')
        R_oxygen = None

        if demand_mode == 'VOLUMETRIC_RATE':
            R_oxygen = self._sediment_oxygen_map_or_config(
                'sediment_oxygen_consumption_rate',
                'chemical:sediment:oxygen_consumption_rate',
                idx,
                ge=0.0,
                zero_atol=self._SED_O2_RATE_ZERO_ATOL_MMOL_M3_S,
            )
            C_surface, L_oxygen, oxygen_flux = self._zero_order_dbl_surface_depth(
                C_bottom, porosity, D_s, R_oxygen, k_bl
            )

        elif demand_mode == 'BENTHIC_FLUX':
            oxygen_flux = self._sediment_oxygen_map_or_config(
                'benthic_oxygen_flux',
                'chemical:sediment:benthic_oxygen_flux',
                idx,
                ge=0.0,
                zero_atol=self._SED_O2_FLUX_ZERO_ATOL_MMOL_M2_S,
            )

            transport_capacity = k_bl * C_bottom
            tolerance = 1.0e-12 * np.maximum(1.0, transport_capacity)
            impossible = oxygen_flux > (transport_capacity + tolerance)
            if np.any(impossible):
                raise ValueError(
                    "Benthic oxygen flux exceeds DBL transport capacity "
                    "k_bl*C_bottom for one or more sediment elements."
                )

            C_surface = np.maximum(
                C_bottom - oxygen_flux / k_bl,
                0.0,
            )
            L_oxygen = np.full(idx.size, np.inf, dtype=float)
            consuming = oxygen_flux > 0.0
            if np.any(consuming):
                L_oxygen[consuming] = (
                    2.0 * porosity[consuming] * D_s[consuming]
                    * C_surface[consuming] / oxygen_flux[consuming]
                )
        else:
            raise ValueError(
                f"Unknown chemical:sediment:oxygen_demand_mode: {demand_mode!r}"
            )

        oxygen = self._mean_parabolic_sediment_oxygen(
            C_surface, H_active, L_oxygen
        )
        if not return_diagnostics:
            return oxygen

        diagnostics = {
            'sed_o2_bottom': C_bottom,
            'sed_o2_active_layer_thickness': H_active,
            'sed_o2_porosity': porosity,
            'sed_o2_diffusivity': D_s,
            'sed_o2_dbl_thickness': dbl,
            'sed_o2_k_bl': k_bl,
            'sed_o2_surface': C_surface,
            'sed_o2_penetration_depth': L_oxygen,
            'sed_o2_flux': oxygen_flux,
        }
        if self.get_config(
                'chemical:sediment:oxygen_porewater_transport'
                ) == 'PERMEABILITY_DISPERSION':
            diagnostics.update({
                'sed_o2_diffusivity_molecular': transport['molecular'],
                'sed_o2_permeability': transport['permeability'],
                'sed_o2_dispersion_factor': transport['dispersion_factor'],
                'sed_o2_ustar': transport['ustar'],
            })
        if demand_mode == 'VOLUMETRIC_RATE':
            diagnostics['sed_o2_consumption_rate'] = R_oxygen
        return oxygen, diagnostics

    @classmethod
    def _mean_two_layer_sediment_oxygen(cls, C_surface, H_active, L_oxygen,
                                        porosity, D_s, R_upper, R_lower,
                                        transition_depth):
        """
        Return the active-layer mean O2 concentration for TWO_LAYER_DBL.

        For finite L > h1, the piecewise zero-order profile is:

          lower layer, h1 <= z <= L:
            C2(z) = R2/(2 phi D_s) * (L - z)^2

          upper layer, 0 <= z <= h1:
            C1(z) = C_h + g_h (z-h1)
                    + R1/(2 phi D_s) * (z-h1)^2

          with:
            C_h = R2/(2 phi D_s) * (L-h1)^2
            g_h = -R2/(phi D_s) * (L-h1)

        The returned concentration is the exact analytical integral of this
        piecewise profile divided by the full active-layer thickness H_active;
        any part of H_active below finite L contributes zero oxygen.

        If R_lower = 0 and oxygen reaches below h1, no finite penetration depth
        exists in this reduced model. The lower layer then has a constant O2
        concentration equal to C(h1), and L is represented as +inf.

        Two-reactivity-layer description is described by:
          Epping, E.H.G. & Helder, W. (1997), Continental Shelf Research 17,
          1737-1764. DOI: 10.1016/S0278-4343(97)00039-3
        """
        (C_surface, H_active, L_oxygen, porosity, D_s,
         R_upper, R_lower, transition_depth) = np.broadcast_arrays(
            np.asarray(C_surface, dtype=float),
            np.asarray(H_active, dtype=float),
            np.asarray(L_oxygen, dtype=float),
            np.asarray(porosity, dtype=float),
            np.asarray(D_s, dtype=float),
            np.asarray(R_upper, dtype=float),
            np.asarray(R_lower, dtype=float),
            np.asarray(transition_depth, dtype=float),
        )

        if np.any(~np.isfinite(C_surface)) or np.any(C_surface < 0.0):
            raise ValueError("C_surface must be finite and >= 0")
        if np.any(~np.isfinite(H_active)) or np.any(H_active < 0.0):
            raise ValueError("H_active must be finite and >= 0")
        if np.any(np.isnan(L_oxygen)) or np.any(L_oxygen < 0.0):
            raise ValueError("L_oxygen must be >= 0 or +inf")
        if np.any(~np.isfinite(porosity)) or np.any(porosity <= 0.0) or np.any(porosity > 1.0):
            raise ValueError("porosity must be finite with 0 < porosity <= 1")
        if np.any(~np.isfinite(D_s)) or np.any(D_s <= 0.0):
            raise ValueError("D_s must be finite and > 0")
        if np.any(~np.isfinite(R_upper)) or np.any(R_upper < 0.0):
            raise ValueError("R_upper must be finite and >= 0")
        if np.any(~np.isfinite(R_lower)) or np.any(R_lower < 0.0):
            raise ValueError("R_lower must be finite and >= 0")
        if np.any(~np.isfinite(transition_depth)) or np.any(transition_depth < 0.0):
            raise ValueError("transition_depth must be finite and >= 0")

        out = np.zeros_like(C_surface, dtype=float)
        oxygenated = C_surface > 0.0
        if not np.any(oxygenated):
            return out

        surface_limit = oxygenated & (H_active == 0.0)
        out[surface_limit] = C_surface[surface_limit]

        finite_H = oxygenated & (H_active > 0.0)
        if not np.any(finite_H):
            return np.clip(out, 0.0, C_surface)

        # If oxygen is exhausted in the upper layer, the profile is simply the
        # single-layer parabolic solution and can use the common exact average.
        upper_only = finite_H & np.isfinite(L_oxygen) & (L_oxygen <= transition_depth)
        if np.any(upper_only):
            out[upper_only] = cls._mean_parabolic_sediment_oxygen(
                C_surface[upper_only],
                H_active[upper_only],
                L_oxygen[upper_only],
            )

        # Finite penetration into the lower reactive layer.
        lower_finite = finite_H & np.isfinite(L_oxygen) & (L_oxygen > transition_depth)
        if np.any(lower_finite):
            H = H_active[lower_finite]
            L = L_oxygen[lower_finite]
            phi = porosity[lower_finite]
            Ds = D_s[lower_finite]
            R1 = R_upper[lower_finite]
            R2 = R_lower[lower_finite]
            h1 = transition_depth[lower_finite]

            a1 = R1 / (2.0 * phi * Ds)
            a2 = R2 / (2.0 * phi * Ds)
            C_h = a2 * (L - h1)**2
            g_h = -R2 * (L - h1) / (phi * Ds)

            x1 = np.minimum(H, h1)
            u0 = -h1
            u1 = x1 - h1
            I_upper = (
                C_h * (u1 - u0)
                + 0.5 * g_h * (u1*u1 - u0*u0)
                + (a1 / 3.0) * (u1*u1*u1 - u0*u0*u0)
            )

            I_lower = np.zeros_like(H)
            reaches_lower = H > h1
            if np.any(reaches_lower):
                x2 = np.minimum(H[reaches_lower], L[reaches_lower])
                I_lower[reaches_lower] = (
                    a2[reaches_lower] / 3.0
                    * (
                        (L[reaches_lower] - h1[reaches_lower])**3
                        - (L[reaches_lower] - x2)**3
                    )
                )

            out[lower_finite] = (I_upper + I_lower) / H

        # Infinite penetration occurs only when the lower-layer consumption is
        # zero and enough O2 remains after crossing the upper layer.
        lower_nonreactive = finite_H & np.isinf(L_oxygen)
        if np.any(lower_nonreactive):
            H = H_active[lower_nonreactive]
            Cs = C_surface[lower_nonreactive]
            phi = porosity[lower_nonreactive]
            Ds = D_s[lower_nonreactive]
            R1 = R_upper[lower_nonreactive]
            h1 = transition_depth[lower_nonreactive]

            a1 = R1 / (2.0 * phi * Ds)
            C_h = np.maximum(Cs - a1*h1*h1, 0.0)

            x1 = np.minimum(H, h1)
            u0 = -h1
            u1 = x1 - h1
            I_upper = (
                C_h * (u1 - u0)
                + (a1 / 3.0) * (u1*u1*u1 - u0*u0*u0)
            )

            I_lower = np.zeros_like(H)
            reaches_lower = H > h1
            I_lower[reaches_lower] = (
                C_h[reaches_lower]
                * (H[reaches_lower] - h1[reaches_lower])
            )

            out[lower_nonreactive] = (I_upper + I_lower) / H

        return np.clip(out, 0.0, C_surface)

    @classmethod
    def _mean_two_layer_sediment_monod_weight(
            cls, C_surface, H_active, L_oxygen, porosity, D_s,
            R_upper, R_lower, transition_depth, half_sat_mmol_m3):
        """Return active-layer mean C/(K+C) for TWO_LAYER_DBL.

        Integrate the oxygen-limitation factor over the oxygenated sediment
        segments analytically. Use the parabolic expression when oxygen is
        exhausted within the upper layer. For zero layer thickness use the
        surface value; anoxic portions contribute zero to the layer mean.
        """
        arrays = np.broadcast_arrays(
            *[np.asarray(v, dtype=float) for v in (
                C_surface, H_active, L_oxygen, porosity, D_s, R_upper,
                R_lower, transition_depth, half_sat_mmol_m3
            )]
        )
        (C_surface, H_active, L_oxygen, porosity, D_s, R_upper,
         R_lower, transition_depth, K) = arrays
        if np.any(~np.isfinite(C_surface)) or np.any(C_surface < 0.0):
            raise ValueError('C_surface must be finite and >= 0')
        if np.any(~np.isfinite(H_active)) or np.any(H_active < 0.0):
            raise ValueError('H_active must be finite and >= 0')
        if np.any(np.isnan(L_oxygen)) or np.any(L_oxygen < 0.0):
            raise ValueError('L_oxygen must be >= 0 or +inf')
        if np.any(~np.isfinite(porosity)) or np.any(porosity <= 0.0):
            raise ValueError('porosity must be finite and > 0')
        if np.any(~np.isfinite(D_s)) or np.any(D_s <= 0.0):
            raise ValueError('D_s must be finite and > 0')
        if np.any(~np.isfinite(K)) or np.any(K <= 0.0):
            raise ValueError('half_sat_mmol_m3 must be finite and > 0')

        out = np.zeros_like(C_surface, dtype=float)
        oxygenated = (C_surface > 0.0) & (L_oxygen > 0.0)
        surface = oxygenated & (H_active == 0.0)
        out[surface] = C_surface[surface] / (K[surface] + C_surface[surface])

        # If oxygen is exhausted in the upper layer, use the exact parabolic
        # result rather than numerical quadrature.
        upper_only = oxygenated & (H_active > 0.0) & np.isfinite(L_oxygen) & (L_oxygen <= transition_depth)
        if np.any(upper_only):
            out[upper_only] = cls._mean_parabolic_sediment_monod_weight(
                C_surface[upper_only], H_active[upper_only],
                L_oxygen[upper_only], K[upper_only]
            )

        # Use numerical quadrature for coefficients outside the analytical domain.
        nodes = weights = None

        def small_response(c, b, a):
            # Nonnegative normalized C/K coefficients, peak <= 1e-3.
            # For g=1+c+b/2 and w=((1+c)*a-b*b/4)/g**2,
            # mean = (c+b/2 + delta(w))/g, with delta(w) the
            # cancellation-free expansion of 1-atan(sqrt(w))/sqrt(w)
            # (atanh for w<0). Six terms bound relative truncation
            # below 1e-18; no order grouping or coefficient recurrence.
            u = c + 0.5*b
            g = 1.0 + u
            w = ((1.0+c)*a - 0.25*b*b) / (g*g)
            delta = w * (1.0/3.0 + w * (-1.0/5.0 + w * (
                1.0/7.0 + w * (-1.0/9.0 + w * (
                    1.0/11.0 - w/13.0)))))
            return (u + delta) / g

        def exact_mean(c, b, a, k):
            scale = np.maximum.reduce((c, b, a, k))
            c, b, a, k = c/scale, b/scale, a/scale, k/scale
            ans = np.empty_like(c)
            const = (a == 0.) & (b == 0.)
            ans[const] = c[const]/(k[const]+c[const])
            low = (~const) & (c+b+a <= 1.e-3*k) & (k > 0.)
            if np.any(low):
                ans[low] = small_response(c[low]/k[low], b[low]/k[low], a[low]/k[low])
            sat = (~low) & (~const) & (k == 0.)
            ans[sat] = 1.
            ids = ~(low | const | sat)
            if np.any(ids):
                x, y, z, v = c[ids], b[ids], a[ids], k[ids]
                q = v+x
                s = 2.*q+y
                d = 4.*q*z-y*y
                # For positive finite physical inputs s>0; avoid forming
                # d/s**2 (underflow/overflow) before taking the square root.
                root = np.sqrt(np.abs(d))
                r = root/s
                ratio = np.ones_like(r)
                pos = (d > 0.) & (r > 0.)
                neg = (d < 0.) & (r > 0.)
                ratio[pos] = np.arctan(r[pos])/r[pos]
                ordinary = neg & (r < .5)
                ratio[ordinary] = np.arctanh(r[ordinary])/r[ordinary]
                large = neg & ~ordinary
                if np.any(large):
                    # atanh(r) = log(s+root) - 0.5*log(4*q*(q+y+z)).
                    # Factor logs: no cancellation in 1-r, no log(0) product.
                    ratio[large] = (np.log(s[large]+root[large]) - .5*(np.log(4.)+np.log(q[large])+np.log(q[large]+y[large]+z[large])))/r[large]
                # Avoid division by s in the normalization of K.
                ans[ids] = 1. - (2.*v/s)*ratio
            return ans


        def integrate_segment(mask, z0, z1, profile_kind):
            nonlocal nodes, weights
            ids = np.flatnonzero(mask)
            if ids.size == 0:
                return np.empty(0, dtype=float), ids
            total = np.zeros(ids.size, dtype=float)
            chunk = 10000
            for start in range(0, ids.size, chunk):
                jj = ids[start:start + chunk]
                a = np.asarray(z0[jj], dtype=float)
                b = np.asarray(z1[jj], dtype=float)
                # Reverse from the low-concentration endpoint and scale the
                # local coordinate to [0,1]. All coefficients are nonnegative
                # for physically validated two-layer inputs.
                ell = b - a
                phiDs = porosity[jj] * D_s[jj]
                h1 = transition_depth[jj]
                L = L_oxygen[jj]
                a1 = R_upper[jj] / (2.0 * phiDs)
                a2 = R_lower[jj] / (2.0 * phiDs)
                if profile_kind == 'finite_upper':
                    s = h1 - b
                    d = L - h1
                    c0 = a2*d*d + 2.0*a2*d*s + a1*s*s
                    c1 = (2.0*a2*d + 2.0*a1*s)*ell
                    c2 = a1*ell*ell
                elif profile_kind == 'finite_lower':
                    s = L - b
                    c0 = a2*s*s
                    c1 = 2.0*a2*s*ell
                    c2 = a2*ell*ell
                elif profile_kind == 'infinite_upper':
                    s = h1 - b
                    ch = np.maximum(C_surface[jj] - a1*h1*h1, 0.0)
                    c0 = ch + a1*s*s
                    c1 = 2.0*a1*s*ell
                    c2 = a1*ell*ell
                elif profile_kind == 'infinite_lower':
                    c0 = np.maximum(C_surface[jj] - a1*h1*h1, 0.0)
                    c1 = np.zeros_like(c0)
                    c2 = np.zeros_like(c0)
                else:
                    raise RuntimeError(profile_kind)
                # Use quadrature if segment coefficients are nonfinite or
                # negative, or the segment length is nonpositive. Otherwise
                # use the analytical expression.
                if (np.all(np.isfinite(c0)) and np.all(np.isfinite(c1))
                        and np.all(np.isfinite(c2)) and np.all(c0 >= 0.)
                        and np.all(c1 >= 0.) and np.all(c2 >= 0.)
                        and np.all(ell > 0.)):
                    total[start:start + jj.size] = ell*exact_mean(c0,c1,c2,K[jj])
                    continue
                if nodes is None:
                    nodes, weights = np.polynomial.legendre.leggauss(16)
                half = 0.5 * (b - a)
                mid = 0.5 * (a + b)
                z = mid[:, None] + half[:, None] * nodes[None, :]
                if profile_kind == 'finite_upper':
                    h1 = transition_depth[jj, None]
                    L = L_oxygen[jj, None]
                    phi = porosity[jj, None]
                    Ds = D_s[jj, None]
                    R1 = R_upper[jj, None]
                    R2 = R_lower[jj, None]
                    a1 = R1 / (2.0 * phi * Ds)
                    a2 = R2 / (2.0 * phi * Ds)
                    C_h = a2 * (L - h1) ** 2
                    g_h = -R2 * (L - h1) / (phi * Ds)
                    u = z - h1
                    C = C_h + g_h * u + a1 * u * u
                elif profile_kind == 'finite_lower':
                    L = L_oxygen[jj, None]
                    phi = porosity[jj, None]
                    Ds = D_s[jj, None]
                    R2 = R_lower[jj, None]
                    C = R2 / (2.0 * phi * Ds) * (L - z) ** 2
                elif profile_kind == 'infinite_upper':
                    h1 = transition_depth[jj, None]
                    phi = porosity[jj, None]
                    Ds = D_s[jj, None]
                    R1 = R_upper[jj, None]
                    a1 = R1 / (2.0 * phi * Ds)
                    C_h = np.maximum(C_surface[jj, None] - a1 * h1 * h1, 0.0)
                    C = C_h + a1 * (z - h1) ** 2
                elif profile_kind == 'infinite_lower':
                    h1 = transition_depth[jj]
                    a1 = R_upper[jj] / (2.0 * porosity[jj] * D_s[jj])
                    C_h = np.maximum(C_surface[jj] - a1 * h1 * h1, 0.0)
                    C = np.broadcast_to(C_h[:, None], z.shape)
                else:
                    raise RuntimeError(profile_kind)
                C = np.maximum(C, 0.0)
                f = C / (K[jj, None] + C)
                total[start:start + jj.size] = half * np.sum(
                    f * weights[None, :], axis=1
                )
            return total, ids

        finite_lower = oxygenated & (H_active > 0.0) & np.isfinite(L_oxygen) & (L_oxygen > transition_depth)
        if np.any(finite_lower):
            upper_end = np.minimum(np.minimum(H_active, transition_depth), L_oxygen)
            mask_up = finite_lower & (upper_end > 0.0)
            integ_up, ids = integrate_segment(mask_up, np.zeros_like(H_active), upper_end, 'finite_upper')
            totals = np.zeros_like(C_surface)
            totals[ids] += integ_up
            lower_start = transition_depth
            lower_end = np.minimum(H_active, L_oxygen)
            mask_low = finite_lower & (lower_end > lower_start)
            integ_low, ids = integrate_segment(mask_low, lower_start, lower_end, 'finite_lower')
            totals[ids] += integ_low
            ids_all = np.flatnonzero(finite_lower)
            out[ids_all] = totals[ids_all] / H_active[ids_all]

        infinite = oxygenated & (H_active > 0.0) & np.isinf(L_oxygen)
        if np.any(infinite):
            upper_end = np.minimum(H_active, transition_depth)
            mask_up = infinite & (upper_end > 0.0)
            integ_up, ids = integrate_segment(mask_up, np.zeros_like(H_active), upper_end, 'infinite_upper')
            totals = np.zeros_like(C_surface)
            totals[ids] += integ_up
            lower_start = transition_depth
            lower_end = H_active
            mask_low = infinite & (lower_end > lower_start)
            integ_low, ids = integrate_segment(mask_low, lower_start, lower_end, 'infinite_lower')
            totals[ids] += integ_low
            ids_all = np.flatnonzero(infinite)
            out[ids_all] = totals[ids_all] / H_active[ids_all]

        return np.clip(out, 0.0, 1.0)

    # Each oxygen-consumption R is per bulk sediment volume; R*reactive thickness is mmol/(m2 s).
    def _sediment_oxygen_two_layer_dbl(self, idx, return_diagnostics=False):
        """
        TWO_LAYER_DBL: two zero-order sediment reactivities plus a DBL.

        Governing equations:

          phi D_s d2C/dz2 = R1,  0 < z < h1
          phi D_s d2C/dz2 = R2,  h1 < z < L

          C(L) = 0,  dC/dz|L = 0
          k_bl (C_bottom - C_surface) = F

        For L > h1:
          C_surface = [R2 L^2 + (R1-R2) h1^2] / (2 phi D_s)
          F = R1 h1 + R2 (L-h1)

        The lower-layer solution for R2 > 0 reduces to one quadratic equation
        in L, solved analytically below. If R2 = 0 and oxygen passes h1, no
        finite penetration depth exists and the lower layer remains at constant
        O2 concentration.

        THe two-layer oxic-zone model with discrete reactivities was taken from
        Epping & Helder (1997), DOI: 10.1016/S0278-4343(97)00039-3.
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        C_bottom = self._bottom_water_oxygen_for_sediment(idx)
        H_active = self._local_active_sediment_layer_thickness(idx)
        porosity = self._local_sediment_oxygen_porosity(idx)
        transport = self._local_sediment_oxygen_transport(
            idx, porosity=porosity
        )
        D_s = transport['effective']

        D0 = self._validate_scalar_param(
            "chemical:sediment:oxygen_molecular_diffusivity",
            self.get_config('chemical:sediment:oxygen_molecular_diffusivity'),
            gt=0.0,
        )
        dbl = self._sediment_oxygen_map_or_config(
            'diffusive_boundary_layer_thickness',
            'chemical:sediment:oxygen_dbl_thickness',
            idx,
            gt=0.0,
        )
        k_bl = D0 / dbl

        R_upper = self._sediment_oxygen_map_or_config(
            'sediment_oxygen_consumption_rate_upper',
            'chemical:sediment:oxygen_consumption_rate_upper',
            idx,
            ge=0.0,
            zero_atol=self._SED_O2_RATE_ZERO_ATOL_MMOL_M3_S,
        )
        R_lower = self._sediment_oxygen_map_or_config(
            'sediment_oxygen_consumption_rate_lower',
            'chemical:sediment:oxygen_consumption_rate_lower',
            idx,
            ge=0.0,
            zero_atol=self._SED_O2_RATE_ZERO_ATOL_MMOL_M3_S,
        )
        h1 = self._sediment_oxygen_map_or_config(
            'sediment_oxygen_reactivity_transition_depth',
            'chemical:sediment:oxygen_reactivity_transition_depth',
            idx,
            ge=0.0,
            zero_atol=self._SED_LENGTH_ZERO_ATOL_M,
        )

        C_surface = np.zeros(idx.size, dtype=float)
        L_oxygen = np.zeros(idx.size, dtype=float)
        oxygen_flux = np.zeros(idx.size, dtype=float)

        # Bottom-water O2 required for oxygen to just reach h1. At L=h1 the
        # lower layer has zero thickness and the upper layer controls both
        # surface concentration and flux.
        C_transition = (
            R_upper * h1*h1 / (2.0 * porosity * D_s)
            + R_upper * h1 / k_bl
        )

        upper_only = (C_bottom > 0.0) & (C_bottom <= C_transition)
        if np.any(upper_only):
            Cs_u, L_u, F_u = self._zero_order_dbl_surface_depth(
                C_bottom[upper_only],
                porosity[upper_only],
                D_s[upper_only],
                R_upper[upper_only],
                k_bl[upper_only],
            )
            C_surface[upper_only] = Cs_u
            L_oxygen[upper_only] = L_u
            oxygen_flux[upper_only] = F_u

        enters_lower = C_bottom > C_transition
        finite_lower = enters_lower & (R_lower > 0.0)
        if np.any(finite_lower):
            phi = porosity[finite_lower]
            Ds = D_s[finite_lower]
            kb = k_bl[finite_lower]
            Cb = C_bottom[finite_lower]
            R1 = R_upper[finite_lower]
            R2 = R_lower[finite_lower]
            ht = h1[finite_lower]
            dR = R1 - R2

            a = kb * R2 / (2.0 * phi * Ds)
            b = R2
            c = (
                dR * ht
                + kb * dR * ht*ht / (2.0 * phi * Ds)
                - kb * Cb
            )
            discriminant = b*b - 4.0*a*c
            # Only roundoff-sized negatives are admissible here.
            disc_scale = b*b + np.abs(4.0*a*c)
            bad_disc = discriminant < (
                -1.0e-12 * np.maximum(1.0, disc_scale)
            )
            if np.any(bad_disc):
                raise ValueError(
                    "Negative discriminant in TWO_LAYER_DBL oxygen solution."
                )
            discriminant = np.maximum(discriminant, 0.0)

            # Stable positive root of a*L^2 + b*L + c = 0. In this physical
            # branch c < 0 and the positive root is -2c/(b + sqrt(discriminant)).
            L = -2.0 * c / (b + np.sqrt(discriminant))

            Cs = (
                R2 * L*L + dR * ht*ht
            ) / (2.0 * phi * Ds)

            C_surface[finite_lower] = np.maximum(Cs, 0.0)
            L_oxygen[finite_lower] = L
            oxygen_flux[finite_lower] = R1*ht + R2*(L-ht)

        # If the lower layer has zero demand, oxygen that reaches h1 is not
        # exhausted at any finite depth. Flux is then only the integrated upper
        # layer demand R1*h1 and the lower layer has constant concentration.
        nonreactive_lower = enters_lower & (R_lower == 0.0)
        if np.any(nonreactive_lower):
            F_upper = R_upper[nonreactive_lower] * h1[nonreactive_lower]
            Cs = (
                C_bottom[nonreactive_lower]
                - F_upper / k_bl[nonreactive_lower]
            )
            C_surface[nonreactive_lower] = np.maximum(Cs, 0.0)
            L_oxygen[nonreactive_lower] = np.inf
            oxygen_flux[nonreactive_lower] = F_upper

        oxygen = self._mean_two_layer_sediment_oxygen(
            C_surface,
            H_active,
            L_oxygen,
            porosity,
            D_s,
            R_upper,
            R_lower,
            h1,
        )
        if not return_diagnostics:
            return oxygen

        # Cross-check the independently calculated reaction flux against the
        # DBL transport balance before exporting it.
        flux_dbl = k_bl * (C_bottom - C_surface)
        flux_scale = np.maximum(
            1.0, np.maximum(np.abs(oxygen_flux), np.abs(flux_dbl))
        )
        if np.any(np.abs(oxygen_flux - flux_dbl) > 1.0e-10 * flux_scale):
            raise ValueError(
                'TWO_LAYER_DBL diagnostic flux does not satisfy the DBL balance.'
            )

        diagnostics = {
            'sed_o2_bottom': C_bottom,
            'sed_o2_active_layer_thickness': H_active,
            'sed_o2_porosity': porosity,
            'sed_o2_diffusivity': D_s,
            'sed_o2_dbl_thickness': dbl,
            'sed_o2_k_bl': k_bl,
            'sed_o2_surface': C_surface,
            'sed_o2_penetration_depth': L_oxygen,
            'sed_o2_flux': oxygen_flux,
            'sed_o2_R_upper': R_upper,
            'sed_o2_R_lower': R_lower,
            'sed_o2_transition_depth': h1,
        }
        if self.get_config(
                'chemical:sediment:oxygen_porewater_transport'
                ) == 'PERMEABILITY_DISPERSION':
            diagnostics.update({
                'sed_o2_diffusivity_molecular': transport['molecular'],
                'sed_o2_permeability': transport['permeability'],
                'sed_o2_dispersion_factor': transport['dispersion_factor'],
                'sed_o2_ustar': transport['ustar'],
            })
        return oxygen, diagnostics

    def _sediment_oxygen_bioirrigation(self, idx, return_diagnostics=False):
        """Numerical steady O2 path with RADI-style non-local bioirrigation."""
        idx = np.asarray(idx, dtype=np.int64).ravel()
        model = self.get_config('chemical:sediment:oxygen_model')
        if model not in ('ZERO_ORDER', 'ZERO_ORDER_DBL', 'TWO_LAYER_DBL'):
            raise ValueError(
                'Bioirrigation requires ZERO_ORDER, ZERO_ORDER_DBL, or '
                f'TWO_LAYER_DBL. Got {model!r}.'
            )
        if (model in ('ZERO_ORDER', 'ZERO_ORDER_DBL') and
                self.get_config('chemical:sediment:oxygen_demand_mode')
                != 'VOLUMETRIC_RATE'):
            raise ValueError(
                'Bioirrigation with ZERO_ORDER or ZERO_ORDER_DBL requires '
                "chemical:sediment:oxygen_demand_mode='VOLUMETRIC_RATE'."
            )

        if model == 'ZERO_ORDER':
            base_oxygen, diagnostics = self._sediment_oxygen_zero_order(
                idx, return_diagnostics=True
            )
        elif model == 'ZERO_ORDER_DBL':
            base_oxygen, diagnostics = self._sediment_oxygen_zero_order_dbl(
                idx, return_diagnostics=True
            )
        else:
            base_oxygen, diagnostics = self._sediment_oxygen_two_layer_dbl(
                idx, return_diagnostics=True
            )

        alpha0, depth_scale = self._local_sediment_bioirrigation_inputs(idx)
        diagnostics['sed_o2_bioirrigation_alpha0'] = alpha0
        diagnostics['sed_o2_bioirrigation_depth_scale'] = depth_scale
        diagnostics['sed_o2_bioirrigation_flux'] = np.zeros(idx.size, dtype=float)
        diagnostics['sed_o2_total_oxygen_uptake'] = np.asarray(
            diagnostics['sed_o2_flux'], dtype=float
        ).copy()

        half_sat_g = self._validate_scalar_param(
            'chemical:transformations:HalfSatO_s',
            self.get_config('chemical:transformations:HalfSatO_s'),
            gt=0.0,
        )
        # 31.9988e-3 is g O2/mmol O2; divide g O2/m3 to obtain mmol O2/m3.
        half_sat_mmol = half_sat_g / 31.9988e-3
        weight = self._active_sediment_biodegradation_weight(
            base_oxygen, diagnostics, half_sat_g
        )
        oxygen = np.asarray(base_oxygen, dtype=float).copy()

        irrigated = alpha0 > 0.0
        if np.any(irrigated):
            sel = np.flatnonzero(irrigated)
            R_upper = (
                np.asarray(diagnostics['sed_o2_R_upper'], dtype=float)[sel]
                if model == 'TWO_LAYER_DBL'
                else np.asarray(
                    diagnostics['sed_o2_consumption_rate'], dtype=float
                )[sel]
            )
            R_lower = None
            transition = None
            if model == 'TWO_LAYER_DBL':
                R_lower = np.asarray(
                    diagnostics['sed_o2_R_lower'], dtype=float
                )[sel]
                transition = np.asarray(
                    diagnostics['sed_o2_transition_depth'], dtype=float
                )[sel]
            k_bl = None
            if model in ('ZERO_ORDER_DBL', 'TWO_LAYER_DBL'):
                k_bl = np.asarray(
                    diagnostics['sed_o2_k_bl'], dtype=float
                )[sel]

            solved = self._solve_bioirrigated_oxygen_profiles(
                np.asarray(diagnostics['sed_o2_bottom'], dtype=float)[sel],
                np.asarray(
                    diagnostics['sed_o2_active_layer_thickness'], dtype=float
                )[sel],
                np.asarray(diagnostics['sed_o2_porosity'], dtype=float)[sel],
                np.asarray(diagnostics['sed_o2_diffusivity'], dtype=float)[sel],
                alpha0[sel],
                depth_scale[sel],
                R_upper,
                half_sat_mmol,
                R_lower=R_lower,
                transition_depth=transition,
                k_bl=k_bl,
                initial_penetration_depth=np.asarray(
                    diagnostics['sed_o2_penetration_depth'], dtype=float
                )[sel],
            )
            oxygen[sel] = solved['mean_oxygen']
            weight[sel] = solved['mean_biodegradation_weight']
            diagnostics['sed_o2_penetration_depth'][sel] = (
                solved['penetration_depth']
            )
            diagnostics['sed_o2_flux'][sel] = solved['surface_flux']
            diagnostics['sed_o2_bioirrigation_flux'][sel] = (
                solved['bioirrigation_flux']
            )
            diagnostics['sed_o2_total_oxygen_uptake'][sel] = (
                solved['total_oxygen_uptake']
            )
            if 'sed_o2_surface' in diagnostics:
                diagnostics['sed_o2_surface'][sel] = solved['surface']

        diagnostics['sed_o2_biodegradation_weight'] = np.clip(
            weight, 0.0, 1.0
        )
        oxygen = self._validate_array_param(
            'bioirrigated_active_sediment_oxygen', oxygen, ge=0.0
        )
        if return_diagnostics:
            return oxygen, diagnostics
        return oxygen

    def _active_sediment_biodegradation_weight(
            self, oxygen_mmol_m3, diagnostics, half_sat_o2_g_m3):
        """Return the active-layer mean oxygen limitation used by biodegradation."""
        oxygen = self._validate_array_param(
            'active_sediment_oxygen', oxygen_mmol_m3, ge=0.0
        )
        half_sat_g = self._validate_scalar_param(
            'chemical:transformations:HalfSatO_s', half_sat_o2_g_m3, gt=0.0
        )
        if 'sed_o2_biodegradation_weight' in diagnostics:
            return self._validate_array_param(
                'sed_o2_biodegradation_weight',
                diagnostics['sed_o2_biodegradation_weight'],
                ge=0.0,
                le=1.0,
            )
        # g m-3 / (g mmol-1) -> mmol m-3.
        # Maintain same g O2/m3 -> mmol O2/m3 conversion in all oxygen-limitation paths.
        K = half_sat_g / 31.9988e-3
        model = self.get_config('chemical:sediment:oxygen_model')

        if model == 'FIXED_FRACTION':
            return np.clip(oxygen / (K + oxygen), 0.0, 1.0)

        H = diagnostics['sed_o2_active_layer_thickness']
        L = diagnostics['sed_o2_penetration_depth']
        if model in ('PRESCRIBED_OPD', 'ZERO_ORDER'):
            Cs = diagnostics['sed_o2_bottom']
            return self._mean_parabolic_sediment_monod_weight(Cs, H, L, K)
        if model == 'ZERO_ORDER_DBL':
            Cs = diagnostics['sed_o2_surface']
            return self._mean_parabolic_sediment_monod_weight(Cs, H, L, K)
        if model == 'TWO_LAYER_DBL':
            return self._mean_two_layer_sediment_monod_weight(
                diagnostics['sed_o2_surface'], H, L,
                diagnostics['sed_o2_porosity'],
                diagnostics['sed_o2_diffusivity'],
                diagnostics['sed_o2_R_upper'],
                diagnostics['sed_o2_R_lower'],
                diagnostics['sed_o2_transition_depth'],
                K,
            )
        raise ValueError(f'Unknown chemical:sediment:oxygen_model: {model!r}')

    def calculate_active_sediment_oxygen(self, idx, return_diagnostics=False):
        """
        Calculate effective dissolved O2 for active sediment elements [mmol/m3].

        When return_diagnostics is True, also return a dictionary containing
        exactly the mode-specific internal arrays allocated by the selected
        sediment-oxygen diagnostic schema. The common sed_o2_used field is
        stored by degradation(), because only that caller knows which sediment
        elements are buried and must therefore receive O2 = 0.
        """
        idx = np.asarray(idx, dtype=np.int64).ravel()
        if idx.size == 0:
            empty = np.empty(0, dtype=float)
            if return_diagnostics:
                return empty, {}
            return empty

        model = self.get_config('chemical:sediment:oxygen_model')
        bio_mode = self.get_config('chemical:sediment:oxygen_bioirrigation_mode')

        if bio_mode != 'NONE':
            result = self._sediment_oxygen_bioirrigation(
                idx, return_diagnostics=return_diagnostics
            )
        elif model == 'FIXED_FRACTION':
            result = self._sediment_oxygen_fixed_fraction(
                idx, return_diagnostics=return_diagnostics
            )
        elif model == 'PRESCRIBED_OPD':
            result = self._sediment_oxygen_prescribed_opd(
                idx, return_diagnostics=return_diagnostics
            )
        elif model == 'ZERO_ORDER':
            result = self._sediment_oxygen_zero_order(
                idx, return_diagnostics=return_diagnostics
            )
        elif model == 'ZERO_ORDER_DBL':
            result = self._sediment_oxygen_zero_order_dbl(
                idx, return_diagnostics=return_diagnostics
            )
        elif model == 'TWO_LAYER_DBL':
            result = self._sediment_oxygen_two_layer_dbl(
                idx, return_diagnostics=return_diagnostics
            )
        else:
            raise ValueError(
                f"Unknown chemical:sediment:oxygen_model: {model!r}"
            )

        if return_diagnostics:
            oxygen, diagnostics = result
        else:
            oxygen = result
            diagnostics = None

        oxygen = self._validate_array_param(
            "active_sediment_oxygen", oxygen, ge=0.0
        )

        if not return_diagnostics:
            return oxygen

        demand_mode = self.get_config('chemical:sediment:oxygen_demand_mode')
        porewater_transport = self.get_config(
            'chemical:sediment:oxygen_porewater_transport'
        )
        bio_mode = self.get_config('chemical:sediment:oxygen_bioirrigation_mode')
        expected = set(Chemical.sediment_oxygen_diagnostic_variable_names(
            model, demand_mode, porewater_transport, bio_mode
        )) - {'sed_o2_used', 'sed_o2_biodegradation_weight'}
        actual = set(diagnostics) - {'sed_o2_biodegradation_weight'}
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise RuntimeError(
                'Sediment-oxygen diagnostic dictionary does not match the '
                f'selected schema. Missing={missing}, extra={extra}.'
            )

        return oxygen, diagnostics

    ###########################################################################
    # Helpers for biodegradation, photolysis, hydrolysis
    ###########################################################################

    ### Biodegradation
    def _resolved_sediment_aerobic_biodegradation_rate(self):
        """Return the configured aerobic sediment biodegradation endpoint [1/h]."""
        mode = self.get_config('chemical:transformations:sediment_aerobic_rate_mode')
        if mode == 'WATER_MULTIPLIER':
            k_water = self._validate_scalar_param(
                'chemical:transformations:k_DecayMax_water',
                self.get_config('chemical:transformations:k_DecayMax_water'),
                ge=0.0,
            )
            multiplier = self._validate_scalar_param(
                'chemical:transformations:sediment_aerobic_rate_multiplier',
                self.get_config('chemical:transformations:sediment_aerobic_rate_multiplier'),
                ge=0.0,
            )
            # Sediment aerobic k and reference water k are h^-1; relative multiplier is dimensionless.
            return k_water * multiplier
        if mode == 'DIRECT':
            return self._validate_scalar_param(
                'chemical:transformations:k_DecayMax_sediment',
                self.get_config('chemical:transformations:k_DecayMax_sediment'),
                ge=0.0,
            )
        raise ValueError(
            'Unknown chemical:transformations:sediment_aerobic_rate_mode: '
            f'{mode!r}'
        )

    # Water biodegradation O2 terms use g O2/m3; sediment oxygen PDE uses mmol O2/m3.
    def calc_DO_biodegradation_rate(
            self,
            HalfSatO_w,
            k_Anaerobic_water,
            k_Aerobic,
            Ox,
            return_weight=False):
        """
        Return the dissolved-oxygen-dependent biodegradation rate [1/h]
        before pH and temperature corrections.

        The formulation is the direct-rate form of the AQUATOX-type
        aerobic/anaerobic interpolation previously implemented through
        a dimensionless dissolved-oxygen correction factor:

            f_O2 = O2 / (HalfSatO_w + O2)

            k_eff = f_O2 * k_Aerobic
                  + (1 - f_O2) * k_Anaerobic_water

        This is algebraically equivalent to:

            k_eff = k_Aerobic * [
                f_O2
                + (1 - f_O2) * k_Anaerobic_water / k_Aerobic
            ]

        when k_Aerobic > 0, but the direct-rate form is numerically safer
        and also remains valid when k_Aerobic == 0.

        The formulation intentionally permits:

            k_Anaerobic_water > k_Aerobic

        because anaerobic degradation can be faster than aerobic degradation
        for some compounds. In that case the effective rate decreases as O2
        increases, approaching k_Aerobic at high O2.

        Parameters
        ----------
        HalfSatO_w/s : float
            Oxygen half-saturation constant [g/m3]. Must be > 0.
            Water calls pass HalfSatO_w and sediment calls pass HalfSatO_s.
        k_Anaerobic_water : float
            Anaerobic biodegradation rate constant [1/h]. Must be >= 0.
            The same constant is used for water and sediment.
        k_Aerobic : float
            Aerobic endpoint rate constant [1/h]. Must be >= 0.
            For water this is k_DecayMax_water. For sediment it is resolved
            from sediment_aerobic_rate_mode.
        Ox : array-like
            Dissolved oxygen concentration [g/m3]. Must be >= 0.

        """
        HalfSatO_w = self._validate_scalar_param(
            "HalfSatO_w", HalfSatO_w, gt=0.0
        )
        k_Anaerobic_water = self._validate_scalar_param(
            "k_Anaerobic_water", k_Anaerobic_water, ge=0.0
        )
        k_Aerobic = self._validate_scalar_param(
            "k_Aerobic", k_Aerobic, ge=0.0
        )
        Ox = self._validate_array_param(
            "Ox", Ox, ge=0.0
        )

        Ox = np.asarray(Ox, dtype=float)
        original_shape = Ox.shape
        Ox_flat = Ox.ravel()
        k_eff_flat = np.empty_like(Ox_flat, dtype=float)
        f_O2_flat = np.empty_like(Ox_flat, dtype=float)

        chunk_size = int(1e5)
        for i in range(0, Ox_flat.size, chunk_size):
            end = min(i + chunk_size, Ox_flat.size)
            Ox_chunk = Ox_flat[i:end]

            f_O2 = Ox_chunk / (HalfSatO_w + Ox_chunk)
            f_O2_flat[i:end] = f_O2

            k_eff_flat[i:end] = (
                f_O2 * k_Aerobic
                + (1.0 - f_O2) * k_Anaerobic_water
            )

        k_eff = k_eff_flat.reshape(original_shape)

        if np.any(~np.isfinite(k_eff)):
            raise ValueError(
                "Calculated dissolved-oxygen biodegradation rate contains "
                "non-finite values."
            )

        # Inputs and interpolation weights are non-negative, so negative output
        # should only be possible through an unexpected numerical/code error.
        if np.any(k_eff < -1e-15):
            raise ValueError(
                "Calculated dissolved-oxygen biodegradation rate is negative."
            )

        k_eff = np.maximum(k_eff, 0.0)
        if return_weight:
            return k_eff, f_O2_flat.reshape(original_shape)
        return k_eff

    def _debug_biodegradation_rate_regime(
            self,
            k_DecayMax_water,
            k_Anaerobic_water,
            k_DecayMax_sediment=None):
        """Log unusual aerobic/anaerobic endpoint relationships at DEBUG level."""
        if not logger.isEnabledFor(logging.DEBUG):
            return

        k_DecayMax_water = float(k_DecayMax_water)
        k_Anaerobic_water = float(k_Anaerobic_water)
        if k_DecayMax_sediment is None:
            k_DecayMax_sediment = (
                self._resolved_sediment_aerobic_biodegradation_rate()
            )
        k_DecayMax_sediment = float(k_DecayMax_sediment)
        key = (k_DecayMax_water, k_Anaerobic_water, k_DecayMax_sediment)

        if getattr(self, '_biodegradation_rate_debug_key', None) == key:
            return

        if k_DecayMax_water == 0.0 and k_Anaerobic_water == 0.0:
            logger.debug(
                "Water-column biodegradation endpoints are both 0 1/h."
            )

        elif k_DecayMax_water == 0.0 and k_Anaerobic_water > 0.0:
            logger.debug(
                "Biodegradation parameter note: k_DecayMax_water is 0 1/h "
                "while k_Anaerobic_water=%g 1/h. This is permitted; the "
                "water oxygen interpolation approaches zero under strongly "
                "aerobic conditions.",
                k_Anaerobic_water,
            )

        if k_Anaerobic_water > k_DecayMax_water:
            logger.debug(
                "Biodegradation parameter note: k_Anaerobic_water=%g 1/h "
                "exceeds the aerobic water endpoint k_DecayMax_water=%g 1/h. "
                "This is permitted.",
                k_Anaerobic_water,
                k_DecayMax_water,
            )

        if k_Anaerobic_water > k_DecayMax_sediment:
            logger.debug(
                "Biodegradation parameter note: k_Anaerobic_water=%g 1/h "
                "exceeds the resolved aerobic sediment endpoint=%g 1/h. "
                "This is permitted.",
                k_Anaerobic_water,
                k_DecayMax_sediment,
            )

        self._biodegradation_rate_debug_key = key

    # Dec_Accl_bio has units 1/deg C; exponent Dec_Accl_bio*DeltaT is dimensionless.
    def calc_TCorr(self, T_Max_bio, T_Opt_bio, T_Adp_bio, Max_Accl_bio, Dec_Accl_bio, Q10_bio, TW):
        """
        Correction for the effects of water temperature on biodegradation
          Acclimation magnitude = XM * (1 - exp(-KT * abs(T - TRef)))
          sign(Acclimation) is negative if T < TRef, positive otherwise

          VT = ((TMax + Acclimation) - T) / ((TMax + Acclimation) - (TOpt + Acclimation))
          TCorr = 0 if VT < 0
          else TCorr = (VT**XT) * exp(XT * (1 - VT))

          WT = ln(Q10) * ((TMax + A) - (TOpt + A))
          YT = ln(Q10) * ((TMax + A) - (TOpt + A) + 2)
          XT = (WT**2 * (1 + sqrt(1 + 40/YT))**2) / 400
        """
        T_Max_bio = self._validate_scalar_param("T_Max_bio", T_Max_bio, gt=-273.15)
        T_Opt_bio = self._validate_scalar_param("T_Opt_bio", T_Opt_bio, gt=-273.15)
        T_Adp_bio = self._validate_scalar_param("T_Adp_bio", T_Adp_bio, gt=-273.15)
        Max_Accl_bio = self._validate_scalar_param("Max_Accl_bio", Max_Accl_bio, ge=0.0)
        Dec_Accl_bio = self._validate_scalar_param("Dec_Accl_bio", Dec_Accl_bio, ge=0.0)
        Q10_bio = self._validate_scalar_param("Q10_bio", Q10_bio, gt=1.0)
        TW = self._validate_array_param("TW", TW)

        if T_Max_bio <= T_Opt_bio:
            raise ValueError("T_Max_bio must be > T_Opt_bio")
        if Dec_Accl_bio < 0:
            raise ValueError("Dec_Accl_bio must be >= 0")
        if Max_Accl_bio < 0:
            raise ValueError("Max_Accl_bio must be >= 0")

        TW = np.asarray(TW, dtype=float)
        TCorr = np.zeros_like(TW, dtype=float)

        lnQ10 = np.log(Q10_bio)
        chunk_size = int(1e5)

        for i in range(0, TW.size, chunk_size):
            end = min(i + chunk_size, TW.size)
            T = TW[i:end]
            # Acclimation
            accl_mag = Max_Accl_bio * (1.0 - np.exp(-Dec_Accl_bio * np.abs(T - T_Adp_bio)))
            Acclimation = np.where(T < T_Adp_bio, -accl_mag, accl_mag)

            VT = ((T_Max_bio + Acclimation) - T) / (
                (T_Max_bio + Acclimation) - (T_Opt_bio + Acclimation))

            # AQUATOX temperature fit uses numerical temperature DIFFERENCES in deg C; 2, 40, 400 are fit
            # constants in that convention.
            WT = lnQ10 * ((T_Max_bio + Acclimation) - (T_Opt_bio + Acclimation))
            YT = lnQ10 * ((T_Max_bio + Acclimation) - (T_Opt_bio + Acclimation) + 2.0)
            XT = ((WT ** 2) * (1.0 + np.sqrt(1.0 + 40.0 / YT)) ** 2) / 400.0

            out = np.zeros_like(T, dtype=float)
            valid = VT > 0.0
            out[valid] = (VT[valid] ** XT[valid]) * np.exp(XT[valid] * (1.0 - VT[valid]))

            if np.any((out < 0.0) | (out > 1.0001)):
                bad = np.where((out < 0.0) | (out > 1.0001))[0]
                raise ValueError(
                    f"TCorr outside expected range at local indices {bad[:10].tolist()}")

            TCorr[i:end] = out

        return TCorr

    def calc_pHCorr(self, pH_min_bio, pH_max_bio, pH_water):
        ''' Correction for the effects of water pH on biodegradation
        A piecewise exponential limitation is applied outside the optimal pH range:

            pHCorr = exp(pH - pH_min_bio)    if pH < pH_min_bio
            pHCorr = 1                       if pH_min_bio <= pH <= pH_max_bio
            pHCorr = exp(pH_max_bio - pH)    if pH > pH_max_bio
        '''
        pH_min_bio = self._validate_scalar_param("pH_min_bio", pH_min_bio, ge=0.0, le=14.0)
        pH_max_bio = self._validate_scalar_param("pH_max_bio", pH_max_bio, ge=0.0, le=14.0)
        pH_water = self._validate_array_param("pH_water", pH_water, ge=0.0, le=14.0)

        if pH_min_bio > pH_max_bio:
            raise ValueError("pH_min_bio must be <= pH_max_bio")

        pHCorr = np.ones_like(pH_water)
        N = len(pH_water)
        chunk_size = int(1e5)
        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N) # Ensure last chunk fits correctly
            # Slice chunk
            pH_chunk = pH_water[i:end]
            # Compute pHCorr based on conditions
            pHCorr[i:end] = np.where(
                pH_chunk < pH_min_bio, np.exp(pH_chunk - pH_min_bio),  # Below range
                np.where(pH_chunk > pH_max_bio, np.exp(pH_max_bio - pH_chunk), 1))  # Above range & default to 1

            if np.any((pHCorr[i:end] < 0) | (pHCorr[i:end] > 1)):
                raise ValueError("pHCorr is not between 0 and 1")
            else:
                pass

        return pHCorr

    # Hydrolysis
    def calc_k_hydro_water(self, k_Acid, k_Base, k_Hydr_Uncat, pH_water):
        ''' Hydrolysis rate constant in water from acid-, base-, and uncatalyzed pathways.

                k_W_hydro = k_hy_Ac + k_hy_Base + k_Hydr_Uncat
            with:
                k_hy_Ac   = k_Acid * 10^(-pH)
                k_hy_Base = k_Base * 10^(pH - 14)
            where:
                k_Acid        = acid-catalyzed pseudo-second-order coefficient [L mol-1 h-1]
                k_Base        = base-catalyzed pseudo-second-order coefficient [L mol-1 h-1]
                k_Hydr_Uncat  = uncatalyzed first-order hydrolysis rate [1/h]
        '''
        # k_Acid and k_Base may be negative by design.
        # Negative values allow the pH-dependent acid/base terms to cancel
        # the uncatalyzed term at specific pH values. The final total rate is
        # clipped to >= 0 after summing the terms.
        k_Acid = self._validate_scalar_param("k_Acid", k_Acid)
        k_Base = self._validate_scalar_param("k_Base", k_Base)
        # Keep uncatalyzed hydrolysis non-negative
        k_Hydr_Uncat = self._validate_scalar_param("k_Hydr_Uncat", k_Hydr_Uncat, ge=0.0)

        pH_water = self._validate_array_param("pH_water", pH_water, ge=0.0, le=14.0)

        k_W_hydro = np.zeros_like(pH_water)

        if (k_Acid == 0 and k_Base == 0 and k_Hydr_Uncat == 0):
            logger.debug("k_Acid, k_Base, k_Hydr_Uncat are set to 0 1/h, therefore no hydolysis occurs in the water")
            return k_W_hydro
        else:
            logger.debug("k_Acid or k_Base or k_Hydr_Uncat are set != 0 1/h, therefore hydolysis occurs in the water")
            N = len(pH_water)  # Total number of elements
            chunk_size = int(1e5)
            for i in range(0, N, chunk_size):
                end = min(i + chunk_size, N)  # Ensure last chunk fits correctly
                # Slice chunk
                pH_chunk = pH_water[i:end]
                # Compute k_hy_Ac and k_hy_Base
                # pH-based 10**(-pH) and 10**(pH-14) are numerical [H+] and [OH-] in mol/L (1 M reference,
                # pKw=14).
                k_hy_Ac = k_Acid * 10**(-pH_chunk)
                k_hy_Base = k_Base * 10**(pH_chunk - 14)
                # Compute final k_W_hydro values
                k_W_hydro[i:end] = k_hy_Ac + k_hy_Base + k_Hydr_Uncat
                # Avoid setting negative values
                self._validate_array_param("Water hydrolysis rate before nonnegative constraint", k_W_hydro[i:end])
                k_W_hydro[i:end] = np.clip(k_W_hydro[i:end], 0, None)

        return k_W_hydro

    def calc_k_hydro_sed(self, k_Acid, k_Base, k_Hydr_Uncat, pH_sed):
        ''' Hydrolysis rate constant in sediments from acid-, base-, and uncatalyzed pathways.

                k_S_hydro = k_hy_Ac + k_hy_Base + k_Hydr_Uncat
            with:
                k_hy_Ac   = k_Acid * 10^(-pH_sed)
                k_hy_Base = k_Base * 10^(pH_sed - 14)
            where:
                k_Acid        = acid-catalyzed pseudo-second-order coefficient [L mol-1 h-1]
                k_Base        = base-catalyzed pseudo-second-order coefficient [L mol-1 h-1]
                k_Hydr_Uncat  = uncatalyzed first-order hydrolysis rate [1/h]
    '''
        # k_Acid and k_Base may be negative by design.
        # The final total hydrolysis rate is clipped to >= 0 after summing.
        k_Acid = self._validate_scalar_param("k_Acid", k_Acid)
        k_Base = self._validate_scalar_param("k_Base", k_Base)

        # Keep uncatalyzed hydrolysis non-negative
        k_Hydr_Uncat = self._validate_scalar_param("k_Hydr_Uncat", k_Hydr_Uncat, ge=0.0)

        pH_sed = self._validate_array_param("pH_sed", pH_sed, ge=0.0, le=14.0)

        k_S_hydro = np.zeros_like(pH_sed)

        if (k_Acid == 0 and k_Base == 0 and k_Hydr_Uncat == 0):
            logger.debug("k_Acid, k_Base, k_Hydr_Uncat are set to 0 1/h, therefore no hydolysis occurs in the sediments")
            return k_S_hydro
        else:
            logger.debug("k_Acid or k_Base or k_Hydr_Uncat are set != 0 1/h, therefore hydolysis occurs in the sediments")
            N = len(pH_sed)  # Total number of elements
            chunk_size = int(1e5)
            for i in range(0, N, chunk_size):
                end = min(i + chunk_size, N)  # Ensure last chunk fits correctly
                # Slice chunk
                pH_chunk = pH_sed[i:end]
                # Compute k_hy_Ac and k_hy_Base
                # Sediment pH rate uses implicit 1 mol/L standard state and pKw=14; output h^-1.
                k_hy_Ac = k_Acid * 10**(-pH_chunk)
                k_hy_Base = k_Base * 10**(pH_chunk - 14)
                # Compute final k_S_hydro values
                k_S_hydro[i:end] = k_hy_Ac + k_hy_Base + k_Hydr_Uncat
                # Avoid setting negative values
                self._validate_array_param("Sediment hydrolysis rate before nonnegative constraint", k_S_hydro[i:end])
                k_S_hydro[i:end] = np.clip(k_S_hydro[i:end], 0, None)

        return k_S_hydro

    #Photolysis
    def calc_ScreeningFactor(self, RadDistr, RadDistr0_ml, RadDistr0_bml,
                           WaterExt, ExtCoeffDOM, ExtCoeffSPM, ExtCoeffPHY,
                           C2PHYC, concDOC, concSPM, Conc_Phyto_water, Depth, MLDepth,
                           rho_water_kg_m3=None):
        """
        Screening factor for photolysis attenuation within the local water column.
            ScreeningFactor =
                (RadDistr / RadDistr0) *
                (1 - exp(-Extinct * Depth)) / (Extinct * Depth)
            with:
                Extinct = WaterExt
                        + ExtCoeffDOM * ConcDOM
                        + ExtCoeffSPM * concSPM
                        + ExtCoeffPHY * ConcPHYTO
        The factor combines:
        1) A radiance-distribution ratio
               RadDistr / RadDistr0
           where RadDistr0 is chosen according to depth regime:
               - mixed layer / epilimnion:     RadDistr0_ml
               - below mixed layer / hypolimnion: RadDistr0_bml
        2) A vertically averaged exponential attenuation term
               (1 - exp(-Extinct * Depth)) / (Extinct * Depth)
        """

        RadDistr = self._validate_scalar_param("RadDistr", RadDistr, gt=0.0)
        RadDistr0_ml = self._validate_scalar_param("RadDistr0_ml", RadDistr0_ml, gt=0.0)
        RadDistr0_bml = self._validate_scalar_param("RadDistr0_bml", RadDistr0_bml, gt=0.0)
        WaterExt = self._validate_scalar_param("WaterExt", WaterExt, ge=0.0)
        ExtCoeffDOM = self._validate_scalar_param("ExtCoeffDOM", ExtCoeffDOM, ge=0.0)
        ExtCoeffSPM = self._validate_scalar_param("ExtCoeffSPM", ExtCoeffSPM, ge=0.0)
        ExtCoeffPHY = self._validate_scalar_param("ExtCoeffPHY", ExtCoeffPHY, ge=0.0)
        C2PHYC = self._validate_scalar_param("C2PHYC", C2PHYC, gt=0.0)

        concDOC = self._validate_array_param("concDOC", concDOC, ge=0.0)
        concSPM = self._validate_array_param("concSPM", concSPM, ge=0.0)
        Conc_Phyto_water = self._validate_array_param("Conc_Phyto_water", Conc_Phyto_water, ge=0.0)
        # OpenDrift z is negative downward. Photolysis formulas need positive depth
        # measured downward from the sea surface.
        Depth = np.asarray(Depth, dtype=float)
        Depth = np.where(Depth < 0.0, -Depth, Depth)
        Depth = self._validate_array_param("Depth", Depth, ge=0.0)

        MLDepth = self._validate_array_param("MLDepth", MLDepth, ge=0.0)

        if not (concDOC.shape == concSPM.shape == Conc_Phyto_water.shape == Depth.shape == MLDepth.shape):
            raise ValueError("concDOC, concSPM, Conc_Phyto_water, Depth, and MLDepth must have the same shape")

        if RadDistr0_ml <= 0 or RadDistr0_bml <= 0:
            raise ValueError("RadDistr0_ml and RadDistr0_bml must be > 0")
        if RadDistr <= 0:
            raise ValueError("RadDistr must be > 0")

        # When called by the simulation, rho_water_kg_m3 is the already
        # selected per-element T/S density. Standalone calls use all active
        # elements and must supply matching-length concentration arrays.
        if rho_water_kg_m3 is None:
            T = self._env_array('sea_water_temperature', 10.0)
            S = self._env_array('sea_water_salinity', 34.0)
            rho_water_kg_m3 = self.sea_water_density(T=T, S=S)
        rho_w = np.asarray(rho_water_kg_m3, dtype=float)
        if (rho_w.shape != Depth.shape or
                np.any(~np.isfinite(rho_w) | (rho_w <= 0.0))):
            raise ValueError('Screening requires positive finite density [kg/m3] for each element')

        N = len(Depth)
        ScreeningFactor = np.ones_like(Depth, dtype=float)
        chunk_size = int(1e5)
        eps = 1e-30

        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N)

            Depth_chunk = np.abs(np.asarray(Depth[i:end], dtype=float))
            MLDepth_chunk = np.abs(np.asarray(MLDepth[i:end], dtype=float))
            concDOC_chunk = np.asarray(concDOC[i:end], dtype=float)
            concSPM_chunk = np.asarray(concSPM[i:end], dtype=float)
            Conc_Phyto_chunk = np.asarray(Conc_Phyto_water[i:end], dtype=float)
            # DOC [mmol C/kg] * 0.012 [g C/mmol] * rho [kg/m3]
            # / 0.526 [g C/g DOM] => g DOM/m3.
            ConcDOM = concDOC_chunk * 12e-3 * rho_w[i:end] / 0.526
            # Phyto [mmol C/m3]*1e-6 [mol C/L per mmol C/m3]*12.01 [g C/mol]/C2PHYC [g C/g biomass]*1000
            # [L/m3] -> g biomass/m3.
            ConcPHYTO = (((Conc_Phyto_chunk * 1e-6) * 12.01) / C2PHYC) * 1000.0  # g biomass / m3

            # Extinction coefficients are m2/g of their respective constituent; alpha is m^-1.
            Extinct = (WaterExt + (ExtCoeffDOM * ConcDOM) + (ExtCoeffSPM * concSPM_chunk)
                    + (ExtCoeffPHY * ConcPHYTO))
            Extinct = np.maximum(Extinct, 0.0)

            valid_depth = Depth_chunk > 0.0
            if np.any(valid_depth):
                RadDistr0 = np.where(Depth_chunk <= MLDepth_chunk,
                    RadDistr0_ml, RadDistr0_bml)

                x = Extinct[valid_depth] * Depth_chunk[valid_depth]

                safe_factor = np.ones_like(x)
                nz = np.abs(x) > eps
                safe_factor[nz] = -np.expm1(-x[nz]) / x[nz]

                sf = (RadDistr / RadDistr0[valid_depth]) * safe_factor

                idx = np.where(valid_depth)[0] + i
                ScreeningFactor[idx] = sf

                # Clip tiny numerical overshoots (or larger values) to 1 and log them
                too_high = ScreeningFactor[i:end] > 1.0
                if np.any(too_high):
                    if logger.isEnabledFor(logging.INFO):
                        n_high = int(np.sum(too_high))
                        max_high = float(np.nanmax(ScreeningFactor[i:end][too_high]))
                        logger.info(
                            "Clipping %s ScreeningFactor values > 1 to 1.0 "
                            "(max before clip: %s)",
                            n_high,
                            max_high,
                        )
                if np.any(ScreeningFactor[i:end] < 0):
                    raise ValueError("ScreeningFactor is negative")

                ScreeningFactor[i:end] = np.clip(ScreeningFactor[i:end], 0.0, 1.0)

        return ScreeningFactor

    def _solar_to_ly_day(self, solar):
        """
        Convert solar forcing to Langley per day [Ly/day].
        1) 'W_m2'
           Converts from W/m2 using: Solar_ly_day = Solar_W_m2 / 0.4843
               1 Ly/day = 0.4843 W/m2
        2) 'Ly_day'
           Input is already in Ly/day and is returned unchanged.
        """
        solar = np.asarray(solar, dtype=float)

        unit = self.get_config('chemical:transformations:solar_input_unit')
        if unit == 'W_m2':
            # 0.4843 has units (W/m2)/(Ly/day); conversion is NOT division by dimensionless factor.
            return solar / 0.4843
        elif unit == 'Ly_day':
            return solar
        else:
            raise ValueError(f"Unknown solar_input_unit: {unit!r}")

    def _photolysis_alpha(self, idx=None, rho_water_kg_m3=None):
        """
        Dynamic bulk light-extinction coefficient for photolysis. [1/m]

        The total extinction coefficient is computed as the sum of background water
        attenuation and constituent-specific contributions:
            Alpha = WaterExt
                  + ExtCoeffDOM * ConcDOM
                  + ExtCoeffSPM * concSPM
                  + ExtCoeffPHY * ConcPHYTO
        where:
            WaterExt    = background attenuation by pure water [1/m]
            ConcDOM     = dissolved organic matter concentration [g/m3]
            concSPM     = suspended particulate matter concentration [g/m3]
            ConcPHYTO   = phytoplankton biomass concentration [g/m3]
        """
        WaterExt = self.get_config('chemical:transformations:WaterExt')
        ExtCoeffDOM = self.get_config('chemical:transformations:ExtCoeffDOM')
        ExtCoeffSPM = self.get_config('chemical:transformations:ExtCoeffSPM')
        ExtCoeffPHY = self.get_config('chemical:transformations:ExtCoeffPHY')
        C2PHYC = self.get_config('chemical:transformations:C2PHYC')

        # DOC is mmol C/kg seawater; rho(T,S) is kg seawater/m3.
        concDOC = self._doc_mmolkg(idx)
        if rho_water_kg_m3 is None:
            T = self._env_array('sea_water_temperature', 10.0, idx=idx)
            S = self._env_array('sea_water_salinity', 34.0, idx=idx)
            rho_water_kg_m3 = self.sea_water_density(T=T, S=S)
        rho_w = np.asarray(rho_water_kg_m3, dtype=float)
        if (rho_w.shape != np.asarray(concDOC).shape or
                np.any(~np.isfinite(rho_w) | (rho_w <= 0.0))):
            raise ValueError('Photolysis requires positive finite local density [kg/m3]')
        # Same DOC [mmol C/kg] -> DOM [g/m3] conversion as screening, using local rho [kg/m3].
        ConcDOM = concDOC * 12e-3 * rho_w / 0.526  # g DOM/m3
        # SPM as g / m3
        concSPM = self._spm_g_m3(idx)
        # Phytoplankton input is mmol C / m3
        Conc_Phyto_water = self._env_array(
            'mole_concentration_of_phytoplankton_expressed_as_carbon_in_sea_water',
            0.0, idx=idx)
        # This is phytoplankton carbon mmol/m3 -> phytoplankton biomass g/m3; C2PHYC is g C/g biomass.
        ConcPHYTO = (((Conc_Phyto_water * 1e-6) * 12.01) / C2PHYC) * 1000.0  # g biomass / m3

        Alpha = (WaterExt + (ExtCoeffDOM * ConcDOM) + (ExtCoeffSPM * concSPM) + (ExtCoeffPHY * ConcPHYTO))

        return np.maximum(np.asarray(Alpha, dtype=float), 0.0)

    def calc_LightFactor(self, AveSolar, Solar_ly_day, Depth, MLDepth, Alpha):
        """
        Light factor for photolysis attenuation relative to a reference solar forcing.
            LightFactor = Solar0 / AveSolar
        where:
            AveSolar = reference average solar intensity [Ly/day]
            Solar0   = effective solar forcing reaching the top of the local segment

        The segment-top forcing is defined as:
        1) Epilimnion / unstratified water
               Solar0 = Solar_ly_day
        2) Hypolimnion (below mixed layer)
               Solar0 = Solar_ly_day * exp(-Alpha * MLDepth)
        where:
            Alpha   = bulk extinction coefficient [1/m]
            MLDepth = mixed-layer depth, used here as epilimnion thickness [m]
        """
        AveSolar = self._validate_scalar_param("AveSolar", AveSolar, gt=0.0)
        Solar_ly_day = self._validate_array_param("Solar_ly_day", Solar_ly_day, ge=0.0)
        Depth = np.asarray(Depth, dtype=float)
        Depth = np.where(Depth < 0.0, -Depth, Depth)
        Depth = self._validate_array_param("Depth", Depth, ge=0.0)
        MLDepth = self._validate_array_param("MLDepth", MLDepth, ge=0.0)

        Alpha = np.asarray(Alpha, dtype=float)
        if Alpha.ndim == 0:
            Alpha = np.full_like(Depth, float(Alpha))
        else:
            Alpha = self._validate_array_param("Alpha", Alpha, ge=0.0)

        if Solar_ly_day.shape != Depth.shape:
            raise ValueError("Solar_ly_day and Depth must have the same shape")
        if MLDepth.shape != Depth.shape:
            raise ValueError("MLDepth and Depth must have the same shape")
        if Alpha.shape != Depth.shape:
            raise ValueError("Alpha must be scalar or have the same shape as Depth")

        MLDepth = np.maximum(MLDepth, 0.0)
        Alpha = np.maximum(Alpha, 0.0)
        # epilimnion/unstratified -> Solar0 = Solar
        Solar0 = Solar_ly_day.copy()
        # particles below the mixed layer are treated as "hypolimnion"
        below_ml = Depth > MLDepth
        # hypolimnion -> Solar0 = Solar * exp(-Alpha * MaxZMix)
        # alpha[m^-1]*mixed-layer-depth[m] is dimensionless; both solar terms must use Ly/day.
        if np.any(below_ml):
            Solar0[below_ml] = Solar_ly_day[below_ml] * np.exp(
                -Alpha[below_ml] * MLDepth[below_ml])

        return Solar0 / AveSolar

    @staticmethod
    def _realized_mass_transfer(stored_mass, requested_sink):
        """Credit only mass actually removed from the representable particle state.

        This changes no kinetic rate: ``requested_sink`` is still computed by
        the original physical process. The returned sink is instead the exact
        difference between the stored before/after values, using float64
        accounting even if the live field is float32. No global dtype change.
        """
        before_raw = np.asarray(stored_mass)
        if before_raw.dtype not in (np.dtype('float32'), np.dtype('float64')):
            raise ValueError('Chemical mass storage must be float32 or float64')
        before = np.asarray(before_raw, dtype=np.float64)
        requested = np.asarray(requested_sink, dtype=np.float64)
        if requested.shape != before.shape:
            raise ValueError('Chemical mass transfer has inconsistent shape')
        if (np.any(~np.isfinite(before)) or np.any(before < 0) or
                np.any(~np.isfinite(requested)) or np.any(requested < 0)):
            raise ValueError('Chemical mass transfer has nonfinite or negative input')
        proposed_after = np.maximum(before - np.minimum(requested, before), 0.0)
        stored_after = np.asarray(proposed_after, dtype=before_raw.dtype)
        realized = before - np.asarray(stored_after, dtype=np.float64)
        if np.any(realized < 0):
            raise ValueError('Chemical mass transfer unexpectedly increased mass')
        return stored_after, realized

    def _ensure_cumulative_sink_precision(self, names):
        """Keep only credited ChemicalDrift sinks float64 (not OpenDrift state)."""
        for name in names:
            if not hasattr(self.elements, name):
                continue
            current = np.asarray(getattr(self.elements, name))
            if current.dtype == np.dtype('float32'):
                setattr(self.elements, name, current.astype(np.float64).copy())

    def assert_degradation_balance(self, degraded_now, W, S, check_single_mech=False):
        """Common consistency checks for both degradation modes (cumulative-only).
        Checks:
          1) computed degraded_now equals computed (water+sediment) split for this step
          2) stored cumulative mass_degraded equals stored cumulative (water+sediment)
          3) if check_single_mech and Save_single_degr_mass: cumulative mechanisms sum equals cumulative degraded
        """
        # 1) computed step totals
        degraded_step_sum = float(degraded_now.sum())
        degraded_step_ws_sum = float(degraded_now[W].sum() + degraded_now[S].sum())
        assert np.isclose(degraded_step_sum, degraded_step_ws_sum, rtol=1e-5, atol=1e-8), \
            "Computed degraded_now is inconsistent with computed water+sediment split"
        # 2) stored cumulative totals
        stored_tot_sum = float(self.elements.mass_degraded.sum())
        stored_ws_sum = float(self.elements.mass_degraded_water.sum() + self.elements.mass_degraded_sediment.sum())
        assert np.isclose(stored_tot_sum, stored_ws_sum, rtol=1e-5, atol=1e-8), \
            "Inconsistent cumulative mass_degraded vs (water+sediment)"
        # 3) single-mechanism checks (cumulative)
        if not (check_single_mech and self.get_config('chemical:transformations:Save_single_degr_mass') is True):
            return

        mech_sum = 0.0

        # Hydrolysis
        if self.get_config('chemical:transformations:Hydrolysis'):
            assert hasattr(self.elements, "mass_hydrolyzed")
            assert hasattr(self.elements, "mass_hydrolyzed_water")
            assert hasattr(self.elements, "mass_hydrolyzed_sediment")

            hyd = float(self.elements.mass_hydrolyzed.sum())
            hyd_ws = float(self.elements.mass_hydrolyzed_water.sum() + self.elements.mass_hydrolyzed_sediment.sum())
            assert np.isclose(hyd, hyd_ws, rtol=1e-5, atol=1e-8), \
                "Inconsistent sum of hydrolyzed mass: total vs (water+sediment)"
            mech_sum += hyd
        # Biodegradation
        if self.get_config('chemical:transformations:Biodegradation'):
            assert hasattr(self.elements, "mass_biodegraded")
            assert hasattr(self.elements, "mass_biodegraded_water")
            assert hasattr(self.elements, "mass_biodegraded_sediment")

            bio = float(self.elements.mass_biodegraded.sum())
            bio_ws = float(self.elements.mass_biodegraded_water.sum() + self.elements.mass_biodegraded_sediment.sum())
            assert np.isclose(bio, bio_ws, rtol=1e-5, atol=1e-8), \
                "Inconsistent sum of biodegraded mass: total vs (water+sediment)"
            mech_sum += bio
        # Photodegradation (water-only)
        if self.get_config('chemical:transformations:Photodegradation'):
            if hasattr(self.elements, "mass_photodegraded"):
                mech_sum += float(self.elements.mass_photodegraded.sum())

        # Mechanisms reconstruct total degraded (cumulative)
        assert np.isclose(stored_tot_sum, mech_sum, rtol=1e-5, atol=1e-8), \
            "Inconsistent sum: cumulative degraded vs (enabled mechanisms)"

    ###########################################################################
    # Main transformation-loss functions
    ###########################################################################

    def _degradation_rate_fraction(self, mechanism_per_hour, total_per_second):
        """Mechanism share of a total rate, with zero share for zero total rate.

        Convert h^-1 to s^-1 before division. A positive denominator must not
        be raised to a numerical floor: that loses mass from slow mechanisms.
        """
        # Convert the mechanism rate h^-1 -> s^-1 before taking the dimensionless mechanism share.
        rate, total = np.broadcast_arrays(
            np.asarray(mechanism_per_hour, dtype=float) / 3600.0,
            np.asarray(total_per_second, dtype=float))
        if np.any(~np.isfinite(rate) | ~np.isfinite(total) | (rate < 0) | (total < 0)):
            raise ValueError('Degradation rates must be finite and non-negative.')
        share = np.divide(rate, total, out=np.zeros_like(total), where=total > 0)
        return np.clip(share, 0.0, 1.0)

    def degradation(self):
        """
        Apply chemical mass loss by degradation.
        Two degradation modes are supported:

        1) OverallRateConstants
           Uses a single effective first-order decay rate in water and sediment:
               k_W_tot = ln(2) / t12_W_tot
               k_S_tot = ln(2) / t12_S_tot
           corrected for temperature by Arrhenius scaling:
               k_fin = k_tot * tempcorr(...)
           degraded mass over dt:
               degraded = mass * (1 - exp(-k_fin * dt))

        Water degradation applies to: LMM, humic colloid
        Sediment degradation applies to: srev, ssrev, sburied, sirrev
        An optional burial slowdown factor can reduce degradation in buried sediment.

        2) SingleRateConstants
           Computes separate contributions from:
               - biodegradation
               - photodegradation
               - hydrolysis
           Water-column rate:
               k_W_fin = (k_W_bio + k_W_photo + k_W_hydro) / 3600
           Sediment rate:
               k_S_fin = (k_S_bio + k_S_hydro) / 3600
           degraded mass:
               degraded = mass * (1 - exp(-k_fin * dt))
           Optional bookkeeping stores mechanism-specific degraded masses.

        Elements with very small remaining mass are deactivated when:
            mass < (mass + mass_degraded + mass_volatilized) / 500
        If mass_checks is enabled, internal balance checks are applied.
        """
        # Optional sediment-O2 diagnostics are dense per-element arrays. Reset
        # them every degradation call so particles that leave the sediment do
        # not retain values from the previous timestep.
        self._reset_sediment_oxygen_diagnostics()
        self._reset_degradation_diagnostics()

        if self.get_config('chemical:transformations:degradation') is True:

            if self.get_config('chemical:transformations:degradation_mode') == 'OverallRateConstants':

                logger.debug('Calculating overall degradation using overall rate constants')
                degraded_now = np.zeros(self.num_elements_active())

                # Degradation in the water
                k_W_tot = -np.log(0.5) / (self.get_config('chemical:transformations:t12_W_tot') * (60 * 60))  # (1/s)
                Tref_kWt = self.get_config('chemical:transformations:Tref_kWt')
                DH_kWt = self.get_config('chemical:transformations:DeltaH_kWt')

                W = np.zeros(self.num_elements_active(), dtype=bool)
                if hasattr(self, 'num_lmm'):
                    W |= (self.elements.specie == self.num_lmm)
                if hasattr(self, 'num_humcol'):
                    W |= (self.elements.specie == self.num_humcol)
                idx_W = np.flatnonzero(W)
                W_deg = idx_W.size > 0

                if W_deg:
                    TW = self._env_array('sea_water_temperature', 10.0, idx=idx_W)
                    # if np.any(TW==0):
                    #     TW[TW==0]=np.median(TW)
                    #     logger.debug("Temperature in degradation was 0, set to median value")

                    k_W_fin = k_W_tot * self.tempcorr("Arrhenius", DH_kWt, TW, Tref_kWt)
                    self._validate_array_param("Overall water degradation rate", k_W_fin, ge=0.0)

                    degraded_now[W] = np.minimum(self.elements.mass[W],
                        self.elements.mass[W] * (-np.expm1(-k_W_fin * self.time_step.total_seconds())))
                    # avoid degrading more mass than present

                # Degradation in the sediments
                k_S_tot = -np.log(0.5) / (
                    self.get_config('chemical:transformations:t12_S_tot') * (60 * 60))  # (1/s)
                Tref_kSt = self.get_config('chemical:transformations:Tref_kSt')
                DH_kSt = self.get_config('chemical:transformations:DeltaH_kSt')

                # Sediment degradation applies to the active sediment layer (srev/ssrev)
                # and (if enabled) the buried sediment compartment.
                S = np.zeros(self.num_elements_active(), dtype=bool)
                if hasattr(self, 'num_srev'):
                    S |= (self.elements.specie == self.num_srev)
                if hasattr(self, 'num_ssrev'):
                    S |= (self.elements.specie == self.num_ssrev)
                if hasattr(self, 'num_sburied'):
                    S |= (self.elements.specie == self.num_sburied)
                if hasattr(self, 'num_sirrev'):
                    S |= (self.elements.specie == self.num_sirrev)

                dry_sediment = self._confirmed_dry_sediment_mask(cached=True)
                S &= ~dry_sediment
                idx_S = np.flatnonzero(S)
                S_deg = idx_S.size > 0

                if S_deg:
                    TS = self._sediment_bottom_water_array('sea_water_temperature', 10.0, idx=idx_S)

                    k_S_fin = k_S_tot * self.tempcorr("Arrhenius", DH_kSt, TS, Tref_kSt)
                    self._validate_array_param("Overall sediment degradation rate", k_S_fin, ge=0.0)

                    # Apply slower degradation to buried sediments due to anoxic conditions
                    ssrev_slow_deg = self.get_config('chemical:transformations:ssrev_slow_deg_factor')
                    if ssrev_slow_deg < 1:
                        if ssrev_slow_deg < 0:
                            ssrev_slow_deg = 0.0

                        # Apply the slowdown to the buried sediment compartment
                        if hasattr(self, 'num_sburied'):
                            S_is_buried = (self.elements.specie[S] == self.num_sburied)
                            k_S_fin[S_is_buried] *= ssrev_slow_deg
                        else:
                            # Backward compatibility (older setups used ssrev as buried)
                            # S_is_buried = (self.elements.specie[S] == self.num_ssrev)
                            # k_S_fin[S_is_buried] *= ssrev_slow_deg
                            pass

                    self._validate_array_param("Overall sediment degradation rate", k_S_fin, ge=0.0)
                    degraded_now[S] = np.minimum(self.elements.mass[S],
                        self.elements.mass[S] * (-np.expm1(-k_S_fin * self.time_step.total_seconds()))
                        )  # avoid degrading more mass than present

                if W_deg or S_deg:
                    updated_mass, degraded_now = self._realized_mass_transfer(
                        self.elements.mass, degraded_now)
                    self._ensure_cumulative_sink_precision(
                        ('mass_degraded','mass_degraded_water','mass_degraded_sediment'))
                    self.elements.mass_degraded_water[W] += degraded_now[W]
                    self.elements.mass_degraded_sediment[S] += degraded_now[S]

                    self.elements.mass_degraded += degraded_now
                    self.elements.mass[:] = updated_mass

                    self.deactivate_elements(
                        ~dry_sediment & (self.elements.mass <
                        (self.elements.mass + self.elements.mass_degraded + self.elements.mass_volatilized) / 500),
                        reason='removed')

                if self.get_config("chemical:transformations:mass_checks"):
                    # Consistency checks (overall mode)
                    self.assert_degradation_balance(degraded_now, W, S, check_single_mech=False)

            elif self.get_config('chemical:transformations:degradation_mode') == 'SingleRateConstants':
                # Calculations here are for single process degradation including
                # biodegradation, photodegradation, and hydrolysys
                logger.debug('Calculating single degradation rates in water')

                Photo_degr = self.get_config('chemical:transformations:Photodegradation')
                Bio_degr = self.get_config('chemical:transformations:Biodegradation')
                Hydro_degr = self.get_config('chemical:transformations:Hydrolysis')

                degraded_now = np.zeros(self.num_elements_active())

                # Only "dissolved" and "DOC" elements will degrade in the water column
                W = np.zeros(self.num_elements_active(), dtype=bool)
                if hasattr(self, 'num_lmm'):
                    W |= (self.elements.specie == self.num_lmm)
                if hasattr(self, 'num_humcol'):
                    W |= (self.elements.specie == self.num_humcol)
                idx_W = np.flatnonzero(W)

                # All elements in the active sediment layer will degrade (srev/ssrev),
                # and (if enabled) the buried sediment compartment as well.
                S = np.zeros(self.num_elements_active(), dtype=bool)
                if hasattr(self, 'num_srev'):
                    S |= (self.elements.specie == self.num_srev)
                if hasattr(self, 'num_ssrev'):
                    S |= (self.elements.specie == self.num_ssrev)
                if hasattr(self, 'num_sburied'):
                    S |= (self.elements.specie == self.num_sburied)
                if hasattr(self, 'num_sirrev'):
                    S |= (self.elements.specie == self.num_sirrev)
                dry_sediment = self._confirmed_dry_sediment_mask(cached=True)
                S &= ~dry_sediment
                idx_S = np.flatnonzero(S)

                W_deg = idx_W.size > 0
                S_deg = idx_S.size > 0
                save_deg_diag = self._save_degradation_diagnostics()

                k_Photo = self.get_config('chemical:transformations:k_Photo')
                k_DecayMax_water = self.get_config('chemical:transformations:k_DecayMax_water')
                k_DecayMax_sediment = self._resolved_sediment_aerobic_biodegradation_rate()
                k_Anaerobic_water = self.get_config('chemical:transformations:k_Anaerobic_water')

                # Water and sediment have independent aerobic endpoints. The
                # shared anaerobic endpoint can activate either compartment.
                water_bio_rate_enabled = (
                    Bio_degr is True and (
                        k_DecayMax_water > 0.0 or k_Anaerobic_water > 0.0
                    )
                )
                sediment_bio_rate_enabled = (
                    Bio_degr is True and (
                        k_DecayMax_sediment > 0.0 or k_Anaerobic_water > 0.0
                    )
                )
                any_bio_rate_enabled = (
                    water_bio_rate_enabled or sediment_bio_rate_enabled
                )
                if sediment_bio_rate_enabled and S_deg:
                    active = S.copy()
                    if hasattr(self, 'num_sburied'):
                        active &= self.elements.specie != self.num_sburied
                    kept = self._remove_unavailable_sediment_oxygen_inputs(
                        np.flatnonzero(active))
                    if not np.all(kept):
                        # Local removal also compacts the environment and caches.
                        # Rebuild all degradation selections before using them.
                        W, S = W[kept], S[kept]
                        dry_sediment = dry_sediment[kept]
                        degraded_now = degraded_now[kept]
                        idx_W, idx_S = np.flatnonzero(W), np.flatnonzero(S)
                        W_deg, S_deg = bool(idx_W.size), bool(idx_S.size)
                        if not self.num_elements_active():
                            return

                if (save_deg_diag and Bio_degr is True and W_deg
                        and not water_bio_rate_enabled):
                    # Both water biodegradation endpoints are zero. The final
                    # rate is known to be zero; unevaluated factors remain NaN.
                    self._store_degradation_diagnostics(
                        idx_W, {'k_bio_water': np.zeros(idx_W.size)}
                    )

                if k_Photo == 0:
                    logger.debug(
                        "k_Photo is set to 0 1/h, therefore no photodegradation occurs"
                    )
                    if save_deg_diag and Photo_degr is True and W_deg:
                        # The final photolysis rate is known without evaluating
                        # light/extinction factors. Leave unevaluated factors NaN.
                        self._store_degradation_diagnostics(
                            idx_W, {'k_photo_water': np.zeros(idx_W.size)}
                        )

                if Bio_degr is True:
                    # This helper uses logger.debug only. No warning/error is
                    # raised when anaerobic degradation exceeds aerobic degradation.
                    self._debug_biodegradation_rate_regime(
                        k_DecayMax_water, k_Anaerobic_water, k_DecayMax_sediment,
                    )

                if k_Anaerobic_water == 0:
                    logger.debug(
                        "k_Anaerobic_water is set to 0 1/h, therefore no biodegradation occurs at O2 = 0"
                    )
                if W_deg or S_deg:
                    Tref_kWt = self.get_config('chemical:transformations:Tref_kWt')
                    DH_kWt = self.get_config('chemical:transformations:DeltaH_kWt')
                    Tref_kSt = self.get_config('chemical:transformations:Tref_kSt')
                    DH_kSt = self.get_config('chemical:transformations:DeltaH_kSt')

                    if any_bio_rate_enabled:
                        HalfSatO_w = self.get_config('chemical:transformations:HalfSatO_w')
                        HalfSatO_s = self.get_config('chemical:transformations:HalfSatO_s')
                        T_Max_bio = self.get_config('chemical:transformations:T_Max_bio')
                        T_Opt_bio = self.get_config('chemical:transformations:T_Opt_bio')
                        T_Adp_bio = self.get_config('chemical:transformations:T_Adp_bio')
                        Max_Accl_bio = self.get_config('chemical:transformations:Max_Accl_bio')
                        Dec_Accl_bio = self.get_config('chemical:transformations:Dec_Accl_bio')
                        Q10_bio = self.get_config('chemical:transformations:Q10_bio')
                        pH_min_bio = self.get_config('chemical:transformations:pH_min_bio')
                        pH_max_bio = self.get_config('chemical:transformations:pH_max_bio')
                        # 31.9988e-3 g/mmol converts environmental mmol O2/m3 to g O2/m3.
                        Ox_water = (
                            self._env_array(
                                'mole_concentration_of_dissolved_molecular_oxygen_in_sea_water',
                                225.0,  # mmol/m3 O2; keep local fallback consistent with required_variables
                                idx=idx_W,
                            )
                            if W_deg else np.empty(0, dtype=float)
                        ) * 31.9988e-3  # mmol/m3 -> g/m3 O2

                    if Hydro_degr is True:
                        k_Acid = self.get_config('chemical:transformations:k_Acid')
                        k_Base = self.get_config('chemical:transformations:k_Base')
                        k_Hydr_Uncat = self.get_config('chemical:transformations:k_Hydr_Uncat')
                        if (k_Acid <= 0 and k_Base <= 0 and k_Hydr_Uncat == 0):
                            logger.debug("k_Acid, k_Base, and k_Hydr_Uncat are set to 0 1/h, therefore no hydrolysis occurs")

                # Water-column degradation
                if W_deg:
                    TW = self._env_array('sea_water_temperature', 10.0, idx=idx_W)
                    # if np.any(TW==0):
                    #     TW[TW==0]=np.median(TW)
                    #     logger.debug("Temperature in degradation was 0, set to median value")

                    if Photo_degr is True and k_Photo > 0:
                        RadDistr = self.get_config('chemical:transformations:RadDistr')
                        RadDistr0_ml = self.get_config('chemical:transformations:RadDistr0_ml')
                        RadDistr0_bml = self.get_config('chemical:transformations:RadDistr0_bml')
                        WaterExt = self.get_config('chemical:transformations:WaterExt')
                        ExtCoeffDOM = self.get_config('chemical:transformations:ExtCoeffDOM')
                        ExtCoeffSPM = self.get_config('chemical:transformations:ExtCoeffSPM')
                        ExtCoeffPHY = self.get_config('chemical:transformations:ExtCoeffPHY')
                        C2PHYC = self.get_config('chemical:transformations:C2PHYC')
                        AveSolar = self.get_config('chemical:transformations:AveSolar')
                        Solar_radiation = self._env_array('solar_irradiance', 241.0, idx=idx_W)
                        Solar_ly_day = self._solar_to_ly_day(Solar_radiation)
                        # Reuse one per-element T/S density vector for both
                        # photolysis optical paths, to keep their DOC basis equal.
                        S_photo = self._env_array('sea_water_salinity', 34.0, idx=idx_W)
                        rho_photo = np.asarray(self.sea_water_density(T=TW, S=S_photo), dtype=float)
                        Alpha = self._photolysis_alpha(idx_W, rho_water_kg_m3=rho_photo)
                        # Concentration of phytoplankton in the water column (mmol_C/m3)
                        Conc_Phyto_water = self._env_array('mole_concentration_of_phytoplankton_expressed_as_carbon_in_sea_water',
                            0.0, idx=idx_W)
                        # Concentration of SPM (g/m3)
                        concSPM = self._spm_g_m3(idx_W)
                        # Mixed Layer depth (m)
                        MLDepth = self._env_array('ocean_mixed_layer_thickness', 50.0, idx=idx_W)
                        # Effective photic mixing thickness is bounded by the current
                        # physically wet water column, as for source-qualified
                        # generated DOC/SPM profiles. Real reader 3D values remain
                        # unmodified; only mixed-layer classification is capped.
                        MLDepth = self._effective_mld_for_generated_profile(MLDepth, idx=idx_W)
                        # Depth of element below sea surface (m).
                        # OpenDrift z is negative downward, so convert z -> positive depth.

                        Depth = np.maximum(-self._z_array(idx_W), 0.0)  # positive depth from surface
                        # Concentration of DOC (mmol[C]/Kg)
                        concDOC = self._doc_mmolkg(idx_W)

                    if water_bio_rate_enabled or Hydro_degr is True:
                        # pH water
                        pH_water = self._env_array('sea_water_ph_reported_on_total_scale',
                            8.1, idx=idx_W)


                    # Calculate correction factors for degradation rates.
                    # Water photolysis and hydrolysis share the same Arrhenius
                    # correction; calculate it lazily so the original short-
                    # circuit behavior and dependency evaluation are preserved.
                    water_arrhenius_factor = None

                    if water_bio_rate_enabled:
                        # Direct aerobic/anaerobic interpolation [1/h]. The
                        # optional return exposes the exact Monod interpolation
                        # weight without duplicating the production calculation.
                        if save_deg_diag:
                            k_W_bio_oxygen, bio_oxygen_weight = (
                                self.calc_DO_biodegradation_rate(
                                    HalfSatO_w=HalfSatO_w,
                                    k_Anaerobic_water=k_Anaerobic_water,
                                    k_Aerobic=k_DecayMax_water,
                                    Ox=Ox_water,
                                    return_weight=True,
                                )
                            )
                        else:
                            k_W_bio_oxygen = self.calc_DO_biodegradation_rate(
                                HalfSatO_w=HalfSatO_w,
                                k_Anaerobic_water=k_Anaerobic_water,
                                k_Aerobic=k_DecayMax_water,
                                Ox=Ox_water,
                            )
                            bio_oxygen_weight = None

                        bio_pH_factor = self.calc_pHCorr(
                            pH_min_bio, pH_max_bio, pH_water,
                        )
                        bio_temperature_factor = self.calc_TCorr(
                            T_Max_bio, T_Opt_bio, T_Adp_bio,
                            Max_Accl_bio, Dec_Accl_bio, Q10_bio, TW,
                        )
                        k_W_bio = k_W_bio_oxygen * bio_pH_factor
                        k_W_bio = k_W_bio * bio_temperature_factor
                        self._validate_array_param("Water biodegradation rate", k_W_bio, ge=0.0)

                        if save_deg_diag:
                            self._store_degradation_diagnostics(
                                idx_W,
                                {
                                    'bio_oxygen_weight_water': bio_oxygen_weight,
                                    'k_bio_water_oxygen': k_W_bio_oxygen,
                                    'bio_pH_factor_water': bio_pH_factor,
                                    'bio_temperature_factor_water': bio_temperature_factor,
                                    'k_bio_water': k_W_bio,
                                },
                            )
                    else:
                        k_W_bio = np.zeros_like(TW)

                    if Photo_degr is True and k_Photo > 0:
                        photo_light_factor = self.calc_LightFactor(
                            AveSolar=AveSolar, Solar_ly_day=Solar_ly_day,
                            Depth=Depth, MLDepth=MLDepth, Alpha=Alpha,
                        )
                        photo_screening_factor = self.calc_ScreeningFactor(
                            RadDistr, RadDistr0_ml, RadDistr0_bml, WaterExt,
                            ExtCoeffDOM, ExtCoeffSPM, ExtCoeffPHY, C2PHYC,
                            concDOC, concSPM, Conc_Phyto_water, Depth, MLDepth,
                            rho_water_kg_m3=rho_photo,
                        )
                        # Photolysis k_Photo has units h^-1; light, screening and temperature factors are
                        # dimensionless.
                        k_W_photo = k_Photo * photo_light_factor
                        k_W_photo = k_W_photo * photo_screening_factor
                        if water_arrhenius_factor is None:
                            water_arrhenius_factor = self.tempcorr(
                                "Arrhenius", DH_kWt, TW, Tref_kWt
                            )
                        k_W_photo = k_W_photo * water_arrhenius_factor
                        self._validate_array_param("Water photodegradation rate", k_W_photo, ge=0.0)

                        if save_deg_diag:
                            self._store_degradation_diagnostics(
                                idx_W,
                                {
                                    'photo_extinction_coefficient': Alpha,
                                    'photo_light_factor': photo_light_factor,
                                    'photo_screening_factor': photo_screening_factor,
                                    'degr_arrhenius_factor_water': water_arrhenius_factor,
                                    'k_photo_water': k_W_photo,
                                },
                            )
                    else:
                        k_W_photo = np.zeros_like(TW)

                    if Hydro_degr is True:
                        k_W_hydro_pretemp = self.calc_k_hydro_water(
                            k_Acid, k_Base, k_Hydr_Uncat, pH_water
                        )
                        if water_arrhenius_factor is None:
                            water_arrhenius_factor = self.tempcorr(
                                "Arrhenius", DH_kWt, TW, Tref_kWt
                            )
                        k_W_hydro = k_W_hydro_pretemp * water_arrhenius_factor
                        self._validate_array_param("Water hydrolysis rate", k_W_hydro, ge=0.0)

                        if save_deg_diag:
                            self._store_degradation_diagnostics(
                                idx_W,
                                {
                                    'k_hydro_water_pretemp': k_W_hydro_pretemp,
                                    'degr_arrhenius_factor_water': water_arrhenius_factor,
                                    'k_hydro_water': k_W_hydro,
                                },
                            )
                    else:
                        k_W_hydro = np.zeros_like(TW)

                    # All mechanism rates here are h^-1 until division by 3600; mass loss is ug times
                    # unitless survival fraction.
                    k_W_fin = (k_W_bio + k_W_hydro + k_W_photo) / (60 * 60)  # 1/h -> 1/s
                    self._validate_array_param("Water combined degradation rate", k_W_fin, ge=0.0)
                    k_W_fin_sum = self._validate_scalar_param("Water aggregate degradation rate", np.sum(k_W_fin), ge=0.0)

                    if k_W_fin_sum > 0:
                        degraded_now[W] = np.minimum(self.elements.mass[W],
                            self.elements.mass[W] * (-np.expm1(-k_W_fin * self.time_step.total_seconds())))
                else:
                    k_W_bio = 0
                    k_W_hydro = 0
                    k_W_photo = 0
                    k_W_fin = 0
                    k_W_fin_sum = 0

                # Sediment degradation
                if S_deg:
                    TS = self._sediment_bottom_water_array('sea_water_temperature', 10.0, idx=idx_S)
                    sediment_arrhenius_factor = None
                    # if np.any(TS==0):
                    #     TS[TS==0]=np.median(TS)
                    #     logger.debug("Temperature in degradation was 0, set to median value")

                    if sediment_bio_rate_enabled or Hydro_degr is True:
                        # pH sediments
                        pH_sed = self._env_array('pH_sediment', 6.9, idx=idx_S)

                    if sediment_bio_rate_enabled:
                        # The aerobic sediment endpoint was resolved independently
                        # from the water-column endpoint above. The anaerobic
                        # endpoint remains the shared configured value.

                        # Build one sediment-O2 array aligned with idx_S.
                        # Active sediment uses the selected reduced-order oxygen
                        # model. Buried sediment is forced to exactly O2 = 0.
                        S_is_buried = np.zeros(idx_S.size, dtype=bool)
                        if hasattr(self, 'num_sburied'):
                            S_is_buried = (
                                self.elements.specie[idx_S] == self.num_sburied
                            )
                        S_is_active = ~S_is_buried

                        Ox_sed_mmol_m3 = np.zeros(idx_S.size, dtype=float)
                        sed_bio_weight = np.zeros(idx_S.size, dtype=float)
                        save_o2_diag = self._save_sediment_oxygen_diagnostics()

                        if np.any(S_is_active):
                            idx_S_active = idx_S[S_is_active]
                            # The profile diagnostics are also the compact
                            # representation needed to integrate the nonlinear
                            # Monod response. Compute them even when they are not
                            # written to output.
                            active_oxygen, active_o2_diag = (
                                self.calculate_active_sediment_oxygen(
                                    idx_S_active,
                                    return_diagnostics=True,
                                )
                            )
                            active_weight = self._active_sediment_biodegradation_weight(
                                active_oxygen, active_o2_diag, HalfSatO_s
                            )
                            Ox_sed_mmol_m3[S_is_active] = active_oxygen
                            sed_bio_weight[S_is_active] = active_weight
                            if save_o2_diag:
                                self._store_sediment_oxygen_diagnostics(
                                    idx_S_active, active_o2_diag
                                )

                        if save_o2_diag:
                            # sed_o2_used remains the active-layer mean O2
                            # concentration. The nonlinear biodegradation weight
                            # is stored separately. Buried sediment receives zero
                            # for both quantities.
                            self._store_sediment_oxygen_diagnostics(
                                idx_S,
                                {
                                    'sed_o2_used': Ox_sed_mmol_m3,
                                    'sed_o2_biodegradation_weight': sed_bio_weight,
                                },
                            )

                        # Apply the depth-averaged Monod weight directly. This is
                        # not equivalent to applying Monod kinetics to mean O2.
                        k_S_bio = (
                            sed_bio_weight * k_DecayMax_sediment
                            + (1.0 - sed_bio_weight) * k_Anaerobic_water
                        )

                        k_S_bio = k_S_bio * self.calc_pHCorr(
                            pH_min_bio, pH_max_bio, pH_sed,
                        )
                        if sediment_arrhenius_factor is None:
                            sediment_arrhenius_factor = self.tempcorr(
                                "Arrhenius", DH_kSt, TS, Tref_kSt,
                            )
                        k_S_bio = k_S_bio * sediment_arrhenius_factor
                        self._validate_array_param("Sediment biodegradation rate", k_S_bio, ge=0.0)

                        if save_deg_diag:
                            self._store_degradation_diagnostics(
                                idx_S,
                                {
                                    'degr_arrhenius_factor_sediment': sediment_arrhenius_factor,
                                },
                            )

                    else:
                        k_S_bio = np.zeros_like(TS)

                    if Hydro_degr is True:
                        k_S_hydro_pretemp = self.calc_k_hydro_sed(
                            k_Acid, k_Base, k_Hydr_Uncat, pH_sed
                        )
                        if sediment_arrhenius_factor is None:
                            sediment_arrhenius_factor = self.tempcorr(
                                "Arrhenius", DH_kSt, TS, Tref_kSt
                            )
                        k_S_hydro = k_S_hydro_pretemp * sediment_arrhenius_factor
                        self._validate_array_param("Sediment hydrolysis rate", k_S_hydro, ge=0.0)

                        if save_deg_diag:
                            self._store_degradation_diagnostics(
                                idx_S,
                                {
                                    'k_hydro_sediment_pretemp': k_S_hydro_pretemp,
                                    'degr_arrhenius_factor_sediment': sediment_arrhenius_factor,
                                    'k_hydro_sediment': k_S_hydro,
                                },
                            )
                    else:
                        k_S_hydro = np.zeros_like(TS)

                    k_S_fin = (k_S_bio + k_S_hydro) / (60 * 60)   # from 1/h to 1/s
                    self._validate_array_param("Sediment combined degradation rate", k_S_fin, ge=0.0)
                    k_S_fin_sum = self._validate_scalar_param("Sediment aggregate degradation rate", k_S_fin.sum(), ge=0.0)

                    if k_S_fin_sum > 0:
                        degraded_now[S] = np.minimum(self.elements.mass[S],
                            self.elements.mass[S] * (-np.expm1(-k_S_fin * self.time_step.total_seconds())))
                else:
                    k_S_bio = 0
                    k_S_hydro = 0
                    k_S_fin = 0
                    k_S_fin_sum = 0

                # The physical rate was evaluated above. Subcategory sinks
                # and cumulative totals must use the increment actually
                # removed from the representable remaining-mass field.
                if (k_S_fin_sum > 0) or (k_W_fin_sum > 0):
                    updated_mass, degraded_now = self._realized_mass_transfer(
                        self.elements.mass, degraded_now)
                    self._ensure_cumulative_sink_precision(
                        self._CHECKPOINT_MASS_FIELDS[1:])

                # Save single-mechanism masses
                if bool(self.get_config('chemical:transformations:Save_single_degr_mass')):
                    k_W_photo_fraction = 0
                    k_W_bio_fraction = 0
                    k_S_bio_fraction = 0
                    k_W_hydro_fraction = 0
                    k_S_hydro_fraction = 0

                    if Photo_degr is True and k_Photo > 0:
                        missing = [name for name in ['mass_photodegraded'] if not hasattr(self.elements, name)]
                        if missing:
                            raise RuntimeError(
                                'Save_single_degr_mass and Photo_degr are True, but these element variables are missing: '
                                + ', '.join(missing)
                            )
                        if np.sum(k_W_photo) > 0:
                            photo_degraded_now = np.zeros(self.num_elements_active())
                            k_W_photo_fraction = self._degradation_rate_fraction(k_W_photo, k_W_fin)
                            photo_degraded_now[W] = degraded_now[W] * k_W_photo_fraction

                            if W_deg:
                                self.elements.mass_photodegraded[W] += photo_degraded_now[W]

                    if any_bio_rate_enabled:
                        missing = [name for name in ['mass_biodegraded', 'mass_biodegraded_water', 'mass_biodegraded_sediment',] if not hasattr(self.elements, name)]
                        if missing:
                            raise RuntimeError(
                                'Save_single_degr_mass and Bio_degr are True, but these element variables are missing: '
                                + ', '.join(missing)
                            )
                        if np.sum(k_W_bio) > 0 or np.sum(k_S_bio) > 0:
                            bio_degraded_now = np.zeros(self.num_elements_active())
                            if np.sum(k_W_bio) > 0:
                                k_W_bio_fraction = self._degradation_rate_fraction(k_W_bio, k_W_fin)

                                bio_degraded_now[W] = degraded_now[W] * k_W_bio_fraction
                            if np.sum(k_S_bio) > 0:
                                k_S_bio_fraction = self._degradation_rate_fraction(k_S_bio, k_S_fin)

                                bio_degraded_now[S] = degraded_now[S] * k_S_bio_fraction

                            if W_deg:
                                self.elements.mass_biodegraded[W] += bio_degraded_now[W]
                                self.elements.mass_biodegraded_water[W] += bio_degraded_now[W]
                            if S_deg:
                                self.elements.mass_biodegraded[S] += bio_degraded_now[S]
                                self.elements.mass_biodegraded_sediment[S] += bio_degraded_now[S]

                    if Hydro_degr is True:
                        missing = [name for name in ['mass_hydrolyzed', 'mass_hydrolyzed_water', 'mass_hydrolyzed_sediment',] if not hasattr(self.elements, name)]
                        if missing:
                            raise RuntimeError(
                                'Save_single_degr_mass and Hydro_degr are True, but these element variables are missing: '
                                + ', '.join(missing)
                            )
                        if np.sum(k_W_hydro) > 0 or np.sum(k_S_hydro) > 0:
                            hydro_degraded_now = np.zeros(self.num_elements_active())
                            if np.sum(k_W_hydro) > 0:
                                k_W_hydro_fraction = self._degradation_rate_fraction(k_W_hydro, k_W_fin)

                                hydro_degraded_now[W] = degraded_now[W] * k_W_hydro_fraction
                            if np.sum(k_S_hydro) > 0:
                                k_S_hydro_fraction = self._degradation_rate_fraction(k_S_hydro, k_S_fin)

                                hydro_degraded_now[S] = degraded_now[S] * k_S_hydro_fraction

                            if W_deg:
                                self.elements.mass_hydrolyzed[W] += hydro_degraded_now[W]
                                self.elements.mass_hydrolyzed_water[W] += hydro_degraded_now[W]
                            if S_deg:
                                self.elements.mass_hydrolyzed[S] += hydro_degraded_now[S]
                                self.elements.mass_hydrolyzed_sediment[S] += hydro_degraded_now[S]

                    total_W_fraction = (k_W_photo_fraction + k_W_bio_fraction + k_W_hydro_fraction)
                    assert np.all(total_W_fraction <= 1.0 + 1e-6), "Degradation fractions in water exceed 100%"
                    total_S_fraction = (k_S_bio_fraction + k_S_hydro_fraction)
                    assert np.all(total_S_fraction <= 1.0 + 1e-6), "Degradation fractions in sediments exceed 100%"

                # Apply total degraded mass
                if (k_S_fin_sum > 0) or (k_W_fin_sum > 0):
                    self.elements.mass_degraded += degraded_now
                    if W_deg:
                        self.elements.mass_degraded_water[W] += degraded_now[W]
                    if S_deg:
                        self.elements.mass_degraded_sediment[S] += degraded_now[S]

                    # Store exactly the after-mass used in realized sink accounting.
                    self.elements.mass[:] = updated_mass

                    self.deactivate_elements(
                        ~dry_sediment & (self.elements.mass <
                        (self.elements.mass + self.elements.mass_degraded + self.elements.mass_volatilized) / 500),
                        reason='removed')

                if self.get_config("chemical:transformations:mass_checks"):
                    # Consistency checks (single-mechanism mode)
                    self.assert_degradation_balance(degraded_now, W, S, check_single_mech=True)

    def volatilization(self):
        """
            Volatilization is currently applied only to dissolved LMM elements located
            within a positive-thickness mixed layer.
            1) Restrict to:
                   specie == LMM
                   depth <= mixed_layer_depth
            2) Compute Henry constant
               a) If Henry is provided directly:
                      Henry(T) from enthalpy correction
               b) Otherwise estimate from vapor pressure and solubility:
                      Henry ~ Vpress(T) / Solub(T) * MolWt / 101325
            3) Compute neutral / volatilizable fraction
               depending on dissociation mode:
                   nondiss   -> 1
                   acid      -> fraction of neutral HA
                   base      -> fraction of neutral B
                   amphoteric  -> neutral fraction only
            4) Compute water-side transfer coefficient:
                   MTCw = (9e-4 + 7.2e-6 * wind^3) * (MolWtCO2 / MolWt)^0.25 * Undiss_n
            5) Compute air-side transfer coefficient:
                   MTCa = MTCaH2O * (MolWtH2O / MolWt)^(1/3)
            6) Convert Henry constant to dimensionless air-water partitioning:
                   HenryLaw = Henry * (1 + 0.01143*S) / (R * T_K)
            7) Combine air- and water-side resistances:
                   MTCvol = 1 / (1/MTCw + 1/(MTCa * HenryLaw))    [cm/s]
            8) Convert to first-order volatilization rate:
                   K_vol = 0.01 * MTCvol / Thick * volatile_fraction [1/s]
               The fixed volatile fraction scales the rate each timestep; it
               is not a separately tracked reservoir or lifetime loss limit.
               With sea ice reduction enabled, multiply K_vol by the open-water
               fraction before time integration. Finite ice fractions are clipped
               to [0, 1]; missing/nonfinite values use the open-water default.
            9) Volatilized mass over dt:
                   volatilized = mass * (1 - exp(-K_vol * dt))
            """
        if self.get_config('chemical:transformations:volatilization') is not True:
            return

        volatile_fraction = self._validate_scalar_param(
            'chemical:transformations:volatile_fraction',
            self.get_config('chemical:transformations:volatile_fraction'), ge=0.0, le=1.0)
        # Nonvolatile compounds need no mixed-layer or Henry inputs.
        if volatile_fraction == 0.0:
            return

        # Volatilization is currently defined only for dissolved LMM
        if not hasattr(self, 'num_lmm'):
            return

        lmm = self.elements.specie == self.num_lmm
        if not np.any(lmm):
            return
        self._remove_unavailable_water_column_geometry(lmm)
        idx_lmm = np.flatnonzero(self.elements.specie == self.num_lmm)
        if idx_lmm.size == 0:
            return

        mixedlayerdepth_all = np.asarray(
            self._env_array('ocean_mixed_layer_thickness', 50.0, idx=idx_lmm),
            dtype=float)
        if (mixedlayerdepth_all.shape != idx_lmm.shape or
                np.any(~np.isfinite(mixedlayerdepth_all)) or
                np.any(mixedlayerdepth_all < 0.0)):
            raise ValueError('Volatilization requires finite nonnegative mixed-layer depth')

        # Positive wet H=h+eta, with reader-provenance checks. In shallow water,
        # mixing cannot extend below the seabed. Fail closed for dry/invalid cells.
        H = np.asarray(self._instantaneous_water_depth(
            idx=idx_lmm,
            require_physical_bathymetry=True,
            require_surface_height=bool(
                self.get_config('drift:water_column_stretching')
            )), dtype=float)
        if H.shape != idx_lmm.shape or np.any(~np.isfinite(H) | (H <= 0.0)):
            raise ValueError('Volatilization requires positive wet instantaneous depth')
        Hmix = np.minimum(mixedlayerdepth_all, H)

        # Both eligibility and the rate denominator use the same Hmix.
        z_lmm = np.asarray(self.elements.z[idx_lmm], dtype=float)
        if np.any(~np.isfinite(z_lmm)):
            raise ValueError('Volatilization requires finite particle depth')
        in_mixed_layer = ((-z_lmm <= Hmix) & (Hmix > 0.0))
        if not np.any(in_mixed_layer):
            return

        idx = idx_lmm[in_mixed_layer]

        # Local environmental values only for the selected elements
        Thick = Hmix[in_mixed_layer]  # m
        T = self._env_array('sea_water_temperature', 10.0, idx=idx)     # degC
        S = self._env_array('sea_water_salinity', 34.0, idx=idx)
        pH_water = self._env_array('sea_water_ph_reported_on_total_scale', 8.1, idx=idx)

        x_wind = self._env_array('x_wind', 0.0, idx=idx)
        y_wind = self._env_array('y_wind', 0.0, idx=idx)
        wind = np.hypot(x_wind, y_wind)

        MolWtCO2 = 44.009
        MolWtH2O = 18.015
        MolWt = self.get_config('chemical:transformations:MolWt')

        diss = self.get_config('chemical:transformations:dissociation')

        pKa_acid = self.get_config('chemical:transformations:pKa_acid')
        if pKa_acid < 0 and diss in ['amphoteric', 'acid']:
            raise ValueError("pKa_acid must be positive")

        pKa_base = self.get_config('chemical:transformations:pKa_base')
        if pKa_base < 0 and diss in ['amphoteric', 'base']:
            raise ValueError("pKa_base must be positive")

        if diss == 'amphoteric' and abs(pKa_acid - pKa_base) < 2:
            raise ValueError("pKa_base and pKa_acid must differ of at least two units")

        Vp = self.get_config('chemical:transformations:Vpress')
        Tref_Vp = self.get_config('chemical:transformations:Tref_Vpress')
        DH_Vp = self.get_config('chemical:transformations:DeltaH_Vpress')

        Slb = self.get_config('chemical:transformations:Solub')
        Tref_Slb = self.get_config('chemical:transformations:Tref_Solub')
        DH_Slb = self.get_config('chemical:transformations:DeltaH_Solub')

        H0 = self.get_config('chemical:transformations:Henry')  # atm m3/mol
        # Configured Henry uses Tref_Henry [deg C], not the solubility reference temperature.
        Tref_H0 = self.get_config('chemical:transformations:Tref_Henry')

        R = 8.206e-05  # (atm m3)/(mol K)
        # Henry constant
        if H0 < 0:
            if Vp > 0 and Slb > 0:
                logger.debug("Henry constant calculated from Vp and Slb")
                # Vp[Pa]/Solub[g/m3]*MW[g/mol] is Pa m3/mol; /101325 Pa/atm gives atm m3/mol.
                Henry = (
                    (Vp * self.tempcorr("Arrhenius", DH_Vp, T, Tref_Vp)) /
                    (Slb * self.tempcorr("Arrhenius", DH_Slb, T, Tref_Slb))
                ) * MolWt / 101325.0  # atm m3 mol-1
            else:
                raise ValueError("Vp, Slb, and Henry not specified")
        else:
            logger.debug("Henry constant calculated from chemical:transformations:Henry")
            DH_H0 = self.get_config('chemical:transformations:DeltaH_Henry')
            Henry = H0 * self.tempcorr("Arrhenius", DH_H0, T, Tref_H0)

        # Fraction in volatilizable neutral/undissociated form
        if diss == 'nondiss':
            Undiss_n = np.ones_like(pH_water)
        elif diss == 'acid':
            Undiss_n = 1.0 / (1.0 + 10.0 ** (pH_water - pKa_acid))
        elif diss == 'base':
            # Neutral base B is the volatilizing form; pKa_base is pKa of BH+
            Undiss_n = 1.0 - (1.0 / (1.0 + 10.0 ** (pH_water - pKa_base)))
        elif diss == 'amphoteric':
            # Neutral fraction only; zwitterion ignored as in the original implementation
            Undiss_n = 1.0 / (1.0 + 10.0 ** (pH_water - pKa_acid) + 10.0 ** (pKa_base - pH_water))
        else:
            raise ValueError(f"Unknown dissociation mode: {diss!r}")

        # Water-side mass transfer coefficient
        # Schwarzenbach et al., 2016 Eq. (19-20)
        # Wind fit expects U10 in m/s and returns water-side velocity in cm/s; coefficients carry units.
        MTCw = (((9e-4) + (7.2e-6 * wind ** 3)) * (MolWtCO2 / MolWt) ** 0.25) * Undiss_n

        # Air-side mass transfer coefficient
        # Schwarzenbach et al., 2016 Eq. (19-17)(19-18)(19-19)
        Sca_H2O = 0.62
        # Air-side empirical wind fit expects U10 in m/s and returns cm/s; coefficients are dimensional.
        MTCaH2O = (0.1+ wind * (6.1 + 0.63 * wind) ** 0.5
            / (13.3 * (Sca_H2O ** 0.5) + (6.1e-4 + (6.3e-5) * wind) ** -0.5 - 5.0
            + 1.25 * np.log(Sca_H2O)))
        MTCa = MTCaH2O * (MolWtH2O / MolWt) ** (1.0 / 3.0)

        # Overall volatilization mass transfer coefficient
        # Henry/(R*T) is dimensionless; empirical 0.01143 is per PSU of salinity.
        HenryLaw = Henry * (1.0 + 0.01143 * S) / (R * (T + 273.15))
        HenryLaw = np.maximum(HenryLaw, 1e-30)

        # Water-side and air-side mass transfer speeds are both cm/s; H_dimless has no unit.
        MTCvol = 1.0 / (1.0 / np.maximum(MTCw, 1e-30) +
            1.0 / np.maximum(MTCa * HenryLaw, 1e-30))  # cm/s

        # Multiply 0.01 m/cm to convert MTCvol cm/s to m/s; divide by water thickness m => s^-1.
        K_volatilization = 0.01 * MTCvol / Thick  # 1/s
        K_volatilization *= volatile_fraction
        if self.get_config('chemical:transformations:volatilization_sea_ice'):
            ice_fraction = self._env_array('sea_ice_area_fraction', 0.0, idx=idx)
            # Keep the existing missing-data policy and reduce the rate before
            # its exponential integration; do not scale the integrated mass loss.
            open_water_fraction = 1.0 - np.clip(
                np.nan_to_num(ice_fraction, nan=0.0), 0.0, 1.0)
            K_volatilization *= open_water_fraction

        dt = self.time_step.total_seconds()
        mass_local = np.asarray(self.elements.mass[idx], dtype=float)

        volatilized_now_local = np.minimum(mass_local,
            mass_local * (-np.expm1(-K_volatilization * dt)))

        # Preserve the original physical transfer rate, but credit the
        # cumulative sink with the actual stored before/after mass difference.
        updated_mass, volatilized_now_local = self._realized_mass_transfer(
            self.elements.mass[idx], volatilized_now_local)
        self._ensure_cumulative_sink_precision(('mass_volatilized',))
        self.elements.mass_volatilized[idx] += volatilized_now_local
        self.elements.mass[idx] = updated_mass

        dry_sediment = self._confirmed_dry_sediment_mask(cached=True)
        self.deactivate_elements(~dry_sediment & (self.elements.mass <
            (self.elements.mass + self.elements.mass_degraded + self.elements.mass_volatilized) / 500.0),
            reason='removed')

    ###########################################################################
    # Runtime post-seeding map updates
    ###########################################################################

    def _resolve_new_sediment_diameter(self):
        """Resolve the internal -1 sediment-size sentinel before physical processes.

        Only negative sediment diameters are resolved from local mapped/configured bed
        d50. Already positive sediment/transported diameters are preserved exactly.
        Any sediment element that remains non-finite or non-positive is a hard error.
        """
        if not hasattr(self, 'environment'):
            return
        sediment_species = [getattr(self, a) for a in ('num_srev','num_ssrev','num_sirrev','num_sburied') if hasattr(self,a)]
        if not sediment_species:
            return
        specie = np.asarray(self.elements.specie, dtype=int)
        sedmask = np.isin(specie, sediment_species)
        if not np.any(sedmask):
            return
        diameter = np.asarray(self.elements.diameter, dtype=float)
        unresolved = sedmask & (diameter < 0.0)
        if np.any(unresolved):
            idx = np.flatnonzero(unresolved)
            resolved = np.asarray(self._local_bed_d50(idx=idx), dtype=float).ravel()
            if resolved.size != idx.size or np.any(~np.isfinite(resolved) | (resolved <= 0.0)):
                raise ValueError('Could not resolve positive sediment carrier diameter from local bed d50')
            self.elements.diameter[idx] = resolved
        final = np.asarray(self.elements.diameter, dtype=float)
        bad = sedmask & (~np.isfinite(final) | (final <= 0.0))
        if np.any(bad):
            raise ValueError(
                'Sediment carrier diameter must be resolved to a finite positive value before physics')

    def _apply_mapped_fOC_to_new_elements(self):
        """
        Seeding can occur before self.environment exists, so elements are initially
        assigned fallback f_OC values in seed_elements() using:
          - chemical:transformations:fOC_SPM   for particle-family species
          - chemical:transformations:fOC_sed   for sediment-family species

        This helper replaces those fallback values with local mapped/configured values
        as soon as readers/environment are available.

        The update is applied only once, using:
            age_seconds <= one time step
        as the one-shot condition for "first update after seeding".

        Particle family species:
          - Particle reversible
          - Particle slowly reversible
          - Particle irreversible
        Sediment family species:
          - Sediment reversible
          - Sediment slowly reversible
          - Sediment buried
          - Sediment irreversible

        Values are taken from:
          - self._local_particle_fOC(idx=...)
          - self._local_sediment_fOC(idx=...)
        These helpers already handle:
          - mapped f_OC when available at runtime
          - configured fallbacks when maps are absent/invalid
        """
        import numpy as np

        # Environment/readers may not exist during seeding; this helper is runtime-only.
        if not hasattr(self, 'environment'):
            return
        ages = np.asarray(self.elements.age_seconds, dtype=float)
        dt_s = float(abs(self.time_step.total_seconds()))
        eps = 1e-9

        if logger.isEnabledFor(logging.DEBUG) and ages.size > 0:
            logger.debug(
                "self.elements.age_seconds: mean [%s] min [%s] max [%s]",
                float(ages.mean()), float(ages.min()), float(ages.max()),
            )
        # One-shot trigger: elements at their first runtime update
        newmask = np.asarray(ages <= dt_s + eps, dtype=bool)
        if not np.any(newmask):
            return

        name_to_idx = {name: i for i, name in enumerate(self.name_species)}
        particle_names = {
            "Particle reversible",
            "Particle slowly reversible",
            "Particle irreversible",
        }
        sediment_names = {
            "Sediment reversible",
            "Sediment slowly reversible",
            "Sediment buried",
            "Sediment irreversible",
        }
        particle_idx = {name_to_idx[n] for n in particle_names if n in name_to_idx}
        sediment_idx = {name_to_idx[n] for n in sediment_names if n in name_to_idx}

        if particle_idx:
            partmask = newmask & np.isin(self.elements.specie, list(particle_idx))
            if np.any(partmask):
                ii = np.flatnonzero(partmask)
                self.elements.f_OC[ii] = self._local_particle_fOC(ii)
        if sediment_idx:
            sedmask = newmask & np.isin(self.elements.specie, list(sediment_idx))
            if np.any(sedmask):
                ii = np.flatnonzero(sedmask)
                self.elements.f_OC[ii] = self._local_sediment_fOC(ii)

    def _refresh_postmix_native_transport_at_current_depth(self, before_z):
        """Refresh only proven stale native 3D currents after vertical mixing.

        Mixing consumes its full depth profiles in native OpenDrift. Later
        horizontal and vertical advection consume scalar particle-current caches;
        these are read again ONLY for moving particles whose z changed and for
        qualified 3D current readers, not for all environmental fields.
        """
        if before_z is None:
            return 0
        n = int(self.num_elements_active())
        if not n:
            return 0
        now_z = np.asarray(self.elements.z, dtype=float)
        old_z = np.asarray(before_z, dtype=float)
        if old_z.shape != (n,) or now_z.shape != (n,):
            raise RuntimeError('Postmix transport depth arrays are misaligned')
        changed = ((np.abs(now_z - old_z) > 1e-10) &
                   (np.asarray(self.elements.moving) == 1))
        if not np.any(changed):
            return 0
        if np.any(~np.isfinite(now_z[changed])):
            raise ValueError('Nonfinite postmix current-sampling depth')
        mgr = self.env
        names = []
        for name in ('x_sea_water_velocity', 'y_sea_water_velocity',
                     'upward_sea_water_velocity'):
            if not hasattr(self.environment, name):
                raise RuntimeError(f'Missing cached postmix current {name}')
            reader_keys = tuple(mgr.priority_list.get(name, ()))
            if not reader_keys:
                continue  # unchanged declared fallback/constant
            kinds = []
            for reader_key in reader_keys:
                reader = mgr.readers.get(reader_key)
                if reader is None:
                    raise RuntimeError(f'Missing postmix current reader {reader_key}')
                kind, why = self._classify_doc_spm_reader(reader, name)
                kinds.append(kind)
                # Physical water-side sampling is the reader's responsibility;
                # nominal z coordinate extrema are not generic validity gates.
                if kind == '3D':
                    pass
                elif kind != '2D':
                    raise RuntimeError(f'Unqualified postmix {name} reader: {why}')
            if len(set(kinds)) != 1:
                raise RuntimeError(f'Mixed-dimensionality postmix {name} readers')
            if kinds[0] == '3D':
                names.append(name)
        if not names:
            return 0
        idx = np.flatnonzero(changed)
        attrs = ('last_environment_provenance',
                 'last_environment_profile_provenance',
                 'last_environment_provenance_sources',
                 'last_environment_source_available', 'last_environment_invalid')
        prior = {key:dict(getattr(mgr,key,{})) for key in attrs}
        previous_time = getattr(mgr, 'last_environment_provenance_time', None)
        replacements = {}
        bad_particles = np.zeros(n, dtype=bool)
        try:
            vals, _, missing = mgr.get_environment(
                names, self.time,
                lon=np.asarray(self.elements.lon,dtype=float)[idx],
                lat=np.asarray(self.elements.lat,dtype=float)[idx],
                z=now_z[idx], element_ID=np.asarray(self.elements.ID)[idx])
            missing = np.broadcast_to(np.asarray(missing,dtype=bool), (idx.size,))
            observed = mgr.get_last_environment_provenance(copy=True)
            for name in names:
                a = np.ma.asarray(vals[name],dtype=float).filled(np.nan)
                prov = observed.get(name)
                if a.shape != (idx.size,) or prov is None or np.shape(prov) != (idx.size,):
                    raise RuntimeError(f'Invalid postmix current shape/provenance: {name}')
                prov = np.asarray(prov,dtype=np.uint8)
                reject = missing | ~np.isfinite(a) | (prov != mgr.PROVENANCE_READER)
                bad_particles[idx] |= reject
                original = np.ma.asarray(getattr(self.environment,name),dtype=float)
                old_prov = prior['last_environment_provenance'].get(name)
                if original.shape != (n,) or old_prov is None or np.shape(old_prov) != (n,):
                    raise RuntimeError(f'Missing old postmix current provenance: {name}')
                replacement = original.copy()
                good = idx[~reject]
                replacement[good] = a[~reject]
                merged_prov = np.asarray(old_prov,dtype=np.uint8).copy()
                merged_prov[good] = prov[~reject]
                replacements[name] = (replacement, merged_prov)
        finally:
            for key, value in prior.items():
                setattr(mgr,key,value)
            mgr.last_environment_provenance_time = previous_time
        # All fields validated before modifying the model cache.
        for name,(values,codes) in replacements.items():
            getattr(self.environment,name)[:] = values
            prior['last_environment_provenance'][name] = codes
        mgr.last_environment_provenance = prior['last_environment_provenance']
        if np.any(bad_particles):
            self._deactivate_particle_local(bad_particles, reason='missing_data')
        return (idx.size - np.count_nonzero(bad_particles)) * len(replacements)

    def interact_with_seafloor(self):
        """Do not apply the base seafloor lift to source-confirmed DRY cells.

        The native base lift computes z=-(h+eta); H<=0 can make z positive
        *before* ChemicalDrift.update() applies existing coastline handling.
        Preserve the original (unmodified) depth in dry cells so the original
        ChemicalDrift wet/dry policy can strand/rollback at its normal point.
        For wet/unknown cells, the native base handler is exactly unchanged.
        No arbitrary -1mm correction or coastline-policy override is made.
        """
        if (self.num_elements_active() and
                self.get_config('drift:water_column_stretching') and
                self.get_config('general:seafloor_action') == 'lift_to_seafloor'):
            ids = np.asarray(self.elements.ID, dtype=np.int64)
            previous_z = np.asarray(self.elements.z, dtype=float).copy()
            states, _ = self._temporary_dry_coastline_states(
                np.asarray(self.elements.lon, dtype=float),
                np.asarray(self.elements.lat, dtype=float), previous_z,
                ids, cached=True, allow_static_land=True)
            dry = (states == 0) & (previous_z <= 0.0)
            if np.any(dry):
                super().interact_with_seafloor()
                self.elements.z[dry] = previous_z[dry]
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug('Seafloor lifting suppressed for sediment in confirmed dry cells '
                                   'time=%s IDs=%s original_z=%s', self.time,
                                   ids[dry].tolist(), previous_z[dry].tolist())
                return
        return super().interact_with_seafloor()

    def _record_terminal_particle_state(self, mask, event_time=None, validate_only=False):
        """Save real deactivated element state in the existing native result buffer.

        OpenDrift normally buffers elements *before* ChemicalDrift.update().
        Immediate local removal would otherwise leave their last exported
        status 'active'. Use the first existing output slot at/after the event:
        the end of the current update by default, or an explicit native event
        time for final-time boundary evaluation and retirement. Do not extend timestamps.
        """
        result = getattr(self, 'result', None)
        if result is None:
            return  # Pre-run local unit tests have no initialized native buffer.
        mask = np.asarray(mask, dtype=bool)
        ids = np.asarray(self.elements.ID, dtype=np.int64)
        if mask.shape != ids.shape:
            raise RuntimeError('Terminal output mask misaligned with active particle IDs')
        if not np.any(mask):
            return
        statuses = np.asarray(self.elements.status)[mask]
        if not validate_only and (np.any(statuses == 0) or np.any(~np.isfinite(statuses))):
            raise RuntimeError('Terminal particle records require inactive statuses')
        target = np.datetime64(self.time + self.time_step if event_time is None else event_time)
        slots = np.asarray(result.coords['time'].values, dtype='datetime64[ns]')
        available = slots[slots >= target] if self.time_step.total_seconds() > 0 else slots[slots <= target][::-1]
        if not available.size or 'status' not in result:
            raise RuntimeError('No native output buffer slot for terminal inactive statuses')
        stamp = available[0]
        labels = ids[mask]
        updates = {}
        for var in result.data_vars:
            if 'trajectory' not in result[var].dims or 'time' not in result[var].dims:
                continue
            for source in (self.elements, getattr(self, 'environment', None)):
                values = getattr(source, var, None)
                if values is None:
                    continue
                if (source is self.elements and var in self.elements.variables and
                        np.shape(values) in ((), (1,))):
                    values = np.broadcast_to(values, (ids.size,))
                if np.shape(values) != (ids.size,):
                    raise RuntimeError('Terminal output field misaligned with particle IDs: ' + var)
                updates[var] = np.asarray(values)[mask]
                break
        if not np.all(np.isin(labels, result.trajectory.values)):
            raise RuntimeError('Terminal particle IDs missing from trajectory output buffer')
        prior_status = np.asarray(result.status.sel(trajectory=labels).values)
        if np.any(np.isfinite(prior_status) & (prior_status != 0)):
            raise RuntimeError('Terminal record already exists for particle ID')
        if validate_only:
            return
        for var, values in updates.items():
            result[var].loc[{'time': stamp, 'trajectory': labels}] = values

    def _deactivate_particle_local(self, invalid, reason, event_time=None):
        """Deactivate affected IDs using OpenDrift and keep live caches aligned.

        Remove inactive elements through the existing OpenDrift lifecycle and
        keep environmental arrays and sampling caches aligned with surviving IDs.
        """
        n = int(self.num_elements_active())
        invalid = np.asarray(invalid, dtype=bool)
        if invalid.shape != (n,):
            raise ValueError('Local deactivation mask does not match active IDs')
        status = np.asarray(self.elements.status)
        if status.shape != (n,):
            raise RuntimeError('Local status array misaligned')
        invalid = invalid & (status == 0)
        kept = ~(invalid | (status != 0))
        if np.all(kept):
            return kept
        ids = np.asarray(self.elements.ID, dtype=np.int64)
        if ids.shape != (n,) or len(np.unique(ids)) != n:
            raise RuntimeError('Invalid active particle-ID alignment')
        old = getattr(self, 'environment_previous', None)
        if old is not None and 'trajectory' in old.sizes:
            if (int(old.sizes['trajectory']) != n or
                    not np.array_equal(np.asarray(old.trajectory.values), ids)):
                raise RuntimeError('Previous environment and active IDs misaligned')
        for key in self.elements.variables:
            if np.shape(getattr(self.elements, key)) not in ((), (1,), (n,)):
                raise RuntimeError('Local element field misaligned: ' + key)
        if np.shape(self.environment) != (n,):
            raise RuntimeError('Local environment misaligned')
        for key, value in (getattr(self, 'environment_profiles', None) or {}).items():
            if key != 'z' and (np.ndim(value) != 2 or np.shape(value)[1] != n):
                raise RuntimeError('Local environment profile misaligned: ' + key)
        self.env.filter_last_environment_provenance(kept, validate_only=True)
        for attr in ('_seabed_environment_values', '_seabed_environment_provenance',
                     '_sediment_bottom_water_values', '_sediment_bottom_water_provenance'):
            for key, value in (getattr(self, attr, None) or {}).items():
                if np.shape(value) != (n,):
                    raise RuntimeError('Local cache misaligned: ' + attr + '/' + key)
        self._record_terminal_particle_state(~kept, event_time=event_time, validate_only=True)
        logger.warning('Particle-local deactivation %s: IDs=%s',
                       reason, ids[invalid].tolist())
        if os.environ.get('CHEMDRIFT_LOCAL_DEACTIVATION_DIAGNOSTIC') == '1':
            import inspect
            caller = inspect.currentframe().f_back.f_code.co_name
            logger.warning('Particle deactivation details time=%s caller=%s reason=%s '
                           'id=%s lon=%s lat=%s z=%s specie=%s',
                           self.time, caller, reason, ids[invalid].tolist(),
                           np.asarray(self.elements.lon)[invalid].tolist(),
                           np.asarray(self.elements.lat)[invalid].tolist(),
                           np.asarray(self.elements.z)[invalid].tolist(),
                           np.asarray(self.elements.specie)[invalid].tolist())
            # Source values and per-field provenance expose missing-versus-
            # fallback decisions without weakening any deactivation threshold.
            try:
                codes = self.env.get_last_environment_provenance(copy=True)
                for name in ('sea_floor_depth_below_sea_level', 'sea_surface_height',
                             'sea_floor_current_stress', 'sea_floor_wave_stress',
                             'x_sea_water_velocity', 'y_sea_water_velocity'):
                    values = getattr(self.environment, name, None)
                    if values is not None and np.shape(values) == (n,):
                        source_code = codes.get(name) if isinstance(codes, dict) else None
                        prov = (np.asarray(source_code)[invalid].tolist()
                                if source_code is not None and np.shape(source_code) == (n,)
                                else None)
                        logger.warning('Environmental source diagnostic %s IDs=%s values=%s provenance=%s',
                                       name, ids[invalid].tolist(),
                                       np.asarray(values)[invalid].tolist(), prov)
            except Exception as exc:
                logger.warning('Optional environmental source diagnostics unavailable: %s', exc)
        self.deactivate_elements(invalid, reason=reason)
        # BaseModel removes every nonzero status, including earlier marks.
        # Use that same survivor mask for history, caches and callers.
        kept = np.asarray(self.elements.status) == 0
        self._record_terminal_particle_state(~kept, event_time=event_time)
        self.remove_deactivated_elements()
        if old is not None and 'trajectory' in old.sizes:
            self.environment_previous = old.isel(
                trajectory=np.flatnonzero(kept)).copy(deep=True)
        # Existing sampling caches are keyed by active element order.
        for attr in ('_seabed_environment_values',
                     '_seabed_environment_provenance',
                     '_sediment_bottom_water_values',
                     '_sediment_bottom_water_provenance'):
            cache = getattr(self, attr, None)
            if isinstance(cache, dict):
                for key, value in cache.items():
                    cache[key] = np.asarray(value)[kept].copy()
        return kept

    def _water_column_geometry_rejections(self, selection=None, *,
                                          require_surface_height=True):
        """Classify local missing/invalid geometry without changing active indices."""
        n = int(self.num_elements_active())
        selected = np.asarray(self.elements.status) == 0
        if selected.shape != (n,):
            raise RuntimeError('Water-column geometry status shape mismatch')
        if selection is not None:
            selection = np.asarray(selection, dtype=bool)
            if selection.shape != (n,):
                raise RuntimeError('Water-column geometry selection shape mismatch')
            selected &= selection
        missing = np.zeros(n, dtype=bool)
        invalid = np.zeros(n, dtype=bool)
        if not np.any(selected):
            return missing, invalid
        geometry = []
        for name, fallback in (('sea_floor_depth_below_sea_level', 10000.0),
                               ('sea_surface_height', 0.0)):
            vals = np.asarray(self._env_array(name, fallback), dtype=float)
            if vals.shape != (n,):
                raise RuntimeError(f'Unqualified water-column geometry {name}')
            geometry.append(vals)
            missing |= selected & ~np.isfinite(vals)
            if name == 'sea_floor_depth_below_sea_level' or require_surface_height:
                used = self._environment_fallback_used_mask(name)
                if used is None or np.shape(used) != (n,):
                    raise RuntimeError(f'Unqualified water-column geometry/provenance {name}')
                missing |= selected & np.asarray(used, dtype=bool)
        depth = geometry[0] + geometry[1]
        invalid = selected & ~missing & (~np.isfinite(depth) | (depth <= 0.))
        if np.any(invalid):
            invalid &= ~self._confirmed_dry_sediment_mask(cached=True)
        return missing, invalid

    def _remove_unavailable_water_column_geometry(self, selection=None, *,
                                                  require_surface_height=True):
        """Remove only affected particles and return the aligned survivor mask.

        The reader chain has already run. Do not infer physical geometry from
        fallback values where source data are required. Confirmed dry sediment
        retains its existing wet/dry protection.
        """
        missing, invalid = self._water_column_geometry_rejections(
            selection, require_surface_height=require_surface_height)
        kept = np.ones(len(missing), dtype=bool)
        if np.any(missing):
            kept = self._deactivate_particle_local(missing, reason='missing_data')
        if np.any(invalid[kept]):
            kept[kept] = self._deactivate_particle_local(
                invalid[kept], reason='invalid_geometry')
        return kept

    def _temporary_dry_coastline_states(self, lon, lat, z, ids, *, cached=False,
                                        allow_static_land=False, return_geometry=False):
        """Common WET=1 / DRY=0 / UNKNOWN=-1 from environmental values only.

        No reader identity, private reader method, mesh or reader-specific
        hysteresis configuration is accessed here. Provenanced `wetdry_state`
        (when supplied) is authoritative, including its UNKNOWN category.
        Otherwise a verified H=h+eta classifies wet/dry. A static mask value
        of 0 is *not* proof of wetness during tidal exposure.
        """
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        z = np.asarray(z, dtype=float)
        ids = np.asarray(ids, dtype=np.int64)
        n = len(ids)
        if any(a.shape != (n,) for a in (lon, lat, z)) or not all(
                np.all(np.isfinite(a)) for a in (lon, lat, z)):
            raise RuntimeError('Invalid temporary-coastline particle coordinates')
        mgr = self.env
        fields = ('wetdry_state', 'land_binary_mask',
                  'sea_floor_depth_below_sea_level', 'sea_surface_height')
        if cached:
            data = self.environment
            provenance = mgr.get_last_environment_provenance(copy=True)
        else:
            requested = [key for key in fields if mgr.priority_list.get(key)]
            if not requested:
                unknown = np.full(n, -1, dtype=np.int8)
                detail = {'source': 'no_source'}
                if return_geometry:
                    return unknown, detail, np.zeros(n, dtype=bool)
                return unknown, detail
            attrs = ('last_environment_provenance',
                     'last_environment_profile_provenance',
                     'last_environment_provenance_sources',
                     'last_environment_source_available', 'last_environment_invalid')
            snapshot = {name: dict(getattr(mgr, name, {})) for name in attrs}
            old_time = getattr(mgr, 'last_environment_provenance_time', None)
            try:
                data, _profiles, missing = mgr.get_environment(
                    requested, self.time, lon=lon, lat=lat, z=z,
                    element_ID=ids)
                provenance = mgr.get_last_environment_provenance(copy=True)
                data = {key: np.ma.asarray(data[key], dtype=float).copy()
                        for key in requested}
                missing = np.broadcast_to(np.asarray(missing, dtype=bool), (n,))
                # The manager may mark an observation missing when unrelated
                # environmental variables are absent. Per-field provenance and
                # masks remain decisive for this classifier.
            finally:
                for name, value in snapshot.items():
                    setattr(mgr, name, value)
                mgr.last_environment_provenance_time = old_time

        def verified(field):
            if (not hasattr(data, field) if cached else field not in data):
                return None, np.zeros(n, dtype=bool)
            raw = getattr(data, field) if cached else data[field]
            values = np.ma.asarray(raw, dtype=float)
            if values.shape != (n,):
                raise RuntimeError(f'Temporary-coastline {field} shape mismatch')
            code = provenance.get(field) if isinstance(provenance, dict) else None
            if code is None:
                return None, np.zeros(n, dtype=bool)
            code = np.asarray(code, dtype=np.uint8)
            if code.shape != (n,):
                raise RuntimeError(f'Temporary-coastline {field} provenance misaligned')
            from_source = code == mgr.PROVENANCE_READER
            valid = (~np.ma.getmaskarray(values) &
                     np.isfinite(np.ma.filled(values, np.nan)))
            return np.ma.filled(values, np.nan).astype(float), from_source & valid

        published, pub_ok = verified('wetdry_state')
        land, land_ok = verified('land_binary_mask')
        h, h_ok = verified('sea_floor_depth_below_sea_level')
        eta, eta_ok = verified('sea_surface_height')
        state = np.full(n, -1, dtype=np.int8)
        geom_ok = h_ok & eta_ok
        if h is not None and eta is not None:
            H = h + eta
            if np.any(geom_ok & ~np.isfinite(H)):
                raise RuntimeError('Nonfinite source water-column geometry')
            state[geom_ok] = np.where(H[geom_ok] <= 0., 0, 1)
        # Explicit native wet/dry state has priority over a simple depth test:
        # e.g. an element may be dry while H>0 owing to hysteresis thresholds.
        if published is not None:
            if np.any(pub_ok & ~np.isin(published, (-1., 0., 1.))):
                raise RuntimeError('Invalid wetdry_state: must be -1, 0 or 1')
            state[pub_ok] = published[pub_ok].astype(np.int8)
        if land is not None:
            if np.any(land_ok & ~np.isin(land, (0., 1.))):
                raise RuntimeError('Invalid source land_binary_mask class')
            # Preserve the older static-land fallback for existing coastline
            # decisions, but NEVER use it to confirm tidal dryness for sediment.
            if allow_static_land:
                state[land_ok & (land == 1.) & ~pub_ok & ~geom_ok] = 0
        detail = {'source': 'environment_wetdry_state_or_geometry',
                  'explicit_verified': int(np.count_nonzero(pub_ok)),
                  'land_verified': int(np.count_nonzero(land_ok)),
                  'geometry_verified': int(np.count_nonzero(geom_ok)),
                  'unknown': int(np.count_nonzero(state < 0))}
        if return_geometry:
            return state, detail, geom_ok
        return state, detail

    def _confirmed_dry_sediment_mask(self, *, cached=True):
        """Transient species mask from reader-provenanced dry state, never a status.

        Static landmask alone, fallback bathymetry and missing tidal values
        cannot authorize protection. No persistent state or new reader query.
        """
        n = int(self.num_elements_active())
        if n == 0 or not self.get_config('drift:water_column_stretching'):
            return np.zeros(n, dtype=bool)
        sedcodes = [getattr(self, key) for key in
                    ('num_srev','num_ssrev','num_sirrev','num_sburied')
                    if hasattr(self, key)]
        if not sedcodes:
            return np.zeros(n, dtype=bool)
        sed = np.isin(np.asarray(self.elements.specie, dtype=int), sedcodes)
        if not np.any(sed):
            return np.zeros(n, dtype=bool)
        state, _, geometry_verified = self._temporary_dry_coastline_states(
            np.asarray(self.elements.lon, dtype=float),
            np.asarray(self.elements.lat, dtype=float),
            np.asarray(self.elements.z, dtype=float),
            np.asarray(self.elements.ID, dtype=np.int64), cached=cached,
            return_geometry=True)
        # Qualify h/eta at the SAME coordinates and time as the dry-state
        # classification (especially important for final/post-advection calls).
        return sed & (state == 0) & geometry_verified

    def report_missing_variables(self, missing):
        """Preserve confirmed dry sediment and proved ordinary fallback recovery."""
        missing = np.asarray(missing, dtype=bool)
        deferred = set()
        if (missing.shape == (self.num_elements_active(),) and np.any(missing) and
                ((not self._legacy_sediment_exchange() and
                  (self.get_config('chemical:sediment:enable_deposition') or
                   self.get_config('chemical:sediment:enable_resuspension'))) or
                 self._oxygen_permeability_dispersion_active())):
            # Defer proven local gaps only for conditionally required stress inputs.
            deferred = {name for name, policy in self.ENVIRONMENT_INPUT_POLICIES.items()
                        if policy['policy'] == 'CONDITIONAL'}
            if (not self._legacy_sediment_exchange() and self._wave_forcing_active() and
                    self._wave_stress_source() == 'CALCULATED'):
                deferred.add(self._resolved_wave_forcing_names()['height'])
        missing = self._resolved_nonnegative_missing_mask(missing, deferred=deferred)
        if missing.shape == (self.num_elements_active(),):
            # Scalar recovery or stress deferral must not clear an unresolved
            # temperature/salinity profile used by vertical mixing.
            profiles = getattr(self.env, 'last_environment_profile_provenance', {})
            for name in ENVIRONMENT_RANGES.keys() & profiles.keys():
                if (self.get_config('drift:vertical_mixing') and
                        self.get_config('vertical_mixing:TSprofiles')):
                    profile = profiles[name]
                    if profile.ndim != 2 or profile.shape[1] != missing.size:
                        raise RuntimeError(f'{name} profile/provenance misaligned')
                    missing |= np.any(profile == self.env.PROVENANCE_HARD_MISSING, axis=0)
            dry = self._confirmed_dry_sediment_mask(cached=True)
            # Classify confirmed dry water before generic missing-data retirement.
            if (np.any(missing & ~dry) and
                    self.get_config('drift:water_column_stretching')):
                action = self.get_config('general:coastline_action')
                if action in ('stranding', 'previous'):
                    current_missing = np.zeros_like(missing)
                    for name in ('x_sea_water_velocity', 'y_sea_water_velocity'):
                        codes = self._environment_provenance_array(name)
                        if codes is not None:
                            current_missing |= codes == self.env.PROVENANCE_HARD_MISSING
                    strand = (missing & current_missing & ~dry &
                              (self.elements.status == 0) & (self.elements.z <= 0.))
                    if action == 'previous':
                        # Preserve the static-land rollback path. The cached
                        # temporary-dry policy strands water on native dry cells.
                        coast = getattr(self.environment, 'land_binary_mask', None)
                        if coast is None or getattr(self, '_elements_previous', None) is None:
                            strand[:] = False
                        else:
                            strand &= np.ma.filled(np.ma.asarray(coast) == 0, False)
                    if np.any(strand):
                        states, _, geometry_verified = self._temporary_dry_coastline_states(
                            self.elements.lon, self.elements.lat, self.elements.z,
                            self.elements.ID, cached=True, return_geometry=True)
                        strand &= (states == 0) & geometry_verified
                        if np.any(strand):
                            self.deactivate_elements(strand, reason='stranded')
                            missing[strand] = False
            # Essential coastline geometry cannot be hidden by an aggregate
            # missing-variable flag. Only the remaining underwater missingness
            # of fully qualified dry sediment is irrelevant while chemistry is off.
            if np.any(dry):
                coast = getattr(self.environment, 'land_binary_mask', None)
                codes = self._environment_provenance_array('land_binary_mask')
                if coast is None or codes is None:
                    dry[:] = False
                else:
                    coast = np.ma.asarray(coast, dtype=float)
                    if coast.shape != missing.shape:
                        dry[:] = False
                    else:
                        reader_codes = (self.env.PROVENANCE_READER,
                                        getattr(self.env, 'PROVENANCE_CONSTANT', -1))
                        dry &= (np.isin(codes, reader_codes) &
                                ~np.ma.getmaskarray(coast) &
                                np.isin(np.ma.filled(coast, np.nan), (0., 1.)))
            missing[dry] = False
        return super().report_missing_variables(missing)

    def interact_with_coastline(self, final=False, intermediate_simulation=False):
        """Protect qualified dry sediment and retain geometry at actual positions."""
        if (not self.get_config('drift:water_column_stretching') or intermediate_simulation
                or not hasattr(self, 'environment') or not hasattr(self.environment, 'land_binary_mask')
                or not self.num_elements_active()):
            return super().interact_with_coastline(final=final, intermediate_simulation=intermediate_simulation)
        mgr = self.env
        lon = self.elements.lon.copy()
        lat = self.elements.lat.copy()
        drysed = self._confirmed_dry_sediment_mask(cached=not final) & (self.elements.status == 0)
        if final:
            attrs = ('last_environment_provenance', 'last_environment_profile_provenance',
                     'last_environment_provenance_sources', 'last_environment_source_available', 'last_environment_invalid',
                     'last_environment_provenance_time')
            prior = {a: (getattr(mgr, a, {}) if a == 'last_environment_invalid'
                         else getattr(mgr, a)) for a in attrs}
            try:
                en, _, _ = mgr.get_environment(['land_binary_mask'], self.time, lon, lat,
                                                self.elements.z, element_ID=self.elements.ID)
                self.environment.land_binary_mask = en.land_binary_mask
                for a in (attrs[0], attrs[2], attrs[3]):
                    if 'land_binary_mask' in getattr(mgr, a):
                        prior[a] = dict(prior[a], land_binary_mask=getattr(mgr, a)['land_binary_mask'])
                if prior[attrs[-1]] != self.time:
                    prior[attrs[-1]] = None
            finally:
                for a, v in prior.items():
                    setattr(mgr, a, v)
        original = self.environment.land_binary_mask[drysed].copy()
        self.environment.land_binary_mask[drysed] = 0
        try:
            super().interact_with_coastline(final=False, intermediate_simulation=intermediate_simulation)
        finally:
            self.environment.land_binary_mask[drysed] = original
        if not final:
            self._refresh_postadvection_geometry_at_new_position(lon, lat, coastline=True)

    def _handle_temporary_dry_coastline(self, *, cached=False):
        """Handle confirmed temporary DRY cells using existing coastline actions.

        `previous` is attempted first; if the returned position and the exact
        previous position are not verified WET, strand only those particles.
        Never infer DRY from missing data or resurrect stranded particles.
        Handling is local to this model; no base-model changes are required.
        """
        n = int(self.num_elements_active())
        if not n:
            return np.ones(0, dtype=bool)
        original_ids = np.asarray(self.elements.ID, dtype=np.int64).copy()
        lon = np.asarray(self.elements.lon, dtype=float).copy()
        lat = np.asarray(self.elements.lat, dtype=float).copy()
        z = np.asarray(self.elements.z, dtype=float).copy()
        if any(v.shape != (n,) for v in (original_ids, lon, lat, z)):
            raise RuntimeError('Temporary-coastline particle arrays are misaligned')
        bad_geometry = ~(np.isfinite(lon) & np.isfinite(lat) & np.isfinite(z))
        if np.any(bad_geometry):
            self._deactivate_particle_local(bad_geometry, reason='invalid_geometry')
            if not self.num_elements_active():
                return np.zeros(n, dtype=bool)
        ids = np.asarray(self.elements.ID, dtype=np.int64).copy()
        lon = np.asarray(self.elements.lon, dtype=float).copy()
        lat = np.asarray(self.elements.lat, dtype=float).copy()
        z = np.asarray(self.elements.z, dtype=float).copy()
        n = len(ids)
        states, detail = self._temporary_dry_coastline_states(
            lon, lat, z, ids, cached=cached, allow_static_land=True)
        # Temporary coastline stranding is for water-column species only.
        # Confirmed exposed sediment stays active with moving=0.
        sedcodes = [getattr(self, name) for name in
                    ('num_srev','num_ssrev','num_sirrev','num_sburied')
                    if hasattr(self, name)]
        dry = (states == 0) & (self.elements.status == 0) & ~np.isin(
            np.asarray(self.elements.specie, dtype=int), sedcodes)
        detail.update({'phase': 'prephysics' if cached else 'postadvection',
                       'dry_count': int(np.count_nonzero(dry)),
                       'particle_ids': ids[dry].tolist()})
        if not np.any(dry):
            self._deactivate_particle_local(dry, reason='stranded')
            self._temporary_dry_coastline_last = detail
            return np.isin(original_ids, self.elements.ID)
        action = self.get_config('general:coastline_action')
        if action == 'none':
            raise RuntimeError('Dry water column with coastline_action=none')
        if action not in ('previous', 'stranding'):
            raise RuntimeError('Unsupported temporary coastline action')
        if np.any(z[dry] > 0.0):
            raise RuntimeError('Dry coastline contact for airborne element is unsupported')
        previous = getattr(self, '_elements_previous', None)
        if action == 'previous' and previous is None:
            raise RuntimeError('Missing OpenDrift previous-position ledger')
        fallback_ids = []
        rollback_ids = []
        # Source-confirmed temporary DRY is not necessarily inside a static
        # land polygon. Do not call BaseModel's static coastline_crossing()
        # with a fabricated land mask. Keep the configured previous/stranding
        # actions and only use the authentic previous coordinates for previous.
        to_strand = dry.copy()
        if action == 'previous' and not cached:
            prior_lon = np.asarray(previous.lon, dtype=float)[ids[dry]]
            prior_lat = np.asarray(previous.lat, dtype=float)[ids[dry]]
            previous_state, _ = self._temporary_dry_coastline_states(
                prior_lon, prior_lat, z[dry], ids[dry], cached=False)
            wet_return = previous_state == 1
            if np.any(wet_return):
                iwet = np.flatnonzero(dry)[wet_return]
                self.elements.lon[iwet] = prior_lon[wet_return]
                self.elements.lat[iwet] = prior_lat[wet_return]
                to_strand[iwet] = False
                rollback_ids = ids[iwet].tolist()
        fallback_ids = ids[to_strand].tolist()
        kept = self._deactivate_particle_local(to_strand, reason='stranded')
        detail.update({'coastline_action': action,
                       'rollback_ids': rollback_ids,
                       'stranded_ids': fallback_ids,
                       'remaining_ids': ids[kept].tolist()})
        self._temporary_dry_coastline_last = detail
        return np.isin(original_ids, self.elements.ID)

    def _postadvection_outside_hydrodynamic_coverage(self, lon, lat):
        """Identify exits proven outside every available horizontal-current reader.

        Ordinary covers_positions() checks may cover a reader bounding box only;
        when native triangular connectivity is supplied, use its exact footprint.
        Missing time coverage or uncertain spatial coverage is not proof of a
        domain exit and must retain the existing fail-closed validation.
        """
        outside = np.ones(len(lon), dtype=bool)
        for name in ('x_sea_water_velocity', 'y_sea_water_velocity'):
            readers = tuple(self.env.priority_list.get(name, ()))
            if not readers:
                return np.zeros(len(lon), dtype=bool)
            covered = np.zeros(len(lon), dtype=bool)
            for rid in readers:
                reader = self.env.readers.get(rid)
                if reader is None:
                    raise RuntimeError(f'Unregistered hydrodynamic reader {rid}')
                if not reader.covers_time(self.time):
                    return np.zeros(len(lon), dtype=bool)
                positions = reader.covers_positions(lon, lat)
                indices = positions[0] if isinstance(positions, tuple) else positions
                indices = np.asarray(indices)
                in_reader = np.zeros(len(lon), dtype=bool)
                if indices.dtype == bool:
                    if indices.shape != (len(lon),):
                        raise RuntimeError('Invalid hydrodynamic reader coverage mask')
                    in_reader = indices
                else:
                    if (indices.ndim != 1 or
                        not np.issubdtype(indices.dtype, np.integer) or
                        np.any((indices < 0) | (indices >= len(lon)))):
                        raise RuntimeError('Invalid hydrodynamic reader coverage indices')
                    in_reader[indices] = True
                finder = getattr(reader, '_barycentric_trifinder', None)
                if finder is not None:
                    x, y = reader.lonlat2xy(lon, lat)
                    faces = np.asarray(finder(x, y))
                    if faces.shape != (len(lon),):
                        raise RuntimeError('Invalid native-mesh footprint shape')
                    in_reader &= (faces >= 0)
                covered |= in_reader
            outside &= ~covered
        return outside

    def _remember_stretching_elevation(self, lon, lat):
        """Retain only one source-qualified elevation observation per active ID."""
        self._stretching_previous_geometry = None
        if not self.get_config('drift:water_column_stretching'):
            return
        mgr = self.env
        name = 'sea_surface_height'
        raw = getattr(self.environment, name, None)
        codes = self._environment_provenance_array(name)
        if (raw is None or codes is None or
                getattr(mgr, 'last_environment_provenance_time', None) != self.time):
            return
        eta = np.ma.asarray(raw, dtype=float).filled(np.nan)
        valid = np.isfinite(eta) & np.isin(codes, (mgr.PROVENANCE_READER,
                                                  mgr.PROVENANCE_CONSTANT))
        self._stretching_previous_geometry = (
            self.time, np.asarray(self.elements.ID)[valid].copy(),
            np.asarray(lon, dtype=float)[valid].copy(),
            np.asarray(lat, dtype=float)[valid].copy(), eta[valid].copy())

    def _refresh_postadvection_geometry_at_new_position(self, lon_before, lat_before, coastline=False):
        """Refresh co-located geometry after actual movement or coastline return.

        Sample only moved elements and existing geometry/category fields.
        Do not overwrite the base previous-eta history, gradients, currents,
        or time. Retain the qualified post-transport elevation for stretching.
        Before the main buffer, mark rather than remove so its existing
        retirement/terminal lifecycle retains the correct event time.
        """
        n = int(self.num_elements_active())
        if n == 0:
            return 0
        lon = np.asarray(self.elements.lon, dtype=float)
        lat = np.asarray(self.elements.lat, dtype=float)
        z = np.asarray(self.elements.z, dtype=float)
        old_lon = np.asarray(lon_before, dtype=float)
        old_lat = np.asarray(lat_before, dtype=float)
        if any(a.shape != (n,) for a in (lon, lat, z, old_lon, old_lat)):
            raise RuntimeError('Post-advection particle position dimensions mismatch')
        if not all(np.all(np.isfinite(a)) for a in (lon, lat, z, old_lon, old_lat)):
            raise ValueError('Nonfinite post-advection coordinates')
        moved = (np.abs(lon - old_lon) > 1e-10) | (np.abs(lat - old_lat) > 1e-10)
        remember_eta = not coastline and self.get_config('drift:water_column_stretching')
        if not np.any(moved):
            if remember_eta:
                self._remember_stretching_elevation(old_lon, old_lat)
            return 0
        mgr = self.env
        fields = []
        for name in ('sea_floor_depth_below_sea_level', 'sea_surface_height',
                     'wetdry_state', 'land_binary_mask'):
            if not hasattr(self.environment, name):
                continue
            readers = tuple(mgr.priority_list.get(name, ()))
            if not readers:
                # Preserve explicit absent-reader fallback, never manufacture provenance.
                continue
            for rid in readers:
                reader = mgr.readers.get(rid)
                if reader is None:
                    raise RuntimeError(f'Unregistered geometry reader {rid}')
                kind, why = (self._classify_doc_spm_reader(reader, name)
                             if name in ('sea_floor_depth_below_sea_level', 'sea_surface_height')
                             else ('2D', 'categorical surface field'))
                if kind != '2D':
                    raise RuntimeError(f'Unqualified post-advection geometry {name} '
                                       f'reader {rid}: {kind}, {why}')
            fields.append(name)
        if not fields:
            if remember_eta:
                self._stretching_previous_geometry = None
            return 0
        idx = np.flatnonzero(moved)
        # Remove only independently proven reader-domain exits. A geometry
        # fallback within coverage remains a hard error, as before. Filtering
        # first also prevents a strict native-mesh reader from rejecting an
        # otherwise valid mixed in/out batch during the geometry lookup.
        outside_moved = (np.zeros(len(idx), dtype=bool) if coastline else
                         self._postadvection_outside_hydrodynamic_coverage(lon[idx], lat[idx]))
        if np.any(outside_moved):
            outside = np.zeros(n, dtype=bool)
            outside[idx[outside_moved]] = True
            keep = self._deactivate_particle_local(outside, reason='missing_data')
            if self.num_elements_active() == 0:
                return 0
            # Preserve original positions for the surviving moved particles.
            lon_before, lat_before = old_lon[keep], old_lat[keep]
            lon = np.asarray(self.elements.lon, dtype=float)
            lat = np.asarray(self.elements.lat, dtype=float)
            z = np.asarray(self.elements.z, dtype=float)
            n = len(lon)
            idx = np.flatnonzero(
                (np.abs(lon - lon_before) > 1e-10) |
                (np.abs(lat - lat_before) > 1e-10))
            if not len(idx):
                if remember_eta:
                    self._remember_stretching_elevation(lon_before, lat_before)
                return 0
        attrs = ('last_environment_provenance',
                 'last_environment_profile_provenance',
                 'last_environment_provenance_sources',
                 'last_environment_source_available', 'last_environment_invalid')
        snapshot = {a: dict(getattr(mgr, a, {})) for a in attrs}
        provenance_time = getattr(mgr, 'last_environment_provenance_time', None)
        changes = {}
        bad_particles = np.zeros(n, dtype=bool)
        try:
            values, _profiles, missing = mgr.get_environment(
                fields, self.time,
                lon=lon[idx], lat=lat[idx], z=z[idx],
                element_ID=np.asarray(self.elements.ID)[idx])
            bad = np.broadcast_to(np.asarray(missing, dtype=bool), (len(idx),))
            source = mgr.get_last_environment_provenance(copy=True)
            for name in fields:
                new_values = np.ma.asarray(values[name], dtype=float).filled(np.nan)
                codes = source.get(name)
                if new_values.shape != (len(idx),) or codes is None or np.shape(codes) != (len(idx),):
                    raise RuntimeError(f'Invalid geometry sampling shape/provenance {name}')
                codes = np.asarray(codes, dtype=np.uint8)
                required_geometry = name in ('sea_floor_depth_below_sea_level', 'sea_surface_height')
                reject = ~np.isfinite(new_values) | (~np.isin(
                    codes, (mgr.PROVENANCE_READER, mgr.PROVENANCE_CONSTANT)))
                if required_geometry:
                    bad_particles[idx] |= reject
                else:
                    # Optional categories must retain their real source codes,
                    # including UNKNOWN/fallback, rather than stale old values.
                    reject = np.zeros(len(idx), dtype=bool)
                original = np.ma.asarray(getattr(self.environment, name), dtype=float)
                old_codes = snapshot['last_environment_provenance'].get(name)
                if original.shape != (n,) or old_codes is None or np.shape(old_codes) != (n,):
                    raise RuntimeError(f'Missing original geometry provenance {name}')
                merged = original.copy()
                merged[idx] = new_values
                new_codes = np.asarray(old_codes, dtype=np.uint8).copy()
                new_codes[idx] = codes
                for attr in ('last_environment_provenance_sources', 'last_environment_source_available'):
                    sampled_meta = getattr(mgr, attr).get(name)
                    if sampled_meta != snapshot[attr].get(name):
                        raise RuntimeError(f'Geometry reader metadata changed during subset sampling: {name}')
                changes[name] = (merged, new_codes)
        finally:
            for a, value in snapshot.items():
                setattr(mgr, a, value)
            mgr.last_environment_provenance_time = provenance_time
        for name, (values, codes) in changes.items():
            getattr(self.environment, name)[:] = values
            snapshot['last_environment_provenance'][name] = codes
        if remember_eta:
            # Unqueried elements retain the precise coordinates of their
            # original sample, including sub-threshold displacements.
            sample_lon = np.asarray(lon_before, dtype=float).copy()
            sample_lat = np.asarray(lat_before, dtype=float).copy()
            if 'sea_surface_height' in changes:
                sample_lon[idx], sample_lat[idx] = lon[idx], lat[idx]
            self._remember_stretching_elevation(sample_lon, sample_lat)
        if np.any(bad_particles):
            if coastline:
                self.deactivate_elements(bad_particles, reason='missing_data')
            else:
                self._deactivate_particle_local(bad_particles, reason='missing_data')
        # Guard remaining source-qualified instantaneous geometry without
        # modifying previous sea-level history or adding a new fallback.
        if not coastline and self.num_elements_active():
            self._remove_unavailable_water_column_geometry()
        return int(len(idx) - np.count_nonzero(bad_particles))

    ###########################################################################
    # Main update loop
    ###########################################################################

    def update(self):
        """Update positions and properties of Chemical particles."""
        try:
            # Environment data quality is scanned in
            # calculate_missing_environment_variables(), before BaseModel can remove
            # elements for unresolved required inputs.

            # A dry cell can appear beneath a stationary particle between source
            # frames. Treat confirmed DRY as a temporary coastline before ANY
            # depth-dependent chemistry, and strand if no verified wet return exists.
            # This works for native and generic/analytical/constant readers alike.
            if self.get_config('drift:water_column_stretching'):
                self._handle_temporary_dry_coastline(cached=True)
                if self.num_elements_active() == 0:
                    return
                self._remove_unavailable_water_column_geometry()
                if self.num_elements_active() == 0:
                    return

            # Guard reader mutations even if a caller bypasses normal registration.
            self._ensure_doc_spm_reader_dimensions_current()
            self._ensure_seabed_sources_current()

            # Apply exactly once, before depth-dependent chemistry and bed exchange.
            native_profiles = (getattr(self, 'SPM_vertical_levels_given', False) or
                               getattr(self, 'DOC_vertical_levels_given', False))
            previous_z = (np.asarray(self.elements.z, dtype=float).copy()
                          if self.get_config('drift:water_column_stretching')
                          else None)
            previous_ids = np.asarray(self.elements.ID, dtype=np.int64).copy()
            self.water_column_stretching()
            if self.num_elements_active() == 0:
                return
            if previous_z is not None:
                previous_z = previous_z[np.isin(previous_ids, self.elements.ID)]
                previous_ids = np.asarray(self.elements.ID, dtype=np.int64).copy()
            self._anchor_sediment_to_instantaneous_bed()
            self._validate_active_water_column_bounds()
            if self.num_elements_active() == 0:
                return
            if previous_z is not None:
                previous_z = previous_z[np.isin(previous_ids, self.elements.ID)]
                previous_ids = np.asarray(self.elements.ID, dtype=np.int64).copy()
            self._refresh_poststretch_native_scalar_environment(previous_z)
            if self.num_elements_active() == 0:
                return
            if previous_z is not None:
                previous_z = previous_z[np.isin(previous_ids, self.elements.ID)]
                previous_ids = np.asarray(self.elements.ID, dtype=np.int64).copy()
            self._refresh_poststretch_native_doc_spm(previous_z)
            if self.num_elements_active() == 0:
                return
            self._refresh_sediment_sampling_environment()
            if self.num_elements_active() == 0:
                return

            # Use integer species indices for subsequent chemical operations.
            self.elements.specie = self.elements.specie.astype(np.int32)

            # Resolve the internal sediment-size sentinel before any physics.
            self._resolve_new_sediment_diameter()
            # First-step remap of carrier f_OC from reader/configured local values
            self._apply_mapped_fOC_to_new_elements()

            # Sediment oxygen dispersion can require current stress before
            # bed_exchange(); do not apply this check to water-column particles.
            if self._oxygen_permeability_dispersion_active():
                self._remove_unavailable_direct_stress_for_exchange(
                    False, False, sediment_oxygen=True)
                if self.num_elements_active() == 0:
                    return

            # Degradation and Volatilization
            transfer_setup = self.get_config('chemical:transfer_setup')
            if transfer_setup in ('organics', 'custom'):
                self.degradation()
                self._deactivate_particle_local(np.zeros(self.num_elements_active(), dtype=bool), reason='removed')
                if not self.num_elements_active():
                    return
            # Enabled volatilization also applies to dissolved metals. Preserve
            # the established organic/custom sink and cleanup sequence.
            if (transfer_setup in ('organics', 'custom') or
                    self.get_config('chemical:transformations:volatilization')):
                self.volatilization()
                self._deactivate_particle_local(np.zeros(self.num_elements_active(), dtype=bool), reason='removed')
                if not self.num_elements_active():
                    return

            # Dynamic Partitioning
            if self.get_config('chemical:dynamic_partitioning') is True:
                self.update_transfer_rates()
                self.update_partitioning()
                if not self.num_elements_active():
                    return

            # Transitions during partitioning may create new bed-bound states.
            self._anchor_sediment_to_instantaneous_bed()
            if self.num_elements_active() == 0:
                return

            # Track the depth sampled for transport prior to the mixing operator.
            z_before_mixing_for_transport = (np.asarray(self.elements.z, dtype=float).copy()
                if self.get_config('drift:vertical_mixing') is True else None)
            # Turbulent Mixing
            if self.get_config('drift:vertical_mixing') is True:
                self.update_terminal_velocity()
                self.vertical_mixing()
            else:
                self.update_terminal_velocity()
                self.vertical_buoyancy()

            # Deposition and resuspension
            before_exchange_ids = np.asarray(self.elements.ID, dtype=np.int64).copy()
            self.bed_exchange()
            if self.num_elements_active() == 0:
                return
            # Set newly deposited states to the present bed, never resuspended ones.
            self._anchor_sediment_to_instantaneous_bed()
            if self.num_elements_active() == 0:
                return
            if z_before_mixing_for_transport is not None:
                z_before_mixing_for_transport = z_before_mixing_for_transport[
                    np.isin(before_exchange_ids, np.asarray(self.elements.ID))]

            if logger.isEnabledFor(logging.DEBUG):
                specie = np.asarray(self.elements.specie, dtype=np.int64)
                counts = np.bincount(specie, minlength=self.nspecies).tolist()
                logger.debug("partitioning: %s %s", counts, self.name_species)

            # Refresh only current fields whose native 3D sampling became stale
            # after mixing; native eddy-diffusivity depth profiles are unchanged.
            self._refresh_postmix_native_transport_at_current_depth(
                z_before_mixing_for_transport)
            # Horizontal transport may change 2D bed/eta at the new location.
            lon_before_advection = np.asarray(self.elements.lon, dtype=float).copy()
            lat_before_advection = np.asarray(self.elements.lat, dtype=float).copy()
            self.advect_ocean_current()

            # Vertical advection
            if self.get_config('drift:vertical_advection') is True:
                self.vertical_advection()
            # Resolve geometry at the actual new position before bed anchoring
            # and the final wet-column check. Preserve the previous-eta ledger.
            # Bounded dry-element integration: original coastline policy precedes
            # positive-water-column geometry only for source-confirmed DRY states.
            pre_coastline_ids = np.asarray(self.elements.ID, dtype=np.int64).copy()
            kept = (self._handle_temporary_dry_coastline(cached=False)
                    if self.get_config('drift:water_column_stretching')
                    else np.ones(self.num_elements_active(), dtype=bool))
            if kept.shape != pre_coastline_ids.shape:
                raise RuntimeError('Post-advection survivor mask length mismatch')
            lon_before_advection = lon_before_advection[kept]
            lat_before_advection = lat_before_advection[kept]
            if self.num_elements_active() == 0:
                return  # All elements stranded; none may undergo wet-only geometry.
            self._refresh_postadvection_geometry_at_new_position(
                lon_before_advection, lat_before_advection)
            if self.num_elements_active() == 0:
                return  # All particles exited the hydrodynamic reader coverage.
            # OpenDrift normally applies the configured seafloor contact action
            # before horizontal transport, not after movement to a new location.
            # Reapply its existing *lift_to_seafloor* semantics solely when the
            # actual new reader-sampled column is intersected.  Other actions and
            # missing/wet-dry conditions retain their original fail-closed policy.
            if (self.get_config('drift:water_column_stretching') and
                    self.get_config('general:seafloor_action') == 'lift_to_seafloor'):
                self.interact_with_seafloor()
            # Final output-position invariant after any transport call.
            self._anchor_sediment_to_instantaneous_bed()
            self._validate_active_water_column_bounds()

            # Final diagnostic rates need semantic samples for the final
            # species and geometry, at the existing source time of this step.
            if (self.time == (self.expected_end_time - self.time_step) or
                    self.time == self.expected_end_time):
                if self.num_elements_active():
                    self._refresh_sediment_sampling_environment()
                if self.num_elements_active():
                    self.update_transfer_rates()
        finally:
            # Per-update caches must not survive release/removal at the next step.
            self._seabed_environment_values = {}
            self._seabed_environment_provenance = {}
            self._sediment_bottom_water_values = {}
            self._sediment_bottom_water_provenance = {}

    ###########################################################################
    # POSTPROCESSING
    ###########################################################################

# The shared categorical wet/dry environment field is registered, not silently dropped from the postprocessor.
# It is NOT a continuous physical quantity; no scientific interpretation of
# aggregated categorical means is authorized by this registration.
ChemicalDrift._ENVIRONMENT_SUMMARY_METADATA = dict(
    ChemicalDrift._ENVIRONMENT_SUMMARY_METADATA,
    wetdry_state={'units': '1', 'long_name': 'Categorical wet/dry state (1 wet, 0 dry, -1 unknown)',
                  'summary_mode': 'special', 'processor': 'categorical_state_no_summary'})
# Bind post-processing metadata after both final classes exist.
ChemicalDrift._initialize_chemicaldrift_postprocess_registry(Chemical)
