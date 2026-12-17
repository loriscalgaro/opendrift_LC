"""Species configuration must be finalized before the first seeding operation."""

from datetime import datetime

import numpy as np
import pytest

from opendrift.errors import WrongMode
from opendrift.models.basemodel import Mode
from opendrift.models.chemicaldrift import ChemicalDrift
from opendrift.readers.reader_constant import Reader as ConstantReader


CS = ('LMM', 'Particle reversible', 'Sediment reversible')
METALS = ('LMM', 'Particle reversible', 'Particle slowly reversible',
          'Sediment reversible', 'Sediment slowly reversible', 'Sediment buried')
ORGANICS = ('LMM', 'Humic colloid', 'Particle reversible',
            'Particle slowly reversible', 'Sediment reversible',
            'Sediment slowly reversible', 'Sediment buried')
ALUMINIUM = ('LMMcation', 'LMManion', 'Humic colloid', 'Polymer',
             'Particle reversible', 'Sediment reversible')


def _model(setup=None):
    o = ChemicalDrift(loglevel=50, seed=0)
    o.set_config('general:use_auto_landmask', False)
    if setup is not None:
        o.set_config('chemical:transfer_setup', setup)
    o.add_reader(ConstantReader({
        'x_sea_water_velocity': 0.0, 'y_sea_water_velocity': 0.0,
        'land_binary_mask': 0, 'sea_floor_depth_below_sea_level': 1000.0,
        'sea_surface_height': 0.0,
    }))
    return o


def _seed(o, cone):
    kwargs = dict(number=8, z=-1.0, time=datetime(2023, 1, 1))
    if cone:
        o.seed_cone(lon=[4, 4.2], lat=[60, 60.1], radius=[0, 0], **kwargs)
    else:
        o.seed_elements(lon=4, lat=60, radius=0, **kwargs)


def _assert_species(o, expected, slowly, irreversible):
    assert tuple(o.name_species) == expected
    assert o.nspecies == len(expected)
    assert o.get_config('chemical:slowly_fraction') is slowly
    assert o.get_config('chemical:irreversible_fraction') is irreversible
    assert o.transfer_rates.shape[-2:] == (len(expected), len(expected))
    assert np.all(np.isfinite(o.transfer_rates))
    for key in ('LMM', 'LMMcation', 'LMManion', 'Colloid', 'Humic_colloid',
                'Polymer', 'Particle_reversible', 'Particle_slowly_reversible',
                'Particle_irreversible', 'Sediment_reversible',
                'Sediment_slowly_reversible', 'Sediment_buried',
                'Sediment_irreversible'):
        assert o.get_config('chemical:species:' + key) == (key.replace('_', ' ') in expected)


@pytest.mark.parametrize('setup,expected,slowly', [
    (None, CS, False),                 # use the default without a setter
    ('custom', CS, False),
    ('137Cs_rev', CS, False),
    ('metals', METALS, True),
    ('organics', ORGANICS, True),
    ('Sandnesfj_Al', ALUMINIUM, False),
])
def test_first_seed_cone_matches_direct_species_initialization(setup, expected, slowly):
    direct = _model(setup)
    _seed(direct, cone=False)
    cone = _model(setup)
    _seed(cone, cone=True)
    for o in (direct, cone):
        assert o.mode is Mode.Ready
        assert o.num_elements_scheduled() == 8
        _assert_species(o, expected, slowly, False)
        assert np.all(np.asarray(o.elements_scheduled.specie) >= 0)
        assert np.all(np.asarray(o.elements_scheduled.specie) < o.nspecies)
    np.testing.assert_array_equal(cone.transfer_rates, direct.transfer_rates)
    np.testing.assert_array_equal(cone.ntransformations, direct.ntransformations)
    # Subsequent seeding must not reinitialize transfer matrices.
    rates, counts = cone.transfer_rates, cone.ntransformations
    _seed(cone, cone=True)
    assert cone.num_elements_scheduled() == 16
    assert cone.transfer_rates is rates
    assert cone.ntransformations is counts
    # The normal configuration lock is still enforced.
    with pytest.raises(WrongMode):
        cone.set_config('chemical:transfer_setup', '137Cs_rev')


@pytest.mark.parametrize('setup,baseline', [('metals', METALS), ('organics', ORGANICS)])
@pytest.mark.parametrize('particle,sediment', [(False, False), (True, False),
                                               (False, True), (True, True)])
def test_preset_keeps_only_supported_optional_irreversible_species(setup, baseline, particle, sediment):
    o = _model(setup)
    o.set_config('chemical:species:Particle_irreversible', particle)
    o.set_config('chemical:species:Sediment_irreversible', sediment)
    # Deliberately incompatible flags are removed by the preset.
    o.set_config('chemical:species:Colloid', True)
    o.set_config('chemical:species:Polymer', True)
    _seed(o, cone=True)
    expected = list(baseline)
    if particle:
        expected.insert(expected.index('Sediment reversible'), 'Particle irreversible')
    if sediment:
        expected.append('Sediment irreversible')
    _assert_species(o, tuple(expected), True, particle and sediment)


def test_switch_to_reversible_preset_resets_incompatible_species_and_flags():
    o = _model('organics')
    # Represent a stale selection from another setup before first seeding.
    for key in ('LMMcation', 'LMManion', 'Colloid', 'Humic_colloid', 'Polymer',
                'Particle_slowly_reversible', 'Particle_irreversible',
                'Sediment_slowly_reversible', 'Sediment_buried', 'Sediment_irreversible'):
        o.set_config('chemical:species:' + key, True)
    o.set_config('chemical:slowly_fraction', True)
    o.set_config('chemical:irreversible_fraction', True)
    o.set_config('chemical:transfer_setup', '137Cs_rev')
    _seed(o, cone=True)
    _assert_species(o, CS, False, False)


def test_custom_species_and_derived_flags_follow_final_user_selection():
    o = _model('custom')
    for key in ('Particle_slowly_reversible', 'Sediment_slowly_reversible',
                'Particle_irreversible', 'Sediment_irreversible'):
        o.set_config('chemical:species:' + key, True)
    # Remove one member of each pair. The other member must be retained.
    o.set_config('chemical:species:Particle_slowly_reversible', False)
    o.set_config('chemical:species:Sediment_irreversible', False)
    o.set_config('chemical:slowly_fraction', True)
    o.set_config('chemical:irreversible_fraction', True)
    _seed(o, cone=True)
    _assert_species(o, ('LMM', 'Particle reversible', 'Particle irreversible',
                        'Sediment reversible', 'Sediment slowly reversible'), False, False)
    # Species-list initialization is read-only once configuration is locked.
    o.init_species()
    _assert_species(o, ('LMM', 'Particle reversible', 'Particle irreversible',
                        'Sediment reversible', 'Sediment slowly reversible'), False, False)
