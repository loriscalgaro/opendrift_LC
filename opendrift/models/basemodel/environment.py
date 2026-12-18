import logging
from typing import OrderedDict, Dict, List
import traceback
import numpy as np
import pyproj

from opendrift.timer import Timeable
from opendrift.config import CONFIG_LEVEL_BASIC, CONFIG_LEVEL_ADVANCED
from opendrift.readers.basereader import BaseReader, standard_names
from opendrift.readers.basereader.consts import vector_pairs_xy
from opendrift.readers.reader_lazy import Reader
from opendrift.readers import reader_from_urlpath, reader_global_landmask
from opendrift.errors import NotCoveredError
from opendrift.models import physics_methods as pm

from opendrift.config import Configurable

logger = logging.getLogger(__name__)

# Broad quality limits for ordinary aquatic forcing (degrees Celsius, PSU).
# Model-specific bounded fields may supply config keys in valid_range.
ENVIRONMENT_RANGES = {
    'sea_water_temperature': (-5.0, 50.0),
    'sea_water_salinity': (0.0, 100.0),
}


def environment_range_bounds(limits, get_config):
    """Resolve inclusive numerical or configuration-defined limits."""
    return tuple(float(get_config(v) if isinstance(v, str) else v) for v in limits)


def environment_range_valid(values, limits):
    """One range check for scalar and profile values, including masks."""
    data = np.ma.asarray(values, dtype=float).filled(np.nan)
    lo, hi = limits
    return np.isfinite(data) & (data >= lo) & (data <= hi)


class Environment(Timeable, Configurable):
    readers: OrderedDict
    priority_list: OrderedDict
    required_variables: Dict

    discarded_readers: Dict

    proj_latlon = pyproj.Proj('+proj=latlong')

    __finalized__ = False

    # Provenance for the most recent get_environment() call. Codes are compact
    # uint8 values so provenance remains O(number of requested values) and does
    # not retain run history. The public get_environment() return signature is
    # intentionally unchanged.
    PROVENANCE_UNKNOWN = np.uint8(0)
    PROVENANCE_READER = np.uint8(1)
    PROVENANCE_CONSTANT = np.uint8(2)
    PROVENANCE_FALLBACK = np.uint8(3)
    PROVENANCE_HARD_MISSING = np.uint8(4)
    PROVENANCE_LABELS = {
        int(PROVENANCE_UNKNOWN): 'UNKNOWN',
        int(PROVENANCE_READER): 'READER',
        int(PROVENANCE_CONSTANT): 'CONSTANT',
        int(PROVENANCE_FALLBACK): 'FALLBACK',
        int(PROVENANCE_HARD_MISSING): 'HARD_MISSING',
    }

    def __init__(self, required_variables, _config):
        super().__init__()

        self.readers = OrderedDict()
        self.priority_list = OrderedDict()
        self.discarded_readers = {}

        self.required_variables = required_variables
        self._config = _config  # reference to simulation config

        # Ephemeral provenance for the most recent environment lookup. These
        # arrays are replaced on every get_environment() call. They are not a
        # trajectory history and therefore do not grow with simulation length.
        self.last_environment_provenance = {}
        self.last_environment_profile_provenance = {}
        self.last_environment_invalid = {}
        self.last_environment_provenance_sources = {}
        self.last_environment_source_available = {}
        self.last_environment_provenance_time = None

        # Add constant and fallback environment variables to config
        c = {}
        for v in self.required_variables:
            minval = maxval = units = None
            description_constant = 'Use constant value for %s' % v
            description_fallback = 'Fallback value for %s if not available from any reader' % v
            if v in standard_names:
                if 'valid_min' in standard_names[v]:
                    minval = standard_names[v]['valid_min']
                if 'valid_max' in standard_names[v]:
                    maxval = standard_names[v]['valid_max']
                if 'long_name' in standard_names[v]:
                    description_constant = description_fallback = standard_names[
                        v]['long_name']
                if 'units' in standard_names[v]:
                    units = standard_names[v]['units']
            c['environment:constant:%s' % v] = {
                'type': 'float',
                'min': minval,
                'max': maxval,
                'units': units,
                'default': None,
                'level': CONFIG_LEVEL_BASIC,
                'description': description_constant
            }
            c['environment:fallback:%s' % v] = {
                'type': 'float',
                'min': minval,
                'max': maxval,
                'units': units,
                'default': self.required_variables[v]['fallback'] if 'fallback'
                           in self.required_variables[v] else None,
                'level': CONFIG_LEVEL_BASIC,
                'description': description_fallback
            }
        self._add_config(c)

        self._add_config({
            'general:use_auto_landmask': {
                'type': 'bool',
                'default': True,
                'description':
                    'A built-in GSHHG global landmask is used if True, '
                    'otherwise landmask is taken from reader or fallback value.',
                'level': CONFIG_LEVEL_ADVANCED
            },
            'drift:current_uncertainty': {
                'type': 'float',
                'default': 0,
                'min': 0,
                'max': 5,
                'units': 'm/s',
                'description': 'Add gaussian perturbation with this standard deviation to current components at each time step',
                'level': CONFIG_LEVEL_ADVANCED
            },
            'drift:current_uncertainty_uniform': {
                'type': 'float',
                'default': 0,
                'min': 0,
                'max': 5,
                'units': 'm/s',
                'description': 'Add gaussian perturbation with this standard deviation to current components at each time step',
                'level': CONFIG_LEVEL_ADVANCED
            },
            'drift:max_speed': {
                'type': 'float',
                'default': 1,
                'min': 0,
                'max': np.inf,
                'units': 'seconds',
                'description': 'Typical maximum speed of elements, used to estimate reader buffer size',
                'level': CONFIG_LEVEL_ADVANCED
            },
            'readers:max_number_of_fails': {
                'type': 'int',
                'default': 1,
                'min': 0,
                'max': 1e6,
                'units': 'number',
                'description': 'Readers are discarded if they fail (e.g. corrupted data, og hanging servers) move than this number of times',
                'level': CONFIG_LEVEL_ADVANCED
            },
        })

        # Find variables which require profiles
        self.required_profiles = [
            var for var in self.required_variables
            if 'profiles' in self.required_variables[var] and
            self.required_variables[var]['profiles'] is True
        ]

        # Find variables which are desired, but not required
        self.desired_variables = [
            var for var in self.required_variables
            if 'important' in self.required_variables[var] and
            self.required_variables[var]['important'] is False
        ]

    def finalize(self, simulation_extent=None, start=None, end=None):
        """
        Prepare environment for simulation.

        Args:

            simulation_extent: The expected extent of the simulation.

            start: Expected start time of simulation.

            end: Expected end time of simulation.
        """

        if self.__finalized__ is False:
            # TODO: discard irrelevant readers
            self.__generate_constant_readers__()
            self.__add_auto_landmask__()
            self.__set_zero_velocity_on_land__()
            self.__assert_no_missing_variables__()
        if simulation_extent is not None:
            self.prepare_readers(simulation_extent, start, end)

        self.__finalized__ = True

    def prepare_readers(self, extent, start_time, end_time):
        if extent is not None:
            self.simulation_extent = extent
        for reader in self.readers.values():
            logger.debug(f'\tPreparing {reader.name} for extent {extent}')
            reader.prepare(extent=extent,
                           start_time=start_time,
                           end_time=end_time,
                           max_speed=self.get_config('drift:max_speed'))

    def __generate_constant_readers__(self):
        # Make constant readers if config environment:constant:<var> is set
        c = self.get_configspec('environment:constant:')
        mr = {}
        for var in list(c):
            if c[var]['value'] is not None:
                mr[var.split(':')[-1]] = c[var]['value']
        if len(mr) > 0:
            from opendrift.readers import reader_constant
            rc = reader_constant.Reader(mr)
            self.add_reader(rc, first=True)

    def __add_auto_landmask__(self):
        ##############################################################
        # If no landmask has been added, we determine it dynamically
        ##############################################################
        # TODO: some more error checking here
        # If landmask is requested, it shall not be obtained from other readers
        if self.get_config('general:use_auto_landmask', False) is True:
            if 'land_binary_mask' in self.priority_list:
                if 'global_landmask' in self.priority_list['land_binary_mask']:
                    self.priority_list['land_binary_mask'] = ['global_landmask']
                else:
                    if self.get_config(
                            'environment:constant:land_binary_mask') is None:
                        del self.priority_list['land_binary_mask']

        if self.get_config('general:use_auto_landmask', False) is True and \
                ('land_binary_mask' in self.required_variables and \
                'land_binary_mask' not in self.priority_list):
            if self.get_config('environment:constant:land_binary_mask') is None:
                logger.info('Adding a global landmask from GSHHG')
                self.timer_start('preparing main loop:loading global landmask')
                reader_landmask = reader_global_landmask.Reader()
                self.add_reader(reader_landmask)
                self.timer_end('preparing main loop:loading global landmask')
            else:
                logger.warning(
                    'Using constant reader for land_binary_mask, '
                    'although config general:use_auto_landmask is True')

    def __set_zero_velocity_on_land__(self):
        """Readers whose land_binary_mask is used get zero velocity on land"""
        own_mask = [] if self.get_config('general:use_auto_landmask', False) \
            else self.priority_list.get('land_binary_mask', [])
        for reader in self.readers.values():
            if reader.is_lazy is False:
                reader = getattr(reader, 'reader', reader)  # unwrap lazy reader
                if hasattr(reader, 'zero_velocity_on_land'):
                    reader.zero_velocity_on_land = reader.name in own_mask

    def __assert_no_missing_variables__(self):
        missing_variables = self.missing_variables()
        if len(missing_variables) > 0:
            has_fallback = [
                var for var in missing_variables if
                (self.get_config(f'environment:fallback:{var}') is not None or
                 self.get_config(f'environment:constant:{var}') is not None)
            ]
            has_no_fallback = [
                var for var in missing_variables
                if (self.get_config(f'environment:fallback:{var}') is None and
                    self.get_config(f'environment:constant:{var}') is None)
            ]
            if len(has_fallback) > 0:  # == missing_variables:
                logger.info('Fallback values will be used for the following '
                            'variables which have no readers: ')
                for var in has_fallback:
                    logger.info(
                        '\t%s: %f' %
                        (var, self.get_config(f'environment:fallback:{var}')))
            if len(has_no_fallback) > 0 and len(
                    self._lazy_readers()) == 0:  # == missing_variables:
                logger.warning(
                    'No readers added for the following variables: ' +
                    str(has_no_fallback))
                raise ValueError('Readers must be added for the '
                                 'following required variables: ' +
                                 str(has_no_fallback))

    def add_readers_from_file(self, filename, lazy=True):
        with open(filename, 'r') as f:
            sources = f.readlines()
            sources = [line.strip() for line in sources if line[0] != '#']
            self.add_readers_from_list(sources, lazy=lazy)

    def add_readers_from_list(self,
                              urls,
                              lazy=True,
                              variables=None):
        '''Make readers from a list of URLs or paths to netCDF datasets'''

        if isinstance(urls, str):
            urls = [urls]
        urls = [u.strip() for u in urls]  # strip whitespace
        if lazy is True:
            from opendrift.readers.reader_lazy import Reader
            readers = [Reader(u) for u in urls]
            self.add_reader(readers, variables=variables)
            return

        readers = [reader_from_urlpath(u) for u in urls]
        self.add_reader([r for r in readers if r is not None],
                        variables=variables)

    def add_reader(self, readers, variables=None, first=False):
        """Add one or more readers providing variables used by this model.

        Method may be called subsequently to add more readers
        for other variables.

        Args:
            readers: one or more (list) Reader objects.

            variables (optional): list of strings of standard_name of variables to be provided by this/these reader(s).
            first: Set to True if this reader should be set as first option
        """

        # Convert any strings to lists, for looping
        if isinstance(variables, str):
            variables = [variables]
        if isinstance(readers, BaseReader):
            readers = [readers]
        if isinstance(readers, Reader):
            readers = [readers]

        for reader in readers:
            # Check if input class is of correct type
            if not isinstance(reader, BaseReader) and \
                    not hasattr(reader, '_lazyname'):
                raise TypeError('Please provide Reader object')

            # Check that reader class contains the requested variables
            if variables is not None:
                missingVariables = set(variables) - set(reader.variables)
                if missingVariables:
                    raise ValueError(
                        'Reader %s does not provide variables: %s' %
                        (reader.name, list(missingVariables)))

            # Finally add new reader to list
            if reader.name in self.readers:
                # Reader names must be unique, adding integer
                for n in range(99999):
                    tmp_name = reader.name + '_%d' % n
                    if tmp_name not in self.readers:
                        reader.name = tmp_name
                        break

            self.readers[reader.name] = reader
            logger.debug('Added reader ' + reader.name)

            # Add this reader for each of the given variables
            if reader.is_lazy is False:
                for variable in variables if variables else reader.variables:
                    if variable in list(self.priority_list):
                        if reader.name not in self.priority_list[variable]:
                            if first is True:
                                self.priority_list[variable].insert(
                                    0, reader.name)
                            else:
                                self.priority_list[variable].append(reader.name)
                    else:
                        self.priority_list[variable] = [reader.name]

        # Remove/hide variables not needed by the current trajectory model
        for variable in list(self.priority_list):
            if variable not in self.required_variables:
                del self.priority_list[variable]

    def list_environment_variables(self):
        """Return list of all variables provided by the added readers."""
        variables = []
        for reader in self.readers:
            variables.extend(self.readers[reader].variables)
        return variables

    def get_reader_groups(self, variables=None):
        """Find which groups of variables are provided by the same readers.

        This function loops through 'priority_list' (see above) and groups
        all variables returned by the same readers in the same order. This
        allows asking readers for several variables simultaneously,
        improving performance. Used by method 'get_environment'.

        Returns:
            variable_groups: list of lists of (environment) variables.
            reader_groups: list of list of reader names, corresponding to
            each of the variable_groups.
        """
        if variables is None:
            variables = list(self.required_variables)
        reader_groups = []
        # Find all unique reader groups
        for variable, readers in self.priority_list.items():
            if (variable in variables) and (readers not in reader_groups):
                reader_groups.append(readers)
        # Find all variables returned by the same reader group
        variable_groups = [None] * len(reader_groups)
        for variable, readers in self.priority_list.items():
            if variable not in variables:
                continue
            for i, readerGroup in enumerate(reader_groups):
                if readers == readerGroup:
                    if variable_groups[i]:
                        variable_groups[i].append(variable)
                    else:
                        variable_groups[i] = [variable]

        missing_variables = list(
            set(variables) - set(self.priority_list.keys()))

        return variable_groups, reader_groups, missing_variables

    @classmethod
    def provenance_label(cls, code):
        """Return the stable label for an environment provenance code."""
        return cls.PROVENANCE_LABELS.get(int(code), 'UNKNOWN')

    @staticmethod
    def _is_constant_reader(reader):
        """Return True for OpenDrift's explicit environment constant reader."""
        module = getattr(reader.__class__, '__module__', '')
        return module.endswith('.reader_constant')

    def get_last_environment_provenance(self, variable=None, profiles=False, copy=True):
        """Return provenance for the most recent ``get_environment`` call.

        The returned provenance describes accepted source values and fallbacks.
        The public return signature of ``get_environment`` is unchanged.
        """
        data = (self.last_environment_profile_provenance if profiles
                else self.last_environment_provenance)
        if variable is not None:
            value = data.get(variable)
            if value is None:
                return None
            return value.copy() if copy else value
        if copy:
            return {name: value.copy() for name, value in data.items()}
        return data

    def filter_last_environment_provenance(self, keep, validate_only=False):
        """Validate complete particle alignment before filtering either provenance map."""
        keep = np.asarray(keep, dtype=bool)
        if keep.ndim != 1:
            raise RuntimeError('Provenance survivor mask misaligned')
        for name, value in self.last_environment_provenance.items():
            if np.shape(value) != keep.shape:
                raise RuntimeError('Scalar provenance misaligned: ' + name)
        for name, value in self.last_environment_profile_provenance.items():
            if np.ndim(value) != 2 or np.shape(value)[1] != keep.size:
                raise RuntimeError('Profile provenance misaligned: ' + name)
        invalid_masks = getattr(self, 'last_environment_invalid', {})
        for (name, profile), value in invalid_masks.items():
            if ((not profile and np.shape(value) != keep.shape) or
                    (profile and (np.ndim(value) != 2 or np.shape(value)[1] != keep.size))):
                raise RuntimeError('Bounded source rejection mask misaligned: ' + name)
        if not validate_only:
            for (name, profile), value in invalid_masks.items():
                invalid_masks[name, profile] = (
                    value[:, keep] if profile else value[keep])
            for name, value in self.last_environment_provenance.items():
                self.last_environment_provenance[name] = np.asarray(value)[keep]
            for name, value in self.last_environment_profile_provenance.items():
                self.last_environment_profile_provenance[name] = np.asarray(value)[:, keep]

    @staticmethod
    def _qualify_bounded_source(name, values, limits, temperature_kelvin=None):
        data = np.ma.asarray(values, dtype=float).filled(np.nan)
        if name == 'sea_water_temperature':
            # Prefer declared source units. Retain the legacy Kelvin heuristic
            # only where the reader has no recognized temperature units.
            if temperature_kelvin is True:
                data = data - 273.15
            elif temperature_kelvin is None:
                data = np.where(data > 100.0, data - 273.15, data)
        valid = environment_range_valid(data, limits)
        invalid = np.isfinite(data) & ~valid
        return np.ma.array(data, mask=~valid), invalid

    def _lazy_readers(self):
        return [r for r in self.readers if self.readers[r].is_lazy is True]

    def _unlazy_readers(self):
        return [r for r in self.readers if self.readers[r].is_lazy is False]

    def _initialise_next_lazy_reader(self):
        '''Returns reader if successful and None if no more readers'''

        lazy_readers = self._lazy_readers()

        if len(lazy_readers) == 0:
            return None

        lazyname = lazy_readers[0]
        reader = self.readers[lazyname]

        try:
            reader.initialise()
        except Exception as e:
            logger.debug(e)
            logger.warning('Reader could not be initialised, and is'
                           ' discarded: ' + lazyname)
            self.discard_reader(reader, reason='could not be initialized')
            return self._initialise_next_lazy_reader()  # Call self

        reader.set_buffer_size(max_speed=self.get_config('drift:max_speed'))
        # Update reader lazy name with actual name
        self.readers[reader.name] = \
            self.readers.pop(lazyname)
        for var in reader.variables:
            if var in list(self.priority_list):
                self.priority_list[var].append(reader.name)
            else:
                self.priority_list[var] = [reader.name]
        # Remove variables not needed
        for variable in list(self.priority_list):
            if variable not in self.required_variables:
                del self.priority_list[variable]
        self.__set_zero_velocity_on_land__()

        return reader

    def discard_reader_if_not_relevant(self, reader, time):
        if reader.is_lazy:
            return False
        if reader.start_time is not None and reader.always_valid is False:
            history_time = getattr(self, '_restart_elevation_history_time', None)
            retain_for_history = (history_time is not None and
                                  'sea_surface_height' in reader.variables and
                                  reader.covers_time(history_time))
            if hasattr(self, 'expected_end_time'
                      ) and reader.start_time > self.expected_end_time:
                self.discard_reader(reader, 'starts after simulation end')
                return True
            if hasattr(self,
                       'start_time') and reader.end_time < self.start_time and not retain_for_history:
                self.discard_reader(reader, 'ends before simuation start')
                return True
            if time is not None and reader.end_time < time and not retain_for_history:
                self.discard_reader(reader, 'ends before simuation is finished')
                return True
        if len(set(self.required_variables) & set(reader.variables)) == 0:
            self.discard_reader(
                reader, reason='does not contain any relevant variables')
            return True
        if not hasattr(reader, 'checked_for_overlap'):
            if not reader.global_coverage():
                if not hasattr(self, 'simulation_extent'):
                    logger.warning(
                        'Simulation has no simulation_extent, cannot check reader coverage'
                    )
                    return False
                # Use reader-native geographic bounds when available. Some
                # installed readers implement only the shared xy2lonlat API.
                bounds_method = getattr(reader, 'lonlat_bounds', None)
                if callable(bounds_method):
                    bbox = bounds_method()
                else:
                    corners = reader.xy2lonlat(
                        [reader.xmin, reader.xmin, reader.xmax, reader.xmax],
                        [reader.ymax, reader.ymin, reader.ymax, reader.ymin])
                    bbox = (np.min(corners[0]), np.min(corners[1]),
                            np.max(corners[0]), np.max(corners[1]))
                rlonmin = bbox[0]
                rlonmax = bbox[2]
                rlatmin = bbox[1]
                rlatmax = bbox[3]
                # This seems like a fix e.g. for TOPAZ5
                # TODO: We might handle the case of a dataset which covers the pole(s) in lonlat_bounds as well
                if hasattr(
                        reader, 'proj4'
                ) and 'stere' in reader.proj4 and 'lat_0=90' in reader.proj4:
                    rlatmax = 90
                if hasattr(
                        reader, 'proj4'
                ) and 'stere' in reader.proj4 and 'lat_0=-90' in reader.proj4:
                    rlatmin = -90
                if rlatmin > self.simulation_extent[3]:
                    self.discard_reader(reader, reason='too far north')
                    return True
                if rlatmax < self.simulation_extent[1]:
                    self.discard_reader(reader, reason='too far south')
                    return True
                # Disabling below checks, as +/-360 deg is not considered
                #if rlonmax < self.simulation_extent[0]:
                #    self.discard_reader(reader, reason='too far west')
                #    return True
                #if rlonmin > self.simulation_extent[2]:
                #    self.discard_reader(reader, reason='too far east')
                #    return True
            reader.checked_for_overlap = True

        return False  # Reader is not discarded

    def discard_reader(self, reader, reason):
        readername = reader.name
        logger.debug('Discarding reader (%s): %s' % (reason, readername))
        del self.readers[readername]
        self.discarded_readers[readername] = reason

        # Remove from priority list
        for var in self.priority_list.copy():
            self.priority_list[var] = [
                r for r in self.priority_list[var] if r != readername
            ]
            if len(self.priority_list[var]) == 0:
                del self.priority_list[var]

    def missing_variables(self):
        """Return list of all variables for which no reader has been added."""
        return [
            var for var in self.required_variables
            if var not in self.priority_list
        ]

    def get_environment(self,
                        variables,
                        time,
                        lon,
                        lat,
                        z,
                        profiles=None,
                        profiles_depth=None,
                        element_ID=None):
        '''Retrieve environmental variables at requested positions.

        Args:

            variables: list of variable names

            time: time to get environment for

            lon: array of longitudes

            lat: array of latitudes

            z: depth to get value for

            profiles: list of variables for which profiles are needed

            profiles_depth: depth of profiles in meters, as a positive number

            element_ID: ID of actual elements, for the readers that might provide data based on this ID (exception)

        Updates:
            Buffer (raw data blocks) for each reader stored for performance:
                [readers].var_block_before (last before requested time)
                [readers].var_block_after (first after requested time)
                - lists of one ReaderBlock per variable group: time, x, y, [vars]

        Returns:
            environment: recarray with variables as named attributes,
                         interpolated to requested positions/time.

        '''
        assert self.__finalized__ is True, 'The environment has not been finalized.'

        self.timer_start('main loop:readers')
        # Clear stale provenance immediately. A failing lookup must never leave
        # metadata from an earlier timestep looking current.
        self.last_environment_provenance = {}
        self.last_environment_profile_provenance = {}
        self.last_environment_invalid = {}
        self.last_environment_provenance_sources = {}
        self.last_environment_source_available = {}
        self.last_environment_provenance_time = time

        # Initialise ndarray to hold environment variables
        dtype = [(var, np.float32) for var in variables]
        env = np.ma.array(np.zeros(len(lon)) * np.nan, dtype=dtype)

        num_elements_active = len(lon)

        # Discard any existing readers which are not relevant
        for readername, reader in self.readers.copy().items():
            self.discard_reader_if_not_relevant(reader, time)

        if profiles_depth is None:
            z_arr = np.asarray(z)
            profiles_depth = np.abs(z_arr).max() if z_arr.size > 0 else 0.0
        if 'drift:truncate_ocean_model_below_m' in self._config:
            truncate_depth = self.get_config(
                'drift:truncate_ocean_model_below_m')
            if truncate_depth is not None:
                logger.debug('Truncating ocean models below %s m' %
                             truncate_depth)
                z = z.copy()
                z[z < -truncate_depth] = -truncate_depth
                profiles_depth = np.minimum(profiles_depth, truncate_depth)

        # Initialise more lazy readers if necessary
        missing_variables = ['missingvar']
        while (len(missing_variables) > 0 and len(self._lazy_readers()) > 0):
            variable_groups, reader_groups, missing_variables = \
                self.get_reader_groups(variables)
            if hasattr(self, 'desired_variables'):
                missing_variables = list(
                    set(missing_variables) - set(self.desired_variables))
            if len(missing_variables) > 0:
                logger.debug('Variables not covered by any reader: ' +
                             str(missing_variables))
                reader = 'NotNone'
                while reader is not None:
                    reader = self._initialise_next_lazy_reader()
                    if reader is not None:
                        if self.discard_reader_if_not_relevant(reader, time):
                            reader = None
                    if reader is not None:
                        if (reader.covers_time(time) and
                                len(reader.covers_positions(lon, lat)[0]) > 0):
                            missing_variables = list(
                                set(missing_variables) - set(reader.variables))
                            if len(missing_variables) == 0:
                                break  # We cover now all variables

        # For each variable/reader group:
        variable_groups, reader_groups, missing_variables = \
            self.get_reader_groups(variables)

        # Keep current-call source provenance separately from the returned
        # numerical values. Finite fallbacks are preloaded below for historical
        # OpenDrift behavior, so numerical equality cannot identify fallback use.
        provenance = {
            var: np.full(num_elements_active, self.PROVENANCE_UNKNOWN, dtype=np.uint8)
            for var in variables
        }
        profile_provenance = {}
        rejected = {}
        bounded_ranges = {}
        for var in variables:
            limits = self.required_variables.get(var, {}).get(
                'valid_range', ENVIRONMENT_RANGES.get(var))
            if limits is not None:
                limits = environment_range_bounds(limits, self.get_config)
                if not (np.all(np.isfinite(limits)) and limits[0] < limits[1]):
                    raise ValueError(f'Invalid environmental limits for {var}: {limits}')
                bounded_ranges[var] = limits
                constant = self.get_config(f'environment:constant:{var}', None)
                if constant is not None and not environment_range_valid(constant, limits):
                    raise ValueError(f'Invalid environmental constant for {var}: {constant}')

        # Independent scalar lookups retain the first valid provider per cell.
        # Do not extend this rule to vector families (including native custom
        # axis components), coupled wave spectra, or requested profiles.
        coupled = {name for pair in vector_pairs_xy for name in pair}
        profile_variables = set(profiles) if profiles is not None else set()
        # OceanDrift uses T/S profiles only during profile-enabled vertical
        # mixing. Models without this switch explicitly request these profiles
        # for their own physics (e.g. OpenBerg). Do not retry diagnostic pH.
        consumed_profiles = (profile_variables & ENVIRONMENT_RANGES.keys()
                             if (self.get_config('vertical_mixing:TSprofiles', True) and
                                 self.get_config('drift:vertical_mixing', True)) else set())
        scalar_variables = {
            var for var in variables
            if var in self.required_variables and var not in coupled
            and (var not in profile_variables or var in bounded_ranges)
            and not var.startswith(('x_', 'y_', 'eastward_', 'northward_',
                                    'upward_', 'downward_', 'sea_surface_wave_',
                                    'sea_surface_wind_wave_', 'sea_surface_swell_wave_'))
        }

        for variable in variables:  # Fill with fallback value if no reader
            co = self.get_config('environment:fallback:%s' % variable)
            if co is not None:
                if (variable in bounded_ranges and
                        not environment_range_valid(co, bounded_ranges[variable])):
                    raise ValueError(f'Invalid environmental fallback for {variable}: {co}')
                env[variable] = np.ma.ones(env[variable].shape) * co

        for variable_group, reader_group in zip(variable_groups, reader_groups):
            logger.debug('----------------------------------------')
            logger.debug('Variable group %s' % (str(variable_group)))
            logger.debug('----------------------------------------')
            missing_indices = np.array(range(len(lon)))
            group_bounded = set(variable_group) & bounded_ranges.keys()
            # Additional bounded/profile queries must not overwrite previously
            # accepted unrelated scalar or coupled data.
            ordinary = np.ones(len(lon), dtype=bool) if group_bounded else None
            # For each reader:
            for reader_name in reader_group:
                logger.debug('Calling reader ' + reader_name)
                logger.debug('----------------------------------------')
                self.timer_start('main loop:readers:' +
                                 reader_name.replace(':', '<colon>'))
                reader = self.readers[reader_name]
                if not reader.covers_time(time):
                    logger.debug('\tOutside time coverage of reader.')
                    if reader_name == reader_group[-1]:
                        if self._initialise_next_lazy_reader() is not None:
                            logger.debug(
                                'Missing variables: calling get_environment recursively'
                            )
                            return self.get_environment(variables, time, lon,
                                                        lat, z, profiles,
                                                        profiles_depth, element_ID=element_ID)
                    continue
                # Fetch given variables at given positions from current reader
                if reader._element_ID is not None:
                    logger.debug(f'Setting _element_ID for reader {reader_name}')
                    reader._element_ID = element_ID[missing_indices]
                try:
                    logger.debug('Data needed for %i elements' %
                                 len(missing_indices))
                    # Check if vertical profiles are requested from reader
                    if profiles is not None:
                        profiles_from_reader = list(
                            set(variable_group) & set(profiles))
                        if profiles_from_reader == []:
                            profiles_from_reader = None
                    else:
                        profiles_from_reader = None
                    env_tmp, env_profiles_tmp = \
                        reader.get_variables_interpolated(
                            variable_group, profiles = profiles_from_reader,
                            profiles_depth = profiles_depth, time = time,
                            lon=lon[missing_indices], lat=lat[missing_indices],
                            z=z[missing_indices], rotate_to_proj=self.proj_latlon)

                except NotCoveredError as e:
                    logger.info(e)
                    self.timer_end('main loop:readers:' +
                                   reader_name.replace(':', '<colon>'))
                    if reader_name == reader_group[-1]:
                        if self._initialise_next_lazy_reader() is not None:
                            logger.debug(
                                'Missing variables: calling get_environment recursively'
                            )
                            return self.get_environment(variables, time, lon,
                                                        lat, z, profiles,
                                                        profiles_depth, element_ID=element_ID)
                    continue

                except Exception as e:  # Unknown error
                    # TODO:
                    # This could e.g. be due to corrupted files or
                    # hangig thredds-servers. A reader could be discarded
                    # after e.g. 3 such failed attempts
                    logger.info('========================')
                    logger.exception(e)
                    logger.debug(traceback.format_exc())
                    logger.info('========================')

                    reader.number_of_fails = reader.number_of_fails + 1
                    max_fails = self.get_config('readers:max_number_of_fails')
                    if reader.number_of_fails > max_fails:
                        logger.warning(
                            f'Reader {reader.name} is discarded after failing '
                            f'more times than allowed ({max_fails})')
                        self.discard_reader(
                            reader,
                            reason=f'failed more than {max_fails} times')

                    self.timer_end('main loop:readers:' +
                                   reader_name.replace(':', '<colon>'))
                    if reader_name == reader_group[-1]:
                        if self._initialise_next_lazy_reader() is not None:
                            logger.debug(
                                'Missing variables: calling get_environment recursively'
                            )
                            return self.get_environment(variables, time, lon,
                                                        lat, z, profiles,
                                                        profiles_depth, element_ID=element_ID)
                    continue

                temperature_kelvin = None
                if 'sea_water_temperature' in group_bounded:
                    # Structured and native NetCDF readers already expose their
                    # mapped data variable; use its units without reader-specific logic.
                    dataset = getattr(reader, 'Dataset', None)
                    if dataset is None:
                        dataset = getattr(reader, 'dataset', None)
                    mapping = getattr(reader, 'variable_mapping', None) or {}
                    native = mapping.get('sea_water_temperature', 'sea_water_temperature')
                    source = getattr(dataset, 'variables', {}).get(native)
                    units = getattr(source, 'attrs', {}).get('units', getattr(source, 'units', ''))
                    units = str(units).lower().replace('_', '').replace(' ', '')
                    if units in ('k', 'kelvin', 'degreekelvin', 'degreeskelvin', 'degk', 'degreek', 'degreesk'):
                        temperature_kelvin = True
                    elif units in ('c', 'celsius', 'degc', 'degreec', 'degreesc', 'degreecelsius', 'degreescelsius', '\u00b0c'):
                        temperature_kelvin = False
                # Copy retrieved variables to env array, and mask nan-values
                for var in variable_group:
                    if var not in self.required_variables:
                        logger.debug('Not returning env-variable: ' + var)
                        continue
                    if var not in env.dtype.names:
                        continue  # Skipping variables that are only used to derive needed variables
                    selected = (slice(None) if ordinary is None or var in group_bounded
                                or np.all(ordinary) else ordinary)
                    target_indices = missing_indices[selected]
                    if not len(target_indices):
                        continue
                    raw = env_tmp[var][0:len(missing_indices)][selected]
                    if var in group_bounded:
                        incoming, invalid = self._qualify_bounded_source(
                            var, raw, bounded_ranges[var], temperature_kelvin)
                        if np.any(invalid):
                            rejected.setdefault((var, False), np.zeros(num_elements_active, dtype=bool))[
                                target_indices[invalid]] = True
                    else:
                        incoming = np.ma.masked_invalid(raw)
                    incoming.data[np.ma.getmaskarray(incoming)] = 0
                    incoming = incoming.astype('float32')
                    source_code = (
                        self.PROVENANCE_CONSTANT
                        if self._is_constant_reader(reader)
                        else self.PROVENANCE_READER
                    )
                    valid_incoming = ~np.ma.getmaskarray(incoming)
                    if var in scalar_variables:
                        # A finite preloaded fallback is not a reader value.
                        # UNKNOWN marks cells still awaiting a valid provider.
                        write = (valid_incoming & np.isfinite(incoming.data) &
                                 (provenance[var][target_indices] == self.PROVENANCE_UNKNOWN))
                        indices = target_indices[write]
                        env[var][indices] = incoming[write]
                        provenance[var][indices] = source_code
                    else:
                        # Retain existing assignment/provenance for coupled
                        # variables and profile requests pending separate review.
                        env[var][target_indices] = incoming
                        provenance[var][target_indices] = self.PROVENANCE_UNKNOWN
                        if np.any(valid_incoming):
                            provenance[var][target_indices[valid_incoming]] = source_code

                    if (profiles_from_reader is not None and var in profiles_from_reader
                            and env_profiles_tmp is not None and var in env_profiles_tmp):
                        if 'env_profiles' not in locals():
                            env_profiles = ({'z': env_profiles_tmp['z']} if group_bounded
                                            else env_profiles_tmp)
                        if var in group_bounded:
                            # Keep the first accepted provider for each actual
                            # depth cell. A different reader grid is interpolated
                            # only inside its support, without bridging NaNs.
                            source_z = np.asarray(env_profiles_tmp['z'], dtype=float)
                            dest_z = np.asarray(env_profiles['z'], dtype=float)
                            raw_profile = np.ma.atleast_2d(env_profiles_tmp[var])[:, :len(missing_indices)][:, selected]
                            profile, invalid = self._qualify_bounded_source(
                                var, raw_profile, bounded_ranges[var], temperature_kelvin)
                            if (source_z.ndim != 1 or dest_z.ndim != 1 or
                                    profile.shape != (source_z.size, len(target_indices)) or
                                    not np.all(np.isfinite(source_z)) or not np.all(np.isfinite(dest_z))):
                                raise RuntimeError(f'Invalid environmental profile grid for {var}')
                            if not np.array_equal(source_z, dest_z):
                                order = np.argsort(source_z)
                                if np.any(np.diff(source_z[order]) <= 0):
                                    raise RuntimeError(f'Duplicate environmental profile depths for {var}')
                                data = profile.filled(np.nan)
                                profile = np.ma.masked_invalid(np.column_stack([
                                    np.interp(dest_z, source_z[order], column[order], left=np.nan, right=np.nan)
                                    for column in data.T]))
                                if np.any(invalid):
                                    invalid = np.column_stack([
                                        np.interp(dest_z, source_z[order], column[order], left=0., right=0.) > 0
                                        for column in invalid.T])
                                else:
                                    invalid = np.zeros(profile.shape, dtype=bool)
                            if var not in profile_provenance:
                                env_profiles[var] = np.ma.masked_all((dest_z.size, num_elements_active), dtype='float32')
                                profile_provenance[var] = np.full(env_profiles[var].shape, self.PROVENANCE_UNKNOWN, dtype=np.uint8)
                            codes = profile_provenance[var][:, target_indices]
                            write = ~np.ma.getmaskarray(profile) & (codes == self.PROVENANCE_UNKNOWN)
                            rows, cols = np.nonzero(write)
                            env_profiles[var][rows, target_indices[cols]] = profile[rows, cols]
                            profile_provenance[var][rows, target_indices[cols]] = source_code
                            if np.any(invalid):
                                rows, cols = np.nonzero(invalid)
                                rejected.setdefault((var, True), np.zeros(env_profiles[var].shape, dtype=bool))[
                                    rows, target_indices[cols]] = True
                            continue
                        if var not in env_profiles and var in env_profiles_tmp:
                            # First reader group providing this profile
                            env_profiles[var] = np.ma.masked_all(
                                (len(env_profiles['z']), len(lon)), dtype='float32')
                        # TODO: fix to be checked
                        if var in env_profiles and var in env_profiles_tmp:
                            # If one profile has fewer vertical layers than
                            # the other, we use only the overlapping part
                            if len(env_profiles['z']) != len(
                                    env_profiles_tmp['z']):
                                logger.debug('Warning: different number of '
                                             ' vertical layers: %s and %s' %
                                             (len(env_profiles['z']),
                                              len(env_profiles_tmp['z'])))
                            z_ind = np.arange(
                                np.minimum(
                                    len(env_profiles['z']),
                                    len(env_profiles_tmp['z'])))
                            # len(missing_indices) since 2 points might have been added and not removed
                            env_profiles_tmp[var] = np.ma.atleast_2d(
                                env_profiles_tmp[var])
                            incoming_profile = np.ma.masked_invalid(
                                env_profiles_tmp[var][z_ind,0:len(missing_indices)][:, selected])
                            incoming_profile.data[np.ma.getmaskarray(incoming_profile)] = 0
                            incoming_profile = incoming_profile.astype('float32')
                            env_profiles[var][np.ix_(z_ind, target_indices)] = incoming_profile

                            if (var not in profile_provenance or
                                    profile_provenance[var].shape != env_profiles[var].shape):
                                profile_provenance[var] = np.full(
                                    env_profiles[var].shape,
                                    self.PROVENANCE_UNKNOWN,
                                    dtype=np.uint8)
                                existing_valid = ~np.ma.getmaskarray(
                                    np.ma.masked_invalid(env_profiles[var]))
                                profile_provenance[var][existing_valid] = source_code
                            target_provenance = profile_provenance[var][
                                np.ix_(z_ind, target_indices)].copy()
                            target_provenance[:] = self.PROVENANCE_UNKNOWN
                            valid_profile = ~np.ma.getmaskarray(incoming_profile)
                            target_provenance[valid_profile] = source_code
                            profile_provenance[var][
                                np.ix_(z_ind, target_indices)] = target_provenance

                            # For profiles with different numbers of layers, we extrapolate
                            if env_profiles[var].shape[0] > 1:
                                # Mask first: data under a mask is uninitialised
                                missingbottom = np.ma.getmaskarray(
                                    env_profiles[var][-1, :]) | np.isnan(
                                    np.ma.getdata(env_profiles[var][-1, :]))
                                env_profiles[var][
                                    -1, missingbottom] = env_profiles[var][
                                        -2, missingbottom]
                                profile_provenance[var][
                                    -1, missingbottom] = profile_provenance[var][
                                        -2, missingbottom]

                # Detect elements with missing data, for present reader group
                if group_bounded:
                    other = [var for var in variable_group if var not in group_bounded]
                    ordinary_missing = np.zeros(len(missing_indices), dtype=bool)
                    independent = all(v in scalar_variables for v in other)
                    for var in other:
                        if independent:
                            ordinary_missing |= provenance[var][missing_indices] == self.PROVENANCE_UNKNOWN
                        else:
                            ordinary_missing |= np.ma.getmaskarray(np.ma.masked_invalid(
                                env_tmp[var][:len(missing_indices)]))
                    ordinary_missing &= ordinary
                    combined_mask = ordinary_missing.copy()
                    for var in group_bounded:
                        combined_mask |= provenance[var][missing_indices] == self.PROVENANCE_UNKNOWN
                        if var in consumed_profiles:
                            if var not in profile_provenance:
                                combined_mask[:] = True
                            else:
                                combined_mask |= np.any(profile_provenance[var][:, missing_indices] == self.PROVENANCE_UNKNOWN, axis=0)
                    ordinary = ordinary_missing[combined_mask]
                    missing_indices = missing_indices[combined_mask]
                else:
                    if not hasattr(env_tmp[variable_group[0]], 'mask'):
                        env_tmp[variable_group[0]] = np.ma.masked_invalid(
                            env_tmp[variable_group[0]])
                    try:
                        del combined_mask
                    except:
                        pass
                    if all(var in scalar_variables for var in variable_group):
                        # Continue only for cells still missing an accepted scalar.
                        combined_mask = np.zeros(len(missing_indices), dtype=bool)
                        for var in variable_group:
                            combined_mask |= (provenance[var][missing_indices] ==
                                              self.PROVENANCE_UNKNOWN)
                    else:
                        # Preserve the existing reader query schedule for mixed
                        # vector/profile groups as well as other coupled groups.
                        for var in variable_group:
                            tmp_var = np.ma.masked_invalid(env_tmp[var])
                            if 'combined_mask' not in locals():
                                combined_mask = np.ma.getmask(tmp_var)
                            else:
                                combined_mask = \
                                    np.ma.mask_or(combined_mask,
                                                  np.ma.getmask(tmp_var),
                                                  shrink=False)
                    try:
                        if len(missing_indices) != len(combined_mask):
                            # TODO: mask mismatch due to 2 added points
                            raise ValueError('Mismatch of masks')
                        missing_indices = missing_indices[combined_mask]
                    except Exception as ex:  # Not sure what is happening here
                        logger.info('Problems setting mask on missing_indices!')
                        logger.exception(ex)
                if (type(missing_indices) == np.int64) or (type(missing_indices)
                                                           == np.int32):
                    missing_indices = []
                self.timer_end('main loop:readers:' +
                               reader_name.replace(':', '<colon>'))
                if len(missing_indices) == 0:
                    logger.debug('Obtained data for all elements.')
                    break
                else:
                    logger.debug('Data missing for %i elements.' %
                                 (len(missing_indices)))
                    if len(self._lazy_readers()) > 0:
                        if self._initialise_next_lazy_reader() is not None:
                            logger.warning(
                                'Missing variables: calling get_environment recursively'
                            )
                            return self.get_environment(variables, time, lon,
                                                        lat, z, profiles, profiles_depth, element_ID=element_ID)

        logger.debug('---------------------------------------')
        logger.debug('Finished processing all variable groups')

        self.timer_start('main loop:readers:postprocessing')
        #for var in self.fallback_values:
        #    if (var not in variables) and (profiles is None
        #                                   or var not in profiles):
        #        continue
        for var in variables:
            fallback = self.get_config(f'environment:fallback:{var}')
            if fallback is None:
                if var in bounded_ranges and var in profile_variables:
                    if 'env_profiles' not in locals():
                        env_profiles = {'z': [0, -profiles_depth]}
                    if var not in env_profiles:
                        env_profiles[var] = np.ma.masked_all((len(env_profiles['z']), num_elements_active), dtype='float32')
                        profile_provenance[var] = np.full(env_profiles[var].shape, self.PROVENANCE_UNKNOWN, dtype=np.uint8)
                unresolved = provenance[var] == self.PROVENANCE_UNKNOWN
                provenance[var][unresolved] = self.PROVENANCE_HARD_MISSING
                if var in profile_provenance:
                    unresolved_profile = (
                        profile_provenance[var] == self.PROVENANCE_UNKNOWN)
                    profile_provenance[var][unresolved_profile] = \
                        self.PROVENANCE_HARD_MISSING
                continue

            mask = np.ma.getmaskarray(env[var])
            if np.any(mask):
                logger.debug(
                    '    Using fallback value %s for %s for %s elements' %
                    (fallback, var, np.sum(mask)))
                env[var][mask] = fallback

            # Finite defaults are also preloaded for variables with no usable
            # reader at this timestep. Provenance, not value equality, records
            # that those cells are fallback-derived.
            unresolved = provenance[var] == self.PROVENANCE_UNKNOWN
            provenance[var][unresolved] = self.PROVENANCE_FALLBACK

            # Profiles
            if profiles is not None and var in profiles:
                if 'env_profiles' not in locals():
                    logger.debug('Creating empty dictionary for profiles not '
                                 'profided by any reader: ' +
                                 str(self.required_profiles))
                    env_profiles = {'z': [0, -profiles_depth]}
                if var not in env_profiles:
                    logger.debug(
                        '      Using fallback value %s for %s for all profiles'
                        % (fallback, var))
                    env_profiles[var] = fallback*\
                        np.ma.ones((len(env_profiles['z']), num_elements_active))
                    profile_provenance[var] = np.full(
                        env_profiles[var].shape, self.PROVENANCE_FALLBACK,
                        dtype=np.uint8)
                else:
                    if (var not in profile_provenance or
                            profile_provenance[var].shape != env_profiles[var].shape):
                        profile_provenance[var] = np.full(
                            env_profiles[var].shape, self.PROVENANCE_UNKNOWN,
                            dtype=np.uint8)
                    # Copy the mask before filling. NumPy masked-array assignment
                    # can clear the original mask in place, which would otherwise
                    # erase provenance for the cells that receive the fallback.
                    mask = np.ma.getmaskarray(env_profiles[var]).copy()
                    num_masked_values_per_element = np.sum(mask, axis=0)
                    num_missing_profiles = np.sum(
                        num_masked_values_per_element == len(env_profiles['z']))
                    env_profiles[var][mask] = fallback
                    profile_provenance[var][mask] = self.PROVENANCE_FALLBACK
                    unresolved_profile = (
                        profile_provenance[var] == self.PROVENANCE_UNKNOWN)
                    # Values already present when provenance tracking began are
                    # reader-derived. This can occur for the first profile block.
                    profile_provenance[var][unresolved_profile] = \
                        self.PROVENANCE_READER
                    logger.debug(
                        '      Using fallback value %s for %s for %s profiles' %
                        (
                            fallback,
                            var,
                            num_missing_profiles,
                        ))
                    num_missing_individual = np.sum(
                        num_masked_values_per_element >
                        0) - num_missing_profiles
                    if num_missing_individual > 0:
                        logger.debug(
                            '        ...plus %s individual points in other profiles'
                            % num_missing_individual)

        ############################################################
        # Parameterisation of unavailable variables
        # TODO: use instead "environment mapping" mechanism for this
        #############################################################
        if 'drift:use_tabularised_stokes_drift' in self._config and self.get_config(
                'drift:use_tabularised_stokes_drift') is True:
            if 'x_wind' in variables:
                if 'sea_surface_wave_stokes_drift_x_velocity' not in variables or (
                        env['sea_surface_wave_stokes_drift_x_velocity'].max()
                        == 0 and
                        env['sea_surface_wave_stokes_drift_y_velocity'].max()
                        == 0):
                    logger.debug('Calculating parameterised stokes drift')
                    env['sea_surface_wave_stokes_drift_x_velocity'], \
                    env['sea_surface_wave_stokes_drift_y_velocity'] = \
                        pm.wave_stokes_drift_parameterised((env['x_wind'], env['y_wind']),
                            self.get_config('drift:tabularised_stokes_drift_fetch'))

                if (env['sea_surface_wave_significant_height'].max() == 0):
                    logger.debug(
                        'Calculating parameterised significant wave height')
                    env['sea_surface_wave_significant_height'] = \
                        pm.wave_significant_height_parameterised((env['x_wind'], env['y_wind']),
                        self.get_config('drift:tabularised_stokes_drift_fetch'))

        #############################
        # Add uncertainty/diffusion
        #############################
        # Current
        if 'x_sea_water_velocity' in variables and \
                'y_sea_water_velocity' in variables:
            std = self.get_config('drift:current_uncertainty')
            if std > 0:
                logger.debug('Adding uncertainty for current: %s m/s' % std)
                env['x_sea_water_velocity'] += np.random.normal(
                    0, std, num_elements_active)
                env['y_sea_water_velocity'] += np.random.normal(
                    0, std, num_elements_active)
            std = self.get_config('drift:current_uncertainty_uniform')
            if std > 0:
                logger.debug('Adding uncertainty for current: %s m/s' % std)
                env['x_sea_water_velocity'] += np.random.uniform(
                    -std, std, num_elements_active)
                env['y_sea_water_velocity'] += np.random.uniform(
                    -std, std, num_elements_active)
        # Wind
        if 'x_wind' in variables and 'y_wind' in variables:
            std = self.get_config('drift:wind_uncertainty')
            if std > 0:
                logger.debug('Adding uncertainty for wind: %s m/s' % std)
                env['x_wind'] += np.random.normal(0, std, num_elements_active)
                env['y_wind'] += np.random.normal(0, std, num_elements_active)

        #####################
        # Diagnostic output
        #####################
        if len(env) > 0:
            logger.debug('------------ SUMMARY -------------')
            for var in variables:
                logger.debug('    %s: %g (min) %g (max)' %
                             (var, env[var].min(), env[var].max()))
            logger.debug('---------------------------------')

        # Prepare array indiciating which elements contain any invalid values
        missing = np.ma.masked_invalid(env[variables[0]]).mask
        for var in variables[1:]:
            missing = np.ma.mask_or(missing,
                                    np.ma.masked_invalid(env[var]).mask,
                                    shrink=False)

        # A missing profile is a particle-level deficiency only when the
        # calculation actually consumes that profile.
        for var in consumed_profiles:
            if var in profile_provenance:
                missing = np.ma.mask_or(missing, np.any(
                    profile_provenance[var] == self.PROVENANCE_HARD_MISSING, axis=0), shrink=False)

        # Publish current-call provenance without changing the public return
        # signature. ``priority_list`` is authoritative for whether a source was
        # configured; per-cell codes distinguish supplied values from fallbacks.
        self.last_environment_provenance = {
            var: provenance[var].copy() for var in variables
        }
        self.last_environment_profile_provenance = {
            var: value.copy() for var, value in profile_provenance.items()
        }
        # Record unresolved finite range violations separately from ordinary
        # missing observations, without changing accepted-source codes.
        for (var, profile), invalid in rejected.items():
            codes = profile_provenance[var] if profile else provenance[var]
            unresolved = invalid & np.isin(codes, (self.PROVENANCE_FALLBACK, self.PROVENANCE_HARD_MISSING))
            if np.any(unresolved):
                self.last_environment_invalid[var, profile] = unresolved
        self.last_environment_provenance_sources = {
            var: tuple(self.priority_list.get(var, ())) for var in variables
        }
        self.last_environment_source_available = {
            var: bool(self.priority_list.get(var, ())) for var in variables
        }

        # Convert dictionary to recarray and return
        if 'env_profiles' not in locals():
            env_profiles = None

        # Convert masked arrays to regular arrays for increased performance
        env = np.array(env)
        if env_profiles is not None:
            for var in env_profiles:
                if var in bounded_ranges:
                    env_profiles[var] = np.ma.asarray(env_profiles[var], dtype=np.float32).filled(np.nan)
                else:
                    env_profiles[var] = np.array(env_profiles[var])

        self.timer_end('main loop:readers:postprocessing')
        self.timer_end('main loop:readers')

        return env.view(np.recarray), env_profiles, missing

    def get_variables_along_trajectory(self, variables, lons, lats, times, z=0):
        self.finalize()
        data = {'time': times, 'lon': lons, 'lat': lats}
        for var in variables:
            data[var] = np.zeros(len(times))
        for i, time in enumerate(times):
            self.time = time
            d = self.get_environment(lon=np.atleast_1d(lons[i]),
                                     lat=np.atleast_1d(lats[i]),
                                     z=np.atleast_1d(z),
                                     time=time,
                                     variables=variables,
                                     profiles=None)
            for var in variables:
                data[var][i] = d[0][var][0]

        return data
