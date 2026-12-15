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
# Copyright 2021, Gaute Hope, MET Norway

# =============================================================================
# SHYFEM UNSTRUCTURED READER -- SCIENTIFIC CONTRACT AND USER GUIDE
# =============================================================================
# PURPOSE
#   Supply SHYFEM environmental fields from an unstructured native-node NetCDF
#   grid to OpenDrift. This reader samples forcing fields; it does not simulate
#   particles, define chemistry/sediment physics, or produce concentration maps.
#   Environmental fields are discovered from CF standard_name metadata, with
#   both OpenDrift's scalar aliases and its geographic-vector CF alias
#   table applied to canonical output keys.
#   File-variable spelling is NOT used to infer bathymetry or water level.
#   Mesh2_face_nodes and native dimensions are structural UGRID identifiers,
#   not interchangeable CF environmental variables.
#   Missing or duplicate CF matches raise an error rather than guessing.
#   Longitude and latitude are geographic degrees; requested particle z is in
#   metres, positive upward (0 at the instantaneous water surface).
#
# DEFAULT BEHAVIOUR AND INTERPOLATION CHOICES
#   Reader(filename="hydro.nc") retains the established nearest-node mode.
#   A node value is selected horizontally and an original SHYFEM water-column
#   layer is selected vertically. Static node fields and depth-independent
#   (time,node) fields do not depend on particle z. Source record values and
#   masks remain authoritative; a missing wet observation is not invented.
#
#   To opt into native triangular interpolation, pass
#   horizontal_interpolation="barycentric" AND mesh_filename="native_mesh.nc".
#   The mesh must contain original 1-based triangular Mesh2_face_nodes
#   (start_index=1), with CF-identified longitude, latitude and fixed-datum
#   bathymetry arrays identical to the hydrodynamic node data. The source face is located by that native
#   connectivity; values are weighted by its three vertex barycentric weights.
#   All three required vertex values must be valid: masked-vertex weights are
#   NOT renormalized and synthetic triangles/nearest-node fallback are NOT used.
#   Barycentric interpolation can be requested without activating wet/dry;
#   barycentric wet/dry, when supplied, must use element_depth_hysteresis.
#
# WATER-COLUMN GEOMETRY AND TIME
#   SHYFEM level/levels values identify original layer BOTTOM interfaces,
#   not a collection of vertically interpolable point samples. The reader
#   evaluates the local wet column at each required source time using
#       H(node,time) = total_depth(node) + water_level(node,time) [metres].
#   total_depth is positive downward; water_level (eta) is positive upward;
#   the two MUST refer to the same verified fixed vertical datum. Their source
#   variable names may differ between files; recognized CF names include
#   sea_floor_depth_below_mean_sea_level (legacy CF alias:
#   sea_floor_depth_below_sea_level) and
#   sea_surface_height_above_mean_sea_level (OpenDrift sea_surface_height).
#   The physically different sea_floor_depth_below_sea_surface is NOT accepted
#   as fixed-datum bathymetry for wet/dry calculations.
#   Native layer
#   selection uses the time-specific eta. No vertical interpolation between
#   native layer values or synthesis of levels is performed. A requested
#   water-side sample at/below the bed may use the deepest physically wet
#   source layer; truly dry, missing, padded or out-of-domain source values
#   remain subject to native validity masks. Profiles retain native levels.
#   Continuous time-dependent environmental values are sampled independently
#   at bracketing source records, then linearly blended where valid. Wave
#   direction (sea_surface_wave_to_direction) follows the shortest angular
#   arc in degrees; an exact 180-degree tie uses the negative arc. Wet/dry
#   categories are NEVER linearly blended (see below).
#
# OPTIONAL WET/DRY HYSTERESIS: SCIENTIFIC MEANING
#   By default wet/dry hysteresis is OFF. To enable it directly, supply the
#   complete wetdry dictionary documented below. Both available methods are
#   reconstructed from exported SOURCE-FRAME nodal depth/water-level data:
#     - nodal_depth_hysteresis: an OPTIONAL nearest-node proxy; NOT authentic
#       native SHYFEM triangular element wet/dry flags.
#     - element_depth_hysteresis: native-face reconstruction for barycentric
#       sampling. For each original triangle, form H at its THREE vertices and
#       let H_min be their minimum. At every source frame:
#         H_min < hzoff  -> DRY (0)
#         H_min > hzon   -> WET (1)
#         otherwise     -> keep the last KNOWN element state, if available.
#       Equality with a threshold or the interval between thresholds leaves
#       a known previous state unchanged; without that history it is UNKNOWN.
#       A frame with any nonfinite vertex H reports UNKNOWN (-1); source
#       missingness never proves WET or DRY. The bounded-memory replay uses
#       actual earlier source frames and sparse checkpoints, including when
#       a yearly elevation series begins before the opened monthly hydro file.
#
#   Scientific threshold rule: 0 <= hzmin <= hzoff < hzon (all in metres).
#   hzoff/hzon govern the actual transitions above; hzmin is a required,
#   validated lower-bound configuration value, NOT a third transition test.
#   href MUST be 0.0: this is the only source-verified reference convention.
#   The numerical hzmin/hzoff/hzon values MUST come from scientific approval;
#   this module supplies NO accepted thresholds or implicit substitutions.
#   Reconstructed hourly source-frame states are NOT solver-internal SHYFEM
#   sub-timestep wet/dry flags. Do not claim equivalence to such unavailable
#   flags without independent scientific evidence.
#
#   Only horizontal water currents (x_sea_water_velocity and
#   y_sea_water_velocity) are subject to the enabled dry_current="zero" rule.
#   In barycentric element mode, DRY and UNKNOWN become effective zero-current
#   forcing while the categorical UNKNOWN identity stays -1. These are
#   operational overrides, NOT observed SHYFEM zeros. A genuinely missing WET
#   current must remain invalid. Other environmental variables are not
#   categorical-zeroed. At dry/wet time transitions the default
#   dry_zero_time_mode="piecewise" uses the nearest source-frame effective
#   current; explicit "linear" instead blends the valid source-frame effective
#   currents. Both modes preserve original categorical states/provenance.
#   Published wetdry_state is available ONLY for barycentric element mode:
#   -1 UNKNOWN, 0 DRY, 1 WET, selected from the preceding available SOURCE
#   frame, not a numeric time interpolation and not a vertical profile.
#
# FILES AND REQUIRED DATA
#   filename: main native SHYFEM hydrodynamic NetCDF file, multi-file glob,
#             or supported OPeNDAP URL. Expected original longitude/latitude,
#             time for dynamic fields, node variables with standard_name,
#             and level/levels for 3-D fields. Barycentric mode also requires
#             matching CF-labelled fixed-datum depth in the main file and mesh_filename.
#   name: optional OpenDrift reader name.
#   horizontal_interpolation: "nearest" (default) or "barycentric".
#   mesh_filename: verified native mesh; REQUIRED for barycentric mode.
#   wetdry: None (default, disabled) or a dictionary containing ALL of:
#       method: "element_depth_hysteresis" (barycentric) or
#               "nodal_depth_hysteresis" (nearest-node proxy)
#       href: 0.0; hzmin, hzoff, hzon: approved finite thresholds in metres
#       depth_variable / water_level_variable: retained configuration keys;
#           they are NOT dataset-variable selectors. Source fields are found
#           by their CF standard_name or recognized OpenDrift aliases.
#       datum: "shared_reference_datum"; dry_current: "zero"
#       dry_zero_time_mode: optional "piecewise" (default) or "linear".
#   Supply bathymetry/elevation for enabled wetdry in EXACTLY ONE layout:
#       A) Original: both variables are in filename; no auxiliary filenames.
#       B) Combined: wetdry_combined_filename holds both in one other NetCDF.
#       C) Split: BOTH wetdry_bathymetry_filename (static depth) AND
#          wetdry_water_level_filename (time-dependent elevation) are provided.
#   Do not combine B and C or supply only half of C. For external inputs the
#   reader checks native node count/order and exact CF longitude/latitude,
#   (node,) bathymetry and (time,node) elevation, depth positive="down",
#   elevation positive="up", metre units, fixed-datum metadata and matching
#   source_currents_sha256 provenance. Actual CF timestamps must cover all
#   hydrodynamic source times; row-position/time-offset guesses are rejected.
#   A separate source is read lazily, not remapped onto a new grid. Invalid
#   metadata, a missing timestamp, or an inconsistent datum raise an error;
#   no fallback to unrelated fields or a different interpolation mode occurs.
#
# DIRECT READER USAGE (replace ALL paths/thresholds with verified inputs)
#   from opendrift.readers.unstructured.shyfem import Reader
#   cfg = {
#       "method": "element_depth_hysteresis", "href": 0.0,
#       "hzmin": approved_hzmin_m, "hzoff": approved_hzoff_m,
#       "hzon": approved_hzon_m,
#       "depth_variable": "sea_floor_depth_below_sea_level",
#       "water_level_variable": "sea_surface_height",
#       "datum": "shared_reference_datum", "dry_current": "zero",
#   }
#   reader = Reader("main_hydro.nc", mesh_filename="native_mesh.nc",
#       horizontal_interpolation="barycentric", wetdry=cfg,
#       wetdry_bathymetry_filename="fixed_bathymetry.nc",
#       wetdry_water_level_filename="annual_water_level.nc")
#   # For layout A remove the two wetdry_*_filename arguments above.
#   # For layout B replace them with wetdry_combined_filename="combined.nc".
#   # For legacy nearest-node behavior: Reader("main_hydro.nc").
#   # The application must register the returned Reader with OpenDrift.
#
# READER ACTIVATION AND APPLICATION INTEGRATION
#   This module is activated through the public Reader constructor; no
#   application-specific configuration flag is interpreted here.
#   Instantiate Reader with horizontal_interpolation="barycentric" and
#   a verified mesh_filename to activate triangle-based interpolation.
#   Add an explicit wetdry dictionary with approved numerical thresholds
#   to reconstruct element wet/dry states. Supplying neither retains the
#   default nearest-node reader without optional wet/dry hysteresis.
#   Register the Reader instance with the OpenDrift simulation using
#   its ordinary reader-registration API. Its available variables then
#   include wetdry_state only when barycentric element hysteresis is on.
#   An application wishing to consume wetdry_state must request that
#   variable through its own normal environmental-variable mechanism.
#   No additional reader-side activation switch or implicit thresholds
#   exist. The three wet/dry file layouts change data sourcing, not the
#   meaning of element state or the physics of interpolated currents.
#
# IMPORTANT LIMITS AND SEPARATION OF RESPONSIBILITIES
#   Enabling a method changes effective transport forcing and may change
#   particle paths; rerun simulations when changing the activation mode.
#   The optional bathymetry/elevation inputs govern reconstruction of the
#   forcing wet/dry state only. They are not a general-purpose bathymetry
#   remapping or downstream field-derivation service.
#   Unit/engineering test success alone does not approve transition values,
#   prove equivalence to unexported native SHYFEM state flags, or qualify a
#   full-year scientific simulation. Explicit provenance and scientific
#   acceptance tests remain required for such claims.
# =============================================================================

import numpy as np
from datetime import datetime, timedelta
from collections import OrderedDict
from netCDF4 import Dataset, MFDataset
import logging
logger = logging.getLogger(__name__)

from opendrift.readers.basereader.unstructured import UnstructuredReader
from opendrift.errors import OutsideSpatialCoverageError


class Reader(UnstructuredReader):
    """
    A reader for unstructured SHYFEM (irregularily gridded) `CF compliant
    <https://cfconventions.org/>`_ netCDF files.

    http://www.ismar.cnr.it/shyfem

    Args:
        :param filename: A single netCDF file, or a pattern of files. The
                         netCDF file can also be an URL to an OPeNDAP server.
        :type filename: string, requiered.

        :param name: Name of reader
        :type name: string, optional

    .. seealso::

        py:mod:`opendrift.readers.basereader.unstructured`.
    """

    # Preserve OpenDrift's existing scalar CF aliases and its separate
    # east/north vector mappings. No NetCDF identifier is interpreted as a role.
    variable_aliases = {
        **UnstructuredReader.variable_aliases,
        'eastward_sea_water_velocity': 'x_sea_water_velocity',
        'northward_sea_water_velocity': 'y_sea_water_velocity',
        'sea_floor_depth_below_sea_surface': 'sea_floor_depth_below_sea_level',
        'sea_floor_depth_below_mean_sea_level': 'sea_floor_depth_below_sea_level',
        'water_surface_height_above_reference_datum': 'sea_surface_height',
    }

    @classmethod
    def _canonical_cf_variable_name(cls, source_standard_name):
        """Use OpenDrift's established CF aliases for environmental fields.

        The parent reader stores scalar synonyms in ``variable_aliases`` and
        geographically oriented vector names in ``xy2eastnorth_mapping``.
        Both tables refer to CF ``standard_name`` values, not NetCDF variable
        identifiers. On this longitude/latitude grid, the latter correspond
        to the eastward/northward forcing components exposed by OpenDrift.
        """
        if source_standard_name in cls.variable_aliases:
            return cls.variable_aliases[source_standard_name]
        for component, names in cls.xy2eastnorth_mapping.items():
            aliases = (names,) if isinstance(names, str) else names
            if source_standard_name in aliases:
                return component
        return source_standard_name

    @classmethod
    def _source_variable_by_standard_name(cls, source, role, required=True):
        """Find an authentic CF/alias-labelled field in one NetCDF source.

        Coordinates use CF standard_name (or CF axis for X/Y/T); environmental
        fields use OpenDrift aliases to normalize CF source standard names.
        Never guess a source from its NetCDF identifier. Duplicate matches
        fail closed because their different values could change physics.
        """
        canonical = {
            'bathymetry': 'sea_floor_depth_below_sea_level',
            'water_level': 'sea_surface_height',
            'longitude': 'longitude',
            'latitude': 'latitude',
            'time': 'time',
        }
        if role not in canonical:
            raise ValueError('Unsupported SHYFEM source role: ' + str(role))
        accepted = canonical[role]
        selected = []
        axes = {'longitude': 'X', 'latitude': 'Y', 'time': 'T'}
        for name, variable in source.variables.items():
            label = str(getattr(variable, 'standard_name', '')).strip()
            # The surface-relative seabed depth is not fixed-datum bathymetry.
            if role == 'bathymetry' and label == 'sea_floor_depth_below_sea_surface':
                continue
            canonical_label = cls._canonical_cf_variable_name(label)
            matches_standard = canonical_label == accepted and bool(label)
            matches_coordinate_axis = (role in axes and
                str(getattr(variable, 'axis', '')).strip().upper() == axes[role])
            if matches_standard or matches_coordinate_axis:
                selected.append(str(name))
        if len(selected) > 1:
            raise ValueError('Ambiguous SHYFEM %s: multiple CF/alias matches %s' %
                             (role, selected))
        if not selected:
            if required:
                raise ValueError('Missing SHYFEM %s: require recognized CF '
                                 'standard_name or OpenDrift alias, not a '
                                 'particular NetCDF variable name' % role)
            return None
        return selected[0]

    dataset = None
    vertical_dimension_names = ('level', 'levels')

    def __init__(self, filename=None, name=None, *, wetdry=None,
                 horizontal_interpolation='nearest', mesh_filename=None,
                 wetdry_combined_filename=None,
                 wetdry_bathymetry_filename=None,
                 wetdry_water_level_filename=None):
        # Reject unsupported combinations before allocating NetCDF resources.
        # Barycentric sampling requires authentic connectivity, and element
        # hysteresis is a separate, explicit scientific choice.
        if horizontal_interpolation not in ('nearest', 'barycentric'):
            raise ValueError('horizontal_interpolation must be nearest or barycentric')
        if horizontal_interpolation == 'barycentric' and wetdry is not None and wetdry.get('method') != 'element_depth_hysteresis':
            raise ValueError('Barycentric D19 requires SHYFEM element_depth_hysteresis')
        if horizontal_interpolation == 'barycentric' and mesh_filename is None:
            raise ValueError('Barycentric interpolation requires explicitly supplied native mesh_filename')
        self._horizontal_interpolation = horizontal_interpolation
        self._barycentric_mesh_filename = mesh_filename
        self._barycentric_geometry_cache = None
        self._barycentric_cache_hits = 0
        self._barycentric_cache_misses = 0
        # Keep only one source-time wet/dry cursor and a bounded set of
        # hysteresis checkpoints. No time-by-node or time-by-face arrays.
        self._barycentric_wet_state_matrix = None  # retained for API compatibility; never populated
        self._barycentric_element_source_depths = None  # never populated
        self._barycentric_hysteresis_bathy = None
        self._barycentric_hysteresis_last_time = -1
        self._barycentric_hysteresis_last_known = None
        self._barycentric_hysteresis_last_depth_row = None
        self._barycentric_hysteresis_checkpoints = OrderedDict()
        self._barycentric_hysteresis_checkpoint_stride = 48
        self._barycentric_hysteresis_checkpoint_limit = 8
        self._last_dry_current_profile_provenance = {}
        self._last_barycentric_vertex_source = {}
        # Validate wet/dry configuration once. Subsequent sampling operates
        # on this normalized contract rather than inventing fallback values.
        self._configure_optional_wetdry(wetdry)
        if filename is None:
            raise ValueError('Filename is missing')
        filestr = str(filename)
        if name is None:
            self.name = filestr
        else:
            self.name = name

        # xarray currently does not handle this type of grid:
        # https://github.com/pydata/xarray/issues/2233

        self.timer_start("open dataset")
        logger.info('Opening dataset: ' + filestr)
        if ('*' in filestr) or ('?' in filestr) or ('[' in filestr):
            logger.info('Opening files with MFDataset')
            self.dataset = MFDataset(filename)
        else:
            logger.info('Opening file with Dataset')
            self.dataset = Dataset(filename, 'r')

        self.proj4 = '+proj=lonlat'

        logger.info('Reading grid and coordinate variables..')

        # Coordinate fields can have arbitrary NetCDF identifiers, provided
        # their CF metadata unambiguously identifies longitude and latitude.
        self._longitude_name = self._source_variable_by_standard_name(
            self.dataset, 'longitude')
        self._latitude_name = self._source_variable_by_standard_name(
            self.dataset, 'latitude')
        self.x = self.dataset[self._longitude_name][:]
        self.y = self.dataset[self._latitude_name][:]

        # Establish the native source clock before binding optional auxiliary
        # elevations: those files are matched by timestamps, never row number.
        self._init_time_coordinates()
        self._configure_wetdry_input_files(
            wetdry_combined_filename, wetdry_bathymetry_filename,
            wetdry_water_level_filename)

        self.xmin = np.min(self.x)
        self.xmax = np.max(self.x)
        self.ymin = np.min(self.y)
        self.ymax = np.max(self.y)

        # Identify native layer geometry and CF variable names independently;
        # this also allows static or depth-collapsed SHYFEM products.
        self._init_vertical_coordinates()
        self._init_variable_mapping()
        if (self._horizontal_interpolation == 'barycentric' and
                self._wetdry_config is not None and
                self._wetdry_config['method'] == 'element_depth_hysteresis'):
            self.variables.append('wetdry_state')
        self.last_wetdry_state_source = None

        # Run constructor of parent Reader class
        super().__init__()

        x_boundary = np.ma.asarray(self.x).compressed()
        y_boundary = np.ma.asarray(self.y).compressed()

        self.boundary = self._build_boundary_polygon_(x_boundary, y_boundary)

        self.timer_start("build index")
        logger.debug("building index of nodes..")
        self.nodes_idx = self._build_ckdtree_(self.x, self.y)
        self.timer_end("build index")

        # Construct the exact source triangulation only for explicit opt-in.
        # Default nearest-node users incur no connectivity requirement.
        if self._horizontal_interpolation == 'barycentric':
            self._initialize_native_barycentric_mesh()
        self.timer_end("open dataset")

    def covers_positions_xy(self, x, y, z=0):
        """Use authentic native triangle support in barycentric mode.

        The inherited spatial-coverage check uses a bounding rectangle. In
        native triangular mode that rectangle also contains points without a
        source triangle. Report those positions as uncovered *before* the
        native sampler is invoked; OpenDrift's existing interpolation wrapper
        will mask them, and its environment manager will apply the existing
        reader-priority/fallback/missing-data policy without modification.

        Nearest-node mode retains the inherited coverage check unchanged.
        """
        indices, xx, yy = super().covers_positions_xy(x, y, z)
        if self._horizontal_interpolation != 'barycentric' or len(indices) == 0:
            return indices, xx, yy
        faces = np.asarray(self._barycentric_trifinder(xx, yy), dtype=np.int64)
        if faces.shape != np.asarray(xx).shape:
            raise ValueError('Native triangle coverage returned unexpected shape')
        inside = faces >= 0
        return indices[inside], xx[inside], yy[inside]

    def lonlat_bounds(self):
        """Return geographic bounds as (lon_min, lat_min, lon_max, lat_max).

        SHYFEM x and y are longitude and latitude in degrees; these extrema
        are computed when the native mesh is initialized.
        """
        return (float(self.xmin), float(self.ymin),
                float(self.xmax), float(self.ymax))

    def _init_time_coordinates(self):
        """Initialize time coordinates, allowing fully static node files."""
        # Native records are selected using this reader's source clock.
        # A truly static file is allowed; dynamic fields require a valid clock.
        self._time_name = self._source_variable_by_standard_name(
            self.dataset, 'time', required=False)
        if self._time_name is not None:
            time_var = self.dataset[self._time_name]
            units = getattr(time_var, 'units', '')

            # Expected common format: "seconds since YYYY-MM-DDTHH:MM:SS"
            if 'since' in units:
                ref_string = units.split('since', 1)[1].strip()
                # Be tolerant of trailing timezone or missing T
                ref_string = ref_string.replace('Z', '').strip()
                ref_string = ref_string.strip()
                if ref_string.upper().endswith(" UTC"):
                    ref_string = ref_string[:-4].strip() + "+00:00"
                ref_time = datetime.fromisoformat(ref_string)

                # Keep reader times timezone-naive
                if ref_time.tzinfo is not None:
                    ref_time = ref_time.replace(tzinfo=None)
            else:
                raise ValueError(
                    "time variable exists but has no CF-like 'units' attribute "
                    "containing 'since'."
                )

            self.times = np.array([
                ref_time + timedelta(seconds=float(d))
                for d in time_var[:]
            ])
            self.start_time = self.times[0]
            self.end_time = self.times[-1]
            self.has_time = True

        else:
            # Fully static unstructured node file.
            # Static variables do not depend on requested time.
            logger.info(
                'No time variable found; treating dataset as fully static '
                'unstructured node data.'
            )
            self.times = np.array([datetime(1970, 1, 1)])
            self.start_time = self.times[0]
            self.end_time = self.times[-1]
            self.has_time = False
            self.always_valid = True

    def _init_vertical_coordinates(self):
        """Initialize z coordinates, allowing depth-collapsed 2D files."""
        # Treat 'level' and 'levels' as original layer metadata. The depth
        # interfaces, not merely nominal midpoints, determine wet coverage.
        self.level_var_name = None
        for candidate in self.vertical_dimension_names:
            if candidate in self.dataset.variables:
                self.level_var_name = candidate
                break

        if self.level_var_name is not None:
            # Levels are the depth of the bottom of each layer. Re-assign to
            # middle of layer for nearest interpolation.
            levels = self.dataset[self.level_var_name][:]
            self.z = -levels
            self.z = np.insert(self.z, 0, [0.])
            self.z = self.z[:-1] + (np.diff(self.z) / 2)
            assert len(self.z) == len(levels)
            # Midpoints select a layer, but its bottom is the physical coverage
            # boundary. The deepest midpoint is not the bottom boundary.
            self.native_level_bottoms_m = np.asarray(levels, dtype=float)
            if (not np.isfinite(self.native_level_bottoms_m).all()
                    or np.any(self.native_level_bottoms_m <= 0)
                    or np.any(np.diff(self.native_level_bottoms_m) <= 0)):
                raise ValueError('SHYFEM layer-bottom depths must increase and be positive')
            # The nominal deepest interface is measured from the source
            # datum. Its instantaneous surface-relative depth moves with eta.
            # Avoid a stale GLOBAL zmin veto; per-record physical wet depth,
            # native interfaces and masks are checked after node/time lookup.
            self.zmin, self.zmax = -1.0e12, 0.
            assert (self.z <= 0).all()
            self.has_vertical_levels = True
        else:
            # Files may contain only (time, node) variables.
            # For those variables, z is not used.
            logger.info(
                'No level/levels variable found; treating dataset as '
                'depth-collapsed unstructured node data. Requested z values '
                'will be ignored for variables without a vertical dimension.'
            )
            self.z = np.array([0.])
            # Keep a permissive range so BaseReader.check_arguments does not
            # discard particles solely because a 2D variable is requested with
            # a nonzero z value.
            self.zmin, self.zmax = -1.0e12, 1.0e12
            self.has_vertical_levels = False

    def _init_variable_mapping(self):
        """Map standard_name to dataset variable name."""
        # Publish only actual source fields labelled with CF standard_name;
        # coordinate variables are metadata, not environmental forcing.
        self.variable_mapping = {}
        coordinate_variables = set(['time', 'longitude', 'latitude', 'node',
                                    self._longitude_name, self._latitude_name,
                                    self._time_name])
        coordinate_variables.update(self.vertical_dimension_names)
        coordinate_variables.discard(None)

        for var_name in self.dataset.variables:
            # Skip coordinate variables.
            if var_name in coordinate_variables:
                continue

            var = self.dataset[var_name]
            if 'standard_name' in var.ncattrs():
                original_name = str(getattr(var, 'standard_name')).strip()
                if not original_name:
                    continue
                std_name = self._canonical_cf_variable_name(original_name)
                # Do not silently overwrite an earlier CF match: choosing a
                # different source field could change scientific forcing.
                previous = self.variable_mapping.get(std_name)
                if previous is not None and previous != str(var_name):
                    raise ValueError('Ambiguous SHYFEM CF standard_name %s: '
                                     '%s and %s' % (std_name, previous, var_name))
                self.variable_mapping[std_name] = str(var_name)

        self.variables = list(self.variable_mapping.keys())

    def _variable_has_vertical_dimension(self, standard_name):
        """Return True if the mapped variable needs vertical interpolation."""
        var_name = self.variable_mapping.get(standard_name)
        if var_name is None:
            # Unknown variables will be handled by check_arguments. Treat as
            # vertical to avoid bypassing normal validation.
            return True

        var = self.dataset[var_name]
        dims = getattr(var, 'dimensions', ())
        if any(dim in self.vertical_dimension_names for dim in dims):
            return True

        # Backward-compatible fallback for datasets with unnamed/nonstandard
        # vertical axes but original SHYFEM variable shape (time, node, level).
        return len(var.shape) > 2

    def _variable_has_time_dimension(self, standard_name):
        """Return True if the mapped variable has a time dimension."""
        var_name = self.variable_mapping.get(standard_name)
        if var_name is None:
            return True

        var = self.dataset[var_name]
        dims = getattr(var, 'dimensions', ())

        if 'time' in dims:
            return True

        # Backward-compatible fallback:
        # 2D variables are often (time, node),
        # but only interpret 2D as time-dependent if the dataset actually has time.
        return bool(getattr(self, 'has_time', True)) and len(var.shape) == 2

    def _all_requested_variables_are_z_independent(self, requested_variables):
        """Return True if all requested variables can safely ignore z."""
        if isinstance(requested_variables, str):
            requested = [requested_variables]
        else:
            requested = list(requested_variables)

        return all(
            not self._variable_has_vertical_dimension(var)
            for var in requested
        )

    def plot_mesh(self,corners=None):
        """
        Plot the grid mesh. Does not automatically show the figure.
        """
        import matplotlib.pyplot as plt
        plt.figure()
        plt.scatter(self.x, self.y, marker='x', color='blue', label='nodes')

        x, y = getattr(self.boundary, 'context').exterior.xy
        plt.plot(x, y, color='green', label='boundary')

        plt.legend()
        plt.title('Unstructured grid: %s\n%s' % (self.name, self.proj))
        plt.xlabel('lon [deg E]')
        plt.ylabel('lat [deg N]')

        if corners is not None:
            plt.xlim(corners[0],corners[1])
            plt.ylim(corners[2],corners[3])

    def _configure_wetdry_input_files(self, combined, bathymetry, water_level):
        """Bind native wet/dry inputs without modifying the hydro reader dataset.

        Legacy: use depth and elevation already in ``filename``.
        Explicit combined: both source variables in one independent file.
        Explicit split: separate fixed bathymetry and time-dependent elevation.
        All layouts share the existing wet/dry state calculation; no physics
        or interpolation is duplicated. External files remain open for the
        reader lifetime so NetCDF source-row access stays lazy.
        """
        self._wetdry_depth_dataset = self.dataset
        self._wetdry_level_dataset = self.dataset
        self._wetdry_level_indices = np.arange(len(self.times), dtype=np.int64)
        self._wetdry_external_datasets = []
        self._wetdry_depth_var_name = None
        self._wetdry_level_var_name = None
        # Exactly one source layout is admitted. Mixing layouts could silently
        # combine water levels and bathymetry from different grids or datums.
        supplied = (combined is not None, bathymetry is not None,
                    water_level is not None)
        if not any(supplied):
            # The original, single-hydrodynamic-file layout remains valid, but
            # an enabled wet/dry mode must never defer missing-input errors to
            # a particle request (or silently operate without either field).
            if self._wetdry_config is not None:
                # Resolve the PHYSICAL roles from CF labels; the legacy
                # configuration strings are not input-variable identifiers.
                try:
                    self._wetdry_depth_var_name = self._source_variable_by_standard_name(
                        self.dataset, 'bathymetry')
                    self._wetdry_level_var_name = self._source_variable_by_standard_name(
                        self.dataset, 'water_level')
                except ValueError as exc:
                    raise ValueError('SHYFEM wetdry enabled: %s. Provide correct '
                                     'CF metadata in the main file, or a '
                                     'dedicated combined/split source.' % exc) from exc
            return
        if self._wetdry_config is None:
            raise ValueError('Dedicated wetdry files require an enabled wetdry configuration')
        if supplied not in ((True, False, False), (False, True, True)):
            if combined is None and (bathymetry is None or water_level is None):
                missing = ('wetdry_bathymetry_filename' if bathymetry is None
                           else 'wetdry_water_level_filename')
                raise ValueError(
                    f'SHYFEM wetdry split-file configuration missing {missing}; '
                    'both bathymetry and water-level filenames are required.')
            raise ValueError('SHYFEM wetdry: choose either wetdry_combined_filename '
                             'or both split filenames, not a mixture.')
        if not self.has_time:
            raise ValueError('Dedicated wetdry elevation requires native source time')
        filenames = [combined] if combined is not None else [bathymetry, water_level]
        if any(not str(f).strip() for f in filenames):
            raise ValueError('Dedicated wetdry filenames must not be empty')
        try:
            # A combined source is opened only once. The source NetCDF is never
            # copied into memory or into the model's native hydrodynamics.
            sources = []
            for filename in filenames:
                try:
                    sources.append(Dataset(filename, 'r'))
                except OSError as exc:
                    raise ValueError(
                        f"Cannot open SHYFEM wetdry input file '{filename}': {exc}") from exc
                self._wetdry_external_datasets = sources
            depth_source = sources[0]
            level_source = sources[0] if combined is not None else sources[1]
            depth_name = str(combined if combined is not None else bathymetry)
            level_name = str(combined if combined is not None else water_level)
            # Do not rely on 'total_depth' or 'water_level' variable spelling:
            # annual and split files may use any valid CF-labelled identifier.
            dv = self._source_variable_by_standard_name(depth_source, 'bathymetry')
            ev = self._source_variable_by_standard_name(level_source, 'water_level')
            dvar, evar = depth_source[dv], level_source[ev]
            if (dvar.dimensions not in (('node',), ('nMesh2_node',)) or
                    evar.dimensions not in (('time','node'), ('time','nMesh2_node')) or
                    dvar.dimensions[0] != evar.dimensions[1]):
                raise ValueError(
                    f"SHYFEM wetdry grid mismatch between '{depth_name}' and "
                    f"'{level_name}': bathymetry '{dv}' dimensions={dvar.dimensions}; "
                    f"water-level '{ev}' dimensions={evar.dimensions}. "
                    'Expected (node,) and (time,node) using the same node dimension.')
            if len(dvar) != evar.shape[1]:
                raise ValueError(
                    f"SHYFEM wetdry grid mismatch between '{depth_name}' and "
                    f"'{level_name}': bathymetry nodes={len(dvar)} versus "
                    f'water-level nodes={evar.shape[1]}.')
            if len(dvar) != len(self.x):
                raise ValueError(
                    f"SHYFEM wetdry grid mismatch with hydrodynamic file '{self.name}': "
                    f"'{depth_name}' has {len(dvar)} nodes; hydrodynamics has {len(self.x)}.")
            # Compare the two independent grids FIRST, before checking their
            # common grid against the hydrodynamic reader. No remapping occurs.
            # A matching node count is insufficient: connectivity-based
            # sampling depends on the original node order and coordinates.
            for coordinate, expected in (('longitude', self.x), ('latitude', self.y)):
                dcoord_name = self._source_variable_by_standard_name(depth_source, coordinate)
                lcoord_name = self._source_variable_by_standard_name(level_source, coordinate)
                dcoord = np.asarray(depth_source[dcoord_name][:])
                lcoord = np.asarray(level_source[lcoord_name][:])
                if not np.array_equal(dcoord, lcoord):
                    mismatch = ('different shapes: bathymetry '
                                f'{dcoord.shape}, water level {lcoord.shape}')
                    if dcoord.shape == lcoord.shape:
                        diff = np.flatnonzero(~np.equal(dcoord, lcoord))
                        if diff.size:
                            i = int(diff[0])
                            mismatch = (f'first different node {i}: '
                                        f'bathymetry={dcoord.flat[i]!r}, '
                                        f'water level={lcoord.flat[i]!r}')
                    raise ValueError(
                        f"SHYFEM wetdry grid mismatch between bathymetry '{depth_name}' "
                        f"and water-level '{level_name}': {coordinate} {mismatch}. "
                        'Both files must contain identical native node coordinates and ordering.')
                if not np.array_equal(dcoord, np.asarray(expected)):
                    raise ValueError(
                        f"SHYFEM wetdry grid mismatch with hydrodynamics '{self.name}': "
                        f"'{coordinate}' coordinates in '{depth_name}' do not match "
                        'the hydrodynamic native node grid.')
            # Reject unverified vertical references and provenance before
            # combining h and eta; an unrecognized datum makes H meaningless.
            for source in (depth_source, level_source):
                datum = str(getattr(source, 'vertical_datum_status', '')).lower()
                if not ('fixed' in datum and 'datum' in datum):
                    raise ValueError('Dedicated wetdry source must declare verified fixed-datum provenance')
            depth_prov = str(getattr(depth_source, 'source_currents_sha256', ''))
            level_prov = str(getattr(level_source, 'source_currents_sha256', ''))
            if not depth_prov or not level_prov or depth_prov != level_prov:
                raise ValueError('Dedicated wetdry sources require matching source-current SHA256 provenance')
            if (str(getattr(dvar, 'units', '')).lower() not in ('m', 'meter', 'metre', 'meters', 'metres') or
                    str(getattr(evar, 'units', '')).lower() not in ('m', 'meter', 'metre', 'meters', 'metres')):
                raise ValueError('Dedicated wetdry depth and elevation must have meter units')
            if str(getattr(dvar, 'positive', '')).lower() != 'down':
                raise ValueError('Dedicated bathymetry must be positive down')
            if str(getattr(evar, 'positive', '')).lower() != 'up':
                raise ValueError('Dedicated water level must be positive up')
            # Wet/dry must use the same native seabed as the transport reader.
            # Comparing just coordinate arrays would not detect a shifted or
            # otherwise incompatible fixed-datum depth field.
            native_depth = self._source_variable_by_standard_name(
                self.dataset, 'bathymetry')
            if not np.array_equal(
                    np.asarray(dvar[:]), np.asarray(self.dataset[native_depth][:])):
                raise ValueError('Dedicated wetdry fixed bathymetry disagrees with native hydrodynamics')
            time_name = self._source_variable_by_standard_name(level_source, 'time')
            tvar = level_source[time_name]
            if (tvar.dimensions != ('time',) or len(tvar) != len(evar) or
                    not getattr(tvar, 'units', None)):
                raise ValueError('Dedicated wetdry time coordinate shape/units are invalid')
            # Compare actual timestamps rather than numeric positions: the
            # external file may cover an entire year while the hydro reader
            # is open on a monthly subset. Earlier external frames are retained
            # as genuine hysteresis history, not discarded as a guessed state.
            from netCDF4 import date2num
            calendar = getattr(tvar, 'calendar', 'standard')
            source_ticks = np.asarray(tvar[:], dtype=np.float64)
            if (source_ticks.ndim != 1 or not np.all(np.isfinite(source_ticks)) or
                    not np.all(np.diff(source_ticks) > 0)):
                raise ValueError('Dedicated wetdry source timestamps must be finite and increasing')
            reader_ticks = np.asarray(date2num(
                self.times.tolist(), units=tvar.units, calendar=calendar),
                dtype=np.float64)
            if not np.all(np.isfinite(reader_ticks)):
                raise ValueError('Reader source timestamps are not finite')
            # Retain the original source-row index in the auxiliary timeline.
            # Its earlier records remain available for hysteresis replay.
            mapping = np.searchsorted(source_ticks, reader_ticks)
            if np.any(mapping >= len(source_ticks)) or not np.allclose(
                    source_ticks[np.minimum(mapping, len(source_ticks)-1)],
                    reader_ticks, rtol=0, atol=0.001):
                raise ValueError('Dedicated wetdry water level does not cover exact hydrodynamic source timestamps')
            self._wetdry_depth_dataset = depth_source
            self._wetdry_level_dataset = level_source
            self._wetdry_depth_var_name = dv
            self._wetdry_level_var_name = ev
            self._wetdry_level_indices = mapping.astype(np.int64)
        except Exception:
            for source in self._wetdry_external_datasets:
                source.close()
            self._wetdry_external_datasets = []
            raise

    def close(self):
        """Close source NetCDF handles, including optional wet/dry files."""
        for source in getattr(self, '_wetdry_external_datasets', []):
            source.close()
        self._wetdry_external_datasets = []
        if getattr(self, 'dataset', None) is not None:
            self.dataset.close()

    @staticmethod
    def _validate_wetdry(config):
        """Explicit opt-in. No run-specific defaults or undocumented href conversion."""
        if config is None:
            return None
        # No guessed physical thresholds: all required values and the known
        # datum convention must be explicit before wet/dry is enabled.
        required = {'method', 'href', 'hzmin', 'hzoff', 'hzon',
                    'depth_variable', 'water_level_variable', 'datum',
                    'dry_current'}
        optional = {'dry_zero_time_mode'}
        if (not isinstance(config, dict) or
                not required <= set(config) or
                set(config) - required - optional):
            raise ValueError('wetdry requires prescribed keys; optional dry_zero_time_mode')
        if config['method'] not in ('nodal_depth_hysteresis','element_depth_hysteresis'):
            raise ValueError('Unsupported wetdry method')
        if config['datum'] != 'shared_reference_datum':
            raise ValueError('Only verified shared-reference-datum convention is supported')
        if config['dry_current'] != 'zero':
            raise ValueError('D19 permits only explicitly configured dry_current=zero')
        if config.get('dry_zero_time_mode', 'piecewise') not in ('piecewise','linear'):
            raise ValueError('Unsupported dry_zero_time_mode')
        for var in ('depth_variable','water_level_variable'):
            if not isinstance(config[var], str) or not config[var]:
                raise ValueError('wetdry variable names must be nonempty strings')
        for v in ('href','hzmin','hzoff','hzon'):
            if isinstance(config[v],bool) or not isinstance(config[v], (int,float,np.number)) or not np.isfinite(config[v]):
                raise ValueError(v+' must be a finite numeric value')
        if float(config['href']) != 0.0:
            # The 2018 run is verified only for href=0. The semantics of
            # nonzero href must be source-verified, not guessed as bathy offset.
            raise ValueError('Nonzero href semantics are not qualified by the nodal-depth method')
        if not (0 <= config['hzmin'] <= config['hzoff'] < config['hzon']):
            raise ValueError('Require 0 <= hzmin <= hzoff < hzon')
        result=dict(config)
        result.setdefault('dry_zero_time_mode','piecewise')
        return result

    def _configure_optional_wetdry(self, config):
        # Store validated settings and separate observation/provenance caches.
        # Turning the option off leaves ordinary source sampling unchanged.
        self._wetdry_config = self._validate_wetdry(config)
        self._wetdry_states = {}
        self._wetdry_depths = {}
        self._last_dry_current_provenance = {}
        self._last_dry_current_profile_provenance = {}

    def _optional_wet_state(self, nearest_time_index, nodes):
        """Cached, chronology-independent nodal proxy: 0=dry, 1=wet, -1=unknown.

        Not equivalent to native SHYFEM element wet/dry flags. Exact-equality
        thresholds remain unknown until original source comparison is verified.
        """
        cfg = self._wetdry_config
        if cfg is None:
            raise RuntimeError('Optional wetdry not configured')
        dv, ev = self._wetdry_depth_var_name, self._wetdry_level_var_name
        depth_source = getattr(self, '_wetdry_depth_dataset', self.dataset)
        level_source = getattr(self, '_wetdry_level_dataset', self.dataset)
        indices = getattr(self, '_wetdry_level_indices', np.arange(len(self.times)))
        if dv not in depth_source.variables or ev not in level_source.variables:
            raise ValueError('Configured wetdry source variable is missing')
        if (depth_source[dv].dimensions not in (('node',), ('nMesh2_node',)) or
                level_source[ev].dimensions not in (('time','node'), ('time','nMesh2_node')) or
                depth_source[dv].dimensions[0] != level_source[ev].dimensions[1]):
            raise ValueError('Unqualified wetdry nodal depth / source-time water-level dimensions')
        if len(indices) != len(self.times) or np.any(indices >= len(level_source[ev])):
            raise ValueError('wetdry state-time source mapping does not cover reader timestamps')
        # The nodal proxy is reconstructed in chronological source order for
        # each requested node, then cached with a bounded node count. It does
        # not substitute for native triangular-element hysteresis.
        result = np.full(len(nodes), -1, dtype=np.int8)
        for i,node in enumerate(np.asarray(nodes,dtype=int)):
            node = int(node)
            if node not in self._wetdry_states:
                bathy = np.ma.filled(np.ma.asarray(depth_source[dv][node]), np.nan)
                eta = np.ma.filled(np.ma.asarray(level_source[ev][:, node]), np.nan)
                H = np.asarray(eta, dtype=float) + float(bathy)
                states = np.full(len(H), -1, dtype=np.int8)
                previous = -1
                for t, depth in enumerate(H):
                    if not np.isfinite(depth):
                        previous = -1
                    elif depth < cfg['hzoff']:
                        previous = 0
                    elif depth > cfg['hzon']:
                        previous = 1
                    elif depth == cfg['hzoff'] or depth == cfg['hzon']:
                        previous = -1
                    states[t] = previous
                if len(self._wetdry_states) >= 256:
                    oldest = next(iter(self._wetdry_states))
                    self._wetdry_states.pop(oldest)
                    self._wetdry_depths.pop(oldest, None)
                # Retain only frames visible to this reader. The full source
                # chronology above establishes the correct hysteresis history.
                self._wetdry_states[node] = states[indices]
                self._wetdry_depths[node] = H[indices]
            if 0 <= nearest_time_index < len(indices):
                result[i] = self._wetdry_states[node][nearest_time_index]
        return result

    def _barycentric_vertex_states(self, time_index, vertices, face_ids=None, *, include_depths=True):
        """SHYFEM-compatible hysteretic ELEMENT states from native nodal depths.

        This deliberately preserves the historic call name. It DOES NOT classify
        vertices individually. Return (element_state, nodal_depths_at_time).
        Element DRY: at least one shallow vertex (min H < hzoff).
        Element WET: all vertices meet rewetting threshold (min H > hzon).
        Between thresholds, retain the most recent KNOWN element state.
        Unknown input/initialization/equality without known state => UNKNOWN.
        Equality uses the previous known element state, never an invented state.
        Source output only has hourly nodal depths: reconstructed source-frame
        state is NOT authenticated native sub-timestep SHYFEM element flags.
        """
        if self._wetdry_config is None or self._horizontal_interpolation != 'barycentric':
            raise RuntimeError('Element hysteresis requires explicit barycentric D19 opt-in')
        cfg = self._wetdry_config
        if cfg['method'] != 'element_depth_hysteresis':
            raise ValueError('Barycentric D19 requires element_depth_hysteresis; independent nodal states are not native SHYFEM')
        vertices = np.asarray(vertices, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError('Expected three original native vertices')
        if np.any(vertices<0) or np.any(vertices>=len(self.x)):
            raise ValueError('Native vertex out of range')
        ti = int(time_index)
        if ti < 0 or ti >= len(self.times):
            raise ValueError('D19 time index out of range')
        dv, ev = self._wetdry_depth_var_name, self._wetdry_level_var_name
        depth_source = getattr(self, '_wetdry_depth_dataset', self.dataset)
        level_source = getattr(self, '_wetdry_level_dataset', self.dataset)
        indices = getattr(self, '_wetdry_level_indices', np.arange(len(self.times)))
        if dv not in depth_source.variables or ev not in level_source.variables:
            raise ValueError('Original native nodal bathymetry and water level required')
        dvar, evar = depth_source[dv], level_source[ev]
        if (dvar.dimensions not in (('node',), ('nMesh2_node',)) or
                evar.dimensions not in (('time', 'node'), ('time', 'nMesh2_node')) or
                dvar.dimensions[0] != evar.dimensions[1] or
                len(indices) != len(self.times) or
                np.any(indices >= len(evar))):
            raise ValueError('Unqualified native source dimensions/time')
        # Auxiliary annual time indices may differ from main hydro indices;
        # the state cursor always uses the true elevation source chronology.
        source_ti = int(indices[ti])
        faces = self._barycentric_faces
        if face_ids is None:
            face_ids = np.fromiter((self._barycentric_face_index_by_vertices.get(
                tuple(sorted(map(int, row))), -1) for row in vertices),
                dtype=np.int64, count=len(vertices))
        face_ids = np.asarray(face_ids, dtype=np.int64)
        if (face_ids.shape != (len(vertices),) or
                np.any((face_ids < 0) | (face_ids >= len(faces)))):
            raise ValueError('Barycentric vertices must map to authenticated native faces')
        native_vertices = faces[face_ids]
        if (not np.array_equal(native_vertices, vertices) and
                not np.array_equal(np.sort(native_vertices, axis=1),
                                   np.sort(vertices, axis=1))):
            raise ValueError('Barycentric native element/vertex identity mismatch')
        del native_vertices

        # Bathymetry is invariant. Retain a single native-node vector and
        # read one source water-level row at a time, as elsewhere in SHYFEM.
        # In particular, never load evar[:] or build H(time,node).
        if self._barycentric_hysteresis_bathy is None:
            bathy = np.ma.filled(np.ma.asarray(dvar[:]).astype(float), np.nan)
            if bathy.shape != (len(self.x),):
                raise ValueError('Invalid native bathymetry geometry')
            self._barycentric_hysteresis_bathy = bathy
        bathy = self._barycentric_hysteresis_bathy

        def depth_row(index):
            eta = np.ma.filled(np.ma.asarray(evar[int(index), :]).astype(float),
                               np.nan)
            if eta.shape != bathy.shape:
                raise ValueError('Invalid native water-level row geometry')
            return eta + bathy

        # The stored state is the most recent KNOWN element state, including
        # across missing source frames. A missing CURRENT frame is reported
        # UNKNOWN without destroying that prior known state.
        last_time = self._barycentric_hysteresis_last_time
        last_known = self._barycentric_hysteresis_last_known
        start_time = last_time
        previous = last_known
        if previous is None or source_ti < start_time:
            start_time = -1
            previous = np.full(len(faces), -1, dtype=np.int8)
            # Out-of-order lookup: replay only from the newest retained
            # checkpoint at or before the requested frame. Checkpoints store
            # KNOWN state, not the potentially UNKNOWN observed frame.
            for checkpoint_time, known in self._barycentric_hysteresis_checkpoints.items():
                if start_time < checkpoint_time <= source_ti:
                    start_time = checkpoint_time
                    previous = known.copy()
        current_row = (self._barycentric_hysteresis_last_depth_row
                       if start_time == source_ti and
                       start_time == self._barycentric_hysteresis_last_time
                       else None)
        # Advance one real source frame at a time. For each face, all three
        # node depths must be finite; minimum depth controls the two strict
        # transition inequalities, while the band preserves prior known state.
        a, b, c = faces.T
        current_state = None
        for it in range(start_time + 1, source_ti + 1):
            H = depth_row(it)
            h0, h1, h2 = H[a], H[b], H[c]
            finite = np.isfinite(h0) & np.isfinite(h1) & np.isfinite(h2)
            hmin = np.minimum(np.minimum(h0, h1), h2)
            dry = finite & (hmin < cfg['hzoff'])
            wet = finite & (hmin > cfg['hzon'])
            previous = np.where(dry, 0, np.where(wet, 1, previous)).astype(np.int8)
            if it == source_ti:
                current_row = H
                current_state = np.where(finite, previous, -1)
            if it % self._barycentric_hysteresis_checkpoint_stride == 0:
                checkpoints = self._barycentric_hysteresis_checkpoints
                checkpoints[it] = previous.copy()
                checkpoints.move_to_end(it)
                while len(checkpoints) > self._barycentric_hysteresis_checkpoint_limit:
                    checkpoints.popitem(last=False)

        # When source frame == cursor or a checkpoint, there is no replay.
        # Read only that single row to apply its current-frame missing mask.
        if current_state is None:
            if current_row is None:
                current_row = depth_row(source_ti)
            finite = (np.isfinite(current_row[a]) & np.isfinite(current_row[b]) &
                      np.isfinite(current_row[c]))
            current_state = np.where(finite, previous, -1)

        self._barycentric_hysteresis_last_time = source_ti
        self._barycentric_hysteresis_last_known = previous.copy()
        self._barycentric_hysteresis_last_depth_row = current_row
        states = current_state[face_ids].copy()
        if not include_depths:
            return states, None
        return states, current_row[vertices].copy()

    def _apply_barycentric_wetdry_current_overrides(self, env, time_index, vertices):
        # Only horizontal current components receive effective zeros. Keep
        # original categorical states and source provenance available to
        # distinguish operational overrides from observed current values.
        if self._wetdry_config is None:
            return env
        state, source_depths = self._barycentric_vertex_states(time_index, vertices, self._last_barycentric_face_ids)
        self._last_barycentric_vertex_source = {
            'source_time_index': int(time_index),
            'source_vertex_depths_m': source_depths.copy(),
            'face_state': state.copy(),
            'status': 'SHYFEM_ELEMENT_HYSTERESIS_RECONSTRUCTED_FROM_HOURLY_OUTPUT_NOT_NATIVE_FLAGS'}
        dry, wet, unknown = state == 0, state == 1, state < 0
        # Explicit opt-in transport forcing ONLY. UNKNOWN remains a
        # physical UNKNOWN (-1); its operational zero is NOT a native dry state
        # or an observed SHYFEM zero. Do not replace genuinely missing WET
        # observations, alter noncurrent fields, or install global fallbacks.
        effective_zero = dry | unknown
        for v in ('x_sea_water_velocity', 'y_sea_water_velocity'):
            if v not in env:
                continue
            original = np.ma.masked_invalid(np.ma.asarray(env[v]))
            vals = np.asarray(np.ma.getdata(original), dtype=float).copy()
            masked = np.ma.getmaskarray(original).copy()
            # A dry value is EFFECTIVE configured forcing, never observed.
            # Do not require a genuine source current from a dry vertex.
            vals[effective_zero] = 0.
            masked = np.where(effective_zero, False, masked)
            env[v] = np.ma.array(vals, mask=masked, copy=False)
        return env

    @staticmethod
    def _zero_at_masked_indices(arr, dry):
        # Explicit zero-current forcing intentionally clears the data mask at
        # selected dry points; all unrelated masks remain untouched.
        out = np.ma.array(arr, copy=True)
        mask = np.ma.getmaskarray(out).copy()
        vals = np.array(np.ma.getdata(out), copy=True)
        vals[dry] = 0.0
        mask[dry] = False
        return np.ma.array(vals, mask=mask, copy=False)

    def _native_local_wet_depth(self, time_index, nodes):
        """Depth h+eta at selected source nodes; never derive from padded 3-D data.

        Strictly require explicit native CF bathymetry and water-level metadata,
        time/node indexing and the SHYFEM shared-datum convention exercised by
        the 2018 witness. Do not infer an unknown model's vertical datum.
        """
        # The ordinary OpenDrift mapping already normalizes recognized CF
        # aliases, including the newer mean-sea-level standard names.
        names = [self._source_variable_by_standard_name(self.dataset, 'bathymetry'),
                 self._source_variable_by_standard_name(self.dataset, 'water_level')]
        vals = []
        for name in names:
            var = self.dataset[name]
            dims = var.dimensions
            if dims not in (('node',), ('time', 'node')):
                raise ValueError('Unqualified SHYFEM local wet-depth source dimensions: %s %s' % (name, dims))
            # Optimization is limited to one-dimensional integer node requests.
            idx = np.asarray(nodes)
            if (np.ma.isMaskedArray(nodes) or idx.ndim != 1 or
                    idx.dtype.kind not in 'iu' or idx.size == 0 or
                    not isinstance(time_index, (int, np.integer)) or
                    isinstance(time_index, (bool, np.bool_))):
                data = var[nodes] if dims == ('node',) else var[time_index, nodes]
            else:
                row = var[:] if dims == ('node',) else var[time_index, :]
                data = row[idx]
            vals.append(np.ma.filled(np.ma.asarray(data).astype(float), np.nan))
        # h (positive down) and eta (positive up) share one fixed datum.
        # Return both components so layer lookup can use eta independently.
        h, eta = vals
        return np.asarray(h, dtype=float) + np.asarray(eta, dtype=float), h, eta

    def _initialize_native_barycentric_mesh(self):
        """Load AUTHENTICATED, explicitly supplied native 1-based connectivity.

        No mesh-related work is performed in legacy nearest mode.
        """
        from matplotlib.tri import Triangulation
        from netCDF4 import Dataset
        with Dataset(self._barycentric_mesh_filename, 'r') as mesh:
            conn = mesh.variables.get('Mesh2_face_nodes')
            if conn is None or int(getattr(conn, 'start_index', -1)) != 1:
                raise ValueError('Native mesh requires 1-based UGRID Mesh2_face_nodes')
            # Convert authentic 1-based UGRID connectivity once at import;
            # invented triangulations would change interpolation neighbours.
            faces = np.asarray(conn[:], dtype=np.int64) - 1
            if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
                raise ValueError('Native mesh must contain 3-node triangular faces')
            if (np.any(faces < 0) or np.any(faces >= len(self.x)) or
                np.any(faces[:,0] == faces[:,1]) or
                np.any(faces[:,0] == faces[:,2]) or
                np.any(faces[:,1] == faces[:,2])):
                raise ValueError('Mesh face index out of range or invalid')
            hydro_depth_name = self._source_variable_by_standard_name(
                self.dataset, 'bathymetry')
            for role, ref in (('longitude', self.x), ('latitude', self.y),
                              ('bathymetry', self.dataset[hydro_depth_name][:])):
                mesh_name = self._source_variable_by_standard_name(mesh, role)
                a = np.asarray(mesh.variables[mesh_name][:])
                b = np.asarray(ref)
                if a.shape != b.shape or not np.array_equal(a, b):
                    raise ValueError('Native mesh %s values disagree with hydrodynamics' % role)
            if 'source_hydro_node_index' in mesh.variables and 'source_node_index' in self.dataset.variables:
                if not np.array_equal(mesh.variables['source_hydro_node_index'][:],
                                      self.dataset['source_node_index'][:]):
                    raise ValueError('Original hydrodynamic node-index provenance disagreement')
            self._barycentric_source_faces = (np.asarray(mesh.variables['source_wave_face_index'][:]).copy()
                  if 'source_wave_face_index' in mesh.variables else None)
        self._barycentric_faces = faces.astype(np.int32, copy=False)
        self._barycentric_face_index_by_vertices = {tuple(sorted(map(int, row))):i for i,row in enumerate(self._barycentric_faces)}
        self._barycentric_triangulation = Triangulation(np.asarray(self.x), np.asarray(self.y), self._barycentric_faces)
        # Matplotlib's compiled trapezoid-map finder respects the ORIGINAL
        # triangulation, unlike nearest-centroid or synthetic Delaunay search.
        self._barycentric_trifinder = self._barycentric_triangulation.get_trifinder()

    def _barycentric_geometry(self, x, y):
        """Vectorized point-in-native-triangle with one last-batch cache.

        Return (face_ids, vertex_indices, lambda[point,vertex]).  Cache compares
        actual coordinates, so in-place particle motion invalidates it.
        """
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        if x.shape != y.shape or x.ndim != 1 or not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError('Barycentric point coordinates must be finite matching 1D arrays')
        # Reuse geometry only for bytewise-equal requested coordinates; a
        # moving particle must get a new face and new barycentric weights.
        cache = self._barycentric_geometry_cache
        if (cache is not None and np.array_equal(cache[0], x) and
                np.array_equal(cache[1], y)):
            self._barycentric_cache_hits += 1
            return cache[2], cache[3], cache[4]
        self._barycentric_cache_misses += 1
        face = np.asarray(self._barycentric_trifinder(x, y), dtype=np.int32)
        # An absent native triangle is ordinary missing spatial coverage,
        # not corrupt connectivity. OpenDrift handles this typed exception
        # using its EXISTING reader priority and configured fallback policy.
        # The public wrapper already filters mixed inside/outside batches.
        if np.any(face < 0):
            raise OutsideSpatialCoverageError(
                'Barycentric sampling outside authenticated native ROI triangulation')
        verts = self._barycentric_faces[face]
        xx = np.asarray(self.x, dtype=float)[verts]
        yy = np.asarray(self.y, dtype=float)[verts]
        den = (yy[:,1]-yy[:,2])*(xx[:,0]-xx[:,2]) + (xx[:,2]-xx[:,1])*(yy[:,0]-yy[:,2])
        if np.any(~np.isfinite(den) | (np.abs(den) < 1.e-17)):
            raise ValueError('Degenerate triangle in native connectivity')
        a = ((yy[:,1]-yy[:,2])*(x-xx[:,2]) + (xx[:,2]-xx[:,1])*(y-yy[:,2]))/den
        b = ((yy[:,2]-yy[:,0])*(x-xx[:,2]) + (xx[:,0]-xx[:,2])*(y-yy[:,2]))/den
        w = np.stack((a,b,1-a-b), axis=1)
        if np.any(~np.isfinite(w) | (w < -1.e-9) | (w > 1+1.e-9)):
            raise ValueError('Out-of-triangle weights / invalid mesh topology')
        # Exclude minuscule numerical outside excursions; weights sum to 1.
        w = np.maximum(w, 0.0)
        w /= w.sum(axis=1, keepdims=True)
        self._barycentric_geometry_cache = (x.copy(),y.copy(),face,verts,w)
        return face,verts,w

    @staticmethod
    def _barycentric_read_sparse(dvar, dims, nodes, levels, time_index):
        """Fetch only required original nodal cell values (no NxN fancy indexing).

        Sparse node groups are read per native level.  NetCDF's orthogonal
        indexing is never asked to pair two 1D index arrays.
        """
        node_dim = 'node'
        if node_dim not in dims:
            raise ValueError('Barycentric native fields require source node dimension')
        node_axis = dims.index(node_dim)
        level_dim = next((d for d in dims if d in ('level','levels')), None)
        if set(dims) - {'time',node_dim,'level','levels'}:
            raise ValueError('Unsupported native barycentric field axes '+str(dims))
        if len(set(dims)) != len(dims):
            raise ValueError('Repeated native dimensions not qualified')
        out = np.ma.masked_all(nodes.shape, dtype=float)
        if level_dim is not None:
            groups = np.unique(levels)
        else:
            groups = [None]
        # Group by original level and read only participating native nodes.
        # This avoids NetCDF orthogonal fancy-indexing cross-products.
        for level in groups:
            select = np.ones(len(nodes), dtype=bool) if level is None else (levels == level)
            selected = nodes[select]
            if selected.size:
                start = int(selected.min())
                offsets = selected - start
                span = int(offsets.max()) + 1
                present = np.zeros(span, dtype=bool)
                present[offsets] = True
                occupied = np.flatnonzero(present)
                unique = (occupied + start).astype(selected.dtype, copy=False)
                if unique.size >= 24:
                    gather = offsets
                else:
                    lookup = np.empty(span, dtype=np.intp)
                    lookup[occupied] = np.arange(unique.size, dtype=np.intp)
                    gather = lookup[offsets]
            else:
                unique = selected.copy()
                gather = np.empty(0, dtype=np.intp)
            ix = [slice(None)]*len(dims)
            # Many disjoint NetCDF reads are much slower than one contiguous
            # native row slab.  For sufficiently large nodal batches, read the
            # 1-D bounding node span ONCE and gather locally, preserving masks.
            use_contiguous = len(unique) >= 24
            node_start = int(unique.min()) if use_contiguous else 0
            ix[node_axis] = (slice(node_start, int(unique.max())+1)
                             if use_contiguous else unique)
            if 'time' in dims:
                ix[dims.index('time')] = int(time_index)
            if level_dim is not None:
                ix[dims.index(level_dim)] = int(level)
            raw = np.ma.asarray(dvar[tuple(ix)])
            if raw.ndim != 1 or (not use_contiguous and raw.size != unique.size):
                raise ValueError('Unexpected native orthogonal NetCDF slice shape '+str(raw.shape))
            out[select] = raw[gather]
        return out

    def _get_variables_native_barycentric(self, requested_variables, time, x, y, z):
        """Strict, user-opted-in native triangular interpolation.

        Each physical native layer is selected at EACH VERTEX at THIS source
        time.  Only original stored wet nodal values contribute.  No vertical
        value interpolation, invented masks, or masked-vertex renormalization.
        """
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        z = np.zeros_like(x) if z is None else np.atleast_1d(np.asarray(z, dtype=float))
        if z.size == 1 and x.size > 1: z = np.full(x.size, z.item())
        if not (x.shape == y.shape == z.shape):
            raise ValueError('Barycentric native sample x/y/z array shapes differ')
        names = [requested_variables] if isinstance(requested_variables,str) else list(requested_variables)
        # Follow original admission without changing requested particle depths.
        two_d_only = self._all_requested_variables_are_z_independent(names)
        static = all(not self._variable_has_time_dimension(v) for v in names)
        names, t, x, y, checked_z, outside = self.check_arguments(
            names, self.times[0] if static else time,
            x, y, np.zeros_like(z) if two_d_only else z)
        if x.size == 0:
            return {name:np.ma.array([]) for name in names}
        if static:
            it=0
        else:
            _,_,_,it,_,_=self.nearest_time(t)
        # Resolve a native face once per particle position. The same three
        # vertices are used for all environmental fields at this source time.
        face,verts,weights=self._barycentric_geometry(x,y)
        n=len(x)
        flat_nodes=verts.reshape(-1)
        H_vertex=None
        eta_vertex=None
        valid_vertex=None
        results={}
        for v in names:
            name=self.variable_mapping.get(v)
            if name is None:
                raise KeyError('Unknown native SHYFEM variable '+str(v))
            dvar=self.dataset[name]
            dims=dvar.dimensions
            is_3d=any(d in self.vertical_dimension_names for d in dims)
            if is_3d:
                if not self.has_vertical_levels:
                    raise ValueError('Native 3D field without authenticated native levels')
                if H_vertex is None:
                    # Select the physically active source cell separately at
                    # each vertex; eta and bottom coverage can differ across
                    # one face, so one shared vertical index is not valid.
                    H_vertex,h_vertex,eta_vertex=self._native_local_wet_depth(it,flat_nodes)
                    H_vertex=np.asarray(H_vertex).reshape((n,3))
                    eta_vertex=np.asarray(eta_vertex).reshape((n,3))
                    z_vertex=np.broadcast_to(z[:,None],(n,3))
                    valid_vertex=(np.isfinite(H_vertex) & (H_vertex > 0) &
                        np.isfinite(eta_vertex) & np.isfinite(z_vertex) & (z_vertex<=0))
                    # Deliberate below-bed water-side requests are
                    # limited to local terminal wet layer for EACH vertex.
                    sample_z=np.maximum(z_vertex,-H_vertex)
                    nominal_depth=-sample_z-eta_vertex
                    valid_vertex &= (np.isfinite(nominal_depth) & (nominal_depth <= self.native_level_bottoms_m[-1]))
                    native_level=np.searchsorted(self.native_level_bottoms_m,
                        np.maximum(nominal_depth,0),side='left')
                    native_level=np.clip(native_level,0,len(self.native_level_bottoms_m)-1)
                    native_level=native_level.reshape(-1)
                flat_level=native_level
            else:
                flat_level=None
            # Native masks remain authoritative: with one missing vertex,
            # the entire point sample is masked, not reweighted to two nodes.
            raw=self._barycentric_read_sparse(dvar,dims,flat_nodes,flat_level,it).reshape((n,3))
            raw=np.ma.masked_invalid(np.ma.asarray(raw))
            if is_3d:
                raw=np.ma.masked_where(~valid_vertex,raw)
            # All 3 source vertices must be valid; never renormalize 2 out of 3.
            raw_mask=np.ma.getmaskarray(raw)
            bad=np.any(raw_mask | (~np.isfinite(np.ma.getdata(raw))),axis=1)
            if v == 'sea_surface_wave_to_direction':
                # Interpolate unit direction vectors, not degree values.
                angles = raw.filled(0.0)
                bad |= np.any((angles < 0.0) | (angles > 360.0), axis=1)
                radians = np.deg2rad(angles)
                sine = np.einsum('ij,ij->i', weights, np.sin(radians))
                cosine = np.einsum('ij,ij->i', weights, np.cos(radians))
                vals = np.rad2deg(np.arctan2(sine, cosine)) % 360.0
                bad |= np.hypot(sine, cosine) <= 1e-8
            else:
                vals=np.einsum('ij,ij->i',weights,np.ma.getdata(raw))
            results[v]=np.ma.array(vals,mask=bad,copy=False)
        self._last_barycentric_face_ids=face.copy()
        return self._apply_barycentric_wetdry_current_overrides(results,it,verts)

    def get_variables(self,
                      requested_variables,
                      time=None,
                      x=None,
                      y=None,
                      z=None):
        # Native sampling entry point. Keep the established nearest-node path
        # isolated from the opt-in native-triangle calculation.
        if self._horizontal_interpolation == 'barycentric':
            return self._get_variables_native_barycentric(requested_variables, time, x, y, z)
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        if z is None:
            z = np.zeros_like(x, dtype=float)
        else:
            z = np.atleast_1d(z)
        #if len(z) == 1:
        #    z = z[0] * np.ones(x.shape)

        logger.debug("Requested variabels: %s, lengths: %d, %d, %d" %
                     (requested_variables, len(x), len(y), len(z)))

        # Normalize requested_variables only for the preliminary checks below.
        # check_arguments() may return its own normalized list, so we do not
        # replace requested_variables permanently yet.
        if isinstance(requested_variables, str):
            requested_for_flags = [requested_variables]
        else:
            requested_for_flags = list(requested_variables)

        # If every requested variable is 1D/2D, the requested z must not affect
        # either argument validation or returned values. This guarantees that
        # particles at the same lon/lat/time receive the same bottom-variable
        # value even when their requested z values differ.
        z_independent_request = self._all_requested_variables_are_z_independent(
            requested_for_flags
        )
        if z_independent_request:
            z_for_check = np.zeros_like(x, dtype=float)
        else:
            z_for_check = z

        # If every requested variable is time-independent, the requested model time
        # must not affect either argument validation or returned values.
        time_independent_request = all(
            not self._variable_has_time_dimension(var)
            for var in requested_for_flags
        )

        if time_independent_request:
            # Use the reader's internal static time for validation. This avoids
            # check_arguments() rejecting valid static variables only because the
            # model time is outside the artificial static time interval.
            time_for_check = self.times[0]
        else:
            time_for_check = time

        requested_variables, time, x, y, z_checked, _outside = \
            self.check_arguments(
                requested_variables,
                time_for_check,
                x,
                y,
                z_for_check
            )

        if z_independent_request:
            z = z_checked
        else:
            z = z_checked

        # Recalculate after check_arguments(), because requested_variables may have
        # been normalized or filtered by the base reader.
        time_independent_request = all(
            not self._variable_has_time_dimension(var)
            for var in requested_variables
        )

        if time_independent_request:
            indx_nearest = 0
            logger.debug("Time-independent request: using static index 0")
        else:
            nearest_time, _time_before, _time_after, indx_nearest, _indx_before, _indx_after = \
                self.nearest_time(time)
            logger.debug("Nearest time: %s" % nearest_time)

        variables = {}

        logger.debug("Interpolating node-variables..")

        # Nearest-node sampling uses one native node per request, without
        # creating a synthetic grid or interpolating between columns.
        nodes = self._nearest_node_(x, y)
        assert len(nodes) == len(x)

        for var in requested_variables:
            dvar_name = self.variable_mapping.get(var)

            if dvar_name is None:
                raise KeyError(
                    "Requested variable %s is not available in reader %s. "
                    "Available variables are: %s" %
                    (var, self.name, self.variables)
                )

            logger.debug("Interpolating: %s (%s)" % (var, dvar_name))
            dvar = self.dataset[dvar_name]
            dims = getattr(dvar, 'dimensions', ())

            has_time_dim = 'time' in dims
            has_vertical_dim = any(
                dim in self.vertical_dimension_names
                for dim in dims
            )

            # Identify the node dimension robustly. For SHYFEM node variables this
            # is normally named "node", but we also allow the common fallback where
            # longitude/latitude have a single shared dimension.
            if 'node' in dims:
                node_dim_name = 'node'
            else:
                lon_dims = getattr(self.dataset[self._longitude_name], 'dimensions', ())
                node_dim_name = lon_dims[0] if len(lon_dims) == 1 and lon_dims[0] in dims else None

            if node_dim_name is None:
                raise ValueError(
                    "Variable %s (%s) has dimensions %s, but no node dimension "
                    "matching longitude/latitude could be identified." %
                    (var, dvar_name, dims)
                )

            node_axis = dims.index(node_dim_name)

            if has_vertical_dim:
                if not self.has_vertical_levels:
                    raise ValueError(
                        'Variable %s has more than two dimensions, but dataset '
                        'has no level/levels coordinate variable.' % var
                    )

                # Native SHYFEM levels label the BOTTOM of a cell, not
                # sampling midpoints. OpenDrift z is instantaneous-surface
                # relative, while nominal SHYFEM levels are reference-datum
                # depths. Convert using time-specific eta before cell lookup.
                H_native, _h_native, eta_native = self._native_local_wet_depth(
                    indx_nearest, nodes)
                # Preserve requested particle z. A request at or
                # below the instantaneous bed samples the last physically wet
                # layer on the WATER side; each time frame resolves its own H.
                # This only changes where a native water-column field is read.
                requested_z = np.asarray(z, dtype=float)
                sample_z = np.maximum(requested_z, -H_native)
                nominal_depth = -sample_z - eta_native
                level_ind = np.searchsorted(
                    self.native_level_bottoms_m,
                    np.maximum(nominal_depth, 0.0), side='left')
                # Never turn below-domain requests into a real array index.
                level_ind = np.clip(level_ind, 0,
                                    len(self.native_level_bottoms_m) - 1)
                vertical_dim_name = next(
                    dim for dim in dims
                    if dim in self.vertical_dimension_names
                )
                vertical_axis = dims.index(vertical_dim_name)

                # Reading the smallest block covering the actual data
                indexer = [slice(None)] * len(dims)

                if has_time_dim:
                    indexer[dims.index('time')] = indx_nearest

                indexer[node_axis] = slice(nodes.min(), nodes.max() + 1)
                indexer[vertical_axis] = slice(level_ind.min(), level_ind.max() + 1)

                block = dvar[tuple(indexer)]

                # Picking the nearest value
                # After indexing with an integer time index, dimensions after the
                # time axis shift left by one. Convert original axes to block axes.
                block_dims = list(dims)
                if has_time_dim:
                    time_axis = dims.index('time')
                    block_dims.pop(time_axis)
                else:
                    time_axis = None

                block_node_axis = block_dims.index(node_dim_name)
                block_vertical_axis = block_dims.index(vertical_dim_name)

                node_local = nodes - nodes.min()
                level_local = level_ind - level_ind.min()

                if block_node_axis == 0 and block_vertical_axis == 1:
                    variables[var] = block[node_local, level_local]
                elif block_node_axis == 1 and block_vertical_axis == 0:
                    variables[var] = block[level_local, node_local]
                else:
                    raise ValueError(
                        "Variable %s (%s) has unsupported node/vertical axis "
                        "order after slicing: %s" %
                        (var, dvar_name, block_dims)
                    )

                # A global native level is not evidence of local wet-domain
                # coverage: inactive deep layers may be zero-padded. Apply
                # the source-aware local h+eta contract for ALL 3D requests,
                # independently of optional dry-current zeroing.
                H_local, _h, _eta = self._native_local_wet_depth(indx_nearest, nodes)
                # Below-bed REQUESTS are valid when an active water-side
                # layer exists; missing/dry NATIVE cells stay invalid.
                invalid_local = (~np.isfinite(H_local) | (H_local <= 0) |
                                 ~np.isfinite(z) | (z > 0))
                variables[var] = np.ma.masked_where(
                    invalid_local, np.ma.asarray(variables[var]))

                # Native direct get_variables() previously returned finite
                # nearest layers outside the documented physical level range.
                # Do not silently clamp. Preserve per-point masks, including
                # mixed in-domain / out-of-domain batches.
                invalid_depth = (~np.isfinite(z) | (z > 0) |
                                 ~np.isfinite(nominal_depth) |
                                 (nominal_depth > self.native_level_bottoms_m[-1]))
                variables[var] = np.ma.masked_where(
                    invalid_depth, np.ma.asarray(variables[var]))
                if (self._wetdry_config is not None and
                        var in ('x_sea_water_velocity', 'y_sea_water_velocity')):
                    # The optional categorical dry-current override is
                    # strictly restricted to native horizontal currents.
                    # Noncurrent fields retain the exact legacy native sample
                    # and its geometry/missing masks, without categorical
                    # wet/dry zeroing OR status-driven masking.
                    status = self._optional_wet_state(indx_nearest, nodes)
                    H = np.asarray([
                        self._wetdry_depths[int(n)][indx_nearest]
                        for n in nodes], dtype=float)
                    invalid_column = (~np.isfinite(H)) | (H <= 0)
                    out = np.ma.masked_where(
                        (status != 1) | invalid_column,
                        np.ma.asarray(variables[var]))
                    if self._wetdry_config['dry_current'] == 'zero':
                        out = self._zero_at_masked_indices(out, status == 0)
                    variables[var] = np.ma.masked_where(invalid_local, out)

            elif has_time_dim:
                # Reading the smallest block covering the actual data
                # Variables with dimensions (time, node) have no vertical
                # dependence. z is intentionally ignored.
                indexer = [slice(None)] * len(dims)
                indexer[dims.index('time')] = indx_nearest
                indexer[node_axis] = slice(nodes.min(), nodes.max() + 1)

                block = dvar[tuple(indexer)]

                # Picking the nearest value
                variables[var] = block[
                        nodes - nodes.min(),
                        ]

            else:
                # Reading the smallest block covering the actual data
                # Variables with dimensions (node) have no time or vertical
                # dependence. z is intentionally ignored.
                indexer = [slice(None)] * len(dims)
                indexer[node_axis] = slice(nodes.min(), nodes.max() + 1)

                block = dvar[tuple(indexer)]

                # Picking the nearest value
                variables[var] = block[
                        nodes - nodes.min(),
                        ]

        return variables

    def _published_wetdry_state(self, time, lon, lat):
        """Categorical native element state at the preceding *source* frame.

        Hysteresis stays entirely within this reader. The state is never
        interpolated numerically between WET/DRY/UNKNOWN categories.
        """
        if 'wetdry_state' not in self.variables:
            raise RuntimeError('Native element wetdry_state is not configured')
        if time is None:
            raise ValueError('A source time is required for wetdry_state')
        _near, _before, _after, near_i, before_i, _after_i = self.nearest_time(time)
        frame = int(before_i if before_i is not None else near_i)
        face, vertices, _weights = self._barycentric_geometry(
            np.atleast_1d(np.asarray(lon, dtype=float)),
            np.atleast_1d(np.asarray(lat, dtype=float)))
        states, _depths = self._barycentric_vertex_states(
            frame, vertices, face, include_depths=False)
        states = np.asarray(states, dtype=np.int8)
        if states.shape != (len(np.atleast_1d(lon)),) or not np.all(
                np.isin(states, (-1, 0, 1))):
            raise RuntimeError('Unqualified native wetdry_state output')
        # Record the actual categorical source frame so callers can audit
        # why no arithmetic interpolation of state was performed.
        self.last_wetdry_state_source = {
            'source_frame_index': frame,
            'source_time': self.times[frame],
            'requested_time': time,
            'method': 'element_depth_hysteresis',
            'state_not_interpolated': True,
            'unknown_count': int(np.count_nonzero(states == -1))}
        return states.astype(float)

    def get_variables_interpolated(self, variables, profiles=None,
                                   profiles_depth=None, time=None, lon=None,
                                   lat=None, z=None, rotate_to_proj=None):
        names = [variables] if isinstance(variables, str) else list(variables)
        # wetdry_state is derived from native face history, not a scalar
        # NetCDF field: handle it separately from continuous CF variables.
        if 'wetdry_state' in names:
            if 'wetdry_state' not in self.variables:
                raise ValueError('wetdry_state not available without native opt-in')
            if profiles is not None and 'wetdry_state' in profiles:
                raise ValueError('Categorical wetdry_state is not a vertical profile')
            other = [v for v in names if v != 'wetdry_state']
            if other:
                env, prof = self.get_variables_interpolated(
                    other, profiles=profiles, profiles_depth=profiles_depth,
                    time=time, lon=lon, lat=lat, z=z,
                    rotate_to_proj=rotate_to_proj)
            else:
                if profiles:
                    raise ValueError('Profile variables require ordinary reader request')
                env, prof = {}, None
            # wetdry_state does not pass through OpenDrift's regular spatial
            # interpolation wrapper. Apply the SAME native-mesh coverage here,
            # leaving out-of-mesh categorical values masked (not UNKNOWN=-1,
            # not DRY=0, and never an invented fallback value).
            lon_array = np.atleast_1d(np.asarray(lon, dtype=float))
            lat_array = np.atleast_1d(np.asarray(lat, dtype=float))
            if lon_array.shape != lat_array.shape:
                raise ValueError('wetdry_state longitude/latitude shape mismatch')
            covered, _, _ = self.covers_positions_xy(
                lon_array, lat_array, np.zeros_like(lon_array))
            if len(covered) == 0:
                raise OutsideSpatialCoverageError(
                    'All requested wetdry_state positions lie outside native SHYFEM triangles')
            wetdry_result = np.ma.masked_all(lon_array.shape, dtype=float)
            wetdry_result[covered] = self._published_wetdry_state(
                time, lon_array[covered], lat_array[covered])
            env['wetdry_state'] = wetdry_result
            return env, prof
        # Depth-independent variables must remain readable at any particle z,
        # including when other readers cannot cover the particle vertically.
        if self._all_requested_variables_are_z_independent(variables) and (
                profiles is None or self._all_requested_variables_are_z_independent(profiles)):
            z = np.zeros_like(np.atleast_1d(lon), dtype=float)
        return super().get_variables_interpolated(
            variables, profiles=profiles, profiles_depth=profiles_depth,
            time=time, lon=lon, lat=lat, z=z,
            rotate_to_proj=rotate_to_proj)

    def get_variables_interpolated_xy(self, variables, profiles=None,
                                      profiles_depth=None, time=None, x=None,
                                      y=None, z=None, rotate_to_proj=None):
        """Keep valid 2-D fields available in a mixed 2-D/3-D request.

        The common reader wrapper performs global z coverage masking before
        the SHYFEM native extractor sees the request. For a mixed request
        only, safely sample invalid-z positions at the surface, then mask
        every 3-D variable at those original invalid depths. No extrapolated
        3-D values are returned to the caller and 2-D fields are untouched.
        This is limited to the isolated SHYFEM reader, not a global patch.
        """
        names = list(variables) if not isinstance(variables, str) else [variables]
        vertical = [v for v in names if self._variable_has_vertical_dimension(v)]
        horizontal = [v for v in names if not self._variable_has_vertical_dimension(v)]
        original_z = np.atleast_1d(z) if z is not None else np.zeros(1)
        x_array = np.atleast_1d(x)
        if original_z.size == 1 and x_array.size > 1:
            original_z = np.repeat(original_z, x_array.size)
        if not self.has_vertical_levels or not vertical or not horizontal:
            return super().get_variables_interpolated_xy(
                variables, profiles=profiles, profiles_depth=profiles_depth,
                time=time, x=x, y=y, z=z, rotate_to_proj=rotate_to_proj)
        out_of_depth = (~np.isfinite(original_z) |
                        (original_z < self.zmin) | (original_z > self.zmax))
        if not np.any(out_of_depth):
            return super().get_variables_interpolated_xy(
                variables, profiles=profiles, profiles_depth=profiles_depth,
                time=time, x=x, y=y, z=z, rotate_to_proj=rotate_to_proj)
        # The temporary surface-depth request prevents the base wrapper
        # from discarding valid 2-D fields. Restore 3-D validity masks below.
        checked_z = np.where(out_of_depth, self.zmax, original_z)
        environment, profile_data = super().get_variables_interpolated_xy(
            variables, profiles=profiles, profiles_depth=profiles_depth,
            time=time, x=x, y=y, z=checked_z, rotate_to_proj=rotate_to_proj)
        for variable in vertical:
            if variable in environment:
                original_values = np.ma.asarray(environment[variable])
                environment[variable] = np.ma.masked_where(out_of_depth,
                                                           original_values)
        return environment, profile_data

    def _native_wetdry_exact_time_snapshot(self, variables, profiles, profiles_depth,
                            time, reader_x, reader_y, z):
        # Obtain the native source snapshot first, then attach state/current
        # provenance. The state never acts as a global mask for all variables.
        env, profile = self._get_variables_interpolated_native_snapshot(
            variables, profiles, profiles_depth, time, reader_x, reader_y, z)
        self._last_dry_current_provenance = {}
        if self._wetdry_config is None:
            return env, profile
        _, _, _, ti, _, _ = self.nearest_time(time)
        if self._horizontal_interpolation == 'barycentric':
            face, verts, _ = self._barycentric_geometry(reader_x, reader_y)
            state, _depths = self._barycentric_vertex_states(ti, verts, face)
        else:
            nodes = self._nearest_node_(np.atleast_1d(reader_x), np.atleast_1d(reader_y))
            state = self._optional_wet_state(ti, nodes)
        for v in ('x_sea_water_velocity','y_sea_water_velocity'):
            if v not in env:
                continue
            values = np.ma.masked_invalid(np.ma.asarray(env[v]))
            valid = (~np.ma.getmaskarray(values)) & np.isfinite(np.ma.getdata(values))
            if values.shape != state.shape:
                raise ValueError('Native exact-time state/current shape mismatch')
            is_bary = self._horizontal_interpolation == 'barycentric'
            # Nearest mode is unchanged. In opt-in barycentric mode only, the
            # UNKNOWN current was already replaced by operational zero in the
            # source snapshot. Keep categorical state -1 in provenance.
            env[v] = (values if is_bary else
                      np.ma.masked_where((state < 0), values))
            self._last_dry_current_provenance[v] = {
                'source_state':state.copy(),
                'effective_override':((state == 0) & valid).copy(),
                'unknown_effective_override':((state < 0) & valid & is_bary).copy(),
                'native_wet_valid':((state == 1) & valid).copy(),
                'selected_source_time_index':int(ti),
                'selected_provenance':np.where(~valid | ((state < 0) & ~is_bary),'INVALID',
                    np.where(state < 0,'SHYFEM_UNKNOWN_CURRENT_ZERO_OVERRIDE',
                        np.where(state == 0,'SHYFEM_DRY_CURRENT_ZERO_OVERRIDE',
                                 'SOURCE_OBSERVED_VALID'))).copy(),
                'mode':self._wetdry_config['dry_zero_time_mode']}
        return env, profile

    def _get_variables_interpolated_(self, variables, profiles,
                                     profiles_depth, time, reader_x, reader_y, z):
        """D17: independent native spatial/depth samples, then one time blend.

        Unlike regular gridded readers the native SHYFEM z coordinates mark
        cell bottoms. Never interpolate vertically between values. Each
        record's eta, wet geometry and masks must be resolved separately.
        """
        names = [variables] if isinstance(variables, str) else list(variables)
        profile_names = [] if profiles is None else ([profiles] if isinstance(profiles, str) else list(profiles))
        has_dynamic = any(self._variable_has_time_dimension(v)
                          for v in names + profile_names)
        if not has_dynamic or not self.has_time:
            return self._native_wetdry_exact_time_snapshot(
                variables, profiles, profiles_depth, time, reader_x, reader_y, z)
        nearest, before, after, nearest_i, before_i, after_i = self.nearest_time(time)
        if before is None or after is None or before == after or time == before:
            return self._native_wetdry_exact_time_snapshot(
                variables, profiles, profiles_depth, time, reader_x, reader_y, z)
        if time == after:
            return self._native_wetdry_exact_time_snapshot(
                variables, profiles, profiles_depth, time, reader_x, reader_y, z)
        alpha = (time - before).total_seconds() / (after - before).total_seconds()
        if not 0.0 < alpha < 1.0:
            raise ValueError('SHYFEM interpolation requires a valid bracketing time')
        # Compute each bracket independently using its own water level,
        # physical layers and source masks; only then interpolate in time.
        e0,p0 = self._get_variables_interpolated_native_snapshot(
            variables, profiles, profiles_depth, before, reader_x, reader_y, z)
        e1,p1 = self._get_variables_interpolated_native_snapshot(
            variables, profiles, profiles_depth, after, reader_x, reader_y, z)
        result = {}
        # Source-frame states are categorical and needed only when current
        # forcing was requested. Other continuous fields use ordinary linear
        # blending (shortest arc for wave direction), without a fabricated
        # dry-state correction.
        native_wetdry_bracket_states = None
        current_fields = {'x_sea_water_velocity', 'y_sea_water_velocity'} & (set(names) | set(profile_names))
        if self._wetdry_config is not None and current_fields:
            if self._horizontal_interpolation == 'barycentric':
                face, verts, _ = self._barycentric_geometry(reader_x, reader_y)
                state0, _v0 = self._barycentric_vertex_states(before_i, verts, face)
                state1, _v1 = self._barycentric_vertex_states(after_i, verts, face)
            else:
                nodes = self._nearest_node_(np.atleast_1d(reader_x), np.atleast_1d(reader_y))
                state0 = self._optional_wet_state(before_i, nodes)
                state1 = self._optional_wet_state(after_i, nodes)
            native_wetdry_bracket_states = (state0, state1)
        self._last_dry_current_provenance = {}
        for v in names:
            if not self._variable_has_time_dimension(v):
                result[v] = e0[v]
                continue
            left = np.ma.masked_invalid(np.ma.asarray(e0[v]))
            right = np.ma.masked_invalid(np.ma.asarray(e1[v]))
            if v == 'sea_surface_wave_to_direction':
                # Interpolate along the shortest angular arc in degrees.
                with np.errstate(invalid='ignore'):
                    delta = (right - left + 180.0) % 360.0 - 180.0
                    result[v] = np.ma.masked_invalid((left + alpha*delta) % 360.0)
                continue
            if v not in current_fields or native_wetdry_bracket_states is None:
                result[v] = np.ma.masked_invalid((1.0-alpha)*left + alpha*right)
                continue
            st0, st1 = native_wetdry_bracket_states
            st0, st1 = np.asarray(st0),np.asarray(st1)
            if left.shape != st0.shape or right.shape != st1.shape:
                raise ValueError('Native source-status/current shape mismatch')
            valid0 = (~np.ma.getmaskarray(left)) & np.isfinite(np.ma.getdata(left))
            valid1 = (~np.ma.getmaskarray(right)) & np.isfinite(np.ma.getdata(right))
            # Only the opted-in barycentric policy maps UNKNOWN to an
            # EFFECTIVE zero-current bracket, without changing its state.
            is_bary = self._horizontal_interpolation == 'barycentric'
            eff0 = np.where(st0 < 0, 0, st0) if is_bary else st0
            eff1 = np.where(st1 < 0, 0, st1) if is_bary else st1
            pair_valid = valid0 & valid1 & (eff0 >= 0) & (eff1 >= 0)
            both_wet = (eff0 == 1) & (eff1 == 1)
            both_dry = (eff0 == 0) & (eff1 == 0)
            mixed = ((eff0 == 0) & (eff1 == 1)) | ((eff0 == 1) & (eff1 == 0))
            linear_value = (1.0-alpha)*left + alpha*right
            selected_after = nearest_i == after_i
            selected_value = right if selected_after else left
            is_linear = self._wetdry_config['dry_zero_time_mode'] == 'linear'
            numerical = np.ma.where(mixed & (not is_linear), selected_value, linear_value)
            out = np.ma.masked_where(~pair_valid | ~(both_wet | both_dry | mixed),
                                     np.ma.masked_invalid(numerical))
            result[v] = out
            selected_state = st1 if selected_after else st0
            # Piecewise WET/UNKNOWN selects the bracket's actual effective
            # current. Explicit linear mode blends effective boundary zero
            # with valid wet current exactly once, preserving original states.
            if is_bary:
                unknown_used = np.where(mixed & (not is_linear),
                    selected_state < 0, (st0 < 0) | (st1 < 0))
            else:
                unknown_used = np.zeros(st0.shape, dtype=bool)
            origin = np.where(~pair_valid, 'INVALID', np.where(
                mixed & (not is_linear), np.where(selected_state == 0,
                    'SHYFEM_DRY_CURRENT_ZERO_OVERRIDE', 'SOURCE_OBSERVED_VALID'),
                np.where(both_dry, 'SHYFEM_DRY_CURRENT_ZERO_OVERRIDE',
                    np.where(both_wet, 'SOURCE_OBSERVED_VALID', 'MIXED_SOURCE_AND_DRY_ZERO'))))
            origin = np.where(pair_valid & unknown_used,
                'SHYFEM_UNKNOWN_CURRENT_ZERO_OVERRIDE', origin)
            self._last_dry_current_provenance[v] = {
                'source_state_before':st0.copy(),
                'source_state_after':st1.copy(),
                'native_wet_valid_before': ((st0 == 1) & valid0).copy(),
                'native_wet_valid_after': ((st1 == 1) & valid1).copy(),
                'effective_override_before': ((st0 == 0) & valid0).copy(),
                'effective_override_after': ((st1 == 0) & valid1).copy(),
                'unknown_effective_override_before': ((st0 < 0) & valid0 & is_bary).copy(),
                'unknown_effective_override_after': ((st1 < 0) & valid1 & is_bary).copy(),
                'selected_source_time_index':int(after_i if selected_after else before_i),
                'selected_provenance':origin.copy(),
                'mode':self._wetdry_config['dry_zero_time_mode']}
        # Profiles share the same time brackets but retain original native
        # vertical coordinates; no vertical resampling is introduced here.
        if profiles is None:
            return result,None
        if p0 is None or p1 is None:
            raise ValueError('SHYFEM temporal profile missing one source record')
        # Preserve only original native profile z coordinates present in BOTH
        # snapshots; no synthetic vertical coordinates or nearest-z mapping.
        z0=np.asarray(p0['z']); z1=np.asarray(p1['z'])
        ii0=[];ii1=[]
        for i,zz in enumerate(z0):
            matches=np.flatnonzero(z1 == zz)
            if len(matches): ii0.append(i);ii1.append(int(matches[0]))
        out={'z':z0[ii0].copy()}
        for v in profiles:
            profile0=np.ma.masked_invalid(np.ma.asarray(p0[v])[ii0,:])
            profile1=np.ma.masked_invalid(np.ma.asarray(p1[v])[ii1,:])
            linear_profile=(1-alpha)*profile0 + alpha*profile1
            if native_wetdry_bracket_states is None or v not in current_fields:
                out[v]=np.ma.masked_invalid(linear_profile)
                continue
            st0, st1=native_wetdry_bracket_states
            if profile0.shape[1] != len(st0) or profile1.shape[1] != len(st1):
                raise ValueError('Native current profile/node dimension mismatch')
            is_bary = self._horizontal_interpolation == 'barycentric'
            eff0=np.where(st0<0,0,st0) if is_bary else st0
            eff1=np.where(st1<0,0,st1) if is_bary else st1
            valid=(~np.ma.getmaskarray(profile0) & ~np.ma.getmaskarray(profile1) &
                   np.isfinite(np.ma.getdata(profile0)) & np.isfinite(np.ma.getdata(profile1)) &
                   (eff0[None,:]>=0) & (eff1[None,:]>=0))
            mixed=(((eff0==0)&(eff1==1))|((eff0==1)&(eff1==0)))[None,:]
            if self._wetdry_config['dry_zero_time_mode']=='piecewise':
                selected_profile=profile1 if nearest_i==after_i else profile0
                value=np.ma.where(mixed,selected_profile,linear_profile)
            else:
                value=linear_profile
            out[v]=np.ma.masked_invalid(np.ma.masked_where(~valid,value))
            if is_bary:
                self._last_dry_current_profile_provenance[v]={
                    'source_element_state_before':st0.copy(),
                    'source_element_state_after':st1.copy(),
                    'native_layer_bottom_z':out['z'].copy(),
                    'unknown_zero_before':(st0<0).copy(),
                    'unknown_zero_after':(st1<0).copy(),
                    'mode':self._wetdry_config['dry_zero_time_mode'],
                    'provenance':'SHYFEM_D19_EFFECTIVE_ZERO_NOT_NATIVE_MEASUREMENT'}
        return result,out

    def _barycentric_native_snapshot_profiles(self, variables, profiles,
                                            profiles_depth, time, reader_x, reader_y, z):
        """Preserve native z profile coordinates with strict 3-vertex wet masks.

        This is a separate native-layer profile pathway; it never fabricates
        interpolated vertical coordinates or values between source layers.
        """
        env = self.get_variables(variables, time, reader_x, reader_y, z)
        if profiles is None:
            return env, None
        if (not self.has_vertical_levels or profiles_depth is None or
                not np.isfinite(profiles_depth) or profiles_depth <= 0):
            raise ValueError('Barycentric native profile requires valid positive profiles_depth')
        x = np.atleast_1d(reader_x); y = np.atleast_1d(reader_y)
        face, nodes, weights = self._barycentric_geometry(x,y)
        _,_,_,it,_,_ = self.nearest_time(time)
        H, _h, _eta = self._native_local_wet_depth(it,nodes.ravel())
        H = np.asarray(H,dtype=float).reshape(nodes.shape)
        bottoms = np.asarray(self.native_level_bottoms_m)
        uppers = np.r_[0.,bottoms[:-1]]
        # Admit a native layer only where all three source columns contain
        # a physically wet portion of it; do not synthesize missing layers.
        vertex_wet = ((np.isfinite(H) & (H>0))[:,:,None] &
                      (H[:,:,None]>uppers[None,None,:]) &
                      (uppers[None,None,:]<abs(float(profiles_depth))))
        all_wet = np.all(vertex_wet,axis=1)  # particle, level
        chosen = np.flatnonzero(np.any(all_wet,axis=0))
        if not chosen.size:
            chosen = np.array([0],dtype=int)
        # Native original layer-bottom interfaces, NOT synthesized midpoints.
        ret={'z':-bottoms[chosen].copy()}
        if self._wetdry_config is not None:
            element_states, _vertex_depths = self._barycentric_vertex_states(it,nodes,face)
        else:
            element_states=np.ones(len(x),dtype=np.int8)
        self._last_dry_current_profile_provenance={}
        for var in profiles:
            if not self._variable_has_vertical_dimension(var):
                raise ValueError('Barycentric SHYFEM profiles require native 3D field '+str(var))
            dvar = self.dataset[self.variable_mapping[var]]
            out=[]
            for k in chosen:
                src=self._barycentric_read_sparse(dvar,dvar.dimensions,nodes.ravel(),
                         np.full(nodes.size,int(k),dtype=int),it).reshape(nodes.shape)
                src=np.ma.masked_invalid(np.ma.asarray(src))
                bad=np.any(np.ma.getmaskarray(src),axis=1) | ~all_wet[:,k]
                values=np.einsum('ij,ij->i',weights,np.ma.getdata(src))
                out.append(np.ma.array(values,mask=bad))
            val=np.ma.vstack(out)
            if self._wetdry_config is not None and var in ('x_sea_water_velocity','y_sea_water_velocity'):
                # Effective current zeros are allowed ONLY for genuine
                # existing physically wet layer portions. Below-bed/padded
                # source levels remain masked, even for DRY or UNKNOWN states.
                override=(element_states!=1)[None,:] & all_wet[:,chosen].T
                val=self._zero_at_masked_indices(val,np.broadcast_to(override,val.shape))
                self._last_dry_current_profile_provenance[var]={
                    'source_time_index':int(it),
                    'native_layer_bottom_z':ret['z'].copy(),
                    'source_element_state':element_states.copy(),
                    'dry_zero_mask':((element_states==0)[None,:] & all_wet[:,chosen].T).copy(),
                    'unknown_zero_mask':((element_states<0)[None,:] & all_wet[:,chosen].T).copy(),
                    'provenance':'SHYFEM_D19_EFFECTIVE_ZERO_NOT_NATIVE_MEASUREMENT'}
            ret[var]=val
        return env,ret

    def _get_variables_interpolated_native_snapshot(self, variables, profiles,
                                     profiles_depth, time, reader_x, reader_y, z):
        if self._horizontal_interpolation == 'barycentric':
            return self._barycentric_native_snapshot_profiles(
                variables, profiles, profiles_depth, time, reader_x, reader_y, z)
        env = self.get_variables(variables, time, reader_x, reader_y, z)
        if profiles is None:
            return env, None
        # Native cell means are piecewise constant over each *wet part*
        # of their source layer. A nominal midpoint below the bed must not
        # erase an active terminal cell. Keep EXACT original native z values;
        # do not request midpoint point-samples (which correctly mask below-bed).
        if (not self.has_vertical_levels or profiles_depth is None or
                not np.isfinite(profiles_depth) or profiles_depth <= 0):
            raise ValueError('Native SHYFEM profile requires valid layer metadata and positive profiles_depth')
        x = np.atleast_1d(reader_x)
        y = np.atleast_1d(reader_y)
        nodes = self._nearest_node_(x, y)
        nearest_time, before, after, ti, ib, ia = self.nearest_time(time)
        bottoms = np.asarray(self.native_level_bottoms_m, dtype=float)
        uppers = np.r_[0.0, bottoms[:-1]]
        H, _h, _eta = self._native_local_wet_depth(ti, nodes)
        H = np.asarray(H, dtype=float)
        # Strict overlap: only cells with positive physical wet extent, with
        # actual source masks checked below. The virtual profile request-depth
        # limit selects existing indices but never creates or moves coordinates.
        wet = ((np.isfinite(H) & (H > 0))[:, None] &
               (H[:, None] > uppers[None, :]) &
               (uppers[None, :] < abs(float(profiles_depth))))
        # Select source levels by actual wet overlap, not by nominal midpoint
        # validity. Preserve masks for dry and padded source cells.
        selected_indices = np.flatnonzero(np.any(wet, axis=0))
        if not selected_indices.size:
            # Preserve a native level and all-masked data for dry columns so
            # existing environment fallbacks can operate; never make up a z.
            selected_indices = np.array([0], dtype=int)
        result = {'z': np.asarray(self.z)[selected_indices].copy()}
        for var in profiles:
            if var not in self.variables or not self._variable_has_vertical_dimension(var):
                raise ValueError('Native 3D SHYFEM profile variable unavailable: '+str(var))
            v = self.dataset[self.variable_mapping[var]]
            dims = v.dimensions
            if 'node' not in dims or not any(d in self.vertical_dimension_names for d in dims):
                raise ValueError('Unsupported native SHYFEM profile dimensions '+str(dims))
            def one_layer(k):
                ii=[slice(None)]*len(dims)
                if 'time' in dims:ii[dims.index('time')]=ti
                ii[dims.index('node')]=nodes
                for candidate in self.vertical_dimension_names:
                    if candidate in dims:ii[dims.index(candidate)]=int(k);break
                vals=np.ma.asarray(v[tuple(ii)])
                if vals.ndim != 1 or vals.size != nodes.size:
                    raise ValueError('Unexpected native layer data shape '+str(vals.shape))
                return vals
            values=np.ma.vstack([one_layer(k) for k in selected_indices])
            inactive=~wet[:, selected_indices].T
            values=np.ma.masked_where(inactive, values)
            if (self._wetdry_config is not None and
                    var in ('x_sea_water_velocity','y_sea_water_velocity')):
                state=self._optional_wet_state(ti,nodes)
                valid_state=np.asarray(state)==1
                values=np.ma.masked_where(~valid_state[None,:],values)
                if (var in ('x_sea_water_velocity','y_sea_water_velocity') and
                        self._wetdry_config['dry_current']=='zero'):
                    # Preserve dry-zero only for geometrically wet cells.
                    dry=(np.asarray(state)==0)[None,:] & ~inactive
                    values=self._zero_at_masked_indices(values,dry)
            result[var]=values
        return env, result

    def __nearest_level__(self, z):
        """
        Find nearest index of z in levels.
        """
        # Compatibility helper for nominal midpoint indices. Native 3-D
        # sampling above instead uses layer bottoms and time-specific eta.
        if not self.has_vertical_levels:
            raise ValueError(
                'Cannot interpolate vertically because dataset has no '
                'level/levels variable.'
            )
        return np.argmin(np.abs(self.z[:, None] - z), axis=0)
