# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Environment bodies, line attachments and bounded prepared rigid updates.

Explicit application retains a host correctness reference. Automatic turn
freezes use context-native prepared kernels where supported. Geometry is
captured in bulk without taking ownership of live lattice expressions; no
per-scalar xdeps mechanics hierarchy or entire-run pose cache is installed.
"""

from collections import ChainMap
from dataclasses import dataclass, field as dataclass_field
from graphlib import CycleError, TopologicalSorter
import hashlib
import json
from types import MappingProxyType
from weakref import WeakKeyDictionary, ref

import numpy as np

from ..composer.positions import CompensatedFloat
from ..survey import Frame
from ..table import Table
from ..general import parse_anchor_spec
from ..base_element import Replica
from ..beam_elements.slice_base import _SliceBase
from .sources import LiveValue, decode_source, encode_source, requires_time_series
from .motion import (RigidMotion, COORDINATES, frozen_array, checked_times,
                     sample_at, _RecordValues, _ScalarMotionSamples)
from .installation import RigidOffset
from .tables import GROUND
from .applied_history import _CapturedSourceMask
from .local_deformations import (
    rotation_increment,
    compose_rotation,
    compose,
    inherit,
    static_local,
    lower,
)


_FIELDS = (
    'shift_x',
    'shift_y',
    'shift_s',
    'rot_x_rad',
    'rot_y_rad',
    'rot_s_rad_no_frame',
    'rot_shift_anchor',
)
_GEOMETRY = ('length', 'angle', 'h', 'hxl', 'rot_s_rad')
_WORLD_COLUMNS = ('X', 'Y', 'Z', 'theta', 'phi', 'psi')
_SOLENOID_AXIS_FIELDS = ('x0', 'y0')
_LOCAL_COMPONENTS = ('x', 'y', 's', 'pitch', 'yaw', 'roll')


def _support_input(supports):
    """Parse support points, contact widths and optional normals.

    Returns (frame, points, normals, widths, names) with frame 'local' (x, y, s; nx,
    ny, ns) or 'world' (X, Y, Z; NX, NY, NZ); normals are None when omitted.
    contact_width [m] is required: one value for all supports or a column.
    """
    if isinstance(supports, Table):
        supports = {key: supports[key] for key in supports._col_names}
    if not isinstance(supports, dict):
        raise ValueError('Give supports as a dict or Table of named columns')
    for frame, points, normals in (('local', 'xys', ('nx', 'ny', 'ns')),
                                   ('world', 'XYZ', ('NX', 'NY', 'NZ'))):
        if set(points) <= set(supports):
            break
    else:
        raise ValueError('Supports need all of x, y, s (body frame) or X, Y, Z (survey frame)')
    if set(supports) - {*points, *normals, 'contact_width', 'name'}:
        raise ValueError(
            f'Support columns must be {", ".join(points)}, contact_width and '
            f'optionally name and {", ".join(normals)}, in one frame'
        )
    if 'contact_width' not in supports:
        raise ValueError('Give each support a contact_width [m], the floor contact size')
    supports = dict(supports)
    widths = np.asarray(supports.pop('contact_width'), dtype=float)
    names = supports.pop('name', None)
    def column(key):
        value = frozen_array(supports[key])
        if value.ndim != 1 or not len(value):
            raise ValueError('Support columns must be nonempty one-dimensional arrays')
        return value
    present = [key in supports for key in normals]
    if any(present) and not all(present):
        raise ValueError('Give all three normal components or none')
    if len({len(column(key)) for key in supports}) != 1:
        raise ValueError('Support columns must have equal lengths')
    coordinates = np.column_stack([column(key) for key in points])
    vectors = np.column_stack([column(key) for key in normals]) if all(present) else None
    if vectors is not None:
        norms = np.linalg.norm(vectors, axis=1)
        if np.any(norms == 0):
            raise ValueError('Support normals must be nonzero')
        vectors = vectors / norms[:, None]
    if widths.ndim > 1 or (widths.ndim == 1 and len(widths) != len(coordinates)):
        raise ValueError('contact_width must be one value or one per support')
    widths = np.broadcast_to(widths, len(coordinates))
    if not np.all(np.isfinite(widths) & (widths > 0)):
        raise ValueError('Support contact widths must be finite and positive [m]')
    return frame, coordinates, vectors, widths, _support_names(names, len(coordinates))


def _support_names(names, count):
    if names is None:
        return None
    if isinstance(names, str):
        raise ValueError('Support names must be a column of nonempty strings')
    try:
        names = tuple(names)
    except TypeError as exc:
        raise ValueError('Support names must be a column of nonempty strings') from exc
    if len(names) != count or any(not isinstance(name, str) or not name for name in names):
        raise ValueError('Give one nonempty name per support')
    return names


def _local_supports(supports, nominal):
    """Body-local (n, 7) points, unit normals and contact widths from parsed input."""
    if supports is None:
        return None
    frame, points, normals, widths, _ = supports
    rotation, origin = nominal[:3, :3], nominal[:3, 3]
    if frame == 'world':
        points = (points - origin) @ rotation
        normals = None if normals is None else normals @ rotation
    if normals is None:
        normals = np.broadcast_to([0., 1., 0.], points.shape)
    return frozen_array(np.column_stack([points, normals, widths]))


def _ring_span(survey, indices):
    """Rotation of sorted element indices that starts the span on a closed ring.

    The span is the arc outside the largest gap between its elements; a tie
    has no unique arc. Returns (first, wrapped midpoint s or None).
    """
    from ..aperture.aperture import _survey_is_closed

    if len(indices) < 2 or not _survey_is_closed(survey):
        return 0, None
    starts = survey.s[indices]
    ends = starts + survey.drift_length[indices]
    length = survey.s[-1] - survey.s[0]
    gaps = np.r_[starts[1:] - ends[:-1], length - ends[-1] + starts[0]]
    gap = int(np.argmax(gaps))
    if np.count_nonzero(gaps[gap] - gaps <= 64 * np.finfo(float).eps * length) != 1:
        raise ValueError('ambiguous circular span; give an explicit at')
    if gap == len(indices) - 1:
        return 0, None
    midpoint = .5 * (starts[gap + 1] + ends[gap] + length)
    return gap + 1, survey.s[0] + (midpoint - survey.s[0]) % length


def _normalize_body_assignments(assignments):
    """Convert native definition tables into the same mapping used by construction."""
    if isinstance(assignments, Table):
        columns = assignments._col_names
        if 'name' not in columns or not len(assignments):
            raise ValueError('Body definition table requires nonempty name rows')
        names = list(assignments['name'])
        if (
            any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError('Body definition names must be unique nonempty strings')
        values = {column: assignments[column] for column in columns if column != 'name'}
        offset_columns = ('offset_x', 'offset_y', 'offset_s')
        if any(column in values for column in offset_columns):
            if 'offset' in values:
                raise ValueError('Provide offset or its scalar table columns, not both')
            offsets = [
                np.asarray(values.pop(column, np.zeros(len(names))))
                for column in offset_columns
            ]
            if any(offset.shape != (len(names),) for offset in offsets):
                raise ValueError('Offset coordinate columns must be scalar per body')
            values['offset'] = np.column_stack(offsets)
        world = [column in values for column in _WORLD_COLUMNS]
        if any(world):
            if not all(world[:3]) or any(world[3:]) and not all(world[3:]):
                raise ValueError(
                    'World placement needs X, Y, Z and all or none of theta, phi, psi'
                )
            if 'at' in values:
                raise ValueError('Provide at or world placement columns, not both')
            columns = [np.asarray(values.pop(column, np.zeros(len(names))), dtype=float)
                       for column in _WORLD_COLUMNS]
            if any(column.shape != (len(names),) for column in columns):
                raise ValueError('World placement columns must be scalar per body')
            at = np.empty(len(names), dtype=object)
            for index, (X, Y, Z, theta, phi, psi) in enumerate(zip(*columns)):
                at[index] = Frame.from_survey_angles(
                    X=X, Y=Y, Z=Z, theta=theta, phi=phi, psi=psi)
            values['at'] = at
        assignments = {
            name: {
                column: value[index]
                for column, value in values.items()
                if value[index] is not None
            }
            for index, name in enumerate(names)
        }
    if not hasattr(assignments, 'items') or not assignments:
        raise ValueError('Use a body definition Table or nonempty mapping')
    return assignments


def _frame(value):
    if isinstance(value, Frame):
        matrix = value.matrix.copy()
    else:
        if np.iscomplexobj(value):
            raise ValueError('Anchor coordinates must be real')
        point = np.asarray(value, dtype=float)
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise ValueError('Use an xt.Frame or finite XYZ coordinates [m]')
        matrix = np.eye(4)
        matrix[:3, 3] = point
    _check_rigid_transforms(matrix[None])
    return Frame(matrix)


def _check_rigid_transforms(matrices):
    """Require finite proper rigid 4x4 transforms, stacked on the first axis."""
    rotation = matrices[:, :3, :3]
    finite = np.all(np.isfinite(matrices), axis=(1, 2))
    rotation = np.where(finite[:, None, None], rotation, np.eye(3))
    if not (
        np.all(finite)
        and np.all(np.abs(matrices[:, 3] - [0, 0, 0, 1]) <= 1e-14)
        and np.all(np.abs(np.swapaxes(rotation, 1, 2) @ rotation - np.eye(3)) <= 1e-12)
        and np.all(np.abs(np.linalg.det(rotation) - 1.0) <= 1e-12)
    ):
        raise ValueError('Frame must be a finite proper rigid transform')


def _placement_spec(name, at, element_names, parent):
    """Classify one body placement; survey references are resolved in bulk."""
    if isinstance(at, str) and at == 'parent':
        if parent is None:
            raise ValueError(f"{name}: at='parent' requires a parent")
        return ('parent',)
    if at is None:
        if element_names:
            return ('span', tuple(element_names))
        if parent is not None:
            return ('parent',)
        raise ValueError(f'{name}: specify at, attached elements or a parent')
    if isinstance(at, str):
        if '@' not in at:
            raise ValueError(f'{name}: use at=element@start, element@centre or element@end')
        return ('element', at)
    if isinstance(at, Frame):
        return ('frame', _frame(at))
    if isinstance(at, (int, float, np.integer, np.floating)) and not isinstance(
            at, (bool, np.bool_)):
        if not np.isfinite(at):
            raise ValueError(f'{name}: the longitudinal position must be finite')
        return ('s', float(at))
    raise ValueError(
        f"{name}: use at=element@anchor, a position s [m], an xt.Frame or 'parent'"
    )


def _values(element, fields=_FIELDS):
    return np.array([float(getattr(element, name)) for name in fields])


def _attachment_fields(attachment):
    return attachment.get('fields', _SOLENOID_AXIS_FIELDS if 'projection' in attachment else _FIELDS)


def _check_transverse_values(body, values):
    if body._transverse_only and np.any(np.asarray(values)[..., 2:]):
        raise ValueError(
            f'{body.name}: relative solenoid axis supports only transverse x/y '
            'translations; move the common chart for rigid rotations and longitudinal motion'
        )


def _reference_values(body):
    values = [getattr(body, name) for name in COORDINATES]
    if np.iscomplexobj(values):
        raise ValueError(f'{body.name}: local alignment must be real')
    values = np.asarray(values, dtype=float)
    if values.shape != (6,):
        raise ValueError(f'{body.name}: local alignment must be six scalar coordinates')
    if not np.all(np.isfinite(values)):
        raise ValueError(f'{body.name}: local alignment must be finite')
    _check_transverse_values(body, values)
    return values


def _geometry(element):
    return tuple(float(getattr(element, name, 0.0)) for name in _GEOMETRY)


def _reference_geometry(element):
    # Survey dispatches frame-changing elements through this protocol instead
    # of the length/angle/tilt arc. Capture the same increment, so Translation,
    # Rotation (including its sequence), native slice edges and custom survey
    # elements cannot change the reference path behind an adopted binding.
    # GeometryGuard also traces the scalar storage read by this call once.
    frame_increment = None
    if hasattr(element, 'track_frame'):
        frame = Frame()
        element.track_frame(frame, backtrack=False)
        frame_increment = tuple(frame.matrix.ravel())
    return (
        _geometry(element),
        bool(getattr(element, 'isthick', False)),
        getattr(element, 'rbend_model', None),
        frame_increment,
    )


def _resolved_slice_parent(element, elements):
    """Check both the survey name and the tracking reference of a native slice."""
    name = getattr(element, 'parent_name', None)
    parent = elements.get(name)
    if parent is None or isinstance(parent, (Replica, _SliceBase)):
        raise ValueError(
            'Native slice reference geometry requires a resolved, named parent'
        )
    actual = element._parent
    if actual is not None and actual is not parent:
        raise ValueError('Native slice reference geometry changed: inconsistent parent')
    return parent


def _slice_reference_geometry(element, elements):
    parent = _resolved_slice_parent(element, elements)
    # The survey has already linked the native slices. Trace the actual
    # tracking reference as well: the cached Python parent alone cannot detect
    # a changed Xobject pointer. GeometryGuard gathers these bytes in bulk.
    pointer = element._xobject._parent
    if (
        pointer is None
        or pointer._buffer is not parent._buffer
        or pointer._offset != parent._offset
    ):
        raise ValueError('Native slice reference geometry changed: inconsistent pointer')
    return (
        element.parent_name,
        id(parent),
        float(element.weight),
        float(element.slice_offset),
        _reference_geometry(parent),
    )


def _reference_geometry_digest(geometry):
    """Fingerprint the captured reference path without process-local object IDs."""
    def canonical(value):
        if isinstance(value, tuple):
            return tuple(canonical(item) for item in value)
        if isinstance(value, np.generic):
            value = value.item()
        # A serialized lattice may omit a default -0.0 field. For reference
        # geometry +0.0 and -0.0 describe the same transform.
        return 0.0 if isinstance(value, float) and value == 0.0 else value

    portable = []
    for _, signature in geometry:
        if signature[0] == 'mechanics_boundary':
            role, cls, sequence = signature
            signature = (role, cls.__name__, sequence)
        if len(signature) == 5:  # Native slice signature includes its parent.
            parent_name, _, weight, offset, parent = signature[-1]
            signature = (*signature[:-1], (parent_name, weight, offset, parent))
        portable.append(canonical(signature))
    encoded = json.dumps(portable, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('ascii')).hexdigest()


def _storage_identity(element):
    xobject = getattr(element, '_xobject', None)
    if xobject is not None:
        return id(xobject._buffer), xobject._offset
    return None


def _check_alignment_consumers(manager, alignment_refs):
    if manager is None or not alignment_refs:
        return
    # Numeric lowering bypasses xdeps propagation. Inspect graph metadata once
    # at entry, rather than leaving downstream variables/fields silently stale.
    if not alignment_refs.isdisjoint(
        reference for reference, tasks in manager.deptasks.items() if tasks
    ):
        raise ValueError(
            'Mechanics alignment outputs cannot drive xdeps expressions; '
            'sample mechanics tables explicitly instead'
        )


class _BodyPoses(dict):
    """World display frames retaining their precise local deformation data."""

    def __init__(self, manager, deformations):
        self._deformations = deformations
        for name, (translation, increment) in deformations.items():
            nominal = manager[name]._nominal
            matrix = nominal.copy()
            matrix[:3, 3] += nominal[:3, :3] @ translation
            matrix[:3, :3] += nominal[:3, :3] @ increment
            self[name] = Frame(matrix)


class _BodyDeformations(dict):
    """Composed increments and the exact local inputs before inheritance."""

    def __init__(self, composed, local):
        super().__init__(composed)
        self.local = local


@dataclass(frozen=True, slots=True)
class FrozenMechanicalState:
    """One line's applied alignment and matching fixed-survey aperture cuts.

    time_s is the request; pose_time_s is the actual freeze used. static_case
    maps body names to six reference coordinates followed by six installation
    coordinates. design_alignment holds the adopted element alignment fields.
    live_values contains the normalized enabled live inputs used in this freeze.
    Element frames and aperture checks are detached outputs for inspection
    or for building a frozen tracking line, except persistent aperture
    limits, which later freezes with the same limits overwrite.
    """

    time_s: float
    pose_time_s: float
    query_kind: str
    element_poses: object
    aperture: object
    pipe_table: object
    limits: object
    design_alignment: object
    static_case: object
    source_names: tuple
    disabled_sources: tuple
    prescribed_record: object
    live_values: object


@dataclass(slots=True)
class RigidBody:
    """Local alignment about a nominal world datum frame; SI units.

    Pitch/yaw/roll follow xt.Frame.from_survey_angles(phi,theta,psi), i.e.
    Ry(yaw) Rx(-pitch) Rz(roll). Ancestor rotations compose as matrices.
    These settings extend the deliberate reference; installation is a separate
    static layer, and dynamic sources never write either set of inputs.
    Topology and datum frames are fixed after creation.
    """

    name: str
    parent: str | None
    _nominal: np.ndarray
    shift_x: float = 0.0
    shift_y: float = 0.0
    shift_s: float = 0.0
    rot_x_rad: float = 0.0
    rot_y_rad: float = 0.0
    rot_s_rad: float = 0.0
    installation: RigidOffset = dataclass_field(default_factory=RigidOffset)
    _supports: object = None
    _support_names: tuple | None = None
    kind: str = 'body'
    _transverse_only: bool = False

    def __setattr__(self, name, value):
        if name in (
            'name',
            'parent',
            '_nominal',
            '_supports',
            '_support_names',
            'kind',
            '_transverse_only',
        ) and hasattr(self, name):
            raise AttributeError('Body topology is fixed; create a new binding')
        object.__setattr__(self, name, value)

    @property
    def nominal_frame(self):
        return Frame(self._nominal)

    @property
    def supports(self):
        """Where this body rests on the body below it, or None.

        A Table of support points in body coordinates (x, y, s) and in the
        nominal survey frame (X, Y, Z) [m], with unit surface normals in both
        frames (nx, ny, ns and NX, NY, NZ). No installation or dynamics.
        """
        from .tables import support_table

        return None if self._supports is None else support_table(self)


@dataclass(frozen=True)
class SourceBinding:
    name: str
    source: object
    targets: tuple
    component: str | None
    reference: str = 'relative'
    role: str = 'disturbance'
    live: bool = False
    transverse_indices: tuple = ()

    def _check_transverse(self, values, *, selected=None):
        indices = self.transverse_indices
        if selected is not None:
            indices = tuple(i for i, target in enumerate(selected)
                            if target in self.transverse_indices)
        if indices and np.any(values[..., list(indices), 2:]):
            raise ValueError(
                f'{self.name}: relative solenoid axis supports only transverse x/y translations'
            )


class MechanicalTimeSeries:
    """Reusable sampled source displacements, independent of live body settings.

    Values are read-only (time, target, 6) arrays in metres and survey radians.
    Reuse this object for matched comparisons. replay_modes reports source
    evaluation, linear interpolation, or previous-sample hold for each binding.
    All replay is bounded by the supplied record. Accessing values for a
    generated scalar source expands its single stored component on demand.
    """

    def __setattr__(self, name, value):
        if hasattr(self, name):
            raise AttributeError('MechanicalTimeSeries is read-only')
        object.__setattr__(self, name, value)

    def __delattr__(self, name):
        raise AttributeError('MechanicalTimeSeries is read-only')

    def __init__(self, manager, time_s, values, *, interpolation='linear', _providers=None):
        times = checked_times(time_s)
        if any(
            name not in manager.sources or manager.sources[name].live for name in values
        ):
            raise ValueError(
                'Time series channels must name existing prescribed source bindings'
            )
        arrays = {name: value if isinstance(value, _ScalarMotionSamples) else frozen_array(value)
                  for name, value in values.items()}
        if any(
            value.shape != (len(times), len(manager.sources[name].targets), 6)
            for name, value in arrays.items()
        ):
            raise ValueError(
                'Time series values must have shape (times, source targets, 6)'
            )
        for name, value in arrays.items():
            if isinstance(value, _ScalarMotionSamples):
                # Generated scalar bindings already constrain transverse-only bodies.
                continue
            manager.sources[name]._check_transverse(value)
        self._manager = ref(manager)
        self._revision = manager._revision
        self._bodies = tuple(manager.bodies)
        self._targets = MappingProxyType(
            {name: manager.sources[name].targets for name in values}
        )
        self.references = MappingProxyType(
            {name: manager.sources[name].reference for name in values}
        )
        self.omitted_live_sources = tuple(
            name for name, binding in manager.sources.items() if binding.live
        )
        self._live_targets = {
            name: manager.sources[name].targets for name in self.omitted_live_sources
        }
        self.body_frames = manager._record_body_frames()
        self.time_s = times
        self._samples = MappingProxyType(arrays)
        self.values = _RecordValues(self._samples)
        if interpolation not in ('linear', 'previous'):
            raise ValueError('Use linear or previous replay for supplied samples')
        self._providers = MappingProxyType(dict(_providers or {}))
        self.replay_modes = MappingProxyType({
            name: 'source' if name in self._providers else interpolation for name in arrays
        })

    def _slice_samples(self, samples):
        """Keep a contiguous interval of immutable samples and its replay law."""
        if not isinstance(samples, slice):
            raise TypeError('Select motion samples with a slice')
        start, stop, step = samples.indices(len(self.time_s))
        if step != 1 or stop - start < 2:
            raise ValueError('Select at least two contiguous motion samples')
        samples = slice(start, stop)
        arrays = {
            name: value._slice(samples) if isinstance(value, _ScalarMotionSamples) else value[samples]
            for name, value in self._samples.items()
        }
        out = object.__new__(type(self))
        stored = MappingProxyType(arrays)
        out.__dict__.update(self.__dict__, time_s=self.time_s[samples],
                            _samples=stored, values=_RecordValues(stored))
        return out

    def _sample_blocks(self, name):
        """Yield canonical dense bytes in blocks for evidence digests."""
        samples = self._samples[name]
        if not isinstance(samples, _ScalarMotionSamples):
            yield samples
            return
        # Read one epoch even if it exceeds the nominal scratch budget.
        epochs = max(1, (1024**2) // (samples.shape[1] * 6 * np.dtype(float).itemsize))
        for start in range(0, len(self.time_s), epochs):
            yield samples[start:start + epochs]

    def _check_time(self, time_s):
        if time_s < self.time_s[0] or time_s > self.time_s[-1]:
            raise ValueError('Requested time lies outside the computed motion record')

    def _sample(self, binding, time_s, *, positions=None, selection=slice(None), time_s_error=0.):
        from .sources import ATLGroundMotion

        if type(binding.source) is ATLGroundMotion:
            binding.source._check_time(time_s, time_s_error)
        name = binding.name
        provider = self._providers.get(name)
        if provider is None:
            return sample_at(self.time_s, self._samples[name], time_s,
                             interpolation=self.replay_modes[name], selection=selection,
                             time_s_error=time_s_error)
        self._check_time(time_s)
        # At a represented record knot the exact provider has already been
        # evaluated on the complete receiver set. A nonzero compensated
        # residual is a different physical epoch and still needs evaluation.
        knot = np.searchsorted(self.time_s, time_s)
        if (time_s_error == 0. and knot < len(self.time_s)
                and time_s == self.time_s[knot]):
            return self._samples[name][knot, selection]
        if type(provider) is RigidMotion:
            return sample_at(provider.time_s, provider.values, time_s, selection=selection,
                             time_s_error=time_s_error)
        values = self._manager()._evaluate_source(
            binding, np.array([time_s]), positions=positions, provider=provider,
            time_s_error=time_s_error,
        )
        return values[0, selection]

    def get_table(self, body):
        """Direct source coordinates; no static or inherited motion.

        Multiple relative input rotations compose in source insertion order.
        """
        if body not in self._bodies:
            raise KeyError(body)
        if any(body in targets for targets in self._live_targets.values()):
            raise ValueError(
                'A prescribed time series does not contain live source history'
            )
        values = np.zeros((len(self.time_s), 6))
        rotation = np.broadcast_to(np.eye(3), (len(self.time_s), 3, 3)).copy()
        for name, targets in self._targets.items():
            if body in targets:
                current = self._samples[name][:, targets.index(body)]
                values[:, :3] += current[:, :3]
                if np.any(current[:, 3:]):
                    from scipy.spatial.transform import Rotation

                    rotation = (
                        Rotation.from_euler(
                            'YXZ', current[:, [4, 3, 5]] * [1, -1, 1]
                        ).as_matrix()
                        @ rotation
                    )
        from .motion import angles_from_matrix

        values[:, 3:] = angles_from_matrix(rotation)
        return Table(
            dict(
                time_s=self.time_s.copy(),
                **{field: values[:, i] for i, field in enumerate(COORDINATES)},
            ),
            index='time_s',
        )

    def _check(self, manager):
        if (
            self._manager() is not manager
            or manager is None
            or manager._revision != self._revision
        ):
            raise ValueError(
                'Time series belongs to another or changed mechanics model'
            )


class MechanicsManager:
    """Physical bodies and motion sources shared by lines in one environment.

    Access as env.mechanics. line.mechanics supplies a bound line view of the
    same manager. The environment is a geometry namespace, not an implicit
    common turn clock: all motion queries/application use physical time_s.
    Ownership checks cover physical lines in this environment. Explicitly
    sharing writable Xobject storage with another environment is unsupported;
    use env.copy() for independent mechanics scenarios.
    """

    def __init__(self, env):
        self._env_ref = ref(env)
        self._bodies, self._sources = {}, {}
        self._line_views = WeakKeyDictionary()
        self._revision = 0
        self._disabled = ()
        self._support_plans = (None, {})
        self._record_frames = (None, None)

    @property
    def env(self):
        return self._env_ref()

    @property
    def bodies(self):
        return MappingProxyType(self._bodies)

    @property
    def sources(self):
        return MappingProxyType(self._sources)

    @property
    def _has_configuration(self):
        """Distinguish configured mechanics from lazy accessor creation."""
        return bool(
            self._bodies
            or self._sources
            or any(view._has_configuration for view in self._line_views.values())
        )

    def __getitem__(self, name):
        return self._bodies[name]

    def for_line(self, line):
        """Return the existing bound view; never create a second physical world."""
        if isinstance(line, str):
            line = self.env.lines[line]
        if line.env is not self.env:
            raise ValueError('Line must belong to this mechanics environment')
        if line not in self._line_views:
            self._line_views[line] = LineMechanics(self, line)
        return self._line_views[line]

    def generate_installation_errors(self, **kwargs):
        """Generate an independent reproducible static case; no automatic writes."""
        from .installation import generate_installation_errors

        return generate_installation_errors(self, **kwargs)

    def installation_errors_from_survey(self, survey, *, survey_at=None):
        """Convert a world survey of body measurement frames to a static case.

        Accept a Table or column dictionary containing name, X, Y, Z [m],
        optionally phi, theta, psi [survey rad]. Without angles, a body
        keeps its carried mount orientation. Parent placements are resolved
        before child placements. Unselected ancestors retain their static
        installation. survey_at defaults to the body anchor; use a local
        Frame, attached span/element anchor, or dictionary by body name
        to locate independent measurement frames. No source is sampled
        or element changed.
        """
        from .installation import installation_errors_from_survey

        return installation_errors_from_survey(self, survey, survey_at=survey_at)

    def get_installation_errors(self, *, bodies=None):
        """Capture an immutable static case of the selected bodies (all by default)."""
        from .installation import InstallationErrors

        names = (
            tuple(self.bodies) if bodies is None
            else ((bodies,) if isinstance(bodies, str) else tuple(bodies))
        )
        self._body_closure(names)
        values = np.array(
            [self[name].installation.values() for name in names]
        ).reshape(-1, 6)
        return InstallationErrors(names, values)

    def reset_installation_errors(self, *, bodies=None):
        """Zero selected installation offsets; retain design, sources and topology.

        All bodies are selected by default. Call apply to update tracking fields.
        """
        from .installation import InstallationErrors

        names = (
            tuple(self.bodies) if bodies is None
            else ((bodies,) if isinstance(bodies, str) else tuple(bodies))
        )
        self._body_closure(names)
        InstallationErrors(names, np.zeros((len(names), 6))).apply(self)

    def _line(self, line):
        if line is None:
            if len(self.env.lines) != 1:
                raise ValueError(
                    'Specify line= or use line.mechanics when the environment has multiple lines'
                )
            line = next(iter(self.env.lines.values()))
        return self.for_line(line)

    def new_body(
        self,
        name,
        *,
        elements=None,
        rigid_section=None,
        line=None,
        at=None,
        offset=None,
        parent=None,
        supports=None,
        kind='body',
    ):
        """Create a named rigid magnet, pickup, equipment or support body.

        The body's datum is located by at and refined by offset:

        - at omitted with elements: the reference-path frame at the middle
          (in s) of the attached span, from the first entrance to the last
          exit. The datum is a reference frame, not a centre of mass.
        - at omitted with a parent and no elements, or at='parent': the
          parent's datum.
        - at='element@start|centre|end': that reference-path frame.
        - at=s (float): the reference-path frame of the line at s [m].
        - at=xt.Frame: a nominal world placement.

        rigid_section=(first, last) attaches a contiguous interval of native
        tracking occurrences instead of individual alignment fields. Both
        ends are inclusive. The interval moves as one chart; generated
        native boundary maps remain in the line until clear(). With no at,
        use the interval midpoint. Choose field-free boundaries. Ordinary
        alignment-capable members can be attached separately after the section
        is created; their physical ownership then differs from the chart.

        offset is a local (x, y, s) translation [m] or an xt.Frame relative
        to the frame at resolved to. at never attaches anything; elements,
        when supplied, are attached and keep their surveyed positions
        relative to the body. parent decides only motion inheritance.
        supports gives where the body rests on the body below it (or the
        ground, for a root): a dict or Table with equal-length columns x, y, s
        (body frame) or X, Y, Z (survey frame) [m], and optionally unit normals
        nx, ny, ns or NX, NY, NZ of the supporting surface (default body-local
        +y, a floor). An optional name column labels individual contacts.
        Each body stores its own copy.
        kind is an explicit table-selection label (body, magnet, pickup, ...).
        """
        if not isinstance(name, str) or not name:
            raise ValueError('Use a new nonempty body name')
        if rigid_section is not None:
            self._check_new_body_name(name)
            if elements is not None:
                raise ValueError('Select elements or rigid_section, not both')
            from .sections import prepare_sections, install_sections

            view = self._line(line)
            parts, midpoint, survey = prepare_sections(view, rigid_section)
            spec = _placement_spec(name, midpoint if at is None else at, (), parent)
            if spec[0] == 'parent':
                parent_name = parent.name if isinstance(parent, RigidBody) else parent
                nominal = self[parent_name].nominal_frame
            elif spec[0] == 'frame':
                nominal = spec[1]
            else:
                nominal = view._resolve_at([spec], survey=survey)[spec]
            if offset is not None:
                nominal = nominal @ _frame(offset)
            body = self._body_definition(
                name, nominal=nominal, parent=parent, kind=kind,
                supports=None if supports is None else _support_input(supports),
            )
            install_sections(view, name, parts)
            self._bodies[name] = body
            return body
        return self.new_bodies({
            name: dict(elements=elements, at=at, offset=offset, parent=parent,
                       supports=supports),
        }, line=line, kind=kind)[name]

    def new_girder(
        self,
        name,
        *,
        elements=None,
        rigid_section=None,
        line=None,
        at=None,
        offset=None,
        parent=None,
        supports=None,
    ):
        """Create a physical support body; placement as in new_body."""
        return self.new_body(
            name,
            elements=elements,
            rigid_section=rigid_section,
            line=line,
            at=at,
            offset=offset,
            parent=parent,
            supports=supports,
            kind='girder',
        )

    def new_girders(self, assignments, *, line=None, at=None, offset=None):
        """Create several supports with one survey; see new_bodies."""
        return self.new_bodies(
            assignments, line=line, kind='girder', at=at, offset=offset,
        )

    def new_bodies(self, assignments, *, line=None, kind='body', at=None, offset=None):
        """Create a validated batch of physical bodies, with at most one survey.

        Accept a Table with name and new_body option columns, or a mapping
        from names to those options (or lists of elements to attach).
        A table may express offset as scalar offset_x, offset_y and offset_s
        columns [m], and a world placement as X, Y, Z and optionally theta,
        phi, psi columns (survey convention). Common at/offset apply to rows
        that do not set them. Empty elements cells denote no attachment.
        Per-row kind overrides the common kind. Parents can already exist or
        be defined in the same batch, in any order. The entire hierarchy is
        validated before installing anything.
        """
        assignments = _normalize_body_assignments(assignments)
        definitions = []
        all_elements, survey_references = [], []
        for name, value in assignments.items():
            self._check_new_body_name(name)
            options = dict(value) if isinstance(value, dict) else {'elements': value}
            if set(options) - {
                'elements', 'at', 'offset', 'parent', 'supports', 'kind',
            }:
                raise ValueError(f'{name}: unknown body definition option')
            elements = options.pop('elements', None)
            if isinstance(elements, str) and not elements:
                elements = None
            element_names = () if elements is None else (
                (elements,) if isinstance(elements, str) else tuple(elements)
            )
            if elements is not None and not element_names:
                raise ValueError('Select nonempty unique element names')
            placement = options.pop('at', None)
            placement = at if placement is None else placement
            body_offset = options.pop('offset', None)
            body_offset = offset if body_offset is None else body_offset
            options.setdefault('parent', None)
            if isinstance(options['parent'], str) and not options['parent']:
                options['parent'] = None
            if isinstance(options['parent'], RigidBody):
                parent = options['parent']
                if self._bodies.get(parent.name) is not parent:
                    raise ValueError('Parent must belong to this environment')
                options['parent'] = parent.name
            options.setdefault('kind', kind)
            supports = options.pop('supports', None)
            options['supports'] = None if supports is None else _support_input(supports)
            spec = _placement_spec(name, placement, element_names, options['parent'])
            if spec[0] in ('element', 's', 'span'):
                survey_references.append(spec)
            definitions.append((name, element_names, spec, body_offset, options))
            all_elements.extend(element_names)

        by_name = {definition[0]: definition for definition in definitions}
        hierarchy = {}
        for name, _, _, _, options in definitions:
            parent = options['parent']
            if parent is not None and (
                    not isinstance(parent, str)
                    or parent not in self._bodies and parent not in by_name):
                raise ValueError(f'{name}: unknown parent body {parent!r}')
            hierarchy[name] = (parent,) if parent in by_name else ()
        try:
            order = tuple(TopologicalSorter(hierarchy).static_order())
        except CycleError as exc:
            raise ValueError('Cyclic mechanics body hierarchy') from exc

        view = self._line(line) if all_elements or survey_references else None
        surveys = []

        def survey():
            # Validate attachments before surveying; survey at most once.
            if not surveys:
                surveys.append(view._nominal_survey(include_element_frames=True, reverse=False))
            return surveys[0]

        candidates = view._candidates(all_elements, survey=survey) if all_elements else []
        resolved = (view._resolve_at(survey_references, survey=survey())
                    if survey_references else {})
        body_by_element = {
            element: name for name, elements, _, _, _ in definitions for element in elements
        }
        candidates_by_body = {name: [] for name, _, _, _, _ in definitions}
        for candidate in candidates:
            candidates_by_body[body_by_element[candidate['element']]].append(candidate)

        # Prepare all definitions before installing any body or attachment.
        prepared = []
        available = ChainMap({}, self._bodies)
        for name in order:
            _, _, spec, body_offset, options = by_name[name]
            if spec[0] == 'parent':
                nominal = available[options['parent']].nominal_frame
            elif spec[0] == 'frame':
                nominal = spec[1]
            else:
                nominal = resolved[spec]
            if body_offset is not None:
                nominal = nominal @ _frame(body_offset)
            body = self._body_definition(name, nominal=nominal, bodies=available, **options)
            available[name] = body
            prepared.append((body, candidates_by_body[name]))
        for body, selected in prepared:
            for candidate in selected:
                candidate['body'] = body.name
        if candidates:
            view._install_candidates(candidates)
        elif survey_references:
            view._capture_sequence()
        for body, _ in prepared:
            self._bodies[body.name] = body
        self._revision += 1
        return {body.name: body for body, _ in prepared}

    def attach_bodies(self, assignments, *, line=None):
        """Attach existing physical bodies with one line survey."""
        return self._line(line).attach_bodies(assignments)

    def new_solenoid_axis(self, name, *, elements, line=None, at=None):
        """Create a transverse field-axis body relative to one attached chart."""
        return self._line(line).new_solenoid_axis(name, elements=elements, at=at)

    def _check_new_body_name(self, name):
        if not isinstance(name, str) or not name or name in self._bodies:
            raise ValueError('Use a new nonempty body name')
        if name == GROUND:
            raise ValueError(f"'{GROUND}' names the fixed reference below every root body")

    def _body_definition(
        self,
        name,
        *,
        nominal,
        parent,
        supports,
        kind,
        transverse_only=False,
        bodies=None,
    ):
        """Validate/build a body without changing the manager or line."""
        if not isinstance(kind, str) or not kind:
            raise ValueError(
                'Use a nonempty body kind, e.g. magnet, pickup or equipment'
            )
        if not isinstance(transverse_only, (bool, np.bool_)):
            raise ValueError('A transverse-only body flag must be boolean')
        self._check_new_body_name(name)
        bodies = self._bodies if bodies is None else bodies
        if isinstance(parent, RigidBody):
            if bodies.get(parent.name) is not parent:
                raise ValueError('Parent must belong to this environment')
            parent = parent.name
        if parent is not None and parent not in bodies:
            raise ValueError('Create the parent body first')
        nominal = _frame(nominal)
        frozen = np.frombuffer(nominal.matrix.tobytes(), dtype=float).reshape(4, 4)
        return RigidBody(
            name, parent, frozen, _supports=_local_supports(supports, frozen), kind=kind,
            _support_names=None if supports is None else supports[-1],
            _transverse_only=bool(transverse_only),
        )

    def add_source(
        self,
        name,
        source,
        *,
        targets,
        component=None,
        reference='relative',
        role='disturbance',
        live=False,
    ):
        """Bind a named source model, independently of girder construction.

        Scalar inputs use nominal-body x/y/s [m] or pitch/yaw/roll [rad],
        defaulting to y. World fields and six-coordinate sources do not take
        a component.
        RigidMotion and ModalMotion supply all six coordinates. A mounted
        body always inherits parent motion. Supply its response relative to
        the carried port, for example using RigidMotion.relative_to().
        The legacy reference='absolute' spelling is accepted only on roots.
        role='control' distinguishes applied actuator motion from disturbances.
        live=True reads the current held provider at each freeze and is never
        captured by compute_time_series. Providers must not advance plant state.
        """
        if not isinstance(name, str) or not name or name in self._sources:
            raise ValueError('Use a new nonempty source name')
        binding = self._make_source_binding(name, source, targets=targets,
                                            component=component, reference=reference,
                                            role=role, live=live)
        self._sources[name] = binding
        self._revision += 1
        return binding

    def _make_source_binding(self, name, source, *, targets, component,
                             reference, role, live):
        if not isinstance(name, str) or not name:
            raise ValueError('Use a new nonempty source name')
        if not callable(getattr(source, 'evaluate', None)):
            raise TypeError(
                'A source must implement evaluate(time_s=..., positions_m=...)'
            )
        frame = getattr(source, 'frame', 'body_local')
        if frame not in ('body_local', 'world', 'body_local_rigid'):
            raise ValueError('Unknown source coordinate frame')
        if reference not in ('relative', 'absolute'):
            raise ValueError("reference must be 'relative' or 'absolute'")
        if role not in ('disturbance', 'control'):
            raise ValueError("role must be 'disturbance' or 'control'")
        if not isinstance(live, (bool, np.bool_)):
            raise ValueError('live must be a boolean capability flag')
        if isinstance(source, LiveValue) and not live:
            raise ValueError('Bind LiveValue with live=True')
        if live and requires_time_series(source):
            raise ValueError(
                'A finite FFT source requires a prescribed time series, not live evaluation'
            )
        targets = (targets,) if isinstance(targets, str) else tuple(targets)
        if (
            not targets
            or len(set(targets)) != len(targets)
            or any(n not in self._bodies for n in targets)
        ):
            raise ValueError('Select unique existing bodies')
        if frame == 'body_local':
            component = 'y' if component is None else component
            if component not in ('x', 'y', 's', 'pitch', 'yaw', 'roll'):
                raise ValueError('Use x/y/s or pitch/yaw/roll component')
            if getattr(source, 'unit', 'm') != (
                'rad' if component in ('pitch', 'yaw', 'roll') else 'm'
            ):
                raise ValueError('Source unit must match translation [m] or angle [rad]')
        elif component is not None:
            raise ValueError('component is only for scalar body-local sources')
        if frame == 'world' and getattr(source, 'unit', 'm') != 'm':
            raise ValueError('World source must provide displacement in metres [m]')
        if (
            getattr(source, 'target_names', ())
            and tuple(source.target_names) != targets
        ):
            raise ValueError(
                'Rigid motion target names/order must match binding targets'
            )
        for target in targets:
            parent = self._bodies[target].parent
            if parent is not None and reference == 'absolute':
                raise ValueError(
                    f'{target}: a mounted body inherits parent motion. '
                    'Convert a supplied total record with RigidMotion.relative_to() '
                    'using the carried motion at the same port'
                )
            while parent is not None:
                if parent in targets:
                    raise ValueError(
                        'One source cannot drive both a body and its ancestor'
                    )
                parent = self._bodies[parent].parent
            if (
                frame == 'world'
                and self._bodies[target].parent is not None
            ):
                raise ValueError(
                    'World-field shortcut drives roots. Resolve a relative response at the mounted port'
                )
        from .sources import ATLGroundMotion, CrossSpectralDensity, validate_source_bindings

        if isinstance(source, (CrossSpectralDensity, ATLGroundMotion)):
            source._check_receivers(len(targets))

        validate_source_bindings(source, (b for key, b in self.sources.items() if key != name))
        transverse_indices = tuple(
            index for index, target in enumerate(targets)
            if self._bodies[target]._transverse_only
        )
        if transverse_indices and frame == 'body_local' and component not in ('x', 'y'):
            raise ValueError(
                'A relative solenoid axis accepts only transverse x/y source components'
            )
        return SourceBinding(
            name, source, targets, component, 'relative', role, bool(live),
            transverse_indices,
        )

    def _check_source_edit(self):
        for view in self._line_views.values():
            if view._vibrations_enabled or view._controls_enabled:
                raise ValueError('Freeze automatic mechanics updates before editing sources')
            if view._applied_source_recorder is not None:
                raise ValueError('Stop applied-source recording before editing sources')

    def _invalidate_source_edit(self, name):
        self._revision += 1
        for view in self._line_views.values():
            view._runtime = None
            view._time_series = None
            view._last_applied_time_series = None
            view._last_control_values.pop(name, None)
            view._last_applied_controls = view._last_applied_controls - {name}
            for attribute in ('_tracking_source_mask', '_last_applied_source_mask'):
                mask = getattr(view, attribute)
                setattr(view, attribute, tuple(key for key in mask if key in self._sources))

    def replace_source(self, name, source, *, targets=None, component=None,
                       role=None, live=None):
        """Replace a named source; retain its binding options unless supplied.

        Stop automatic updates first. The installed pose remains held until
        an explicit apply or restore. Existing prepared records become stale.
        """
        old = self._sources[name]
        self._check_source_edit()
        if component is None and getattr(source, 'frame', 'body_local') == 'body_local':
            component = old.component
        binding = self._make_source_binding(
            name, source, targets=old.targets if targets is None else targets,
            component=component,
            reference=old.reference, role=old.role if role is None else role,
            live=old.live if live is None else live,
        )
        self._sources[name] = binding
        self._invalidate_source_edit(name)
        return binding

    def remove_source(self, name):
        """Remove one binding, holding the current installed pose until apply."""
        self._check_source_edit()
        binding = self._sources.pop(name)
        self._disabled = tuple(key for key in self._disabled if key != name)
        self._invalidate_source_edit(name)
        return binding

    def _evaluate_source(self, binding, time_s, *, positions=None, provider=None,
                         time_s_error=0., compact_scalar=False):
        if positions is None:
            positions = self._receivers(binding)
        source = binding.source if provider is None else provider
        from .motion import ModalMotion
        from .sources import (
            ATLGroundMotion, Harmonic, RayleighWaveField, Spectrum, TimeSeries,
            _RayleighWaveReceivers,
        )
        from .rayleigh import RayleighSpatialPlan

        kwargs = (dict(time_s_error=time_s_error)
                  if type(source) in (ATLGroundMotion, Harmonic, ModalMotion, Spectrum,
                                      TimeSeries, RayleighWaveField,
                                      _RayleighWaveReceivers, RayleighSpatialPlan) else {})
        values = np.asarray(source.evaluate(time_s=time_s, positions_m=positions, **kwargs))
        if np.iscomplexobj(values) or not np.all(np.isfinite(values)):
            raise ValueError(
                f'{binding.name}: source must return finite real displacement'
            )
        frame = getattr(binding.source, 'frame', 'body_local')
        if frame == 'body_local_rigid':
            if values.shape != (len(time_s), len(positions), 6):
                raise ValueError('Rigid source must return shape (times, targets, 6)')
            binding._check_transverse(values)
            # Providers may reuse their own buffer for the next binding.
            return np.array(values, copy=True)
        if frame == 'world':
            if values.shape != (len(time_s), len(positions), 3):
                raise ValueError('World source must return shape (times, receivers, 3)')
            return self._world_plan(binding.targets).apply(values)
        if values.shape == (len(time_s),):
            values = np.broadcast_to(values[:, None], (len(time_s), len(positions)))
        if values.shape != (len(time_s), len(positions)):
            raise ValueError(
                'Scalar local source must return shape (times, targets) or (times,)'
            )
        component = _LOCAL_COMPONENTS.index(binding.component)
        if compact_scalar:
            # Own the provider's samples now. It may reuse its buffer on the
            # next binding, and a broadcast view must not alias provider state.
            return _ScalarMotionSamples(frozen_array(values), component)
        output = np.zeros((len(time_s), len(binding.targets), 6))
        output[..., component] = values
        return output

    def _sinusoids(self, binding, selected):
        """Exact sinusoids of an analytic binding on its selected targets, or None.

        Returns frequencies [Hz] (M,), delays [s] (bodies,) and coefficients
        (M, bodies, 6) with coordinate(t) = Im sum_m c_m exp(2 pi i f_m (t - delay)):
        the source's own lines through the same linear map as evaluation.
        """
        from .sources import ATLGroundMotion, CrossSpectralDensity, PlaneWave, PointSource, sinusoid_terms

        source, targets = binding.source, [binding.targets[i] for i in selected]
        frame = getattr(source, 'frame', 'body_local')
        delays = np.zeros(len(targets))
        if frame != 'world':
            # Joint body spectra use the full binding basis, not spatial coordinates.
            joint = type(source) is CrossSpectralDensity
            receivers = binding.targets if joint else targets
            if type(source) is ATLGroundMotion:
                # Relative clock; the zero-frequency term anchors at time_ref_s.
                delays[:] = source.time_ref_s
                terms = source._terms(np.asarray(source.s_m)[selected])
            else:
                terms = sinusoid_terms(source, [self._bodies[name]._nominal[:3, 3] for name in receivers])
            if terms is None:
                return None
            frequencies, coefficients = terms
            if joint:
                coefficients = coefficients[:, selected]
            if frame != 'body_local_rigid':
                scalar = coefficients
                coefficients = np.zeros(scalar.shape + (6,), complex)
                coefficients[..., ('x', 'y', 's', 'pitch', 'yaw', 'roll').index(binding.component)] = scalar
            binding._check_transverse(coefficients, selected=selected)
            return frequencies, delays, coefficients
        plan = self._world_plan(binding.targets)
        propagated = type(source) in (PlaneWave, PointSource)
        if propagated:
            port = source.position_m if type(source) is PointSource else source.origin_m
            terms = sinusoid_terms(source.waveform, np.array([port]))
            if terms is None:
                return None
            frequencies, lines = terms[0], terms[1][:, 0]
            gains = source._gains(plan.receivers)
        coefficients = None
        # Bodies in chunks bound the transient receiver terms.
        for chunk in np.array_split(np.arange(len(selected)), -(-len(selected) // 256)):
            receivers = np.unique(np.concatenate([plan.indices[selected[j]] for j in chunk]))
            if not propagated:
                terms = sinusoid_terms(source, plan.receivers[receivers])
                if terms is None:
                    return None
                frequencies, field = terms
            for j in chunk:
                operator = plan.operators[selected[j]]
                index = plan.indices[selected[j]]
                if propagated:
                    datum = self._bodies[targets[j]]._nominal[:3, 3]
                    delays[j] = source._delays(datum[None])[0]
                    offsets = source._relative_delays(plan.receivers[index], datum)
                    signal = (lines[:, None] * gains[index]
                              * np.exp(-2j*np.pi*np.outer(frequencies, offsets)))
                    local = signal[..., None] * np.asarray(source.polarization)
                else:
                    local = field[:, np.searchsorted(receivers, index)]
                if coefficients is None:
                    coefficients = np.zeros((len(frequencies), len(targets), 6), complex)
                coefficients[:, j] = np.einsum('irj,mrj->mi', operator.matrix, local)
        return frequencies, delays, coefficients

    def compute_support_motion(self, ground, *, targets=None, time_s):
        """Inspect the rigid response of root bodies to a ground field.

        Returns what a ground source bound to these bodies applies, as a
        RigidMotion, and the fit residual: per time and body, the RMS of the
        support displacement the rigid body cannot follow [m]. Targets default
        to all roots. Binds nothing.

        Each support samples the floor at its point and across its contact
        width, so even a single support tilts with the floor. Every target
        needs supports. The fit is linear in the displacement
        and models no contact forces, clamping, lift-off or elasticity.
        """
        from .motion import sample_field

        if targets is None:
            targets = tuple(name for name, body in self.bodies.items() if body.parent is None)
        targets = (targets,) if isinstance(targets, str) else tuple(targets)
        if (not targets or len(set(targets)) != len(targets)
                or any(name not in self.bodies for name in targets)):
            raise ValueError('Select unique existing bodies')
        if any(self.bodies[name].parent is not None for name in targets):
            raise ValueError('Ground-driven supports must be root bodies')
        plan = self._world_plan(targets)
        field = sample_field(ground, time_s=time_s, positions_m=plan.receivers)
        coordinates = plan.apply(field.values)
        return (RigidMotion(field.time_s, coordinates, targets),
                plan.residual(field.values, coordinates))

    def set_supports(self, bodies, supports):
        """Give each selected body its own copy of one support layout.

        supports takes the same columns as at creation (body frame, for
        several bodies), or None to remove them. Previously computed motion
        records are not updated.
        """
        names = (bodies,) if isinstance(bodies, (str, RigidBody)) else tuple(bodies)
        if any(isinstance(body, RigidBody) and
               self._bodies.get(body.name) is not body for body in names):
            raise ValueError('Body must belong to this environment')
        names = tuple(body.name if isinstance(body, RigidBody) else body for body in names)
        if not names or len(set(names)) != len(names) or any(
                name not in self._bodies for name in names):
            raise ValueError('Select unique existing bodies')
        parsed = None if supports is None else _support_input(supports)
        if parsed is not None and parsed[0] == 'world' and len(names) > 1:
            raise ValueError('Survey-frame supports describe one body; use x, y, s for several')
        self._check_source_edit()
        layouts = {name: _local_supports(parsed, self._bodies[name]._nominal) for name in names}
        for name, layout in layouts.items():
            object.__setattr__(self._bodies[name], '_supports', layout)
            object.__setattr__(self._bodies[name], '_support_names',
                               None if parsed is None else parsed[-1])
        self._revision += 1
        for view in self._line_views.values():
            view._runtime = None

    def enable(self, source=True):
        """Enable sources by name or regular expression, a list of them, or True.

        Selectors follow Optimize.enable: strings are full-match regular
        expressions, True selects all sources and False disables all.
        """
        self._set_enabled(source, True)

    def disable(self, source=True):
        """Disable sources by name or regular expression, a list of them, or True.

        A disabled source stays bound, listed in get_source_table() and
        included in computed time series; it contributes nothing until enabled
        again. The disabled_sources argument of individual calls disables
        further sources temporarily. False enables all sources.
        """
        self._set_enabled(source, False)

    def _set_enabled(self, selector, enabled):
        import re

        if selector is True or selector is False:
            names = set(self._sources)
            enabled = enabled if selector else not enabled
        else:
            patterns = (selector,) if isinstance(selector, str) else selector
            if not isinstance(patterns, (list, tuple)) or not all(
                    isinstance(pattern, str) for pattern in patterns):
                raise ValueError('Select sources by name or regular expression, a list of them, or True')
            names = {name for pattern in patterns for name in self._sources
                     if re.fullmatch(pattern, name)}
        self._check_source_edit()
        disabled = set(self._disabled) - names if enabled else set(self._disabled) | names
        disabled = tuple(name for name in self._sources if name in disabled)
        if disabled != self._disabled:
            # Selection is not a model change: records and support operators stay valid.
            self._disabled = disabled

    def _world_plan(self, targets):
        """Shared receivers and support operators of root bodies, cached per revision."""
        from .motion import SupportOperator, WorldPlan

        revision, plans = self._support_plans
        if revision != self._revision:
            plans = {}
            self._support_plans = (self._revision, plans)
        if targets not in plans:
            bodies = [self._bodies[name] for name in targets]
            for body in bodies:
                if body._supports is None:
                    raise ValueError(
                        f'{body.name}: a body driven by a world field needs supports '
                        'with a contact_width')
            plans[targets] = WorldPlan.from_operators([
                SupportOperator.from_body(body._nominal, body._supports) for body in bodies])
        return plans[targets]

    def _record_body_frames(self):
        """Share immutable nominal-frame snapshots between records of one revision."""
        revision, frames = self._record_frames
        if revision != self._revision:
            frames = MappingProxyType({name: frozen_array(body._nominal)
                                       for name, body in self.bodies.items()})
            self._record_frames = (self._revision, frames)
        return frames

    def _receivers(self, binding):
        """World sampling positions of a binding: support patches for world fields."""
        if getattr(binding.source, 'frame', 'body_local') == 'world':
            return self._world_plan(binding.targets).receivers
        return np.array([self._bodies[name]._nominal[:3, 3] for name in binding.targets])

    def compute_time_series(self, *, time_s, disabled_sources=(), interpolation='auto',
                            _sampled_scalars=None):
        """Compute reusable prescribed motion at explicit times [s], on the host.

        Live bindings are omitted, never frozen into a historical record.
        Inspect omitted_live_sources; their held values are read at each freeze.
        Analytic/measured models accept nonuniform increasing times; PSD models
        require a uniform grid. The record lives on the host, never as a GPU
        history cache.
        Pass the same source mask to subsequent pose and tracking operations.

        Auto replay evaluates built-in sources at the requested physical time,
        retaining any prepared FFT realization and the original measured knots.
        Custom prescribed providers are sampled once and replayed linearly.
        Explicit linear or previous replay uses the supplied time grid for all
        sources. These are offline resampling choices, separate from tracking
        freeze cadence.
        """
        from .sources import prepare_source_replay

        if interpolation not in ('auto', 'linear', 'previous'):
            raise ValueError('Use auto, linear or previous record interpolation')
        times = checked_times(time_s)
        # A record is a realization: globally disabled sources are included.
        mask = self._source_names(disabled_sources)
        prescribed = {
            name: binding for name, binding in self.sources.items()
            if not binding.live and name not in mask
        }
        # A simulator can bring externally sampled scalar data, for example
        # a disturbance whose random streams are keyed by receiver names.
        supplied = {}
        for name, samples in (_sampled_scalars or {}).items():
            binding = prescribed.get(name)
            if binding is None or binding.component is None:
                raise ValueError(f'{name}: select an included prescribed scalar binding')
            data = frozen_array(samples)
            if data.shape != (len(times), len(binding.targets)):
                raise ValueError(f'{name}: scalar samples must have shape (times, targets)')
            supplied[name] = _ScalarMotionSamples(data, _LOCAL_COMPONENTS.index(binding.component))
        values, providers = {}, {}
        for name, binding in prescribed.items():
            if name in supplied:
                values[name] = supplied[name]
                continue
            positions = self._receivers(binding)
            provider = (prepare_source_replay(binding.source, times, positions)
                        if interpolation == 'auto' else None)
            if provider is not None:
                providers[name] = provider
            values[name] = self._evaluate_source(
                binding, times, positions=positions, provider=provider, compact_scalar=True,
            )
        return MechanicalTimeSeries(
            self, times, values, _providers=providers,
            interpolation='previous' if interpolation == 'previous' else 'linear',
        )

    def _body_closure(self, bodies=None):
        requested = (
            tuple(self.bodies)
            if bodies is None
            else ((bodies,) if isinstance(bodies, str) else tuple(bodies))
        )
        if len(set(requested)) != len(requested) or not set(requested).issubset(
            self.bodies
        ):
            raise ValueError('Select unique existing mechanics bodies')
        needed = set(requested)
        for name in requested:
            parent = self.bodies[name].parent
            while parent is not None:
                needed.add(parent)
                parent = self.bodies[parent].parent
        return needed

    def _source_names(self, names):
        names = (names,) if isinstance(names, str) else tuple(names)
        for name in names:
            if not isinstance(name, str) or name not in self.sources:
                raise ValueError(f'Unknown disabled source {name!r}')
        return tuple(dict.fromkeys(names))

    def _source_mask(self, names):
        if isinstance(names, _CapturedSourceMask):
            return names
        names = () if names is None else self._source_names(names)
        return tuple(dict.fromkeys((*names, *self._disabled)))

    def _sample_live_values(self, time_s, *, bodies=None, disabled_sources=(), time_s_error=0.):
        if not np.isscalar(time_s) or np.iscomplexobj(time_s) or not np.isfinite(time_s):
            raise ValueError('time_s must be a finite scalar in seconds')
        needed = self._body_closure(bodies)
        return {
            name: self._evaluate_source(binding, np.array([time_s]), time_s_error=time_s_error)[0]
            for name, binding in self.sources.items()
            if binding.live
            and name not in disabled_sources
            and needed.intersection(binding.targets)
        }

    def relative_motion_from_poses(self, *, time_s, targets, total_poses,
                                   time_series=None, disabled_sources=()):
        """Convert total world poses at named body origins into mount motion.

        total_poses has shape (times, targets, 4, 4) and includes static
        placement. Parent motion is evaluated at the matching physical times
        with the supplied record and mask. Bind the returned motion to the
        same targets. Subsequent changes to parent motion propagate normally.
        World input translations have binary64 precision.
        """
        from .motion import angles_from_matrix, checked_frames

        times = checked_times(time_s)
        names = (targets,) if isinstance(targets, str) else tuple(targets)
        self._body_closure(names)
        bodies = [self[name] for name in names]
        parents = tuple(dict.fromkeys(body.parent for body in bodies if body.parent is not None))
        mask = self._source_mask(disabled_sources)
        needed = self._body_closure(parents)
        if any(binding.live and binding.name not in mask and needed.intersection(binding.targets)
               for binding in self.sources.values()):
            raise ValueError('Converting a pose history requires prescribed parent motion')
        matrices = np.asarray(total_poses)
        if not names or matrices.shape != (len(times), len(names), 4, 4):
            raise ValueError('Supply total poses with shape (times, targets, 4, 4)')
        matrices = checked_frames(matrices.reshape(-1, 4, 4)).reshape(matrices.shape)
        local_static = [static_local(_reference_values(body), body.installation.values())
                        for body in bodies]
        values = np.empty((len(times), len(names), 6))
        for row, time in enumerate(times):
            dynamic = self._get_body_deformations(
                time_s=time, time_series=time_series, disabled_sources=mask, bodies=parents,
            )
            for column, (body, local) in enumerate(zip(bodies, local_static)):
                parent = body.parent
                carried = local if parent is None else compose(
                    inherit(dynamic[parent], self[parent]._nominal, body._nominal), local,
                )
                basis, origin = body._nominal[:3, :3], body._nominal[:3, 3]
                position = origin + basis @ carried[0]
                carried_axes = basis @ (np.eye(3) + carried[1])
                local_axes = np.eye(3) + local[1]
                convert = local_axes @ carried_axes.T
                target = matrices[row, column]
                values[row, column, :3] = convert @ (target[:3, 3] - position)
                values[row, column, 3:] = angles_from_matrix(convert @ target[:3, :3] @ local_axes.T)
        return RigidMotion(times, values, names)

    def get_body_poses(
        self,
        *,
        time_s=0.0,
        time_series=None,
        disabled_sources=(),
        include_installation=True,
        bodies=None,
        _source_values=None,
        _time_s_error=0.,
    ):
        """Inspect independent xt.Frame world poses, without changing the line.

        World display coordinates have ordinary float64 resolution. Tracking
        lowering retains local displacement/rotation increments independently;
        a tiny dynamic displacement is never recovered from world subtraction.
        """
        return _BodyPoses(
            self,
            self._get_body_deformations(
                time_s=time_s,
                time_series=time_series,
                disabled_sources=disabled_sources,
                include_installation=include_installation,
                bodies=bodies,
                _source_values=_source_values,
                _time_s_error=_time_s_error,
            ),
        )

    def _get_body_deformations(
        self,
        *,
        time_s=0.0,
        time_series=None,
        disabled_sources=(),
        include_installation=True,
        bodies=None,
        _source_values=None,
        _time_s_error=0.,
    ):
        """Finite affine increments about each body's nominal local frame."""
        if not np.isscalar(time_s) or np.iscomplexobj(time_s) or not np.isfinite(time_s):
            raise ValueError('time_s must be a finite scalar in seconds')
        disabled_sources = self._source_mask(disabled_sources)
        if time_series is not None:
            time_series._check(self)
        requested = (
            tuple(self.bodies)
            if bodies is None
            else ((bodies,) if isinstance(bodies, str) else tuple(bodies))
        )
        needed = self._body_closure(requested)
        selected = {name: body for name, body in self.bodies.items() if name in needed}
        shifts = {name: np.zeros(3) for name in selected}
        rotations = {name: np.zeros((3, 3)) for name in selected}
        for name, binding in self.sources.items():
            if name in disabled_sources:
                continue
            indices = [
                index
                for index, target in enumerate(binding.targets)
                if target in needed
            ]
            if not indices:
                continue
            targets = [binding.targets[index] for index in indices]
            if _source_values is not None and name in _source_values:
                full_values = np.asarray(_source_values[name])
                if (
                    full_values.shape != (len(binding.targets), 6)
                    or np.iscomplexobj(full_values)
                    or not np.all(np.isfinite(full_values))
                ):
                    raise ValueError(
                        'Held source values must be finite real target-by-six coordinates'
                    )
                values = full_values[indices]
            elif time_series is None or binding.live or name not in time_series.values:
                if requires_time_series(binding.source):
                    raise ValueError(
                        'Call compute_time_series and supply the prescribed source record'
                    )
                if type(binding.source) is RigidMotion:
                    source = binding.source
                    values = sample_at(source.time_s, source.values, time_s,
                                       selection=indices, time_s_error=_time_s_error)
                else:
                    # Arbitrary stochastic sources may depend on the complete
                    # receiver set. Evaluate jointly, then select, preserving
                    # their seed/correlation contract.
                    values = self._evaluate_source(
                        binding, np.array([time_s]), time_s_error=_time_s_error,
                    )[0, indices]
            else:
                values = time_series._sample(binding, time_s, selection=indices,
                                             time_s_error=_time_s_error)
            for target, value in zip(targets, values):
                _check_transverse_values(self[target], value)
                shifts[target] += value[:3]
                if np.any(value[3:]):
                    rotations[target] = compose_rotation(
                        rotation_increment(*value[3:]), rotations[target]
                    )
        world, local_deformations = {}, {}
        for name, body in selected.items():
            local = _reference_values(body)
            install = (
                body.installation.values() if include_installation else np.zeros(6)
            )
            _check_transverse_values(body, install)
            delta = static_local(local, install)
            delta = (
                delta[0] + shifts[name],
                compose_rotation(rotations[name], delta[1]),
            )
            if body._transverse_only:
                local_deformations[name] = delta
            if body.parent is None:
                world[name] = delta
            else:
                parent = self.bodies[body.parent]
                world[name] = compose(
                    inherit(world[parent.name], parent._nominal, body._nominal), delta
                )
        return _BodyDeformations(
            {name: world[name] for name in requested},
            {name: local_deformations[name] for name in requested
             if name in local_deformations},
        )

    def _point_source_values(self, binding, time_s, time_series, held_values):
        """Resolve one full binding without resampling an already held input."""
        if binding.name in held_values:
            return held_values[binding.name]
        if time_series is not None and not binding.live and binding.name in time_series.values:
            return time_series._sample(binding, time_s)
        source = binding.source
        if requires_time_series(source):
            raise ValueError('Call compute_time_series and supply the prescribed source record')
        if type(source) is RigidMotion:
            return sample_at(source.time_s, source.values, time_s)
        return self._evaluate_source(binding, np.array([time_s]))[0]

    def survey(
        self,
        *,
        time_s=0.0,
        time_series=None,
        bodies=None,
        _source_values=None,
        disabled_sources=(),
    ):
        """Read nominal, static and total world poses without writing elements."""
        from .plotting import motion_survey

        return motion_survey(
            self,
            time_s=time_s,
            time_series=time_series,
            bodies=bodies,
            _source_values=_source_values,
            disabled_sources=disabled_sources,
        )

    def plot(
        self,
        *,
        time_s=0.0,
        time_series=None,
        bodies=None,
        line=None,
        displacement_scale=1.0,
        rotation_scale=1.0,
        view='line',
        baseline='reference',
        disabled_sources=(),
    ):
        """Plot magnified rigid geometry; gains affect display only."""
        from .plotting import plot_motion

        return plot_motion(
            self,
            time_s=time_s,
            time_series=time_series,
            bodies=bodies,
            line=line,
            displacement_scale=displacement_scale,
            rotation_scale=rotation_scale,
            view=view,
            baseline=baseline,
            disabled_sources=disabled_sources,
        )

    def animate(
        self,
        *,
        time_s,
        time_series=None,
        bodies=None,
        line=None,
        displacement_scale=1.0,
        rotation_scale=1.0,
        interval_ms=80,
        view='line',
        baseline='reference',
        disabled_sources=(),
    ):
        """Animate selected poses with bounded history; retain the returned animation."""
        from .plotting import animate_motion

        return animate_motion(
            self,
            time_s=time_s,
            time_series=time_series,
            bodies=bodies,
            line=line,
            displacement_scale=displacement_scale,
            rotation_scale=rotation_scale,
            interval_ms=interval_ms,
            view=view,
            baseline=baseline,
            disabled_sources=disabled_sources,
        )

    def apply(self, *, time_s=0.0, time_series=None, disabled_sources=(), backend='reference'):
        """Apply one physical time to ALL attached lines in this environment.

        backend='auto' or 'compiled' can reuse prepared point lowering.
        Does not start a clock,
        register a track callback, or update sources once per particle/turn.
        Unsupported bindings/conflicting edits are rejected before any writes.
        """
        disabled_sources = self._source_mask(disabled_sources)
        if backend not in ('auto', 'compiled', 'reference'):
            raise ValueError('Use auto, compiled or reference backend')
        self._check_aliases()
        views = [view for view in self._line_views.values()
                 if view._has_attachments or view._pipes is not None]
        prepared = ([view._prepared_point(backend, view._check_prepared_geometry())
                     for view in views] if backend != 'reference' else [])
        for view in views:
            if view._applied_source_recorder is not None:
                view._applied_source_recorder.check_case()
        consumed = (
            set().union(*(view._consumed_bodies() for view in views))
            if views
            else set()
        )
        live_values = self._sample_live_values(
            time_s, bodies=consumed, disabled_sources=disabled_sources
        )
        if prepared and all(item is not None for item in prepared):
            if time_series is not None:
                time_series._check(self)
            needed = self._body_closure(consumed)
            values = dict(live_values)
            # Evaluate any jointly bound source exactly once across all views.
            for name, binding in self.sources.items():
                if name not in disabled_sources and needed.intersection(binding.targets):
                    values[name] = self._point_source_values(binding, time_s, time_series, values)
            for item in prepared:
                item.stage_point(time_s, time_series, disabled_sources, values, deformations=False)
            recorders = [view._applied_source_recorder for view in views]
            try:
                for view in views:
                    view._preflight_applied(time_s, live_values, disabled_sources=disabled_sources,
                                            time_series=time_series)
                for view, item in zip(views, prepared):
                    item.commit_point()
                    view._remember_applied(time_s, live_values, disabled_sources=disabled_sources,
                                           time_series=time_series)
            except BaseException:
                for recorder in recorders:
                    if recorder is not None:
                        recorder.cancel_preflight()
                raise
            return
        poses = self.get_body_poses(
            time_s=time_s,
            time_series=time_series,
            disabled_sources=disabled_sources,
            bodies=consumed,
            _source_values=live_values,
        )
        updates = []
        for view in views:
            updates.extend(view._updates(poses))
        for view in views:
            view._preflight_applied(
                time_s,
                live_values,
                disabled_sources=disabled_sources,
                time_series=time_series,
            )
        for attachment, element, values in updates:
            for field, value in zip(_attachment_fields(attachment), values):
                setattr(element, field, value)
            attachment['last_written'] = values.copy()
        for view in views:
            view._remember_applied(
                time_s,
                live_values,
                disabled_sources=disabled_sources,
                time_series=time_series,
            )

    def restore(self):
        """Remove the applied mechanics, restoring captured numeric local errors."""
        self._check_aliases()
        updates = []
        for view in self._line_views.values():
            view._check()
            for attachment in view._numeric_attachments():
                element = view.line.element_dict[attachment['element']]
                updates.append((attachment, element, attachment['baseline']))
        for attachment, element, values in updates:
            for field, value in zip(_attachment_fields(attachment), values):
                setattr(element, field, value)
            attachment['last_written'] = values.copy()
        for view in self._line_views.values():
            if view._applied_source_recorder is not None:
                view._applied_source_recorder.stop()
            view._last_applied_time_s = None
            view._last_applied_passage_speed = None
            view._last_applied_source_mask = ()
            view._last_applied_time_series = None
            view._last_applied_controls = frozenset()
            view._last_control_values.clear()

    def _check_aliases(self):
        # Only attached objects consume numeric placements. Still scan every
        # physical line: an alias can be introduced under a different name or
        # on an otherwise unattached line after these bindings were prepared.
        needed = []
        for view in self._line_views.values():
            elements = view.line.element_dict
            needed.extend((a['element'], elements[a['element']])
                          for a in view._numeric_attachments()
                          if 'projection' not in a)
        if not needed:
            return
        counts = self._alias_counts(element for _, element in needed)
        for name, element in needed:
            if counts.get(id(element)) != 1:
                raise ValueError(
                    f'{name}: shared/repeated element objects require an occurrence-buffer lowering'
                )

    def _alias_counts(self, targets):
        """Count active occurrences that consume the target's numeric fields.

        A native slice can share parent storage without the parent's name
        appearing in any active sequence. Replicas can resolve through other
        replicas to either the target or one of its native slices.
        """
        targets = {id(element): element for element in targets}
        counts = dict.fromkeys(targets, 0)
        by_buffer = {}
        for identity, element in targets.items():
            storage = _storage_identity(element)
            if storage is not None:
                buffer_id, offset = storage
                offsets = by_buffer.setdefault(buffer_id, {})
                if offset in offsets:
                    raise ValueError(
                        'Numeric mechanics cannot own shared/repeated element storage'
                    )
                offsets[offset] = identity

        def match(element):
            identity = id(element)
            if identity in targets:
                return identity
            xobject = getattr(element, '_xobject', None)
            if xobject is not None:
                offsets = by_buffer.get(id(xobject._buffer))
                if offsets is not None:
                    return offsets.get(xobject._offset)
            return None

        for line in self.env._lines_weakrefs:
            # Collective survey/Twiss creates shallow noncollective views in
            # distinct environments sharing this weak set. They are execution
            # views of the same occurrences, not additional physical lines.
            if line.env is not self.env:
                continue
            elements = line.element_dict
            for name in line.element_names:
                element = elements[name]
                if isinstance(element, Replica):
                    # An invalid replica on another, unbound line has no
                    # resolvable target to which our numeric writes could alias.
                    try:
                        element = element.resolve(elements)
                    except (KeyError, RecursionError):
                        continue
                if isinstance(element, _SliceBase):
                    # Before building a tracker the storage pointer may be
                    # unset. Also check an existing cached parent in case the
                    # named target was subsequently changed.
                    matched = {
                        match(element),
                        match(elements.get(getattr(element, 'parent_name', None))),
                        match(element._parent),
                    }
                    matched.discard(None)
                    for identity in matched:
                        counts[identity] += 1
                else:
                    identity = match(element)
                    if identity is not None:
                        counts[identity] += 1
        return counts

    def clear(self):
        """Restore original local alignments and remove all mechanics data.

        Sources, body definitions, attachments and automatic vibration updates
        are removed. Deliberate element design geometry (including rot_s_rad)
        is never restored from an old copy or overwritten. Conflicting edits to
        effective alignment fields are rejected before any removal.
        """
        views = list(self._line_views.values())
        updates = [item for view in views for item in view._removal_updates()]
        for view in views:
            if view._has_attachments and view.line.aperture.is_built:
                view.line.aperture.discard_model()
        for attachment, element, values in updates:
            for field, value in zip(_attachment_fields(attachment), values):
                setattr(element, field, value)
        for view in views:
            view._clear_bindings()
        self._sources.clear()
        self._bodies.clear()
        self._disabled = ()
        self._support_plans = (None, {})
        self._revision += 1
        return self

    def get_table(self, *, time_s=None, time_series=None, disabled_sources=()):
        """Body inputs, or composed world poses at an explicit physical time.

        No argument returns configuration without evaluating sources. Supply
        time_s for a read-only pose table, equivalent to survey. Rows retain
        normal Xsuite selection and can query a selected body's time history.
        """
        disabled_sources = self._source_mask(disabled_sources)
        if time_s is not None:
            return self.survey(time_s=time_s, time_series=time_series,
                               disabled_sources=disabled_sources)
        if time_series is not None:
            raise ValueError('Supply time_s when requesting a pose table')
        from .tables import mechanics_table

        bodies = list(self.bodies.values())
        data = dict(
            name=np.array([b.name for b in bodies]),
            kind=np.array([b.kind for b in bodies]),
            parent=np.array([b.parent or '' for b in bodies]),
        )
        reference_values = [_reference_values(body) for body in bodies]
        installation_values = [body.installation.values() for body in bodies]
        for index, field in enumerate(COORDINATES):
            data[field] = np.array(
                [values[index] for values in reference_values], dtype=float
            )
            data['installation_' + field] = np.array(
                [values[index] for values in installation_values], dtype=float
            )
        return mechanics_table(data, owner=self, disabled_sources=disabled_sources)

    def get_connection_table(self, body=None):
        """How bodies rest on one another, derived from parents and supports.

        Each body only describes how it rests on the body below it (its
        parent, or the ground for a root); nothing is assigned upward. With
        body given, list that body's own supports and every support of the
        bodies resting on it. Coordinates are body-local (x, y, s), in the
        supporting body's frame (to_x, to_y, to_s; NaN on the ground) and in
        the survey frame (X, Y, Z) [m], with unit normals and contact_width [m].
        A body without supports is listed at its datum (explicit=False).
        """
        from .tables import connection_table

        if body is not None:
            if isinstance(body, RigidBody) and self._bodies.get(body.name) is not body:
                raise ValueError('Body must belong to this environment')
            body = body.name if isinstance(body, RigidBody) else body
            if body not in self._bodies:
                raise ValueError(f'Unknown body {body!r}')
        return connection_table(self, body)

    def get_source_table(self):
        """Inspect bindings without sampling or copying source waveform arrays."""
        bindings = list(self.sources.values())
        data = dict(
            name=np.array([b.name for b in bindings]),
            model=np.array([type(b.source).__name__ for b in bindings]),
            frame=np.array(
                [getattr(b.source, 'frame', 'body_local') for b in bindings]
            ),
            component=np.array(
                [
                    b.component
                    if getattr(b.source, 'frame', 'body_local') == 'body_local'
                    else 'XYZ'
                    if b.source.frame == 'world'
                    else 'x, y, s, pitch, yaw, roll'
                    for b in bindings
                ]
            ),
            unit=np.array(
                [
                    'm, rad' if getattr(b.source, 'frame', 'body_local') == 'body_local_rigid'
                    else getattr(b.source, 'unit', 'm')
                    for b in bindings
                ]
            ),
            reference=np.array([b.reference for b in bindings]),
            role=np.array([b.role for b in bindings]),
            live=np.array([b.live for b in bindings], dtype=bool),
            enabled=np.array([b.name not in self._disabled for b in bindings], dtype=bool),
            capability=np.array(['live' if b.live else 'prescribed' for b in bindings]),
            target_names=np.array([', '.join(b.targets) for b in bindings]),
            n_targets=np.array([len(b.targets) for b in bindings], dtype=int),
        )
        # Explicit object vectors preserve tuples/models as one cell per binding.
        for column, values in (
            ('targets', [b.targets for b in bindings]),
            ('seed', [getattr(b.source, 'seed', None) for b in bindings]),
            ('source', [b.source for b in bindings]),
        ):
            data[column] = np.empty(len(values), dtype=object)
            for index, value in enumerate(values):
                data[column][index] = value
        return Table(data)

    def to_dict(self):
        """Save definitions/bindings, including explicitly supplied RigidMotion.

        Computed manager records, automatic enable flags and causal filter
        state are not serialized. Supplied sampled sources retain their data.
        The line remains frozen at its currently applied pose in the saved
        environment. Conflicting local edits or changed reference geometry
        must be resolved before saving, just as before application.
        """
        return self._to_dict()

    def _to_dict(self, lines=None):
        """Lines are saved by environment name, or by the keys of a given mapping."""
        from .sections import serialize_sections

        self._check_aliases()
        for view in self._line_views.values():
            if view._element_names is not None:
                # A built aperture is valid frozen snapshot data. Applying a
                # different pose still requires the normal aperture guard.
                view._check(allow_built_aperture=True)
        encoded_sources = {}
        for name, binding in self.sources.items():
            try:
                encoded_sources[name] = encode_source(binding.source)
            except TypeError as error:
                if binding.live:
                    raise TypeError(
                        f'Live source {name!r} cannot be serialized; save its controller state separately'
                    ) from error
                raise
        bodies = []
        for body in self.bodies.values():
            alignment = _reference_values(body).tolist()
            installation = body.installation.values()
            _check_transverse_values(body, installation)
            bodies.append(
                dict(
                    name=body.name,
                    kind=body.kind,
                    transverse_only=body._transverse_only,
                    parent=body.parent,
                    anchor=body._nominal.tolist(),
                    alignment=alignment,
                    installation=installation.tolist(),
                    supports=None if body._supports is None else body._supports.tolist(),
                    support_names=None if body._support_names is None else list(body._support_names),
                )
            )
        stored_lines = []
        for line, view in self._line_views.items():
            if not view._has_configuration and view._element_names is None:
                continue
            if lines is None:
                names = [name for name, ll in self.env.lines.items() if ll is line]
                if len(names) != 1:
                    raise ValueError(
                        'Register configured lines under one environment name before '
                        'serialization, or copy/save the line itself'
                    )
            else:
                names = [key for key, ll in lines.items() if ll is line]
                if not names:
                    continue
            attachments = []
            for a in view._attachments.values():
                attachments.append(
                    {
                        key: value.tolist() if isinstance(value, np.ndarray) else value
                        for key, value in a.items()
                        if key not in ('last_written', 'object_id')
                    }
                )
            stored_lines.append(
                dict(
                    line=names[0],
                    reference_frame=view._reference.matrix.tolist(),
                    reference_is_explicit=view._reference_is_explicit,
                    element_names=(None if view._element_names is None
                                   else list(view._element_names)),
                    reference_geometry_digest=(
                        None if view._line_geometry is None
                        else _reference_geometry_digest(view._line_geometry)
                    ),
                    adopted_reference={
                        name: values.tolist()
                        for name, values in view._reference_inputs.items()
                    },
                    attachments=attachments,
                    sections=serialize_sections(view),
                    solenoid_axes=[
                        dict(element=a['element'], body=a['body'],
                             baseline=a['baseline'].tolist())
                        for a in view._solenoid_axes.values()
                    ],
                    pipes=([] if view._pipes is None else [
                        dict(name=name, body=body)
                        for name, body in view._pipes.owners.items()
                    ]),
                )
            )
        return dict(
            bodies=bodies,
            sources=[
                dict(
                    name=b.name,
                    targets=list(b.targets),
                    component=b.component,
                    reference=b.reference,
                    source=encoded_sources[b.name],
                    role=b.role,
                    live=b.live,
                    enabled=b.name not in self._disabled,
                )
                for b in self.sources.values()
            ],
            lines=stored_lines,
        )

    def from_dict(self, data):
        """Load definitions into an empty or explicitly cleared manager.

        Merely accessing ``line.mechanics`` does not make a configured model.
        Existing attachments, adopted inputs or explicit survey placements must
        be cleared first. Automatic vibrations remain disabled after loading.
        The target line must match the saved reference geometry. Older snapshots
        are checked against any saved attachment reference frames.
        """
        return self._from_dict(data)

    def _from_dict(self, data, lines=None):
        """Lines are found by environment name, or in a given mapping."""
        if self._has_configuration:
            raise ValueError('Load mechanics into an empty manager')
        lines = self.env.lines if lines is None else lines
        candidate = MechanicsManager(self.env)
        aperture_lines = [lines[item['line']] for item in data['lines']
                          if item.get('pipes')]
        if aperture_lines:
            aperture_env = self.env.aperture
            was_built = aperture_env.is_built
            unbuilt = [line.aperture for line in aperture_lines if not line.aperture.is_built]
        try:
            candidate._load_definitions(data, lines)
        except Exception:
            if aperture_lines:
                if not was_built:
                    aperture_env.discard_model()
                else:
                    for aperture in unbuilt:
                        aperture.discard_model()
            raise
        self._bodies.update(candidate._bodies)
        self._sources.update(candidate._sources)
        self._disabled = candidate._disabled
        for line, loaded in candidate._line_views.items():
            view = self.for_line(line)
            view._reference = loaded._reference
            view._reference_is_explicit = loaded._reference_is_explicit
            view._reference_inputs = loaded._reference_inputs
            view._attachments = loaded._attachments
            view._sections = loaded._sections
            view._solenoid_axes = loaded._solenoid_axes
            view._element_names = loaded._element_names
            view._line_geometry = loaded._line_geometry
            view._bound_line = loaded._bound_line
            view._pipes = loaded._pipes
            if view._pipes is not None:
                view._pipes.view = view
        self._revision += 1
        return self

    def _load_definitions(self, data, lines):
        for item in data['bodies']:
            b = self._body_definition(
                item['name'],
                parent=item['parent'],
                nominal=Frame(item['anchor']),
                supports=None,
                kind=item.get('kind', 'body'),
                transverse_only=item.get('transverse_only', False),
            )
            b.shift_x, b.shift_y, b.shift_s, b.rot_x_rad, b.rot_y_rad, b.rot_s_rad = (
                item['alignment']
            )
            b.installation = RigidOffset(*item.get('installation', [0.0] * 6))
            _reference_values(b)
            _check_transverse_values(b, b.installation.values())
            stored = item.get('supports')
            if stored is not None:
                stored = np.asarray(stored, dtype=float)
                if stored.ndim != 2 or stored.shape[1] != 7 or not len(stored):
                    raise ValueError('Invalid stored support geometry')
                object.__setattr__(b, '_supports', frozen_array(stored))
                object.__setattr__(b, '_support_names',
                                   _support_names(item.get('support_names'), len(stored)))
            self._bodies[b.name] = b
            self._revision += 1
        for item in data['sources']:
            self.add_source(
                item['name'],
                decode_source(item['source']),
                targets=item['targets'],
                component=item['component'],
                reference=item.get('reference', 'relative'),
                role=item.get('role', 'disturbance'),
                live=item.get('live', False),
            )
        self._disabled = tuple(item['name'] for item in data['sources']
                               if not item.get('enabled', True))
        for item in data['lines']:
            view = self.for_line(lines[item['line']])
            view.set_reference_frame(Frame(item['reference_frame']))
            from .sections import load_sections

            load_sections(view, item.get('sections', ()))
            stored_attachments = item['attachments']
            candidates = (
                view._candidates([a['element'] for a in stored_attachments])
                if stored_attachments
                else []
            )
            by_name = {candidate['element']: candidate for candidate in candidates}
            for stored in stored_attachments:
                candidate = by_name[stored['element']]
                self[stored['body']]
                for key in (
                    'ref_start',
                    'ref_end',
                    'base_element',
                    'base_element_end',
                    'baseline',
                ):
                    if key not in stored:
                        continue
                    candidate[key] = np.array(stored[key], dtype=float)
                candidate['geometry'] = tuple(stored['geometry'])
                candidate['body'] = stored['body']
            if candidates:
                view._install_candidates(candidates)
            axes = item.get('solenoid_axes', ())
            by_body = {}
            for axis in axes:
                by_body.setdefault(axis['body'], []).append(axis['element'])
            for body, names in by_body.items():
                view.attach_solenoid_axis(body, elements=names)
            for axis in axes:
                if np.iscomplexobj(axis['baseline']):
                    raise ValueError('Stored solenoid-axis baseline must be real')
                baseline = np.array(axis['baseline'], dtype=float)
                if baseline.shape != (2,) or not np.all(np.isfinite(baseline)):
                    raise ValueError('Stored solenoid-axis baseline must contain finite x0/y0')
                view._solenoid_axes[axis['element']]['baseline'] = baseline
            view._reference_is_explicit = item.get('reference_is_explicit', True)
            view._reference_inputs = {
                name: np.array(values, dtype=float)
                for name, values in item.get('adopted_reference', {}).items()
            }
            if item.get('pipes'):
                view.attach_pipes({pipe['name']: pipe['body']
                                   for pipe in item['pipes']})
            if item['element_names'] is not None:
                digest = item.get('reference_geometry_digest')
                view._restore_sequence(item['element_names'], geometry_digest=digest)
                if digest is None and stored_attachments:
                    view._check_legacy_attachment_frames(stored_attachments)
        self._check_aliases()


class LineMechanics:
    """Line-specific attachments/view of env.mechanics; not an independent manager."""

    def __init__(self, manager, line):
        self.manager = manager
        self._line_ref = ref(line)
        self._bound_line = None
        self._reference = Frame()
        self._reference_is_explicit = False
        self._attachments = {}
        self._sections = {}
        self._solenoid_axes = {}
        self._pipes = None
        self._element_names = None
        self._line_geometry = None
        self._vibrations_enabled = False
        self._controls_enabled = False
        self._source_mode_configured = False
        self._tracking_source_mask = ()
        self._last_applied_source_mask = ()
        self._last_applied_time_s = None
        self._last_applied_passage_speed = None
        self._last_applied_time_series = None
        self._last_control_values = {}
        self._last_applied_controls = set()
        self._applied_source_recorder = None
        self._control_metadata_revision = None
        self._relevant_control_names = frozenset()
        self._relevant_live_control_names = frozenset()
        self._disabled_source_cache_key = None
        self._disabled_source_cache = ()
        self._time_series = None
        self._reference_inputs = {}
        self._time_origin_s = 0.0
        self._sampling = 'turn'
        self._runtime = None
        self._geometry_guard = None
        self._point_runtime = None
        self._backend = 'auto'
        self._prepared_empty_log = None

    @property
    def _has_configuration(self):
        return bool(
            self._has_attachments or self._reference_inputs or self._reference_is_explicit
            or self._pipes is not None
        )

    def adopt_reference(self, *, elements=None):
        """Adopt existing element alignments as deliberate reference inputs.

        Call before attaching bodies. The line fields are retained verbatim;
        nothing is zeroed or rewritten. Attachments adopt current inputs even
        without this call; explicit adoption freezes/checks that classification.
        Installation draws and dynamic sources remain separate body layers.
        """
        if self._has_attachments:
            raise ValueError(
                'Adopt the reference before creating mechanics attachments'
            )
        names = (
            self.line.element_names
            if elements is None
            else ((elements,) if isinstance(elements, str) else elements)
        )
        pending = {}
        for name in names:
            element = self.line.element_dict[name]
            if getattr(element, 'allow_rot_and_shift', False):
                pending[name] = _values(element)
        self._reference_inputs.update(pending)
        return self

    def get_reference_table(self):
        """Adopted deliberate numeric input offsets; no installation or dynamics."""
        return Table(
            dict(
                name=np.array(list(self._reference_inputs)),
                **{
                    name: np.array([v[i] for v in self._reference_inputs.values()])
                    for i, name in enumerate(_FIELDS)
                },
            )
        )

    @property
    def vibrations_enabled(self):
        return self._vibrations_enabled

    @property
    def controls_enabled(self):
        return self._controls_enabled

    @property
    def automatic_updates_enabled(self):
        return self._vibrations_enabled or self._controls_enabled

    @property
    def last_applied_time_s(self):
        return self._last_applied_time_s

    @property
    def _has_attachments(self):
        return bool(self._attachments or self._sections)

    def _physical_attachments(self):
        if not self._sections:
            return self._attachments
        return {**{name: member for section in self._sections.values()
                   for name, member in section['members'].items()},
                **self._attachments}

    def _section_boundary_names(self):
        return {name for section in self._sections.values()
                for name in section['boundary_names']}

    def _nominal_survey(self, **kwargs):
        from .sections import nominal_survey

        return nominal_survey(self, **kwargs)

    def _consumed_bodies(self):
        bodies = {attachment['body'] for attachment in self._attachments.values()}
        bodies.update(section['body'] for section in self._sections.values())
        bodies.update(axis['body'] for axis in self._solenoid_axes.values())
        if self._pipes is not None:
            bodies.update(self._pipes.bodies)
        return bodies

    def _numeric_attachments(self):
        yield from self._attachments.values()
        yield from self._solenoid_axes.values()
        for section in self._sections.values():
            yield from section['numeric']

    def _protected_geometry_objects(self):
        """Active reference objects, including hidden named slice parents.

        Resolve only Python ownership metadata, not scalar geometry values.
        Integrations can use this to reject raw writes that would invalidate a
        captured survey, including writes to parents absent from the sequence.
        """
        elements = self.line.element_dict
        objects = {name: elements[name] for name in self.line.element_names}
        for element in tuple(objects.values()):
            if isinstance(element, _SliceBase):
                parent = _resolved_slice_parent(element, elements)
                objects[element.parent_name] = parent
        return objects

    def _occurrence_bodies(self, name):
        bodies = [self._attachments[name]['body']]
        if name in self._solenoid_axes:
            bodies.append(self._solenoid_axes[name]['body'])
        return bodies

    def _source_enabled(self, binding):
        if binding.name in self._tracking_source_mask or binding.name in self.manager._disabled:
            return False
        if not self._source_mode_configured:
            return True
        return (
            self._controls_enabled
            if binding.role == 'control'
            else self._vibrations_enabled
        )

    def _disabled_tracking_sources(self):
        key = (
            self.manager._revision,
            self.manager._disabled,
            self._source_mode_configured,
            self._vibrations_enabled,
            self._controls_enabled,
            self._tracking_source_mask,
        )
        if key != self._disabled_source_cache_key:
            self._disabled_source_cache = tuple(
                name
                for name, binding in self.manager.sources.items()
                if not self._source_enabled(binding)
            )
            self._disabled_source_cache_key = key
        return self._disabled_source_cache

    def _remember_applied(
        self, time_s, source_values, *, disabled_sources=None, time_series=None,
        passage_speed=None,
    ):
        self._last_applied_time_s = float(time_s)
        self._last_applied_passage_speed = passage_speed
        if self._control_metadata_revision != self.manager._revision:
            needed = self.manager._body_closure(self._consumed_bodies())
            controls = {
                name: binding
                for name, binding in self.manager.sources.items()
                if binding.role == 'control' and needed.intersection(binding.targets)
            }
            self._relevant_control_names = frozenset(controls)
            self._relevant_live_control_names = frozenset(
                name for name, binding in controls.items() if binding.live
            )
            self._control_metadata_revision = self.manager._revision
        if disabled_sources is None:
            disabled_sources = self._disabled_tracking_sources()
            time_series = self._time_series
        self._last_applied_time_series = time_series
        self._last_applied_source_mask = tuple(disabled_sources)
        self._last_applied_controls = self._relevant_control_names.difference(
            disabled_sources
        )
        if (
            not self._relevant_live_control_names
            and self._applied_source_recorder is None
        ):
            self._last_control_values.clear()
            return
        self._last_control_values = {
            name: np.array(values, copy=True)
            for name, values in source_values.items()
            if name in self._relevant_live_control_names
        }
        for name in disabled_sources:
            binding = self.manager.sources[name]
            if name in self._relevant_live_control_names:
                self._last_control_values[name] = np.zeros((len(binding.targets), 6))
        if self._applied_source_recorder is not None:
            self._applied_source_recorder.capture(
                time_s,
                source_values,
                disabled_sources=disabled_sources,
                time_series=time_series,
            )

    def _held_control_values(self):
        needed = self.manager._body_closure(self._consumed_bodies())
        values = {}
        time_s = self._last_applied_time_s
        for name, binding in self.manager.sources.items():
            if binding.role != 'control' or not needed.intersection(binding.targets):
                continue
            if time_s is None or name not in self._last_applied_controls:
                values[name] = np.zeros((len(binding.targets), 6))
            elif name in self._last_control_values:
                values[name] = self._last_control_values[name]
            elif (
                not binding.live
                and self._last_applied_time_series is not None
                and name in self._last_applied_time_series.values
            ):
                values[name] = self._last_applied_time_series._sample(binding, time_s)
            else:
                values[name] = self.manager._evaluate_source(
                    binding, np.array([time_s])
                )[0]
        return values

    def _preflight_applied(
        self, time_s, source_values, *, disabled_sources=None, time_series=None
    ):
        if self._applied_source_recorder is not None:
            if disabled_sources is None:
                disabled_sources = self._disabled_tracking_sources()
                time_series = self._time_series
            self._applied_source_recorder.preflight(
                time_s,
                source_values,
                disabled_sources=disabled_sources,
                time_series=time_series,
            )

    def record_applied_sources(
        self, *, sources, max_samples=4096, case_scope='affected',
    ):
        """Record a bounded live-input trace; use case_scope='line' for full replay."""
        from .applied_history import AppliedSourceRecorder

        recorder = AppliedSourceRecorder(
            self,
            sources=sources,
            max_samples=max_samples,
            case_scope=case_scope,
        )
        self._applied_source_recorder = recorder
        return recorder

    def enable_vibrations(
        self, *, time_series=None, time_origin_s=None, sampling='turn', backend='auto',
        disabled_sources=None,
    ):
        """Enable turn-boundary motion updates using Particles.time_s [s].

        Geometry and static placement freeze for each tracking call. The auto
        backend uses context-native analytic sources and hierarchy/lowering
        kernels, with batched host evaluation for sampled/custom sources.
        backend='reference' retains explicit Python
        lowering. No xdeps chain or per-particle source evaluation is installed.
        Auto retains reference validation for collective callbacks and nonempty
        or custom logs. An empty builtin Log executes no callbacks and retains
        native motion updates under the ordinary logging scheduler.
        Explicit compiled mode requires their geometry/static placement to stay
        fixed for the call; strength changes are independent of that contract.
        Tracking checks geometry after log and collective callbacks before
        continuing. A log sees the entry pose and can set strengths. Log
        results and applied source samples publish at the completed turn.
        A collective failure can leave particles advanced through a prefix
        of the turn. The entry monitor can retain a sample for that prefix.
        Shared prescribed fields require an explicit common physical
        time origin per line; there is no shared mutable filter/controller here.
        sampling='passage' prepares each occurrence at t0+s/(beta0*c), assuming
        the reference speed. SyncTime and partial-turn integration stay guarded.
        disabled_sources selects a source mask by name. Omit it to keep the
        current tracking selection, or pass () to clear the explicit mask.
        """
        self._enable_updates(
            time_series=time_series,
            time_origin_s=time_origin_s,
            sampling=sampling,
            backend=backend,
            disturbances=True,
            disabled_sources=disabled_sources,
        )

    def enable_controls(
        self, *, time_series=None, time_origin_s=None, sampling='turn', backend='auto',
        disabled_sources=None,
    ):
        """Enable applied control motion without implicitly enabling disturbances."""
        self._enable_updates(
            time_series=time_series,
            time_origin_s=time_origin_s,
            sampling=sampling,
            backend=backend,
            disturbances=self._vibrations_enabled,
            disabled_sources=disabled_sources,
        )

    def _enable_updates(
        self, *, time_series, time_origin_s, sampling, backend, disturbances,
        disabled_sources,
    ):
        attached = [v for v in self.manager._line_views.values() if v._has_attachments]
        if not self._has_attachments or (len(attached) != 1 and time_origin_s is None):
            raise NotImplementedError(
                'Automatic multi-line sampling needs an explicit common time_origin_s per line'
            )
        if time_origin_s is not None and (
            not np.isscalar(time_origin_s) or np.iscomplexobj(time_origin_s)
            or not np.isfinite(time_origin_s)
        ):
            raise ValueError('time_origin_s must be finite physical seconds')
        if sampling not in ('turn', 'passage'):
            raise ValueError('Use turn or passage sampling')
        if backend not in ('auto', 'compiled', 'reference'):
            raise ValueError('Use auto, compiled or reference backend')
        if self._sections and sampling != 'turn':
            raise ValueError('Rigid sections require one common pose per turn')
        if backend == 'compiled' and sampling != 'turn':
            raise ValueError('Compiled mechanics currently freezes at turn boundaries')
        # The line mask holds only its own names; global selection is read at use.
        mask = (self._tracking_source_mask if disabled_sources is None
                else self.manager._source_names(disabled_sources))
        needed = self.manager._body_closure(self._consumed_bodies())
        bindings = [
            binding
            for binding in self.manager.sources.values()
            if needed.intersection(binding.targets)
            and binding.name not in mask
            and binding.name not in self.manager._disabled
            and (disturbances or binding.role == 'control')
        ]
        self._check_automatic_pipes(bindings)
        self._check_atl_cadence(bindings, time_series)
        if sampling == 'passage' and any(binding.live for binding in bindings):
            raise ValueError(
                'Live sources support turn freezes, not predicted passage-time motion'
            )
        if time_series is not None:
            time_series._check(self.manager)
        if any(
            requires_time_series(b.source)
            and not b.live
            and (time_series is None or b.name not in time_series.values)
            for b in bindings
        ):
            raise ValueError(
                'Call compute_time_series first and supply time_series for PSD tracking'
            )
        if backend == 'reference' or sampling != 'turn':
            self.manager._check_aliases()
            self._check()
        else:
            self._check_prepared_geometry()
        self._time_series = time_series
        self._time_origin_s = 0.0 if time_origin_s is None else float(time_origin_s)
        self._sampling = sampling
        self._backend = backend
        self._tracking_source_mask = mask
        self._vibrations_enabled = disturbances
        self._controls_enabled = True
        self._source_mode_configured = True

    def _check_atl_cadence(self, bindings, time_series):
        from .sources import ATLGroundMotion

        for binding in bindings:
            source = binding.source
            if type(source) is ATLGroundMotion and source.cadence == 'shot':
                if (time_series is None
                        or time_series.replay_modes.get(binding.name) != 'previous'):
                    raise ValueError(
                        'Shot-held ATL: apply once and freeze updates, supply a previous '
                        "shot record, or explicitly use cadence='turn'"
                    )

    def _check_automatic_pipes(self, bindings):
        if self._pipes is None or not self._pipes.bodies:
            return
        ancestors = self.manager._body_closure(self._pipes.bodies)
        if any(ancestors.intersection(binding.targets) for binding in bindings):
            raise NotImplementedError(
                'Automatic moving-pipe aperture updates are not implemented; '
                'use get_aperture(time_s=...) for frozen-time geometry and '
                'generate tracking limits from that view'
            )

    def disable_vibrations(self):
        """Remove disturbances, retaining applied control and its automatic updates.

        Source phases/records are not reset. A later enable resumes at the
        particles' physical time, rather than restarting a random waveform.
        """
        disturbances = tuple(
            binding.name for binding in self.manager.sources.values()
            if binding.role == 'disturbance'
        )
        disabled = self.manager._source_mask(
            (*self._tracking_source_mask, *self._last_applied_source_mask, *disturbances)
        )
        time = self._last_applied_time_s
        speed = self._last_applied_passage_speed
        sampling = self._sampling if time is None else ('turn' if speed is None else 'passage')
        held = self._held_control_values() if sampling == 'turn' else {}
        self.apply(
            time_s=0.0 if time is None else time,
            time_series=self._time_series if time is None else self._last_applied_time_series,
            disabled_sources=disabled,
            sampling=sampling,
            _source_values=held,
            _passage_speed=speed,
        )
        self._vibrations_enabled = False
        needed = self.manager._body_closure(self._consumed_bodies())
        self._controls_enabled = self._controls_enabled and any(
            binding.role == 'control' and binding.name not in self._tracking_source_mask
            and needed.intersection(binding.targets)
            for binding in self.manager.sources.values()
        )
        if self._time_series is not None and not any(
            binding.role == 'control'
            and name in self._time_series.values
            and needed.intersection(binding.targets)
            for name, binding in self.manager.sources.items()
        ):
            self._time_series = None
        self._source_mode_configured = True

    def freeze_updates(self):
        """Stop automatic updates while retaining the currently applied element pose."""
        self._finish_tracking()
        self._vibrations_enabled = False
        self._controls_enabled = False
        self._source_mode_configured = True
        # A subsequent window can reuse the geometry and lowering buffers.
        # Source selection is refreshed at the next tracking entry.

    def _tracking_callback_state(self):
        """Settings that must agree with the mechanics plan for this turn."""
        return (
            self.manager._revision, self.manager._disabled,
            self._vibrations_enabled, self._controls_enabled,
            self._source_mode_configured, self._tracking_source_mask,
            self._time_origin_s, self._time_series, self._backend, self._sampling,
            self._applied_source_recorder, self._last_applied_time_s,
            self.line.enable_time_dependent_vars, self.line.energy_program,
        )

    def _check_tracking_callback(self, turn_state):
        if self._tracking_callback_state() != turn_state:
            raise ValueError('Mechanics configuration changed during a tracking callback')
        if tuple(self.line.element_names) != self._element_names:
            raise ValueError('Line sequence changed during a mechanics tracking callback')
        # Reuse the storage-level guard when possible, including with the
        # reference evaluator. Strength changes are allowed unless they
        # affect a protected geometry or alignment dependency.
        self._check_prepared_geometry()

    def _prepare_for_tracking(self, *, log=None):
        """Validate once at call entry; geometry freezes until the call ends."""
        from ..tracker import Log

        self._prepared_empty_log = None
        self._check_automatic_pipes(
            binding for binding in self.manager.sources.values()
            if self._source_enabled(binding)
        )
        needed = self.manager._body_closure(self._consumed_bodies())
        self._check_atl_cadence(
            (binding for binding in self.manager.sources.values()
             if self._source_enabled(binding) and needed.intersection(binding.targets)),
            self._time_series,
        )
        if self._applied_source_recorder is not None:
            self._applied_source_recorder.check_case()
        if self._time_series is not None:
            self._time_series._check(self.manager)
        # Do not trust callbacks or subclasses overriding iteration. The exact
        # empty builtin Log has no user code; Tracker still resets its output
        # and owns the logging scheduler. Nonempty logs retain per-turn checks.
        empty_log = type(log) is Log and not log
        use_compiled = (
            self._backend != 'reference'
            and self._sampling == 'turn'
            and not self.line.enable_time_dependent_vars
            and (log is None or empty_log or self._backend == 'compiled')
            and (not self.line.tracker.iscollective or self._backend == 'compiled')
        )
        if self._backend == 'compiled' and not use_compiled:
            raise ValueError(
                'Compiled mechanics requires geometry fixed during a tracking call'
            )
        if use_compiled:
            from .runtime import PreparedMechanics

            guard = self._check_prepared_geometry()
            if (
                self._runtime is None
                or self._runtime.revision != self.manager._revision
                or self._runtime.buffer is not self.line.tracker._buffer
                or tuple(self.line.element_names) != self._element_names
            ):
                try:
                    self._runtime = PreparedMechanics(self, guard=guard)
                except NotImplementedError as error:
                    if self._backend == 'compiled':
                        raise
                    from .kernels import KernelsUnavailable
                    if isinstance(error, KernelsUnavailable):
                        import warnings
                        warnings.warn(f'{error}; using reference mechanics updates')
                    self._runtime = None
            else:
                self._runtime.refresh_sources()
                self._runtime.refresh_static()
        else:
            self.manager._check_aliases()
            self._check()
            self._runtime = None
        if empty_log and self._backend == 'auto' and self._runtime is not None:
            self._prepared_empty_log = log

    def _finish_tracking(self):
        try:
            if self._runtime is not None:
                self._runtime.finish()
        finally:
            self._prepared_empty_log = None

    def _tracking_window_clocks(self, particles, *, num_turns, prepared):
        """First and final turn-entry epochs for predictable tracking windows."""
        from scipy.constants import c
        from .runtime import has_fixed_reference

        num_turns = 1 if num_turns is None else num_turns
        if not isinstance(num_turns, (int, np.integer)) or num_turns < 1:
            return None
        tracker = self.line.tracker
        if tracker.iscollective or self.line.enable_time_dependent_vars:
            return None
        fixed = self._runtime.fixed_reference if self._runtime is not None else has_fixed_reference(tracker)
        if not fixed:
            return None
        beta = float(particles._xobject.beta0[0])
        if not np.isfinite(beta) or beta <= 0:
            return None

        step = tracker._tracker_data_base.line_length / (beta * c)
        high = float(particles.time_s)
        if prepared:
            first = self._runtime._clock_for(particles, high, particles.reference_turns, step)
        else:
            first = CompensatedFloat(high, float(particles.time_s_error))
        last = first
        # Match the scheduler's repeated updates, including their rounding
        # at the endpoint. Exact products need not give the same high/low pair.
        for _ in range(num_turns - 1):
            last += step
        return first + self._time_origin_s, last + self._time_origin_s

    def _check_tracking_window(self, particles, *, num_turns, prepared):
        """Validate known finite replay domains before advancing any particles."""
        from scipy.constants import c
        from .sources import ATLGroundMotion, PlaneWave, PointSource, VectorGroundMotion
        from .sources import source_time_bounds

        record = self._time_series
        bounded = {}
        for name, binding in self.manager.sources.items():
            if not self._source_enabled(binding):
                continue
            atl = binding.source if type(binding.source) is ATLGroundMotion else None
            if record is not None and not binding.live and name in record.values:
                bounds = (record.time_s[0], record.time_s[-1])
            elif atl is not None:
                bounds = None
            else:
                positions = ()
                if type(binding.source) in (PlaneWave, PointSource, VectorGroundMotion):
                    positions = self.manager._receivers(binding)
                bounds = source_time_bounds(binding.source, positions)
            if bounds is not None or atl is not None:
                bounded[name] = (bounds, atl)
        if not bounded:
            return
        needed = self.manager._body_closure(self._consumed_bodies())
        bounded = {name: limits for name, limits in bounded.items()
                   if needed.intersection(self.manager.sources[name].targets)}
        if not bounded:
            return
        clocks = self._tracking_window_clocks(particles, num_turns=num_turns, prepared=prepared)
        if clocks is None:
            return
        first, last = clocks

        passage = self._sampling == 'passage'
        if passage:
            if self.line.particle_ref is None:
                raise ValueError('Set a reference particle for passage-time sampling')
            speed = float(self.line.particle_ref.beta0[0]) * c
            table = self.line.get_table()
            arrivals = [
                (self.manager._body_closure(self._occurrence_bodies(name)),
                 float(table['s', name]) / speed)
                for name in self._attachments
            ]
        for name, (bounds, atl) in bounded.items():
            lo, hi = first, last
            if passage:
                targets = self.manager.sources[name].targets
                delays = [delay for closure, delay in arrivals if closure.intersection(targets)]
                if not delays:
                    continue
                lo += min(delays)
                hi += max(delays)
            # ATL is a continuous law with an explicit physical validity
            # interval. A sampled record instead declares float64 endpoints.
            if atl is not None:
                atl._check_time(lo.hi, lo.lo)
                atl._check_time(hi.hi, hi.lo)
            if bounds is not None:
                start, stop = bounds
                if lo.hi < start or hi.hi > stop:
                    raise ValueError(
                        f'{name}: requested mechanics freeze times [{lo.hi:.17g}, {hi.hi:.17g}] s '
                        f'lie outside the motion record [{start:.17g}, {stop:.17g}] s'
                    )

    def _check_prepared_empty_log(self, log):
        if log is not None and log:
            raise ValueError(
                'An initially empty Log changed during prepared mechanics; '
                'restart tracking with a fixed log'
            )

    def _apply_for_tracking(self, time_s, *, time_s_error=0.):
        clock = CompensatedFloat(time_s, time_s_error) + self._time_origin_s
        admitted_log = self._prepared_empty_log
        self._check_prepared_empty_log(admitted_log)
        if self._runtime is not None:
            self._runtime.apply(clock.hi, self._time_series, time_s_error=clock.lo)
        else:
            self._check_automatic_pipes(
                binding for binding in self.manager.sources.values()
                if self._source_enabled(binding)
            )
            self.apply(
                time_s=clock.hi,
                _time_s_error=clock.lo,
                time_series=self._time_series,
                sampling=self._sampling,
                disabled_sources=self._disabled_tracking_sources(),
            )
        # A custom source may have added callbacks while evaluating its values.
        # Reject before Tracker executes them under a frozen-geometry contract.
        self._check_prepared_empty_log(admitted_log)

    def apply(
        self,
        *,
        time_s=0.0,
        time_series=None,
        disabled_sources=(),
        sampling='turn',
        backend='reference',
        _source_values=None,
        _passage_speed=None,
        _time_s_error=0.,
    ):
        """Update this line only at a physical time; other beam buffers stay put.

        Passage mode uses reference-speed arrival times, not particle-specific
        zeta/delta arrival. It prepares frozen per-occurrence maps for one turn.
        backend='reference' retains the explicit Python lowering; 'auto' or
        'compiled' use a prepared point plan for supported turn geometry.
        """
        disabled_sources = self.manager._source_mask(disabled_sources)
        if backend not in ('auto', 'compiled', 'reference'):
            raise ValueError('Use auto, compiled or reference backend')
        if sampling != 'turn' and backend == 'compiled':
            raise ValueError('Prepared point evaluation requires turn sampling')
        prepared = None
        if backend != 'reference' and sampling == 'turn':
            prepared = self._prepared_point(backend, self._check_prepared_geometry())
        else:
            self.manager._check_aliases()
            self._check()
        if self._applied_source_recorder is not None:
            if self._applied_source_recorder.active and sampling != 'turn':
                raise ValueError('Applied source recording supports turn freezes only')
            self._applied_source_recorder.check_case()
        consumed = self._consumed_bodies()
        live_values = dict(_source_values or {})
        speed = None
        if sampling == 'turn':
            live_values.update(
                self.manager._sample_live_values(
                    time_s, bodies=consumed,
                    disabled_sources=set(disabled_sources) | set(live_values),
                    time_s_error=_time_s_error,
                )
            )
            if prepared is not None:
                prepared.stage_point(time_s, time_series, disabled_sources, live_values,
                                     deformations=False)
                recorder = self._applied_source_recorder
                self._preflight_applied(time_s, live_values, disabled_sources=disabled_sources,
                                        time_series=time_series)
                try:
                    prepared.commit_point()
                    self._remember_applied(time_s, live_values, disabled_sources=disabled_sources,
                                           time_series=time_series)
                except BaseException:
                    if recorder is not None:
                        recorder.cancel_preflight()
                    raise
                return
            poses = self.manager.get_body_poses(
                time_s=time_s,
                time_series=time_series,
                disabled_sources=disabled_sources,
                bodies=consumed,
                _source_values=live_values,
                _time_s_error=_time_s_error,
            )
            updates = self._updates(poses, check=False)
        elif sampling == 'passage':
            if self._sections:
                raise ValueError('Rigid sections require one common pose per turn')
            from scipy.constants import c

            if self.line.particle_ref is None and _passage_speed is None:
                raise ValueError('Set a reference particle for passage-time sampling')
            needed = self.manager._body_closure(consumed)
            if any(
                binding.live
                and name not in disabled_sources
                and needed.intersection(binding.targets)
                for name, binding in self.manager.sources.items()
            ):
                raise ValueError(
                    'Live sources support turn freezes, not predicted passage-time motion'
                )
            speed = (float(self.line.particle_ref.beta0[0]) * c
                     if _passage_speed is None else _passage_speed)
            if not np.isfinite(speed) or speed <= 0:
                raise ValueError('Passage-time sampling requires a positive reference speed')
            table = self.line.get_table()
            updates = []
            for name in self._attachments:
                arrival = CompensatedFloat(time_s, _time_s_error) + float(table['s', name]) / speed
                poses = self.manager.get_body_poses(
                    time_s=arrival.hi,
                    _time_s_error=arrival.lo,
                    time_series=time_series,
                    disabled_sources=disabled_sources,
                    bodies=self._occurrence_bodies(name),
                )
                updates.extend(self._updates(poses, names=[name], check=False))
        else:
            raise ValueError('Use turn or passage sampling')
        self._commit_applied(
            updates, time_s, live_values, disabled_sources, time_series, passage_speed=speed,
        )

    def _commit_applied(self, updates, time_s, live_values, disabled_sources, time_series,
                        *, passage_speed=None, preflighted=False):
        if not preflighted:
            self._preflight_applied(
                time_s,
                live_values,
                disabled_sources=disabled_sources,
                time_series=time_series,
            )
        for attachment, element, values in updates:
            for field, value in zip(_attachment_fields(attachment), values):
                setattr(element, field, value)
            attachment['last_written'] = values.copy()
        self._remember_applied(
            time_s,
            live_values,
            disabled_sources=disabled_sources,
            time_series=time_series,
            passage_speed=passage_speed,
        )

    def freeze_at(
        self, *, time_s, time_series=None, disabled_sources=None, applied_history=None,
        aperture_at_s=(), aperture_limits=None, backend='auto', diagnostics=True,
    ):
        """Apply one matched magnet and pipe state to this line at physical time [s].

        Resolve a single body state and build the independent aperture view and
        requested discrete limits before writing any magnet fields. Each limit
        uses the fixed survey plane at its s position. Insert the limits into a
        separate frozen line for loss tracking or use the returned aperture for
        inspection. The original line.aperture remains the adopted geometry.
        Alternatively, aperture_limits from new_aperture_limits are rewritten
        in place, so a tracking line built once follows each frozen pose.

        Stop automatic updates before applying. By default, enabled live inputs
        are sampled once. For replay, supply an applied history that covers the
        line and all relevant live inputs; it fixes the source mask, prescribed
        record, and previous-hold freeze time. Omit disabled_sources and
        time_series when replaying history.

        backend='auto' reuses a prepared point plan when the line has a valid
        tracker and supported geometry. backend='reference' retains host
        lowering. Set diagnostics=False to omit the element/pipe tables and
        static/design diagnostic maps, retaining the actual freeze receipt.
        """
        from .applied_history import AppliedSourceHistory
        from .tables import _static_inputs

        if self.automatic_updates_enabled:
            raise ValueError('Freeze automatic updates before applying a matched state')
        if not np.isscalar(time_s) or np.iscomplexobj(time_s) or not np.isfinite(time_s):
            raise ValueError('time_s must be a finite real scalar in seconds')
        guard = self._check_prepared_geometry()
        prepared = self._prepared_point(backend, guard)
        if self._pipes is None and np.asarray(aperture_at_s).size:
            raise ValueError('Declare installed pipe ownership before requesting limits')
        if aperture_limits is not None:
            if np.asarray(aperture_at_s).size:
                raise ValueError('Request aperture_at_s or aperture_limits, not both')
            if self._pipes is None or aperture_limits._bindings is not self._pipes:
                raise ValueError('Aperture limits belong to other pipe ownership; create new limits')
        if self._applied_source_recorder is not None:
            self._applied_source_recorder.check_case()
        consumed = self._consumed_bodies()
        needed = self.manager._body_closure(consumed)
        pose_time_s = float(time_s)
        if applied_history is None:
            disabled_sources = self.manager._source_mask(disabled_sources)
            live_values = self.manager._sample_live_values(
                time_s, bodies=consumed, disabled_sources=disabled_sources
            )
        else:
            if not isinstance(applied_history, AppliedSourceHistory):
                raise TypeError('Supply an immutable applied source history snapshot')
            pose_time_s, time_series, disabled_sources, live_values = applied_history._resolve(
                self.manager, consumed, time_s, time_series, disabled_sources
            )
        sources = {
            name: binding for name, binding in self.manager.sources.items()
            if name not in disabled_sources and needed.intersection(binding.targets)
        }
        required = {name for name, binding in sources.items() if binding.live}
        if required.difference(live_values):
            raise ValueError('Applied history must cover all enabled live inputs for the line')
        live_values = {name: frozen_array(live_values[name]) for name in sources if name in required}
        if prepared is None:
            deformations = self.manager._get_body_deformations(
                time_s=pose_time_s, time_series=time_series, disabled_sources=disabled_sources,
                bodies=needed, _source_values=live_values,
            )
        else:
            deformations = prepared.stage_point(
                pose_time_s, time_series, disabled_sources, live_values,
                deformations=diagnostics or self._pipes is not None)
        static_case, design_alignment, element_poses = {}, {}, {}
        poses = None
        if diagnostics:
            static_case = {name: _static_inputs(self.manager[name])
                           for name in self.manager.bodies if name in needed}
            design_alignment = {
                name: dict(zip((*_FIELDS, 'rot_s_rad'),
                               (*a['baseline'], a['geometry'][-1])))
                for name, a in self._attachments.items()
            }
            for name, axis in self._solenoid_axes.items():
                design_alignment[name].update(zip(_SOLENOID_AXIS_FIELDS, axis['baseline']))
            design_alignment = {name: MappingProxyType(values)
                                for name, values in design_alignment.items()}
            poses = _BodyPoses(self.manager, deformations)
            element_poses = self._element_poses_from_bodies(poses)
        aperture, pipe_table, limits = None, None, {}
        query_kind = 'fresh_freeze' if applied_history is None else 'applied_history'
        pipe_poses = None if self._pipes is None or not diagnostics else {
            name: self._pipes._pose(name, deformations) for name in self._pipes.owners}
        if aperture_limits is None and self._pipes is not None:
            aperture = self._pipes.build_aperture(
                time_s, pose_time_s, deformations, query_kind, poses=pipe_poses)
            limits = aperture.get_limit_elements_at_s(aperture_at_s)
        if self._pipes is not None and diagnostics:
            pipe_table = self._pipes.get_table(
                time_s=time_s, _resolved=(pose_time_s, deformations, query_kind), _poses=pipe_poses,
            )
        updates = (self._updates(poses if poses is not None else _BodyPoses(self.manager, deformations),
                                 check=False)
                   if prepared is None else None)
        # The recorder can reject a changed source mask/record or time. Check
        # before advancing the public persistent limits, not after them.
        recorder = self._applied_source_recorder
        self._preflight_applied(pose_time_s, live_values, disabled_sources=disabled_sources,
                                time_series=time_series)
        try:
            if aperture_limits is not None:
                aperture_limits._update(time_s, pose_time_s, deformations, query_kind, poses=pipe_poses)
                aperture, limits = aperture_limits.aperture, aperture_limits.elements
            if prepared is None:
                self._commit_applied(updates, pose_time_s, live_values, disabled_sources, time_series,
                                     preflighted=True)
            else:
                prepared.commit_point()
                self._remember_applied(pose_time_s, live_values, disabled_sources=disabled_sources,
                                       time_series=time_series)
        except BaseException:
            if recorder is not None:
                recorder.cancel_preflight()
            raise
        return FrozenMechanicalState(
            time_s=float(time_s), pose_time_s=pose_time_s, query_kind=query_kind,
            element_poses=MappingProxyType(element_poses), aperture=aperture, pipe_table=pipe_table,
            limits=MappingProxyType(limits), design_alignment=MappingProxyType(design_alignment),
            static_case=MappingProxyType(static_case),
            source_names=tuple(sources), disabled_sources=tuple(disabled_sources),
            prescribed_record=time_series, live_values=MappingProxyType(live_values),
        )

    @property
    def line(self):
        return self._line_ref()

    @property
    def reference_frame(self):
        return Frame(self._reference.matrix)

    def set_reference_frame(self, frame):
        """Place this line's default survey in the environment world, before any use."""
        if self._element_names is not None:
            raise ValueError('Set the survey placement before placing or attaching mechanics')
        self._reference = _frame(frame)
        self._reference_is_explicit = True
        self.manager._revision += 1

    def new_aperture_limits(self, s_positions):
        """Create tracking limits at fixed s positions [m] for repeated freezes.

        Insert limits.elements into a tracking line once; each
        freeze_at(..., aperture_limits=limits) then rewrites the same elements
        for its frozen pose. They start at the installed reference geometry.
        """
        from .pipes import ApertureLimits

        self._check()
        if self._pipes is None:
            raise ValueError('Declare installed pipe ownership before requesting limits')
        self._pipes.validate()
        return ApertureLimits(self._pipes, s_positions)

    def attach_pipe(self, name, *, body):
        """Declare ownership of an installed pipe placement, not its shared shape.

        body=None keeps the adopted installed placement fixed. Otherwise it
        follows a body in this environment, including installation and dynamic
        motion. Declare every placement, including fixed ones. The original
        line.aperture is retained as the reference geometry; get_aperture
        builds an independent frozen-time view with fresh intersections/bounds.
        Generated limit elements are snapshots, not automatically moving checks.
        """
        return self.attach_pipes({name: body})

    def attach_pipes(self, assignments):
        """Declare a batch of installed placement owners with one geometry capture.

        assignments maps installed placement names to bodies (or None for
        fixed pipes). Validate the whole batch before changing ownership.
        """
        from .pipes import PipeBindings

        if self._sections:
            raise ValueError('Rigid sections with installed pipes require a separate frozen chart model')
        if not hasattr(assignments, 'items') or not assignments:
            raise ValueError('Use a nonempty mapping from pipe placements to owners')
        self._check(allow_built_aperture=True)
        if not self._reference_is_explicit and any(
            other is not self and other._element_names is not None
            for other in self.manager._line_views.values()
        ):
            raise ValueError(
                'Set an explicit survey reference frame before attaching a second line'
            )
        owners = {}
        for name, body in assignments.items():
            if (not isinstance(name, str)
                    or name not in self.line.aperture.pipe_positions.keys()):
                raise KeyError(f'Unknown installed pipe placement {name!r}')
            if body is not None and not isinstance(body, (str, RigidBody)):
                raise ValueError('Pipe owner must be a body in this environment')
            name_of_body = body.name if isinstance(body, RigidBody) else body
            if body is not None and (
                name_of_body not in self.manager.bodies
                or (isinstance(body, RigidBody)
                    and self.manager[name_of_body] is not body)
            ):
                raise ValueError('Pipe owner must be a body in this environment')
            if name_of_body is not None and self.automatic_updates_enabled:
                ancestors = self.manager._body_closure([name_of_body])
                if any(self._source_enabled(binding)
                       and ancestors.intersection(binding.targets)
                       for binding in self.manager.sources.values()):
                    raise ValueError('Freeze automatic updates before binding a moving pipe')
            if (name_of_body is not None
                    and len(self.line.aperture.pipe_positions[name].pipe) < 2):
                raise ValueError('A body-owned finite pipe requires at least two profiles')
            owners[name] = name_of_body
        bindings = self._pipes or PipeBindings(self)
        bindings.attach(owners)
        self._pipes = bindings
        self._capture_sequence()
        self._bound_line = self.line
        self.manager._revision += 1
        return self

    def get_pipe_table(self, *, time_s=None, time_series=None, disabled_sources=None, applied_history=None):
        """Installed ownership, or world poses at an explicit time.

        change_X/Y/Z includes owner reference adjustment, installation and
        dynamics relative to the adopted pipe placement. pose is a world Frame
        matrix. Nothing is written to the line or its reference aperture model.
        Applied history supplies its own source mask and prescribed record.
        """
        if self._pipes is None:
            raise ValueError('Declare installed pipe ownership with attach_pipe first')
        self._check()
        return self._pipes.get_table(
            time_s=time_s, time_series=time_series,
            disabled_sources=disabled_sources,
            applied_history=applied_history,
        )

    def get_aperture(self, *, time_s, time_series=None, disabled_sources=None, applied_history=None):
        """Build a frozen-time aperture view without changing the line.

        Placements, derived geometry and copies of the adopted pipe/profile
        definitions are independent of the live environment. Fixed survey-plane
        cuts are recomputed, including pitch/yaw effects. Sample limits from
        this view for a matching frozen tracking study. The ordinary line
        aperture remains the adopted reference. This is a host preparation
        operation, not an automatic per-turn aperture updater.
        An applied history selects the latest recorded freeze at or before time_s.
        Omit disabled_sources and time_series when replaying history.
        """
        if self._pipes is None:
            raise ValueError('Declare installed pipe ownership with attach_pipe first')
        self._check()
        return self._pipes.get_aperture(
            time_s=time_s, time_series=time_series,
            disabled_sources=disabled_sources,
            applied_history=applied_history,
        )

    def new_body(
        self, name, *, elements=None, rigid_section=None, at=None, offset=None, parent=None,
        supports=None, kind='body',
    ):
        """Create an environment body located on this line; see mech.new_body."""
        return self.manager.new_body(
            name, line=self.line, elements=elements, rigid_section=rigid_section, at=at, offset=offset,
            parent=parent, supports=supports, kind=kind,
        )

    def new_girder(
        self, name, *, elements=None, rigid_section=None, at=None, offset=None, parent=None,
        supports=None,
    ):
        """Create a physical support located on this line; see mech.new_body."""
        return self.new_body(
            name, elements=elements, rigid_section=rigid_section, at=at, offset=offset, parent=parent,
            supports=supports, kind='girder',
        )

    def new_girders(self, assignments, *, at=None, offset=None):
        """Create a batch of physical supports; see mech.new_bodies."""
        return self.new_bodies(assignments, kind='girder', at=at, offset=offset)

    def new_bodies(self, assignments, *, kind='body', at=None, offset=None):
        """Create bodies from explicit definitions or element attachment groups."""
        return self.manager.new_bodies(
            assignments, line=self.line, kind=kind, at=at, offset=offset,
        )

    def attach(self, body, *, elements=None, rigid_section=None):
        """Attach individual elements or a contiguous rigid tracking section."""
        name = body.name if isinstance(body, RigidBody) else body
        if name not in self.manager.bodies or (
            isinstance(body, RigidBody) and self.manager[name] is not body
        ):
            raise ValueError('Body must belong to this environment')
        if (elements is None) == (rigid_section is None):
            raise ValueError('Select either elements or rigid_section')
        if rigid_section is not None:
            from .sections import prepare_sections, install_sections

            parts, _, _ = prepare_sections(self, rigid_section)
            install_sections(self, name, parts)
        else:
            self.attach_bodies({name: elements})

    def attach_bodies(self, assignments):
        """Attach existing physical bodies to this line with one full survey.

        Supply a body-to-elements mapping or a Table with name (element
        occurrence) and body columns, matching get_table(). Matching names
        alone never establishes ownership. Different lines can attach to the
        same physical body.
        Use an explicit world survey reference for the second line. Validate
        every occurrence and alias before installing any new attachment.
        """
        if isinstance(assignments, Table):
            if (
                not all(column in assignments for column in ('name', 'body'))
                or not len(assignments)
            ):
                raise ValueError('Attachment table requires nonempty name and body columns')
            groups = {}
            for element, body in zip(assignments['name'], assignments['body']):
                if not isinstance(element, str) or not isinstance(body, str):
                    raise ValueError('Attachment table names and bodies must be strings')
                groups.setdefault(body, []).append(element)
            assignments = groups
        elif not hasattr(assignments, 'items'):
            raise ValueError('Supply an explicit body-to-elements mapping or attachment Table')
        if not assignments:
            raise ValueError('Supply nonempty attachment assignments')
        owner = {}
        all_names = []
        for name, elements in assignments.items():
            if name not in self.manager.bodies:
                raise ValueError(f'{name}: body must belong to this environment')
            names = (elements,) if isinstance(elements, str) else tuple(elements)
            if not names:
                raise ValueError('Select nonempty unique element names')
            all_names.extend(names)
            owner.update((element, name) for element in names)
        candidates = self._candidates(all_names)
        for candidate in candidates:
            candidate['body'] = owner[candidate['element']]
        self._install_candidates(candidates)
        self.manager._revision += 1

    def new_solenoid_axis(self, name, *, elements, at=None):
        """Mount one independent longitudinal field axis inside a rigid chart.

        Select previously attached VariableSolenoid elements sharing one chart
        body. The solenoid axis is a transverse-only child of that body. It
        retains each segment's adopted local x0/y0 and adds relative x/y
        displacement expressed in the local field chart. The parent carries the
        complete chart, including all multipole fields, in six degrees of
        freedom. No multipole strength or contribution is inferred or changed.

        Relative pitch/yaw/roll or longitudinal motion of the solenoid profile
        is not represented by x0/y0. Use the parent for shared rigid motion.
        By default, the child's datum is the midpoint of the adopted field axis
        with the first selected element's axes; at=xt.Frame places it
        explicitly. All selected field chart axes must be parallel or
        antiparallel to its longitudinal axis.
        """
        names, parent = self._solenoid_chart(elements)
        if at is None:
            first, last = (self._attachments[n] for n in (names[0], names[-1]))
            frame = Frame(first['base_element'])
            endpoints = []
            for attachment, key in ((first, 'base_element'),
                                    (last, 'base_element_end')):
                element = self.line.element_dict[attachment['element']]
                matrix = attachment[key]
                endpoints.append(
                    matrix[:3, 3] + matrix[:3, :2] @ _values(element, _SOLENOID_AXIS_FIELDS)
                )
            frame.matrix[:3, 3] = .5 * (endpoints[0] + endpoints[1])
            at = frame
        elif not isinstance(at, Frame):
            raise ValueError('Use the default field-axis datum or an explicit xt.Frame')
        body = self.manager._body_definition(
            name, nominal=at, parent=parent, supports=None,
            kind='solenoid_axis', transverse_only=True,
        )
        candidates = self._solenoid_axis_candidates(body, names, parent)
        self.manager._bodies[name] = body
        self._solenoid_axes.update((a['element'], a) for a in candidates)
        self.manager._revision += 1
        return body

    def attach_solenoid_axis(self, body, *, elements):
        """Attach other chart segments to an existing transverse axis body."""
        name = body.name if isinstance(body, RigidBody) else body
        if name not in self.manager.bodies or (
            isinstance(body, RigidBody) and self.manager[name] is not body
        ):
            raise ValueError('Body must belong to this environment')
        names, parent = self._solenoid_chart(elements)
        candidates = self._solenoid_axis_candidates(self.manager[name], names, parent)
        self._solenoid_axes.update((a['element'], a) for a in candidates)
        self.manager._revision += 1

    def _solenoid_chart(self, elements):
        from ..beam_elements.variable_solenoid import VariableSolenoid

        self.manager._check_aliases()
        self._check(allow_built_aperture=True)
        names = (elements,) if isinstance(elements, str) else tuple(elements)
        if any(name in section['members'] for section in self._sections.values()
               for name in names):
            raise ValueError('Independent solenoid-axis motion inside a rigid section is not supported')
        if not names or len(set(names)) != len(names):
            raise ValueError('Select nonempty unique VariableSolenoid segments')
        for name in names:
            if name not in self._attachments or name in self._solenoid_axes:
                raise ValueError(
                    f'{name}: select an attached chart without an existing solenoid axis'
                )
            if not isinstance(self.line.element_dict[name], VariableSolenoid):
                raise ValueError(f'{name}: solenoid axis requires VariableSolenoid')
        parents = {self._attachments[name]['body'] for name in names}
        if len(parents) != 1:
            raise ValueError('Select segments sharing one rigid field chart body')
        selection = set(names)
        names = [name for name in self.line.element_names if name in selection]
        return names, parents.pop()

    def _solenoid_axis_candidates(self, body, names, parent):
        if not body._transverse_only or body.parent != parent:
            raise ValueError('A solenoid axis must be a transverse child of the chart body')
        candidates, refs = [], set()
        for name in names:
            chart = self._attachments[name]
            axes = chart['base_element'][:3, :3].T @ body._nominal[:3, :3]
            if not np.allclose(axes[2, :2], 0., atol=1e-12, rtol=0.):
                raise ValueError(f'{name}: select field charts with parallel solenoid axes')
            element = self.line.element_dict[name]
            baseline = _values(element, _SOLENOID_AXIS_FIELDS)
            if not np.all(np.isfinite(baseline)):
                raise ValueError(f'{name}: adopted x0/y0 must be finite')
            for field in _SOLENOID_AXIS_FIELDS:
                reference = getattr(self.line.env.ref[name], field)
                if getattr(reference, '_expr', None) is not None:
                    raise ValueError(
                        f'{name}.{field}: expression-driven axis is not supported by numeric lowering'
                    )
                refs.add(reference)
            candidates.append(dict(
                element=name, body=body.name, chart_body=parent,
                projection=axes[:2, :2].copy(), baseline=baseline,
                last_written=baseline.copy(), object_id=id(element),
            ))
        _check_alignment_consumers(self.line.env.ref_manager, refs)
        return candidates

    def clear(self):
        """Restore this line's local alignment and detach it from mechanics.

        Shared body/source definitions are retained for other lines. Use
        env.mechanics.clear() to remove the whole mechanical configuration.
        """
        updates = self._removal_updates()
        if self._has_attachments and self.line.aperture.is_built:
            self.line.aperture.discard_model()
        for attachment, element, values in updates:
            for field, value in zip(_attachment_fields(attachment), values):
                setattr(element, field, value)
        self._clear_bindings()
        self.manager._revision += 1
        return self

    def _removal_updates(self):
        if self._runtime is not None:
            self._runtime.finish()
        if self._sections:
            self.manager._check_aliases()
            for name in self._section_boundary_names():
                if self.line.element_names.count(name) != 1:
                    raise ValueError('Rigid-section generated boundary sequence changed')
        updates = []
        alignment_refs = set()
        for attachment in self._numeric_attachments():
            name = attachment['element']
            element = self.line.element_dict.get(name)
            if element is None or id(element) != attachment['object_id']:
                raise ValueError(
                    f'{name}: attached object changed; original alignment cannot be restored automatically'
                )
            fields = _attachment_fields(attachment)
            if not np.array_equal(_values(element, fields), attachment['last_written']):
                raise ValueError(
                    f'{name}: effective alignment was edited; clear mechanics before editing local alignment'
                )
            for field in fields:
                alignment_refs.add(getattr(self.line.env.ref[name], field))
                if (
                    getattr(getattr(self.line.env.ref[name], field), '_expr', None)
                    is not None
                ):
                    raise ValueError(
                        f'{name}.{field}: a new alignment expression must not be overwritten'
                    )
            updates.append((attachment, element, attachment['baseline']))
        _check_alignment_consumers(self.line.env.ref_manager, alignment_refs)
        return updates

    def _clear_bindings(self):
        if self._applied_source_recorder is not None:
            self._applied_source_recorder.stop()
        if self._sections:
            names = self._section_boundary_names()
            self.line.discard_tracker()
            self.line.element_names = [name for name in self.line.element_names
                                       if name not in names]
            for name in names:
                del self.line.env.elements[name]
            self._sections.clear()
        self._attachments.clear()
        self._solenoid_axes.clear()
        self._pipes = None
        self._element_names = None
        self._line_geometry = None
        self._vibrations_enabled = False
        self._controls_enabled = False
        self._source_mode_configured = False
        self._tracking_source_mask = ()
        self._last_applied_source_mask = ()
        self._last_applied_time_s = None
        self._last_applied_passage_speed = None
        self._last_applied_time_series = None
        self._last_applied_controls = frozenset()
        self._last_control_values.clear()
        self._time_series = None
        self._runtime = None
        self._geometry_guard = None
        self._point_runtime = None
        self._reference = Frame()
        self._reference_is_explicit = False
        self._reference_inputs.clear()
        self._bound_line = None

    def _resolve_at(self, references, *, survey):
        """Resolve nominal reference-path frames in the world frame.

        A reference is an element@anchor string, ('element', spec),
        ('s', s) or ('span', names). Centres lie on the reference path at
        the middle in s: straight stretches use the exact chord midpoint,
        curved ones the aperture survey interpolation.
        """
        if self._element_names is not None:
            self._check(allow_built_aperture=True)
        if (
            self._element_names is None
            and not self._reference_is_explicit
            and any(
                view is not self and view._element_names is not None
                for view in self.manager._line_views.values()
            )
        ):
            raise ValueError(
                'Set an explicit survey reference frame before using a second line'
            )
        counts = {}
        for name in self.line.element_names:
            counts[name] = counts.get(name, 0) + 1
        n_elements = len(self.line.element_names)

        def index_of(name):
            if counts.get(name, 0) > 1:
                raise ValueError(f'{name}: select a unique survey occurrence with its suffix')
            try:
                index = survey.rows.get_index(name)
            except KeyError as error:
                raise ValueError(f'{name}: unknown survey reference') from error
            if not 0 <= index < n_elements:
                raise ValueError('Select an existing element survey reference')
            return index

        def centre(key, first, last):
            start = survey.get_frame(first, which='ref_start')
            end = survey.get_frame(last, which='ref_end')
            s0 = survey.s[first]
            s1 = survey.s[last] + survey.drift_length[last]
            if s1 == s0:
                frames[key] = self._reference @ start
            elif all(
                np.array_equal(start.E_matrix, survey.get_frame(i, which=which).E_matrix)
                for i in range(first, last + 1) for which in ('ref_start', 'ref_end')
            ):
                start.XYZ[:] = .5 * (start.XYZ + end.XYZ)
                frames[key] = self._reference @ start
            else:
                curved[key] = .5 * (s0 + s1)

        frames, curved = {}, {}
        for at in dict.fromkeys(references):
            kind, value = ('element', at) if isinstance(at, str) else (at[0], at[1])
            if kind == 'element':
                name, anchor = parse_anchor_spec(value, default_anchor='start')
                index = index_of(name)
                if anchor == 'start':
                    frames[at] = self._reference @ survey.get_frame(index, which='ref_start')
                elif anchor == 'end':
                    frames[at] = self._reference @ survey.get_frame(index, which='ref_end')
                else:
                    centre(at, index, index)
            elif kind == 'span':
                indices = sorted(index_of(name) for name in value)
                try:
                    _, wrapped = _ring_span(survey, indices)
                except ValueError as error:
                    raise ValueError(f'{", ".join(value)}: {error}') from None
                if wrapped is not None:
                    # Across the survey origin: sample the wrapped mid-s on the reference path.
                    curved[at] = wrapped
                    continue
                centre(at, indices[0], indices[-1])
            elif kind == 's':
                if not survey.s[0] <= value <= survey.s[-1]:
                    raise ValueError(
                        f'Position s = {value} m lies outside the line '
                        f'[{survey.s[0]}, {survey.s[-1]}] m'
                    )
                curved[at] = value
            else:
                raise ValueError(f'Unknown survey reference {at!r}')

        if curved:
            # Reuse the aperture reference-path interpolation, sampling all
            # requested positions at once rather than a temporary line per body.
            from ..aperture.structures import SurveyData

            ordered = sorted(curved.items(), key=lambda item: item[1])
            data = SurveyData.from_survey_table(survey, self.line)
            poses = data.resample([s for _, s in ordered]).pose.to_nplike()
            for (at, _), matrix in zip(ordered, poses):
                frames[at] = self._reference @ Frame(matrix)
        return frames

    def _candidates(self, elements, *, survey=None):
        if self._element_names is not None:
            self.manager._check_aliases()
            self._check()
        names = (elements,) if isinstance(elements, str) else tuple(elements)
        if not names or len(set(names)) != len(names):
            raise ValueError('Select nonempty unique element names')
        line = self.line
        if any(isinstance(element, Replica) for element in line._elements):
            raise ValueError(
                'Mechanics reference geometry does not support replicas on the bound line'
            )
        line_elements = line.element_dict
        for element in line._elements:
            if isinstance(element, _SliceBase):
                _resolved_slice_parent(element, line_elements)
            elif hasattr(element, 'weight') and hasattr(element, '_parent'):
                raise ValueError(
                    'Mechanics reference geometry does not support custom slices'
                )
        if (
            not self._has_attachments
            and not self._reference_is_explicit
            and any(
                v is not self and (v._has_attachments or v._pipes is not None)
                for v in self.manager._line_views.values()
            )
        ):
            raise ValueError(
                'Set an explicit survey reference frame before attaching a second line'
            )
        order = {}
        counts = {}
        for index, name in enumerate(line.element_names):
            order.setdefault(name, index)
            counts[name] = counts.get(name, 0) + 1
        elements_by_id = self.manager._alias_counts(
            line.element_dict[name] for name in names if name in order
        )
        charts = {name: section['body'] for section in self._sections.values()
                  for name in section['members']}
        generated = self._section_boundary_names()
        alignment_refs = set()
        for name in names:
            if counts.get(name, 0) != 1 or name in self._attachments:
                raise ValueError(
                    f'{name}: unknown, repeated or already attached occurrence'
                )
            element = line.element_dict[name]
            if name in generated:
                raise ValueError('Generated rigid-section boundary maps cannot be attached')
            if self._pipes is not None and getattr(element, 'installed_pipe_name', None):
                raise ValueError(
                    'Pipe-derived limits are frozen sections; generate fresh '
                    'limits from get_aperture(time_s=...) instead of attaching them'
                )
            if name in self._reference_inputs and not np.array_equal(
                _values(element), self._reference_inputs[name]
            ):
                raise ValueError(
                    f'{name}: adopted reference input changed; adopt again before attaching'
                )
            if (
                not getattr(element, 'allow_rot_and_shift', False)
                or isinstance(element, (Replica, _SliceBase))
            ):
                raise ValueError(
                    f'{name}: first lowering supports unsliced alignment-capable elements'
                )
            if elements_by_id.get(id(element), 0) != 1:
                raise ValueError(
                    f'{name}: shared/repeated element objects require an occurrence-buffer lowering'
                )
            for field in _FIELDS:
                alignment_refs.add(getattr(line.env.ref[name], field))
                if (
                    hasattr(element, field)
                    and getattr(getattr(line.env.ref[name], field), '_expr', None)
                    is not None
                ):
                    raise ValueError(
                        f'{name}.{field}: expression-driven alignment is not supported by numeric lowering'
                    )
        _check_alignment_consumers(line.env.ref_manager, alignment_refs)
        if survey is None:
            survey = self._nominal_survey(include_element_frames=True, reverse=False)
        elif callable(survey):
            survey = survey()
        output = []
        selected_names = set(names)
        for name in order:
            if name not in selected_names:
                continue
            element = line.element_dict[name]
            output.append(
                dict(
                    element=name,
                    ref_start=(
                        self._reference @ survey.get_frame(name, which='ref_start')
                    ).matrix,
                    ref_end=(
                        self._reference @ survey.get_frame(name, which='ref_end')
                    ).matrix,
                    base_element=(
                        self._reference @ survey.get_frame(name, which='elem_start')
                    ).matrix,
                    base_element_end=(
                        self._reference @ survey.get_frame(name, which='elem_end')
                    ).matrix,
                    baseline=_values(element),
                    last_written=_values(element),
                    geometry=_geometry(element),
                    object_id=id(element),
                )
            )
        for candidate in output:
            if candidate['element'] in charts:
                candidate['chart_body'] = charts[candidate['element']]
        return output

    def _install_candidates(self, candidates):
        line = self.line
        self._capture_sequence()
        self._attachments.update((c['element'], c) for c in candidates)
        # Effective element fields are owned until explicit restoration/clear.
        # Losing an anonymous line must not discard the only baseline record.
        self._bound_line = line

    def _capture_sequence(self):
        # World frames derived from the survey are valid only for this sequence.
        if self._element_names is None:
            names = tuple(self.line.element_names)
            geometry = self._geometry_signature()
            self._element_names = names
            self._line_geometry = geometry

    def _restore_sequence(self, names, *, geometry_digest=None):
        # A saved ring may be loaded cycled; anything else fails the usual check.
        if self._element_names is None:
            # Surveying binds native slice parents, which the signature reads.
            self.line.survey(include_element_frames=True, reverse=False)
        current = tuple(self.line.element_names)
        geometry = self._geometry_signature()
        first = current.index(names[0]) if names and current.count(names[0]) == 1 else 0
        self._element_names = tuple(names)
        self._line_geometry = geometry[first:] + geometry[:first]
        if geometry_digest is not None and (
            _reference_geometry_digest(self._line_geometry) != geometry_digest
        ):
            raise ValueError('Stored mechanics line reference geometry changed')
        self._check(allow_built_aperture=True)

    def _check_legacy_attachment_frames(self, attachments):
        """Validate reference charts in older snapshots that lack a path digest."""
        from ..aperture.aperture import _survey_is_closed

        survey = self._nominal_survey(include_element_frames=True, reverse=False)
        # A valid cycle can move the closure mismatch to another seam. Legacy
        # data do not identify the original seam, so compare the reference frames
        # on the surveyed turn and, if closed, one turn either side.
        origins = [self._reference]
        if _survey_is_closed(survey):
            closure = survey.get_frame(-1)
            origins.extend((self._reference @ closure,
                            self._reference @ closure.inverse()))
        # At long distances the origin transform and survey propagation carry
        # rounding at the scale of the world positions, not of local offsets.
        scale = max(1., float(survey.s[-1]), np.linalg.norm(self._reference.XYZ))
        position_atol = 64 * np.finfo(float).eps * scale
        rotation_atol = 1e-12
        def agrees(stored, frame):
            return (
                stored.shape == (4, 4)
                and np.array_equal(stored[3], [0., 0., 0., 1.])
                and np.allclose(stored[:3, :3], frame.E_matrix, rtol=0., atol=rotation_atol)
                and np.allclose(stored[:3, 3], frame.XYZ, rtol=0., atol=position_atol)
            )

        for attachment in attachments:
            name = attachment['element']
            endpoints = [(np.asarray(attachment[which], dtype=float),
                          survey.get_frame(name, which=which))
                         for which in ('ref_start', 'ref_end') if which in attachment]
            if not any(all(agrees(stored, origin @ reference)
                           for stored, reference in endpoints) for origin in origins):
                raise ValueError(f'{name}: stored mechanics line reference geometry changed')

    def _follow_cycle(self):
        """Keep world frames when a closed ring was only cycled to a new start.

        The survey origin moves to the new first element; rebasing the line
        reference by the inverse survey frame of the former first element
        leaves every stored world frame unchanged. Only the turn boundary
        moves. The ring's own closure mismatch moves with the seam.
        """
        from ..aperture.aperture import _survey_is_closed

        old, new = self._element_names, tuple(self.line.element_names)
        n = len(old)
        if len(new) != n or self._pipes is not None or new.count(old[0]) != 1:
            return False
        first = new.index(old[0])
        shift = (n - first) % n
        geometry = self._geometry_signature()
        if (new != old[shift:] + old[:shift]
                or geometry != self._line_geometry[shift:] + self._line_geometry[:shift]):
            return False
        occurrences = None
        for section in self._sections.values():
            boundaries = section['boundary_names']
            indices = [new.index(name) for name in boundaries]
            if indices != sorted(indices):
                return False
            if occurrences is None:
                occurrences = list(self.line.get_table().name)
            # As for aperture placements, an occurrence name is its current
            # ordinal; a cycle that renumbers a section member needs a rebuild.
            if occurrences[indices[1] + 1:indices[2]] != list(section['members']):
                raise ValueError(
                    f"{section['body']}: line cycle renumbers repeated occurrences "
                    'inside its rigid section; clear and rebuild the section')
        survey = self._nominal_survey(include_element_frames=True, reverse=False)
        if not _survey_is_closed(survey):
            return False
        self._reference = self._reference @ survey.get_frame(first, which='ref_start').inverse()
        self._element_names = new
        self._line_geometry = geometry
        self._runtime = None
        self.manager._revision += 1
        return True

    def _geometry_signature(self):
        elements = self.line.element_dict
        geometry = []
        generated = self._section_boundary_names()
        for name in self.line.element_names:
            element = elements[name]
            if isinstance(element, Replica):
                raise ValueError('Line reference geometry changed: replica introduced')
            if name in generated:
                signature = ('mechanics_boundary', type(element), getattr(element, 'seq', None))
            else:
                signature = _reference_geometry(element)
            if isinstance(element, _SliceBase):
                signature += (_slice_reference_geometry(element, elements),)
            geometry.append((id(element), signature))
        return tuple(geometry)

    def validate(self):
        """Validate captured line geometry and alignment ownership explicitly.

        Geometry expressions remain live and are read at attachment. Changing
        their evaluated lengths/angles invalidates the captured survey; rebuild
        the bindings. Strength-only changes need no geometry rebuild. Prepared
        tracking validates at entry and after arbitrary callbacks.
        """
        self.manager._check_aliases()
        self._check()
        return self

    def _check_prepared_geometry(self):
        """Reuse the validation plan, not the result of a previous check."""
        from .geometry_guard import GeometryGuard

        if self._runtime is not None:
            self._runtime.finish()
        guard = self._geometry_guard
        tracker_valid = self.line._has_valid_tracker()
        if (guard is not None and tracker_valid
                and guard.revision == self.manager._revision
                and guard.buffer is self.line.tracker._buffer
                and guard.names == tuple(self.line.element_names)):
            guard.check()
            return guard
        self._geometry_guard = None
        self.manager._check_aliases()
        self._check()
        if tracker_valid and self._element_names is not None:
            try:
                self._geometry_guard = GeometryGuard(self)
            except NotImplementedError:
                # Some custom geometry cannot be traced into scalar storage.
                # Keep full validation for that line.
                pass
        return self._geometry_guard

    def _prepared_point(self, backend, guard):
        """A cached native point plan, independent of the tracking source mode."""
        from .runtime import PreparedMechanics

        if backend not in ('auto', 'compiled', 'reference'):
            raise ValueError('Use auto, compiled or reference backend')
        if backend == 'reference':
            return None
        if not self._consumed_bodies():
            return None
        if guard is None:
            if backend == 'compiled':
                raise NotImplementedError('Prepared point evaluation requires a valid geometry guard')
            return None
        runtime = self._point_runtime
        if runtime is None or runtime.guard is not guard:
            try:
                runtime = PreparedMechanics(self, guard=guard, prepare_sources=False)
            except NotImplementedError:
                if backend == 'compiled':
                    raise
                return None
            self._point_runtime = runtime
        return runtime

    def _check(self, *, allow_built_aperture=False):
        # Explicit inspection inside a callback synchronizes one packed output,
        # rather than mistaking the prepared kernel's own writes for user edits.
        if self._runtime is not None:
            self._runtime.finish()
        if self._sections and not self.line.aperture.empty:
            raise ValueError('Rigid sections with installed pipe geometry require a separate frozen chart model')
        if self._pipes is not None:
            self._pipes.validate(complete=not allow_built_aperture)
        if (
            self._has_attachments
            and self.line.aperture.is_built
            and not allow_built_aperture
            and self._pipes is None
        ):
            raise ValueError(
                'Discard/rebuild the aperture survey model when applying mechanics; pipe-body coupling is not implemented yet'
            )
        if (
            self._element_names is not None
            and tuple(self.line.element_names) != self._element_names
            and not self._follow_cycle()
        ):
            raise ValueError(
                'Line sequence changed after mechanics used its survey; '
                'only a cycle of a closed ring outside rigid sections is followed'
            )
        if (
            self._line_geometry is not None
            and self._geometry_signature() != self._line_geometry
        ):
            raise ValueError(
                'Line reference geometry changed after attachment; rebuild survey bindings'
            )
        alignment_refs = set()
        for a in self._numeric_attachments():
            name = a['element']
            element = self.line.element_dict[name]
            if id(element) != a['object_id']:
                raise ValueError(f'{name}: attached element object was replaced')
            if 'geometry' in a and _geometry(element) != a['geometry']:
                raise ValueError(f'{name}: nominal geometry changed after attachment')
            fields = _attachment_fields(a)
            if not np.array_equal(_values(element, fields), a['last_written']):
                raise ValueError(
                    f'{name}: local alignment edited after attachment; restore/rebind explicitly'
                )
            for field in fields:
                alignment_refs.add(getattr(self.line.env.ref[name], field))
                if (
                    hasattr(element, field)
                    and getattr(getattr(self.line.env.ref[name], field), '_expr', None)
                    is not None
                ):
                    raise ValueError(
                        f'{name}.{field}: expression-driven alignment is not supported by numeric lowering'
                    )
        _check_alignment_consumers(self.line.env.ref_manager, alignment_refs)

    def _updates(self, poses, *, names=None, check=True):
        if check:
            self._check()
        updates = []
        for name in self._attachments if names is None else names:
            a = self._attachments[name]
            element = self.line.element_dict[name]
            body = self.manager[a['body']]
            deformation = poses._deformations[body.name]
            if 'chart_body' in a:
                from .local_deformations import relative_deformation

                chart = self.manager[a['chart_body']]
                if chart is body:
                    deformation = (np.zeros(3), np.zeros((3, 3)))
                else:
                    deformation = relative_deformation(
                        deformation, body._nominal,
                        poses._deformations[chart.name], chart._nominal)
            values = lower(a, body._nominal, deformation)
            updates.append((a, element, values))
            if name in self._solenoid_axes:
                axis = self._solenoid_axes[name]
                updates.append((axis, element, self._axis_values(axis, poses)))
        if names is None and self._sections:
            from .sections import boundary_values

            for section in self._sections.values():
                body = self.manager[section['body']]
                for a, values in zip(section['numeric'], boundary_values(
                        body, section, poses._deformations[body.name])):
                    updates.append((a, self.line.element_dict[a['element']], values))
        return updates

    @staticmethod
    def _axis_values(axis, poses):
        # The chart's common inherited motion cancels exactly. Work in the
        # axis body's local translation, without subtracting world frames.
        translation = poses._deformations.local[axis['body']][0][:2]
        if not np.any(translation):
            return axis['baseline'].copy()
        return axis['baseline'] + axis['projection'] @ translation

    def get_element_poses(self, *, time_s=0.0, time_series=None, disabled_sources=()):
        self._check()
        poses = self.manager.get_body_poses(
            time_s=time_s,
            time_series=time_series,
            disabled_sources=disabled_sources,
            bodies=tuple(dict.fromkeys(a['body'] for a in self._physical_attachments().values())),
        )
        return self._element_poses_from_bodies(poses)

    def _element_poses_from_bodies(self, poses):
        body_transforms = {}
        result = {}
        for name, attachment in self._physical_attachments().items():
            body = attachment['body']
            if body not in body_transforms:
                body_transforms[body] = poses[body] @ self.manager[body].nominal_frame.inverse()
            result[name] = body_transforms[body] @ Frame(attachment['base_element'])
        return result

    def read_bpm(
        self, name, *, time_s=0.0, time_series=None, beam_frame=None,
        disabled_sources=(), **coordinates
    ):
        """Project a nominal-frame beam ray into an attached pickup's moved frame."""
        self._check()
        from .observation import project_to_bpm
        from .local_deformations import entry_affine, rotation_increment

        if name not in self._attachments:
            raise ValueError('Attach the pickup Device to mechanics before reading it')
        attachment = self._attachments[name]
        body = self.manager[attachment['body']]
        deformation = self.manager._get_body_deformations(
            time_s=time_s, time_series=time_series, bodies=[body.name],
            disabled_sources=disabled_sources,
        )[body.name]
        shift, rotation = entry_affine(attachment, body._nominal, deformation)
        design_rotation = np.eye(3) + rotation_increment(psi=attachment['geometry'][-1])
        target = Frame.from_survey(shift, rotation @ design_rotation)
        if beam_frame is None:
            beam_frame = Frame()
        else:
            reference = attachment['ref_start']
            beam_frame = Frame.from_survey(
                reference[:3, :3].T @ (beam_frame.XYZ - reference[:3, 3]),
                reference[:3, :3].T @ beam_frame.matrix[:3, :3],
            )
        return project_to_bpm(beam_frame=beam_frame, bpm_frame=target, **coordinates)

    def get_table(self, *, time_s=None, time_series=None, disabled_sources=()):
        """Attached element occurrences, optionally with read-only world poses.

        Each attached element has its own row, even when several share a body.
        Native element types and prototypes are joined with the physical body
        name, kind and parent; they are not stored as body attributes.
        Unattached line elements are available in line.get_table().
        """
        from .tables import element_table

        return element_table(self, time_s=time_s, time_series=time_series,
                             disabled_sources=disabled_sources)

    def get_hierarchy_table(self, body=None):
        """Physical bodies and their attached line objects, in depth-first order.

        The full hierarchy includes the implicit fixed ground reference.
        Binding distinguishes bodies, tracking elements, field-axis bindings
        and installed pipes. Independent solenoid-axis bindings may refer to
        the same tracking element. The parent_index identifies a row of the
        complete table, or -1 for a root. Select body to show its subtree.
        """
        from .tables import hierarchy_table

        if isinstance(body, RigidBody):
            if self.manager.bodies.get(body.name) is not body:
                raise ValueError('Body must belong to this environment')
            body = body.name
        return hierarchy_table(self, body=body)

    def plot_hierarchy(self, *, body=None, ax=None):
        """Draw the mechanical hierarchy of this line without evaluating motion."""
        from .plotting import plot_hierarchy

        return plot_hierarchy(self.get_hierarchy_table(body=body), ax=ax)

    def get_connection_table(self, body=None):
        """Connections of this line's bodies and their ancestors; see mech.get_connection_table."""
        from .tables import connection_table

        if body is not None:
            return self.manager.get_connection_table(body)
        names = self.manager._body_closure(self._consumed_bodies())
        return connection_table(self.manager, None, names=names)

    def get_applied_table(self):
        """Read the element-entry frames currently installed on this line.

        This reads the lowered element fields without evaluating any source.
        last_applied_time_s is the latest mechanics update time, or the turn
        start for passage sampling. pose_time_s gives the time of each map.
        World display resolution is binary64.
        """
        self._check()
        survey = self.line.survey(include_element_frames=True)
        physical = self._physical_attachments()
        names = list(physical)
        poses = np.array([
            (self._reference @ survey.get_frame(name, which='elem_start')).matrix
            for name in names
        ]).reshape(-1, 4, 4)
        applied = self.last_applied_time_s
        times = np.full(len(names), np.nan if applied is None else applied)
        if names and self._last_applied_passage_speed is not None:
            times += survey['s', names] / self._last_applied_passage_speed
        data = dict(
            name=np.array(names, dtype=str),
            body=np.array([physical[name]['body'] for name in names], dtype=str),
            X=poses[:, 0, 3], Y=poses[:, 1, 3], Z=poses[:, 2, 3], pose=poses,
            pose_time_s=times,
        )
        return Table(dict(data, last_applied_time_s=self.last_applied_time_s,
                          disabled_sources=self._last_applied_source_mask),
                     col_names=list(data), sep_count='::::')

    def get_alignment_table(self):
        """Original element-local versus current effective alignment fields.

        Body settings (manager.get_table) are deliberate girder alignment;
        computed source tables are vibration inputs. These are distinct inputs,
        composed as rigid transforms. Differences of Euler angles are not an
        exact additive contribution decomposition. Design rot_s_rad is shown
        separately and is never changed by the numeric mechanics lowering.
        """
        names = list(self._attachments)
        data = dict(
            name=np.array(names),
            body=np.array([self._attachments[n]['body'] for n in names]),
        )
        for index, field in enumerate(_FIELDS):
            data['local_' + field] = np.array(
                [self._attachments[n]['baseline'][index] for n in names]
            )
            data['effective_' + field] = np.array(
                [getattr(self.line.element_dict[n], field) for n in names]
            )
        data['design_rot_s_rad'] = np.array(
            [self.line.element_dict[n].rot_s_rad for n in names]
        )
        return Table(data)

    def get_solenoid_axis_table(self, *, time_s=None, time_series=None,
                                disabled_sources=()):
        """Inspect adopted and effective local x0/y0 [m] for field-axis groups.

        With no time, inspect the installed buffer values. At explicit time
        sample the relative axis sources without changing any field. The
        ordinary get_table() continues to describe the whole tracking chart.
        """
        if time_s is None and time_series is not None:
            raise ValueError('Supply time_s when requesting an axis pose table')
        disabled_sources = self.manager._source_mask(disabled_sources)
        self._check()
        names = list(self._solenoid_axes)
        axes = list(self._solenoid_axes.values())
        baseline = np.array([a['baseline'] for a in axes]).reshape(-1, 2)
        if time_s is None:
            values = np.array([a['last_written'] for a in axes]).reshape(-1, 2)
        else:
            poses = self.manager.get_body_poses(
                time_s=time_s, time_series=time_series,
                disabled_sources=disabled_sources,
                bodies=tuple(dict.fromkeys(a['body'] for a in axes)),
            )
            values = np.array([self._axis_values(a, poses) for a in axes]).reshape(-1, 2)
        return Table(dict(
            name=np.array(names, dtype=str),
            chart_body=np.array([a['chart_body'] for a in axes], dtype=str),
            axis_body=np.array([a['body'] for a in axes], dtype=str),
            local_x0=baseline[:, 0], local_y0=baseline[:, 1],
            effective_x0=values[:, 0], effective_y0=values[:, 1],
        ))
