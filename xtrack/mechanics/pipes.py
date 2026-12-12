# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Installed-pipe ownership and explicit frozen-time aperture geometry.

The line aperture remains the adopted reference model. A requested aperture
view owns its placements and derived bounds; it does not change the line or
turn extracted polygons into live tracking apertures. In particular, pitch and
yaw require new intersections with the reference survey planes.
"""

from copy import deepcopy
from contextlib import contextmanager
from types import MappingProxyType
import hashlib
import json

import numpy as np
from xobjects import JEncoder

from ..survey import Frame
from ..table import Table
from ..aperture.aperture import LineAperture
from ..beam_elements.limit_polygon import LimitPolygon
from .local_deformations import inherit
from .motion import frozen_array


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, cls=JEncoder, sort_keys=True, separators=(',', ':')).encode()
    ).digest()


def _geometry_data(aperture):
    data = aperture.to_dict()
    data.pop('halo_params', None)
    return data


def _used_shape_definitions(environment, pipe_names):
    """Fingerprint only shapes reachable from this line's placements."""
    pipes = {name: environment.pipes[name].raw for name in pipe_names}
    profile_names = environment.profiles.keys()
    profile_slots = {
        int(position.profile_index): profile_names[position.profile_index]
        for pipe in pipes.values()
        for position in pipe.positions
    }
    return dict(
        pipes={name: pipe._to_dict() for name, pipe in pipes.items()},
        profiles={
            name: environment.profiles[name].raw._to_dict()
            for name in set(profile_slots.values())
        },
        # A profile index addresses an ordered slot in the packed environment.
        profile_slots=profile_slots,
    )


class _PackedPipeValidation:
    """Compare adopted geometry storage without rebuilding its JSON representation.

    Placement and pipe structs contain inline arrays. Profile shape unions
    contain references, so capture the referenced shapes separately. Fall back
    to the logical fingerprint when the packed representation changes (e.g.
    after a relocation or a rebuild with identical definitions).
    """

    def __init__(self, aperture, environment, pipe_names, profile_names):
        self.aperture = aperture
        self.environment = environment
        self.model = aperture._model
        self.struct = environment._struct
        self.metadata = self._metadata()
        objects = [self.model]
        objects.extend(environment.pipes[name].raw for name in sorted(pipe_names))
        for name in sorted(profile_names):
            profile = environment.profiles[name].raw
            objects.extend((profile, profile.shape))
        self.storage = []
        for obj in objects:
            buffer, offset, size = obj._buffer, obj._offset, obj._size
            self.storage.append((buffer, offset, size,
                                 bytes(buffer.to_bytearray(offset, size))))

    def _metadata(self):
        aperture, environment = self.aperture, self.environment
        model, struct = aperture._model, environment._struct
        return (id(model._buffer), model._offset, id(struct._buffer), struct._offset,
                tuple(model.pipe_position_names),
                tuple(environment._pipe_name_to_index.items()),
                tuple(environment._profile_name_to_index.items()),
                aperture.num_profile_points, aperture.s_tol)

    def matches(self, aperture, environment):
        return (aperture is self.aperture and environment is self.environment
                and aperture._model is self.model and environment._struct is self.struct
                and self._metadata() == self.metadata
                and all(bytes(buffer.to_bytearray(offset, size)) == expected
                        for buffer, offset, size, expected in self.storage))


class _ProfileCoverage:
    """Admit profile planes with a bracketed reference-path intersection.

    The existing aperture bounds kernel assumes finite survey intersections.
    Reject outside/unbracketed planes before entering it. This conservative
    check can reject a large curved excursion whose crossings both lie inside
    one survey segment; it does not infer an extrapolated chamber.
    """

    def __init__(self, aperture, survey):
        self.path = np.column_stack((survey.X, survey.Y, survey.Z))
        indices = {name: index for index, name in enumerate(survey.name)}
        self.names, placement, surveys, profiles, windows = [], [], [], [], []
        reference = []
        for position in aperture.pipe_positions:
            reference.append(np.array(position.transformation, dtype=float))
            index = indices[position.survey_reference_name]
            frame = survey.get_frame(index).matrix
            for profile in position.pipe:
                placement.append(len(self.names))
                surveys.append(frame)
                profiles.append(profile.get_transform())
                # Most installed profiles sit at or just beside their survey
                # anchor; repeated end points add no bracketing segment.
                windows.append(np.clip(np.arange(index - 2, index + 4), 0, len(self.path) - 1))
            self.names.append(position.name)
        self.index = {name: index for index, name in enumerate(self.names)}
        self.reference = np.array(reference).reshape(-1, 4, 4)
        self._placement = np.array(placement, dtype=int)
        self._survey = np.array(surveys).reshape(-1, 4, 4)
        self._profile = np.array(profiles).reshape(-1, 4, 4)
        self._window = np.array(windows, dtype=int).reshape(-1, 6)

    @staticmethod
    def _crossings(points, frames):
        distance = ((points - frames[:, None, :3, 3]) * frames[:, None, :3, 2]).sum(axis=-1)
        left, right = distance[:, :-1], distance[:, 1:]
        crosses = (left <= 1e-10) & (right >= -1e-10) | (right <= 1e-10) & (
            left >= -1e-10
        )
        return crosses & (np.abs(right - left) > 1e-12)

    def check(self, transforms, placements=None):
        """Check placement transforms (in names order), optionally a subset."""
        from .model import _check_rigid_transforms

        _check_rigid_transforms(transforms if placements is None else transforms[placements])
        rows = (np.arange(len(self._placement)) if placements is None
                else np.flatnonzero(np.isin(self._placement, placements)))
        frames = self._survey[rows] @ transforms[self._placement[rows]] @ self._profile[rows]
        nearby = np.any(self._crossings(self.path[self._window[rows]], frames), axis=1)
        # The window only orders the search: a plane passes if any reference
        # path segment brackets it. Keep the last bracketing segment's window.
        for row in np.flatnonzero(~nearby):
            crossings = self._crossings(self.path[None], frames[row:row + 1])[0]
            if not np.any(crossings):
                raise ValueError(
                    f'{self.names[self._placement[rows[row]]]}: profile plane has no '
                    'bracketed survey intersection; pipe motion outside the '
                    'reference path cannot be extrapolated'
                )
            segment = int(np.argmax(crossings))
            self._window[rows[row]] = np.clip(
                np.arange(segment - 2, segment + 4), 0, len(self.path) - 1)


def _cut_batches(points):
    """Bound temporary arrays independently of the number of survey cuts."""
    batch_size = max(1, 256_000 // max(points.shape[1], 1))
    for start in range(0, len(points), batch_size):
        yield slice(start, start+batch_size)


def _limit_normals(points):
    """Unit edge normals of (limits, vertices, 2) arrays, as LimitPolygon sets them."""
    normal_x = np.empty(points.shape[:2], dtype=points.dtype)
    normal_y = np.empty_like(normal_x)
    for batch in _cut_batches(points):
        chunk = points[batch]
        x = np.concatenate((chunk[..., 0], chunk[:, :1, 0]), axis=1)
        y = np.concatenate((chunk[..., 1], chunk[:, :1, 1]), axis=1)
        nx, ny = -np.diff(y, axis=1), np.diff(x, axis=1)
        area = -0.5 * np.sum((y[:, 1:] + y[:, :-1]) * (x[:, 1:] - x[:, :-1]), axis=1)
        nx[area < 0] = -nx[area < 0]
        ny[area < 0] = -ny[area < 0]
        norm = np.sqrt(nx**2 + ny**2)
        np.divide(nx, norm, out=normal_x[batch])
        np.divide(ny, norm, out=normal_y[batch])
    return normal_x, normal_y

class _FrozenPipeAperture(LineAperture):
    """Frozen geometry with explicit admission of sampled tracking checks."""

    def __init__(self, line, *, context, definitions):
        from ..environment import Environment

        super().__init__(line, context=context, with_progress=False)
        self._geometry_env = Environment()
        self._geometry_env.aperture.from_dict(definitions, context=context)

    @property
    def _aperture_environment(self):
        return self._geometry_env.aperture

    def _limit_polygons_at_s(self, s_positions, *, prepared=None):
        """Checked open cut polygons (positions, vertices, 2) and placement names."""
        if np.iscomplexobj(s_positions):
            raise ValueError('Aperture check positions must be real')
        positions = np.asarray(s_positions, dtype=float)
        if positions.ndim != 1 or not np.all(np.isfinite(positions)):
            raise ValueError('Use finite one-dimensional aperture check positions')
        if not len(positions):
            return positions, np.zeros((0, 0, 2)), []
        candidates = list(self._pipe_candidates_at_s(positions))
        for s, pipes in zip(positions, candidates):
            if not pipes:
                raise ValueError(f'No installed pipe covers aperture check s={s:g} m')
        sections = (self.get_cross_sections_at_s(positions) if prepared is None
                    else prepared.evaluate())
        # The native table already carries a dense (cuts, vertices, 2)
        # column. Retain its view and bound validation scratch by cut batches.
        points = np.asarray(sections.cross_section)[:, :-1]
        if points.shape[1] < 3:
            raise ValueError(f'Nonfinite or degenerate aperture check at s={positions[0]:g} m')
        for batch in _cut_batches(points):
            chunk = points[batch]
            edges = np.roll(chunk, -1, axis=1) - chunk
            centred = chunk - chunk[:, :1]
            area = np.sum(centred[..., 0] * edges[..., 1] - centred[..., 1] * edges[..., 0], axis=1)
            bad = (
                ~np.all(np.isfinite(chunk), axis=(1, 2))
                | ~np.isfinite(area)
                | (area == 0.)
                # LimitPolygon also requires nonzero rounded edge lengths.
                | np.any(np.sqrt(np.sum(edges**2, axis=2)) == 0., axis=1)
            )
            if np.any(bad):
                s = positions[batch][np.argmax(bad)]
                raise ValueError(f'Nonfinite or degenerate aperture check at s={s:g} m')
        return positions, points, [self._installed_pipe_name(pipes) for pipes in candidates]

    def get_limit_elements_at_s(self, s_positions):
        positions, points, names = self._limit_polygons_at_s(s_positions)
        limits = {}
        for s, vertices, name in zip(positions, points, names):
            limit = LimitPolygon(x_vertices=vertices[:, 0], y_vertices=vertices[:, 1])
            limit.installed_pipe_name = name
            limits[s] = limit
        return limits


class ApertureLimits:
    """Tracking limits at fixed s positions [m], rewritten in place per freeze.

    Insert elements (a mapping from s to LimitPolygon) into a tracking line
    once. Each freeze_at(..., aperture_limits=limits) recomputes the fixed
    survey cuts for that frozen pose and overwrites the vertices and normals
    of the same elements; aperture is the matching view, also updated in
    place. They start at the installed reference geometry (time_s None).
    The aperture's geometry is owned by the limits. Edit the mechanical pose
    and freeze again to change it. A rejected geometry refresh leaves the
    last applied aperture and tracking limits available for a later retry.
    """

    _survey_columns = ('name', 's', 'XYZ', 'E_matrix')

    def __init__(self, bindings, s_positions):
        self._bindings = bindings
        self._failed = False
        transforms = bindings.reference_transforms
        self.aperture = bindings._new_aperture(transforms)
        positions, points, names = self.aperture._limit_polygons_at_s(s_positions)
        if len(np.unique(positions)) != len(positions):
            raise ValueError('Use distinct aperture check positions')
        self._s = frozen_array(positions)
        self._prepared_cuts = (self.aperture.prepare_cross_sections_at_s(self.s)
                               if hasattr(self.aperture, 'prepare_cross_sections_at_s') else None)
        elements = {}
        for s, vertices, name in zip(positions, points, names):
            limit = LimitPolygon(x_vertices=vertices[:, 0], y_vertices=vertices[:, 1])
            limit.installed_pipe_name = name
            elements[s] = limit
        self.elements = MappingProxyType(elements)
        order = [bindings.coverage.index[name] for name in self.aperture._model.pipe_position_names]
        self._model_index = np.empty(len(order), dtype=int)
        self._model_index[order] = np.arange(len(order))
        self._last_transforms = transforms.copy()
        self._points = points
        self._normals = _limit_normals(points)
        self._names = names
        self._survey_geometry = tuple(
            self.aperture.survey[key].copy() for key in self._survey_columns)
        self._geometry = self._capture_geometry()
        self.time_s = self.pose_time_s = None

    @property
    def s(self):
        """Immutable longitudinal cut positions [m]."""
        return self._s

    def _geometry_state(self):
        aperture = self.aperture
        return (aperture.context, aperture.is_ring, aperture._is_ring_setting,
                id(aperture.survey), id(aperture._survey_data),
                id(aperture._aperture_bounds), id(aperture._profile_polygons))

    def _capture_geometry(self):
        environment = self.aperture._aperture_environment
        return (self._geometry_state(), _PackedPipeValidation(
            self.aperture, environment, environment.pipes.keys(), environment.profiles.keys()))

    def _write_transforms(self, transforms, changed):
        positions = self.aperture._model.pipe_positions
        context = self.aperture.context
        for index in changed:
            positions[int(self._model_index[index])].transformation.to_nplike()[:] = (
                context.nparray_to_context_array(transforms[index]))

    def _check_geometry(self):
        if self._failed:
            raise ValueError(
                'A previous aperture update could not be restored; create new aperture limits')
        state, packed = self._geometry
        if (state != self._geometry_state()
                or not packed.matches(self.aperture, self.aperture._aperture_environment)
                or any(not np.array_equal(self.aperture.survey[key], expected)
                       for key, expected in zip(self._survey_columns, self._survey_geometry))):
            raise ValueError('Persistent aperture geometry was edited; restore it or create new limits')

    @contextmanager
    def _stage_geometry(self, deformations, poses):
        self._check_geometry()
        bindings = self._bindings
        transforms, moving = bindings._transforms(deformations, poses=poses)
        changed = moving[np.any(transforms[moving] != self._last_transforms[moving],
                                axis=(1, 2))]
        if not len(changed):
            yield self._points, self._normals, self._names
            return

        bindings.coverage.check(transforms, changed)
        aperture = self.aperture
        # Native refresh publishes replacement derived arrays. Keep the old
        # references and journal only the packed placement transforms that
        # can change. The cut computation can still reject the new bounds.
        previous = aperture.__dict__.copy()
        try:
            if hasattr(aperture, 'update_placement_transforms'):
                aperture.update_placement_transforms({
                    bindings.coverage.names[index]: transforms[index] for index in changed})
            else:
                self._write_transforms(transforms, changed)
                # Keep old bounds available for rollback even on releases
                # that reuse an existing allocation during a rebuild.
                aperture._aperture_bounds = None
                aperture.build_model()
            if self._prepared_cuts is None:
                _, points, names = aperture._limit_polygons_at_s(self.s)
            else:
                _, points, names = aperture._limit_polygons_at_s(
                    self.s, prepared=self._prepared_cuts)
            normals = _limit_normals(points)
            geometry = self._capture_geometry()
            yield points, normals, names
        except BaseException as error:
            aperture.__dict__.clear()
            aperture.__dict__.update(previous)
            try:
                self._write_transforms(self._last_transforms, changed)
            except BaseException as rollback_error:
                self._failed = True
                raise rollback_error from error
            raise

        self._points, self._normals, self._names = points, normals, names
        self._last_transforms, self._geometry = transforms, geometry

    def _write_limits(self, points, normals, names):
        normal_x, normal_y = normals
        # Limits are public numeric objects; restore their values even if the
        # geometry is unchanged (a consumer may have edited a limit directly).
        for limit, vertices, nx, ny, name in zip(
            self.elements.values(), points, normal_x, normal_y, names
        ):
            for field, values in (('x_vertices', vertices[:, 0]), ('y_vertices', vertices[:, 1]),
                                  ('x_normal', nx), ('y_normal', ny)):
                getattr(limit, field)[:] = limit._buffer.context.nparray_to_context_array(values)
            limit.installed_pipe_name = name

    def _update(self, time_s, pose_time_s, deformations, query_kind, *, poses=None):
        with self._stage_geometry(deformations, poses) as (points, normals, names):
            try:
                self._write_limits(points, normals, names)
            except BaseException as error:
                try:
                    self._write_limits(self._points, self._normals, self._names)
                except BaseException as rollback_error:
                    self._failed = True
                    raise rollback_error from error
                raise
        self.aperture.mechanics_time_s = self.time_s = float(time_s)
        self.aperture.mechanics_pose_time_s = self.pose_time_s = float(pose_time_s)
        self.aperture.mechanics_query_kind = query_kind


class PipeBindings:
    """Private reference geometry for installed placements on one line."""

    def __init__(self, view):
        self.view = view
        aperture = view.line.aperture
        survey = view.line.survey()
        if aperture.is_built and any(
            not np.array_equal(
                getattr(aperture.survey, column), getattr(survey, column)
            )
            for column in ('name', 's', 'XYZ', 'E_matrix')
        ):
            raise ValueError(
                'Aperture survey is stale; discard/rebuild it before attaching pipes'
            )
        self.coverage = _ProfileCoverage(aperture, survey)
        self.coverage.check(self.coverage.reference)
        # Packed placements can have been edited since the last bounds build.
        # Capture a coherent reference, including fresh derived geometry.
        aperture.build_model()
        self.aperture = aperture
        self.line_data = deepcopy(aperture.to_dict())
        self.line_digest = _digest(_geometry_data(aperture))
        self.pipe_names = frozenset(
            item['pipe'] for item in self.line_data['pipe_positions']
        )
        shapes = _used_shape_definitions(view.line.env.aperture, self.pipe_names)
        self.environment_digest = _digest(shapes)
        self._packed_validation = _PackedPipeValidation(
            aperture, view.line.env.aperture, self.pipe_names, shapes['profiles'])
        slots = sorted(shapes['profile_slots'])
        profile_names = [shapes['profile_slots'][slot] for slot in slots]
        indices = {slot: index for index, slot in enumerate(slots)}
        pipes = []
        pipe_names = sorted(self.pipe_names)
        for name in pipe_names:
            pipe = deepcopy(shapes['pipes'][name])
            for position in pipe['positions']:
                position['profile_index'] = indices[position['profile_index']]
            pipes.append(pipe)
        self._frozen_definitions = dict(
            pipe_names=pipe_names, pipes=pipes, profile_names=profile_names,
            profiles=deepcopy([shapes['profiles'][name] for name in profile_names]),
        )
        self.owners = {}
        self.references = {}
        for position in self.line_data['pipe_positions']:
            name = position['name']
            survey = aperture.survey.get_frame(position['survey_reference_name'])
            transform = aperture.pipe_positions[name].transformation.copy()
            world = view.reference_frame @ survey @ Frame(transform)
            self.references[name] = (transform, world.matrix)
        self.reference_transforms = np.array(
            [self.references[name][0] for name in self.coverage.names]).reshape(-1, 4, 4)
        self.reference_transforms.flags.writeable = False

    def validate(self, *, complete=True):
        aperture = self.view.line.aperture
        environment = self.view.line.env.aperture
        message = ('Adopted pipe geometry changed; clear/rebind pipe mechanics '
                   'before editing aperture definitions or placements')
        if aperture is not self.aperture or not aperture.is_built:
            raise ValueError(message)
        if not self._packed_validation.matches(aperture, environment):
            if _digest(_geometry_data(aperture)) != self.line_digest:
                raise ValueError(message)
            shapes = _used_shape_definitions(environment, self.pipe_names)
            if _digest(shapes) != self.environment_digest:
                raise ValueError(message)
            self._packed_validation = _PackedPipeValidation(
                aperture, environment, self.pipe_names, shapes['profiles'])
        for name in self.view._attachments:
            if getattr(self.view.line.element_dict[name], 'installed_pipe_name', None):
                raise ValueError(
                    'Pipe-derived limits are frozen sections; do not attach '
                    'them mechanically when declaring pipe ownership. '
                    'Generate fresh limits from get_aperture(time_s=...)'
                )
        if complete and self.owners.keys() != self.references.keys():
            missing = sorted(self.references.keys() - self.owners.keys())
            raise ValueError(
                f'Declare mechanics ownership for every installed pipe, '
                f'including fixed pipes (body=None); missing: {missing}'
            )

    def attach(self, assignments):
        self.validate(complete=False)
        for name, body in assignments.items():
            if name not in self.references:
                raise KeyError(f'Unknown installed pipe placement {name!r}')
            if name in self.owners:
                raise ValueError(f'{name}: pipe ownership is already declared')
            if body is not None and len(self.aperture.pipe_positions[name].pipe) < 2:
                raise ValueError(
                    'A body-owned finite pipe requires at least two profiles; '
                    'a single projected profile is not an extruded chamber'
                )
        self.owners.update(assignments)

    @property
    def bodies(self):
        return {body for body in self.owners.values() if body is not None}

    def _deformations(self, time_s, time_series, disabled_sources, applied_history):
        if np.iscomplexobj(time_s):
            raise ValueError('Pipe pose time must be real seconds')
        needed = self.view.manager._body_closure(self.bodies)
        source_values = None
        if applied_history is None:
            disabled_sources = self.view.manager._source_mask(disabled_sources)
        else:
            from .applied_history import AppliedSourceHistory

            if not isinstance(applied_history, AppliedSourceHistory):
                raise TypeError('Supply an immutable applied source history snapshot')
            time_s, time_series, disabled_sources, source_values = applied_history._resolve(
                self.view.manager, self.bodies, time_s, time_series, disabled_sources
            )
        required = {
            name
            for name, binding in self.view.manager.sources.items()
            if binding.live
            and name not in disabled_sources
            and needed.intersection(binding.targets)
        }
        if required.difference(source_values or {}):
            raise ValueError(
                'Frozen pipe geometry requires an applied history covering all relevant live inputs'
            )
        deformations = self.view.manager._get_body_deformations(
            time_s=time_s,
            time_series=time_series,
            disabled_sources=disabled_sources,
            bodies=self.bodies,
            _source_values=source_values,
        )
        return time_s, deformations

    def _pose(self, name, deformations):
        reference, world = self.references[name]
        body_name = self.owners[name]
        if body_name is None:
            return reference.copy(), world.copy(), np.zeros(3)
        body = self.view.manager[body_name]
        translation, increment = inherit(deformations[body_name], body._nominal, world)
        # Retain local increments; never recover nanometres by subtracting
        # two world positions. The reference placement is already included.
        moved = reference.copy()
        moved[:3, 3] += reference[:3, :3] @ translation
        moved[:3, :3] += reference[:3, :3] @ increment
        total = world.copy()
        displacement = world[:3, :3] @ translation
        total[:3, 3] += displacement
        total[:3, :3] += world[:3, :3] @ increment
        return moved, total, displacement

    def get_table(
        self,
        *,
        time_s=None,
        time_series=None,
        disabled_sources=None,
        applied_history=None,
        _resolved=None,
        _poses=None,
    ):
        names = list(self.owners)
        by_name = {item['name']: item for item in self.line_data['pipe_positions']}
        if time_s is None:
            query_kind = 'configuration'
        elif _resolved is not None:
            query_kind = _resolved[2]
        else:
            query_kind = 'prescribed_pose' if applied_history is None else 'applied_history'
        data = dict(
            name=np.array(names, dtype=str),
            pipe=np.array([by_name[name]['pipe'] for name in names], dtype=str),
            body=np.array([self.owners[name] or '' for name in names], dtype=str),
            motion=np.array(
                ['fixed' if self.owners[name] is None else 'body' for name in names]
            ),
            survey_reference=np.array(
                [by_name[name]['survey_reference_name'] for name in names], dtype=str
            ),
            query_kind=np.full(len(names), query_kind),
        )
        if time_s is None:
            if (
                time_series is not None
                or applied_history is not None
                or disabled_sources
            ):
                raise ValueError('Supply time_s for a pipe pose query')
            return Table(data)
        pose_time_s, poses = (
            self._deformations(time_s, time_series, disabled_sources, applied_history)
            if _resolved is None else _resolved[:2]
        )
        values = [self._pose(name, poses) if _poses is None else _poses[name] for name in names]
        for index, coordinate in enumerate(('X', 'Y', 'Z')):
            data['reference_' + coordinate] = np.array(
                [self.references[name][1][index, 3] for name in names]
            )
            data['total_' + coordinate] = np.array(
                [value[1][index, 3] for value in values]
            )
            data['change_' + coordinate] = np.array(
                [value[2][index] for value in values]
            )
        data['pose'] = np.array([value[1] for value in values])
        data['time_s'] = np.full(len(names), time_s)
        data['pose_time_s'] = np.full(len(names), pose_time_s)
        return Table(data)

    def get_aperture(
        self, *, time_s, time_series=None, disabled_sources=None, applied_history=None
    ):
        pose_time_s, poses = self._deformations(
            time_s, time_series, disabled_sources, applied_history
        )
        return self.build_aperture(
            time_s, pose_time_s, poses,
            'prescribed_pose' if applied_history is None else 'applied_history',
        )

    def _transforms(self, deformations, *, poses=None):
        """Placement transforms in coverage order and indices of body-owned ones."""
        transforms = self.reference_transforms.copy()
        moving = np.array(sorted(self.coverage.index[name] for name, body in self.owners.items()
                                 if body is not None), dtype=int)
        for index in moving:
            name = self.coverage.names[index]
            transforms[index] = (self._pose(name, deformations) if poses is None else poses[name])[0]
        return transforms, moving

    def _new_aperture(self, transforms):
        data = deepcopy(self.line_data)
        data['halo_params'] = dict(self.aperture.halo_params)
        for item in data['pipe_positions']:
            # PipePosition stores a complete transform, not a sum of angles.
            item['transformation'] = transforms[self.coverage.index[item['name']]]
        aperture = _FrozenPipeAperture(
            self.view.line, context=self.aperture.context, definitions=self._frozen_definitions,
        )
        aperture.from_dict(data)
        aperture.build_model()
        return aperture

    def build_aperture(self, time_s, pose_time_s, deformations, query_kind, *, poses=None):
        transforms, moving = self._transforms(deformations, poses=poses)
        self.coverage.check(transforms, moving)
        aperture = self._new_aperture(transforms)
        aperture.mechanics_time_s = float(time_s)
        aperture.mechanics_pose_time_s = float(pose_time_s)
        aperture.mechanics_query_kind = query_kind
        return aperture
