# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Static installation errors, independent of dynamic source seeds."""

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib

import numpy as np

from ..table import Table
from .motion import COORDINATES, frozen_array


@dataclass
class RigidOffset:
    """Static displacement and survey angles in the carried body frame [m, rad]."""

    shift_x: float = 0.0
    shift_y: float = 0.0
    shift_s: float = 0.0
    rot_x_rad: float = 0.0
    rot_y_rad: float = 0.0
    rot_s_rad: float = 0.0

    def values(self):
        values = [getattr(self, name) for name in COORDINATES]
        if np.iscomplexobj(values):
            raise ValueError('Static installation offsets must be real')
        values = np.array(values, dtype=float)
        if values.shape != (6,):
            raise ValueError('Static installation offsets must be six scalar coordinates')
        if not np.all(np.isfinite(values)):
            raise ValueError('Static installation offsets must be finite')
        return values


@dataclass(frozen=True)
class InstallationErrors:
    """One immutable installation/correction case; not a dynamic motion record."""

    names: tuple
    values: object
    seed: int | None = None

    def __post_init__(self):
        names = (self.names,) if isinstance(self.names, str) else tuple(self.names)
        values = frozen_array(self.values)
        if values.shape != (len(names), 6) or len(set(names)) != len(names):
            raise ValueError(
                'Unique body names must match six installation coordinates'
            )
        object.__setattr__(self, 'names', names)
        object.__setattr__(self, 'values', values)

    def apply(self, manager):
        """Replace all six installation coordinates of the named bodies.

        Unnamed bodies, deliberate alignment and dynamic sources are unchanged.
        Each selected body detaches from an offset shared with another body in
        this manager. Coordinates refer to its existing anchor and carried frame.
        Call manager.apply to update the tracking fields.
        """
        if not set(self.names).issubset(manager.bodies):
            raise ValueError('Installation case contains unknown bodies')
        from .model import _check_transverse_values

        updates = []
        for name, values in zip(self.names, self.values):
            body = manager[name]
            _check_transverse_values(body, values)
            updates.append((body, body.installation, values))
        if not updates:
            return

        # Preserve handles to an unshared offset. Capture ownership before
        # writing so multiple selected bodies sharing an offset all detach.
        owner_counts = dict.fromkeys((id(offset) for _, offset, _ in updates), 0)
        for body in manager.bodies.values():
            key = id(body.installation)
            if key in owner_counts:
                owner_counts[key] += 1
        for body, offset, values in updates:
            if owner_counts[id(offset)] > 1:
                body.installation = RigidOffset(*values)
            else:
                for field, value in zip(COORDINATES, values):
                    setattr(offset, field, value)

    def corrected(self, correction):
        """Return a new static case without changing the as-installed record.

        correction is (bodies,6) or a named sparse column table in the same
        local small-error coordinates. This represents alignment trims,
        not arbitrary finite SE(3) addition.
        """
        if isinstance(correction, (Table, Mapping)):
            return self._updated(correction, additive=True)
        correction = frozen_array(correction)
        if correction.shape != self.values.shape:
            raise ValueError('Correction must match installation body coordinates')
        return InstallationErrors(self.names, self.values + correction, self.seed)

    def patched(self, patch):
        """Return a case with only the supplied named coordinates replaced.

        Accept a Table or column dictionary with name and any subset of the
        six installation fields. Unspecified rows/coordinates are unchanged.
        """
        return self._updated(patch, additive=False)

    def _updated(self, patch, *, additive):
        if not isinstance(patch, (Table, Mapping)):
            raise TypeError('Supply a patch Table or a dictionary of columns')
        columns = set(patch._col_names if isinstance(patch, Table) else patch)
        fields = columns.intersection(COORDINATES)
        if 'name' not in columns or not fields or columns - {'name', *COORDINATES}:
            raise ValueError('Patch requires name and named installation coordinate columns')
        names = np.asarray(patch['name'], dtype=object)
        if names.ndim != 1 or not len(names) or any(
            not isinstance(name, str) for name in names
        ):
            raise ValueError('Patch requires nonempty body names')
        rows = {name: index for index, name in enumerate(self.names)}
        if len(set(names)) != len(names) or not set(names).issubset(rows):
            raise ValueError('Patch requires unique names already in the case')
        indices = [rows[name] for name in names]
        values = self.values.copy()
        for index, field in enumerate(COORDINATES):
            if field not in fields:
                continue
            data = frozen_array(patch[field])
            if data.shape != (len(names),):
                raise ValueError('Patch columns must match the named body rows')
            if additive:
                values[indices, index] += data
            else:
                values[indices, index] = data
        return InstallationErrors(self.names, values, self.seed)

    def get_table(self):
        return Table(
            dict(
                name=np.array(self.names),
                **{
                    field: self.values[:, i].copy()
                    for i, field in enumerate(COORDINATES)
                },
            )
        )


def _span_reference(view, group, point):
    """Express a start/centre/end span shortcut as a resolver reference."""
    if point in ('start', 'end'):
        from .model import _ring_span

        # On a ring the span's ends are those of its arc, not of line order.
        survey = view.line.survey(include_element_frames=True, reverse=False)
        first, _ = _ring_span(survey, [survey.rows.get_index(a['element']) for a in group])
        group = group[first:] + group[:first]
    if point == 'start':
        return f"{group[0]['element']}@start"
    if point == 'end':
        return f"{group[-1]['element']}@end"
    if point in ('center', 'centre'):
        return ('span', tuple(attachment['element'] for attachment in group))
    raise ValueError('Use start, centre, end or element@anchor for survey_at')


def _measurement_frames(manager, names, survey_at):
    """Resolve local fiducial frames, including single-line reference shortcuts."""
    from ..survey import Frame
    from ..general import parse_anchor_spec
    from .model import _frame

    if isinstance(survey_at, Mapping):
        if not set(survey_at).issubset(names):
            raise ValueError('Measurement frames must refer to selected survey bodies')
        points = {name: survey_at.get(name) for name in names}
    else:
        points = dict.fromkeys(names, survey_at)
    shortcuts = {
        name for name, point in points.items()
        if isinstance(point, str) and point != 'anchor'
    }
    spans = {name: [] for name in shortcuts}
    if shortcuts:
        for view in manager._line_views.values():
            if not view._attachments:
                continue
            # Validate first: a followed cycle updates the stored sequence.
            view._check(allow_built_aperture=True)
            groups = {}
            for element in view._element_names:
                attachment = view._attachments.get(element)
                if attachment is not None and attachment['body'] in shortcuts:
                    groups.setdefault(attachment['body'], []).append(attachment)
            for name, group in groups.items():
                spans[name].append((view, group))
    result = {}
    identity = Frame()
    world_frames = {}
    named_references = {}
    named_owners = {}
    for name, point in points.items():
        if point is None or (isinstance(point, str) and point == 'anchor'):
            result[name] = identity
        elif isinstance(point, str):
            candidates = spans[name]
            if '@' in point:
                element, _ = parse_anchor_spec(point)
                candidates = [
                    (view, group) for view, group in candidates
                    if any(a['element'] == element for a in group)
                ]
            if len(candidates) != 1:
                raise ValueError(
                    f'{name}: measurement anchor needs one attached line span; '
                    'supply an explicit body-local measurement Frame'
                )
            view, group = candidates[0]
            if '@' not in point:
                point = _span_reference(view, group, point)
            named_references.setdefault(view, []).append(point)
            named_owners[name] = (view, point)
        else:
            result[name] = _frame(point)
    # All references use the body-construction resolver, so a centre is the
    # same reference-path frame here as in placement.
    resolved = {
        view: view._resolve_at(
            refs, survey=view.line.survey(include_element_frames=True, reverse=False)
        )
        for view, refs in named_references.items()
    }
    for name, (view, point) in named_owners.items():
        world_frames[name] = resolved[view][point]
    for name, world in world_frames.items():
        nominal = manager[name].nominal_frame
        result[name] = Frame.from_survey(
            nominal.E_matrix.T @ (world.XYZ - nominal.XYZ),
            nominal.E_matrix.T @ world.E_matrix,
        )
    return result


def installation_errors_from_survey(manager, survey, *, survey_at=None):
    """Convert measured world body origins (and optional poses) to a static case.

    Columns: name, X, Y, Z [m], optionally all of phi, theta, psi [survey rad].
    Names identify physical bodies. By default rows describe their anchors.
    survey_at selects the measurement frame, either an explicit body-local
    Frame/XYZ, a nominal attached start/center/centre/end or element@anchor,
    or a mapping of body names to such specifications. A shortcut requires
    a unique attached line span; it does not infer physical envelope dimensions.
    Missing angles retain the orientation of the carried mount. Selected
    parents use their supplied poses; unselected ancestors retain their
    current static placement. Dynamic sources never enter the conversion.
    Angles, if present, must describe measured orientations, not nominal
    survey orientations. Returned local offsets inherit later parent changes.
    """
    from .local_deformations import compose, inherit, rotation_increment, static_local
    from .model import _reference_values, _check_transverse_values
    from .motion import angles_from_matrix

    if not isinstance(survey, (Table, Mapping)):
        raise TypeError('Supply a survey Table or a dictionary of columns')
    position_columns = ('X', 'Y', 'Z')
    angle_columns = ('phi', 'theta', 'psi')
    if not all(column in survey for column in ('name', *position_columns)):
        raise ValueError('Survey requires name, X, Y, Z columns')
    has_angles = [column in survey for column in angle_columns]
    if any(has_angles) and not all(has_angles):
        raise ValueError('Supply all three survey angles phi, theta, psi or none')
    names = np.asarray(survey['name'], dtype=object)
    if names.ndim != 1 or not len(names) or any(
        not isinstance(name, str) for name in names
    ):
        raise ValueError('Survey names must identify a nonempty set of bodies')
    names = tuple(names)
    needed = manager._body_closure(names)

    def columns(fields):
        values = [frozen_array(survey[field]) for field in fields]
        if any(value.shape != (len(names),) for value in values):
            raise ValueError('Survey columns must match the named body rows')
        return np.column_stack(values)

    positions = columns(position_columns)
    angles = columns(angle_columns) if all(has_angles) else None
    measurement_frames = _measurement_frames(manager, names, survey_at)
    rows = {name: index for index, name in enumerate(names)}
    values = np.zeros((len(names), 6))
    deformations = {}
    # Bodies are defined parent-first, independently of input survey row order.
    for name, body in manager.bodies.items():
        if name not in needed:
            continue
        reference = static_local(_reference_values(body), np.zeros(6))
        if body.parent is None:
            carried = reference
        else:
            parent = manager[body.parent]
            carried = compose(
                inherit(deformations[parent.name], parent._nominal, body._nominal),
                reference,
            )

        if name in rows:
            row = rows[name]
            nominal = body._nominal
            basis = nominal[:3, :3]
            axes = basis @ (np.eye(3) + carried[1])
            measurement = measurement_frames[name]
            target_axes = axes
            if angles is not None:
                measured = np.eye(3) + rotation_increment(*angles[row])
                target_axes = measured @ measurement.E_matrix.T
                values[row, 3:] = angles_from_matrix(axes.T @ target_axes)
            # Take the world position difference once, then use local increments.
            values[row, :3] = axes.T @ (
                (positions[row] - nominal[:3, 3])
                - target_axes @ measurement.XYZ
                - basis @ carried[0]
            )
            _check_transverse_values(body, values[row])
            installation = values[row]
        else:
            installation = body.installation.values()
            _check_transverse_values(body, installation)
        deformations[name] = compose(
            carried,
            (installation[:3], rotation_increment(*installation[3:])),
        )

    return InstallationErrors(names, values)


def generate_installation_errors(
    manager,
    *,
    seed,
    bodies=None,
    translation_sigma_m=(0.0, 0.0, 0.0),
    rotation_sigma_rad=(0.0, 0.0, 0.0),
    distribution='gaussian',
    truncate_sigma=3.0,
    groups=None,
):
    """Generate static local installation errors with stable body/group identities.

    By default select root bodies, so child errors are not accidentally added at
    every hierarchy level. Gaussian sigma is the untruncated parent distribution;
    rejection truncation reduces the realized RMS. Uniform uses ±sqrt(3)*sigma.
    A named group shares one six-coordinate draw in each body's local axes.
    Reordering or selecting bodies leaves their draws unchanged. Grouping is a
    stated engineering rule, not an inferred spatial ground correlation.
    """
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or seed < 0
    ):
        raise ValueError('Use a nonnegative integer installation seed')
    names = (
        tuple(name for name, body in manager.bodies.items() if body.parent is None)
        if bodies is None
        else ((bodies,) if isinstance(bodies, str) else tuple(bodies))
    )
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names).issubset(manager.bodies)
    ):
        raise ValueError('Select unique existing installation bodies')
    if np.iscomplexobj(translation_sigma_m) or np.iscomplexobj(rotation_sigma_rad):
        raise ValueError('Installation sigmas must be real')
    sigma = np.array([*translation_sigma_m, *rotation_sigma_rad], dtype=float)
    if sigma.shape != (6,) or not np.all(np.isfinite(sigma)) or np.any(sigma < 0):
        raise ValueError('Use three nonnegative finite translation and rotation sigmas')
    from .model import _check_transverse_values

    for name in names:
        _check_transverse_values(manager[name], sigma)
    if distribution not in ('gaussian', 'uniform'):
        raise ValueError('Use gaussian or uniform installation distribution')
    if truncate_sigma is not None and (
        not np.isfinite(truncate_sigma) or truncate_sigma < 0.1
    ):
        raise ValueError('Use truncate_sigma >= 0.1, or None')
    owners = {}
    for group, members in (groups or {}).items():
        for name in members:
            if name not in names or name in owners:
                raise ValueError(
                    'Installation groups must select disjoint included bodies'
                )
            owners[name] = 'group:' + str(group)
    result = []
    for name in names:
        key = owners.get(name, 'body:' + name)
        identity = np.frombuffer(
            hashlib.sha256(key.encode()).digest()[:16], dtype='<u4'
        ).tolist()
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), *identity]))
        if distribution == 'uniform':
            draw = rng.uniform(-np.sqrt(3), np.sqrt(3), 6)
        else:
            draw = rng.standard_normal(6)
            if truncate_sigma is not None:
                mask = np.abs(draw) > truncate_sigma
                while mask.any():
                    draw[mask] = rng.standard_normal(mask.sum())
                    mask = np.abs(draw) > truncate_sigma
        result.append(sigma * draw)
    return InstallationErrors(names, result, int(seed))
