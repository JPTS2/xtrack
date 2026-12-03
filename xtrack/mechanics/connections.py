# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Nominal connection geometry, distinct from a structural response model."""

from dataclasses import dataclass

import numpy as np

from .motion import frozen_array


class GroundReference:
    """An environment's distributed ground reference, not a moving body."""


@dataclass(frozen=True)
class Connection:
    name: str
    counterpart: str | None  # None is ground in storage only.
    constraint: str
    points: np.ndarray
    counterpart_points: np.ndarray
    axis: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or '::' in self.name:
            raise ValueError('Use a nonempty connection name without ::')
        if self.constraint not in ('fit', 'clamped', 'pivot', 'translation', 'rail', 'hinge'):
            raise ValueError('Unknown connection constraint')
        points = frozen_array(self.points)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError('Connection points must be local (x, y, s) coordinates')
        object.__setattr__(self, 'points', points)
        other = frozen_array(self.counterpart_points)
        if other.shape != points.shape:
            raise ValueError('Connection endpoint counts must match')
        object.__setattr__(self, 'counterpart_points', other)
        if self.constraint in ('rail', 'hinge'):
            axis = frozen_array(self.axis) if self.axis is not None else None
            if axis is None or axis.shape != (3,) or not np.any(axis):
                raise ValueError('Rail and hinge require a nonzero body-local axis')
            axis = axis / np.max(np.abs(axis))
            object.__setattr__(self, 'axis', tuple(axis / np.linalg.norm(axis)))
        elif self.axis is not None:
            raise ValueError('An axis applies only to rail and hinge connections')

    def to_dict(self):
        return dict(name=self.name, counterpart=self.counterpart,
                    constraint=self.constraint, points=self.points.tolist(), axis=self.axis)


def connection_from_dict(manager, owner, definition):
    """Resolve the shared nominal world point in each endpoint frame."""
    counterpart = definition['counterpart']
    points = frozen_array(definition['points'])
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError('Connection points must be local (x, y, s) coordinates')
    world = points @ owner._nominal[:3, :3].T + owner._nominal[:3, 3]
    if counterpart is None:
        if owner.parent is not None:
            raise ValueError('Only root bodies can connect directly to ground')
        other_points = world
    else:
        if counterpart != owner.parent or counterpart not in manager.bodies:
            raise ValueError('Connections must reference the existing parent')
        parent = manager[counterpart]._nominal
        other_points = (world - parent[:3, 3]) @ parent[:3, :3]
        if definition['constraint'] == 'fit':
            raise ValueError('Geometric fit is a ground-connection model')
    return Connection(**{**definition, 'points': points}, counterpart_points=other_points)


def connect(manager, bodies, to, *, name, points, constraint,
            axis, replace, reference=None):
    """Validate a complete bulk request before replacing any physical layout."""
    from .model import RigidBody, _contact_coordinates
    from ..table import Table

    def body(value):
        if isinstance(value, RigidBody):
            if manager.bodies.get(value.name) is not value:
                raise ValueError('Connection body must belong to this environment')
            return value
        if not isinstance(value, str) or value not in manager.bodies:
            raise ValueError(f'Unknown connection body {value!r}')
        return manager[value]

    selected = [bodies] if isinstance(bodies, (str, RigidBody)) else list(bodies)
    selected = [body(value) for value in selected]
    if not selected or len(set(value.name for value in selected)) != len(selected):
        raise ValueError('Select unique connection bodies')
    if isinstance(to, (str, RigidBody, GroundReference)):
        counterparts = [to] * len(selected)
    elif to is None:
        raise ValueError('Specify the opposing body or mech.ground')
    else:
        counterparts = list(to)
        if len(counterparts) != len(selected):
            raise ValueError('Provide one counterpart per body')
    if isinstance(points, (dict, Table)):
        points = _contact_coordinates(points)
    else:
        points = frozen_array(points)
        if points.shape == (3,):
            points = points.reshape(1, 3)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            raise ValueError('Use one (x, y, s) point or a list of three-dimensional points [m]')
    if reference is not None and len(selected) != 1:
        raise ValueError('Use body-local anchor coordinates for bulk connections')
    prepared = []
    for owner, other in zip(selected, counterparts):
        counterpart = None if other is manager.ground else body(other).name
        if owner._feet is not None:
            raise ValueError('Use either existing contact geometry or explicit connections')
        if reference is None:
            local = points
        else:
            world = points @ reference.E_matrix.T + reference.XYZ
            local = (world - owner._nominal[:3, 3]) @ owner._nominal[:3, :3]
        record = connection_from_dict(manager, owner, dict(
            name=name, counterpart=counterpart, constraint=constraint,
            points=local, axis=axis,
        ))
        records = {item.name: item for item in owner._connections}
        if (name in records) != replace:
            raise ValueError('Use replace=True for an existing named connection only')
        records[name] = record
        prepared.append((owner, tuple(records.values())))
    for owner, records in prepared:
        object.__setattr__(owner, '_connections', records)
    manager._revision += 1
