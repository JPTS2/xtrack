# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Bounded host motion records and rigid support-contact reconstruction."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..survey import Frame
from ..table import Table


COORDINATES = ('shift_x', 'shift_y', 'shift_s', 'rot_x_rad', 'rot_y_rad', 'rot_s_rad')


def sample_at(times, values, time_s, *, interpolation='linear', selection=slice(None),
              time_s_error=0.):
    if time_s < times[0] or time_s > times[-1]:
        raise ValueError('Requested time lies outside the computed motion record')
    index = int(np.searchsorted(times, time_s, side='right')) - 1
    # Record coverage is specified by the stored float64 keys. If a clock
    # rounds to an endpoint, clamp only its outward residual. Interior knots
    # use the two-word epoch to choose the correct side of a held sample.
    if time_s == times[index] and time_s_error < 0. and index > 0:
        index -= 1
    first = values[index, selection]
    if interpolation == 'previous' or index == len(times) - 1:
        return first
    interval = times[index + 1] - times[index]
    second = values[index + 1, selection]
    if time_s == times[index + 1]:
        # This bracket was selected by a negative residual at the upper
        # knot. Interpolate from that knot to retain an arbitrarily tiny lag.
        return second - (time_s_error / interval) * (first - second)
    delta = (time_s - times[index]) + time_s_error
    if delta <= 0.:
        return first
    weight = delta / interval
    return first + weight * (second - first)


def frozen_array(value):
    if np.iscomplexobj(value):
        raise ValueError('Motion samples must be real')
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError('Motion samples must be finite')
    return np.frombuffer(array.tobytes(), dtype=float).reshape(array.shape)


@dataclass(frozen=True)
class _ScalarMotionSamples:
    """One stored component of a generated (time, target, 6) record."""

    samples: np.ndarray
    component: int

    @property
    def shape(self):
        return self.samples.shape + (6,)

    def __getitem__(self, selection):
        selected = self.samples[selection]
        dense = np.zeros(selected.shape + (6,))
        dense[..., self.component] = selected
        return dense

    def _slice(self, samples):
        return _ScalarMotionSamples(self.samples[samples], self.component)


@dataclass(frozen=True, eq=False)
class _RecordValues(Mapping):
    """Public read-only dense arrays, expanded on demand for scalar records."""

    _samples: Mapping

    def __getitem__(self, name):
        samples = self._samples[name]
        if isinstance(samples, _ScalarMotionSamples):
            dense = samples[:]
            return np.frombuffer(dense.tobytes(), dtype=dense.dtype).reshape(dense.shape)
        return samples

    def __contains__(self, name):
        return name in self._samples

    def __iter__(self):
        return iter(self._samples)

    def __len__(self):
        return len(self._samples)


def checked_scalar(value, name):
    """Own one finite real physical parameter, never an array of channels."""
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must be a finite real scalar')
    value = float(array)
    if not np.isfinite(value):
        raise ValueError(f'{name} must be a finite real scalar')
    return value


def checked_times(time_s, *, uniform=False):
    times = frozen_array(time_s)
    if times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError('Use at least two increasing finite times')
    if uniform:
        dt = (times[-1] - times[0]) / (len(times) - 1)
        tolerance = 64 * np.finfo(float).eps * max(abs(times[0]), abs(times[-1]), dt)
        if tolerance > 0.01 * dt or not np.allclose(
            np.diff(times), dt, rtol=0, atol=tolerance
        ):
            raise ValueError('Filtering requires uniformly spaced times')
    return times


def checked_sample_times(time_s):
    """A finite real vector of query times (not necessarily increasing)."""
    times = np.asarray(time_s)
    if times.ndim != 1 or np.iscomplexobj(times) or not np.all(np.isfinite(times)):
        raise ValueError('Supply a vector of finite real sample times')
    return times


def angles_from_matrix(matrix):
    """Principal survey pitch/yaw/roll, retaining the rigid map near lock.

    Close to pitch = +/-pi/2, independently recovering yaw and roll from tiny
    matrix entries can destroy their well-determined combination. Recover yaw
    from the dominant first column once roll has been chosen. At exact lock
    individual yaw/roll remain nonunique; their reconstructed rigid map does not.
    """
    matrix = np.asarray(matrix)
    cosine_pitch = np.hypot(matrix[..., 1, 0], matrix[..., 1, 1])
    pitch = np.arctan2(matrix[..., 1, 2], cosine_pitch)
    yaw = np.arctan2(matrix[..., 0, 2], matrix[..., 2, 2])
    roll = np.arctan2(matrix[..., 1, 0], matrix[..., 1, 1])
    near_lock = cosine_pitch < 0.01
    if np.any(near_lock):
        coupled = np.arctan2(-matrix[..., 2, 0], matrix[..., 0, 0]) - np.arctan2(
            np.sin(pitch) * np.sin(roll), np.cos(roll)
        )
        yaw = np.where(near_lock, np.arctan2(np.sin(coupled), np.cos(coupled)), yaw)
    return np.stack((pitch, yaw, roll), axis=-1)


def checked_frames(frames):
    matrices = np.asarray([f.matrix if isinstance(f, Frame) else f for f in frames])
    if np.iscomplexobj(matrices):
        raise ValueError('Body frames must be real')
    matrices = np.asarray(matrices, dtype=float)
    if (
        matrices.ndim != 3
        or matrices.shape[1:] != (4, 4)
        or not len(matrices)
        or not np.all(np.isfinite(matrices))
    ):
        raise ValueError('Use nonempty finite proper body frames')
    rotation = matrices[:, :3, :3]
    if (
        not np.allclose(matrices[:, 3, :], [0, 0, 0, 1], atol=1e-14, rtol=0)
        or not np.allclose(
            np.swapaxes(rotation, -1, -2) @ rotation, np.eye(3), atol=1e-12, rtol=0
        )
        or not np.allclose(np.linalg.det(rotation), 1.0, atol=1e-12, rtol=0)
    ):
        raise ValueError('Use proper rigid body frames')
    return matrices


@dataclass(frozen=True)
class RigidMotion:
    """Prescribed body-local rigid coordinates, metres and survey radians.

    values has shape (times, targets, 6), or (times, 6) for one target. Rotations
    are survey pitch/yaw/roll, Ry(yaw) Rx(-pitch) Rz(roll), not a rotation vector.
    Replay interpolates these coordinates linearly without extrapolation. Use
    adequate sampling for angular motion; finite composition is done by Frames.
    A record does not contain deliberate static alignment or filter state.
    """

    time_s: object
    values: object
    target_names: tuple = ()
    frame = 'body_local_rigid'

    def __post_init__(self):
        times = checked_times(self.time_s)
        values = frozen_array(self.values)
        if values.ndim == 2:
            values = values[:, None, :]
        if (
            values.ndim != 3
            or values.shape[0] != len(times)
            or values.shape[1] == 0
            or values.shape[2] != 6
        ):
            raise ValueError('Rigid values must have shape (times, targets, 6)')
        names = (
            (self.target_names,)
            if isinstance(self.target_names, str)
            else tuple(self.target_names)
        )
        if names and (len(names) != values.shape[1] or len(set(names)) != len(names)):
            raise ValueError('Target names must uniquely match rigid channels')
        object.__setattr__(self, 'time_s', times)
        object.__setattr__(self, 'values', values)
        object.__setattr__(self, 'target_names', names)

    @property
    def nbytes(self):
        return self.time_s.nbytes + self.values.nbytes

    def evaluate(self, time_s, positions_m):
        times = checked_sample_times(time_s)
        if np.any(times < self.time_s[0]) or np.any(times > self.time_s[-1]):
            raise ValueError('Requested time lies outside the rigid motion record')
        if len(positions_m) != self.values.shape[1]:
            raise ValueError('Rigid motion channels must match source targets')
        flat = self.values.reshape(len(self.time_s), -1)
        return np.column_stack(
            [np.interp(times, self.time_s, col) for col in flat.T]
        ).reshape(len(times), self.values.shape[1], 6)

    def get_table(self, target=0):
        index = self.target_names.index(target) if isinstance(target, str) else target
        return Table(
            dict(
                time_s=self.time_s.copy(),
                **{
                    name: self.values[:, index, i].copy()
                    for i, name in enumerate(COORDINATES)
                },
            ),
            index='time_s',
        )

    def through(self, transfer, *, target_names=None):
        """Apply an offline periodic LTI response; no causal startup is implied."""
        return RigidMotion(
            self.time_s,
            transfer.apply(self.values, self.time_s),
            self.target_names if target_names is None else target_names,
        )

    def transport(self, *, from_frames, to_frames, target_names=None):
        """Transport prescribed rigid motion between nominal ports, exactly.

        Includes reference-point lever arms and axes. A subsequent transfer is
        defined at the destination port. No small-angle Euler subtraction; the
        response law itself remains a small-signal model if it is linear LTI.
        """
        from .local_deformations import rotation_increment

        origin = checked_frames(from_frames)
        target = checked_frames(to_frames)
        count = self.values.shape[1]
        if origin.shape != (count, 4, 4) or target.shape != origin.shape:
            raise ValueError('One source and destination frame is required per channel')
        local_increment = rotation_increment(*np.moveaxis(self.values[..., 3:], -1, 0))
        world_increment = (
            origin[None, :, :3, :3]
            @ local_increment
            @ np.swapaxes(origin[None, :, :3, :3], -1, -2)
        )
        offset = target[:, :3, 3] - origin[:, :3, 3]
        world_translation = np.einsum(
            'bij,tbj->tbi', origin[:, :3, :3], self.values[..., :3]
        ) + np.einsum('tbij,bj->tbi', world_increment, offset)
        values = np.zeros_like(self.values)
        values[..., :3] = np.einsum(
            'bji,tbj->tbi', target[:, :3, :3], world_translation
        )
        output_increment = (
            np.swapaxes(target[None, :, :3, :3], -1, -2)
            @ world_increment
            @ target[None, :, :3, :3]
        )
        values[..., 3:] = angles_from_matrix(np.eye(3) + output_increment)
        return RigidMotion(
            self.time_s,
            values,
            self.target_names if target_names is None else target_names,
        )

    def select(self, targets, *, target_names=None):
        """Select named channels, preserving their order and physical samples."""
        if not self.target_names:
            raise ValueError('Named selection requires target_names')
        names = (targets,) if isinstance(targets, str) else tuple(targets)
        if not names:
            raise ValueError('Select named motion channels')
        indices = [self.target_names.index(name) for name in names]
        return RigidMotion(
            self.time_s,
            self.values[:, indices],
            names if target_names is None else target_names,
        )

    def relative_to(self, carried):
        """Convert total dynamic response to a relative input at the same ports.

        Both records describe motion at the same reference points, times and
        axes. Transport the parent's motion to the child ports before calling.
        The carried record supplies the motion to remove, including any
        lever arms at those ports. This operation composes finite rotations
        and differences local translations, preserving small increments.
        """
        from .local_deformations import rotation_increment

        if (
            not isinstance(carried, RigidMotion)
            or self.values.shape != carried.values.shape
            or self.target_names != carried.target_names
            or not np.array_equal(self.time_s, carried.time_s)
        ):
            raise ValueError('Use the same times, targets and axes for total and carried motion')
        carried_increment = rotation_increment(
            *np.moveaxis(carried.values[..., 3:], -1, 0)
        )
        inverse = np.swapaxes(np.eye(3) + carried_increment, -1, -2)
        delta = self.values - carried.values
        relative_rotation = inverse @ (
            rotation_increment(*np.moveaxis(self.values[..., 3:], -1, 0))
            - carried_increment
        )
        values = np.empty_like(delta)
        values[..., :3] = (inverse @ delta[..., :3, None])[..., 0]
        values[..., 3:] = angles_from_matrix(np.eye(3) + relative_rotation)
        return RigidMotion(self.time_s, values, self.target_names)

    def superpose(self, other):
        """Combine coframed prescribed motions: sum translation, compose rotation.

        Both records must use the same grid, target order and nominal ports.
        The other rotation left-composes this rotation. This is prescribed
        kinematic superposition, not a solution of coupled nonlinear mechanics.
        """
        from scipy.spatial.transform import Rotation

        if (
            not isinstance(other, RigidMotion)
            or self.values.shape != other.values.shape
            or self.target_names != other.target_names
            or not np.array_equal(self.time_s, other.time_s)
        ):
            raise ValueError(
                'Superpose motion at matching times, targets and nominal ports'
            )
        rotations = []
        for record in (self, other):
            angles = record.values[..., [4, 3, 5]] * [1, -1, 1]
            rotations.append(
                Rotation.from_euler('YXZ', angles.reshape(-1, 3))
                .as_matrix()
                .reshape((*record.values.shape[:2], 3, 3))
            )
        values = self.values.copy()
        values[..., :3] += other.values[..., :3]
        values[..., 3:] = angles_from_matrix(rotations[1] @ rotations[0])
        return RigidMotion(self.time_s, values, self.target_names)

    def to_dict(self):
        return dict(
            time_s=self.time_s.tolist(),
            values=self.values.tolist(),
            target_names=list(self.target_names),
        )


@dataclass(frozen=True)
class ModalMotion:
    """Prescribed small-deformation shapes with time-dependent modal amplitudes.

    mode_shapes[mode, target, coordinate] gives [x,y,s,pitch,yaw,roll]
    per unit of modal amplitude at each named nominal body frame. Units of
    the resulting coordinates are metres and survey radians. The caller
    defines the modal normalization, including the units of each amplitude.
    Linear superposition takes place in these coordinates. Each resulting
    pose then participates in ordinary finite rigid composition.

    amplitudes[time, mode] is shared across targets. For multiple independently
    driven supports, use amplitudes[time, group, mode] and give the integer
    amplitude_groups[target]. A mount defined at its neutral axis can carry
    children above it, using the ordinary hierarchy to include lever arms.
    This record describes kinematics at the specified mounting stations.
    """

    time_s: object
    amplitudes: object
    mode_shapes: object
    target_names: tuple
    mode_names: tuple
    amplitude_groups: object = None
    frame = 'body_local_rigid'

    def __post_init__(self):
        times = checked_times(self.time_s)
        amplitudes = frozen_array(self.amplitudes)
        shapes = frozen_array(self.mode_shapes)
        targets = tuple(self.target_names)
        modes = tuple(self.mode_names)
        for names in (targets, modes):
            if (
                not names or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError('Use unique nonempty modal target and mode names')
        if isinstance(self.target_names, str) or isinstance(self.mode_names, str):
            raise ValueError('Use a sequence of target and mode names')
        if shapes.shape != (len(modes), len(targets), 6):
            raise ValueError('Mode shapes must be (modes, targets, 6)')
        groups = self.amplitude_groups
        if amplitudes.ndim == 2 and groups is None:
            if amplitudes.shape != (len(times), len(modes)):
                raise ValueError('Modal amplitudes must match times and modes')
        elif amplitudes.ndim == 3 and groups is not None:
            groups = np.asarray(groups)
            if (
                amplitudes.shape[0] != len(times)
                or amplitudes.shape[2] != len(modes)
                or groups.shape != (len(targets),)
                or groups.dtype.kind not in 'iu'
                or np.any(groups < 0)
                or np.any(groups >= amplitudes.shape[1])
            ):
                raise ValueError('Use one valid amplitude group index per target')
            groups = np.frombuffer(groups.astype(np.intp).tobytes(), dtype=np.intp)
        else:
            raise ValueError('Use (times, modes) or (times, groups, modes) with group indices')
        object.__setattr__(self, 'time_s', times)
        object.__setattr__(self, 'amplitudes', amplitudes)
        object.__setattr__(self, 'mode_shapes', shapes)
        object.__setattr__(self, 'target_names', targets)
        object.__setattr__(self, 'mode_names', modes)
        object.__setattr__(self, 'amplitude_groups', groups)

    @property
    def nbytes(self):
        groups = self.amplitude_groups
        return (self.time_s.nbytes + self.amplitudes.nbytes + self.mode_shapes.nbytes
                + (0 if groups is None else groups.nbytes))

    def evaluate(self, time_s, positions_m, *, time_s_error=0.):
        if len(positions_m) != len(self.target_names):
            raise ValueError('Modal motion channels must match source targets')
        times = checked_sample_times(time_s)
        if np.any(times < self.time_s[0]) or np.any(times > self.time_s[-1]):
            raise ValueError('Requested time lies outside the modal motion record')
        if time_s_error and len(times):
            amplitudes = np.stack([
                sample_at(self.time_s, self.amplitudes, time, time_s_error=time_s_error)
                for time in times
            ])
        else:
            upper = np.searchsorted(self.time_s, times, side='right')
            upper = np.minimum(upper, len(self.time_s) - 1)
            lower = upper - 1
            fraction = (times - self.time_s[lower]) / (self.time_s[upper] - self.time_s[lower])
            fraction = fraction.reshape((-1,) + (1,) * (self.amplitudes.ndim - 1))
            amplitudes = self.amplitudes[lower] * (1 - fraction) + self.amplitudes[upper] * fraction
        if self.amplitude_groups is None:
            return np.einsum('tm,mbc->tbc', amplitudes, self.mode_shapes)
        return np.einsum(
            'tbm,mbc->tbc', amplitudes[:, self.amplitude_groups], self.mode_shapes
        )

    def to_dict(self):
        return dict(
            time_s=self.time_s.tolist(),
            amplitudes=self.amplitudes.tolist(),
            mode_shapes=self.mode_shapes.tolist(),
            target_names=list(self.target_names),
            mode_names=list(self.mode_names),
            amplitude_groups=(None if self.amplitude_groups is None
                              else self.amplitude_groups.tolist()),
        )


@dataclass(frozen=True)
class FieldMotion:
    """World XYZ displacement at fixed nominal receivers, in metres."""

    time_s: object
    positions_m: object
    values: object

    def __post_init__(self):
        times, positions, values = (
            checked_times(self.time_s),
            frozen_array(self.positions_m),
            frozen_array(self.values),
        )
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or not len(positions)
            or values.shape != (len(times), len(positions), 3)
        ):
            raise ValueError(
                'Use receiver XYZ positions and (times, receivers, 3) displacements'
            )
        object.__setattr__(self, 'time_s', times)
        object.__setattr__(self, 'positions_m', positions)
        object.__setattr__(self, 'values', values)

    @property
    def nbytes(self):
        return self.time_s.nbytes + self.positions_m.nbytes + self.values.nbytes

    def to_rigid_motion(self, *, frames, target_names=()):
        """Project anchor translations into nominal body axes; infer no rotation."""
        matrices = checked_frames(frames)
        if matrices.shape != (len(self.positions_m), 4, 4) or not np.allclose(
            matrices[:, :3, 3], self.positions_m, atol=1e-10, rtol=0
        ):
            raise ValueError('Body anchors must match sampled receivers')
        values = np.zeros((len(self.time_s), len(frames), 6))
        values[..., :3] = np.einsum('bji,tbj->tbi', matrices[:, :3, :3], self.values)
        return RigidMotion(self.time_s, values, target_names)

    def __add__(self, other):
        """Superpose co-sampled displacement fields, retaining their coherence."""
        if (
            not isinstance(other, FieldMotion)
            or not np.array_equal(self.time_s, other.time_s)
            or not np.array_equal(self.positions_m, other.positions_m)
        ):
            raise ValueError(
                'Superpose fields at identical times and receiver positions'
            )
        return FieldMotion(self.time_s, self.positions_m, self.values + other.values)


def sample_field(source, *, time_s, positions_m):
    """Sample one world displacement field (times, receivers, XYZ) [m] jointly.

    A scalar field becomes world displacement as a component of
    VectorGroundMotion. The result holds every time at every receiver on the
    host; an FFT PSD also has dense spatial cost.
    """
    times, positions = checked_times(time_s), frozen_array(positions_m)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError('Use nonempty receiver XYZ positions')
    if getattr(source, 'frame', None) != 'world':
        raise ValueError(
            'Sample a world displacement field; wrap scalar fields in VectorGroundMotion')
    if getattr(source, 'unit', 'm') != 'm':
        raise ValueError('A ground field requires displacement [m], not angular input')
    channels = len(positions)
    values = np.asarray(source.evaluate(time_s=times, positions_m=positions))
    if values.shape != (len(times), channels, 3):
        raise ValueError('A world field must return shape (times, receivers, 3)')
    return FieldMotion(times, positions, values)




def _patch_points(supports):
    """Support points and their in-plane patch points, support-major.

    Each support adds four points at +-contact_width/2 along two tangents of its surface.
    The patch's second moment is isotropic in the plane. For an affine
    displacement field the fit does not depend on which tangents are chosen;
    a finite patch in a nonlinear field can depend on that choice.
    """
    points, normals, half = supports[:, :3], supports[:, 3:6], .5 * supports[:, 6]
    other = np.where(np.abs(normals[:, :1]) < .9, [[1., 0., 0.]], [[0., 1., 0.]])
    first = np.cross(normals, other)
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = np.cross(normals, first)
    offsets = np.stack([np.zeros_like(first), first, -first, second, -second], axis=1)
    return (points[:, None] + half[:, None, None] * offsets).reshape(-1, 3)


@dataclass(frozen=True)
class SupportOperator:
    """Linear rigid response of one body to world displacement of its floor patches.

    The body follows the least-squares rigid motion of the patch points under
    its supports. matrix maps world displacement at the world receivers to
    body coordinates (x, y, s, pitch, yaw, roll) [m, rad]; the map is linear
    to first order in the displacement.
    """

    receivers: np.ndarray
    matrix: np.ndarray
    support_points: np.ndarray
    axes: np.ndarray

    @classmethod
    def from_body(cls, frame, supports):
        frame = np.asarray(frame)
        axes = frame[:3, :3]
        local = _patch_points(supports)
        skew = np.zeros((len(local), 3, 3))
        skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = local[:, 2], -local[:, 1], local[:, 0]
        skew -= np.swapaxes(skew, 1, 2)
        # skew is -[p]x, so t + skew @ omega = t + omega x p.
        design = np.concatenate(
            [np.broadcast_to(np.eye(3), skew.shape), skew], axis=2).reshape(-1, 6)
        if np.linalg.matrix_rank(design, tol=1e-12 * np.linalg.norm(design, 2)) < 6:
            raise ValueError('Support patches do not determine a rigid motion')
        fit = np.linalg.pinv(design, rcond=1e-12)
        # Survey pitch has the opposite sign to a right-handed X rotation.
        fit[3] *= -1.
        matrix = fit.reshape(6, len(local), 3) @ axes.T
        # A world component a coordinate cannot see leaves only rounding residue;
        # zero the whole block so it is neither stored nor evaluated natively.
        block = np.abs(matrix).max(axis=1)
        blind = block <= 64 * np.finfo(float).eps * block.max(axis=1, keepdims=True)
        matrix = np.where(blind[:, None, :], 0., matrix)
        return cls(
            receivers=frozen_array(local @ axes.T + frame[:3, 3]),
            matrix=frozen_array(matrix),
            support_points=frozen_array(supports[:, :3]),
            axes=frozen_array(axes),
        )

    def residual(self, values, coordinates):
        """RMS misfit at support centres without a dense residual projector."""
        measured = values[:, ::5] @ self.axes
        rotation = coordinates[:, 3:] * [-1., 1., 1.]
        fitted = coordinates[:, None, :3] + np.cross(
            rotation[:, None, :], self.support_points[None, :, :])
        return np.sqrt(np.mean(np.sum((measured - fitted)**2, axis=2), axis=1))


@dataclass(frozen=True)
class WorldPlan:
    """Shared receivers of several bodies driven by one world field.

    Coincident receivers are sampled once, in first-occurrence order, so a
    stochastic field gives one value per physical point.
    """

    receivers: np.ndarray
    operators: tuple
    indices: tuple

    @classmethod
    def from_operators(cls, operators):
        stacked = np.concatenate([operator.receivers for operator in operators])
        unique, first, inverse = np.unique(
            stacked, axis=0, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.argsort(order)[inverse.ravel()]
        bounds = np.cumsum([0] + [len(operator.receivers) for operator in operators])
        return cls(frozen_array(unique[order]), tuple(operators),
                   tuple(rank[a:b] for a, b in zip(bounds[:-1], bounds[1:])))

    def apply(self, values):
        """Body coordinates (times, bodies, 6) from world displacement (times, receivers, 3)."""
        return np.stack([np.einsum('irj,trj->ti', operator.matrix, values[:, index])
                         for operator, index in zip(self.operators, self.indices)], axis=1)

    def residual(self, values, coordinates):
        """RMS support displacement each body cannot follow rigidly (times, bodies) [m]."""
        return np.stack([operator.residual(values[:, index], coordinates[:, i])
                         for i, (operator, index) in enumerate(
                             zip(self.operators, self.indices))], axis=1)
