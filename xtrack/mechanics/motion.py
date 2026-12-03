# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Bounded host motion records and rigid support-contact reconstruction."""

from dataclasses import dataclass

import numpy as np

from ..survey import Frame
from ..table import Table


COORDINATES = ('shift_x', 'shift_y', 'shift_s', 'rot_x_rad', 'rot_y_rad', 'rot_s_rad')


def sample_at(times, values, time_s, *, interpolation='linear', selection=slice(None)):
    if time_s < times[0] or time_s > times[-1]:
        raise ValueError('Requested time lies outside the computed motion record')
    index = int(np.searchsorted(times, time_s, side='right')) - 1
    first = values[index, selection]
    if interpolation == 'previous' or time_s == times[index]:
        return first
    weight = (time_s - times[index]) / (times[index + 1] - times[index])
    return first + weight * (values[index + 1, selection] - first)


def frozen_array(value):
    if np.iscomplexobj(value):
        raise ValueError('Motion samples must be real')
    array = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError('Motion samples must be finite')
    return np.frombuffer(array.tobytes(), dtype=float).reshape(array.shape)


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

    def workspace_bytes(self, n_times, n_targets):
        group_count = 1 if self.amplitude_groups is None else self.amplitudes.shape[1]
        return 8 * n_times * len(self.mode_names) * (4 * group_count + n_targets)

    def evaluate(self, time_s, positions_m):
        if len(positions_m) != len(self.target_names):
            raise ValueError('Modal motion channels must match source targets')
        times = checked_sample_times(time_s)
        if np.any(times < self.time_s[0]) or np.any(times > self.time_s[-1]):
            raise ValueError('Requested time lies outside the modal motion record')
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

    def fit_rigid_bodies(self, *, frames, feet_local_m, target_names=(), weights=None):
        """Weighted Kabsch fit of sampled contacts, not a force/dynamics model.

        Receivers are ordered body-major then foot-major. At least three
        noncollinear feet per body are needed to determine all rotations.
        Returns (RigidMotion, residual_rms_m), including deformation residuals.
        """
        frames = checked_frames(frames)
        if np.iscomplexobj(feet_local_m) or np.iscomplexobj(weights):
            raise ValueError('Support contacts and weights must be real')
        feet = np.asarray(feet_local_m, dtype=float)
        if feet.ndim == 2:
            feet = np.broadcast_to(feet, (len(frames), *feet.shape))
        if (
            feet.ndim != 3
            or feet.shape[0] != len(frames)
            or feet.shape[2] != 3
            or feet.shape[1] < 3
            or frames.shape != (len(feet), 4, 4)
            or not np.all(np.isfinite(feet))
        ):
            raise ValueError(
                'Use proper body frames and at least three finite feet per body'
            )
        count = feet.shape[1]
        weight = np.ones(count) if weights is None else np.asarray(weights, dtype=float)
        if (
            weight.shape != (count,)
            or np.any(weight <= 0)
            or not np.all(np.isfinite(weight))
        ):
            raise ValueError('Foot weights must be finite and positive')
        weight = weight / weight.sum()
        center = np.einsum('j,bjk->bk', weight, feet)
        centered = feet - center[:, None, :]
        if np.any(np.linalg.matrix_rank(centered) < 2):
            raise ValueError('Collinear feet do not determine all rigid rotations')
        receivers = (
            np.einsum('bij,bfj->bfi', frames[:, :3, :3], feet) + frames[:, None, :3, 3]
        )
        if self.positions_m.shape != (len(frames) * count, 3) or not np.allclose(
            receivers.reshape(-1, 3), self.positions_m, atol=1e-10, rtol=0
        ):
            raise ValueError(
                'Field receivers must match body-major nominal foot positions'
            )
        displacements = self.values.reshape(len(self.time_s), len(frames), count, 3)
        local = feet[None] + np.einsum(
            'bji,tbfj->tbfi', frames[:, :3, :3], displacements
        )
        moved_center = np.einsum('f,tbfj->tbj', weight, local)
        covariance = np.einsum(
            'bfi,tbfj,f->tbij', centered, local - moved_center[:, :, None], weight
        )
        uu, _, vh = np.linalg.svd(covariance)
        correction = np.broadcast_to(np.eye(3), covariance.shape).copy()
        correction[..., 2, 2] = np.linalg.det(
            np.swapaxes(vh, -1, -2) @ np.swapaxes(uu, -1, -2)
        )
        rotation = np.swapaxes(vh, -1, -2) @ correction @ np.swapaxes(uu, -1, -2)
        translation = moved_center - np.einsum('tbij,bj->tbi', rotation, center)
        fitted = np.einsum('tbij,bfj->tbfi', rotation, feet) + translation[:, :, None]
        residual = np.sqrt(
            np.einsum('tbfi,tbfi,f->tb', fitted - local, fitted - local, weight)
        )
        return RigidMotion(
            self.time_s,
            np.concatenate((translation, angles_from_matrix(rotation)), axis=-1),
            target_names,
        ), residual


def sample_field(
    source,
    *,
    time_s,
    positions_m,
    polarization=(0.0, 1.0, 0.0),
    max_memory_bytes=128 * 1024**2,
):
    """Sample one joint field at all receivers; scalar sources use polarization.

    A scalar source may supply one shared waveform (times,) or separate
    waveforms (times, receivers).
    This bounded host reference does not allocate a GPU time-by-body history.
    DisplacementPSD has dense spatial cost; account for that workspace too.
    """
    from .sources import _scalar_displacement_samples

    times, positions = checked_times(time_s), frozen_array(positions_m)
    if positions.ndim != 2 or positions.shape[1] != 3 or not len(positions):
        raise ValueError('Use nonempty receiver XYZ positions')
    if getattr(source, 'unit', 'm') != 'm':
        raise ValueError('A ground field requires displacement [m], not angular input')
    channels = len(positions)
    estimate = 112 * len(times) * channels + getattr(
        source, 'workspace_bytes', lambda nt, nr: 0
    )(len(times), channels)
    if (
        not isinstance(max_memory_bytes, int)
        or max_memory_bytes <= 0
        or estimate > max_memory_bytes
    ):
        raise ValueError(
            f'Estimated field workspace {estimate} bytes exceeds max_memory_bytes'
        )
    values = np.asarray(source.evaluate(time_s=times, positions_m=positions))
    if values.shape in ((len(times),), (len(times), channels)):
        values = _scalar_displacement_samples(values, times, positions)
        if np.iscomplexobj(polarization):
            raise ValueError('World polarization must be real')
        vector = np.asarray(polarization, dtype=float)
        if (
            vector.shape != (3,)
            or not np.all(np.isfinite(vector))
            or np.linalg.norm(vector) == 0
        ):
            raise ValueError('Use a finite nonzero world polarization')
        values = values[..., None] * (vector / np.linalg.norm(vector))
    elif getattr(source, 'frame', None) != 'world':
        raise ValueError('A vector displacement source must declare frame=world')
    return FieldMotion(times, positions, values)


def _compute_support_motion(source, bodies, *, time_s, floor_tilt, max_memory_bytes):
    """Small-displacement contact fit with floor tilt in unconstrained axes.

    Sample all distinct contact positions together to retain spatial coherence.
    The positional fit determines all observable rigid coordinates. Floor
    tilt supplies rotations not determined by positions.
    """
    from .local_deformations import rotation_increment

    times = checked_times(time_s)
    if floor_tilt not in ('auto', 'required', 'ignore'):
        raise ValueError("floor_tilt must be 'auto', 'required' or 'ignore'")

    frames = checked_frames([body.nominal_frame for body in bodies])
    contacts = [np.zeros((1, 3)) if body.feet_local_m is None
                else body.feet_local_m for body in bodies]
    counts = np.array([len(feet) for feet in contacts])
    positions = np.concatenate([
        feet @ frame[:3, :3].T + frame[:3, 3]
        for feet, frame in zip(contacts, frames)
    ])
    receivers, first_occurrence, inverse = np.unique(
        positions, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_occurrence)
    receivers = receivers[order]
    inverse = np.argsort(order)[inverse]
    # Reserve additional workspace beyond the guard in sample_field.
    # Include the per-body finite rotation workspace as well as the output
    # records and optional tilt values.
    reserved = len(times) * (160 * len(bodies) + 160 * len(positions) + 512)
    if not isinstance(max_memory_bytes, int) or max_memory_bytes <= reserved:
        raise ValueError('Support motion exceeds max_memory_bytes')
    field = sample_field(
        source, time_s=times, positions_m=receivers,
        max_memory_bytes=max_memory_bytes - reserved,
    )

    # Eliminate translation using the centroid. The remaining design matrix
    # describes omega cross r in local right-handed rigid-body coordinates.
    fits = []
    for feet in contacts:
        centroid = feet.mean(axis=0)
        centered = feet - centroid
        design = np.cross(np.eye(3)[:, None, :], centered[None, :, :])
        design = design.reshape(3, -1).T
        # Use the same numerical rank for the inverse and the null space.
        singular_values = np.linalg.svd(design, compute_uv=False)
        rank = np.count_nonzero(singular_values > 1e-12 * singular_values[0])
        inverse_design = np.linalg.pinv(design, rcond=1e-12)
        missing_rotation = np.eye(3) - inverse_design @ design
        fits.append((centroid, inverse_design, missing_rotation, rank))

    need_tilt = any(rank < 3 for _, _, _, rank in fits)
    tilt = None
    if need_tilt and floor_tilt != 'ignore':
        provider = getattr(source, 'evaluate_floor_tilt', None)
        if provider is not None:
            supplied = provider(time_s=times, positions_m=receivers)
            if supplied is not None:
                tilt = frozen_array(supplied)
                if tilt.shape != field.values.shape:
                    raise ValueError('Floor tilt must have shape (times, receivers, 3)')
        if tilt is None and floor_tilt == 'required':
            raise ValueError('The ground source does not supply floor tilt')

    values = np.zeros((len(times), len(bodies), 6))
    residual = np.empty((len(times), len(bodies)))
    first = 0
    for ib, (feet, frame, fit, count) in enumerate(zip(contacts, frames, fits, counts)):
        centroid, inverse_design, missing_rotation, rank = fit
        indices = inverse[first:first + count]
        first += count
        axes = frame[:3, :3]
        displacement = field.values[:, indices] @ axes
        mean = displacement.mean(axis=1)
        centered = displacement - mean[:, None, :]
        omega = centered.reshape(len(times), -1) @ inverse_design.T
        if rank < 3 and tilt is not None:
            reference = tilt[:, indices].mean(axis=1) @ axes
            omega += reference @ missing_rotation.T
        # Survey pitch has the opposite sign to a right-handed X rotation.
        angles = omega * [-1., 1., 1.]
        rotation = rotation_increment(*angles.T)
        # Preserve the centroid exactly under the finite tracking transform.
        translation = mean - rotation @ centroid
        values[:, ib, :3] = translation
        values[:, ib, 3:] = angles
        fitted = translation[:, None, :] + np.einsum('tij,fj->tfi', rotation, feet)
        residual[:, ib] = np.sqrt(np.mean(np.sum((fitted - displacement)**2, axis=2), axis=1))

    return RigidMotion(times, values, tuple(body.name for body in bodies)), residual
