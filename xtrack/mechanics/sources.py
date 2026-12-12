# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Prescribed motion sources for the experimental mechanics interface."""

from dataclasses import dataclass, replace
import math

import numpy as np

from .motion import checked_scalar

# Limit receiver-coefficient scratch for uncached continuous-field queries.
# The mode parameters and requested output samples are separate, unavoidable
# storage; one receiver's coefficients are the minimum indivisible block.
_SPECTRAL_RECEIVER_SCRATCH_BYTES = 8 * 1024**2
_ATL_BASIS_CACHE_BYTES = 128 * 1024**2


def _mode_angles(frequency, time_s, *, time_s_error=0., origin=0.):
    """Temporal phases of finite modes, retaining the compensated clock word."""
    frequency = np.asarray(frequency, dtype=float)[None, :]
    time = np.asarray(time_s, dtype=float)[:, None]
    local = time - origin
    part = local - time
    correction = (time - (local - part)) + (-origin - part) + time_s_error
    cycles = local * frequency
    angle = 2*np.pi*cycles + 2*np.pi*(correction*frequency)
    large = np.abs(cycles) >= 1048576.
    if np.any(large):
        ff, tt = np.broadcast_arrays(frequency, local)
        rounded = np.rint(cycles[large])
        if hasattr(math, 'fma'):
            frac = np.fromiter((math.fma(float(f), float(t), -float(r))
                                for f, t, r in zip(ff[large], tt[large], rounded)),
                               dtype=float, count=len(rounded))
        else:
            frac = []
            for f, t in zip(ff[large], tt[large]):
                a, b = float(f).as_integer_ratio()
                c, d = float(t).as_integer_ratio()
                frac.append((a*c % (b*d))/(b*d))
            frac = np.asarray(frac)
        residual = (correction*frequency)[large]
        angle[large] = 2*np.pi*(frac-np.rint(frac)+residual-np.rint(residual))
    return angle


def _sine_phase(frequency, time_s, phase, delay=0., *, time_s_error=0.):
    """Evaluate spectral lines with a bounded phase at large physical times."""
    time_s = np.asarray(time_s, dtype=float)
    local = time_s - delay
    cycles = frequency * local
    angle = (2 * np.pi * frequency) * (local + time_s_error) + phase
    large = np.abs(cycles) >= 1048576.
    if np.any(large):
        part = local - time_s
        error = (time_s - (local - part)) + (-np.asarray(delay) - part)
        if hasattr(math, 'fma'):
            fractions = np.fromiter(
                (math.fma(frequency, float(t), -float(np.rint(c)))
                 for t, c in zip(local[large], cycles[large])),
                dtype=float, count=np.count_nonzero(large),
            )
        else:
            numerator, denominator = float(frequency).as_integer_ratio()
            fractions = []
            for t in local[large]:
                a, b = float(t).as_integer_ratio()
                fractions.append((numerator*a % (denominator*b)) / (denominator*b))
            fractions = np.asarray(fractions)
        residual = frequency * (error[large] + time_s_error)
        angle[large] = 2*np.pi*(fractions-np.rint(fractions)
                                + residual-np.rint(residual)) + phase
    return np.sin(angle)


def _scalar_displacement_samples(values, time_s, positions_m):
    """Normalize one shared waveform or explicitly ordered receiver samples."""
    values = np.asarray(values)
    if np.iscomplexobj(values) or not np.all(np.isfinite(values)):
        raise ValueError('Scalar displacement samples must be finite and real')
    shape = (len(time_s), len(positions_m))
    if values.shape == (len(time_s),):
        values = np.broadcast_to(values[:, None], shape)
    if values.shape != shape:
        raise ValueError('Scalar displacement must have shape (times, receivers) or (times,)')
    return values



################################################################################
# Primitive motion inputs
################################################################################

def _evaluate_samples(knots, values, interpolation, time_s, positions_m, *,
                      broadcast_single=False, time_s_error=0.):
    from .motion import checked_sample_times, sample_at

    times = checked_sample_times(time_s)
    knots, values = np.asarray(knots), np.asarray(values)
    if np.any(times < knots[0]) or np.any(times > knots[-1]):
        raise ValueError('Requested time lies outside the time series')
    if values.ndim == 1:
        values = np.broadcast_to(values[:, None], (len(knots), len(positions_m)))
    elif broadcast_single and values.shape[1] == 1:
        values = np.broadcast_to(values, (len(knots), len(positions_m)) + values.shape[2:])
    if values.shape[1] != len(positions_m):
        raise ValueError('Time-series channels must match source targets')
    if time_s_error and len(times):
        return np.stack([
            sample_at(knots, values, time, interpolation=interpolation, time_s_error=time_s_error)
            for time in times
        ])
    if interpolation == 'previous':
        return values[np.searchsorted(knots, times, side='right') - 1].copy()
    flat = values.reshape(len(knots), -1)
    result = np.column_stack([np.interp(times, knots, col) for col in flat.T])
    return result.reshape((len(times),) + values.shape[1:])


@dataclass(frozen=True)
class TimeSeries:
    """Supplied scalar or six-coordinate motion, independent of provenance.

    Scalar values are (time,) or (time, receivers); joint values have shape
    (time, receivers, 6) in x, y, s, pitch, yaw, roll order. A mapping from
    coordinate names to arrays provides the same joint representation. A
    single receiver channel is shared by all explicitly selected receivers.
    """

    time_s: object
    values: object
    interpolation: str = 'linear'
    unit: str = 'm'

    def __post_init__(self):
        from .motion import checked_times, frozen_array

        times = checked_times(self.time_s)
        values = self.values
        if isinstance(values, dict):
            coordinates = ('x', 'y', 's', 'pitch', 'yaw', 'roll')
            if not values or set(values) - set(coordinates):
                raise ValueError('Use named rigid coordinates x/y/s/pitch/yaw/roll')
            arrays = {name: frozen_array(value) for name, value in values.items()}
            arrays = {name: value[:, None] if value.ndim == 1 else value
                      for name, value in arrays.items()}
            shape = next(iter(arrays.values())).shape
            if len(shape) != 2 or any(value.shape != shape for value in arrays.values()):
                raise ValueError('Named time-series channels must have matching shapes')
            values = np.stack([arrays.get(name, np.zeros(shape)) for name in coordinates], axis=-1)
        values = frozen_array(values)
        if (values.ndim not in (1, 2, 3) or values.shape[0] != len(times)
                or (values.ndim > 1 and values.shape[1] == 0)
                or (values.ndim == 3 and values.shape[2] != 6)):
            raise ValueError('Use matching scalar or six-coordinate time-series samples')
        if self.interpolation not in ('linear', 'previous'):
            raise ValueError("interpolation must be 'linear' or 'previous'")
        if self.unit not in ('m', 'rad'):
            raise ValueError("TimeSeries unit must be 'm' or 'rad'")
        object.__setattr__(self, 'time_s', times)
        object.__setattr__(self, 'values', values)

    @property
    def frame(self):
        return 'body_local_rigid' if self.values.ndim == 3 else 'body_local'

    def evaluate(self, time_s, positions_m, *, time_s_error=0.):
        return _evaluate_samples(self.time_s, self.values, self.interpolation,
                                 time_s, positions_m, broadcast_single=True,
                                 time_s_error=time_s_error)

    def to_dict(self):
        return dict(time_s=self.time_s.tolist(), values=self.values.tolist(),
                    interpolation=self.interpolation, unit=self.unit)


@dataclass(frozen=True)
class Spectrum:
    """Deterministic spectral lines, with peak amplitudes and phases at t=0.

    Frequencies are in Hz, phases in rad and amplitudes in m or rad. Unlike a
    PSD, this description fixes the waveform, with no stochastic realization.
    """

    frequency_hz: tuple
    amplitude: tuple
    phase_rad: object = 0.
    unit: str = 'm'
    frame = 'body_local'

    def __post_init__(self):
        if self.unit not in ('m', 'rad'):
            raise ValueError("Spectrum unit must be 'm' or 'rad'")
        if any(np.iscomplexobj(v) for v in (self.frequency_hz, self.amplitude, self.phase_rad)):
            raise ValueError('Spectrum lines must be real')
        f = np.atleast_1d(np.asarray(self.frequency_hz, dtype=float))
        a = np.atleast_1d(np.asarray(self.amplitude, dtype=float))
        phase = np.asarray(self.phase_rad, dtype=float)
        if phase.ndim == 0:
            phase = np.full(f.shape, phase)
        if (f.ndim != 1 or not len(f) or a.shape != f.shape or phase.shape != f.shape
                or np.any(f < 0) or not all(np.all(np.isfinite(v)) for v in (f, a, phase))):
            raise ValueError('Use matching finite spectral lines and nonnegative frequencies')
        for name, value in (('frequency_hz', f), ('amplitude', a), ('phase_rad', phase)):
            object.__setattr__(self, name, tuple(value))

    @staticmethod
    def _evaluate_lines(time_s, frequency_hz, amplitude, phase_rad, *, time_s_error=0.):
        time_s = np.asarray(time_s)
        values = np.zeros(time_s.shape)
        for f, a, phase in zip(frequency_hz, amplitude, phase_rad):
            values += a * _sine_phase(f, time_s, phase, time_s_error=time_s_error)
        return values

    def evaluate(self, time_s, positions_m, *, time_s_error=0.):
        values = self._evaluate_lines(time_s, self.frequency_hz, self.amplitude,
                                      self.phase_rad, time_s_error=time_s_error)
        return np.broadcast_to(values[:, None], (len(time_s), len(positions_m))).copy()


def _interpolate_density(f, knots, density, interpolation):
    result = np.interp(f, knots, density, left=0., right=0.)
    if interpolation == 'loglog':
        indices = np.clip(np.searchsorted(knots, f, side='right') - 1, 0, len(knots)-2)
        left, right = knots[indices], knots[indices+1]
        a, b = density[indices], density[indices+1]
        # Intervals touching zero retain linear interpolation, including DC.
        valid = (f >= left) & (f <= right) & (left > 0) & (a > 0) & (b > 0)
        result[valid] = a[valid] * np.exp(
            np.log(b[valid]/a[valid]) * np.log(f[valid]/left[valid]) / np.log(right[valid]/left[valid])
        )
    return result


def _csd_normalized(matrix):
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
    if np.any(diagonal.real < 0) or np.any(diagonal.imag != 0):
        raise ValueError('CSD diagonal must be real and nonnegative')
    scales = np.sqrt(diagonal.real)
    denominator = scales[..., :, None] * scales[..., None, :]
    if np.any((denominator == 0) & (matrix != 0)):
        raise ValueError('Zero-power CSD channels cannot have cross power')
    normalized = np.divide(matrix, denominator, out=np.zeros_like(matrix, dtype=complex),
                           where=denominator != 0)
    if not np.allclose(normalized, np.swapaxes(normalized.conj(), -1, -2), rtol=0., atol=1e-12):
        raise ValueError('CSD must be Hermitian')
    return normalized, scales


def _csd_factor(matrix):
    normalized, scales = _csd_normalized(matrix)
    eigenvalues, vectors = np.linalg.eigh(normalized)
    if np.any(eigenvalues < -1e-12):
        raise ValueError('CSD must be positive semidefinite')
    tolerance = 64 * np.finfo(float).eps * np.maximum(1., eigenvalues[..., -1:])
    eigenvalues[np.abs(eigenvalues) < tolerance] = 0.
    return scales[..., :, None] * vectors * np.sqrt(np.maximum(eigenvalues, 0.))[..., None, :]


def _interpolate_csd(f, knots, matrix, interpolation):
    normalized, _ = _csd_normalized(matrix)
    source = normalized if interpolation == 'loglog' else matrix
    flat = source.reshape(len(knots), -1)
    interpolated = np.column_stack([np.interp(f, knots, col, left=0., right=0.)
                                    for col in flat.T]).reshape(len(f), 6, 6)
    if interpolation == 'loglog':
        diagonal = np.diagonal(matrix, axis1=-2, axis2=-1).real
        scales = np.sqrt(np.column_stack([
            _interpolate_density(f, knots, col, interpolation) for col in diagonal.T
        ]))
        interpolated *= scales[..., :, None] * scales[..., None, :]
        # Interpolating a zero-power endpoint must not suppress diagonal power.
        ii = np.arange(6)
        interpolated[:, ii, ii] = scales**2
    return interpolated


@dataclass(frozen=True)
class PSD:
    """One-sided scalar PSD or joint six-coordinate cross-spectral density.

    Scalar density is in m²/Hz or rad²/Hz; matrix density is shaped
    (frequency, 6, 6) in x, y, s, pitch, yaw, roll order, with mixed units.
    A complex matrix must be Hermitian positive semidefinite. ``linear``
    interpolates the density, while ``loglog`` interpolates positive diagonal
    densities in log space and coherency linearly; intervals touching zero
    use linear density interpolation. Power is zero outside the stated band.

    ``method='fft'`` uses a finite periodic realization on a uniform grid,
    excluding DC and Nyquist. Reuse one joint record for all its receivers.
    ``method='modes'`` defines a continuous approximate spatial field with
    stable receiver subsets. A joint CSD uses one shared spatial correlation
    law, or independent coordinate fields for a diagonal CSD.

    Correlation is exp(-Euclidean anchor separation/length). A six-vector of
    lengths is supported for diagonal joint density. An optional Gaussian
    regional amplitude gain exp(-r²/(2 width²)) is independent of coherence.
    Neither spatial prescription infers structural propagation or force response.
    """

    frequency_hz: tuple
    density: tuple
    seed: int
    correlation_length_m: float | None = None
    interpolation: str = 'linear'
    unit: str = 'm'
    method: str = 'fft'
    n_modes: int = 2048
    region_center_m: tuple | None = None
    region_width_m: float | None = None

    @property
    def frame(self):
        return 'body_local_rigid' if np.ndim(self.density) == 3 else 'body_local'

    def __post_init__(self):
        if np.iscomplexobj(self.frequency_hz):
            raise ValueError('PSD frequencies must be real')
        if np.ndim(self.density) == 1 and np.iscomplexobj(self.density):
            raise ValueError('Scalar PSD density must be real')
        f, s = (
            np.asarray(self.frequency_hz, dtype=float),
            np.asarray(self.density),
        )
        joint = f.ndim == 1 and s.ndim == 3 and s.shape == (len(f), 6, 6)
        scalar = s.ndim == 1 and s.shape == f.shape and not np.iscomplexobj(s)
        if (
            f.ndim != 1
            or len(f) < 2
            or not (scalar or joint)
            or f[0] < 0
            or np.any(np.diff(f) <= 0)
            or not np.all(np.isfinite(f))
            or not np.all(np.isfinite(s))
            or (scalar and np.any(s < 0))
        ):
            raise ValueError(
                'Use increasing frequencies and finite scalar PSD or (frequency, 6, 6) CSD'
            )
        if self.unit not in ('m', 'rad'):
            raise ValueError("PSD unit must be 'm' or 'rad'")
        if self.interpolation not in ('linear', 'loglog'):
            raise ValueError("Use PSD interpolation='linear' or 'loglog'")
        if joint:
            s = np.asarray(s, dtype=complex)
            _csd_factor(s)  # Validate in dimensionless normalized coordinates.
            s = np.frombuffer(s.tobytes(), dtype=complex).reshape(s.shape)
        if (
            isinstance(self.seed, (bool, np.bool_))
            or not isinstance(self.seed, (int, np.integer))
            or self.seed < 0
        ):
            raise ValueError('seed must be a nonnegative integer')
        length = self.correlation_length_m
        if length is not None:
            if joint and np.ndim(length) == 1:
                lengths = np.asarray(length, dtype=float)
                off_diagonal = s.copy()
                ii = np.arange(6)
                off_diagonal[:, ii, ii] = 0.
                if (lengths.shape != (6,) or not np.all(np.isfinite(lengths))
                        or np.any(lengths <= 0) or np.any(off_diagonal != 0)):
                    raise ValueError('Per-coordinate correlation lengths require a diagonal six-channel PSD')
                length = tuple(lengths)
            else:
                length = checked_scalar(length, 'correlation_length_m')
                if length <= 0:
                    raise ValueError('correlation_length_m must be finite and positive')
        object.__setattr__(self, 'frequency_hz', tuple(f))
        object.__setattr__(self, 'density', s if joint else tuple(np.asarray(s, dtype=float)))
        object.__setattr__(self, 'seed', int(self.seed))
        object.__setattr__(self, 'correlation_length_m', length)
        if (self.region_center_m is None) != (self.region_width_m is None):
            raise ValueError('Specify both region_center_m and region_width_m')
        if self.region_center_m is not None:
            centre = _world_vector(self.region_center_m, 'region_center_m')
            width = checked_scalar(self.region_width_m, 'region_width_m')
            if width <= 0:
                raise ValueError('region_width_m must be positive')
            object.__setattr__(self, 'region_center_m', centre)
            object.__setattr__(self, 'region_width_m', width)
        if self.method not in ('fft', 'modes'):
            raise ValueError("Use PSD method='fft' or 'modes'")
        if self.method == 'modes':
            if joint:
                diagonal = np.diagonal(s, axis1=-2, axis2=-1).real
                off_diagonal = s.copy()
                ii = np.arange(6)
                off_diagonal[:, ii, ii] = 0.
                if np.any(off_diagonal != 0):
                    continuous = _JointCSDModeField.from_psd(self)
                else:
                    lengths = length if isinstance(length, tuple) else (length,) * 6
                    seeds = np.random.SeedSequence(self.seed).spawn(6)
                    components = tuple(
                        None if not np.any(diagonal[:, axis]) else _ScalarModeField(
                            self.frequency_hz, diagonal[:, axis],
                            int(seeds[axis].generate_state(1, dtype=np.uint64)[0]),
                            lengths[axis], n_modes=self.n_modes, interpolation=self.interpolation,
                        ) for axis in range(6)
                    )
                    continuous = _JointModeField(components)
            else:
                continuous = _ScalarModeField(
                    self.frequency_hz, self.density, self.seed, length,
                    n_modes=self.n_modes, interpolation=self.interpolation,
                )
            object.__setattr__(self, '_continuous', continuous)

    def _spatial_gain(self, positions_m):
        if self.region_center_m is None:
            return np.ones(len(positions_m))
        distance2 = np.sum((np.asarray(positions_m) - self.region_center_m)**2, axis=1)
        return np.exp(-distance2 / (2*self.region_width_m**2))

    def evaluate(self, time_s, positions_m):
        if self.method == 'modes':
            values = self._continuous.evaluate(time_s, positions_m)
            if self.region_center_m is None:
                return values
            gain = self._spatial_gain(positions_m)
            return values * (gain[None, :, None] if values.ndim == 3 else gain[None, :])
        replay = self._prepare_fourier(time_s, positions_m)
        return replay.evaluate(time_s, positions_m)

    def _prepare_fourier(self, time_s, positions_m):
        count, channels = len(time_s), len(positions_m)
        if count < 2:
            raise ValueError(
                'A PSD requires compute_time_series(time_s=...) before applying it'
            )
        dt = (time_s[-1] - time_s[0]) / (count - 1)
        tolerance = 64 * np.finfo(float).eps * max(abs(time_s[0]), abs(time_s[-1]), dt)
        if (
            dt <= 0
            or tolerance >= 0.01 * dt
            or not np.allclose(
                time_s, time_s[0] + dt * np.arange(count), rtol=0, atol=tolerance
            )
        ):
            raise ValueError('PSD sampling requires uniformly spaced increasing times')
        f = np.fft.rfftfreq(count, dt)
        input_f, input_s = np.asarray(self.frequency_hz), np.asarray(self.density)
        joint = input_s.ndim == 3
        power = np.trace(input_s, axis1=-2, axis2=-1).real if joint else input_s
        active_intervals = (power[:-1] + power[1:]) > 0
        band_end = np.max(input_f[1:][active_intervals], initial=0.0)
        nyquist = 0.5 / dt
        if (
            band_end > nyquist
            or np.interp(nyquist, input_f, power, left=0, right=0) > 0
        ):
            raise ValueError('PSD band must lie below Nyquist; reduce the time step')
        s = (_interpolate_csd(f, input_f, input_s, self.interpolation) if joint
             else _interpolate_density(f, input_f, input_s, self.interpolation))
        s[0] = 0.0
        # Require no power at the unpaired Nyquist endpoint in an even record.
        if count % 2 == 0:
            s[-1] = 0.0
        def spatial_factor(length):
            distances = np.linalg.norm(positions_m[:, None] - positions_m[None, :], axis=-1)
            correlation = np.exp(-distances / length)
            eigenvalues, eigenvectors = np.linalg.eigh(correlation)
            tolerance = 128 * np.finfo(float).eps * channels * max(1.0, eigenvalues[-1])
            eigenvalues[np.abs(eigenvalues) < tolerance] = 0.0
            return eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.0))[None, :]

        length = self.correlation_length_m
        per_coordinate = isinstance(length, tuple)
        factor = None if length is None or per_coordinate else spatial_factor(length)
        rng = np.random.default_rng(self.seed)
        if joint:
            quadratures = rng.standard_normal((2, len(f), channels, 6))
            if factor is not None:
                quadratures = np.einsum('ij,afjk->afik', factor, quadratures)
            elif per_coordinate:
                for axis, axis_length in enumerate(length):
                    if np.any(s[:, axis, axis]):
                        quadratures[..., axis] = quadratures[..., axis] @ spatial_factor(axis_length).T
            noise = quadratures[0] + 1j * quadratures[1]
            if per_coordinate:
                coefficients = noise * np.sqrt(np.diagonal(s, axis1=-2, axis2=-1).real)[:, None, :]
            else:
                coefficients = np.einsum('fij,frj->fri', _csd_factor(s), noise)
            coefficients *= np.sqrt(count / dt / 4)
            bins = np.flatnonzero(np.trace(s, axis1=-2, axis2=-1).real)
        else:
            quadratures = rng.standard_normal((2, len(f), channels))
            if factor is not None:
                quadratures = quadratures @ factor.T
            coefficients = (quadratures[0] + 1j * quadratures[1]) * np.sqrt(
                count / dt * s[:, None] / 4
            )
            bins = np.flatnonzero(s)
        if self.region_center_m is not None:
            gain = self._spatial_gain(positions_m)
            coefficients *= gain[None, :, None] if joint else gain[None, :]
        active = coefficients[bins]
        bins.flags.writeable = active.flags.writeable = False
        return _FourierReplay(count, dt, bins, active, self.unit)

    def to_dict(self):
        density = np.asarray(self.density)
        result = dict(frequency_hz=self.frequency_hz, density=density.real.tolist(),
                      seed=self.seed, correlation_length_m=self.correlation_length_m,
                      interpolation=self.interpolation, unit=self.unit,
                      method=self.method, n_modes=self.n_modes,
                      region_center_m=self.region_center_m, region_width_m=self.region_width_m)
        if density.ndim == 3:
            result['density_imag'] = density.imag.tolist()
        return result



################################################################################
# Derived source helpers
################################################################################

@dataclass(frozen=True)
class Harmonic:
    """Scalar peak displacement [m] or angle [rad], sin(2 pi f t + phase).

    unit must match the binding's translation or angular component.
    """

    amplitude: float
    frequency_hz: float
    phase_rad: float = 0.0
    unit: str = 'm'
    frame = 'body_local'

    def __post_init__(self):
        if self.unit not in ('m', 'rad'):
            raise ValueError("Harmonic unit must be 'm' or 'rad'")
        for name in ('amplitude', 'frequency_hz', 'phase_rad'):
            object.__setattr__(self, name, checked_scalar(getattr(self, name), name))
        if self.frequency_hz < 0:
            raise ValueError('frequency_hz must be nonnegative')

    def evaluate(self, time_s, positions_m, *, time_s_error=0.):
        values = Spectrum._evaluate_lines(
            time_s, (self.frequency_hz,), (self.amplitude,), (self.phase_rad,),
            time_s_error=time_s_error,
        )
        return np.broadcast_to(values[:, None], (len(time_s), len(positions_m))).copy()


class LiveValue:
    """Current applied scalar position [m] or angle [rad].

    Update value between tracking calls. Bind as a live body-local source:
    evaluation reads the current value without advancing an actuator model.
    The source retains no history; use record_applied_sources for replay.
    """

    frame = 'body_local'

    def __init__(self, value=0., *, unit='m'):
        if unit not in ('m', 'rad'):
            raise ValueError("LiveValue unit must be 'm' or 'rad'")
        self._unit = unit
        self.value = value

    @property
    def unit(self):
        return self._unit

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        self._value = checked_scalar(value, 'LiveValue value')

    def evaluate(self, time_s, positions_m):
        return np.full((len(time_s), len(positions_m)), self.value)

    def __repr__(self):
        return f'LiveValue(value={self.value!r}, unit={self.unit!r})'

    def to_dict(self):
        return dict(value=self.value, unit=self.unit)


class _PropagatedMotion:
    """Common evaluation of a single excitation at delayed receiver times."""

    frame = 'world'

    def _evaluate_propagated(self, time_s, positions_m, port, gains, delays):
        time_s = np.asarray(time_s)
        waveform = self.waveform
        if type(waveform) is Harmonic:
            signals = waveform.amplitude * _sine_phase(
                waveform.frequency_hz, time_s[:, None], waveform.phase_rad, delays)
        else:
            signals = np.column_stack([
                _scalar_displacement_samples(
                    waveform.evaluate(time_s=time_s-delay, positions_m=port),
                    time_s-delay, port,
                )[:, 0]
                for delay in delays
            ])
        return (signals * gains[None, :])[..., None] * np.asarray(self.polarization)


def _world_vector(value, name, *, normalize=False):
    if np.iscomplexobj(value):
        raise ValueError(f'{name} must be a finite real XYZ vector')
    value = np.asarray(value, dtype=float)
    if value.shape != (3,) or not np.all(np.isfinite(value)):
        raise ValueError(f'{name} must be a finite XYZ vector')
    if normalize:
        norm = np.linalg.norm(value)
        if norm == 0:
            raise ValueError(f'{name} must be nonzero')
        value = value / norm
    return tuple(value)


@dataclass(frozen=True, init=False)
class PlaneWave(_PropagatedMotion):
    """Uniform-gain, directional propagation of one scalar displacement input."""

    waveform: object
    direction: tuple
    speed_m_s: float
    polarization: tuple
    origin_m: tuple

    def __init__(self, amplitude=None, frequency_hz=None, direction=None, speed_m_s=None,
                 polarization=(0., 1., 0.), origin_m=(0., 0., 0.), phase_rad=0.,
                 *, source=None, waveform=None):
        # Legacy single-harmonic spelling also feeds the same waveform path.
        if source is not None and waveform is not None:
            raise ValueError('Specify one plane-wave source')
        waveform = source if source is not None else waveform
        if waveform is None:
            waveform = Harmonic(amplitude, frequency_hz, phase_rad)
        elif amplitude is not None or frequency_hz is not None or phase_rad != 0.:
            raise ValueError('Specify source or harmonic parameters, not both')
        speed = checked_scalar(speed_m_s, 'speed_m_s')
        if isinstance(waveform, (LiveValue, CrossSpectralDensity, ATLGroundMotion)):
            raise ValueError(f'{type(waveform).__name__} is a body-local input, not a spatial waveform')
        if (speed <= 0 or getattr(waveform, 'frame', None) != 'body_local'
                or getattr(waveform, 'unit', 'm') != 'm'):
            raise ValueError('Use a scalar displacement waveform and positive propagation speed')
        for name, value in (
            ('waveform', waveform), ('speed_m_s', speed),
            ('direction', _world_vector(direction, 'direction', normalize=True)),
            ('polarization', _world_vector(polarization, 'polarization', normalize=True)),
            ('origin_m', _world_vector(origin_m, 'origin_m')),
        ):
            object.__setattr__(self, name, value)

    @property
    def amplitude(self):
        return self.waveform.amplitude

    @property
    def frequency_hz(self):
        return self.waveform.frequency_hz

    @property
    def phase_rad(self):
        return self.waveform.phase_rad

    def _delays(self, positions_m):
        # Separate terms keep a distant origin exact when its delay is representable.
        return (np.asarray(positions_m) @ self.direction / self.speed_m_s
                - np.dot(self.origin_m, self.direction) / self.speed_m_s)

    def _relative_delays(self, positions_m, reference_m):
        return (np.asarray(positions_m) - reference_m) @ self.direction / self.speed_m_s

    def _gains(self, positions_m):
        return np.ones(len(positions_m))

    def evaluate(self, time_s, positions_m):
        return self._evaluate_propagated(time_s, positions_m, np.array([self.origin_m]),
                                         self._gains(positions_m), self._delays(positions_m))

    def to_dict(self):
        return dict(waveform=encode_source(self.waveform), direction=self.direction,
                    speed_m_s=self.speed_m_s, polarization=self.polarization, origin_m=self.origin_m)


@dataclass(frozen=True, init=False)
class PointSource(_PropagatedMotion):
    """One latent displacement source with prescribed gain and travel delay.

    gain = exp(-distance/decay_length_m); speed [m/s] gives distance/speed delay.
    This is an explicit illustrative coupling law, not inferred pump/floor
    elasticity. The waveform is a scalar displacement, not an applied force.
    Measured input must include all required delayed prehistory.
    """

    waveform: object
    position_m: tuple
    decay_length_m: float
    speed_m_s: float
    polarization: tuple = (0.0, 1.0, 0.0)
    frame = 'world'

    def __init__(self, waveform=None, position_m=None, decay_length_m=None,
                 speed_m_s=None, polarization=(0., 1., 0.), *, source=None,
                 attenuation_length_m=None):
        if source is not None and waveform is not None:
            raise ValueError('Specify one point-source waveform')
        if attenuation_length_m is not None and decay_length_m is not None:
            raise ValueError('Specify one attenuation length')
        for name, value in (
            ('waveform', source if source is not None else waveform),
            ('position_m', position_m),
            ('decay_length_m', attenuation_length_m if attenuation_length_m is not None else decay_length_m),
            ('speed_m_s', speed_m_s), ('polarization', polarization),
        ):
            object.__setattr__(self, name, value)
        self.__post_init__()

    def __post_init__(self):
        if isinstance(self.waveform, (LiveValue, CrossSpectralDensity, ATLGroundMotion)):
            raise ValueError(f'{type(self.waveform).__name__} is a body-local input, not a spatial waveform')
        for name in ('decay_length_m', 'speed_m_s'):
            object.__setattr__(self, name, checked_scalar(getattr(self, name), name))
        if any(
            np.iscomplexobj(value)
            for value in (
                self.position_m,
                self.polarization,
            )
        ):
            raise ValueError('Source geometry and propagation parameters must be real')
        position, polarization = (
            np.asarray(self.position_m, dtype=float),
            np.asarray(self.polarization, dtype=float),
        )
        if (
            position.shape != (3,)
            or polarization.shape != (3,)
            or not np.all(np.isfinite(position))
            or not np.all(np.isfinite(polarization))
            or np.linalg.norm(polarization) == 0
            or min(self.decay_length_m, self.speed_m_s) <= 0
            or getattr(self.waveform, 'frame', None) != 'body_local'
            or getattr(self.waveform, 'unit', 'm') != 'm'
        ):
            raise ValueError(
                'Use finite position, displacement waveform, polarization, positive length/speed'
            )
        object.__setattr__(self, 'position_m', tuple(position))
        object.__setattr__(
            self, 'polarization', tuple(polarization / np.linalg.norm(polarization))
        )

    def _delays(self, positions_m):
        return np.linalg.norm(np.asarray(positions_m) - self.position_m, axis=1) / self.speed_m_s

    def _relative_delays(self, positions_m, reference_m):
        # |a| - |b| = (a - b).(a + b) / (|a| + |b|), without cancellation.
        a = np.asarray(positions_m) - self.position_m
        b = np.asarray(reference_m) - self.position_m
        total = np.linalg.norm(a, axis=-1) + np.linalg.norm(b)
        difference = np.sum((a - b) * (a + b), axis=-1)
        return np.divide(difference, total, out=np.zeros_like(total),
                         where=total > 0) / self.speed_m_s

    def _gains(self, positions_m):
        return np.exp(-self._delays(positions_m) * self.speed_m_s / self.decay_length_m)

    def evaluate(self, time_s, positions_m):
        return self._evaluate_propagated(time_s, positions_m, np.array([self.position_m]),
                                         self._gains(positions_m), self._delays(positions_m))

    def to_dict(self):
        return dict(
            waveform=encode_source(self.waveform),
            position_m=self.position_m,
            decay_length_m=self.decay_length_m,
            speed_m_s=self.speed_m_s,
            polarization=self.polarization,
        )



################################################################################
# Numerical realization backends
################################################################################

@dataclass(frozen=True)
class _FourierReplay:
    """One FFT draw, with global phases and a sparse set of active bins."""

    count: int
    dt: float
    bins: np.ndarray
    coefficients: np.ndarray
    unit: str
    frame = 'body_local'

    def evaluate(self, time_s, positions_m):
        times = np.asarray(time_s)
        frequencies = self.bins / (self.count * self.dt)
        shape = self.coefficients.shape[1:]
        coefficients_flat = self.coefficients.reshape(len(self.bins), int(np.prod(shape)))
        if len(times) == self.count:
            relative = self.dt * np.arange(self.count)
            tolerance = 64 * np.finfo(float).eps * max(abs(times[0]), abs(times[-1]), self.dt)
            if np.allclose(times, times[0] + relative, rtol=0., atol=tolerance):
                # Uniform grids, including a constant propagation delay,
                # retain the cheap inverse FFT used for record construction.
                coefficients = np.zeros((self.count // 2 + 1, np.prod(shape)), complex)
                coefficients[self.bins] = (
                    np.exp(2j * np.pi * frequencies * times[0])[:, None] * coefficients_flat
                )
                return np.fft.irfft(coefficients, n=self.count, axis=0).reshape((len(times),) + shape)
        phase = np.exp(2j * np.pi * times[:, None] * frequencies)
        # The PSD generator excludes DC and Nyquist.
        return ((phase @ coefficients_flat).real * (2. / self.count)).reshape((len(times),) + shape)


def _sample_mode_frequencies(frequency_hz, density, interpolation, n_modes, rng):
    """Draw frequencies from a one-sided scalar PSD and return its variance."""
    if not isinstance(n_modes, int) or isinstance(n_modes, bool) or n_modes < 16:
        raise ValueError('Use at least 16 random modes')
    f, s = np.array(frequency_hz), np.array(density)
    area = 0.5 * (s[1:] + s[:-1]) * np.diff(f)
    log_intervals = (f[:-1] > 0) & (s[:-1] > 0) & (s[1:] > 0)
    if interpolation == 'linear':
        log_intervals[:] = False
    exponent = np.zeros_like(area)
    if np.any(log_intervals):
        k = log_intervals
        log_ratio = np.log(f[1:][k] / f[:-1][k])
        exponent[k] = 1. + np.log(s[1:][k] / s[:-1][k]) / log_ratio
        p = exponent[k]
        integral = log_ratio.copy()
        nonzero = np.abs(p) > 1e-12
        integral[nonzero] = np.expm1(p[nonzero] * log_ratio[nonzero]) / p[nonzero]
        area[k] = s[:-1][k] * f[:-1][k] * integral
    variance = area.sum()
    if variance <= 0:
        raise ValueError('Spectral ground motion needs positive integrated PSD')
    cumulative = np.concatenate(([0.0], np.cumsum(area)))
    draw = rng.random(n_modes) * variance
    index = np.minimum(
        np.searchsorted(cumulative, draw, side='right') - 1, len(area) - 1
    )
    slope = (s[index + 1] - s[index]) / (f[index + 1] - f[index])
    local_area = draw - cumulative[index]
    root = np.sqrt(np.maximum(0.0, s[index] ** 2 + 2 * slope * local_area))
    denominator = s[index] + root
    offset = np.divide(
        2 * local_area, denominator, out=np.zeros_like(draw), where=denominator > 0
    )
    frequencies = f[index] + offset
    log_draw = log_intervals[index]
    if np.any(log_draw):
        idx = index[log_draw]
        p = exponent[idx]
        normalized = local_area[log_draw] / (s[idx] * f[idx])
        log_offset = normalized.copy()
        nonzero = np.abs(p) > 1e-12
        log_offset[nonzero] = np.log1p(p[nonzero] * normalized[nonzero]) / p[nonzero]
        frequencies[log_draw] = f[idx] * np.exp(log_offset)
    return frequencies, variance


@dataclass(frozen=True)
class _ScalarModeField:
    """Continuous stationary approximate field with bounded random modes.

    One-sided displacement PSD [m²/Hz]; exp(-Euclidean d/length) amplitude
    coherency in expectation. Frequencies are sampled from the normalized PSD;
    isotropic Cauchy wavevectors and shared phases define one field everywhere.
    Time chunks, receiver subsets/order and selected diagnostics do not change
    this field. Finite modes approximate the spectrum/covariance (not exact
    measured ground); mode rank and sampling error must be checked explicitly.
    This random feature model is prescribed displacement, not an elastic medium.
    """

    frequency_hz: tuple
    density: tuple
    seed: int
    correlation_length_m: float
    n_modes: int = 2048
    interpolation: str = 'linear'
    frame = 'body_local'
    unit = 'm'

    def __post_init__(self):
        if self.correlation_length_m is None:
            raise ValueError("PSD method='modes' requires correlation_length_m")
        specification = PSD(
            self.frequency_hz, self.density, self.seed, self.correlation_length_m,
            interpolation=self.interpolation,
        )
        object.__setattr__(self, 'frequency_hz', specification.frequency_hz)
        object.__setattr__(self, 'density', specification.density)
        object.__setattr__(self, 'seed', specification.seed)
        object.__setattr__(self, 'correlation_length_m', specification.correlation_length_m)
        rng = np.random.default_rng(self.seed)
        frequencies, variance = _sample_mode_frequencies(
            self.frequency_hz, self.density, self.interpolation, self.n_modes, rng,
        )
        wavevectors = rng.standard_normal((self.n_modes, 3)) / (
            np.maximum(np.abs(rng.standard_normal(self.n_modes)), np.finfo(float).tiny)[
                :, None
            ]
            * self.correlation_length_m
        )
        for name, value in (
            ('_frequencies', frequencies),
            ('_wavevectors', wavevectors),
            ('_phases', rng.uniform(0.0, 2 * np.pi, self.n_modes)),
        ):
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        object.__setattr__(self, '_amplitude', np.sqrt(2 * variance / self.n_modes))

    def evaluate(self, time_s, positions_m):
        positions = np.asarray(positions_m)
        count = len(positions)
        size = 8 * self.n_modes * (2 * count + 1)
        if size <= _SPECTRAL_RECEIVER_SCRATCH_BYTES or count <= 1:
            return self._prepare_receivers(positions).evaluate(time_s, positions)
        per_chunk = max(1, (_SPECTRAL_RECEIVER_SCRATCH_BYTES // (8*self.n_modes) - 1) // 2)
        output = np.empty((len(time_s), count))
        for first in range(0, count, per_chunk):
            last = min(first+per_chunk, count)
            receivers = positions[first:last]
            output[:, first:last] = self._prepare_receivers(receivers).evaluate(time_s, receivers)
        return output

    def _prepare_receivers(self, positions_m):
        phase = np.asarray(positions_m) @ self._wavevectors.T
        phase += self._phases
        cosine = np.cos(phase)
        np.sin(phase, out=phase)
        return _SpectralReceivers(2 * np.pi * self._frequencies, self._amplitude, cosine, phase)


@dataclass(frozen=True)
class _SpectralReceivers:
    angular_frequencies: np.ndarray
    amplitude: float
    cosine: np.ndarray
    sine: np.ndarray
    frame = 'body_local'
    unit = 'm'

    def evaluate(self, time_s, positions_m):
        phase = np.asarray(time_s)[:, None] * self.angular_frequencies
        return self.amplitude * (
            np.sin(phase) @ self.cosine.T + np.cos(phase) @ self.sine.T
        )



@dataclass(frozen=True)
class _JointModeField:
    """Independent continuous component fields in the canonical rigid order."""

    components: tuple

    def evaluate(self, time_s, positions_m):
        values = np.zeros((len(time_s), len(positions_m), 6))
        for index, source in enumerate(self.components):
            if source is not None:
                values[..., index] = source.evaluate(time_s, positions_m)
        return values


@dataclass(frozen=True)
class _JointCSDModeField:
    """Joint cross spectra with a common stationary spatial coherency law."""

    frequencies: np.ndarray
    wavevectors: np.ndarray
    coefficients: np.ndarray

    @classmethod
    def from_psd(cls, source):
        # Normalize marginal densities before constructing a sampling proposal:
        # translations and angles must not be added as if they had equal units.
        matrix = np.asarray(source.density)
        diagonal = np.diagonal(matrix, axis1=-2, axis2=-1).real
        scales = diagonal.max(axis=0)
        proposal = np.sum(np.divide(diagonal, scales,
                                    out=np.zeros_like(diagonal), where=scales > 0), axis=1)
        seeds = np.random.SeedSequence(source.seed).spawn(2)
        sampler = _ScalarModeField(
            source.frequency_hz, proposal,
            int(seeds[0].generate_state(1, dtype=np.uint64)[0]),
            source.correlation_length_m, n_modes=source.n_modes,
        )
        frequencies = sampler._frequencies
        knots = np.asarray(source.frequency_hz)
        density = _interpolate_csd(frequencies, knots, matrix, source.interpolation)
        weight = np.interp(frequencies, knots, proposal)
        rng = np.random.default_rng(seeds[1])
        noise = rng.standard_normal((len(frequencies), 6)) + 1j*rng.standard_normal((len(frequencies), 6))
        coefficients = np.einsum('fij,fj->fi', _csd_factor(density), noise)
        coefficients *= (sampler._amplitude / np.sqrt(2*weight))[:, None]
        coefficients.flags.writeable = False
        return cls(frequencies, sampler._wavevectors, coefficients)

    def _prepare_receivers(self, positions_m):
        spatial = np.exp(1j * (np.asarray(positions_m) @ self.wavevectors.T))
        return _JointCSDReceivers(self.frequencies, self.coefficients, spatial)

    def evaluate(self, time_s, positions_m):
        positions = np.asarray(positions_m)
        chunk = max(1, _SPECTRAL_RECEIVER_SCRATCH_BYTES // (32*len(self.frequencies)))
        values = np.empty((len(time_s), len(positions), 6))
        for start in range(0, len(positions), chunk):
            selected = positions[start:start+chunk]
            values[:, start:start+chunk] = self._prepare_receivers(selected).evaluate(time_s, selected)
        return values


@dataclass(frozen=True)
class _JointCSDReceivers:
    frequencies: np.ndarray
    coefficients: np.ndarray
    spatial: np.ndarray

    def evaluate(self, time_s, positions_m):
        phase = np.exp(2j*np.pi*np.asarray(time_s)[:, None]*self.frequencies)
        output = np.empty((len(time_s), len(positions_m), 6))
        for axis in range(6):
            output[..., axis] = (phase @ (self.spatial*self.coefficients[:, axis]).T).real
        return output


@dataclass(frozen=True)
class CrossSpectralDensity:
    """Continuous joint scalar displacement spectrum of ordered body receivers.

    frequency_hz [Hz], density [m²/Hz or rad²/Hz] of shape (frequencies,
    bodies), and complex coherency of shape (frequencies, bodies, bodies)
    define S = D C D, where D = diag(sqrt(density)). A one-dimensional
    density is shared by all bodies; a one-dimensional coherency specifies
    C[0, 1] for two bodies. C must be Hermitian positive semidefinite with
    unit diagonal (floating-point roundoff is canonicalized before the
    eigenvalue check, not a projection of invalid matrices). The receiver
    basis is the order of the binding targets,
    independent of their positions. Specify one local component per binding.

    Density interpolation follows PSD; coherency is interpolated linearly
    in complex space. Rotating phase can reduce its magnitude between knots,
    so use sufficiently dense knots. Measured magnitude-squared coherence K
    corresponds to coherency sqrt(K)*exp(i*phase), with phase supplied or
    explicitly assumed. C[i,j] uses c_i*conj(c_j) under exp(+i omega t);
    positive phase means i leads j. Power is zero outside the band.

    Random continuous modes approximate the target spectrum in expectation.
    This is body motion, not a spatial floor field or structural response.
    """

    frequency_hz: tuple
    density: object
    coherency: object
    seed: int
    interpolation: str = 'linear'
    unit: str = 'm'
    n_modes: int = 2048
    frame = 'body_local'

    def __post_init__(self):
        coherency = np.asarray(self.coherency, dtype=complex)
        if coherency.ndim == 1:
            pair = np.zeros((len(coherency), 2, 2), complex)
            pair[:, 0, 0] = pair[:, 1, 1] = 1.
            pair[:, 0, 1] = coherency
            pair[:, 1, 0] = coherency.conj()
            coherency = pair
        tolerance = 8 * np.finfo(float).eps
        if (coherency.ndim != 3 or coherency.shape[1] != coherency.shape[2]
                or coherency.shape[1] == 0 or not np.all(np.isfinite(coherency))
                or np.any(np.abs(np.diagonal(coherency, axis1=-2, axis2=-1)-1.) > tolerance)):
            raise ValueError('Use finite coherency matrices with unit diagonal')
        adjoint = np.swapaxes(coherency.conj(), -1, -2)
        if np.any(np.abs(coherency-adjoint) > tolerance):
            raise ValueError('Coherency must be Hermitian')
        if np.any(np.abs(coherency) > 1.+tolerance):
            raise ValueError('Coherency magnitude must not exceed one')

        # Canonicalize only validated floating-point roundoff (e.g. outer
        # products of unit complex phasors); do not project indefinite input.
        coherency = .5*(coherency+adjoint)
        ii = np.arange(coherency.shape[-1])
        coherency[:, ii, ii] = 1.
        coherency /= np.maximum(1., np.abs(coherency))
        # Complex division can round a unit phasor just outside the disk.
        # Move only these entries one ulp inward so canonicalization is stable.
        coherency[np.abs(coherency) > 1.] *= np.nextafter(1., 0.)
        eigenvalues = np.linalg.eigvalsh(coherency)
        tolerance = (coherency.shape[-1] * np.finfo(float).eps
                     * np.max(np.abs(eigenvalues), axis=-1, keepdims=True))
        if np.any(eigenvalues < -tolerance):
            raise ValueError('Coherency must be positive semidefinite')
        if np.iscomplexobj(self.density):
            raise ValueError('Auto-PSD density must be real')
        density = np.asarray(self.density, dtype=float)
        if density.ndim == 1:
            density = np.broadcast_to(density[:, None], coherency.shape[:2])
        if density.shape != coherency.shape[:2]:
            raise ValueError('Density must match (frequencies, bodies)')
        for col in density.T:
            specification = PSD(self.frequency_hz, col, self.seed,
                                interpolation=self.interpolation, unit=self.unit)
        for name in ('frequency_hz', 'seed'):
            object.__setattr__(self, name, getattr(specification, name))
        density = np.frombuffer(density.tobytes(), dtype=float).reshape(density.shape)
        coherency = np.frombuffer(coherency.tobytes(), dtype=complex).reshape(coherency.shape)
        object.__setattr__(self, 'density', density)
        object.__setattr__(self, 'coherency', coherency)

        # Draw from a piecewise-linear proposal covering every nonzero marginal.
        scales = density.max(axis=0)
        proposal = np.sum(np.divide(density, scales, out=np.zeros_like(density),
                                    where=scales > 0), axis=1)
        rng = np.random.default_rng(self.seed)
        frequencies, variance = _sample_mode_frequencies(
            self.frequency_hz, proposal, 'linear', self.n_modes, rng,
        )
        knots = np.asarray(self.frequency_hz)
        weight = np.interp(frequencies, knots, proposal)
        marginal = np.column_stack([
            _interpolate_density(frequencies, knots, col, self.interpolation)
            for col in density.T
        ])
        flat = coherency.reshape(len(knots), -1)
        correlation = np.column_stack([
            np.interp(frequencies, knots, col) for col in flat.T
        ]).reshape(len(frequencies), self.n_receivers, self.n_receivers)
        noise = rng.standard_normal(marginal.shape) + 1j*rng.standard_normal(marginal.shape)
        coefficients = np.einsum('fij,fj->fi', _csd_factor(correlation), noise)
        coefficients *= np.sqrt(marginal * (variance/(self.n_modes*weight))[:, None])
        for name, value in (('_frequencies', frequencies), ('_coefficients', coefficients)):
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def n_receivers(self):
        return self.coherency.shape[1]

    def _check_receivers(self, count):
        if count != self.n_receivers:
            raise ValueError('CrossSpectralDensity receiver count must match binding targets')

    def evaluate(self, time_s, positions_m):
        self._check_receivers(len(positions_m))
        phase = np.exp(2j*np.pi*np.asarray(time_s)[:, None]*self._frequencies)
        return (phase @ self._coefficients).imag

    def to_dict(self):
        return dict(frequency_hz=self.frequency_hz, density=self.density.tolist(),
                    coherency=self.coherency.real.tolist(),
                    coherency_imag=self.coherency.imag.tolist(), seed=self.seed,
                    interpolation=self.interpolation, unit=self.unit, n_modes=self.n_modes)


@dataclass(frozen=True)
class ATLGroundMotion:
    """Finite-band ATL differential displacement along a closed reference path.

    coefficient_m_s is the ATL A [m²/(s*m) = m/s], with no default.
    s_m [m] is in binding-target order; circumference_m [m] sets the
    spatial period. No zero spatial mode, so the ring-average displacement
    is zero. The ideal double-increment variance is A*T*L*(1-L/C) for
    shortest arc separation L and circumference C; finite cutoffs further
    limit the ATL regime. Motion is zero at time_ref_s and defined through
    time_ref_s+duration_s. The longest period is duration_s; the shortest
    period and wavelength are min_period_s [s] and min_wavelength_m [m].
    Choose min_period_s above the longest period of separately modelled
    vibration (typically minutes or longer) to avoid double counting.

    This scalar body-local field does not infer support tilts. Each exact
    sample costs O(n_modes * receivers). By default cadence='shot': apply
    once and hold the pose, or supply a previous-interpolation shot record
    for automatic tracking. cadence='turn' explicitly opts into exact
    automatic turn updates. No per-turn evaluation is needed for a shot.
    spatial_cache_bytes optionally limits the retained spatial basis; zero
    evaluates the grouped harmonics in bounded receiver chunks instead.
    """

    coefficient_m_s: float
    s_m: tuple
    circumference_m: float
    time_ref_s: float
    duration_s: float
    min_period_s: float
    min_wavelength_m: float
    seed: int
    n_modes: int
    cadence: str = 'shot'
    spatial_cache_bytes: int | None = None
    unit = 'm'
    frame = 'body_local'

    def __post_init__(self):
        from .motion import frozen_array

        for name in ('coefficient_m_s', 'circumference_m', 'time_ref_s',
                     'duration_s', 'min_period_s', 'min_wavelength_m'):
            object.__setattr__(self, name, checked_scalar(getattr(self, name), name))
        if (self.coefficient_m_s < 0 or self.circumference_m <= 0
                or not 0 < self.min_period_s < self.duration_s
                or not 0 < self.min_wavelength_m <= self.circumference_m
                or not np.isfinite(self.time_ref_s+self.duration_s)
                or self.time_ref_s+self.duration_s <= self.time_ref_s):
            raise ValueError('Use nonnegative ATL coefficient, positive circumference and valid cutoffs')
        if (isinstance(self.seed, (bool, np.bool_))
                or not isinstance(self.seed, (int, np.integer)) or self.seed < 0):
            raise ValueError('seed must be a nonnegative integer')
        if not isinstance(self.n_modes, int) or isinstance(self.n_modes, bool) or self.n_modes < 16:
            raise ValueError('Use at least 16 random modes')
        if self.cadence not in ('shot', 'turn'):
            raise ValueError("Use ATL cadence='shot' or 'turn'")
        if self.spatial_cache_bytes is not None and (
            isinstance(self.spatial_cache_bytes, bool)
            or not isinstance(self.spatial_cache_bytes, (int, np.integer))
            or self.spatial_cache_bytes < 0
        ):
            raise ValueError('spatial_cache_bytes must be a nonnegative integer or None')
        if self.spatial_cache_bytes is not None:
            object.__setattr__(self, 'spatial_cache_bytes', int(self.spatial_cache_bytes))
        positions = frozen_array(self.s_m)
        if positions.ndim != 1 or not len(positions):
            raise ValueError('Use one s_m coordinate per binding target')
        object.__setattr__(self, 's_m', tuple(positions))
        object.__setattr__(self, 'seed', int(self.seed))

        rng = np.random.default_rng(self.seed)
        # Log-uniform temporal and harmonic-discrete spatial proposals.
        omega_min = 2*np.pi/self.duration_s
        log_range = np.log(self.duration_s/self.min_period_s)
        omega = omega_min*np.exp(rng.random(self.n_modes)*log_range)
        n_max = int(self.circumference_m/self.min_wavelength_m)
        indices = np.arange(1, n_max+1, dtype=float)
        probability = 1./indices
        probability /= probability.sum()
        selected = rng.choice(n_max, self.n_modes, p=probability)
        k = 2*np.pi*indices[selected]/self.circumference_m
        amplitude = np.sqrt(
            (4*self.coefficient_m_s/(np.pi*self.circumference_m*self.n_modes))
            * log_range/(omega*k**2*probability[selected])
        )
        k *= rng.choice([-1., 1.], self.n_modes)
        phases = rng.uniform(0., 2*np.pi, self.n_modes)
        for name, value in (
            ('_frequencies', np.concatenate((omega/(2*np.pi), [0.]))),
            ('_wavevectors', k),
            ('_coefficients', amplitude*np.exp(1j*phases)),
        ):
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        # Multiple independently phased temporal modes can share one ring
        # harmonic. Fold negative k only after evaluating their temporal phase.
        harmonics, groups = np.unique(np.abs(k), return_inverse=True)
        harmonics.flags.writeable = groups.flags.writeable = False
        object.__setattr__(self, '_spatial_harmonics', harmonics)
        object.__setattr__(self, '_spatial_groups', groups)
        object.__setattr__(self, '_spatial_basis', None)

    def _check_receivers(self, count):
        if count != len(self.s_m):
            raise ValueError('ATLGroundMotion s_m count must match binding targets')

    def _check_time(self, time_s, time_s_error=0.):
        times = np.asarray(time_s)
        if (not np.all(np.isfinite(times))
                or np.any((times-self.time_ref_s)+time_s_error < 0.)
                or np.any((times-(self.time_ref_s+self.duration_s))+time_s_error > 0.)):
            raise ValueError('Requested time lies outside the ATL motion interval')

    def _terms(self, s_m):
        s = np.remainder(s_m, self.circumference_m)
        lines = self._coefficients[:, None]*np.exp(1j*self._wavevectors[:, None]*s)
        constant = -1j*lines.imag.sum(axis=0)
        return self._frequencies, np.concatenate((lines, constant[None, :]), axis=0)

    def evaluate(self, time_s, positions_m, *, time_s_error=0.):
        self._check_receivers(len(positions_m))
        self._check_time(time_s, time_s_error)
        # The anchored difference is zero exactly at the reference epoch.
        phase = np.expm1(1j*_mode_angles(self._frequencies[:-1], time_s,
                                        time_s_error=time_s_error, origin=self.time_ref_s))
        terms = phase * self._coefficients
        folded = np.where(self._wavevectors > 0., terms, -terms.conj())
        harmonics = self._spatial_harmonics
        grouped = np.zeros((len(time_s), len(harmonics)), dtype=complex)
        for row, values in zip(grouped, folded):
            np.add.at(row, self._spatial_groups, values)
        s = np.remainder(self.s_m, self.circumference_m)
        chunk = max(1, _SPECTRAL_RECEIVER_SCRATCH_BYTES // (32*len(harmonics)))
        basis = self._spatial_basis
        budget = (_ATL_BASIS_CACHE_BYTES if self.spatial_cache_bytes is None
                  else self.spatial_cache_bytes)
        if basis is None and len(harmonics)*len(s)*16 <= budget:
            basis = np.empty((len(harmonics), len(s)), dtype=complex)
            for start in range(0, len(s), chunk):
                stop = min(start+chunk, len(s))
                basis[:, start:stop] = np.exp(1j*harmonics[:, None]*s[start:stop])
            basis.flags.writeable = False
            object.__setattr__(self, '_spatial_basis', basis)
        output = np.empty((len(time_s), len(self.s_m)))
        if basis is not None:
            return (grouped @ basis).imag
        for start in range(0, len(s), chunk):
            stop = min(start+chunk, len(s))
            basis_chunk = np.exp(1j*harmonics[:, None]*s[start:stop])
            output[:, start:stop] = (grouped @ basis_chunk).imag
        return output


@dataclass(frozen=True)
class RayleighWaveField:
    """Isotropic continuous Rayleigh-wave displacement field in world XYZ.

    frequency_hz [Hz] and density (one-sided vertical displacement PSD
    [m²/Hz]) have the same interpolation and band conventions as PSD.
    speed_m_s is phase velocity [m/s]; ellipticity is the signed radial
    to vertical displacement amplitude ratio. Both may be scalars or
    tables at frequency_hz, interpolated linearly. Zero ellipticity
    gives vertical-only motion.

    For propagation along horizontal unit vector d in world XZ, with
    Y vertical, phase = 2*pi*f*(t - d.r/v) + phi. Vertical displacement
    is a*sin(phase), radial displacement a*ellipticity*cos(phase).
    Positive ellipticity is retrograde (horizontal velocity opposes
    propagation at the top of the ellipse); negative is prograde.

    In expectation the vertical coherency is J0(2*pi*f*r/v(f)) for
    horizontal separation r [m]. The total horizontal PSD is
    ellipticity(f)**2 times the vertical PSD, split evenly between X
    and Z. No depth attenuation or structural response is inferred.
    seed and n_modes specify one continuous realization independently
    of receiver order, subsets and time chunks.

    spatial_tolerance_m opts into a prepared, memory-bounded spatial
    interpolant for suitable bands. It bounds the interpolation remainder
    in world displacement [m], before support projection and roundoff.
    None retains direct evaluation. No modes or temporal samples are removed.
    """

    frequency_hz: tuple
    density: tuple
    seed: int
    speed_m_s: float | tuple
    ellipticity: float | tuple = 0.
    interpolation: str = 'linear'
    n_modes: int = 2048
    spatial_tolerance_m: float | None = None
    spatial_cache_bytes: int = 384 * 1024**2
    frame = 'world'
    unit = 'm'

    def __post_init__(self):
        if self.spatial_tolerance_m is not None:
            tolerance = checked_scalar(self.spatial_tolerance_m, 'spatial_tolerance_m')
            if tolerance <= 0.:
                raise ValueError('spatial_tolerance_m must be positive')
            object.__setattr__(self, 'spatial_tolerance_m', tolerance)
        if (isinstance(self.spatial_cache_bytes, bool)
                or not isinstance(self.spatial_cache_bytes, (int, np.integer))
                or self.spatial_cache_bytes < 0):
            raise ValueError('spatial_cache_bytes must be a nonnegative integer')
        object.__setattr__(self, 'spatial_cache_bytes', int(self.spatial_cache_bytes))
        object.__setattr__(self, '_spatial_plan', None)
        if np.ndim(self.density) != 1:
            raise ValueError('RayleighWaveField requires a scalar vertical PSD')
        specification = PSD(
            self.frequency_hz, self.density, self.seed, interpolation=self.interpolation,
        )
        for name in ('frequency_hz', 'density', 'seed'):
            object.__setattr__(self, name, getattr(specification, name))
        for name in ('speed_m_s', 'ellipticity'):
            value = getattr(self, name)
            if np.iscomplexobj(value):
                raise ValueError(f'{name} must be real')
            if np.ndim(value) == 0:
                value = checked_scalar(value, name)
            else:
                value = np.asarray(value, dtype=float)
                if value.shape != (len(self.frequency_hz),) or not np.all(np.isfinite(value)):
                    raise ValueError(f'{name} must be a finite scalar or table at frequency_hz')
                value = tuple(value)
            if name == 'speed_m_s' and np.any(np.asarray(value) <= 0):
                raise ValueError('speed_m_s must be positive')
            object.__setattr__(self, name, value)

        rng = np.random.default_rng(self.seed)
        frequencies, variance = _sample_mode_frequencies(
            self.frequency_hz, self.density, self.interpolation, self.n_modes, rng,
        )
        speed = self._at_frequencies(self.speed_m_s, frequencies)
        ellipticity = self._at_frequencies(self.ellipticity, frequencies)
        directions = self._sample_directions(rng, self.n_modes)
        wavevectors = -(2*np.pi*frequencies/speed)[:, None] * directions
        phases = rng.uniform(0., 2*np.pi, self.n_modes)
        polarization = 1j*ellipticity[:, None]*directions
        polarization[:, 1] = 1.
        coefficients = (np.sqrt(2*variance/self.n_modes) * np.exp(1j*phases))[:, None]
        coefficients = coefficients * polarization
        for name, value in (
            ('_frequencies', frequencies),
            ('_wavevectors', wavevectors),
            ('_coefficients', coefficients),
        ):
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    def _at_frequencies(self, value, frequencies):
        if np.ndim(value) == 0:
            return np.full_like(frequencies, value)
        return np.interp(frequencies, self.frequency_hz, value)

    @staticmethod
    def _sample_directions(rng, n_modes):
        azimuth = rng.uniform(0., 2*np.pi, n_modes)
        return np.column_stack((np.cos(azimuth), np.zeros(n_modes), np.sin(azimuth)))

    def _prepare_receivers(self, positions_m):
        spatial = np.exp(1j*(np.asarray(positions_m) @ self._wavevectors.T)).T
        coefficients = spatial[:, :, None] * self._coefficients[:, None, :]
        coefficients.flags.writeable = False
        return _RayleighWaveReceivers(self._frequencies, coefficients)

    def _spatial_evaluator(self, positions_m):
        from .rayleigh import RayleighSpatialPlan

        plan = self._spatial_plan
        if plan is None or not np.array_equal(plan.positions, positions_m):
            plan = RayleighSpatialPlan(self, positions_m,
                                       tolerance_m=self.spatial_tolerance_m,
                                       max_bytes=self.spatial_cache_bytes)
            object.__setattr__(self, '_spatial_plan', plan)
        return plan

    def evaluate(self, time_s, positions_m, *, time_s_error=0.):
        positions = np.asarray(positions_m)
        if self.spatial_tolerance_m is not None:
            return self._spatial_evaluator(positions).evaluate(
                time_s, positions, time_s_error=time_s_error)
        # Complex phase plus three complex coefficients per mode and receiver.
        chunk = max(1, _SPECTRAL_RECEIVER_SCRATCH_BYTES // (64*self.n_modes))
        values = np.empty((len(time_s), len(positions), 3))
        phase = np.exp(1j*_mode_angles(self._frequencies, time_s, time_s_error=time_s_error))
        for start in range(0, len(positions), chunk):
            selected = positions[start:start+chunk]
            coefficients = self._prepare_receivers(selected).coefficients
            values[:, start:start+chunk] = (phase @ coefficients.reshape(self.n_modes, -1)).imag.reshape(
                len(time_s), len(selected), 3)
        return values


@dataclass(frozen=True)
class _RayleighWaveReceivers:
    frequencies: np.ndarray
    coefficients: np.ndarray
    frame = 'world'
    unit = 'm'

    def evaluate(self, time_s, positions_m, *, time_s_error=0.):
        phase = np.exp(1j*_mode_angles(self.frequencies, time_s, time_s_error=time_s_error))
        values = phase @ self.coefficients.reshape(len(self.frequencies), -1)
        return values.imag.reshape(len(time_s), len(positions_m), 3)


@dataclass(frozen=True)
class VectorGroundMotion:
    """Independent scalar XYZ latent fields, optionally mixed by a real matrix.

    Each component is a displacement field or None. mixing maps latent XYZ to
    world XYZ and creates specified component cross spectra. PSD amplitudes do
    not define this mixing automatically. Independent seeded inputs need distinct
    seeds; a PSD component may carry its own Gaussian regional gain.
    """

    components: tuple
    mixing: tuple = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    frame = 'world'

    def __post_init__(self):
        components = tuple(self.components)
        for component in components:
            if isinstance(component, (LiveValue, CrossSpectralDensity, ATLGroundMotion)):
                raise ValueError(f'{type(component).__name__} is a body-local input, not a spatial waveform')
        if np.iscomplexobj(self.mixing):
            raise ValueError('World mixing matrix must be real')
        mixing = np.asarray(self.mixing, dtype=float)
        if (
            len(components) != 3
            or all(c is None for c in components)
            or mixing.shape != (3, 3)
            or not np.all(np.isfinite(mixing))
            or any(
                c is not None
                and (
                    getattr(c, 'frame', None) != 'body_local'
                    or getattr(c, 'unit', 'm') != 'm'
                )
                for c in components
            )
        ):
            raise ValueError(
                'Use three scalar displacement components and a finite real mixing matrix'
            )
        seeds = [
            seed
            for component in components
            if component is not None
            for seed in _source_seeds(component)
        ]
        if len(seeds) != len(set(seeds)):
            raise ValueError('Independent vector components require distinct seeds')
        object.__setattr__(self, 'components', components)
        object.__setattr__(self, 'mixing', tuple(tuple(row) for row in mixing))

    def evaluate(self, time_s, positions_m):
        values = np.zeros((len(time_s), len(positions_m), 3))
        for axis, component in enumerate(self.components):
            if component is not None:
                values[..., axis] = _scalar_displacement_samples(
                    component.evaluate(time_s=time_s, positions_m=positions_m),
                    time_s, positions_m,
                )
        return values @ np.asarray(self.mixing).T

    def to_dict(self):
        return dict(
            components=[
                encode_source(c) if c is not None else None for c in self.components
            ],
            mixing=self.mixing,
        )


SOURCE_CLASSES = {
    cls.__name__: cls
    for cls in (
        TimeSeries,
        Spectrum,
        PSD,
        Harmonic,
        LiveValue,
        PlaneWave,
        PointSource,
        VectorGroundMotion,
        RayleighWaveField,
        CrossSpectralDensity,
        ATLGroundMotion,
    )
}


def _source_seeds(source):
    if hasattr(source, 'seed'):
        return [source.seed]
    if isinstance(source, VectorGroundMotion):
        return [
            seed
            for component in source.components
            if component is not None
            for seed in _source_seeds(component)
        ]
    return []


def _fft_field_keys(source):
    """Finite FFT fields whose receiver basis must be sampled jointly.

    PointSource samples its waveform at the one excitation port, independently
    of the receivers. Reusing that temporal excitation is intentional and does
    not restart a receiver-dependent spatial factorization.
    """
    if isinstance(source, PSD) and source.method == 'fft':
        return {
            (
                type(source).__name__,
                source.frequency_hz,
                (np.asarray(source.density).shape, np.asarray(source.density).tobytes()),
                source.seed,
                source.interpolation,
                source.unit,
                source.correlation_length_m,
            )
        }
    if isinstance(source, VectorGroundMotion):
        return set().union(
            *(_fft_field_keys(component) for component in source.components)
        )
    return set()


def validate_source_bindings(source, existing_bindings):
    """Reject separate bindings that restart one finite FFT receiver model.

    An FFT PSD record is defined jointly for a receiver set.
    Repeating the specification in another binding restarts its random basis;
    equal seeds alone do not preserve the requested spatial coherency. Bind the
    receivers together, or use a continuous PSD(method='modes') field. This
    check also survives copy/JSON, where shared Python identity is not retained.
    """
    incoming = _fft_field_keys(source)
    if incoming and any(
        incoming.intersection(_fft_field_keys(binding.source))
        for binding in existing_bindings
    ):
        raise ValueError(
            'One finite FFT field needs one joint receiver binding; select all '
            'targets together or explicitly replay a jointly computed record. '
            "For displacement fields, PSD(method='modes') supports receiver "
            'subsets'
        )


def requires_time_series(source):
    """Whether a source tree needs a uniform joint record before point queries."""
    if isinstance(source, PSD):
        return source.method == 'fft'
    return any(requires_time_series(child) for child in _source_children(source))


def source_time_bounds(source, positions_m):
    """Replay bounds for built-in sources with finite support."""
    from .motion import ModalMotion, RigidMotion

    if type(source) is ATLGroundMotion:
        return source.time_ref_s, source.time_ref_s+source.duration_s
    if type(source) in (TimeSeries, ModalMotion, RigidMotion):
        return float(source.time_s[0]), float(source.time_s[-1])
    if type(source) in (PointSource, PlaneWave):
        port = source.position_m if type(source) is PointSource else source.origin_m
        bounds = source_time_bounds(source.waveform, [port])
        if bounds is None:
            return None
        delay = source._delays(positions_m)
        return bounds[0] + delay.max(), bounds[1] + delay.min()
    if type(source) is VectorGroundMotion:
        components = source.components
    else:
        return None
    bounds = [bound for component in components
              if (bound := source_time_bounds(component, positions_m)) is not None]
    if bounds:
        return max(bound[0] for bound in bounds), min(bound[1] for bound in bounds)
    return None


def _source_children(source):
    if type(source) in (PointSource, PlaneWave):
        return (source.waveform,)
    if type(source) is VectorGroundMotion:
        return tuple(component for component in source.components if component is not None)
    return ()


def _map_source_children(node, receivers, visit):
    """Rebuild a composite only when a recursively prepared child changes."""
    if type(node) in (PointSource, PlaneWave):
        port = node.position_m if type(node) is PointSource else node.origin_m
        waveform = visit(node.waveform, np.array([port]))
        return node if waveform is node.waveform else replace(node, waveform=waveform)
    if type(node) is VectorGroundMotion:
        components = tuple(None if child is None else visit(child, receivers)
                           for child in node.components)
        return (node if all(a is b for a, b in zip(components, node.components))
                else replace(node, components=components))
    return node


def _spectral_mode_count(source):
    """Number of rows in the analytic layout, or None for sampled sources."""
    if type(source) in (Harmonic, Spectrum):
        return np.size(source.frequency_hz)
    if type(source) is PSD:
        return (_spectral_mode_count(source._continuous)
                if source.method == 'modes' else None)
    if type(source) is _JointCSDModeField:
        return len(source.frequencies)
    if type(source) in (_ScalarModeField, CrossSpectralDensity,
                        ATLGroundMotion, RayleighWaveField):
        # The ATL layout includes the zero-frequency anchor.
        return len(source._frequencies)
    if type(source) is _JointModeField:
        children = tuple(child for child in source.components if child is not None)
    else:
        children = _source_children(source)
    if not children:
        return None
    counts = tuple(_spectral_mode_count(child) for child in children)
    return None if None in counts else sum(counts)


@dataclass(frozen=True)
class _SpatialGainReplay:
    provider: object
    gain: object
    frame = 'body_local'
    unit = 'm'

    def evaluate(self, time_s, positions_m):
        values = self.provider.evaluate(time_s, positions_m)
        gain = self.gain[None, :, None] if values.ndim == 3 else self.gain[None, :]
        return values * gain


def sinusoid_terms(source, positions_m):
    """Exact sinusoids of a finite analytic source, or None for any other source.

    Returns frequencies [Hz] (M,) and complex coefficients c, (M, receivers)
    for a scalar source or (M, receivers, channels) for a vector one, with
    value(t) = Im sum_m c_m exp(2 pi i f_m t): the same lines evaluate sums.
    """
    positions = np.asarray(positions_m, dtype=float)
    if type(source) in (Harmonic, Spectrum):
        frequencies = np.atleast_1d(np.asarray(source.frequency_hz, dtype=float))
        lines = (np.atleast_1d(np.asarray(source.amplitude, dtype=float))
                 * np.exp(1j*np.atleast_1d(np.asarray(source.phase_rad, dtype=float))))
        return frequencies, np.repeat(lines[:, None], len(positions), axis=1)
    if type(source) is PSD:
        terms = None if source.method != 'modes' else sinusoid_terms(source._continuous, positions)
        if terms is None or source.region_center_m is None:
            return terms
        gain = source._spatial_gain(positions)
        return terms[0], terms[1] * (gain[:, None] if terms[1].ndim == 3 else gain)
    if type(source) is _ScalarModeField:
        phase = positions @ source._wavevectors.T + source._phases
        return source._frequencies, source._amplitude * np.exp(1j*phase.T)
    if type(source) is CrossSpectralDensity:
        source._check_receivers(len(positions))
        return source._frequencies, source._coefficients
    if type(source) is RayleighWaveField:
        prepared = source._prepare_receivers(positions)
        return prepared.frequencies, prepared.coefficients
    if type(source) is _JointCSDModeField:
        spatial = np.exp(1j*(positions @ source.wavevectors.T)).T
        # Re(z exp(i phase)) = Im(i z exp(i phase)).
        return source.frequencies, 1j*spatial[:, :, None]*source.coefficients[:, None, :]
    if type(source) in (_JointModeField, VectorGroundMotion):
        terms = [None if c is None else sinusoid_terms(c, positions) for c in source.components]
        if any(t is None or t[1].ndim != 2
               for c, t in zip(source.components, terms) if c is not None):
            return None
        frequencies = np.concatenate([t[0] for t in terms if t is not None])
        coefficients = np.zeros((len(frequencies), len(positions), len(terms)), complex)
        start = 0
        for axis, t in enumerate(terms):
            if t is not None:
                coefficients[start:start+len(t[0]), :, axis] = t[1]
                start += len(t[0])
        if type(source) is VectorGroundMotion:
            coefficients = coefficients @ np.asarray(source.mixing).T
        return frequencies, coefficients
    return None


def prepare_spectral_receivers(source, positions, *, max_bytes=None):
    """Prepare immutable continuous-field receiver coefficients once per run.

    The optional cap applies to retained coefficient arrays owned by this
    preparation. Source-owned spatial plans keep their own cache policy.
    """
    prepared, _ = _prepare_spectral_receivers(source, positions, max_bytes=max_bytes)
    return prepared


def _prepare_spectral_receivers(source, positions, *, max_bytes):
    used_bytes = 0

    def reserve(size):
        nonlocal used_bytes
        if max_bytes is not None and size > max_bytes - used_bytes:
            return False
        used_bytes += size
        return True

    def prepare(node, receivers):
        nonlocal used_bytes
        count = len(receivers)
        if type(node) is PSD and node.method == 'modes':
            gain_bytes = 8*count if node.region_center_m is not None else 0
            if not reserve(gain_bytes):
                return node
            continuous = node._continuous
            prepared = prepare(continuous, receivers)
            if prepared is continuous:
                used_bytes -= gain_bytes
                return node
            if gain_bytes:
                return _SpatialGainReplay(prepared, node._spatial_gain(receivers))
            return prepared
        if type(node) is _JointModeField:
            components = tuple(None if child is None else prepare(child, receivers)
                               for child in node.components)
            return (node if all(a is b for a, b in zip(components, node.components))
                    else _JointModeField(components))
        if type(node) is RayleighWaveField:
            if node.spatial_tolerance_m is not None:
                # Let evaluation use the source cache. A bounded runtime
                # should not retain its own reference to a replaced plan.
                return node if max_bytes is not None else node._spatial_evaluator(receivers)
            size = _spectral_mode_count(node)*count*3*16
        elif type(node) is _JointCSDModeField:
            # Each receiver shares one complex spatial factor across channels.
            size = _spectral_mode_count(node)*count*16
        elif type(node) is _ScalarModeField:
            # Sine, cosine, and the converted angular frequencies.
            size = _spectral_mode_count(node)*(2*count+1)*8
        else:
            return _map_source_children(node, receivers, prepare)
        return node._prepare_receivers(receivers) if reserve(size) else node

    prepared = prepare(source, positions)
    return (prepared if prepared is not source else None), used_bytes


def prepare_source_replay(source, times, positions):
    """Return exact replay for built-in sources, or None for a custom provider."""
    from .motion import ModalMotion, RigidMotion

    def supported(node):
        children = _source_children(node)
        if children:
            return all(supported(child) for child in children)
        return type(node) in (
            Harmonic, Spectrum, TimeSeries, _ScalarModeField, PSD,
            RigidMotion, ModalMotion, RayleighWaveField, CrossSpectralDensity, ATLGroundMotion,
        )

    def prepare(node, receivers):
        if not requires_time_series(node):
            return node
        if type(node) is PSD:
            return node._prepare_fourier(times, receivers)
        return _map_source_children(node, receivers, prepare)

    return prepare(source, positions) if supported(source) else None


def encode_source(source):
    from dataclasses import asdict
    from .motion import RigidMotion, ModalMotion

    if type(source) in (RigidMotion, ModalMotion):
        return dict(type=type(source).__name__, parameters=source.to_dict())
    if SOURCE_CLASSES.get(type(source).__name__) is not type(source):
        raise TypeError('custom source serialization is not defined yet')
    return dict(
        type=type(source).__name__,
        parameters=source.to_dict() if hasattr(source, 'to_dict') else asdict(source),
    )


def decode_source(stored):
    from .motion import RigidMotion, ModalMotion

    classes = {**SOURCE_CLASSES, 'RigidMotion': RigidMotion, 'ModalMotion': ModalMotion}
    cls = classes[stored['type']]
    parameters = dict(stored['parameters'])
    if cls in (PointSource, PlaneWave) and 'waveform' in parameters:
        parameters['waveform'] = decode_source(parameters['waveform'])
    elif cls is PSD and 'density_imag' in parameters:
        parameters['density'] = (np.asarray(parameters['density'])
                                 + 1j*np.asarray(parameters.pop('density_imag')))
    elif cls is CrossSpectralDensity and 'coherency_imag' in parameters:
        parameters['coherency'] = (np.asarray(parameters['coherency'])
                                   + 1j*np.asarray(parameters.pop('coherency_imag')))
    elif cls is VectorGroundMotion:
        parameters['components'] = tuple(
            decode_source(c) if c is not None else None
            for c in parameters['components']
        )
    return cls(**parameters)
