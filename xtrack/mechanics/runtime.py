# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Prepared, bounded mechanics updates on the tracking context.

Topology and geometry are frozen for one tracking call. Analytic sources execute
on context; sampled/custom sources supply one packed six-coordinate input block.
Rotation composition, hierarchy and alignment writes execute in context kernels.
No particle evaluates a source, and no full-run pose history is allocated.
"""

from dataclasses import dataclass
from weakref import WeakKeyDictionary

import numpy as np
import xobjects as xo
from ..composer.positions import CompensatedFloat

from .local_deformations import attachment_reference, rotation_increment, static_local
from .motion import RigidMotion, sample_at
from .sources import (ATLGroundMotion, _prepare_spectral_receivers,
                      _spectral_mode_count, requires_time_series)
from .context_arrays import to_context, upload_into
from .kernels import compile_kernels


FIELDS = (
    'shift_x',
    'shift_y',
    'shift_s',
    'rot_x_rad',
    'rot_y_rad',
    'rot_s_rad_no_frame',
    'rot_shift_anchor',
)

# Runtime-owned spectral coefficient budget. Source-owned caches, working
# arrays and context phasors have separate lifetimes. A dense native layout
# must fit before allocating it; larger sources use host evaluation.
_NATIVE_SPECTRAL_BYTES = 64 * 1024**2


def _native_spectral_fits(source, n_targets, budget):
    if getattr(source, 'spatial_tolerance_m', None) is not None:
        return False
    modes = _spectral_mode_count(source)
    return modes is not None and modes * n_targets * 6 * 16 <= budget


@dataclass(frozen=True)
class _ConsumedSource:
    name: str
    binding: object
    indices: np.ndarray
    selected: np.ndarray
    positions: np.ndarray


def has_fixed_reference(tracker):
    classes = {type(element) for element in tracker._tracker_data_base._elements}
    return all(
        cls.__module__.startswith(('xtrack.beam_elements', 'xtrack.monitors'))
        and cls.__name__ not in (
            'ReferenceEnergyIncrease', 'ReferenceEnergyChange', 'LineSegmentMap',
        )
        for cls in classes
    )


class PreparedMechanics:
    """One current-pose buffer, never an implicit entire-run cache."""

    def __init__(self, view, *, guard=None, prepare_sources=True):
        from .model import _check_transverse_values

        self.view = view
        self.manager = view.manager
        self.revision = self.manager._revision
        self.buffer = view.line.tracker._buffer
        self.context = self.buffer.context
        self._clocks = WeakKeyDictionary()
        self.fixed_reference = has_fixed_reference(view.line.tracker)
        compile_kernels(self.context)
        needed = self.manager._body_closure(view._consumed_bodies())
        self.names = tuple(name for name in self.manager.bodies if name in needed)
        self.indices = {name: i for i, name in enumerate(self.names)}
        self.transverse_indices = [
            i for i, name in enumerate(self.names) if self.manager[name]._transverse_only
        ]
        n = len(self.names)
        relations, static = np.zeros((n, 12)), np.zeros((n, 12))
        self._static_settings = np.zeros((n, 12))
        paths, starts = [], [0]
        for name in self.names:
            body = self.manager[name]
            i = self.indices[name]
            chain, current = [], body
            while current is not None:
                chain.append(self.indices[current.name])
                current = (
                    None if current.parent is None else self.manager[current.parent]
                )
            paths.extend(reversed(chain))
            starts.append(len(paths))
            relations[i, :9] = np.eye(3).ravel()
            if body.parent is not None:
                parent = self.manager[body.parent]._nominal
                relations[i, :9] = (parent[:3, :3].T @ body._nominal[:3, :3]).ravel()
                relations[i, 9:] = parent[:3, :3].T @ (
                    body._nominal[:3, 3] - parent[:3, 3]
                )
            values = np.array(
                [
                    body.shift_x,
                    body.shift_y,
                    body.shift_s,
                    body.rot_x_rad,
                    body.rot_y_rad,
                    body.rot_s_rad,
                ]
            )
            if np.iscomplexobj(values):
                raise ValueError(f'{name}: local alignment must be real')
            if not np.all(np.isfinite(values)):
                raise ValueError(f'{name}: local alignment must be finite')
            installation = body.installation.values()
            _check_transverse_values(body, values)
            _check_transverse_values(body, installation)
            self._static_settings[i] = np.concatenate((values, installation))
            d, e = static_local(values, installation)
            static[i, :3], static[i, 3:] = d, e.ravel()
        self.attachments = list(view._attachments.values())
        a = len(self.attachments)
        geometry, baseline, offsets = (
            np.zeros((a, 24)),
            np.zeros((a, 7)),
            np.zeros((a, 7), dtype=np.int64),
        )
        body_indices = []
        relative_indices = {}
        relative_pairs, relative_relations = [], []
        for i, attachment in enumerate(self.attachments):
            body = self.manager[attachment['body']]
            index = self.indices[body.name]
            if 'chart_body' in attachment:
                chart = self.manager[attachment['chart_body']]
                key = (body.name, chart.name)
                if key not in relative_indices:
                    relative_indices[key] = n + len(relative_pairs)
                    relative_pairs.append((index, self.indices[chart.name]))
                    relative_relations.extend((chart._nominal[:3, :3].T @
                                               body._nominal[:3, :3]).ravel())
                    relative_relations.extend(chart._nominal[:3, :3].T @
                                              (body._nominal[:3, 3] - chart._nominal[:3, 3]))
                index = relative_indices[key]
            body_indices.append(index)
            t0, r0 = attachment_reference(attachment)
            reference = attachment['ref_start']
            axes = reference[:3, :3].T @ body._nominal[:3, :3]
            lever = (
                body._nominal[:3, :3].T @ (reference[:3, 3] - body._nominal[:3, 3])
                + axes.T @ t0
            )
            geometry[i] = np.concatenate((axes.ravel(), lever, t0, r0.ravel()))
            baseline[i] = attachment['baseline']
            element = view.line.element_dict[attachment['element']]
            if element._buffer is not self.buffer:
                raise ValueError(
                    'Prepared mechanics requires elements in the tracker buffer'
                )
            offsets[i] = [element._xobject._get_offset(field) for field in FIELDS]
        def array(value):
            return to_context(self.context, value)

        self.paths_offsets, self.paths = (
            array(np.array(starts, dtype=np.int64)),
            array(np.array(paths, dtype=np.int64)),
        )
        self.relations, self.static_local = (
            array(relations.ravel()),
            array(static.ravel()),
        )
        self.geometry = array(geometry.ravel() if a else np.zeros(1))
        self.baseline = array(baseline.ravel() if a else np.zeros(1))
        self.offsets, self.body_indices = (
            array(offsets.ravel() if a else np.zeros(1, dtype=np.int64)),
            array(np.array(body_indices or [0], dtype=np.int64)),
        )
        self.input = np.zeros((n, 12))
        self.dynamic_local = array(self.input.ravel())
        self._source_modes = None
        self._point_mask = None
        if prepare_sources:
            self._configure_sources()
        self.n_relative = len(relative_pairs)
        self.bodyout = self.context.zeros((n + self.n_relative) * 12, dtype=np.float64)
        if self.n_relative:
            self.relative_pairs = array(np.array(relative_pairs, dtype=np.int64).ravel())
            self.relative_relations = array(np.array(relative_relations))
        self.values = array(
            np.array([item['last_written'] for item in self.attachments]).ravel()
            if self.attachments else np.zeros(1)
        )
        self.sections = list(view._sections.values())
        if self.sections:
            indices, relations, offsets, values = [], [], [], []
            for section in self.sections:
                body = self.manager[section['body']]
                indices.append(self.indices[body.name])
                for frame in section['frames']:
                    relations.extend((body._nominal[:3, :3].T @ frame[:3, :3]).ravel())
                    relations.extend(body._nominal[:3, :3].T @
                                     (frame[:3, 3] - body._nominal[:3, 3]))
                for binding in section['numeric']:
                    element = view.line.element_dict[binding['element']]
                    if element._buffer is not self.buffer:
                        raise ValueError('Prepared rigid sections require one tracker buffer')
                    offsets.extend(element._xobject._get_offset(field)
                                   for field in binding['fields'])
                    values.extend(binding['last_written'])
            self.section_indices = array(np.array(indices, dtype=np.int64))
            self.section_relations = array(np.array(relations))
            self.section_offsets = array(np.array(offsets, dtype=np.int64))
            self.section_values = array(np.array(values))
        self.solenoid_axes = list(view._solenoid_axes.values())
        if self.solenoid_axes:
            self.axis_indices = array(np.array(
                [self.indices[a['body']] for a in self.solenoid_axes], dtype=np.int64,
            ))
            self.axis_projection = array(np.array(
                [a['projection'] for a in self.solenoid_axes]
            ).ravel())
            self.axis_baseline = array(np.array(
                [a['baseline'] for a in self.solenoid_axes]
            ).ravel())
            self.axis_offsets = array(np.array([
                [view.line.element_dict[a['element']]._xobject._get_offset(field)
                 for field in ('x0', 'y0')]
                for a in self.solenoid_axes
            ], dtype=np.int64).ravel())
            self.axis_values = array(np.array(
                [a['last_written'] for a in self.solenoid_axes]
            ).ravel())
        self.applied = False
        from .geometry_guard import GeometryGuard

        self.guard = GeometryGuard(view) if guard is None else guard

    def _configure_sources(self, *, point_mask=None):
        """Refresh source selection independently of the geometry and lowering plan."""
        source_modes = self._current_source_modes()
        self.disabled_sources = (self.view._disabled_tracking_sources()
                                 if point_mask is None else tuple(point_mask))
        self._point_mask = point_mask
        self.sources = []
        for name, binding in self.manager.sources.items():
            if name in self.disabled_sources:
                continue
            selected = np.array(
                [
                    index
                    for index, target in enumerate(binding.targets)
                    if target in self.indices
                ],
                dtype=np.int64,
            )
            if not len(selected):
                continue
            indices = np.array(
                [self.indices[binding.targets[index]] for index in selected],
                dtype=np.int64,
            )
            # Keep the original receiver set for every relevant binding.
            # Custom stochastic realizations may depend on its length/order.
            self.sources.append(_ConsumedSource(
                name, binding, indices, selected, self.manager._receivers(binding),
            ))
        self._atl_sources = tuple(item.binding.source for item in self.sources
                                  if type(item.binding.source) is ATLGroundMotion)
        self._dispatch_key = None
        self._dispatch_record = object()
        self._dispatch_values = None
        self._spectral_receivers = {}
        # A point plan reads the current record in stage_point. Its dispatch
        # layout only depends on the mask, so it owns no record.
        self._prepare_dispatch(self.view._time_series if point_mask is None else None)
        self._source_modes = source_modes

    def refresh_sources(self):
        if self._current_source_modes() != self._source_modes:
            self._configure_sources()

    def _prepare_dispatch(self, time_series):
        """Bind native and uploaded rows once for a particular record layout."""
        values = None if time_series is None else time_series.values
        if time_series is self._dispatch_record and values is self._dispatch_values:
            return
        # A composed exact provider may also contain finite Fourier replay
        # belonging to this particular record, not just continuous modes.
        self._spectral_receivers.clear()
        self._spectral_receiver_bytes = 0
        recorded = frozenset() if time_series is None else frozenset(time_series.values)
        exact = frozenset() if time_series is None else frozenset(
            name for name in recorded if time_series.replay_modes[name] == 'source'
        )
        layout = (recorded, exact) if self._point_mask is None else ('point',)
        self._dispatch_record, self._dispatch_values = time_series, values
        if layout == self._dispatch_key:
            return
        rows = [[] for _ in self.names]
        self.row_slices = {}
        self.host_sources = []
        self.native_sources = []
        self._bounded_native = False
        self.live_values = {}
        offset = 0
        phasors, coefficients = [], []
        phase_blocks = {}
        coefficient_count = 0

        for item in self.sources:
            binding = item.binding
            sinusoids = None
            if (self._point_mask is None and not binding.live
                    and (item.name not in recorded or item.name in exact)
                    and _native_spectral_fits(binding.source, len(item.selected),
                                              max(0, _NATIVE_SPECTRAL_BYTES-16*coefficient_count))):
                sinusoids = self.manager._sinusoids(binding, item.selected)
            if sinusoids is None:
                self.host_sources.append(item)
                if binding.live:
                    self.live_values[item.name] = np.empty((len(binding.targets), 6))
                self.row_slices[item.name] = slice(offset, offset + len(item.indices))
                for index, body in enumerate(item.indices):
                    rows[body].append((offset + index, (0, 0, 0, 0)))
                offset += len(item.indices)
                continue
            self.native_sources.append(item)
            self._bounded_native |= item.name in recorded
            frequencies, delays, values = sinusoids
            # Keep contiguous mode rows for the dot products. Reuse an
            # identical frequency block and delay across bodies/bindings.
            frequency_key = frequencies.tobytes()
            used = np.any(values != 0, axis=0)
            coefficients.append(values.transpose(1, 2, 0)[used].ravel())
            del sinusoids, values
            for column, body in enumerate(item.indices):
                components = np.flatnonzero(used[column])
                if not len(components):
                    continue
                key = (frequency_key, float(delays[column]))
                if key not in phase_blocks:
                    first = len(phasors)
                    phase_blocks[key] = first
                    phasors.extend((frequency, delays[column]) for frequency in frequencies)
                else:
                    first = phase_blocks[key]
                # One source contributes one increment: -1 starts it, -2 continues.
                for index, component in enumerate(components):
                    rows[body].append((-1 if index == 0 else -2,
                                       (component, first, len(frequencies), coefficient_count)))
                    coefficient_count += len(frequencies)

        def array(value):
            return to_context(self.context, value)

        self.source_starts = array(
            np.concatenate(([0], np.cumsum([len(row) for row in rows]))).astype(
                np.int64
            )
        )
        entries = [entry for row in rows for entry in row]
        self.source_rows = array(
            np.array([entry[0] for entry in entries] or [0], dtype=np.int64))
        self.source_terms = array(
            np.array([entry[1] for entry in entries] or [(0, 0, 0, 0)], dtype=np.int64).ravel())
        # A complex array viewed as float64 is the kernel's interleaved re/im layout.
        packed = (coefficients[0] if len(coefficients) == 1
                  else np.concatenate(coefficients or [np.zeros(1, complex)]))
        del coefficients
        if not packed.size:
            packed = np.zeros(1, complex)
        self.source_coefficients = array(packed.view(np.float64))
        self._native_spectral_bytes = 16*coefficient_count
        del packed
        self.n_phasors = len(phasors)
        self.phasors = array(np.array(phasors or [(0., 0.)], dtype=float).ravel())
        self.phasor_values = self.context.zeros(2*max(self.n_phasors, 1), dtype=np.float64)
        self.analytic = not self.host_sources
        self.raw_values = np.zeros((max(offset, 1), 6))
        self.sample_values = array(self.raw_values.ravel())
        self._dispatch_key = layout

    def _current_source_modes(self):
        return (
            self.view._source_mode_configured,
            self.view._vibrations_enabled,
            self.view._controls_enabled,
            self.view._tracking_source_mask,
            self.manager._disabled,
        )

    def _clock_for(self, particles, time_s, reference_turns, step):
        if hasattr(particles, 'time_s_error'):
            return CompensatedFloat(time_s, float(particles.time_s_error))
        previous = self._clocks.get(particles)
        if (
            previous is not None and float(previous[0]) == time_s
            and previous[1] == reference_turns and previous[2] == step
        ):
            return previous[0]
        return CompensatedFloat(time_s)

    def _check_state(self):
        if (
            self.manager._revision != self.revision
            or self.view.line.tracker._buffer is not self.buffer
        ):
            raise ValueError(
                'Mechanics definition changed inside a tracking call; prepare a new call'
            )
        if self._current_source_modes() != self._source_modes:
            raise ValueError(
                'Mechanics source modes changed inside a tracking call; restart tracking'
            )

    def refresh_static(self):
        """Read mutable body settings once per call, without world poses."""
        values = np.array(
            [
                [
                    body.shift_x,
                    body.shift_y,
                    body.shift_s,
                    body.rot_x_rad,
                    body.rot_y_rad,
                    body.rot_s_rad,
                ]
                for body in (self.manager[name] for name in self.names)
            ]
        )
        installation = np.array(
            [
                [
                    body.installation.shift_x,
                    body.installation.shift_y,
                    body.installation.shift_s,
                    body.installation.rot_x_rad,
                    body.installation.rot_y_rad,
                    body.installation.rot_s_rad,
                ]
                for body in (self.manager[name] for name in self.names)
            ]
        )
        if np.iscomplexobj(values) or np.iscomplexobj(installation):
            raise ValueError('Body local alignments must be real')
        if not np.all(np.isfinite(values)) or not np.all(np.isfinite(installation)):
            raise ValueError('Body local alignments must be finite')
        if self.transverse_indices and (
            np.any(values[self.transverse_indices, 2:])
            or np.any(installation[self.transverse_indices, 2:])
        ):
            raise ValueError('Relative solenoid axis supports only transverse x/y translations')
        settings = np.column_stack((values, installation))
        if np.array_equal(settings, self._static_settings):
            return
        left = rotation_increment(*values[:, 3:].T)
        right = rotation_increment(*installation[:, 3:].T)
        data = np.empty_like(self.input)
        data[:, :3] = (
            values[:, :3]
            + installation[:, :3]
            + np.einsum('bij,bj->bi', left, installation[:, :3])
        )
        data[:, 3:] = (left + right + left @ right).reshape(-1, 9)
        upload_into(self.context, self.static_local, data.ravel())
        self._static_settings = settings

    def apply(self, time_s, time_series=None, *, time_s_error=0.):
        self._check_state()
        if not np.isscalar(time_s) or np.iscomplexobj(time_s) or not np.isfinite(time_s):
            raise ValueError('time_s must be a finite scalar in seconds')
        for source in self._atl_sources:
            source._check_time(time_s, time_s_error)
        self._prepare_dispatch(time_series)
        if self._bounded_native:
            time_series._check_time(time_s)
        live_inputs = {}
        for item in self.host_sources:
            name, binding = item.name, item.binding
            source = binding.source
            recorded = (
                not binding.live
                and time_series is not None
                and name in time_series.values
            )
            spectral = None
            exact = recorded and time_series.replay_modes[name] == 'source'
            if exact:
                time_series._check_time(time_s)
            if not binding.live and (exact or (
                not recorded and not requires_time_series(source)
            )):
                if name not in self._spectral_receivers:
                    provider = time_series._providers[name] if exact else source
                    remaining = max(0, _NATIVE_SPECTRAL_BYTES - self._native_spectral_bytes
                                    - self._spectral_receiver_bytes)
                    prepared, used = _prepare_spectral_receivers(
                        provider, item.positions, max_bytes=remaining)
                    self._spectral_receivers[name] = prepared
                    self._spectral_receiver_bytes += used
                spectral = self._spectral_receivers[name]
            if spectral is not None:
                values = self.manager._evaluate_source(
                    binding, np.array([time_s]), positions=item.positions,
                    provider=spectral, time_s_error=time_s_error,
                )[0]
            elif recorded:
                values = time_series._sample(
                    binding, time_s, positions=item.positions, time_s_error=time_s_error,
                )
            elif requires_time_series(source):
                raise ValueError(
                    f'{name}: supply a computed motion record for this source'
                )
            elif type(source) is RigidMotion:
                values = sample_at(source.time_s, source.values, time_s,
                                   time_s_error=time_s_error)
            else:
                values = self.manager._evaluate_source(
                    binding, np.array([time_s]), positions=item.positions, time_s_error=time_s_error,
                )[0]
            if (
                values.shape != (len(binding.targets), 6)
                or np.iscomplexobj(values)
                or not np.all(np.isfinite(values))
            ):
                raise ValueError(
                    f'{name}: source must return finite real motion with matching targets'
                )
            binding._check_transverse(values)
            if binding.live:
                # Providers may reuse one ndarray across bindings. Own the full
                # normalized block before another evaluation can overwrite it.
                np.copyto(self.live_values[name], values)
                live_inputs[name] = self.live_values[name]
            self.raw_values[self.row_slices[name]] = values[item.selected]
        self._check_state()
        self.view._preflight_applied(
            time_s,
            live_inputs,
            disabled_sources=self.disabled_sources,
            time_series=time_series,
        )
        if self.host_sources:
            upload_into(self.context, self.sample_values, self.raw_values.ravel())
        if self.n_phasors:
            self.context.kernels.mechanics_source_phasors(
                n=self.n_phasors,
                phasors=self.phasors,
                time_s=time_s,
                time_s_error=time_s_error,
                phasor_values=self.phasor_values,
            )
        self.context.kernels.mechanics_sources(
            n=len(self.names),
            source_starts=self.source_starts,
            source_rows=self.source_rows,
            source_terms=self.source_terms,
            source_coefficients=self.source_coefficients,
            phasor_values=self.phasor_values,
            sample_values=self.sample_values,
            dynamic_local=self.dynamic_local,
        )
        self._apply_kernels()
        self.view._remember_applied(
            time_s,
            live_inputs,
            disabled_sources=self.disabled_sources,
            time_series=time_series,
        )

    def _apply_kernels(self):
        self._calculate_bodies()
        self._lower_current()

    def _calculate_bodies(self):
        self.context.kernels.mechanics_body_update(
            n=len(self.names),
            paths_offsets=self.paths_offsets,
            paths=self.paths,
            relations=self.relations,
            static_local=self.static_local,
            dynamic_local=self.dynamic_local,
            out=self.bodyout,
        )
        if self.n_relative:
            self.context.kernels.mechanics_relative_bodies(
                n=self.n_relative,
                pairs=self.relative_pairs,
                relations=self.relative_relations,
                bodyout=self.bodyout,
                first_output=len(self.names),
            )

    def _lower_current(self):
        if self.attachments:
            self.context.kernels.mechanics_lower(
                n=len(self.attachments),
                body_indices=self.body_indices,
                geometry=self.geometry,
                baseline=self.baseline,
                offsets=self.offsets,
                bodyout=self.bodyout,
                buffer=self.buffer.buffer,
                values=self.values,
            )
        if self.sections:
            self.context.kernels.mechanics_lower_sections(
                n=len(self.sections),
                body_indices=self.section_indices,
                relations=self.section_relations,
                bodyout=self.bodyout,
                offsets=self.section_offsets,
                buffer=self.buffer.buffer,
                values=self.section_values,
            )
        if self.solenoid_axes:
            self.context.kernels.mechanics_lower_solenoid_axis(
                n=len(self.solenoid_axes),
                body_indices=self.axis_indices,
                projection=self.axis_projection,
                baseline=self.axis_baseline,
                offsets=self.axis_offsets,
                static_local=self.static_local,
                dynamic_local=self.dynamic_local,
                buffer=self.buffer.buffer,
                values=self.axis_values,
            )
        self.applied = True

    def stage_point(self, time_s, time_series, disabled_sources, live_values, *, deformations=True):
        """Evaluate a point into private body buffers; do not write alignment."""
        from .model import _BodyDeformations

        if not np.isscalar(time_s) or np.iscomplexobj(time_s) or not np.isfinite(time_s):
            raise ValueError('time_s must be a finite real scalar in seconds')
        if time_series is not None:
            time_series._check(self.manager)
        mask = tuple(disabled_sources)
        if self._point_mask != mask:
            self._configure_sources(point_mask=mask)
        self._source_modes = self._current_source_modes()
        self.refresh_static()
        for item in self.sources:
            values = np.asarray(self.manager._point_source_values(
                item.binding, time_s, time_series, live_values))
            if (values.shape != (len(item.binding.targets), 6)
                    or np.iscomplexobj(values) or not np.all(np.isfinite(values))):
                raise ValueError(f'{item.name}: source must return finite real motion with matching targets')
            item.binding._check_transverse(values)
            self.raw_values[self.row_slices[item.name]] = values[item.selected]
        self._check_state()
        if self.host_sources:
            upload_into(self.context, self.sample_values, self.raw_values.ravel())
        self.context.kernels.mechanics_sources(
            n=len(self.names), source_starts=self.source_starts, source_rows=self.source_rows,
            source_terms=self.source_terms, source_coefficients=self.source_coefficients,
            phasor_values=self.phasor_values, sample_values=self.sample_values,
            dynamic_local=self.dynamic_local)
        self._calculate_bodies()
        if not deformations:
            return None
        bodyout = self.context.nparray_from_context_array(self.bodyout).reshape(-1, 12)
        world = {name: (row[:3], row[3:].reshape(3, 3))
                 for name, row in zip(self.names, bodyout)}
        local = {}
        if self.transverse_indices:
            static = self.context.nparray_from_context_array(self.static_local).reshape(-1, 12)
            dynamic = self.context.nparray_from_context_array(self.dynamic_local).reshape(-1, 12)
            for i in self.transverse_indices:
                left, right = dynamic[i, 3:].reshape(3, 3), static[i, 3:].reshape(3, 3)
                local[self.names[i]] = (static[i, :3]+dynamic[i, :3], left+right+left@right)
        return _BodyDeformations(world, local)

    def commit_point(self):
        """Write the previously staged body state, then synchronise ownership."""
        self._lower_current()
        self.finish()

    def finish(self):
        """Synchronize conflict-detection values once per call, in one read."""
        if self.applied:
            if self.attachments:
                values = self.context.nparray_from_context_array(self.values).reshape(-1, 7)
                for attachment, value in zip(self.attachments, values):
                    attachment['last_written'] = value.copy()
            if self.sections:
                vals = self.context.nparray_from_context_array(
                    self.section_values).reshape(-1, 4, 3)
                for section, rows in zip(self.sections, vals):
                    for binding, value in zip(section['numeric'], rows):
                        binding['last_written'] = value.copy()
            if self.solenoid_axes:
                axis_values = self.context.nparray_from_context_array(self.axis_values).reshape(-1, 2)
                for attachment, value in zip(self.solenoid_axes, axis_values):
                    attachment['last_written'] = value.copy()
            self.applied = False


def can_track_prepared(tracker, particles, kwargs):
    """Conservative fixed-reference scheduler eligibility; others retain fallback."""
    allowed = {
        'ele_start',
        'ele_stop',
        'num_elements',
        'num_turns',
        'turn_by_turn_monitor',
        'freeze_longitudinal',
        'backtrack',
        'log',
        '_reset_log',
        '_force_no_end_turn_actions',
    }
    if set(kwargs) - allowed:
        return False
    monitor = kwargs.get('turn_by_turn_monitor')
    if (
        tracker.iscollective
        or tracker.line.energy_program is not None
        or tracker.line.enable_time_dependent_vars
        or tracker._sync_time_controller is not None
        or tracker.skip_end_turn_actions
        or not tracker.reset_s_at_end_turn
        or tracker.enable_pipeline_hold
        or particles.start_tracking_at_element >= 0
        or kwargs.get('ele_start') not in (None, 0)
        or kwargs.get('ele_stop') is not None
        or kwargs.get('num_elements') is not None
        or kwargs.get('backtrack', False)
        or kwargs.get('freeze_longitudinal', False)
        or kwargs.get('log') is not None
        or kwargs.get('_force_no_end_turn_actions', False)
        or monitor == 'ONE_TURN_EBE'
        or getattr(monitor, 'ebe_mode', 0) == 1
        or tracker.track_flags.XS_FLAG_BACKTRACK
        or not tracker.line.mechanics._runtime.fixed_reference
    ):
        return False
    # A shared reference clock requires a common reference speed. Reduce on
    # context and transfer one result, rather than copying the particle array.
    beta = float(particles.beta0[0])
    if not np.isfinite(beta) or beta <= 0:
        return False
    # Spare capacity uses sentinel beta0 values. Lost particles also no longer
    # consume the moving maps, so neither should force a host-scheduled fallback.
    # Keep beta0[0] as the reference, matching Tracker's shared-clock convention.
    uniform = ((particles.state <= 0) | (particles.beta0 == beta)).all()
    if hasattr(uniform, 'get'):
        uniform = uniform.get()
    return bool(uniform)


def track_prepared(
    tracker,
    particles,
    *,
    num_turns=1,
    turn_by_turn_monitor=None,
    multi_element_monitor=None,
    **kwargs,
):
    """Fixed-reference complete turns with no host clock I/O inside the loop."""
    if num_turns is None:
        num_turns = 1
    if not isinstance(num_turns, (int, np.integer)) or num_turns <= 0:
        raise ValueError('num_turns must be a positive integer')
    tracker._check_invalidated()
    if isinstance(tracker._context, xo.ContextCpu):
        if particles._num_active_particles < 0 or particles._num_lost_particles < 0:
            raise ValueError('Reorganize particles before CPU tracking')
    if tracker.line._needs_rng and not particles._has_valid_rng_state():
        particles._init_random_number_generator()
    tracker._prepare_particle_time_s_and_reference_turns(particles)
    time_s, reference_turns, step = (
        float(getattr(particles, name))
        for name in ('time_s', 'reference_turns', 't_sim')
    )
    runtime = tracker.line.mechanics._runtime
    recorder = runtime.view._applied_source_recorder
    clock = runtime._clock_for(particles, time_s, reference_turns, step)
    context = tracker._context
    native_residual = hasattr(particles, 'time_s_error')
    offsets = to_context(
        context,
        np.array(
            [
                particles._xobject._get_offset(name)
                for name in ('time_s', 'reference_turns', 't_sim')
            ] + [particles._xobject._get_offset('time_s_error') if native_residual else -1],
            dtype=np.int64,
        ),
    )

    def publish():
        context.kernels.mechanics_publish_clock(
            buffer=particles._buffer.buffer,
            offsets=offsets,
            time_s=clock.hi if native_residual else time_s,
            time_s_error=clock.lo if native_residual else 0.,
            reference_turns=reference_turns,
            t_sim=step,
        )

    flag_monitor, monitor, buffer_monitor, offset_monitor = tracker._get_monitor(
        particles, turn_by_turn_monitor, num_turns
    )
    tracker.record_last_track = monitor
    tracker.record_multi_element_last_track = multi_element_monitor
    kernel, args = tracker._prepare_track_kernel_arguments(
        particles,
        flag_monitor=flag_monitor,
        buffer_monitor=buffer_monitor,
        offset_monitor=offset_monitor,
        multi_element_monitor=multi_element_monitor,
    )
    args.update(
        num_turns=1,
        ele_start=0,
        num_ele_track=tracker.num_elements,
        flag_end_turn_actions=True,
    )
    try:
        for _ in range(num_turns):
            world_clock = clock + tracker.line.mechanics._time_origin_s
            runtime.apply(
                world_clock.hi,
                tracker.line.mechanics._time_series,
                time_s_error=world_clock.lo,
            )
            publish()
            kernel(**args)
            # Keep the low part across calls without changing the Particles
            # layout. An externally edited time/reference/step starts a new
            # clock epoch at the published physical time.
            clock = clock + step
            time_s = float(clock)
            reference_turns += 1.0
            if recorder is not None:
                recorder._complete_tracking_turn()
    finally:
        publish()
        if not native_residual:
            runtime._clocks[particles] = (clock, reference_turns, step)
