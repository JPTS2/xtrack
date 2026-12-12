"""Prepared motion retains validation and logging contracts on nested supports."""
import numpy as np
import pytest
import xobjects as xo
import xtrack as xt
from xobjects.test_helpers import for_all_test_contexts


def nested_line(context):
    line = xt.Line(elements={
        'q': xt.Quadrupole(length=.5, k1=.1, shift_x=3e-6),
        'd': xt.Drift(length=.7),
    })
    line.set_particle_ref('proton', p0c=7e12)
    line.build_tracker(_context=context)
    manager = line.env.mechanics
    manager.new_girder('support', at=xt.Frame.from_survey_angles(X=0., Y=0., Z=.25))
    manager.new_body('magnet', line=line, elements=['q'], parent='support', kind='magnet')
    manager.new_body('pickup', at=xt.Frame.from_survey_angles(X=0., Y=0., Z=.3), parent='magnet', kind='pickup')
    manager.add_source('ground', xt.mechanics.Harmonic(2e-8, 100., .3),
                       targets='support', component='y')
    manager.add_source('local', xt.mechanics.Harmonic(1e-9, 300., .4, unit='rad'),
                       targets='magnet', component='roll')
    return line


def coordinates(context, particles):
    return {name: context.nparray_from_context_array(getattr(particles, name))
            for name in ('x', 'px', 'y', 'py', 'zeta', 'delta', 'at_turn')}


@for_all_test_contexts
def test_empty_log_auto_keeps_prepared_motion_and_log_reset(test_context, monkeypatch):
    line = nested_line(test_context)

    def unexpected_callback_check(*args):
        pytest.fail('An empty builtin log needs no post-callback geometry check')

    monkeypatch.setattr(line.mechanics, '_check_tracking_callback', unexpected_callback_check)
    results = []
    for backend in ('reference', 'auto'):
        line.mechanics.enable_vibrations(backend=backend)
        particles = line.build_particles(x=1e-6, y=2e-6)
        line.log_last_track = {'stale': [1.]}
        line.track(particles, num_turns=3, log=xt.Log())
        assert line.log_last_track == {}
        assert (line.mechanics._runtime is not None) == (backend == 'auto')
        results.append(coordinates(test_context, particles))
        line.mechanics.disable_vibrations()
    for name in results[0]:
        np.testing.assert_allclose(results[0][name], results[1][name], rtol=2e-13, atol=2e-17)


@pytest.mark.parametrize('log_kind', ['callback', 'subclass'])
@pytest.mark.parametrize('backend', ['auto', 'compiled'])
def test_mechanics_rejects_log_geometry_edits_before_particle_tracking(log_kind, backend):
    line = nested_line(xo.ContextCpu())
    line.mechanics.enable_vibrations(backend=backend)
    calls = []
    def mutate(line, particles):
        calls.append(int(particles.at_turn[0]))
        line['q'].length += .01
        return 0.
    class MutatingEmptyLog(xt.Log):
        def __iter__(self):
            mutate(line, particles)
            return super().__iter__()
    particles = line.build_particles()
    log = xt.Log(change=mutate) if log_kind == 'callback' else MutatingEmptyLog()
    with pytest.raises(ValueError, match='reference geometry changed'):
        line.track(particles, num_turns=1, log=log, turn_by_turn_monitor=True)
    assert calls == [0]
    assert (line.mechanics._runtime is None) == (backend == 'auto')
    assert particles.at_turn[0] == 0
    assert particles.reference_turns == 0.
    assert particles.time_s == 0.
    assert not line.record_last_track.state.any()
    assert not line.log_last_track


def test_mechanics_log_strength_update_is_applied_to_the_same_turn():
    line = nested_line(xo.ContextCpu())
    initial = line.build_particles(x=1e-3, y=2e-4)
    expected, actual = initial.copy(), initial.copy()
    line.mechanics.enable_vibrations(backend='compiled')
    line['q'].k1 = .7
    line.track(expected, num_turns=2)
    line['q'].k1 = .1

    def set_strength(line, particles):
        line['q'].k1 = .7
        return line['q'].k1

    line.track(actual, num_turns=2, log=xt.Log(strength=set_strength))
    for name, values in coordinates(line._context, expected).items():
        np.testing.assert_allclose(values, getattr(actual, name), rtol=1e-14, atol=1e-17)
    assert line.log_last_track['strength'] == [.7, .7]


@pytest.mark.parametrize('with_log', [False, True])
def test_failed_source_turn_stays_out_of_monitor_and_history(with_log):
    class LiveMotion(xt.mechanics.Harmonic):
        fail = True

        def evaluate(self, time_s, positions_m):
            if self.fail and np.any(np.asarray(time_s) > 0.):
                raise ValueError('source unavailable')
            return super().evaluate(time_s, positions_m)

    line = nested_line(xo.ContextCpu())
    view = line.mechanics
    source = LiveMotion(1e-8, 20000., .5)
    view.manager.add_source('mover', source, targets='support',
                            role='control', live=True)
    recorder = view.record_applied_sources(sources='mover')
    view.enable_vibrations(backend='compiled')
    particles = line.build_particles(x=1e-6, y=2e-6)
    monitor = xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=2, num_particles=1)
    log = xt.Log(turn=lambda line, p: int(p.at_turn[0])) if with_log else None

    with pytest.raises(ValueError, match='source unavailable'):
        line.track(particles, num_turns=2, log=log, turn_by_turn_monitor=monitor)
    assert particles.at_turn[0] == 1
    assert particles.reference_turns == 1.
    assert particles.time_s == particles.t_sim
    assert line.record_last_track is monitor
    np.testing.assert_array_equal(monitor.state[0], [1, 0])
    np.testing.assert_array_equal(recorder.snapshot().time_s, [0.])
    if with_log:
        assert line.log_last_track['turn'] == [0]

    source.fail = False
    line.track(particles, num_turns=1, log=log, turn_by_turn_monitor=monitor)
    np.testing.assert_array_equal(monitor.state[0], [1, 1])
    np.testing.assert_array_equal(recorder.snapshot().time_s, [0., particles.t_sim])
    assert particles.at_turn[0] == 2


def test_rejected_log_cancels_pending_applied_history_and_can_retry():
    line = nested_line(xo.ContextCpu())
    view = line.mechanics
    view.manager.add_source('mover', xt.mechanics.Harmonic(1e-8, 0., .5),
                            targets='support', role='control', live=True)
    recorder = view.record_applied_sources(sources='mover')
    view.enable_vibrations(backend='compiled')
    particles = line.build_particles()

    def edit_reference_clock(line, particles):
        particles.time_s += 1.

    with pytest.raises(ValueError, match='Reference clock changed'):
        line.track(particles, log=xt.Log(change=edit_reference_clock))
    assert recorder.n_samples == 0
    assert particles.time_s == 0.
    assert particles.at_turn[0] == 0
    line.track(particles)
    assert recorder.n_samples == 1
    assert particles.at_turn[0] == 1


def test_alias_filter_checks_live_attached_objects_across_all_physical_lines():
    line = nested_line(xo.ContextCpu())
    env = line.env
    env.new('unrelated', xt.Quadrupole, length=.1)
    unrelated = env.new_line(name='unrelated_line', components=['unrelated', 'unrelated'])
    line.mechanics.enable_vibrations()
    line.track(line.build_particles(), num_turns=1)
    # Unconsumed aliases are permitted; an attached object under a new name is not.
    env.element_dict['renamed_q'] = env.element_dict['q']
    aliased = env.new_line(name='other_physical_line', components=['renamed_q'])
    with pytest.raises(ValueError, match='shared/repeated'):
        line.track(line.build_particles(), num_turns=1)
    assert unrelated.env is aliased.env is env


@pytest.mark.parametrize('kind', ['slice', 'replica_chain', 'replica_of_slice'])
@pytest.mark.parametrize('late', [False, True])
def test_alias_filter_includes_hidden_parents(kind, late):
    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=.5)
    line = env.new_line(name='ring', components=['q'])
    line.set_particle_ref('proton', p0c=7e12)

    def introduce_alias():
        if kind == 'replica_chain':
            env.element_dict['r1'] = xt.Replica(parent_name='q')
            env.element_dict['r2'] = xt.Replica(parent_name='r1')
            return env.new_line(name='other', components=['r2'])
        # Construct the additional physical line before slicing. Preparing its
        # tracker is unnecessary for this alias to consume q's fields.
        if kind == 'slice':
            other = env.new_line(name='other', components=['q'])
            other.slice_thick_elements(
                slicing_strategies=[xt.Strategy(slicing=xt.Teapot(2, mode='thick'))],
                with_progress=False,
            )
            return other
        parent = env.element_dict['q']
        element = xt.ThickSliceQuadrupole(_parent=parent, weight=.5,
                                          _buffer=parent._buffer)
        element.parent_name = 'q'
        env.element_dict['slc'] = element
        env.element_dict['r1'] = xt.Replica(parent_name='slc')
        return env.new_line(name='other', components=['r1'])

    if late:
        view = line.mechanics
        view.new_girder('g', elements=['q']).shift_y = 1e-6
        view.enable_vibrations(backend='compiled')
        view._prepare_for_tracking()
        other = introduce_alias()
        with pytest.raises(ValueError, match='shared/repeated'):
            line.track(line.build_particles(), num_turns=1)
    else:
        other = introduce_alias()
        with pytest.raises(ValueError, match='shared/repeated'):
            line.mechanics.new_girder('g', elements=['q'])
        assert not env.mechanics.bodies
    assert line['q'].shift_y == 0.
    assert other.env is env


def test_alias_filter_rejects_distinct_wrappers_of_attached_storage():
    line = nested_line(xo.ContextCpu())
    env = line.env
    target = env.element_dict['q']
    env.element_dict['alias'] = xt.Quadrupole(_xobject=target._xobject)
    assert env.element_dict['alias'] is not target
    other = env.new_line(name='raw_wrapper_alias', components=['alias'])
    with pytest.raises(ValueError, match='shared/repeated'):
        env.mechanics.apply()
    assert line['q'].shift_x == 3e-6
    assert other.env is env


def test_empty_log_source_failure_keeps_completed_turn_and_can_resume():
    class InterruptibleMotion(xt.mechanics.Harmonic):
        fail = False

        def evaluate(self, time_s, positions_m):
            if self.fail and np.any(np.asarray(time_s) > 0.):
                raise ValueError('source unavailable')
            return super().evaluate(time_s, positions_m)

    line = nested_line(xo.ContextCpu())
    source = InterruptibleMotion(1e-8, 20000., .5)
    line.env.mechanics.add_source('pump', source, targets='support')
    line.mechanics.enable_vibrations()
    initial = line.build_particles(x=1e-6, y=2e-6)
    expected, actual = initial.copy(), initial.copy()
    line.track(expected, num_turns=2, log=xt.Log())
    source.fail = True
    with pytest.raises(ValueError, match='source unavailable'):
        line.track(actual, num_turns=2, log=xt.Log())
    assert actual.at_turn[0] == 1
    assert actual.reference_turns == 1.
    assert actual.time_s == actual.t_sim
    source.fail = False
    line.track(actual, num_turns=1, log=xt.Log())
    for name, values in coordinates(line._context, expected).items():
        np.testing.assert_array_equal(values, getattr(actual, name))
    assert actual.time_s == expected.time_s


@pytest.mark.parametrize('finish_during_evaluation', [False, True])
def test_source_cannot_add_callbacks_to_an_admitted_empty_log(finish_during_evaluation):
    line = nested_line(xo.ContextCpu())
    log = xt.Log()
    callbacks = []

    def mutate(line, particles):
        callbacks.append(True)
        line['q'].length += .01

    class LogChangingMotion(xt.mechanics.Harmonic):
        change_log = True

        def evaluate(self, time_s, positions_m):
            if self.change_log:
                if finish_during_evaluation:
                    # Exercise bookkeeping being cleared during user source
                    # code; the freeze must retain its admitted log locally.
                    line.mechanics._finish_tracking()
                log['change'] = mutate
            return super().evaluate(time_s, positions_m)

    source = LogChangingMotion(1e-9, 10.)
    line.env.mechanics.add_source('custom', source, targets='support')
    line.mechanics.enable_vibrations()
    particles = line.build_particles(x=1e-6, y=2e-6)
    initial = {name: values.copy()
               for name, values in coordinates(line._context, particles).items()}
    with pytest.raises(ValueError, match='initially empty Log changed'):
        line.track(particles, num_turns=2, log=log)
    assert not callbacks
    assert line['q'].length == .5
    assert particles.at_turn[0] == 0
    assert particles.time_s == 0.
    for name, values in initial.items():
        np.testing.assert_array_equal(values, getattr(particles, name))
    assert line.mechanics._prepared_empty_log is None
    # Failure does not retain the old mutable log or contaminate a later call.
    source.change_log = False
    log.clear()
    line.track(particles, num_turns=1, log=log)
    assert particles.at_turn[0] == 1
    assert line.mechanics._prepared_empty_log is None


@for_all_test_contexts
def test_environment_copy_tracks_independently_in_one_allocation_buffer(test_context):
    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=.5, k1=.1)
    env.new('d', xt.Drift, length=.7)
    line = env.new_line(name='beam', components=['q', 'd'])
    line.set_particle_ref('proton', p0c=7e12)
    line.build_tracker(_context=test_context)
    line.mechanics.new_girder('g', elements=['q'])
    env.mechanics.add_source('motion', xt.mechanics.Harmonic(1e-6, 0., np.pi/2),
                            targets='g')
    line.mechanics.enable_vibrations(backend='compiled')

    copied = env.copy(with_progress=False)
    other = copied.lines['beam']
    assert not other.mechanics.automatic_updates_enabled
    # Sharing an allocation buffer is supported: copied elements retain
    # distinct storage, unlike explicit aliases of one writable Xobject.
    other.build_tracker(_buffer=line.tracker._buffer)
    original_element, copied_element = line['q']._xobject, other['q']._xobject
    assert original_element._buffer is copied_element._buffer
    assert original_element._offset != copied_element._offset
    copied.mechanics['g'].installation.shift_y = 3e-6
    other.mechanics.enable_vibrations(backend='compiled')

    first, second = line.build_particles(), other.build_particles()
    line.track(first)
    original_alignment = line['q'].shift_y
    other.track(second)
    assert line['q'].shift_y == original_alignment == pytest.approx(1e-6)
    assert other['q'].shift_y == pytest.approx(4e-6)
    np.testing.assert_allclose(
        test_context.nparray_from_context_array(second.py),
        4 * test_context.nparray_from_context_array(first.py),
        rtol=2e-14, atol=1e-22,
    )
    env.mechanics.restore()
    assert line['q'].shift_y == 0.
    assert other['q'].shift_y == pytest.approx(4e-6)
