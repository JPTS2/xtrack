"""Consumed-source dispatch retains receiver identity and ordered rotations."""

import numpy as np
import pytest
import xobjects as xo
from xobjects.test_helpers import for_all_test_contexts

import xtrack as xt
from xtrack.mechanics.runtime import PreparedMechanics, FIELDS
from xtrack.mechanics.model import MechanicalTimeSeries

DATUM = dict(x=[0.], y=[0.], s=[0.], contact_width=2e-3)


def make_line(context):
    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=0.5, k1=0.1, shift_x=0.003, rot_s_rad=0.03)
    env.new('d', xt.Drift, length=0.5)
    line = env.new_line(name='beam', components=['q', 'd'])
    line.set_particle_ref('proton', p0c=7e12)
    line.build_tracker(_context=context)
    env.mechanics.new_girder('floor', at=xt.Frame(), supports=DATUM)
    line.mechanics.new_girder('g', elements=['q'], parent='floor')
    return env, line


def alignment(line):
    return np.array([getattr(line['q'], field) for field in FIELDS])


@for_all_test_contexts
def test_consumed_closure_skips_unrelated_expired_motion_and_static_settings(
    test_context,
):
    env, line = make_line(test_context)
    other = env.mechanics.new_girder('other', at=xt.Frame.from_survey_angles(X=100.0, Y=0.0, Z=0.0), supports=DATUM)
    env.mechanics.add_source(
        'expired',
        xt.mechanics.RigidMotion([0.0, 0.1], np.zeros((2, 1, 6))),
        targets='other',
    )
    env.mechanics.add_source(
        'active', xt.mechanics.Harmonic(2e-8, 3.0), targets='floor'
    )
    # An unused body cannot affect the consumer's prepared static settings.
    other.installation.shift_y = 1j
    runtime = PreparedMechanics(line.mechanics)
    assert runtime.names == ('floor', 'g')
    assert [item.name for item in runtime.sources] == ['active']
    runtime.refresh_static()
    runtime.apply(0.5)
    runtime.finish()
    line.mechanics.apply(time_s=0.5)
    expected = alignment(line)
    runtime.apply(0.5)
    runtime.finish()
    np.testing.assert_allclose(alignment(line), expected, atol=3e-17, rtol=2e-14)
    record = MechanicalTimeSeries(
        env.mechanics, [0.0, 0.1], {'expired': np.zeros((2, 1, 6))}
    )
    runtime.apply(0.5, record)
    runtime.finish()
    np.testing.assert_allclose(alignment(line), expected, atol=3e-17, rtol=2e-14)


@for_all_test_contexts
def test_relevant_custom_source_keeps_full_receiver_order_before_selection(
    test_context,
):
    env, line = make_line(test_context)
    env.mechanics.new_girder('other', at=xt.Frame.from_survey_angles(X=100.0, Y=0.0, Z=0.0), supports=DATUM)

    class JointReceivers:
        frame = 'body_local'
        unit = 'm'

        def __init__(self):
            self.receivers = []

        def evaluate(self, time_s, positions_m):
            self.receivers.append(positions_m.copy())
            # The second receiver's realization explicitly depends on total size.
            return np.broadcast_to(
                (1 + np.arange(len(positions_m))) * len(positions_m) * 1e-8,
                (len(time_s), len(positions_m)),
            )

    source = JointReceivers()
    env.mechanics.add_source('joint', source, targets=['other', 'g'])
    line.mechanics.apply(time_s=0.2)
    expected = alignment(line)
    runtime = PreparedMechanics(line.mechanics)
    runtime.apply(0.2)
    runtime.finish()
    assert source.receivers[-1].shape == (2, 3)
    np.testing.assert_array_equal(source.receivers[-1], source.receivers[0])
    assert runtime.raw_values.shape == (1, 6)
    assert runtime.raw_values[0, 1] == 4e-8
    np.testing.assert_allclose(alignment(line), expected, atol=3e-17, rtol=2e-14)


@pytest.mark.parametrize('recorded', [False, True])
def test_composed_continuous_sources_run_natively_and_match_host(monkeypatch, recorded):
    env, line = make_line(xo.ContextCpu())
    env.mechanics.new_girder('other', at=xt.Frame.from_survey_angles(X=100., Y=0., Z=0.), supports=DATUM)
    def spectral_args(seed):
        return dict(frequency_hz=[0., 3., 6., 7.], density=[0., 1e-12, 1e-12, 0.],
                    seed=seed, correlation_length_m=30., method='modes', n_modes=16)
    def spectral(seed):
        return xt.mechanics.PSD(**spectral_args(seed))
    floor = xt.mechanics.VectorGroundMotion((None, spectral(4), None))
    excess = xt.mechanics.VectorGroundMotion((None, xt.mechanics.PSD(
        **spectral_args(5), region_center_m=(0., 0., 0.), region_width_m=20.), None))
    pump = xt.mechanics.PointSource(spectral(6), (0., 1., 2.), 10., 300.)
    for name, source in (('floor', floor), ('excess', excess), ('pump', pump)):
        env.mechanics.add_source(name, source, targets=('other', 'floor'))
    record = (env.mechanics.compute_time_series(time_s=np.linspace(0., 1., 51))
              if recorded else None)
    times = (.2, .37, .91)
    expected = []
    for time in times:
        line.mechanics.apply(time_s=time, time_series=record)
        expected.append(alignment(line).copy())

    def host_receivers(self, positions):
        raise AssertionError('A finite mode field was evaluated on the host')
    monkeypatch.setattr(xt.mechanics.sources._ScalarModeField, '_prepare_receivers', host_receivers)

    runtime = PreparedMechanics(line.mechanics)
    assert [item.name for item in runtime.native_sources] == ['floor', 'excess', 'pump']
    for time, reference in zip(times, expected):
        runtime.apply(time, record)
        runtime.finish()
        np.testing.assert_allclose(alignment(line), reference, atol=3e-18, rtol=0.)
    # One phasor per mode for each field; the pump's adds one per consumed body.
    assert runtime.n_phasors == 16 * 3


def test_cached_composite_exact_provider_changes_with_the_prescribed_record():
    env, line = make_line(xo.ContextCpu())
    psd = xt.mechanics.PSD(
        [0., 3., 6., 7.], [0., 1e-12, 1e-12, 0.], seed=4,
    )
    spectral = xt.mechanics.PSD(
        [0., 3., 6., 7.], [0., 1e-12, 1e-12, 0.],
        seed=5, correlation_length_m=30., method='modes', n_modes=16,
    )
    source = xt.mechanics.VectorGroundMotion((psd, spectral, None))
    env.mechanics.add_source('mixed_field', source, targets='floor')
    first = env.mechanics.compute_time_series(time_s=np.arange(64)/32)
    second = env.mechanics.compute_time_series(time_s=np.arange(128)/64)
    sampled = env.mechanics.compute_time_series(time_s=np.arange(64)/32,
                                               interpolation='linear')
    runtime = PreparedMechanics(line.mechanics)
    values = []
    for record in (first, second, sampled, first):
        line.mechanics.apply(time_s=.37, time_series=record)
        reference = alignment(line).copy()
        runtime.apply(.37, record)
        runtime.finish()
        np.testing.assert_allclose(alignment(line), reference, atol=3e-18, rtol=0.)
        values.append(reference)
        prepared = any(value is not None for value in runtime._spectral_receivers.values())
        assert prepared == (record is not sampled)
    assert abs(values[0][0]-values[1][0]) > 1e-12
    np.testing.assert_array_equal(values[0], values[-1])


@pytest.mark.parametrize('reverse', [False, True])
@for_all_test_contexts
def test_mixed_sources_keep_native_evaluation_and_noncommuting_order(
    test_context, monkeypatch, reverse
):
    env, line = make_line(test_context)

    class CustomYaw:
        frame = 'body_local_rigid'

        def evaluate(self, time_s, positions_m):
            values = np.zeros((len(time_s), len(positions_m), 6))
            values[..., 4] = 0.3
            values[..., 0] = 2e-5
            return values

    sources = [
        ('pitch', xt.mechanics.Harmonic(0.2, 0.0, np.pi / 2, unit='rad'), 'pitch'),
        ('custom', CustomYaw(), None),
        ('roll', xt.mechanics.Harmonic(0.4, 0.0, np.pi / 2, unit='rad'), 'roll'),
    ]
    for name, source, component in reversed(sources) if reverse else sources:
        env.mechanics.add_source(name, source, targets='g', component=component)
    line.mechanics.apply(time_s=0.2)
    expected = alignment(line)
    runtime = PreparedMechanics(line.mechanics)
    assert [item.name for item in runtime.host_sources] == ['custom']
    assert {item.name for item in runtime.native_sources} == {'pitch', 'roll'}

    def forbidden(*args, **kwargs):
        raise AssertionError('A mixed binding moved an analytic source onto the host')

    monkeypatch.setattr(xt.mechanics.Harmonic, 'evaluate', forbidden)
    runtime.apply(0.2)
    runtime.finish()
    np.testing.assert_allclose(alignment(line), expected, atol=3e-16, rtol=3e-14)
    payload = runtime.sample_values
    rows = runtime.source_rows
    runtime.apply(0.3)
    runtime.finish()
    assert runtime.sample_values is payload
    assert runtime.source_rows is rows


@for_all_test_contexts
def test_partial_record_mixes_interpolated_native_and_live_sources(test_context):
    env, line = make_line(test_context)

    class LiveOffset:
        frame = 'body_local'
        unit = 'm'
        value = 2e-8

        def evaluate(self, time_s, positions_m):
            return np.full((len(time_s), len(positions_m)), self.value)

    live = LiveOffset()
    env.mechanics.add_source(
        'recorded', xt.mechanics.Harmonic(1e-8, 2.0), targets='floor'
    )
    env.mechanics.add_source(
        'native', xt.mechanics.Harmonic(3e-8, 3.0), targets='g', component='x'
    )
    env.mechanics.add_source('control', live, targets='g', live=True, role='control')
    values = np.zeros((2, 1, 6))
    values[:, 0, 1] = [0.0, 4e-8]
    record = MechanicalTimeSeries(env.mechanics, [0.0, 1.0], {'recorded': values})
    runtime = PreparedMechanics(line.mechanics)
    runtime.apply(0.25, record)
    runtime.finish()
    assert [item.name for item in runtime.native_sources] == ['native']
    assert [item.name for item in runtime.host_sources] == ['recorded', 'control']
    line.mechanics.apply(time_s=0.25, time_series=record)
    expected = alignment(line)
    runtime.apply(0.25, record)
    runtime.finish()
    np.testing.assert_allclose(alignment(line), expected, atol=3e-17, rtol=2e-14)
    live.value = 7e-8
    runtime.apply(0.25, record)
    runtime.finish()
    assert alignment(line)[1] - expected[1] == pytest.approx(5e-8, abs=3e-17)


def test_live_builtin_is_captured_and_mode_changes_fail_before_lowering():
    env, line = make_line(xo.ContextCpu())
    env.mechanics.add_source(
        'live',
        xt.mechanics.Harmonic(2e-8, 0.0, np.pi / 2),
        targets='g',
        live=True,
        role='control',
    )
    runtime = PreparedMechanics(line.mechanics)
    assert not runtime.native_sources
    assert [item.name for item in runtime.host_sources] == ['live']
    runtime.apply(0.2)
    runtime.finish()
    np.testing.assert_allclose(
        line.mechanics._last_control_values['live'],
        [[0.0, 2e-8, 0.0, 0.0, 0.0, 0.0]],
        atol=1e-25,
    )
    before = alignment(line).copy()
    line.mechanics.freeze_updates()
    with pytest.raises(ValueError, match='source modes changed'):
        runtime.apply(0.3)
    np.testing.assert_array_equal(alignment(line), before)


@for_all_test_contexts
def test_multiline_subset_mapping_keeps_each_beam_clock_and_origin(test_context):
    env = xt.Environment()
    for index in range(2):
        env.new(f'q{index}', xt.Quadrupole, length=0.5, k1=0.1)
    lines = [
        env.new_line(name=f'beam{index}', components=[f'q{index}'])
        for index in range(2)
    ]
    buffer = None
    for index, heading in enumerate((0.0, np.pi)):
        name = f'q{index}'
        line = lines[index]
        line.set_particle_ref('proton', p0c=7e12)
        line.build_tracker(_context=test_context, _buffer=buffer)
        buffer = line.tracker._buffer
        line.mechanics.set_reference_frame(
            xt.Frame.from_survey_angles(X=10.0 * index, theta=heading)
        )
        line.mechanics.new_girder(f'g{index}', elements=[name], supports=DATUM)
    env.mechanics.add_source(
        'wave',
        xt.mechanics.PlaneWave(
            1e-8, 9.0, (1.0, 0.0, 0.0), 300.0, polarization=(1.0, 1.0, 0.0)
        ),
        targets=['g0', 'g1'],
    )
    values = np.zeros((2, 2, 6))
    values[:, :, 1] = [[1e-9, 2e-9], [3e-9, 4e-9]]
    values[:, :, 3] = [[1e-7, 2e-7], [3e-7, 4e-7]]
    env.mechanics.add_source(
        'record',
        xt.mechanics.RigidMotion([0.0, 1.0], values, target_names=['g1', 'g0']),
        targets=['g1', 'g0'],
    )
    for index, line in enumerate(lines):
        line.mechanics.apply(time_s=0.2)
        expected = np.array([getattr(line[f'q{index}'], f) for f in FIELDS])
        runtime = PreparedMechanics(line.mechanics)
        assert runtime.names == (f'g{index}',)
        runtime.apply(0.2)
        runtime.finish()
        actual = [getattr(line[f'q{index}'], f) for f in FIELDS]
        np.testing.assert_allclose(actual, expected, atol=3e-17, rtol=3e-14)
        line.mechanics.enable_vibrations(
            backend='compiled', time_origin_s=0.2 + 0.2 * index
        )
    first, second = [line.build_particles(x=1e-7, y=2e-8) for line in lines]
    lines[0].track(first, num_turns=3)
    first_time = first.time_s
    lines[1].track(second, num_turns=3)
    assert first.time_s == first_time == second.time_s
    assert first.reference_turns == second.reference_turns == 3.0
    assert lines[0].mechanics.last_applied_time_s == pytest.approx(
        0.2 + 2 * first.t_sim
    )
    assert lines[1].mechanics.last_applied_time_s == pytest.approx(
        0.4 + 2 * second.t_sim
    )


def test_recorder_preflight_failure_precedes_public_alignment_writes(monkeypatch):
    env, line = make_line(xo.ContextCpu())
    env.mechanics.add_source(
        'live',
        xt.mechanics.Harmonic(2e-8, 0.0, np.pi / 2),
        targets='g',
        role='control',
        live=True,
    )
    runtime = PreparedMechanics(line.mechanics)
    before = alignment(line).copy()

    def reject(time_s, source_values, **kwargs):
        assert source_values['live'][0, 1] == 2e-8
        raise ValueError('Recorder rejected this freeze')

    monkeypatch.setattr(line.mechanics, '_preflight_applied', reject)
    with pytest.raises(ValueError, match='Recorder rejected'):
        runtime.apply(0.2)
    np.testing.assert_array_equal(alignment(line), before)
    assert not runtime.applied


def test_live_bindings_own_shared_provider_staging_before_next_evaluation():
    env, line = make_line(xo.ContextCpu())

    class ReusedBuffer:
        frame = 'body_local_rigid'

        def __init__(self):
            self.values = np.zeros((1, 1, 6))

        def evaluate(self, time_s, positions_m):
            self.values[:] = 0.0
            self.values[0, :, 1] = 1e-8 + 4e-8 * positions_m[:, 2]
            return self.values

    source = ReusedBuffer()
    for name, target in [('first', 'floor'), ('second', 'g')]:
        env.mechanics.add_source(
            name, source, targets=target, role='control', live=True
        )
    line.mechanics.enable_vibrations(backend='compiled')
    runtime = PreparedMechanics(line.mechanics)
    runtime.apply(0.0)
    runtime.finish()
    assert line.mechanics._last_control_values['first'][0, 1] == 1e-8
    assert line.mechanics._last_control_values['second'][0, 1] == 2e-8
    before = alignment(line).copy()
    line.mechanics.disable_vibrations()
    np.testing.assert_allclose(alignment(line), before, atol=3e-17, rtol=2e-14)


def _mode_psd(seed, **kwargs):
    return xt.mechanics.PSD([0., 1., 20., 30.], [0., 1e-12, 1e-12, 0.], seed=seed,
                            correlation_length_m=30., method='modes', n_modes=24, **kwargs)


def _rigid_psd():
    density = np.zeros((3, 6, 6))
    density[:, 0, 0] = 1e-12
    density[:, 3, 3] = 2e-13
    return xt.mechanics.PSD([1., 5., 10.], density, 957, [2., 8., 1., 1., 1., 1.],
                            method='modes', n_modes=24)


@pytest.mark.parametrize('source, options', [
    (xt.mechanics.Harmonic(1e-6, 3.3, .4), dict(component='y')),
    (xt.mechanics.Spectrum([1., 7.], [1e-6, 2e-6], [.1, -.3], unit='rad'), dict(component='roll')),
    (_mode_psd(1), dict(component='x')),
    (xt.mechanics.VectorGroundMotion((_mode_psd(4), _mode_psd(5), None),
                                     mixing=[[1, .2, 0], [0, 1, 0], [.3, 0, 1]]), {}),
    (xt.mechanics.VectorGroundMotion((None, _mode_psd(6, region_center_m=(3., 0., 10.),
                                                      region_width_m=20.), None)), {}),
    (_rigid_psd(), {}),
    (xt.mechanics.RayleighWaveField([1., 10., 30.], [1e-14, 4e-15, 1e-15],
                                  42, [300., 250., 200.], [.7, .4, -.2], n_modes=24), {}),
    (xt.mechanics.PlaneWave(1e-6, 4., direction=(0, 0, 1), speed_m_s=300.,
                            origin_m=(1e3, 0., -2e4)), {}),
    (xt.mechanics.PointSource(xt.mechanics.Spectrum([3., 9.], [1e-6, 5e-7]),
                              (2., 1., 12.), 10., 80.), {}),
    (xt.mechanics.PointSource(_mode_psd(8), (2., 1., 12.), 10., 80.), {}),
], ids=['harmonic', 'spectrum', 'scalar_modes', 'floor_modes', 'region', 'rigid_modes', 'rayleigh_wave',
        'plane_wave', 'point_spectrum', 'point_modes'])
@for_all_test_contexts
def test_native_sinusoids_equal_host_evaluation(source, options, test_context):
    """Every finite analytic binding runs natively and equals its host evaluation."""
    env = xt.Environment()
    names = []
    for i in range(4):
        env.new(f'q{i}', xt.Quadrupole, length=.5, k1=.1)
        env.new(f'd{i}', xt.Drift, length=4.5)
        names += [f'q{i}', f'd{i}']
    line = env.new_line(name='beam', components=names)
    line.set_particle_ref('proton', p0c=7e12)
    line.build_tracker(_context=test_context)
    supports = dict(x=[-.3, .3, 0.], y=[-.5]*3, s=[-.2, -.2, .3], contact_width=2e-3)
    for i in range(4):
        line.mechanics.new_girder(f'g{i}', elements=[f'q{i}'], supports=supports if i % 2 else DATUM)
    env.mechanics.add_source('source', source, targets=tuple(f'g{i}' for i in range(4)), **options)
    runtime = PreparedMechanics(line.mechanics)
    assert [item.name for item in runtime.native_sources] == ['source']

    def poses():
        return np.array([[getattr(line[f'q{i}'], field) for field in FIELDS] for i in range(4)])

    for time in (0., .37, 12.9):
        line.mechanics.apply(time_s=time)
        host = poses()
        runtime.apply(time)
        runtime.finish()
        # The host fits rotations from field differences across a 1 mm half-width,
        # so its rounding is eps x phase (up to ~2000 rad here) / 1 mm; element
        # shifts carry it over a lever arm below 0.5 m. Native rows are exact.
        rotation = 1e-12 * np.max(np.abs(host)) / 1e-3
        np.testing.assert_allclose(poses()[:, 3:], host[:, 3:], rtol=0, atol=rotation)
        np.testing.assert_allclose(poses()[:, :3], host[:, :3], rtol=0, atol=.5*rotation)

    if type(source) is xt.mechanics.RayleighWaveField:
        record = env.mechanics.compute_time_series(time_s=[0., 1., 15.])
        assert record.replay_modes['source'] == 'source'
        line.mechanics.apply(time_s=.37, time_series=record)
        host = poses()
        runtime.apply(.37, record)
        runtime.finish()
        np.testing.assert_allclose(poses(), host, rtol=0, atol=rotation)


def test_native_plane_wave_fit_is_exact_at_a_large_travel_delay():
    """A point support follows the floor slope -A k cos(phase) sinc(k w/2), to rounding."""
    env, line = make_line(xo.ContextCpu())
    amplitude, frequency, speed, origin_z = 1e-6, 4., 300., -2e4
    env.mechanics.add_source('wave', xt.mechanics.PlaneWave(
        amplitude, frequency, direction=(0, 0, 1), speed_m_s=speed,
        origin_m=(1e3, 0., origin_z)), targets='floor')
    runtime = PreparedMechanics(line.mechanics)
    wavenumber, half = 2*np.pi*frequency/speed, 1e-3
    for time in (0., .37, 12.9):
        runtime.apply(time)
        runtime.finish()
        local = runtime.context.nparray_from_context_array(runtime.dynamic_local).reshape(-1, 12)
        phase = 2*np.pi*frequency*(time - (0. - origin_z)/speed)
        slope = -amplitude*wavenumber*np.cos(phase)*np.sin(wavenumber*half)/(wavenumber*half)
        index = list(runtime.names).index('floor')
        # The body's s axis follows the fitted floor slope dy/ds: rotation entry R[1, 2].
        assert local[index, 3 + 5] == pytest.approx(slope, rel=1e-10, abs=1e-20)


@for_all_test_contexts
def test_shared_phasors_and_zero_analytic_sources(test_context):
    """Identical phase blocks are reused without merging source rotations."""
    env, line = make_line(test_context)
    mech = env.mechanics
    mech.add_source('first', xt.mechanics.Harmonic(1e-7, 5., .2), targets='floor')
    mech.add_source('second', xt.mechanics.Harmonic(2e-7, 5., .4), targets='g',
                    component='x')
    mech.add_source('zero', xt.mechanics.Harmonic(0., 9.), targets='g')
    line.mechanics.apply(time_s=.1)
    expected = alignment(line)
    runtime = PreparedMechanics(line.mechanics)
    assert runtime.n_phasors == 1
    runtime.apply(.1)
    runtime.finish()
    np.testing.assert_allclose(alignment(line), expected, atol=3e-17, rtol=0.)

    mech.disable(source=['first', 'second'])
    line.mechanics.apply(time_s=.1)
    expected = alignment(line)
    runtime = PreparedMechanics(line.mechanics)
    assert runtime.n_phasors == 0
    runtime.apply(.1)
    runtime.finish()
    np.testing.assert_array_equal(alignment(line), expected)


def test_large_spectral_source_and_held_record_do_not_prepare_dense_native_rows(monkeypatch):
    from xtrack.mechanics import runtime as runtime_module

    env, line = make_line(xo.ContextCpu())
    mech = env.mechanics
    source = xt.mechanics.RayleighWaveField([.01, 10.], [1e-12, 1e-15], 42, 1000., n_modes=128)
    mech.add_source('ground', source, targets='floor')
    record = mech.compute_time_series(time_s=[0., 1.], interpolation='previous')
    line.mechanics.enable_vibrations(time_series=record, backend='compiled')
    def unexpected(*args, **kwargs):
        pytest.fail('Dense analytic coefficients were prepared despite held record or memory budget')
    monkeypatch.setattr(mech, '_sinusoids', unexpected)
    runtime = PreparedMechanics(line.mechanics)
    assert not runtime.native_sources
    runtime.apply(.2, record)
    runtime.finish()
    monkeypatch.setattr(runtime_module, '_NATIVE_SPECTRAL_BYTES', 0)
    line.mechanics.enable_vibrations(backend='compiled')
    runtime = PreparedMechanics(line.mechanics)
    assert not runtime.native_sources
    runtime.apply(.2)
    runtime.finish()
    actual = alignment(line)
    line.mechanics.apply(time_s=.2)
    np.testing.assert_allclose(actual, alignment(line), atol=3e-17, rtol=2e-14)


def test_runtime_shares_spectral_budget_across_bindings(monkeypatch):
    from xtrack.mechanics import runtime as runtime_module

    env, line = make_line(xo.ContextCpu())
    mech = env.mechanics
    mech.add_source('native', xt.mechanics.Harmonic(1e-8, 2.), targets='floor')
    density = np.repeat(np.eye(6)[None], 2, axis=0) * 1e-18
    diagonal = xt.mechanics.PSD([1., 10.], density, 3, 2., method='modes', n_modes=24)
    density[:, 0, 1] = density[:, 1, 0] = .4e-18
    # A scalar-grid cap would admit the diagonal PSD's six times larger layout.
    assert not runtime_module._native_spectral_fits(diagonal, 1, 24*6*16)
    # Native harmonic and one correlated PSD fit. Another identical size exceeds
    # the aggregate budget, so the second PSD uses chunked host evaluation.
    for i in (1, 2):
        source = xt.mechanics.PSD([1., 10.], density, i, 2., method='modes', n_modes=24)
        mech.add_source(f'correlated{i}', source, targets='floor')
    budget = 16+24*16
    monkeypatch.setattr(runtime_module, '_NATIVE_SPECTRAL_BYTES', budget)
    runtime = PreparedMechanics(line.mechanics)
    assert [item.name for item in runtime.native_sources] == ['native']
    line.mechanics.apply(time_s=.37)
    expected = alignment(line).copy()
    runtime.apply(.37)
    runtime.finish()
    assert runtime._spectral_receivers['correlated1'] is not None
    assert runtime._spectral_receivers['correlated2'] is None
    assert runtime._native_spectral_bytes + runtime._spectral_receiver_bytes == budget
    np.testing.assert_allclose(alignment(line), expected, atol=3e-17, rtol=2e-14)


@for_all_test_contexts
def test_rayleigh_tracking_clock_and_applied_history(test_context):
    env, line = make_line(test_context)
    mech = env.mechanics
    field = xt.mechanics.RayleighWaveField(
        [1., 40.], [1e-14, 2e-15], 42, 300., .7, n_modes=32,
    )
    mech.add_source('rayleigh', field, targets='floor')
    mover = xt.mechanics.LiveValue(2e-8)
    mech.add_source('mover', mover, targets='g', role='control', live=True)
    record = mech.compute_time_series(time_s=[0., 1.])
    line.mechanics.enable_vibrations(
        backend='compiled', time_series=record, time_origin_s=.2,
    )
    particles = line.build_particles()
    recorder = line.mechanics.record_applied_sources(
        sources='mover', max_samples=4, case_scope='line',
    )
    line.track(particles, num_turns=2)
    line.track(particles, num_turns=2)
    applied = recorder.snapshot()
    recorder.stop()
    line.mechanics.freeze_updates()
    assert applied.prescribed_record is record
    np.testing.assert_allclose(applied.time_s, .2+np.arange(4)*particles.t_sim,
                               rtol=0, atol=1e-16)
    selected = line.mechanics.get_table().rows['q']
    history = selected.get_time_series(applied_history=applied)
    # Exact host evaluation at the historical freezes has the same field phase.
    expected = []
    for time in applied.time_s:
        line.mechanics.apply(time_s=time, time_series=record)
        expected.append(line.survey(include_element_frames=True)
                        .get_frame('q', which='elem_start').matrix)
    np.testing.assert_allclose(history.total_matrix, expected, atol=3e-15, rtol=0)


@for_all_test_contexts
def test_secular_rate_two_point_time_series(test_context):
    env = xt.Environment()
    for i in range(2):
        env.new(f'q{i}', xt.Quadrupole, length=.5, k1=.1)
    line = env.new_line(components=['q0', 'q1'])
    line.set_particle_ref('proton', p0c=7e12)
    line.build_tracker(_context=test_context)
    mech = env.mechanics
    for i in range(2):
        line.mechanics.new_girder(f'g{i}', elements=[f'q{i}'])
    t_ref, duration = 3600., 100000.
    rates = np.array([3e-12, -7e-12])
    drift = xt.mechanics.TimeSeries(
        [t_ref, t_ref+duration], np.stack([np.zeros_like(rates), duration*rates]),
    )
    mech.add_source('settlement', drift, targets=['g0', 'g1'], component='y')
    runtime = PreparedMechanics(line.mechanics)
    assert not runtime.native_sources
    record = mech.compute_time_series(time_s=[t_ref, t_ref+duration])

    def shifts():
        return np.array([line[f'q{i}'].shift_y for i in range(2)])

    for t in [t_ref, t_ref+.123, t_ref+12345.67, t_ref+duration]:
        expected = rates*(t-t_ref)
        line.mechanics.apply(time_s=t, time_series=record)
        np.testing.assert_allclose(shifts(), expected, atol=1e-20, rtol=0.)
        runtime.apply(t, record)
        runtime.finish()
        np.testing.assert_allclose(shifts(), expected, atol=1e-20, rtol=0.)
    for t in [t_ref-1., t_ref+duration+1.]:
        with pytest.raises(ValueError, match='outside'):
            line.mechanics.apply(time_s=t)
        with pytest.raises(ValueError, match='outside'):
            runtime.apply(t)
    line.mechanics.enable_vibrations(backend='compiled', time_origin_s=t_ref)
    particles = line.build_particles()
    particles.time_s = 12345.67
    line.track(particles, num_turns=1)
    expected = rates*(line.mechanics.last_applied_time_s-t_ref)
    np.testing.assert_allclose(shifts(), expected, atol=1e-20, rtol=0.)
    particles.time_s = duration+1.
    with pytest.raises(ValueError, match='outside'):
        line.track(particles, num_turns=1)
