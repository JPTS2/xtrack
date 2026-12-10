"""Contracts for shared temporal inputs, spatial propagation and source edits."""
import json

import numpy as np
import pytest
import xtrack as xt

from xtrack.mechanics.sources import (decode_source, encode_source,
                                      prepare_source_replay, _interpolate_density)


def test_component_only_selects_scalar_body_coordinates():
    """World fields and rigid sources cannot silently ignore a component."""
    env = xt.Environment()
    mech = env.mechanics
    mech.new_girder('g', at=xt.Frame())
    harmonic = xt.mechanics.Harmonic(1e-6, 5.)
    world = xt.mechanics.VectorGroundMotion((None, harmonic, None))
    rigid = xt.mechanics.TimeSeries([0., 1.], {'roll': [0., 1e-6]})
    for source in (world, rigid):
        with pytest.raises(ValueError, match='only for scalar'):
            mech.add_source('invalid', source, targets='g', component='y')
    assert not mech.sources
    assert mech.add_source('motion', harmonic, targets='g').component == 'y'
    assert mech.replace_source('motion', world).component is None
    assert mech.get_source_table()['component', 'motion'] == 'XYZ'
    assert mech.replace_source('motion', rigid).component is None
    assert mech.replace_source('motion', harmonic).component == 'y'
    mech.replace_source('motion', world)
    copied = env.copy(with_progress=False)
    assert copied.mechanics.sources['motion'].component is None


def test_native_dispatch_only_recognises_builtin_psd():
    """A custom provider is not silently replaced by a built-in PSD evaluator."""
    from xtrack.mechanics.sources import sinusoid_terms, prepare_spectral_receivers

    class CustomPSD(xt.mechanics.PSD):
        def evaluate(self, time_s, positions_m):
            return np.zeros((len(time_s), len(positions_m)))

    source = CustomPSD([1., 2.], [1e-12, 1e-12], seed=3,
                       correlation_length_m=10., method='modes', n_modes=16)
    positions = np.zeros((1, 3))
    assert sinusoid_terms(source, positions) is None
    assert prepare_spectral_receivers(source, positions) is None


def test_spectrum_and_single_harmonic_are_exact_at_off_grid_times():
    times = np.array([0., .031, .237])
    positions = np.zeros((2, 3))
    harmonic = xt.mechanics.Harmonic(1e-6, 5., .2)
    spectrum = xt.mechanics.Spectrum([5., 12.], [1e-6, 2e-7], [.2, .3])
    expected = harmonic.evaluate(times, positions) + 2e-7*np.sin(2*np.pi*12*times[:, None]+.3)
    np.testing.assert_allclose(spectrum.evaluate(times, positions), expected, atol=1e-21)
    for source in (harmonic, spectrum):
        restored = decode_source(json.loads(json.dumps(encode_source(source))))
        np.testing.assert_array_equal(restored.evaluate(times, positions), source.evaluate(times, positions))


@pytest.mark.parametrize('interpolation', ['linear', 'previous'])
def test_named_joint_time_series_preserves_coordinate_channels(interpolation):
    source = xt.mechanics.TimeSeries([0., 2.], {'x': [0., 2e-6], 'roll': [0., 3e-6]},
                                    interpolation=interpolation)
    expected = np.zeros((1, 1, 6))
    if interpolation == 'linear':
        expected[0, 0, [0, 5]] = [1e-6, 1.5e-6]
    np.testing.assert_array_equal(source.evaluate([1.], np.zeros((1, 3))), expected)
    with pytest.raises(ValueError, match='outside'):
        source.evaluate([3.], np.zeros((1, 3)))


def test_loglog_psd_interpolation_and_mode_normalization():
    frequencies = np.geomspace(1., 10., 10001)
    density = _interpolate_density(frequencies, np.array([1., 10.]), np.array([1., .01]), 'loglog')
    np.testing.assert_allclose(density, frequencies**-2, rtol=1e-14)
    source = xt.mechanics.PSD([1., 10.], [1., .01], 25, 8., interpolation='loglog', method='modes')
    assert source._continuous._amplitude**2 * source.n_modes / 2 == pytest.approx(.9)


@pytest.mark.parametrize('interpolation', ['linear', 'loglog'])
def test_joint_psd_preserves_complex_coherence_and_roundtrip(interpolation):
    f = [1., 10., 20.]
    matrix = np.zeros((3, 6, 6), complex)
    matrix[:, 0, 0] = [1e-18, 1e-19, 1e-20]
    matrix[:, 1, 1] = matrix[:, 0, 0] * .25
    matrix[:, 1, 0] = .5j*matrix[:, 0, 0]
    matrix[:, 0, 1] = matrix[:, 1, 0].conj()
    source = xt.mechanics.PSD(f, matrix, 956, interpolation=interpolation)
    times = np.arange(1024)/64
    positions = np.zeros((2, 3))
    values = source.evaluate(times, positions)
    spectrum = np.fft.rfft(values, axis=0)
    np.testing.assert_allclose(spectrum[..., 1], .5j*spectrum[..., 0], atol=1e-19)
    assert not np.any(values[..., 2:])
    restored = decode_source(json.loads(json.dumps(encode_source(source))))
    np.testing.assert_array_equal(restored.evaluate(times, positions), values)
    invalid = matrix.copy()
    invalid[:, 1, 0] *= 2
    invalid[:, 0, 1] = invalid[:, 1, 0].conj()
    with pytest.raises(ValueError, match='positive semidefinite'):
        xt.mechanics.PSD(f, invalid, 956)


def test_propagation_helpers_share_exact_delayed_waveform():
    waveform = xt.mechanics.Spectrum([2., 3.], [1e-6, 2e-6], [.1, .2])
    times = np.array([0., .17, .3])
    positions = np.array([[0., 0., 0.], [0., 0., 3.]])
    plane = xt.mechanics.PlaneWave(source=waveform, direction=(0., 0., 1.), speed_m_s=10.)
    point = xt.mechanics.PointSource(source=waveform, position_m=(0., 0., 0.),
                                    attenuation_length_m=2., speed_m_s=10.)
    delayed = waveform.evaluate(times-.3, positions[:1])[:, 0]
    np.testing.assert_allclose(plane.evaluate(times, positions)[:, 1, 1], delayed)
    np.testing.assert_allclose(point.evaluate(times, positions)[:, 1, 1], delayed*np.exp(-1.5))
    source = xt.mechanics.PSD([1., 10.], [1e-18, 1e-20], 1)
    wave = xt.mechanics.PlaneWave(source=source, direction=(0., 0., 1.), speed_m_s=10.)
    replay = prepare_source_replay(wave, np.arange(128)/64, positions)
    assert replay.evaluate(times, positions).shape == (3, 2, 3)


def test_psd_region_is_a_gain_not_new_random_realization():
    times = np.arange(128)/64
    positions = np.array([[0., 0., 0.], [0., 0., 3.]])
    for method in ('fft', 'modes'):
        base = xt.mechanics.PSD([1., 10.], [1e-18, 1e-20], 1, 8., method=method)
        region = xt.mechanics.PSD([1., 10.], [1e-18, 1e-20], 1, 8., method=method,
                                  region_center_m=(0., 0., 0.), region_width_m=3.)
        np.testing.assert_allclose(region.evaluate(times, positions),
                                   base.evaluate(times, positions)*[1., np.exp(-.5)], rtol=1e-13)


def test_replace_and_remove_sources_preserve_frozen_pose_and_invalidate_record():
    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=1.)
    line = env.new_line(name='line', components=['q'])
    line.mechanics.new_girder('g', elements=['q'])
    mech = env.mechanics
    tone = xt.mechanics.Harmonic(2e-6, 0., np.pi/2)
    mech.add_source('tone', tone, targets='g')
    record = mech.compute_time_series(time_s=[0., 1.])
    mech.apply(time_s=0., time_series=record)
    assert line['q'].shift_y == pytest.approx(2e-6)
    with pytest.raises(ValueError):
        mech.replace_source('tone', tone, targets='missing')
    assert mech.sources['tone'].source is tone
    mech.replace_source('tone', xt.mechanics.Harmonic(3e-6, 0., np.pi/2))
    assert line['q'].shift_y == pytest.approx(2e-6)
    with pytest.raises(ValueError):
        mech.apply(time_s=0., time_series=record)
    mech.apply(time_s=0.)
    assert line['q'].shift_y == pytest.approx(3e-6)
    mech.remove_source('tone')
    assert line['q'].shift_y == pytest.approx(3e-6)
    mech.apply(time_s=0.)
    assert line['q'].shift_y == 0.


def test_prepared_spectrum_phase_preserves_large_time_and_local_residual():
    """Analytic evaluation retains the fractional cycles at a distant epoch."""
    from xtrack.mechanics.runtime import PreparedMechanics
    from fractions import Fraction

    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=1.)
    line = env.new_line(name='line', components=['q'])
    line.build_tracker()
    line.mechanics.new_girder('g', elements=['q'])
    frequency = 1000.1234567
    amplitude = 1e-6
    time = 86400.123456
    residual = 2e-12
    source = xt.mechanics.Spectrum([frequency], [amplitude])
    env.mechanics.add_source('spectrum', source, targets='g')
    cycles = Fraction.from_float(frequency)*Fraction.from_float(time)
    phase = 2*np.pi*float(cycles % 1)
    assert source.evaluate([time], np.zeros((1, 3)))[0, 0] == pytest.approx(
        amplitude*np.sin(phase), rel=1e-12, abs=1e-20)
    runtime = PreparedMechanics(line.mechanics)
    runtime.apply(time, time_s_error=residual)
    expected = amplitude*np.sin(phase + 2*np.pi*frequency*residual)
    assert line['q'].shift_y == pytest.approx(expected, rel=1e-12, abs=1e-20)
    runtime.finish()


def test_native_compensated_clock_can_switch_between_mechanics_and_plain_tracking():
    """Retain the native clock residual across schedulers."""
    from xtrack.composer.positions import CompensatedFloat

    line = xt.Line(elements={'q': xt.Quadrupole(length=1.23456789)})
    line.set_particle_ref('proton', p0c=7e12)
    line.build_tracker()
    line.mechanics.new_girder('g', elements=['q'])
    line.env.mechanics.add_source('tone', xt.mechanics.Harmonic(1e-9, 5.), targets='g')
    p = line.build_particles()
    p.time_s = 86400.
    p.time_s_error = 1e-12
    expected = CompensatedFloat(p.time_s, p.time_s_error)
    line.mechanics.enable_vibrations()
    line.track(p, num_turns=3)
    for _ in range(3):
        expected += float(p.t_sim)
    assert p.time_s == expected.hi
    assert p.time_s_error == pytest.approx(expected.lo, abs=1e-24)
    line.mechanics.freeze_updates()
    line.track(p, num_turns=4)
    for _ in range(4):
        expected += float(p.t_sim)
    assert p.time_s == expected.hi
    assert p.time_s_error == pytest.approx(expected.lo, abs=1e-24)


def test_diagonal_joint_psd_continuous_modes_keep_receiver_identity():
    """Independent coordinates can use distinct spatial scales without a dense receiver matrix."""
    from xtrack.mechanics.sources import prepare_spectral_receivers

    density = np.zeros((3, 6, 6))
    density[:, 0, 0] = [1e-18, 1e-19, 1e-20]
    density[:, 1, 1] = [2e-18, 2e-19, 2e-20]
    source = xt.mechanics.PSD([1., 5., 10.], density, 956, [2., 8., 1., 1., 1., 1.],
                               method='modes', n_modes=128)
    times = np.array([0., .13, .47])
    positions = np.array([[0., 0., 0.], [0., 0., 2.], [0., 0., 8.]])
    full = source.evaluate(times, positions)
    np.testing.assert_allclose(source.evaluate(times, positions[[2, 0]]), full[:, [2, 0]],
                               rtol=1e-13, atol=1e-22)
    assert not np.any(full[..., 2:])
    provider = prepare_spectral_receivers(source, positions)
    np.testing.assert_allclose(provider.evaluate(times, positions), full, rtol=1e-13, atol=1e-22)


def test_joint_csd_continuous_modes_share_coherent_coordinates_and_receivers():
    """A rank-one joint spectrum preserves phase without a dense receiver matrix."""
    from xtrack.mechanics.sources import prepare_spectral_receivers

    frequencies = [1., 10.]
    density = np.zeros((2, 6, 6), complex)
    density[:, 0, 0] = 1e-18
    density[:, 1, 1] = .25e-18
    density[:, 1, 0] = .5j*1e-18
    density[:, 0, 1] = density[:, 1, 0].conj()
    field = xt.mechanics.PSD(frequencies, density, 956, 8., method='modes', n_modes=4096)
    coeff = field._continuous.coefficients
    np.testing.assert_allclose(coeff[:, 1], .5j*coeff[:, 0], atol=1e-22, rtol=1e-12)
    assert .5*np.sum(np.abs(coeff[:, 0])**2) == pytest.approx(9e-18, rel=.06)
    times = np.array([0., .13, .47])
    positions = np.array([[0., 0., 0.], [0., 0., 2.], [0., 0., 8.]])
    full = field.evaluate(times, positions)
    np.testing.assert_allclose(field.evaluate(times, positions[[2, 0]]), full[:, [2, 0]],
                               atol=1e-22, rtol=1e-12)
    prepared = prepare_spectral_receivers(field, positions)
    np.testing.assert_allclose(prepared.evaluate(times, positions), full, atol=1e-22, rtol=1e-12)


def test_joint_csd_modes_integrate_full_rank_cross_spectrum():
    """Frequency-dependent complex cross power retains its integrated scale."""
    frequency = np.array([1., 5., 10.])
    density = np.zeros((3, 6, 6), complex)
    density[:, 0, 0] = [1e-18, 2e-18, 3e-18]
    density[:, 1, 1] = [4e-18, 3e-18, 2e-18]
    cross = .4*np.sqrt(density[:, 0, 0].real*density[:, 1, 1].real)
    density[:, 0, 1] = cross*np.exp(1j*np.array([.2, .5, 1.]))
    density[:, 1, 0] = density[:, 0, 1].conj()
    field = xt.mechanics.PSD(frequency, density, 956, 8., method='modes', n_modes=8192)
    coefficients = field._continuous.coefficients[:, :2]
    actual = .5*coefficients.T @ coefficients.conj()
    expected = np.trapezoid(density[:, :2, :2], frequency, axis=0)
    scales = np.sqrt(np.diag(expected).real)
    np.testing.assert_allclose(actual/(scales[:, None]*scales),
                               expected/(scales[:, None]*scales), atol=.035, rtol=0.)


def test_sinusoid_terms_reproduce_each_finite_source():
    """Native coefficients are the very lines each source's evaluate sums."""
    from xtrack.mechanics.sources import sinusoid_terms

    def modes(seed, **kwargs):
        return xt.mechanics.PSD([0., 1., 20., 30.], [0., 1e-18, 1e-18, 0.], seed=seed,
                                correlation_length_m=30., method='modes', n_modes=32, **kwargs)
    coherent = np.zeros((3, 6, 6), complex)
    coherent[:, 0, 0], coherent[:, 1, 1] = 1e-18, .25e-18
    coherent[:, 1, 0], coherent[:, 0, 1] = .5j*1e-18, -.5j*1e-18
    sources = [
        xt.mechanics.Harmonic(1e-9, 3.3, .4),
        xt.mechanics.Spectrum([1., 7.], [1e-9, 2e-9], [.1, -.3]),
        modes(1),
        modes(2, region_center_m=(3., 0., 1.), region_width_m=20.),
        xt.mechanics.VectorGroundMotion((modes(4), modes(5), None),
                                        mixing=[[1, .2, 0], [0, 1, 0], [.3, 0, 1]]),
        xt.mechanics.PSD([1., 5., 10.], coherent, 956, 8., method='modes', n_modes=32),
    ]
    positions = np.random.default_rng(3).normal(0., 50., (7, 3))
    times = np.array([0., .013, .57, 3.1])
    for source in sources:
        frequencies, coefficients = sinusoid_terms(source, positions)
        phasors = np.exp(2j*np.pi*np.outer(times, frequencies))
        actual = np.einsum('tm,mr...->tr...', phasors, coefficients).imag
        expected = source.evaluate(times, positions)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13*np.max(np.abs(expected)))
    fft = xt.mechanics.PSD([0., 1., 2.], [0., 1e-18, 0.], seed=1)
    assert sinusoid_terms(fft, positions) is None
