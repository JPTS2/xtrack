"""Rayleigh-wave fields: dispersive phase, polarisation and support composition."""

import json

import numpy as np
import pytest
from scipy.special import j0, j1

import xtrack as xt
from xtrack.mechanics.sources import (
    decode_source, encode_source, prepare_spectral_receivers, sinusoid_terms,
)

M = xt.mechanics


@pytest.mark.parametrize('frequency, distance', [(10., 5.), (50., 3.), (100., 3.)])
def test_rayleigh_narrow_band_coherency(frequency, distance):
    field = M.RayleighWaveField(
        [frequency-.01, frequency+.01], [1e-12, 1e-12],
        seed=42, speed_m_s=300., ellipticity=.7, n_modes=16384,
    )
    f, c = sinusoid_terms(field, [[0., 0., 0.], [distance, 0., 0.],
                                 [0., 0., distance], [0., 10., 0.]])
    power = np.abs(c[:, 0, 1])**2
    assert power.sum()/2 == pytest.approx(.02*1e-12, rel=1e-12, abs=0.)
    kr = 2*np.pi*f*distance/300.
    tol = 5/np.sqrt(len(f))
    for index in (1, 2):
        gamma = np.mean(c[:, 0, 1]*c[:, index, 1].conj()/power)
        assert gamma == pytest.approx(j0(kr).mean(), abs=tol)
        horizontal = 0 if index == 1 else 2
        mixed = np.mean(c[:, 0, 1]*c[:, index, horizontal].conj()/power)
        assert mixed == pytest.approx(.7*j1(kr).mean(), abs=.7*tol)
        print(f'f={frequency:g}, r={distance:g}, n={len(f)}, gamma={gamma}, YH={mixed}')
    np.testing.assert_array_equal(c[:, 0, :], c[:, 3, :])


def test_rayleigh_dispersive_power_and_polarisation():
    knots = [1., 10., 100.]
    density = [1e-12, 1e-13, 1e-14]
    speed = [500., 300., 200.]
    ellipticity = [.8, -.3, .5]
    field = M.RayleighWaveField(knots, density, seed=543, speed_m_s=speed,
                               ellipticity=ellipticity, interpolation='loglog', n_modes=32768)
    restored = decode_source(json.loads(json.dumps(encode_source(field))))
    np.testing.assert_array_equal(restored._wavevectors, field._wavevectors)
    np.testing.assert_array_equal(restored._coefficients, field._coefficients)
    distance = 8.
    f, c = sinusoid_terms(field, [[0., 0., 0.], [distance, 0., 0.], [-distance, 0., 0.]])
    e = np.interp(f, knots, ellipticity)
    k = 2*np.pi*f/np.interp(f, knots, speed)
    # Same sampled f and total power as a scalar PSD mode realization.
    scalar = M.PSD(knots, density, seed=543, correlation_length_m=1.,
                   interpolation='loglog', method='modes', n_modes=field.n_modes)
    np.testing.assert_array_equal(f, scalar._continuous._frequencies)
    np.testing.assert_allclose(np.linalg.norm(field._wavevectors, axis=1), k, rtol=1e-14)
    d = -field._wavevectors/k[:, None]
    radial = np.sum(c[:, 0, :]*d, axis=1)/c[:, 0, 1]
    np.testing.assert_allclose(radial, 1j*e, atol=1e-15)
    ratio = c[:, 0, :]/c[:, 0, 1, None]
    np.testing.assert_allclose(np.abs(ratio[:, 0])**2+np.abs(ratio[:, 2])**2,
                               e**2, atol=1e-15)
    # S(f) = 1e-12/f, hence equal expected power per decade.
    a2 = np.abs(c[:, 0, 1])**2
    assert a2.sum()/2 == pytest.approx(1e-12*np.log(100.), rel=1e-14, abs=0.)
    for low, high in zip(knots[:-1], knots[1:]):
        select = (f >= low) & (f < high)
        n = select.sum()
        assert abs(n-field.n_modes/2) <= 5*np.sqrt(field.n_modes/4)
        expected = j0(k[select]*distance).mean()
        gamma = np.mean(c[select, 0, 1]*c[select, 1, 1].conj()/a2[select])
        assert gamma == pytest.approx(expected, abs=5/np.sqrt(n))
        # Conditional angular variance bounded by e^2 for mixed spectra
        # and e^4 for horizontal powers; actual band count controls errors.
        e_band = e[select]
        mixed_tol = 5*np.linalg.norm(e_band)/n
        power_tol = 5*np.linalg.norm(e_band**2)/n
        for axis in (0, 2):
            assert np.mean(ratio[select, axis]) == pytest.approx(0., abs=mixed_tol)
            assert np.mean(np.abs(ratio[select, axis])**2) == pytest.approx(
                np.mean(e_band**2)/2, abs=power_tol,
            )
        mixed_expected = np.mean(e_band*j1(k[select]*distance))
        for index, sign in ((1, 1), (2, -1)):
            mixed = np.mean(c[select, 0, 1]*c[select, index, 0].conj()/a2[select])
            assert mixed == pytest.approx(sign*mixed_expected, abs=mixed_tol)
        print(f'band={low:g}-{high:g}, n={n}, gamma={gamma}, expected={expected:g}, '
              f'X/Y={np.mean(np.abs(ratio[select, 0])**2):g}, '
              f'Z/Y={np.mean(np.abs(ratio[select, 2])**2):g}, '
              f'expected_each={np.mean(e_band**2)/2:g}')


@pytest.mark.parametrize('ellipticity', [0., .7, -.7])
def test_rayleigh_single_direction_time_and_replay(monkeypatch, ellipticity):
    monkeypatch.setattr(M.RayleighWaveField, '_sample_directions', staticmethod(
        lambda rng, n_modes: np.tile([1., 0., 0.], (n_modes, 1)),
    ))
    field = M.RayleighWaveField([2., 7.], [1e-12, 2e-12], seed=9, speed_m_s=200.,
                               ellipticity=ellipticity, n_modes=32)
    positions = np.array([[0., 0., 0.], [6., 0., 0.], [5., 4., 2.]])
    f, c = sinusoid_terms(field, positions)
    np.testing.assert_allclose(c[:, :, 0], 1j*ellipticity*c[:, :, 1], atol=1e-21)
    np.testing.assert_allclose(c[:, 1, 1]/c[:, 0, 1],
                               np.exp(-2j*np.pi*f*6/200.), atol=1e-15)
    assert not np.any(c[:, :, 2])
    times = np.array([0., .013, .59, 4.])
    actual = field.evaluate(times, positions)
    expected = np.einsum('tf,frc->trc', np.exp(2j*np.pi*times[:, None]*f), c).imag
    np.testing.assert_allclose(actual, expected, atol=1e-20)
    prepared = prepare_spectral_receivers(field, positions)
    np.testing.assert_allclose(actual, prepared.evaluate(times, positions),
                               rtol=0, atol=1e-20)
    restored = decode_source(json.loads(json.dumps(encode_source(field))))
    np.testing.assert_array_equal(actual, restored.evaluate(times, positions))
    np.testing.assert_allclose(actual[:, [2, 0]], field.evaluate(times, positions[[2, 0]]),
                               atol=1e-20)
    np.testing.assert_allclose(actual[2:], field.evaluate(times[2:], positions), atol=1e-20)


@pytest.mark.parametrize('changes', [
    dict(speed_m_s=0.), dict(speed_m_s=[300., -1.]), dict(speed_m_s=[300.]),
    dict(speed_m_s=complex(300.)), dict(ellipticity=[1., np.nan]),
    dict(ellipticity=1j), dict(ellipticity=[1.]), dict(n_modes=15),
    dict(seed=-1), dict(density=[0., 0.]), dict(density=[1., -1.]),
    dict(density=np.zeros((2, 6, 6))), dict(frequency_hz=[2., 1.]),
])
def test_rayleigh_invalid_parameters(changes):
    parameters = dict(frequency_hz=[1., 2.], density=[1e-12, 1e-12],
                      seed=1, speed_m_s=300., n_modes=16)
    with pytest.raises(ValueError):
        M.RayleighWaveField(**{**parameters, **changes})


def test_rayleigh_support_response_composition_and_record():
    env = xt.Environment()
    mech = env.mechanics
    targets = ['left', 'right']
    for i, name in enumerate(targets):
        mech.new_girder(name, at=xt.Frame.from_survey_angles(Z=5.*i),
                        supports=dict(x=[0.], y=[-.5], s=[0.], contact_width=.02))
    field = M.RayleighWaveField([1., 20.], [1e-12, 1e-13], 42, 300., .7, n_modes=64)
    times = np.arange(257)/128.
    base, _ = mech.compute_support_motion(field, targets=targets, time_s=times)
    mech.add_source('ground', field, targets=targets)
    copy = xt.Environment().mechanics
    copy.from_dict(json.loads(json.dumps(mech.to_dict())))
    np.testing.assert_array_equal(copy.sources['ground'].source._coefficients,
                                  field._coefficients)
    record = mech.compute_time_series(time_s=times)
    np.testing.assert_allclose(record.values['ground'], base.values, atol=1e-19)
    off_grid = .123
    binding = mech.sources['ground']
    expected = mech.compute_support_motion(field, targets=targets, time_s=[off_grid, .2])[0]
    np.testing.assert_allclose(record._sample(binding, off_grid), expected.values[0], atol=1e-19)
    quiet = mech.get_body_poses(time_s=off_grid, disabled_sources='ground')
    for name in targets:
        np.testing.assert_array_equal(quiet[name].matrix, mech[name].nominal_frame.matrix)
    response = base.through(M.BaseExcitedOscillator(30., .05))
    mech.remove_source('ground')
    mech.add_source('response', response, targets=targets)
    local = []
    for name, seed in zip(targets, [43, 44]):
        source = M.PSD([1., 20.], [1e-13, 1e-13], seed, 1., method='modes', n_modes=32)
        mech.add_source(name+'_local', source, targets=name, component='y')
        local.append(source.evaluate([times[0]], [mech[name].nominal_frame.XYZ])[0, 0])
    poses = mech.get_body_poses(time_s=times[0])
    for i, name in enumerate(targets):
        # Pure translations add in nominal coordinates; local sources introduce no rotation.
        np.testing.assert_allclose(poses[name].XYZ-mech[name].nominal_frame.XYZ,
                                   response.values[0, i, :3]+[0., local[i], 0.],
                                   atol=1e-15)
    copied = xt.Environment().mechanics
    copied.from_dict(json.loads(json.dumps(mech.to_dict())))
    np.testing.assert_allclose(copied.get_body_poses(time_s=0.)['left'].XYZ, poses['left'].XYZ)


def test_prepared_rayleigh_field_preserves_arbitrary_support_response():
    from dataclasses import replace

    env = xt.Environment()
    manager = env.mechanics
    layouts = [
        dict(x=[0.], y=[-.5], s=[0.], contact_width=.1),
        dict(x=[-.4, .4], y=[-.5, -.6], s=[-.3, .6], contact_width=[.1, .2]),
        dict(x=[-.4, .3, .1], y=[-.3, -.5, -.4], s=[-.2, -.4, .7],
             contact_width=.1),
    ]
    names = []
    for i in range(90):
        name = f'g{i}'
        names.append(name)
        manager.new_girder(name, at=xt.Frame.from_survey_angles(
            X=50.*np.sin(i), Z=50.*np.cos(i), theta=.1*i), supports=layouts[i % 3])
    source = M.RayleighWaveField([.01, .1, .4, 20.], [1e-10, 1e-11, 1e-13, 1e-17],
                                 42, 1000., .7, n_modes=2048)
    fast = replace(source, spatial_tolerance_m=1e-13)
    plan = manager._world_plan(tuple(names))
    positions = plan.receivers
    times = np.array([.153, .1533, 86399.])
    expected = source.evaluate(times, positions)
    actual = fast.evaluate(times, positions)
    prepared = fast._spatial_plan
    assert prepared.bands
    assert sum(len(band.modes) for band in prepared.bands) + len(prepared.direct_modes) == source.n_modes
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0.)
    expected_response = plan.apply(expected)
    actual_response = plan.apply(actual)
    # The field error is amplified by the support fit, whose rows have
    # different physical units. Derive the bound for each body/coordinate.
    amplification = np.array([np.abs(op.matrix).sum(axis=(1, 2)) for op in plan.operators])
    assert np.all(np.abs(actual_response-expected_response) <= 1e-13*amplification)
    fast.evaluate(times[:1], positions)
    assert fast._spatial_plan is prepared
    fallback = replace(fast, spatial_cache_bytes=0)
    np.testing.assert_allclose(fallback.evaluate(times, positions), expected, atol=1e-18, rtol=0.)
    assert not fallback._spatial_plan.bands
    assert fallback._spatial_plan.direct_basis is None


def test_exact_record_knots_reuse_samples_and_immutable_nominal_frames(monkeypatch):
    # Keep the environment alive: the manager owns a weak reference to it.
    env = xt.Environment()
    manager = env.mechanics
    manager.new_girder('g', at=xt.Frame(), supports=dict(x=[0.], y=[-.5], s=[0.], contact_width=.1))
    source = M.RayleighWaveField([.01, 1.], [1e-12, 1e-13], 123, 1000., n_modes=32)
    manager.add_source('ground', source, targets='g')
    first = manager.compute_time_series(time_s=[0., .1])
    second = manager.compute_time_series(time_s=[.1, .2])
    assert first.body_frames is second.body_frames
    def unexpected(*args, **kwargs):
        pytest.fail('Exact provider was reevaluated at a recorded knot')
    monkeypatch.setattr(M.RayleighWaveField, 'evaluate', unexpected)
    np.testing.assert_array_equal(first._sample(manager.sources['ground'], .1),
                                  first.values['ground'][-1])


def test_large_epoch_mode_phase_retains_clock_residual():
    from fractions import Fraction
    from xtrack.mechanics.sources import _mode_angles

    frequency = 137.123456789
    high, low = 86400., 2e-12
    cycles = Fraction.from_float(frequency) * (Fraction.from_float(high) + Fraction.from_float(low))
    expected = 2*np.pi*float(cycles-round(cycles))
    actual = _mode_angles([frequency], [high], time_s_error=low)[0, 0]
    assert actual == pytest.approx(expected, abs=2e-15, rel=0.)
