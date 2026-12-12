"""Finite-band, ring-periodic ATL displacement and exact native anchoring."""

import json

import numpy as np
import pytest
from scipy.special import sici
from xobjects.test_helpers import for_all_test_contexts

import xtrack as xt
from xtrack.mechanics.runtime import PreparedMechanics
from xtrack.mechanics.sources import decode_source, encode_source

M = xt.mechanics


def atl(**changes):
    parameters = dict(coefficient_m_s=1e-18, s_m=[0., 10., 100.],
                      circumference_m=100e3, time_ref_s=3600.,
                      duration_s=1e6, min_period_s=100., min_wavelength_m=1.,
                      seed=46, n_modes=32768)
    return M.ATLGroundMotion(**{**parameters, **changes})


def test_atl_variance_grid():
    source = atl()
    w = 2*np.pi*source._frequencies[:-1]
    k = source._wavevectors
    amplitude_squared = np.abs(source._coefficients)**2
    C = source.circumference_m
    A = source.coefficient_m_s
    wmin = 2*np.pi/source.duration_s
    wmax = 2*np.pi/source.min_period_s
    all_k = 2*np.pi*np.arange(1, int(C/source.min_wavelength_m)+1)/C
    for T in (100., 1000., 10000., 100000.):
        def primitive(omega):
            return T*sici(omega*T)[0]-2*np.sin(omega*T/2)**2/omega
        for L in (1., 10., 100., 1000., 10000., 50000.):
            expected = (8*A/(np.pi*C)*(primitive(wmax)-primitive(wmin))
                        * np.sum(2*np.sin(all_k*L/2)**2/all_k**2))
            # Phase-average the squared double difference of the *actual*
            # mode coefficients. Random-mode contributions are independent.
            _, c = source._terms([0., L])
            terms = np.abs((c[:-1, 1]-c[:-1, 0])
                           * np.expm1(1j*w*T))**2/2
            np.testing.assert_allclose(
                terms, 8*amplitude_squared*np.sin(w*T/2)**2*np.sin(k*L/2)**2,
                rtol=2e-8, atol=1e-30,
            )
            sampled = terms.sum()
            stderr = np.sqrt(len(terms)*np.var(terms, ddof=1))
            assert abs(sampled-expected) <= 5*stderr
            print(f'T={T:g}, L={L:g}, sample/exact={sampled/expected:.4f}, '
                  f'exact/ATL={expected/(A*T*L):.5f}, relSE={stderr/expected:.4f}')
            if T == 1000. and L == 100.:
                assert expected/(A*T*L) == pytest.approx(1., abs=.02)


def test_atl_double_increment_from_displacement_samples():
    C, A, T, L = 1e4, 1e-18, 1000., 100.
    t_ref, duration, shortest = 3600., 1e5, 100.
    all_k = 2*np.pi*np.arange(1, int(C/10.)+1)/C
    wmin, wmax = 2*np.pi/duration, 2*np.pi/shortest

    def primitive(w):
        return T*sici(w*T)[0]-2*np.sin(w*T/2)**2/w

    expected = (8*A/(np.pi*C)*(primitive(wmax)-primitive(wmin))
                * np.sum(2*np.sin(all_k*L/2)**2/all_k**2))
    increments = []
    for seed in range(512):
        source = atl(s_m=[0., L], circumference_m=C, min_wavelength_m=10.,
                     duration_s=duration, seed=seed, n_modes=512)
        # Nonzero starting lag: subtracting the initial field must not
        # affect double-increment variance.
        y = source.evaluate([t_ref+2000., t_ref+2000.+T], np.zeros((2, 3)))
        increments.append((y[1, 1]-y[1, 0])-(y[0, 1]-y[0, 0]))
    squared = np.asarray(increments)**2
    stderr = squared.std(ddof=1)/np.sqrt(len(squared))
    assert abs(squared.mean()-expected) <= 5*stderr
    print(f'double increments: sample/exact={squared.mean()/expected:.4f}, '
          f'relSE={stderr/expected:.4f}')


def test_atl_anchor_periodic_order_scale_and_serialization():
    s = [0., 100., 100100., 0.]
    source = atl(s_m=s, n_modes=128, time_ref_s=1e9)
    positions = np.zeros((4, 3))
    f, c = source._terms(s)
    spatial_indices = source._wavevectors*source.circumference_m/(2*np.pi)
    assert np.all(spatial_indices != 0)
    np.testing.assert_allclose(spatial_indices, np.rint(spatial_indices), rtol=1e-14)
    assert f[-1] == 0.
    np.testing.assert_allclose(c[-1], -1j*c[:-1].imag.sum(axis=0), atol=0.)
    times = source.time_ref_s + np.array([0., 1000., 12345.])
    actual = source.evaluate(times, positions)
    tol = 10*len(f)*np.finfo(float).eps*np.max(np.abs(c))
    np.testing.assert_allclose(actual[0], 0., atol=tol)
    np.testing.assert_array_equal(actual[:, 0], actual[:, 3])
    np.testing.assert_array_equal(actual[:, 1], actual[:, 2])
    scaled = atl(s_m=s, n_modes=128, time_ref_s=1e9, coefficient_m_s=4e-18)
    np.testing.assert_allclose(scaled.evaluate(times, positions), 2*actual, atol=tol)
    zero = atl(s_m=s, n_modes=128, time_ref_s=1e9, coefficient_m_s=0.)
    assert not np.any(zero.evaluate(times, positions))
    restored = decode_source(json.loads(json.dumps(encode_source(source))))
    np.testing.assert_array_equal(restored.evaluate(times, positions), actual)
    for t in (source.time_ref_s-1., source.time_ref_s+source.duration_s+1.):
        with pytest.raises(ValueError, match='outside'):
            source.evaluate([t], positions)


def test_grouped_atl_matches_every_original_mode(monkeypatch):
    from xtrack.mechanics import sources
    s = [0., 1., 9.5, 40., 101., 1e5 + 1.]
    source = atl(s_m=s, n_modes=8192, min_wavelength_m=100.)
    times = source.time_ref_s + np.array([0., 1e-3, 321., 123456.])
    f, coefficients = source._terms(s)
    expected = (np.exp(2j*np.pi*(times[:, None]-source.time_ref_s)*f) @ coefficients).imag
    actual = source.evaluate(times, np.zeros((len(s), 3)))
    np.testing.assert_allclose(actual, expected, atol=1e-18, rtol=0.)
    assert np.all(actual[0] == 0.)
    assert len(source._spatial_harmonics) < source.n_modes
    assert source._spatial_basis is not None
    monkeypatch.setattr(sources, '_ATL_BASIS_CACHE_BYTES', 0)
    uncached = atl(s_m=s, n_modes=8192, min_wavelength_m=100.)
    np.testing.assert_allclose(uncached.evaluate(times, np.zeros((len(s), 3))),
                               actual, atol=1e-18, rtol=0.)
    assert uncached._spatial_basis is None


@pytest.mark.parametrize('changes', [
    dict(coefficient_m_s=-1.), dict(circumference_m=0.), dict(duration_s=100.),
    dict(min_period_s=0.), dict(min_wavelength_m=200e3), dict(s_m=[]),
    dict(s_m=[1j]), dict(seed=-1), dict(n_modes=15), dict(cadence='bad'),
])
def test_atl_invalid(changes):
    with pytest.raises(ValueError):
        atl(**changes)


@for_all_test_contexts
def test_atl_native_replay_and_shot_hold(test_context):
    env = xt.Environment()
    for i in range(2):
        env.new(f'q{i}', xt.Quadrupole, length=.5, k1=.1)
    line = env.new_line(components=['q0', 'q1'])
    line.set_particle_ref('proton', p0c=7e12)
    line.build_tracker(_context=test_context)
    mech = env.mechanics
    for i in range(2):
        line.mechanics.new_girder(f'g{i}', elements=[f'q{i}'])
    source = atl(s_m=[100., 10.], n_modes=128)
    with pytest.raises(ValueError, match='count'):
        mech.add_source('bad', source, targets='g0')
    mech.add_source('atl', source, targets=['g1', 'g0'])
    with pytest.raises(ValueError, match='Shot-held'):
        line.mechanics.enable_vibrations(backend='compiled')
    t_ref = source.time_ref_s
    runtime = PreparedMechanics(line.mechanics)
    assert [item.name for item in runtime.native_sources] == ['atl']
    assert runtime.n_phasors == source.n_modes+1
    f, delay, coefficients = mech._sinusoids(mech.sources['atl'], np.array([1]))
    assert delay[0] == t_ref
    assert f[-1] == 0.
    np.testing.assert_allclose(coefficients[:, 0, 1], source._terms([10.])[1][:, 0])
    record = mech.compute_time_series(time_s=[t_ref, t_ref+10000.])
    def shifts():
        return np.array([line[f'q{i}'].shift_y for i in (1, 0)])
    for t in (t_ref, t_ref+1234., t_ref+9876.):
        line.mechanics.apply(time_s=t, time_series=record)
        expected = shifts()
        runtime.apply(t, record)
        runtime.finish()
        np.testing.assert_allclose(shifts(), expected, atol=1e-18, rtol=0)
    with pytest.raises(ValueError, match='outside'):
        runtime.apply(t_ref, time_s_error=-1e-18)
    for t in (t_ref-1., t_ref+source.duration_s+1.):
        with pytest.raises(ValueError, match='outside'):
            runtime.apply(t)
        with pytest.raises(ValueError, match='outside'):
            line.mechanics.apply(time_s=t, time_series=record)
    # Default manual shot-held use, followed by separately enabled fast motion
    # alongside a previous-interpolation ATL record.
    line.mechanics.apply(time_s=t_ref+1234.)
    expected = shifts()
    line.mechanics.freeze_updates()
    particles = line.build_particles()
    line.track(particles, num_turns=2)
    np.testing.assert_array_equal(shifts(), expected)
    mech.add_source('fast', M.Harmonic(1e-8, 1.), targets='g0')
    held = mech.compute_time_series(time_s=[t_ref, t_ref+1000., t_ref+10000.],
                                    disabled_sources='fast', interpolation='previous')
    line.mechanics.enable_vibrations(backend='compiled', time_origin_s=t_ref,
                                     time_series=held)
    particles = line.build_particles()
    particles.time_s = 1234.
    line.track(particles, num_turns=2)
    expected = held.values['atl'][1, :, 1].copy()
    time = line.mechanics.last_applied_time_s
    expected[1] += 1e-8*np.sin(2*np.pi*time)
    np.testing.assert_allclose(shifts(), expected, atol=1e-18, rtol=0)
    particles.time_s = source.duration_s+1
    with pytest.raises(ValueError, match='outside'):
        line.track(particles, num_turns=1)
    line.mechanics.freeze_updates()
    mech.replace_source('atl', atl(s_m=[100.,10.], n_modes=128, cadence='turn'))
    line.mechanics.enable_vibrations(backend='compiled', time_origin_s=t_ref)
    particles = line.build_particles()
    particles.time_s = 1234.
    line.track(particles, num_turns=2)
    expected = shifts()
    line.mechanics.apply(time_s=line.mechanics.last_applied_time_s)
    np.testing.assert_allclose(shifts(), expected, atol=1e-18, rtol=0)
    particles.time_s = source.duration_s+1
    with pytest.raises(ValueError, match='outside'):
        line.track(particles, num_turns=1)
