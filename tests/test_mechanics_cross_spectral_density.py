"""Finite joint body spectra, independent of world coordinates."""

import json

import numpy as np
import pytest
import xobjects as xo
from xobjects.test_helpers import for_all_test_contexts

import xtrack as xt
from xtrack.mechanics.runtime import PreparedMechanics
from xtrack.mechanics.sources import decode_source, encode_source, sinusoid_terms

M = xt.mechanics


@pytest.mark.parametrize('interpolation', ['linear', 'loglog'])
def test_joint_body_spectra(interpolation):
    knots = np.array([1., 10., 40., 50., 100.])
    density = np.column_stack((
        [1e-12, 1e-13, 4e-14, 2e-14, 1e-14],
        [0., 2e-13, 2e-13, 1e-13, 1e-14],
    ))
    gamma = np.array([.95, .95, .8j, .2, -.3j])
    source = M.CrossSpectralDensity(knots, density, gamma, 45,
                                    interpolation=interpolation, n_modes=65536)
    f, c = sinusoid_terms(source, np.zeros((2, 3)))
    from xtrack.mechanics.sources import _interpolate_density
    marginal = np.column_stack([
        _interpolate_density(f, knots, col, interpolation) for col in density.T
    ])
    proposal = np.sum(density/density.max(axis=0), axis=1)
    integral = np.sum(.5*(proposal[1:]+proposal[:-1])*np.diff(knots))
    weight = np.interp(f, knots, proposal)
    n_modes = source.n_modes
    factor = integral/(n_modes*weight)
    expected_per_mode = marginal*factor[:, None]
    expected_cross = (np.sqrt(np.prod(marginal, axis=1))
                      * np.interp(f, knots, gamma)*factor)
    for low, high in zip(knots[:-1], knots[1:]):
        sel = (f >= low) & (f < high)
        n = sel.sum()
        assert n > 100
        # Conditional complex Gaussian product variance:
        # Var(|c_i|²/2) = P_i², E|c_i conj(c_j)/2 - C_ij|² = P_i P_j.
        observed = (np.abs(c[sel])**2/2).sum(axis=0)
        expected = expected_per_mode[sel].sum(axis=0)
        tol = 5*np.linalg.norm(expected_per_mode[sel], axis=0)
        assert np.all(np.abs(observed-expected) <= tol)
        cross = (c[sel, 0]*c[sel, 1].conj()/2).sum()
        cross_expected = expected_cross[sel].sum()
        cross_tol = 5*np.sqrt(np.prod(expected_per_mode[sel], axis=1).sum())
        assert abs(cross-cross_expected) <= cross_tol
        print(f'{interpolation} {low:g}-{high:g} Hz, n={n}, '
              f'gamma={cross/np.sqrt(np.prod(observed))}, '
              f'expected={cross_expected/np.sqrt(np.prod(expected))}')
        expected_n = n_modes*.5*(proposal[knots == low][0]+proposal[knots == high][0])*(high-low)/integral
        assert abs(n-expected_n) <= 5*np.sqrt(expected_n*(1-expected_n/n_modes))
    # Compare integrated powers with numerical integration of the actual target,
    # including importance-sampling variance as well as Gaussian noise.
    from scipy.integrate import quad
    for i in range(2):
        exact = sum(quad(lambda x: _interpolate_density(
            np.array([x]), knots, density[:, i], interpolation)[0],
            lo, hi, epsabs=1e-24)[0] for lo, hi in zip(knots[:-1], knots[1:]))
        estimate = (np.abs(c[:, i])**2/2).sum()
        proposal_tol = 5*np.sqrt(n_modes*np.var(expected_per_mode[:, i]))
        noise_tol = 5*np.linalg.norm(expected_per_mode[:, i])
        assert abs(estimate-exact) <= proposal_tol+noise_tol


@pytest.mark.parametrize('gamma', [1., -1., 1j, -1j, 0.])
def test_rank_and_shorthand(gamma):
    density = [1e-12, 2e-12]
    knots = [1., 10.]
    c = np.array([[[1., gamma], [np.conj(gamma), 1.]]]*2)
    short = M.CrossSpectralDensity(knots, density, [gamma]*2, 42, n_modes=4096)
    full = M.CrossSpectralDensity(knots, np.column_stack([density]*2), c, 42, n_modes=4096)
    f, coef = sinusoid_terms(short, np.zeros((2, 3)))
    np.testing.assert_array_equal(coef, full._coefficients)
    np.testing.assert_array_equal(f, full._frequencies)
    if abs(gamma) == 1:
        np.testing.assert_allclose(coef[:, 0], gamma*coef[:, 1], atol=1e-20)
    else:
        cross = np.sum(coef[:, 0]*coef[:, 1].conj())
        tol = 5*np.sqrt(np.sum(np.abs(coef[:, 0])**2*np.abs(coef[:, 1])**2))
        assert abs(cross) <= tol
        assert not np.array_equal(coef[:, 0], coef[:, 1])
    times = [0., .037, 1.]
    actual = short.evaluate(times, np.zeros((2, 3)))
    restored = decode_source(json.loads(json.dumps(encode_source(short))))
    np.testing.assert_array_equal(actual, restored.evaluate(times, [[9, 1, 2], [7, 2, 1]]))
    np.testing.assert_allclose(actual, (np.exp(2j*np.pi*np.array(times)[:, None]*f)@coef).imag)


@pytest.mark.parametrize('n_bodies', [2, 4, 8])
def test_pure_delay_rank_one_coherency(n_bodies):
    # Mathematically rank one; ordinary complex products differ from exact
    # Hermitian unit-diagonal matrices by floating-point roundoff.
    knots = np.linspace(1., 20., 1901)
    tau = np.linspace(-.015, .12, n_bodies)
    v = np.exp(2j*np.pi*knots[:, None]*tau)
    coherency = v[:, :, None]*v[:, None, :].conj()
    source = M.CrossSpectralDensity(knots, np.full(len(knots), 1e-12),
                                    coherency, 42, n_modes=16384)
    f, c = sinusoid_terms(source, np.zeros((n_bodies, 3)))
    np.testing.assert_array_equal(source.coherency,
                                  source.coherency.swapaxes(-1, -2).conj())
    np.testing.assert_array_equal(np.diagonal(source.coherency, axis1=-2, axis2=-1),
                                  np.ones((len(knots), n_bodies)))
    assert np.max(np.abs(source.coherency)) <= 1.
    # Interpolation of the phase on finite knots is intentionally not a
    # pure delay between knots; its maximum linear-interpolation error
    # for exp(i*omega*delta_tau) is (max phase step)^2/8.
    phase_step = 2*np.pi*np.ptp(tau)*np.max(np.diff(knots))
    interpolation_error = phase_step**2/8
    for lo, hi in zip([1., 5., 10., 15.], [5., 10., 15., 20.]):
        selected = (f >= lo) & (f < hi)
        freq = f[selected]
        rows = c[selected]
        power = np.sum(np.abs(rows)**2, axis=0)
        for i in range(n_bodies):
            for j in range(i+1, n_bodies):
                target = np.exp(2j*np.pi*freq*(tau[i]-tau[j]))
                products = rows[:, i]*rows[:, j].conj()
                normalization = np.sqrt(power[i]*power[j])
                observed = products.sum()/normalization
                expected = target.mean()
                assert abs(observed-expected) <= 5/np.sqrt(len(freq))+interpolation_error
                # Remove the known phase before accumulating; the aligned
                # coherency remains unity up to interpolation and sampling.
                aligned = np.sum(products*target.conj())/normalization
                # After phase alignment the difference-channel power is
                # bounded by 2*interpolation_error times the marginal power.
                # Include the remaining finite-band Gaussian sampling error.
                aligned_tol = interpolation_error + 5*np.sqrt(2*interpolation_error/len(freq))
                assert abs(aligned-1.) <= aligned_tol
    restored = decode_source(json.loads(json.dumps(encode_source(source))))
    np.testing.assert_array_equal(restored.coherency, source.coherency)
    np.testing.assert_array_equal(restored._coefficients, source._coefficients)


def test_zero_power_and_three_body_valid_matrix():
    knots = [1., 10., 20.]
    density = [[0., 1e-12, 1e-12], [0., 2e-12, 1e-12], [0., 0., 0.]]
    c = np.ones((3, 3, 3))
    source = M.CrossSpectralDensity(knots, density, c, 1)
    assert not np.any(source._coefficients[:, 0])
    assert np.all(source._frequencies >= knots[0])
    assert np.all(source._frequencies <= knots[-1])


@pytest.mark.parametrize('changes', [
    dict(coherency=[1.+5e-13, .3]),
    dict(coherency=np.repeat((np.eye(3)+(-.5-1e-13)*(1.-np.eye(3)))[None], 2, axis=0)),
    dict(coherency=[[[1., .5+5e-13], [.5, 1.]]]*2),
    dict(coherency=[1.1, .3]), dict(coherency=[np.nan, .3]),
    dict(coherency=[[[1., .5], [-.5, 1.]]]*2),
    dict(coherency=[[[1., .5], [.5, .9]]]*2),
    dict(coherency=[[[1., .9, -.9], [.9, 1., .9], [-.9, .9, 1.]]]*2),
    dict(density=[1e-12, -1e-12]), dict(density=[0., 0.]),
    dict(density=[1e-12+1j, 1e-12]), dict(seed=-1), dict(n_modes=15),
    dict(frequency_hz=[2., 1.]), dict(density=[[1e-12], [2e-12]]),
])
def test_invalid_joint_spectra(changes):
    parameters = dict(frequency_hz=[1., 2.], density=[1e-12, 1e-12],
                      coherency=[.5, .5], seed=1, n_modes=16)
    with pytest.raises(ValueError):
        M.CrossSpectralDensity(**{**parameters, **changes})


@for_all_test_contexts
def test_joint_binding_order_and_native_subsets(test_context):
    env = xt.Environment()
    mech = env.mechanics
    lines = []
    buffer = None
    for i in range(2):
        env.new(f'q{i}', xt.Quadrupole, length=.5, k1=.1)
        line = env.new_line(name=f'beam{i}', components=[f'q{i}'])
        line.set_particle_ref('proton', p0c=7e12)
        line.build_tracker(_context=test_context, _buffer=buffer)
        buffer = line.tracker._buffer
        line.mechanics.set_reference_frame(xt.Frame())

        line.mechanics.new_girder(f'g{i}', elements=[f'q{i}'])
        lines.append(line)
    source = M.CrossSpectralDensity([1., 10.], [1e-12, 1e-13],
                                    [.95, .1j], 42, n_modes=32)
    with pytest.raises(ValueError, match='receiver count'):
        mech.add_source('bad', source, targets='g0')
    with pytest.raises(ValueError, match='receiver count'):
        source.evaluate([0.], [[0., 0., 0.]])
    with pytest.raises(ValueError, match='body-local'):
        M.VectorGroundMotion((None, source, None))
    mech.add_source('joint', source, targets=['g1', 'g0'], component='y')
    record = mech.compute_time_series(time_s=[0., .5, 1.])
    assert record.replay_modes['joint'] == 'source'
    times = [.031, .123, .47]
    expected = source.evaluate(times, np.zeros((2, 3)))
    assert not np.allclose(expected[:, 0], expected[:, 1], atol=1e-12)
    for j, line in enumerate(lines):
        runtime = PreparedMechanics(line.mechanics)
        assert [item.name for item in runtime.native_sources] == ['joint']
        for t, values in zip(times, expected):
            line.mechanics.apply(time_s=t, time_series=record)
            assert line[f'q{j}'].shift_y == pytest.approx(values[1-j], abs=1e-18)
            runtime.apply(t, record)
            runtime.finish()
            assert line[f'q{j}'].shift_y == pytest.approx(values[1-j], abs=1e-18)
        line.mechanics.apply(time_s=.1, disabled_sources='joint')
        assert line[f'q{j}'].shift_y == 0.
    copied = env.copy(with_progress=False)
    assert copied.mechanics.sources['joint'].targets == ('g1', 'g0')
    np.testing.assert_array_equal(copied.mechanics.sources['joint'].source._coefficients,
                                  source._coefficients)
