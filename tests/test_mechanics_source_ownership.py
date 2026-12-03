"""Source compositions own their output, independent of provider buffer policy."""

import numpy as np
import pytest

import xtrack as xt


class CachedScalarSource:
    frame = 'body_local'
    unit = 'm'

    def __init__(self, values, *, readonly=False):
        self.values = np.array(values, copy=True)
        self.values.flags.writeable = not readonly

    def evaluate(self, time_s, positions_m):
        return self.values


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int64, np.uint64])
@pytest.mark.parametrize('readonly', [False, True])
def test_vector_composition_does_not_mutate_cached_components(dtype, readonly):
    times = np.array([0., 1.])
    positions = np.array([[0., 0., 0.], [1., 0., 0.]])
    values = np.arange(4).reshape(2, 2).astype(dtype)
    first_component = CachedScalarSource(values, readonly=readonly)
    second_component = CachedScalarSource(np.full((2, 2), .25), readonly=True)
    source = xt.mechanics.VectorGroundMotion(
        (first_component, second_component, None), mixing=[[1., 1., 0.], [0., 1., 0.], [0., 0., 0.]])

    first = source.evaluate(times, positions)
    second = source.evaluate(times, positions)
    np.testing.assert_allclose(first[..., 0], values.astype(float) + .25, rtol=0, atol=1e-15)
    np.testing.assert_allclose(first[..., 1], .25, rtol=0, atol=0)
    np.testing.assert_array_equal(second, first)
    np.testing.assert_array_equal(first_component.values, values)
    np.testing.assert_array_equal(second_component.values, np.full((2, 2), .25))
    assert not np.shares_memory(first, first_component.values)
    assert not np.shares_memory(first, second)

    # Mutating a consumer's result must not poison either provider or next query.
    first[:] = 99.
    np.testing.assert_array_equal(source.evaluate(times, positions), second)


@pytest.mark.parametrize('invalid, message', [
    (np.ones((2, 1), dtype=complex)*(1+1j), 'real'),
    (np.full((2, 1), np.nan), 'finite'),
    (np.ones((2, 1, 1)), 'shape'),
])
def test_vector_field_does_not_hide_invalid_provider_output(invalid, message):
    source = xt.mechanics.VectorGroundMotion((None, CachedScalarSource(invalid), None))
    with pytest.raises(ValueError, match=message):
        xt.mechanics.sample_field(source, time_s=[0., 1.], positions_m=[[0., 0., 0.]])


def test_regional_gain_preserves_continuous_field_queries():
    times = np.arange(33)/128
    positions = np.array([[0., 0., 0.], [1., 2., 3.], [10., 0., 0.]])
    arguments = dict(frequency_hz=[0., 1., 2., 10., 12.], density=[0., 0., 1e-18, 1e-18, 0.],
                     seed=956, correlation_length_m=20., method='modes', n_modes=32)
    background = xt.mechanics.PSD(**arguments)
    regional = xt.mechanics.PSD(**arguments, region_center_m=(2., 0., 0.), region_width_m=3.)
    whole = regional.evaluate(times, positions)
    gain = np.exp(-np.sum((positions - [2., 0., 0.])**2, axis=1) / 18.)
    np.testing.assert_allclose(whole, background.evaluate(times, positions) * gain,
                               rtol=1e-15, atol=0)
    chunks = np.concatenate([regional.evaluate(times[:13], positions),
                             regional.evaluate(times[13:], positions)])
    np.testing.assert_allclose(chunks, whole, rtol=0, atol=1e-23)
    subset = regional.evaluate(times, positions[[2, 0]])
    np.testing.assert_allclose(subset, whole[:, [2, 0]], rtol=0, atol=1e-23)


class SharedScalarSource:
    frame = 'body_local'
    unit = 'm'

    def evaluate(self, *, time_s, positions_m):
        return 1. + 2.*time_s


@pytest.mark.parametrize('n_times', [2, 3])
def test_shared_scalar_waveform_preserves_time_axis_in_source_compositions(n_times):
    """A shared time history must never broadcast along the receiver axis."""
    times = np.arange(n_times, dtype=float)
    positions = np.array([[0., 0., 0.], [1., 0., 0.]])
    waveform = SharedScalarSource()
    shared = np.broadcast_to((1. + 2.*times)[:, None], (n_times, 2))

    vector = xt.mechanics.VectorGroundMotion((None, waveform, None))
    field = xt.mechanics.sample_field(vector, time_s=times, positions_m=positions)
    np.testing.assert_array_equal(field.values[..., 1], shared)

    located = xt.mechanics.PointSource(waveform, (0., 0., 0.), 2., 4.)
    distance = np.array([0., 1.])
    expected = (1. + 2.*(times[:, None] - distance/4.)) * np.exp(-distance/2.)
    np.testing.assert_allclose(located.evaluate(times, positions)[..., 1], expected, rtol=1e-15)


@pytest.mark.parametrize('wrapper', ['vector', 'located'])
@pytest.mark.parametrize('invalid, message', [
    (np.array([[1.+1j]]), 'real'),
    (np.array([[np.inf]]), 'finite'),
    (np.ones((1, 1)), 'shape'),
])
def test_scalar_source_wrappers_reject_invalid_samples_before_composition(wrapper, invalid, message):
    """Neither a zero mixing weight nor broadcasting can hide invalid input."""
    provider = CachedScalarSource(invalid)
    if wrapper == 'vector':
        source = xt.mechanics.VectorGroundMotion((provider, None, None), mixing=np.zeros((3, 3)))
    else:
        source = xt.mechanics.PointSource(provider, (0., 0., 0.), 2., 4.)
    with pytest.raises(ValueError, match=message):
        source.evaluate(np.array([0., 1.]), np.zeros((2, 3)))
