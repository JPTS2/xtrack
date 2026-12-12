"""Compact prescribed records retain the public six-coordinate record contract."""

import hashlib

import numpy as np
import pytest

import xtrack as xt
from xtrack.mechanics.model import MechanicalTimeSeries


def test_generated_record_owns_reused_scalar_provider_data():
    env = xt.Environment()
    manager = env.mechanics
    manager.new_girder('g', at=xt.Frame())

    class ReusedOutput:
        def __init__(self):
            self.values = np.empty((2, 1))
            self.calls = 0

        def evaluate(self, time_s, positions_m):
            self.calls += 1
            self.values[:, 0] = [-0.0, self.calls * 1e-6]
            return self.values

    source = ReusedOutput()
    manager.add_source('first', source, targets='g', component='x')
    manager.add_source('second', source, targets='g', component='y')
    record = manager.compute_time_series(time_s=[0., 0.1])
    source.values[...] = np.nan

    expected = np.zeros((2, 1, 6))
    for name, component in (('first', 0), ('second', 1)):
        expected[...] = 0.
        expected[:, 0, component] = [-0.0, (component + 1) * 1e-6]
        stored = record._samples[name].samples
        assert expected.nbytes == stored.nbytes * 6
        result = record.values[name]
        # Byte comparison also checks the inactive components and signed zero.
        assert result.tobytes() == expected.tobytes()
        with pytest.raises(ValueError):
            result.setflags(write=True)
    assert tuple(record.values) == ('first', 'second')


@pytest.mark.parametrize('interpolation', ['auto', 'linear', 'previous'])
def test_record_window_shares_storage_and_retains_replay_law(interpolation):
    env = xt.Environment()
    manager = env.mechanics
    manager.new_girder('g', at=xt.Frame())
    psd = xt.mechanics.PSD([0., 1., 10., 12.], [0., 1e-18, 1e-18, 0.], seed=23)
    binding = manager.add_source('ground', psd, targets='g')
    times = 15. + np.arange(32) / 32
    full = manager.compute_time_series(time_s=times, interpolation=interpolation)
    short = full._slice_samples(slice(8, 20))
    assert np.shares_memory(full.time_s, short.time_s)
    assert np.shares_memory(full._samples['ground'].samples, short._samples['ground'].samples)
    assert short.replay_modes is full.replay_modes
    assert short._providers is full._providers
    np.testing.assert_array_equal(short.values['ground'], full.values['ground'][8:20])
    for time in (times[8], (times[11] + times[12])/2, times[19]):
        np.testing.assert_array_equal(short._sample(binding, time), full._sample(binding, time))
    with pytest.raises(ValueError, match='outside'):
        short._sample(binding, times[7])
    with pytest.raises(ValueError, match='contiguous'):
        full._slice_samples(slice(None, None, 2))


def test_record_window_preserves_supplied_dense_data_and_compact_hash():
    env = xt.Environment()
    manager = env.mechanics
    manager.new_girder('g', at=xt.Frame())
    manager.add_source('shift', xt.mechanics.Harmonic(1e-6, 10.), targets='g')
    times = np.arange(40000) / 1000
    generated = manager.compute_time_series(time_s=times, interpolation='linear')
    dense = generated.values['shift']
    # Canonical evidence hash is identical to the historical row-major format.
    expected = hashlib.sha256(memoryview(dense).cast('B')).digest()
    digest = hashlib.sha256()
    blocks = 0
    for values in generated._sample_blocks('shift'):
        digest.update(memoryview(values).cast('B'))
        blocks += 1
    assert digest.digest() == expected and blocks > 1

    supplied = np.ones((len(times), 1, 6))
    record = MechanicalTimeSeries(manager, times, {'shift': supplied})
    window = record._slice_samples(slice(2, 5))
    supplied[...] = 0.
    assert np.shares_memory(window.values['shift'], record.values['shift'])
    np.testing.assert_array_equal(window.values['shift'], np.ones((3, 1, 6)))


def test_named_external_scalar_record_samples_without_evaluating_provider():
    env = xt.Environment()
    manager = env.mechanics
    manager.new_girder('g', at=xt.Frame())

    class NamedSamplesOnly:
        def evaluate(self, time_s, positions_m):
            raise AssertionError('Only the external process knows receiver and sample identities')

    manager.add_source('fast', NamedSamplesOnly(), targets='g')
    manager.add_source('slow', xt.mechanics.Harmonic(1e-6, 10.), targets='g')
    times = [0., .1, .2]
    packed = np.array([[.5e-6], [-.25e-6], [.1e-6]])
    record = manager.compute_time_series(time_s=times, interpolation='linear',
                                         _sampled_scalars={'fast': packed})
    assert tuple(record.values) == ('fast', 'slow')
    assert record.replay_modes['fast'] == 'linear'
    expected = np.zeros((3, 1, 6))
    expected[..., 1] = packed
    packed[:] = np.nan
    np.testing.assert_array_equal(record.values['fast'], expected)
    assert record._samples['fast'].samples.nbytes == expected.nbytes // 6

    with pytest.raises(ValueError, match='scalar samples must have shape'):
        manager.compute_time_series(time_s=times, _sampled_scalars={'fast': [1., 2., 3.]})
    with pytest.raises(ValueError, match='included prescribed scalar binding'):
        manager.compute_time_series(time_s=times, disabled_sources=['fast'],
                                     _sampled_scalars={'fast': np.zeros((3, 1))})
