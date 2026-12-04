"""Large records stay linear in receivers; scratch blocks never change the field."""
import numpy as np
import xtrack as xt


def vertical(scalar):
    return xt.mechanics.VectorGroundMotion((None, scalar, None))


def test_large_harmonic_record_has_no_quadratic_covariance_charge():
    env = xt.Environment()
    for i in range(3000):
        env.mechanics.new_girder(f'g{i}', at=xt.Frame.from_survey_angles(Z=float(i)))
    env.mechanics.add_source('h', xt.mechanics.Harmonic(1e-9, 3.),
                             targets=tuple(env.mechanics.bodies))
    record = env.mechanics.compute_time_series(time_s=[0., .01])
    assert record.values['h'].shape == (2, 3000, 6)


def test_finite_modes_sample_many_receivers():
    source = xt.mechanics.PSD([0., 1., 2.], [0., 1e-18, 0.],
        seed=956, correlation_length_m=30., method='modes', n_modes=16)
    field = xt.mechanics.sample_field(vertical(source), time_s=[0., .01],
        positions_m=np.zeros((1000, 3)))
    assert field.values.shape == (2, 1000, 3)


def test_uncached_spectral_receivers_use_bounded_blocks_without_changing_field(monkeypatch):
    from xtrack.mechanics import sources

    source = xt.mechanics.sources._ScalarModeField(
        [0., 1., 20., 30.], [0., 1e-18, 1e-18, 0.],
        seed=956, correlation_length_m=30., n_modes=64,
    )
    positions = np.random.default_rng(2).normal(0., 2e4, (103, 3))
    times = np.array([0., .013, .57])
    expected = source._prepare_receivers(positions).evaluate(times, positions)
    # Enough for seven receivers and the frequency vector.
    scratch_bytes = 8*source.n_modes*(2*7+1)
    monkeypatch.setattr(sources, '_SPECTRAL_RECEIVER_SCRATCH_BYTES', scratch_bytes)
    prepared = []
    original = xt.mechanics.sources._ScalarModeField._prepare_receivers
    def capture(self, receivers):
        assert 8*self.n_modes*(2*len(receivers)+1) <= scratch_bytes
        prepared.append(receivers.copy())
        return original(self, receivers)
    monkeypatch.setattr(xt.mechanics.sources._ScalarModeField, '_prepare_receivers', capture)
    actual = source.evaluate(times, positions)
    np.testing.assert_array_equal(np.concatenate(prepared), positions)
    # Block size changes BLAS rounding of the phases k.r (~1e5 rad here), not the field.
    phases = np.abs(positions @ source._wavevectors.T + source._phases)
    bound = 4*np.finfo(float).eps*((1 + phases)*np.abs(source._amplitude)).sum(axis=1)
    assert np.all(np.abs(actual - expected) <= bound)
    # Continuous latent phase is tied to receiver position, not chunk size,
    # selection or ordering. A different slice of receivers gives the same field.
    indices = np.arange(2, 103, 3)[::-1]
    assert np.all(np.abs(source.evaluate(times, positions[indices])
                         - expected[:, indices]) <= bound[indices])
