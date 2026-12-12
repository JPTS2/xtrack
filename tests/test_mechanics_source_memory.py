"""Large records stay linear in receivers; scratch blocks never change the field."""
import numpy as np
import pytest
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


@pytest.mark.parametrize('kind', ['diagonal', 'correlated', 'composed'])
def test_prepared_spectra_account_for_expanded_modes_and_shared_budget(kind):
    from xtrack.mechanics.sources import (
        _prepare_spectral_receivers, _spectral_mode_count, sinusoid_terms,
    )

    n_modes = 24
    positions = np.array([[0., 0., 0.], [0., 0., 5.], [.3, .7, 2.]])
    times = np.array([0., .13, 12.9])
    if kind == 'composed':
        components = tuple(xt.mechanics.PSD(
            [1., 10.], [1e-18, 2e-18], seed, 2., method='modes', n_modes=n_modes,
        ) for seed in (1, 2))
        source = xt.mechanics.VectorGroundMotion((*components, None))
        expected_modes = 2*n_modes
        budget = 8*n_modes*(2*len(positions)+1)
    else:
        density = np.repeat(np.eye(6)[None], 2, axis=0) * 1e-18
        if kind == 'correlated':
            density[:, 0, 1] = density[:, 1, 0] = .4e-18
            expected_modes = n_modes
            budget = 16*n_modes*len(positions)
        else:
            expected_modes = 6*n_modes
            budget = 8*n_modes*(2*len(positions)+1)
        source = xt.mechanics.PSD([1., 10.], density, 3, 2., method='modes',
                                  n_modes=n_modes, region_center_m=(0., 0., 2.),
                                  region_width_m=5.)
        budget += 8*len(positions)

    assert len(sinusoid_terms(source, positions)[0]) == _spectral_mode_count(source) == expected_modes
    prepared, used = _prepare_spectral_receivers(source, positions, max_bytes=budget)
    assert prepared is not None and used == budget
    np.testing.assert_allclose(prepared.evaluate(times, positions), source.evaluate(times, positions),
                               rtol=1e-13, atol=1e-22)
    prepared, used = _prepare_spectral_receivers(source, positions, max_bytes=budget-1)
    assert prepared is None and used == 0
