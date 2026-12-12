"""Mechanical source phase, restart and long-run clock precision."""
import math
from fractions import Fraction

import numpy as np
import pytest
import xobjects as xo
from scipy.constants import c

import xtrack as xt
from xtrack.composer.positions import CompensatedFloat


def make_clock_line(period_s=None):
    env = xt.Environment()
    env.new('d',xt.Drift,length=90639.69986590669)
    env.new('q',xt.Quadrupole,length=.5,k1=0.)
    line = env.new_line(components=['d','q'])
    line.set_particle_ref('positron',p0c=45.6e9)
    if period_s is not None:
        beta = float(line.particle_ref.beta0[0])
        line['d'].length = beta * c * period_s - line['q'].length
    line.build_tracker(_context=xo.ContextCpu())
    line.mechanics.new_girder('g',elements=['q'])
    env.mechanics.add_source('clock_probe',xt.mechanics.Harmonic(1e-7,1000.,.4),
                            targets='g',component='x')
    line.mechanics.enable_vibrations()
    return line


def compensated_clock(line, particles):
    """The clock that the next prepared call continues, on either clock layout."""
    return line.mechanics._runtime._clock_for(
        particles, *(float(getattr(particles, name))
                     for name in ('time_s', 'reference_turns', 't_sim')))


def test_compensated_fcc_clock_preserves_kilohertz_phase_over_one_million_turns():
    step = .000302343162587492
    count = 1000000
    clock, ordinary = CompensatedFloat(), 0.
    for _ in range(count):
        clock = clock+step
        ordinary += step
    expected = count*step
    phase_error = 2*np.pi*1000.*(float(clock)-expected)
    ordinary_phase_error = 2*np.pi*1000.*(ordinary-expected)
    assert abs(phase_error) < 1e-10
    assert abs(ordinary_phase_error) > 1e-5
    assert float(clock) == expected


def test_prepared_clock_and_mechanical_phase_are_chunk_invariant():
    line = make_clock_line()
    whole = line.build_particles()
    line.track(whole,num_turns=97)
    whole_value = line['q'].shift_x
    divided = line.build_particles()
    for count in (17,31,49):
        line.track(divided,num_turns=count)
    step = whole.t_sim
    assert whole.time_s == divided.time_s == 97*step
    assert whole.reference_turns == divided.reference_turns == 97.
    assert line['q'].shift_x == whole_value
    expected_source = 1e-7*math.sin(2*np.pi*1000.*(96*step)+.4)
    assert whole_value == pytest.approx(expected_source,rel=1e-14,abs=1e-23)
    clock = compensated_clock(line,whole)
    assert clock.lo != 0.
    assert clock == compensated_clock(line,divided)


def test_prepared_clock_external_time_edit_starts_a_new_epoch():
    line = make_clock_line()
    particle = line.build_particles()
    line.track(particle,num_turns=7)
    origin = .123456789
    particle.time_s = origin
    line.track(particle,num_turns=3)
    step = particle.t_sim
    expected = CompensatedFloat(origin)
    for _ in range(3):
        expected = expected+step
    assert particle.time_s == float(expected)
    expected_source = 1e-7*math.sin(2*np.pi*1000.*float(CompensatedFloat(origin)+step+step)+.4)
    # A 775 rad argument rounds at ~1e-13; a wrong epoch would differ at order one.
    assert line['q'].shift_x == pytest.approx(expected_source,rel=5e-13,abs=1e-23)


def test_prepared_clock_period_change_keeps_published_physical_origin():
    line = make_clock_line()
    particle = line.build_particles()
    line.track(particle,num_turns=7)
    previous_step = particle.t_sim
    # The native residual travels with the particles across a period change.
    expected = CompensatedFloat(particle.time_s, particle.time_s_error)
    particle.update_p0c(np.array([3e9]))
    line.track(particle,num_turns=3)
    assert particle.t_sim != previous_step
    for _ in range(3):
        expected = expected+particle.t_sim
    assert particle.time_s == float(expected)
    assert compensated_clock(line,particle) == expected


def test_reference_tracking_accepts_motion_record_endpoint_at_large_time():
    """A record ending at the last turn's start is a valid tracking window."""
    line = make_clock_line()
    line.mechanics.freeze_updates()
    particle = line.build_particles()
    particle.time_s = 86400.
    step = line.get_length() / (float(particle.beta0[0]) * c)
    num_turns = 97
    last_sample = float(Fraction(particle.time_s) + (num_turns - 1) * Fraction(step))

    # The last turn starts exactly at the upper end of the motion record.
    line.env.mechanics.add_source('bounded', xt.mechanics.TimeSeries(
        [particle.time_s, last_sample], [0., 1e-9]), targets='g')
    line.mechanics.enable_vibrations(backend='reference')
    line.track(particle, num_turns=num_turns)
    assert particle.at_turn[0] == num_turns

    # The following turn is outside the record and must not advance particles.
    with pytest.raises(ValueError, match='lie outside the motion record'):
        line.track(particle, num_turns=1)
    assert particle.at_turn[0] == num_turns


def test_atl_window_preflight_rejects_compensated_endpoint_before_tracking():
    # Arrange a train of binary64 0.1 s turns. The sixth entry clock is
    # (0.5, +2.78e-17) s, beyond the strict physical ATL endpoint.
    line = make_clock_line(period_s=.1)
    view = line.mechanics
    view.freeze_updates()
    line.env.mechanics.remove_source('clock_probe')
    view.manager.add_source('atl', xt.mechanics.ATLGroundMotion(
        coefficient_m_s=1e-18, s_m=[10.], circumference_m=100e3, time_ref_s=0.,
        duration_s=.5, min_period_s=.2, min_wavelength_m=100., seed=46,
        n_modes=32, cadence='turn',
    ), targets='g')
    beta = float(line.particle_ref.beta0[0])
    assert line.get_length() / (beta * c) == .1
    for backend, log in [
        ('auto', None), ('auto', xt.Log()), ('reference', None),
        ('compiled', xt.Log(clock=lambda line, particles: particles.time_s)),
    ]:
        view.enable_vibrations(backend=backend)
        particle = line.build_particles()
        with pytest.raises(ValueError, match='outside the ATL motion interval'):
            line.track(particle, num_turns=6, log=log)
        assert particle.at_turn[0] == 0
        assert particle.time_s == particle.time_s_error == 0.
        line.track(particle, num_turns=5, log=log)
        assert particle.at_turn[0] == 5
        view.freeze_updates()


def test_held_record_selects_the_correct_side_of_a_compensated_world_knot():
    line = make_clock_line()
    view = line.mechanics
    view.freeze_updates()
    manager = line.env.mechanics
    manager.remove_source('clock_probe')
    epoch = 86400.
    # The world hi word is exactly the stored interior knot in both cases.
    times = np.array([epoch - 1., epoch, epoch + 1.])
    source = xt.mechanics.TimeSeries(times, [0., 1e-4, 1e-4], interpolation='previous')
    samples = np.zeros((3, 1, 6))
    samples[:, 0, 1] = source.values
    for mode in ('direct', 'record', 'live'):
        manager.add_source('hold', source, targets='g', live=(mode == 'live'))
        record = (xt.mechanics.MechanicalTimeSeries(
            manager, times, {'hold': samples}, interpolation='previous',
        ) if mode == 'record' else None)
        for backend, log in [('auto', None), ('auto', xt.Log()), ('reference', None)]:
            view.enable_vibrations(backend=backend, time_origin_s=60., time_series=record)
            for residual, expected in [(-4e-12, 0.), (4e-12, 1e-4)]:
                particle = line.build_particles()
                particle.time_s = epoch - 60.
                particle.time_s_error = residual
                line.track(particle, log=log)
                assert line['q'].shift_y == pytest.approx(expected, rel=0., abs=1e-18)
            view.freeze_updates()
        manager.remove_source('hold')


def test_linear_sampling_resolves_compensated_lag_at_upper_knot():
    from xtrack.mechanics.motion import sample_at

    times = np.array([0., 1., 2.])
    values = np.array([[1.], [0.], [1.]])
    residual = 2.**-55
    assert sample_at(times, values, 1., selection=0, time_s_error=-residual) == residual
    assert sample_at(times, values, 1., selection=0, time_s_error=residual) == residual
    # Record coverage uses the represented float64 endpoint.
    assert sample_at(times, values, 2., selection=0, time_s_error=residual) == values[-1, 0]
