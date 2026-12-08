"""Supports: each body rests on the body below it, and follows its floor patches."""

import numpy as np
import pytest

import xtrack as xt

M = xt.mechanics
POINT = dict(x=[0.], y=[0.], s=[0.], contact_width=2e-3)


class RigidField:
    """World displacement of one rigid motion t + omega x (r - origin) [m]."""

    frame = 'world'
    unit = 'm'

    def __init__(self, translation, rotation, origin=(0., 0., 0.)):
        self.translation, self.rotation = np.asarray(translation), np.asarray(rotation)
        self.origin = np.asarray(origin)

    def evaluate(self, time_s, positions_m):
        values = self.translation + np.cross(self.rotation, np.asarray(positions_m) - self.origin)
        return np.broadcast_to(values, (len(time_s), *values.shape)).copy()


def wave(**kwargs):
    return M.PlaneWave(**{**dict(amplitude=.8e-6, frequency_hz=10., direction=(1., 0., 1.),
                                 speed_m_s=35.), **kwargs})


def test_support_columns_tables_and_validation():
    """Named equal-length columns in one frame; survey-frame input is converted."""
    mech = xt.Environment().mechanics
    frame = xt.Frame.from_survey_angles(X=2., Y=1., Z=3.)
    body = mech.new_girder('girder', at=frame,
                           supports=dict(contact_width=2e-3, x=[0., 0.], y=[-.5, -.5], s=[-1., 1.]))
    table = body.supports
    np.testing.assert_array_equal(table.name, ['girder', 'girder'])
    np.testing.assert_array_equal(table.rows['girder::1'].s, [1.])
    np.testing.assert_array_equal(table.y, [-.5, -.5])
    np.testing.assert_array_equal(table.ny, [1., 1.])
    np.testing.assert_array_equal(table.contact_width, [2e-3, 2e-3])
    np.testing.assert_array_equal(table.Y, [.5, .5])
    np.testing.assert_array_equal(table.Z, [2., 4.])

    world = mech.new_girder('world', at=frame, supports=dict(
        X=table.X, Y=table.Y, Z=table.Z, NX=[1., 0.], NY=[0., 2.], NZ=[0., 0.], contact_width=[.4, .2]))
    np.testing.assert_allclose(world._supports[:, :3], body._supports[:, :3], atol=1e-15)
    np.testing.assert_array_equal(world.supports.nx, [1., 0.])
    np.testing.assert_array_equal(world.supports.ny, [0., 1.])
    np.testing.assert_array_equal(world.supports.contact_width, [.4, .2])
    copied = mech.new_girders({'copy': {'at': xt.Frame(), 'supports': table.cols['x y s contact_width']}})
    np.testing.assert_array_equal(copied['copy']._supports, body._supports)
    assert mech.new_girder('bare', at=xt.Frame()).supports is None

    for bad, match in [
        ([(0., 0., 0.)], 'dict or Table'),
        (dict(x=[0.], y=[0.]), 'all of x, y, s'),
        (dict(x=[0.], y=[0.], s=[0.], Z=[0.]), 'in one frame'),
        (dict(x=0., y=0., s=0., contact_width=1.), 'one-dimensional'),
        (dict(x=[0., 1.], y=[0.], s=[0.], contact_width=1.), 'equal lengths'),
        (dict(x=[0.], y=[0.], s=[0.], nx=[0.], contact_width=1.), 'all three normal'),
        (dict(x=[0.], y=[0.], s=[0.], nx=[0.], ny=[0.], ns=[0.], contact_width=1.), 'nonzero'),
        (dict(x=[0.], y=[0.], s=[0.], contact_width=[0.]), 'contact widths must be finite and positive'),
        (dict(x=[0.], y=[0.], s=[0.]), 'contact_width'),
        (dict(x=[0., 1.], y=[0., 0.], s=[0., 0.], contact_width=[1., 1., 1.]), 'one per support'),
    ]:
        with pytest.raises(ValueError, match=match):
            mech.new_girder('bad', at=xt.Frame(), supports=bad)
    assert 'bad' not in mech.bodies


def test_named_supports_preserve_names_and_independent_layouts():
    """Contact labels survive tables, reuse, and serialization."""
    mech = xt.Environment().mechanics
    layout = xt.Table({
        'name': np.array(['foot.left', 'foot.right']),
        'x': np.array([-.3, .3]),
        'y': np.array([-.5, -.5]),
        's': np.array([0., 0.]),
        'contact_width': np.array([.2, .2]),
    })
    first = mech.new_girder('g1', at=xt.Frame(), supports=layout)
    second = mech.new_girder('g2', at=xt.Frame.from_survey_angles(Z=3.),
                            supports=layout)
    np.testing.assert_array_equal(first.supports.name, layout.name)
    np.testing.assert_array_equal(mech.get_connection_table(body='g2').name, layout.name)
    mech.set_supports('g1', dict(name=['new.foot'], x=[0.], y=[-.5], s=[0.],
                                contact_width=.1))
    np.testing.assert_array_equal(first.supports.name, ['new.foot'])
    np.testing.assert_array_equal(second.supports.name, layout.name)
    with pytest.raises(ValueError, match='one nonempty name per support'):
        mech.set_supports('g2', dict(name=['wrong'], x=[0., 0.], y=[0., 0.],
                                    s=[0., 1.], contact_width=.1))
    copied = xt.Environment().mechanics
    copied.from_dict(mech.to_dict())
    np.testing.assert_array_equal(copied['g1'].supports.name, ['new.foot'])
    np.testing.assert_array_equal(copied['g2'].supports.name, layout.name)


def test_set_supports_copies_per_body_and_is_atomic():
    mech = xt.Environment().mechanics
    for name in ('a', 'b'):
        mech.new_girder(name, at=xt.Frame.from_survey_angles(Z=float(ord(name))))
    mech.set_supports(['a', 'b'], dict(contact_width=2e-3, x=[-.3, .3, 0.], y=[-.5] * 3, s=[-1., -1., 1.]))
    np.testing.assert_array_equal(mech['a']._supports, mech['b']._supports)
    assert mech['a']._supports is not mech['b']._supports
    revision = mech._revision
    with pytest.raises(ValueError, match='one body'):
        mech.set_supports(['a', 'b'], dict(contact_width=2e-3, X=[0.], Y=[0.], Z=[0.]))
    with pytest.raises(ValueError, match='existing'):
        mech.set_supports(['a', 'missing'], None)
    assert mech._revision == revision
    mech.set_supports('a', None)
    assert mech['a'].supports is None
    assert mech['b'].supports is not None


def test_support_assignment_rejects_foreign_body_with_same_name():
    """The same name in another environment is not the same physical body."""
    env, other = xt.Environment(), xt.Environment()
    first = env.mechanics.new_girder('g', at=xt.Frame())
    foreign = other.mechanics.new_girder('g', at=xt.Frame())
    with pytest.raises(ValueError, match='belong to this environment'):
        env.mechanics.set_supports(foreign, POINT)
    with pytest.raises(ValueError, match='belong to this environment'):
        env.mechanics.get_connection_table(body=foreign)
    assert first.supports is None
    assert foreign.supports is None


@pytest.mark.parametrize('layout', [
    POINT,
    dict(x=[0., 0.], y=[-.5, -.5], s=[-.9, .9], contact_width=2e-3),
    dict(x=[-.3, .3, -.3, .3], y=[-.5] * 4, s=[-.9, -.9, .9, .9], contact_width=[.1, .2, .4, .6]),
    dict(x=[0.], y=[-.5], s=[0.], nx=[.3], ny=[.8], ns=[-.5], contact_width=2e-3),
])
def test_rigid_floor_motion_is_followed_exactly(layout):
    """Every support layout, including one point on a tilted wall, recovers a rigid field."""
    mech = xt.Environment().mechanics
    frame = xt.Frame.from_survey_angles(X=4., Y=1., Z=-2., theta=.4, phi=.1, psi=-.2)
    mech.new_girder('g', at=frame, supports=layout)
    translation, rotation = np.array([1e-6, -2e-6, 3e-6]), np.array([4e-6, -5e-6, 6e-6])
    motion, residual = mech.compute_support_motion(
        RigidField(translation, rotation, origin=frame.XYZ), time_s=[0., 1.])
    local_rotation = frame.E_matrix.T @ rotation
    # Exact up to rounding in the support fit, a few hundred ulp of the motion.
    atol = 1e-12 * np.abs(np.r_[translation, rotation]).max()
    np.testing.assert_allclose(motion.values[0, 0, :3], frame.E_matrix.T @ translation,
                               rtol=0, atol=atol)
    np.testing.assert_allclose(motion.values[0, 0, 3:], local_rotation * [-1., 1., 1.],
                               rtol=0, atol=atol)
    assert residual.max() < atol


def test_many_supports_retain_linear_fit_storage():
    """A detailed support layout needs no square receiver projector."""
    env = xt.Environment()
    count = 1000
    angle = np.linspace(0., 2*np.pi, count, endpoint=False)
    env.mechanics.new_girder('g', at=xt.Frame(), supports=dict(contact_width=2e-3,
        x=np.cos(angle), y=np.full(count, -.5), s=np.sin(angle)))
    field = RigidField(np.array([1e-6, -2e-6, 3e-6]),
                       np.array([4e-6, -5e-6, 6e-6]), origin=np.zeros(3))
    motion, residual = env.mechanics.compute_support_motion(field, time_s=[0., 1.])
    np.testing.assert_allclose(motion.values[0, 0],
                               [1e-6, -2e-6, 3e-6, -4e-6, -5e-6, 6e-6],
                               rtol=0, atol=1e-18)
    assert residual.max() < 1e-18


class QuadraticField:
    frame, unit = 'world', 'm'

    def evaluate(self, time_s, positions_m):
        x, y, z = np.asarray(positions_m).T
        u = np.stack([1e-6 * z**2, 2e-6 * x * z + 3e-7 * x**2, -1e-6 * y * x], axis=1)
        return np.asarray(time_s)[:, None, None] * u[None]


def test_support_residual_matches_an_independent_least_squares_fit():
    """A curved floor leaves a misfit; it is the rigid fit's, not a projector's."""
    from xtrack.mechanics.motion import _patch_points

    env = xt.Environment()
    frame = xt.Frame.from_survey_angles(X=3., Y=.2, Z=-7., theta=.4, phi=.1, psi=-.2)
    body = env.mechanics.new_girder('g', at=frame, supports=dict(contact_width=2e-3,
        x=[-.3, .4, -.2, .5], y=[-.5, -.4, -.6, -.5], s=[-.7, -.5, .6, .8]))
    times = np.array([1., 2.])
    motion, residual = env.mechanics.compute_support_motion(QuadraticField(), time_s=times)
    local = _patch_points(body._supports)
    axes, origin = body._nominal[:3, :3], body._nominal[:3, 3]
    design = np.concatenate([np.concatenate([np.eye(3), np.array(
        [[0, z, -y], [-z, 0, x], [y, -x, 0]])], axis=1) for x, y, z in local])
    for k, displacement in enumerate(
            QuadraticField().evaluate(times, local @ axes.T + origin) @ axes):
        solution = np.linalg.lstsq(design, displacement.ravel(), rcond=None)[0]
        misfit = (displacement - (design @ solution).reshape(-1, 3))[::5]
        expected = np.sqrt(np.mean(np.sum(misfit**2, axis=1)))
        assert expected > 1e-8
        np.testing.assert_allclose(residual[k, 0], expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(motion.values[k, 0, :3], solution[:3], rtol=1e-12, atol=0)
        np.testing.assert_allclose(motion.values[k, 0, 3:], solution[3:] * [-1., 1., 1.],
                                   rtol=1e-12, atol=0)


def test_structural_zeros_of_the_support_operator_are_exact():
    """Rounding residue must not keep an unused coordinate in the native stream."""
    from xtrack.mechanics.motion import SupportOperator

    env = xt.Environment()
    body = env.mechanics.new_girder('g', at=xt.Frame(), supports=dict(contact_width=2e-3,
        x=[-.3, .3, 0.], y=[-.5, -.5, -.5], s=[-.8, -.8, .8]))
    matrix = SupportOperator.from_body(body._nominal, body._supports).matrix
    # Yaw is blind to vertical floor motion of a level body.
    assert not np.any(matrix[4, :, 1])
    assert np.all(np.abs(matrix[4, :, [0, 2]]).max(axis=1) > 0)


@pytest.mark.parametrize('waveform', [
    M.Harmonic(amplitude=.8e-6, frequency_hz=10.),
    M.Spectrum(amplitude=[.8e-6], frequency_hz=[10.]),
])
def test_point_pillars_and_table_follow_one_travelling_wave(waveform):
    """One field gives the floor slope, the chord rotation and a fitted table."""
    mech = xt.Environment().mechanics
    feet = np.array([(-.3, 0., -.9), (.3, 0., -.9), (-.3, 0., .9), (.3, 0., .9)])
    mech.new_girder('stand', at=xt.Frame(), supports=POINT)
    mech.new_girder('pillars', at=xt.Frame(), supports=dict(contact_width=2e-3, x=[0., 0.], y=[0., 0.],
                                                            s=[-.9, .9]))
    mech.new_girder('table', at=xt.Frame(), supports=dict(zip('xys', feet.T), contact_width=2e-3))
    mech.new_girder('bare', at=xt.Frame())
    times = np.linspace(0., .2, 101)
    with pytest.raises(ValueError, match='bare: a body driven by a world field needs supports'):
        mech.compute_support_motion(wave(), time_s=times)
    motion, residual = mech.compute_support_motion(
        wave(amplitude=None, frequency_hz=None, source=waveform),
        targets=('stand', 'pillars', 'table'), time_s=times)

    k = 2 * np.pi * 10 / (35 * np.sqrt(2))
    slope = -.8e-6 * k * np.cos(2 * np.pi * 10 * times)
    # The contact is a central difference: relative error (k w/2)^2/6 ~ 1e-7.
    tolerance = dict(rtol=0, atol=1e-6 * np.abs(slope).max())
    np.testing.assert_allclose(motion.values[:, 0, 3], slope, **tolerance)
    np.testing.assert_allclose(motion.values[:, 0, 5], slope, **tolerance)
    np.testing.assert_allclose(motion.values[:, 1, 3], slope * np.sinc(k*.9/np.pi), **tolerance)
    np.testing.assert_allclose(motion.values[:, 1, 5], slope * np.cos(k*.9), **tolerance)
    assert residual[:, :2].max() < 1e-12
    assert residual[:, 2].max() > .1e-6

    # Independent check: the least-squares rigid motion of the four feet alone.
    field = M.sample_field(wave(amplitude=None, frequency_hz=None, source=waveform),
                           time_s=times, positions_m=feet)
    skew = np.zeros((4, 3, 3))
    skew[:, 0, 1], skew[:, 0, 2], skew[:, 1, 2] = feet[:, 2], -feet[:, 1], feet[:, 0]
    skew -= np.swapaxes(skew, 1, 2)
    design = np.concatenate([np.broadcast_to(np.eye(3), skew.shape), skew], 2).reshape(-1, 6)
    expected = field.values.reshape(len(times), -1) @ np.linalg.pinv(design).T
    np.testing.assert_allclose(motion.values[:, 2], expected * [1, 1, 1, -1, 1, 1],
                               rtol=0, atol=1e-6 * np.abs(expected).max())


@pytest.mark.parametrize('source', [
    wave(),
    M.PlaneWave(source=M.TimeSeries([0., .1], [0., 1e-6]), direction=(0., 0., 1.),
                speed_m_s=30.),
    M.PointSource(M.Harmonic(1e-6, 10.), (2., 0., 1.), 6., 30.),
    M.VectorGroundMotion((None, M.Harmonic(1e-6, 10.), None)),
], ids=['plane-wave', 'time-series', 'point-source', 'vector'])
def test_single_support_tilts_with_every_world_source(source):
    """The floor slope at a single stand is the field's own central difference."""
    mech = xt.Environment().mechanics
    frame = xt.Frame.from_survey_angles(theta=.4)
    mech.new_girder('stand', at=frame, supports=dict(x=[0.], y=[-.5], s=[0.], contact_width=[.02]))
    times = np.array([.025, .05])
    motion, _ = mech.compute_support_motion(source, time_s=times)
    foot = frame.XYZ + frame.E_matrix @ [0., -.5, 0.]
    tangents = frame.E_matrix[:, [0, 2]].T
    probes = np.concatenate([foot + .01 * tangents, foot - .01 * tangents])
    values = source.evaluate(time_s=times, positions_m=probes) @ frame.E_matrix
    # d(u_y)/dx tilts about local s (roll); d(u_y)/ds about local x (survey pitch).
    dy_dx = (values[:, 0, 1] - values[:, 2, 1]) / .02
    dy_ds = (values[:, 1, 1] - values[:, 3, 1]) / .02
    np.testing.assert_allclose(motion.values[:, 0, 5], dy_dx, rtol=1e-12, atol=1e-24)
    np.testing.assert_allclose(motion.values[:, 0, 3], dy_ds, rtol=1e-12, atol=1e-24)


def test_contact_width_sets_the_averaging_length_of_a_rough_field():
    """With exp(-d/L) coherence the tilt is not a derivative: it scales as width^-1/2."""
    psd = M.PSD(frequency_hz=[.1, 1., 10., 50.], density=[1e-14, 1e-15, 1e-17, 1e-19],
                seed=3, correlation_length_m=8., interpolation='loglog')
    field = M.VectorGroundMotion((None, psd, None))
    times = np.arange(1024) / 128
    tilts = []
    for width in (2e-2, 2e-4):
        mech = xt.Environment().mechanics
        mech.new_girder('stand', at=xt.Frame(), supports=dict(x=[0.], y=[0.], s=[0.], contact_width=width))
        motion, _ = mech.compute_support_motion(field, time_s=times)
        tilts.append(motion.values[:, 0, 5].std())
    assert tilts[1] / tilts[0] == pytest.approx(10., rel=.1)


def test_coincident_receivers_are_sampled_once_in_first_occurrence_order():
    mech = xt.Environment().mechanics
    mech.new_girder('a', at=xt.Frame.from_survey_angles(Z=2.), supports=POINT)
    mech.new_girder('b', at=xt.Frame.from_survey_angles(Z=1.), supports=POINT)
    mech.new_girder('c', at=xt.Frame.from_survey_angles(Z=2.), supports=POINT)
    seen = []

    class Ground(RigidField):
        def evaluate(self, time_s, positions_m):
            seen.append(np.array(positions_m))
            return super().evaluate(time_s, positions_m)

    motion, _ = mech.compute_support_motion(Ground([0., 1e-6, 0.], [0., 0., 0.]),
                                            time_s=[0., 1.])
    assert len(seen[0]) == 10
    np.testing.assert_array_equal(seen[0][0], [0., 0., 2.])
    np.testing.assert_array_equal(seen[0][5], [0., 0., 1.])
    np.testing.assert_array_equal(motion.values[:, 2], motion.values[:, 0])
    with pytest.raises(ValueError, match='root'):
        mech.new_body('child', parent='a', offset=(0., .1, 0.))
        mech.compute_support_motion(wave(), targets='child', time_s=[0., 1.])


def test_connection_table_shows_both_directions_and_round_trips():
    """Each body states only how it rests below; the table derives the rest."""
    mech = xt.Environment().mechanics
    mech.new_bodies({
        'stand': dict(at=xt.Frame.from_survey_angles(Y=1.),
                      supports=dict(contact_width=2e-3, x=[0., 0.], y=[-1., -1.], s=[-1., 1.])),
        'girder': dict(parent='stand', offset=(0., .3, 0.),
                       supports=dict(contact_width=2e-3, x=[0.], y=[-.2], s=[.4])),
        'magnet': dict(parent='girder', offset=(0., .2, 0.)),
        'free': dict(at=xt.Frame()),
    })
    whole = mech.get_connection_table()
    np.testing.assert_array_equal(whole.name, [
        'stand', 'stand', 'free', 'girder', 'magnet'])
    np.testing.assert_array_equal(whole.rows['stand'].name, ['stand', 'stand'])
    np.testing.assert_array_equal(whole.rows['stand::1'].s, [1.])
    np.testing.assert_array_equal(mech['stand'].supports.rows['stand::1'].s, [1.])
    np.testing.assert_array_equal(whole.to, ['ground', 'ground', 'ground', 'stand', 'girder'])
    np.testing.assert_array_equal(whole.explicit, [True, True, False, True, False])
    assert np.all(np.isnan(whole.to_y[:3]))
    girder = mech.get_connection_table(body='girder')
    np.testing.assert_array_equal(girder.name, ['girder', 'magnet'])
    np.testing.assert_array_equal(girder.to, ['stand', 'girder'])
    np.testing.assert_allclose([girder.to_y[0], girder.to_s[0]], [.1, .4])
    with pytest.raises(ValueError, match='Unknown body'):
        mech.get_connection_table(body='missing')

    copied = xt.Environment().mechanics
    copied.from_dict(mech.to_dict())
    other = copied.get_connection_table()
    for column in whole._col_names:
        np.testing.assert_array_equal(whole[column], other[column])


def line_with_supported_girders():
    env = xt.Environment()
    env.new('q1', xt.Quadrupole, length=1., k1=.1)
    env.new('q2', xt.Quadrupole, length=1., k1=-.1)
    env.new('d', xt.Drift, length=2.)
    line = env.new_line(name='line', components=['q1', 'd', 'q2'])
    line.set_particle_ref('proton', p0c=7e12)
    girders = line.mechanics.new_girders({'g1': ['q1'], 'g2': ['q2']})
    env.mechanics.set_supports(['g1'], dict(contact_width=2e-3, x=[0., 0.], y=[-.5, -.5], s=[-.5, .5]))
    env.mechanics.set_supports(['g2'], POINT)
    return env, line, list(girders)


def test_bound_ground_source_equals_the_inspected_support_motion():
    env, line, girders = line_with_supported_girders()
    mech = env.mechanics
    ground = wave(direction=(.3, 0., 1.), speed_m_s=40.)
    times = np.linspace(0., .1, 11)
    expected, _ = mech.compute_support_motion(ground, time_s=times)
    mech.add_source('ground', ground, targets=girders)
    record = mech.compute_time_series(time_s=times, interpolation='previous')
    np.testing.assert_array_equal(record.values['ground'], expected.values)
    poses = mech.get_table(time_s=times[3])
    # Direct pose sampling uses a different batch size from the time series,
    # so waveform evaluation and the support fit can differ by roundoff.
    atol = 8 * np.finfo(float).eps * ground.amplitude
    np.testing.assert_allclose(poses['dynamic_Y', 'g1'], expected.values[3, 0, 1],
                               rtol=0., atol=atol)
    assert expected.values[3, 1, 3] != 0.


@pytest.mark.parametrize('ground', [
    wave(direction=(.3, 0., 1.), speed_m_s=40.),
    M.PointSource(M.Spectrum(amplitude=[1e-6, 3e-7], frequency_hz=[10., 23.],
                             phase_rad=[0., .4]), (1., -.5, 2.), 6., 30.),
], ids=['plane-wave', 'point-source'])
def test_native_rows_are_the_same_support_operator(ground):
    """Analytic waves collapse to per-coordinate harmonics without changing the pose."""
    import xobjects as xo
    env, line, girders = line_with_supported_girders()
    line.build_tracker(_context=xo.ContextCpu())
    env.mechanics.add_source('ground', ground, targets=girders)
    fields = ('shift_x', 'shift_y', 'shift_s', 'rot_x_rad', 'rot_y_rad', 'rot_s_rad')
    env.mechanics.apply(time_s=.013)
    expected = [getattr(line[name], field) for name in ('q1', 'q2') for field in fields]
    line.mechanics.enable_vibrations(backend='compiled')
    line.mechanics._prepare_for_tracking()
    assert line.mechanics._runtime.native_sources
    # 1e5 s is a whole number of periods of every line. The native rows keep
    # the phase exact; the host contact difference amplifies phase roundoff there.
    for time_s in (.013, 1e5 + .013):
        line.mechanics._apply_for_tracking(time_s)
        actual = [getattr(line[name], field) for name in ('q1', 'q2') for field in fields]
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-15)
    line.mechanics.disable_vibrations()


def test_sources_enable_and_disable_like_match_targets():
    mech = xt.Environment().mechanics
    mech.new_girder('g', at=xt.Frame())
    for name, amplitude in (('ground.a', 1e-6), ('ground.b', 2e-6), ('pump', 4e-6)):
        mech.add_source(name, M.Harmonic(amplitude, 0., np.pi/2), targets='g')

    def total():
        return mech.get_table(time_s=0.)['dynamic_Y', 'g']

    assert total() == pytest.approx(7e-6)
    mech.disable(source='ground.*')
    assert total() == pytest.approx(4e-6)
    np.testing.assert_array_equal(mech.get_source_table().enabled, [False, False, True])
    mech.enable(source=['ground.b'])
    assert total() == pytest.approx(6e-6)
    assert mech.get_table(time_s=0., disabled_sources='pump')['dynamic_Y', 'g'] == (
        pytest.approx(2e-6))
    copied = xt.Environment().mechanics
    copied.from_dict(mech.to_dict())
    np.testing.assert_array_equal(copied.get_source_table().enabled, [False, True, True])
    mech.disable(source=True)
    assert total() == 0.
    mech.remove_source('pump')
    mech.enable(source=True)
    assert total() == pytest.approx(3e-6)
    # As Optimize.disable: no match selects nothing, and False selects the complement.
    mech.disable(source='missing')
    assert total() == pytest.approx(3e-6)
    mech.disable(source=False)
    assert total() == pytest.approx(3e-6)
    mech.enable(source=False)
    assert total() == 0.
    with pytest.raises(ValueError, match='list of them, or True'):
        mech.disable(source=1)


def test_source_selection_is_separate_from_records_and_line_masks():
    line = xt.Line(elements={'q': xt.Quadrupole(length=.5)})
    mech = line.env.mechanics
    line.mechanics.new_body('girder', elements=['q'])
    mech.add_source('a', M.Harmonic(1e-6, 3.), targets='girder', component='y')
    mech.add_source('b', M.Harmonic(2e-6, 5.), targets='girder', component='x')
    mech.add_source('bx1', M.Harmonic(3e-6, 7.), targets='girder', component='x')
    record = mech.compute_time_series(time_s=np.linspace(0., 1., 11))
    mech.disable(source='b')
    # A record survives selection, and the same realization is replayed.
    with_record = mech.get_table(time_s=.3, time_series=record)
    masked = mech.get_table(time_s=.3, time_series=record, disabled_sources='b')
    assert with_record['dynamic_X', 'girder'] == masked['dynamic_X', 'girder']
    mech.enable(source='b')
    assert mech.get_table(time_s=.3, time_series=record)['dynamic_X', 'girder'] != (
        with_record['dynamic_X', 'girder'])
    # A full-match regex: 'b' selects neither 'bx1' nor a prefix.
    assert mech.get_source_table().enabled.tolist() == [True, True, True]
    mech.disable(source='b')
    assert mech.get_source_table().enabled.tolist() == [True, False, True]
    # A line override never captures the global selection.
    line.mechanics.enable_vibrations(disabled_sources=())
    assert line.mechanics._tracking_source_mask == ()
    line.mechanics.freeze_updates()
    mech.enable(source='b')
    line.mechanics.enable_vibrations()
    assert line.mechanics._source_enabled(mech.sources['b'])
    line.mechanics.freeze_updates()
    # Globally disabled records are computed: a realization is not a selection.
    mech.disable(source='b')
    assert 'b' in mech.compute_time_series(time_s=[0., 1.]).values


def test_a_disabled_fft_source_needs_no_record_for_tracking():
    line = xt.Line(elements={'q': xt.Quadrupole(length=.5)})
    mech = line.env.mechanics
    line.mechanics.new_body('girder', elements=['q'])
    mech.add_source('ground', M.PSD([1., 10.], [1e-18, 1e-18], seed=42),
                    targets='girder')
    mech.disable('ground')
    line.mechanics.enable_vibrations()
    line.mechanics.freeze_updates()
    mech.enable('ground')
    with pytest.raises(ValueError, match='compute_time_series'):
        line.mechanics.enable_vibrations()


def test_point_source_relative_delays_are_exact_and_finite_at_the_source():
    source = M.PointSource(M.Harmonic(1e-6, 10.), (3., 0., 4.), 6., 30.)
    points = np.array([[3., 0., 4.], [3., 1e-3, 4.], [0., 0., 0.]])
    expected = (source._delays(points) - source._delays(points[:1]))
    np.testing.assert_allclose(source._relative_delays(points, points[0]), expected,
                               rtol=1e-15, atol=0)
