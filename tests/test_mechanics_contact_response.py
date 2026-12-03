"""Loaded contact response retains inputs discarded by a geometric fit."""

import numpy as np
import pytest

import xtrack as xt


def test_named_contact_coordinates_and_survey_table():
    """Contact columns remove the ambiguity between points and coordinates."""
    env = xt.Environment()
    mech = env.mechanics
    body = mech.new_girder(
        'girder', anchor=xt.Frame.from_survey_angles(X=2., Y=1., Z=3.),
        contacts=dict(y=-.5, s=[-1., 1.]))
    table = body.get_contact_table()
    np.testing.assert_array_equal(table.body, ['girder', 'girder'])
    assert np.all(table.explicit)
    np.testing.assert_array_equal(table.x, [0., 0.])
    np.testing.assert_array_equal(table.y, [-.5, -.5])
    np.testing.assert_array_equal(table.s, [-1., 1.])
    np.testing.assert_array_equal(table.X, [2., 2.])
    np.testing.assert_array_equal(table.Y, [.5, .5])
    np.testing.assert_array_equal(table.Z, [2., 4.])

    bodies = mech.new_girders({'copy': {'anchor': xt.Frame(), 'contacts': table}})
    np.testing.assert_array_equal(bodies['copy'].feet_local_m, body.feet_local_m)
    copied = env.copy(with_progress=False)
    np.testing.assert_array_equal(copied.mechanics['girder'].feet_local_m,
                                  body.feet_local_m)
    env.new('q', xt.Quadrupole, length=.5)
    line = env.new_line(name='line', components=['q'])
    located = line.mechanics.new_girder(
        'located', at='q@center', contacts=dict(y=-.5, s=[-1., 1.]))
    np.testing.assert_array_equal(located.get_contact_table().Z, [-.75, 1.25])
    magnet = line.mechanics.new_body(
        'magnet', parent=located, mount=(0., 0., 0.), elements=['q'])
    assert len(magnet.get_contact_table()) == 0
    stand = mech.new_girder('stand', anchor=xt.Frame())
    assert len(stand.get_contact_table()) == 1
    assert not stand.get_contact_table().explicit[0]
    whole = mech.get_contact_table()
    subset = whole.rows.match(body='girder')
    np.testing.assert_array_equal(subset.name, table.name)
    np.testing.assert_array_equal(subset.Z, table.Z)
    np.testing.assert_array_equal(line.mechanics.get_contact_table().name,
                                  located.get_contact_table().name)
    with pytest.raises(ValueError, match='not both'):
        mech.new_girder('bad', anchor=xt.Frame(), contacts=dict(s=0.),
                        feet_local_m=[(0., 0., 0.)])
    with pytest.raises(ValueError, match='lengths must match'):
        mech.new_girder('bad', anchor=xt.Frame(), contacts=dict(x=[0., 1.], s=[0., 1., 2.]))
    with pytest.raises(ValueError, match='named x, y and s'):
        mech.new_girder('bad', anchor=xt.Frame(), contacts=dict(z=1.))


@pytest.mark.parametrize('waveform', [
    xt.mechanics.Harmonic(amplitude=.8e-6, frequency_hz=10.),
    xt.mechanics.Spectrum(amplitude=[.8e-6], frequency_hz=[10.]),
])
def test_support_motion_from_point_collinear_and_noncollinear_contacts(waveform):
    """One ground field supplies point tilt, chord rotation and full contact fit."""
    mech = xt.Environment().mechanics
    feet = [(-.3, 0., -.9), (.3, 0., -.9), (-.3, 0., .9), (.3, 0., .9)]
    mech.new_girder('stand', anchor=xt.Frame())
    mech.new_girder('pillars', anchor=xt.Frame(),
                    feet_local_m=[(0., 0., -.9), (0., 0., .9)])
    mech.new_girder('table', anchor=xt.Frame(), feet_local_m=feet)
    ground = xt.mechanics.PlaneWave(
        source=waveform, direction=(1., 0., 1.), speed_m_s=35.)
    times = np.linspace(0., .2, 101)
    motion, residual = mech.compute_support_motion(
        ground, targets=['stand', 'pillars', 'table'], time_s=times)

    k = 2 * np.pi * 10 / (35 * np.sqrt(2))
    slope = -.8e-6 * k * np.cos(2 * np.pi * 10 * times)
    np.testing.assert_allclose(motion.values[:, 0, 3], slope, atol=1e-21)
    np.testing.assert_allclose(motion.values[:, 0, 5], slope, atol=1e-21)
    np.testing.assert_allclose(motion.values[:, 1, 3], slope * np.sinc(k*.9/np.pi),
                               atol=1e-21)
    np.testing.assert_allclose(motion.values[:, 1, 5], slope * np.cos(k*.9),
                               atol=1e-21)
    assert residual[:, 0].max() < 1e-20
    # A change in the contact separation at second order cannot be matched by
    # a finite rigid body, even when its first-order vertical fit is exact.
    assert residual[:, 1].max() < 1e-12
    assert residual[:, 2].max() > .1e-6
    field = xt.mechanics.sample_field(ground, time_s=times, positions_m=feet)
    fitted, reference_residual = field.fit_rigid_bodies(
        frames=[xt.Frame()], feet_local_m=feet)
    np.testing.assert_allclose(motion.values[:, 2], fitted.values[:, 0], atol=1e-12)
    np.testing.assert_allclose(residual[:, 2], reference_residual[:, 0], atol=1e-12)


def test_support_motion_joint_sampling_and_explicit_missing_tilt_policy():
    """Coincident receivers are sampled once in first-occurrence order."""
    mech = xt.Environment().mechanics
    mech.new_girder('a', anchor=xt.Frame.from_survey_angles(Z=2.))
    mech.new_girder('b', anchor=xt.Frame.from_survey_angles(Z=1.))
    mech.new_girder('c', anchor=xt.Frame.from_survey_angles(Z=2.),
                    feet_local_m=[(0., 0., 0.)] * 4)

    class Ground:
        frame = 'body_local'

        def evaluate(self, time_s, positions_m):
            np.testing.assert_array_equal(positions_m, [[0., 0., 2.], [0., 0., 1.]])
            return np.broadcast_to([1e-6, 2e-6], (len(time_s), 2))

    ground = Ground()
    motion, residual = mech.compute_support_motion(
        ground, targets=['a', 'b', 'c'], time_s=[0., 1.])
    np.testing.assert_array_equal(motion.values[0, :, 1], [1e-6, 2e-6, 1e-6])
    assert not np.any(motion.values[..., 3:])
    assert not np.any(residual)
    with pytest.raises(ValueError, match='does not supply floor tilt'):
        mech.compute_support_motion(ground, targets=['a', 'b', 'c'],
                                    time_s=[0., 1.], floor_tilt='required')
    with pytest.raises(ValueError, match='max_memory_bytes'):
        mech.compute_support_motion(ground, targets=['a', 'b', 'c'],
                                    time_s=[0., 1.], max_memory_bytes=100)


def test_support_motion_floor_tilt_in_rotated_frame_with_offset_contact():
    """A known floor tilt rotates about the physical contact, not the body anchor."""
    mech = xt.Environment().mechanics
    body = mech.new_girder('stand', anchor=xt.Frame.from_survey_angles(theta=.4),
                           feet_local_m=[(0., -.5, 0.)])
    ground = xt.mechanics.PlaneWave(
        amplitude=1e-6, frequency_hz=10., direction=(1., 0., 0.), speed_m_s=30.)
    times = [0., .025]
    motion, residual = mech.compute_support_motion(
        ground, targets='stand', time_s=times, floor_tilt='required')
    world_tilt = ground.evaluate_floor_tilt(times, body.nominal_feet_m)[:, 0]
    local_tilt = world_tilt @ body.nominal_frame.matrix[:3, :3]
    expected_translation = np.array([
        np.array([0., -.5, 0.])
        - xt.Frame.from_survey_angles(phi=-omega[0], theta=omega[1],
                                     psi=omega[2]).matrix[:3, :3] @ [0., -.5, 0.]
        for omega in local_tilt
    ])
    expected_translation[:, 1] += [0., 1e-6]
    np.testing.assert_allclose(motion.values[:, 0, :3], expected_translation, atol=1e-16)
    np.testing.assert_allclose(motion.values[:, 0, 3:], local_tilt * [-1., 1., 1.],
                               atol=1e-21)
    assert residual.max() < 1e-21
    fixed, _ = mech.compute_support_motion(
        ground, targets='stand', time_s=times, floor_tilt='ignore')
    assert not np.any(fixed.values[..., 3:])


def test_rectangular_contact_response_matches_rigid_force_balance_and_replays():
    times = np.arange(256) / 256
    frequency = np.fft.rfftfreq(len(times), times[1] - times[0])
    feet = np.array([[-.3, -.5, -.5], [.3, -.5, -.5],
                     [-.3, -.5, .5], [.3, -.5, .5]])
    pattern = np.array([1., -1., -1., 1.]) * 1e-9
    field_values = np.zeros((len(times), 4, 3))
    field_values[..., 1] = np.cos(2 * np.pi * 10 * times)[:, None] * pattern
    field = xt.mechanics.FieldMotion(times, feet, field_values)
    fitted, residual = field.fit_rigid_bodies(frames=[xt.Frame()], feet_local_m=feet)
    # Adding nm displacements to the metre-scale contact geometry introduces
    # ordinary fit roundoff. This is still six orders below the loaded output.
    assert np.max(np.abs(fitted.values)) < 1e-16
    assert residual.max() > .9e-9

    # Three permitted rigid DOFs [Y, survey pitch, roll]; the other DOFs are
    # constrained in this stated model. No girder deformation is introduced.
    contact = np.column_stack([np.ones(4), feet[:, 2], feet[:, 0]])
    stiffness = np.array([2., 1., 1., 1.]) * 1e6
    damping = np.array([1., 2., 1., 1.]) * 2000
    mass = np.diag([500., 100., 20.])
    omega = 2 * np.pi * frequency
    impedance = stiffness + 1j * omega[:, None] * damping
    dynamic = (np.einsum('ji,fj,jk->fik', contact, impedance, contact)
               - omega[:, None, None]**2 * mass)
    loaded = np.linalg.solve(dynamic, contact.T[None] * impedance[:, None])
    matrix = np.zeros((len(frequency), 6, 12), dtype=complex)
    for index, coordinate in enumerate((1, 3, 5)):
        matrix[:, coordinate, 1::3] = loaded[:, index]
    transfer = xt.mechanics.TabulatedResponse(frequency, matrix)

    # Inputs are foot-major XYZ displacements, in the declared common axes.
    output = transfer.apply(field.values.reshape(len(times), 1, 12), times)
    expected_q = np.linalg.solve(dynamic[10], contact.T @ (impedance[10] * pattern))
    expected = np.zeros((len(times), 1, 6))
    for index, coordinate in enumerate((1, 3, 5)):
        expected[:, 0, coordinate] = np.real(
            expected_q[index] * np.exp(2j * np.pi * 10 * times))
    np.testing.assert_allclose(output, expected, rtol=2e-13, atol=1e-23)
    assert np.max(np.abs(output)) > 1e-10

    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=.5, k1=.2, shift_x=.001)
    line = env.new_line(name='line', components=['q'])
    line.mechanics.new_girder('g', elements=['q'], anchor=xt.Frame())
    env.mechanics.add_source('loaded_contacts', xt.mechanics.RigidMotion(
        times, output, target_names=['g']), targets=['g'], reference='absolute')
    # At an exact record sample the supplied loaded pose is preserved.
    table = env.mechanics.get_table(time_s=times[7])
    assert table['dynamic_Y', 'g'] == pytest.approx(expected[7, 0, 1], abs=1e-23)
    env.mechanics.apply(time_s=times[7])
    env.mechanics.clear()
    assert line['q'].shift_x == .001


def test_rectangular_response_retains_leading_batch_axes_and_output_order():
    times = np.arange(32) / 32
    values = np.zeros((len(times), 2, 3, 4))
    values[..., 0] = np.cos(2 * np.pi * 3 * times)[:, None, None]
    values[..., 3] = np.sin(2 * np.pi * 5 * times)[:, None, None]
    matrix = np.array([[2., 0., 0., -1.], [0., 0., 0., 3.]])
    transfer = xt.mechanics.TabulatedResponse([0., 16.], [matrix, matrix])
    actual = transfer.apply(values, times)
    assert actual.shape == (len(times), 2, 3, 2)
    np.testing.assert_allclose(actual, np.einsum('ij,t...j->t...i', matrix, values), atol=1e-14)


def test_rectangular_response_checks_input_channels_and_real_endpoints():
    times = np.arange(16, dtype=float)
    transfer = xt.mechanics.TabulatedResponse([0., .5], np.ones((2, 6, 12)))
    with pytest.raises(ValueError, match='matching the input'):
        transfer.apply(np.zeros((16, 1, 6)), times)
    with pytest.raises(ValueError, match='matching the input'):
        transfer.apply(np.zeros(16), times)
    values = np.ones((16, 1, 12))
    matrix = np.ones((2, 6, 12), dtype=complex)
    matrix[0] *= 1j
    with pytest.raises(ValueError, match='DC/Nyquist'):
        xt.mechanics.TabulatedResponse([0., .5], matrix).apply(values, times)

    class EmptyInputResponse(xt.mechanics.responses.FrequencyResponse):
        def evaluate(self, frequency_hz):
            return np.zeros((len(frequency_hz), 6, 0))

    with pytest.raises(ValueError, match='matching the input'):
        EmptyInputResponse().apply(np.zeros((16, 0)), times)


def test_world_contact_channels_need_an_explicit_body_basis_response():
    times = np.arange(64) / 64
    feet = np.array([[-.3, -.5, -.5], [.3, -.5, -.5],
                     [-.3, -.5, .5], [.3, -.5, .5]])
    frame = xt.Frame.from_survey_angles(X=12., Y=-4., Z=8., phi=.2, theta=.7, psi=-.3)
    local = np.zeros((len(times), 4, 3))
    local[..., 1] = np.cos(2 * np.pi * 5 * times)[:, None] * np.array([1., 2., 4., 8.]) * 1e-9
    local[..., 0] = np.sin(2 * np.pi * 3 * times)[:, None] * 2e-9
    world = xt.mechanics.FieldMotion(times, feet @ frame.E_matrix.T + frame.XYZ,
                                     local @ frame.E_matrix.T)
    local_map = np.zeros((6, 12))
    local_map[1, 1::3] = .25
    local_map[3, 1::3] = feet[:, 2] / np.sum(feet[:, 2]**2)
    local_map[5, 1::3] = feet[:, 0] / np.sum(feet[:, 0]**2)
    # FieldMotion stores WORLD XYZ. These supplied coefficients produce local
    # rigid coordinates, so each ordered contact needs a world-to-body change.
    world_map = local_map @ np.kron(np.eye(4), frame.E_matrix.T)
    transfer = xt.mechanics.TabulatedResponse([0., 32.], [world_map, world_map])
    actual = transfer.apply(world.values.reshape(len(times), 1, 12), times)
    expected = np.einsum('ij,tj->ti', local_map, local.reshape(len(times), 12))
    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-23, rtol=3e-14)
    wrong_basis = xt.mechanics.TabulatedResponse([0., 32.], [local_map, local_map])
    wrong = wrong_basis.apply(world.values.reshape(len(times), 1, 12), times)
    assert np.max(np.abs(wrong[:, 0] - expected)) > 1e-10


@pytest.mark.parametrize('shape', [(2, 0, 12), (2, 6, 0), (2, 6), (2, 6, 12, 1)])
def test_empty_or_ambiguous_response_axes_are_rejected(shape):
    with pytest.raises(ValueError, match='response'):
        xt.mechanics.TabulatedResponse([0., 1.], np.zeros(shape))


def test_bulk_connections_distinguish_ground_from_body_and_preserve_instances():
    """Bulk ownership is pairwise, independently replaceable and serializable."""
    mech = xt.Environment().mechanics
    roots = mech.new_bodies({
        'ground': dict(anchor=xt.Frame.from_survey_angles(Y=1.)),
        'g2': dict(anchor=xt.Frame.from_survey_angles(Y=1., Z=5.)),
        'free': dict(anchor=xt.Frame()),
        'q1': dict(parent='ground', mount=(0., .3, .4)),
        'q2': dict(parent='g2', mount=(0., .3, -.4)),
    })
    mech.connect(['ground', 'g2'], mech.ground, name='feet',
                 points=[(0., -1., -1.), (0., -1., 1.)])
    mech.connect(['q1', 'q2'], ['ground', 'g2'], name='mount', points=(0., -.2, 0.),
                 constraint='clamped')
    table = mech.get_contact_table()
    assert list(table.rows.match(body='q1').to) == ['ground']
    assert list(table.rows.match(body='q1').to_kind) == ['body']
    assert list(table.rows.match(body='ground').to_kind) == ['ground', 'ground']
    np.testing.assert_allclose(table.rows.match(body='q1').to_y, [.1])
    np.testing.assert_allclose(table.rows.match(body='q1').to_s, [.4])
    before = roots['g2'].feet_local_m.copy()
    mech.connect('ground', mech.ground, name='feet', points=(0., -1., 0.), replace=True)
    np.testing.assert_array_equal(roots['g2'].feet_local_m, before)
    assert roots['ground'].feet_local_m.shape == (1, 3)
    assert roots['free'].feet_local_m is None

    copied = xt.Environment().mechanics
    copied.from_dict(mech.to_dict())
    left, right = mech.get_contact_table(), copied.get_contact_table()
    for column in left._col_names:
        np.testing.assert_array_equal(left[column], right[column])
    assert mech.ground is not copied.ground


def test_connection_batch_rejection_is_atomic_and_non_fit_is_not_a_solver():
    """An invalid counterpart or an unsolved constraint cannot silently fit."""
    env = xt.Environment()
    mech = env.mechanics
    mech.new_girder('support', anchor=xt.Frame())
    mech.new_girder('free', anchor=xt.Frame())
    mech.new_body('magnet', parent='support', mount=(0., .2, 0.))
    mech.new_body('free_magnet', parent='free', mount=(0., .2, 0.))
    revision = mech._revision
    with pytest.raises(ValueError, match='root'):
        mech.connect(['support', 'magnet'], mech.ground)
    assert mech._revision == revision
    assert mech['support'].feet_local_m is None
    with pytest.raises(ValueError, match='opposing'):
        mech.connect('support', None)
    other = xt.Environment()
    with pytest.raises(ValueError, match='Unknown connection body'):
        mech.connect('support', other.mechanics.ground)
    with pytest.raises(ValueError, match='axis'):
        mech.connect('support', mech.ground, constraint='hinge')
    mech.connect('support', mech.ground, constraint='hinge', axis=(0., 0., 2.))
    np.testing.assert_array_equal(mech['support'].get_contact_table().axis_s, [1.])
    wave = xt.mechanics.PlaneWave(
        source=xt.mechanics.Harmonic(amplitude=1e-6, frequency_hz=10.),
        direction=(0., 0., 1.), speed_m_s=30., polarization=(0., 1., 0.))
    with pytest.raises(ValueError, match='supplied mechanical response'):
        mech.compute_support_motion(wave, time_s=[0., .01])
    mech.connect('support', mech.ground, name='contact', replace=True)
    motion, _ = mech.compute_support_motion(wave, time_s=[0., .01])
    assert motion.target_names == ('support',)
    mech.add_source('ground_motion', motion, targets=motion.target_names)
    poses = mech.get_body_poses(time_s=.01)
    assert poses['free'].Y == 0.
    assert poses['free_magnet'].Y == .2


def test_connection_from_element_anchor_uses_nominal_survey():
    """Survey reference can differ from the body's physical anchor."""
    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=2.)
    line = env.new_line(name='line', components=['q'])
    support = line.mechanics.new_girder('g', at='q@center', anchor_offset=(0., -.5, 0.))
    line.mechanics.connect(support, line.mechanics.ground, from_='q@start', points=(0., -1., 0.))
    table = support.get_contact_table()
    np.testing.assert_allclose([table.y[0], table.s[0]], [-.5, -1.])
    np.testing.assert_allclose([table.Y[0], table.Z[0]], [-1., 0.])


def test_connection_points_accept_triples_or_named_coordinate_columns():
    """Row-oriented points and named columns describe the same 3D geometry."""
    env = xt.Environment()
    mech = env.mechanics
    origins = mech.new_girders({name: dict(anchor=(0., .5, 0.))
                                for name in ('triples', 'columns', 'table')})
    points = [(-.3, -.5, -.9), (.3, -.5, .9)]
    columns = dict(x=[-.3, .3], y=-.5, s=[-.9, .9])
    mech.connect('triples', mech.ground, points=points)
    mech.connect('columns', mech.ground, points=columns)
    mech.connect('table', mech.ground, points=xt.Table(data=dict(
        name=np.array(['foot1', 'foot2']), x=np.array([-.3, .3]),
        y=np.array([-.5, -.5]), s=np.array([-.9, .9]))))
    for body in origins.values():
        np.testing.assert_array_equal(body.feet_local_m, points)
    with pytest.raises(ValueError, match='three-dimensional'):
        mech.connect('triples', mech.ground, points=[-.3, .3], replace=True)
    np.testing.assert_array_equal(origins['triples'].feet_local_m, points)
