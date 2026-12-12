"""Body datum placement: one reference-path centre, at and offset."""
import numpy as np
import pytest

import xtrack as xt


def bend_line(rot_s_rad=0.):
    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=.4)
    env.new('d', xt.Drift, length=.6)
    env.new('b', xt.Bend, length=2., angle=.2, rot_s_rad=rot_s_rad)
    env.new('m', xt.Marker)
    line = env.new_line(components=['q', 'd', 'b', 'm', 'd'])
    return env, line


def test_straight_span_keeps_chord_midpoint_with_entrance_axes():
    env, line = bend_line()
    body = line.mechanics.new_girder('g', elements=['q'])
    survey = line.survey(include_element_frames=True)
    start = survey.get_frame('q', which='ref_start')
    end = survey.get_frame('q', which='ref_end')
    np.testing.assert_array_equal(body.nominal_frame.XYZ, .5 * (start.XYZ + end.XYZ))
    np.testing.assert_array_equal(body.nominal_frame.E_matrix, start.E_matrix)


@pytest.mark.parametrize('rot_s_rad', [0., .15])
def test_curved_centre_is_one_reference_path_frame(rot_s_rad):
    env, line = bend_line(rot_s_rad)
    survey = line.survey(include_element_frames=True)
    aperture = line.copy()
    expected = survey.get_frame('b', which='ref_start') @ xt.Frame(
        aperture.aperture._get_anchor_transform('b', 'center'))
    default = line.mechanics.new_girder('default', elements=['b'])
    named = env.mechanics.new_girder('named', at='b@centre', line=line)
    position = env.mechanics.new_girder('position', at=2., line=line)
    for body in (default, named, position):
        np.testing.assert_allclose(body.nominal_frame.matrix, expected.matrix,
                                   atol=2e-15, rtol=0)


def test_span_centre_in_a_gap_after_a_bend_follows_the_path():
    env, line = bend_line()
    body = line.mechanics.new_girder('g', elements=['b', 'q'])
    # The span runs across the drift from s = 0 to the bend exit at 3.0 m;
    # its centre 1.5 m is 0.5 m into the bend.
    survey = line.survey(include_element_frames=True)
    expected = survey.get_frame('b', which='ref_start').copy().arc(
        length=.5, angle=.2 * .5 / 2.)
    np.testing.assert_allclose(body.nominal_frame.matrix, expected.matrix,
                               atol=2e-15, rtol=0)


def test_zero_length_span_uses_the_entrance_frame():
    env, line = bend_line()
    body = line.mechanics.new_girder('g', at='m@centre')
    survey = line.survey(include_element_frames=True)
    np.testing.assert_array_equal(body.nominal_frame.matrix,
                                  survey.get_frame('m', which='ref_start').matrix)


def test_position_outside_the_line_and_bare_names_are_rejected():
    env, line = bend_line()
    for at in (-.1, 10., 'q', (0., 0., 1.), np.nan, True):
        with pytest.raises(ValueError):
            line.mechanics.new_girder('g', at=at)
    assert not env.mechanics.bodies


@pytest.mark.parametrize('placement', [
    {'at': 'q@centre'}, {'elements': ['q']}, {'rigid_section': ('q', 'q')},
])
def test_failed_body_construction_leaves_reference_unbound(placement):
    """An invalid definition must not capture the line's survey placement."""
    env, line = bend_line()
    names = list(line.element_names)
    with pytest.raises(ValueError, match='body kind'):
        line.mechanics.new_body('invalid', kind='', **placement)
    assert not env.mechanics.bodies
    assert list(line.element_names) == names
    reference = xt.Frame.from_survey_angles(Y=.5)
    line.mechanics.set_reference_frame(reference)
    body = line.mechanics.new_body('valid', **placement)
    assert body.nominal_frame.Y == pytest.approx(.5)
    with pytest.raises(ValueError, match='before placing or attaching'):
        line.mechanics.set_reference_frame(xt.Frame())


def test_parent_placement_is_the_default_for_unattached_children():
    env, line = bend_line()
    girder = line.mechanics.new_girder('g', elements=['b'])
    offset = xt.Frame.from_survey_angles(X=.1, Y=.4, Z=.2, psi=.01)
    implicit = env.mechanics.new_body('port', parent=girder, offset=offset)
    explicit = line.mechanics.new_body('magnet', parent=girder, at='parent',
                                       offset=offset, elements=['q'])
    expected = (girder.nominal_frame @ offset).matrix
    np.testing.assert_array_equal(implicit.nominal_frame.matrix, expected)
    np.testing.assert_array_equal(explicit.nominal_frame.matrix, expected)
    with pytest.raises(ValueError, match="requires a parent"):
        env.mechanics.new_body('orphan', at='parent')
    with pytest.raises(ValueError, match='specify at'):
        env.mechanics.new_body('nowhere')


def test_world_columns_match_per_row_frames():
    angles = dict(X=[1., -2.], Y=[-.5, .3], Z=[10., 20.],
                  theta=[.1, -.2], phi=[.01, 0.], psi=[0., .03])
    env = xt.Environment()
    table = xt.Table(dict(name=np.array(['a', 'b']),
                          **{key: np.array(value) for key, value in angles.items()}))
    bodies = env.mechanics.new_girders(table)
    for index, name in enumerate(('a', 'b')):
        expected = xt.Frame.from_survey_angles(
            **{key: value[index] for key, value in angles.items()})
        np.testing.assert_array_equal(bodies[name].nominal_frame.matrix, expected.matrix)
    partial = xt.Table(dict(name=np.array(['c']), X=np.array([0.]), Y=np.array([0.]),
                            Z=np.array([0.]), theta=np.array([.1])))
    with pytest.raises(ValueError, match='all or none'):
        env.mechanics.new_girders(partial)


def test_survey_centre_shortcut_matches_the_construction_datum_on_a_bend():
    env, line = bend_line(.15)
    line.mechanics.new_girder('g', elements=['b'])
    mech = env.mechanics
    expected = xt.mechanics.InstallationErrors('g', [[.001, -.002, .003, .003, .002, -.001]])
    expected.apply(mech)
    measured = mech.get_body_poses()['g']
    survey = dict(name=['g'], **{key: [getattr(measured, key)]
                  for key in ('X', 'Y', 'Z', 'phi', 'theta', 'psi')})
    mech.reset_installation_errors()
    recovered = mech.installation_errors_from_survey(survey, survey_at='centre')
    np.testing.assert_allclose(recovered.values, expected.values, atol=2e-14, rtol=0)


def test_ring_span_midpoint_is_invariant_under_cycling():
    """A unique short span retains its physical reference across the origin."""
    def make_ring():
        env = xt.Environment()
        env.new('b', xt.Bend, length=1., angle=np.pi / 2)
        for index in range(4):
            env.new(f'q{index}', xt.Quadrupole, length=.4)
        return env.new_line(components=[name for index in range(4)
                            for name in (f'q{index}', 'b')])

    nominal = make_ring()
    survey = nominal.survey(include_element_frames=True)
    expected = nominal.mechanics.new_girder('g', elements=['q3', 'q0'])
    for first in ('q0', 'q1', 'q2', 'q3'):
        cycled = make_ring()
        cycled.cycle(first, inplace=True)
        cycled.mechanics.set_reference_frame(survey.get_frame(first, which='ref_start'))
        body = cycled.mechanics.new_girder('g', elements=['q3', 'q0'])
        np.testing.assert_allclose(body.nominal_frame.matrix, expected.nominal_frame.matrix,
                                   atol=2e-14, rtol=0)


def test_ambiguous_ring_span_needs_an_explicit_at():
    env = xt.Environment()
    env.new('b', xt.Bend, length=1., angle=np.pi / 2)
    for index in range(4):
        env.new(f'q{index}', xt.Quadrupole, length=.4)
    ring = env.new_line(components=[name for index in range(4) for name in (f'q{index}', 'b')])
    line_mech = ring.mechanics
    with pytest.raises(ValueError, match='ambiguous circular span'):
        line_mech.new_girder('ambiguous', elements=['q0', 'q2'])
    assert not env.mechanics.bodies
    line_mech.new_girder('explicit', elements=['q0', 'q2'], at='q0@start')
    # An open line has no origin to cross.
    env = xt.Environment()
    env.new('q0', xt.Quadrupole, length=.4)
    env.new('q1', xt.Quadrupole, length=.4)
    env.new('d', xt.Drift, length=1.)
    open_line = env.new_line(components=['q0', 'd', 'd', 'd', 'q1'])
    open_line.mechanics.new_girder('long', elements=['q0', 'q1'])


def cycle_ring(*, closure_offset=0., build=True):
    env = xt.Environment()
    env.new('b', xt.Bend, length=1., angle=np.pi / 2)
    for index in range(4):
        length = .4 + (closure_offset if index == 3 else 0.)
        env.new(f'q{index}', xt.Quadrupole, length=length, k1=.01)
    line = env.new_line(name='ring', components=[
        name for index in range(4) for name in (f'q{index}', 'b')])
    line.set_particle_ref('proton', p0c=7e12)
    if build:
        line.build_tracker()
    return env, line


def cycle_fields(line):
    from xtrack.mechanics.runtime import FIELDS
    return np.array([[getattr(line[name], field) for field in FIELDS]
                     for name in ('q1', 'q2')])


@pytest.mark.parametrize('first', ['q1', 'q2', 'q3'])
def test_cycling_a_ring_keeps_world_frames(first):
    env, line = cycle_ring()
    datum = env.mechanics.new_girder('datum', at='q2@centre', line=line)
    line.mechanics.new_girder('g', elements=['q1', 'q2'])
    rigid = np.zeros((2, 1, 6))
    rigid[:, 0] = [2e-6, -1e-6, 3e-6, 4e-6, -5e-6, 6e-6]
    env.mechanics.add_source('tilt', xt.mechanics.RigidMotion([0., 1e3], rigid), targets='g')
    line.mechanics.enable_vibrations()
    line.track(line.build_particles(), num_turns=1)
    expected = cycle_fields(line)
    assert np.count_nonzero(expected) > 10
    _, fresh = cycle_ring()
    later = fresh.mechanics.new_girder('later', elements=['q3']).nominal_frame.matrix

    line.cycle(first)
    again = env.mechanics.new_girder('again', at='q2@centre', line=line)
    np.testing.assert_allclose(again.nominal_frame.matrix, datum.nominal_frame.matrix,
                               atol=1e-14, rtol=0)
    np.testing.assert_allclose(line.mechanics.new_girder('later', elements=['q3'])
                               .nominal_frame.matrix, later, atol=1e-14, rtol=0)
    line.track(line.build_particles(), num_turns=1)
    assert line.mechanics._runtime is not None
    np.testing.assert_allclose(cycle_fields(line), expected, atol=1e-20, rtol=1e-12)


def test_cycling_after_placement_alone_keeps_the_datum():
    env, line = cycle_ring()
    datum = env.mechanics.new_girder('datum', at='q2@centre', line=line)
    with pytest.raises(ValueError, match='before placing or attaching'):
        line.mechanics.set_reference_frame(xt.Frame())
    line.cycle('q1')
    again = env.mechanics.new_girder('again', at='q2@centre', line=line)
    np.testing.assert_allclose(again.nominal_frame.matrix, datum.nominal_frame.matrix,
                               atol=1e-14, rtol=0)


def test_cycling_an_open_line_after_placement_is_rejected():
    env = xt.Environment()
    env.new('q0', xt.Quadrupole, length=.4)
    env.new('q1', xt.Quadrupole, length=.4)
    line = env.new_line(components=['q0', 'q1'])
    env.mechanics.new_girder('datum', at='q1@centre', line=line)
    line.cycle('q1')
    with pytest.raises(ValueError, match='Line sequence changed'):
        env.mechanics.new_girder('again', at='q1@centre', line=line)


def test_saved_placement_keeps_its_sequence_through_a_later_cycle():
    env, line = cycle_ring()
    datum = env.mechanics.new_girder('datum', at='q2@centre', line=line)
    copied = xt.Environment.from_dict(env.to_dict())
    ring = copied.lines['ring']
    assert ring.mechanics._element_names == tuple(line.element_names)
    ring.cycle('q3')
    again = copied.mechanics.new_girder('again', at='q2@centre', line=ring)
    np.testing.assert_allclose(again.nominal_frame.matrix, datum.nominal_frame.matrix,
                               atol=1e-14, rtol=0)


@pytest.mark.parametrize('legacy', [False, True])
def test_saved_attachments_follow_a_ring_cycle_with_closure_error(legacy):
    # The normal closed-ring criterion admits this small closure residual.
    design, line = cycle_ring(closure_offset=1e-4, build=False)
    line.build_tracker(compile=False)
    body = line.mechanics.new_girder('g', elements=['q0', 'q3'])
    body.installation.rot_x_rad = .001
    design.mechanics.apply()
    old_pose = {name: pose.matrix for name, pose in line.mechanics.get_element_poses().items()}
    data = design.mechanics.to_dict()
    if legacy:
        del data['lines'][0]['reference_geometry_digest']

    machine, cycled = cycle_ring(closure_offset=1e-4, build=False)
    cycled.cycle('q3')
    cycled.build_tracker(compile=False)
    machine.mechanics.from_dict(data)
    machine.mechanics.apply()
    for name, pose in cycled.mechanics.get_element_poses().items():
        np.testing.assert_allclose(pose.matrix, old_pose[name], atol=1e-14, rtol=0.)
    # Saving after following the cycle preserves the original physical frames.
    settled = machine.to_dict()
    if legacy:
        del settled['mechanics']['lines'][0]['reference_geometry_digest']
    restored = xt.Environment.from_dict(settled, with_progress=False)
    restored.mechanics.apply()
    for name, pose in restored.ring.mechanics.get_element_poses().items():
        np.testing.assert_allclose(pose.matrix, old_pose[name], atol=1e-14, rtol=0.)


@pytest.mark.parametrize('point, face', [('start', 'q3@start'), ('end', 'q0@end')])
def test_span_ends_follow_the_arc_across_the_ring_origin(point, face):
    env, line = cycle_ring()
    line.mechanics.new_girder('g', elements=['q3', 'q0'])
    survey = dict(name=['g'], X=[.1], Y=[.2], Z=[.3])
    shortcut = env.mechanics.installation_errors_from_survey(survey, survey_at=point)
    explicit = env.mechanics.installation_errors_from_survey(survey, survey_at=face)
    np.testing.assert_array_equal(shortcut.values, explicit.values)
