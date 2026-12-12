import numpy as np
import pytest

import xtrack as xt


def test_installation_cases_replace_only_named_bodies():
    """Partial cases preserve other bodies and replace all selected coordinates."""
    mech = xt.Environment().mechanics
    girder = mech.new_girder('girder', at=xt.Frame())
    magnet = mech.new_body('magnet', parent=girder, offset=xt.Frame().translate_s(1.))
    girder.shift_y = 1e-6
    xt.mechanics.InstallationErrors('girder', [[0., 2e-6, 0., 0., 0., 0.]]).apply(mech)
    first = xt.mechanics.InstallationErrors('magnet', [[0., .3e-6, 0., 0., 0., .01]])
    second = xt.mechanics.InstallationErrors('magnet', [[0., .7e-6, 0., 0., 0., 0.]])
    first.apply(mech)
    assert mech.get_body_poses()['magnet'].Y == pytest.approx(3.3e-6)
    retained = magnet.installation
    second.apply(mech)
    assert magnet.installation is retained
    assert girder.installation.shift_y == 2e-6
    assert magnet.installation.shift_y == .7e-6
    assert magnet.installation.rot_s_rad == 0.
    assert mech.get_body_poses()['magnet'].Y == pytest.approx(3.7e-6)
    second.apply(mech)
    assert mech.get_body_poses()['magnet'].Y == pytest.approx(3.7e-6)


def test_installation_case_does_not_modify_shared_input_offset():
    mech = xt.Environment().mechanics
    first = mech.new_body('first', at=xt.Frame())
    second = mech.new_body('second', at=xt.Frame())
    other = mech.new_body('other', at=xt.Frame())
    shared = xt.mechanics.RigidOffset(shift_y=1e-6)
    first.installation = second.installation = other.installation = shared
    xt.mechanics.InstallationErrors(
        ('first', 'second'), [[0., 2e-6, 0., 0., 0., 0.], [0., 3e-6, 0., 0., 0., 0.]]
    ).apply(mech)
    assert first.installation.shift_y == 2e-6
    assert second.installation.shift_y == 3e-6
    assert other.installation.shift_y == shared.shift_y == 1e-6


@pytest.mark.parametrize('use_fiducials', [False, True])
def test_survey_installation_round_trip_with_nested_mounts(use_fiducials):
    """Absolute poses resolve selected parents first and preserve other mounts."""
    mech = xt.Environment().mechanics
    girder = mech.new_girder('girder', at=xt.Frame.from_survey_angles(
        X=12., Y=.5, Z=30., theta=.3, phi=.1, psi=-.2))
    mount = mech.new_body('mount', parent=girder, offset=xt.Frame.from_survey_angles(
        X=.2, Y=.4, Z=1.2, theta=-.1, psi=.15))
    magnet = mech.new_body('magnet', parent=mount, offset=xt.Frame.from_survey_angles(
        Y=.2, Z=.1, phi=.08))
    girder.rot_s_rad = .02
    magnet.shift_x = .003
    mount.installation.shift_y = .0002
    expected = xt.mechanics.InstallationErrors(
        ('magnet', 'girder'),
        [[.0001, -.0002, .0003, .002, .001, -.003],
         [-.001, .002, .003, -.01, .02, .03]])
    expected.apply(mech)
    poses = mech.get_body_poses()
    survey_at = None
    measured = poses
    if use_fiducials:
        survey_at = {
            'girder': xt.Frame.from_survey_angles(Y=.15, Z=-.8, theta=.2),
            'magnet': xt.Frame.from_survey_angles(X=.1, Z=-.3, phi=.05, psi=.08),
        }
        measured = {name: poses[name] @ survey_at[name] for name in expected.names}
    survey = xt.Table(dict(
        name=np.array(expected.names),
        **{column: np.array([getattr(measured[name], column)
                            for name in expected.names])
           for column in ('X', 'Y', 'Z', 'phi', 'theta', 'psi')}))

    girder.installation = xt.mechanics.RigidOffset(shift_x=.02)
    magnet.installation = xt.mechanics.RigidOffset(shift_y=-.02)

    class Unsampled:
        def evaluate(self, **kwargs):
            raise AssertionError('Static survey import must not evaluate sources')

    mech.add_source('noise', Unsampled(), targets='girder')
    recovered = mech.installation_errors_from_survey(survey, survey_at=survey_at)
    np.testing.assert_allclose(recovered.values, expected.values, atol=2e-14, rtol=0)
    assert girder.installation.shift_x == .02
    assert magnet.installation.shift_y == -.02

    recovered.apply(mech)
    actual = mech.get_body_poses(disabled_sources=['noise'])
    for name in ('girder', 'mount', 'magnet'):
        np.testing.assert_allclose(actual[name].matrix, poses[name].matrix,
                                   atol=2e-14, rtol=0)


@pytest.mark.parametrize('use_fiducial', [False, True])
def test_position_only_survey_retains_carried_orientation(use_fiducial):
    """A position-only child survey must not cancel its parent's rotation."""
    mech = xt.Environment().mechanics
    girder = mech.new_girder('girder', at=xt.Frame.from_survey_angles(
        X=4., Y=2., Z=8., theta=.6, phi=.1))
    magnet = mech.new_body('magnet', parent=girder, offset=xt.Frame.from_survey_angles(
        Z=1.5, Y=.2, psi=.2))
    girder.installation.rot_x_rad = .03
    girder.installation.shift_y = .004
    magnet.rot_y_rad = .02
    carried = mech.get_body_poses()['magnet']
    local = np.array([.001, -.002, .003])
    target = carried.XYZ + carried.E_matrix @ local
    survey_at = xt.Frame.from_survey_angles(Y=.15, Z=-.3, theta=.2) if use_fiducial else None
    point = target + carried.E_matrix @ survey_at.XYZ if use_fiducial else target
    X, Y, Z = point
    magnet.installation.rot_s_rad = .1

    case = mech.installation_errors_from_survey(
        dict(name=['magnet'], X=[X], Y=[Y], Z=[Z]), survey_at=survey_at)
    np.testing.assert_allclose(case.values[0, :3], local, atol=2e-15, rtol=0)
    np.testing.assert_array_equal(case.values[0, 3:], 0.)
    case.apply(mech)
    actual = mech.get_body_poses()['magnet']
    np.testing.assert_allclose(actual.XYZ, target, atol=2e-15, rtol=0)
    np.testing.assert_allclose(actual.E_matrix, carried.E_matrix, atol=2e-15, rtol=0)
    assert girder.installation.rot_x_rad == .03


@pytest.mark.parametrize('updates', [
    dict(name=['unknown']),
    dict(name=['girder', 'girder'], X=[0., 0.], Y=[0., 0.], Z=[0., 0.]),
    dict(phi=[0.]),
    dict(X=[np.nan]),
    dict(Z=[[0.]]),
    dict(Y=[1j]),
])
def test_survey_installation_rejects_invalid_input_without_writes(updates):
    """Invalid world survey inputs are rejected before any static changes."""
    mech = xt.Environment().mechanics
    girder = mech.new_girder('girder', at=xt.Frame())
    girder.installation.shift_y = .02
    data = dict(name=['girder'], X=[0.], Y=[0.], Z=[0.])
    data.update(updates)

    with pytest.raises(ValueError):
        mech.installation_errors_from_survey(data)
    assert girder.installation.shift_y == .02


@pytest.mark.parametrize('anchor, station', [
    ('q1@start', 0.), (None, 1.), ('gap@centre', 1.), ('q2@end', 2.),
    ('q2@start', 1.5), ('q1@end', .5),
])
def test_composer_style_body_anchors(anchor, station):
    """The default span and element references resolve surveyed world frames."""
    env = xt.Environment()
    env.new('q1', xt.Quadrupole, length=.5)
    env.new('gap', xt.Drift, length=1.)
    env.new('q2', xt.Quadrupole, length=.5)
    line = env.new_line(components=['q1', 'gap', 'q2'])
    reference = xt.Frame.from_survey_angles(X=12., Y=.8, Z=30., theta=.3, psi=.1)
    line.mechanics.set_reference_frame(reference)
    girder = line.mechanics.new_girder('g', elements=['q2', 'q1'], at=anchor)
    expected = reference.copy().translate_s(station)
    np.testing.assert_allclose(girder.nominal_frame.matrix, expected.matrix,
                               atol=5e-15, rtol=0)


@pytest.mark.parametrize('survey_at, distance', [
    ('start', -.25), ('centre', 0.), ('end', .25), ('q@end', .25),
])
def test_survey_face_measurement_retains_center_anchor(survey_at, distance):
    """The reported measurement point is independent of the rotation pivot."""
    env = xt.Environment()
    env.new('q', xt.Quadrupole, length=.5)
    line = env.new_line(components=['q'])
    env.new('unused', xt.Drift, length=1.)
    unused_line = env.new_line(components=['unused'])
    unused_line.mechanics  # An unattached view must not affect anchor resolution.
    body = line.mechanics.new_girder('g', elements=['q'])
    mech = env.mechanics
    expected = xt.mechanics.InstallationErrors('g', [[.001, .002, -.003, .03, .02, -.01]])
    expected.apply(mech)
    measured = mech.get_body_poses()['g'] @ xt.Frame().translate_s(distance)
    survey = dict(name=['g'], **{key: [getattr(measured, key)]
                  for key in ('X', 'Y', 'Z', 'phi', 'theta', 'psi')})
    mech.reset_installation_errors()
    recovered = mech.installation_errors_from_survey(survey, survey_at=survey_at)
    np.testing.assert_allclose(recovered.values, expected.values, atol=2e-15, rtol=0)
    recovered.apply(mech)
    np.testing.assert_allclose(body.nominal_frame.XYZ, [0., 0., .25], atol=0, rtol=0)
    actual = mech.get_body_poses()['g'] @ xt.Frame().translate_s(distance)
    np.testing.assert_allclose(actual.matrix, measured.matrix, atol=2e-15, rtol=0)


def test_survey_face_shortcut_requires_known_span():
    mech = xt.Environment().mechanics
    mech.new_girder('g', at=xt.Frame())
    survey = dict(name=['g'], X=[0.], Y=[0.], Z=[0.])
    with pytest.raises(ValueError, match='explicit body-local measurement Frame'):
        mech.installation_errors_from_survey(survey, survey_at='start')


def test_same_face_measurement_with_different_rotation_anchors():
    """A measured face determines the same physical placement for either pivot."""
    measured = xt.Frame.from_survey_angles(
        X=.0001, Y=.0002, Z=.0003, phi=.02, theta=-.01, psi=.03)
    survey = dict(name=['g'], **{key: [getattr(measured, key)]
                  for key in ('X', 'Y', 'Z', 'phi', 'theta', 'psi')})
    for anchor in ('q@start', None, 'q@end'):
        env = xt.Environment()
        env.new('q', xt.Quadrupole, length=.5, shift_y=.2e-3)
        line = env.new_line(components=['q'])
        line.mechanics.new_girder('g', elements=['q'], at=anchor)
        mech = env.mechanics
        case = mech.installation_errors_from_survey(survey, survey_at='start')
        case.apply(mech)
        mech.apply()
        actual = line.survey(include_element_frames=True)
        expected = measured.copy().translate_y(.2e-3)
        np.testing.assert_allclose(
            actual.get_frame('q', which='elem_start').matrix, expected.matrix,
            atol=2e-15, rtol=0)
        np.testing.assert_allclose(
            actual.get_frame('q', which='elem_end').matrix,
            expected.translate_s(.5).matrix, atol=2e-15, rtol=0)


def test_shared_body_survey_point_requires_unambiguous_traversal():
    """A named element resolves a unique face on a bidirectional support."""
    env = xt.Environment()
    env.new('qf', xt.Quadrupole, length=.5)
    env.new('qb', xt.Quadrupole, length=.5)
    forward = env.new_line(name='forward', components=['qf'])
    backward = env.new_line(name='backward', components=['qb'])
    backward.mechanics.set_reference_frame(
        xt.Frame.from_survey_angles(Z=.5, theta=np.pi))
    mech = env.mechanics
    support = forward.mechanics.new_girder('g', elements=['qf'])
    backward.mechanics.attach(support, elements=['qb'])
    survey = dict(name=['g'], X=[0.], Y=[1e-6], Z=[0.])
    with pytest.raises(ValueError, match='explicit body-local measurement Frame'):
        mech.installation_errors_from_survey(survey, survey_at='start')
    case = mech.installation_errors_from_survey(survey, survey_at='qf@start')
    np.testing.assert_allclose(case.values, [[0., 1e-6, 0., 0., 0., 0.]],
                               atol=1e-15, rtol=0)


def test_installation_snapshot_patch_correction_and_reset():
    """Staged cases, sparse patches and reset leave the other layers intact."""
    mech = xt.Environment().mechanics
    g = mech.new_girder('g', at=xt.Frame())
    q = mech.new_body('q', parent=g, offset=xt.Frame().translate_s(1.))
    bpm = mech.new_body('bpm', parent=q, offset=xt.Frame().translate_s(.2))
    g.shift_y = .5e-6
    for name, dy, roll in [('g', 2e-6, 0.), ('q', .3e-6, 1e-5), ('bpm', -.4e-6, 0.)]:
        xt.mechanics.InstallationErrors(name, [[0., dy, 0., 0., 0., roll]]).apply(mech)
    mech.add_source('vibration', xt.mechanics.Harmonic(20e-9, 5.), targets='g')
    base = mech.get_installation_errors()
    patch = xt.Table(dict(name=np.array(['q']), shift_y=np.array([.7e-6])))
    updated = base.patched(patch)
    corrected = updated.corrected(dict(name=['bpm'], shift_y=[.1e-6]))
    np.testing.assert_array_equal(base.values[:, 1], [2e-6, .3e-6, -.4e-6])
    corrected.apply(mech)
    assert q.installation.shift_y == .7e-6
    assert q.installation.rot_s_rad == 1e-5
    assert bpm.installation.shift_y == pytest.approx(-.3e-6)
    assert g.installation.shift_y == 2e-6

    mech.reset_installation_errors(bodies='q')
    np.testing.assert_array_equal(q.installation.values(), 0.)
    assert g.installation.shift_y == 2e-6
    assert bpm.installation.shift_y == pytest.approx(-.3e-6)
    assert g.shift_y == .5e-6
    assert 'vibration' in mech.sources

    base.apply(mech)
    np.testing.assert_array_equal(mech.get_installation_errors().values, base.values)
    mech.reset_installation_errors()
    np.testing.assert_array_equal(mech.get_installation_errors().values, 0.)
    assert g.shift_y == .5e-6
    assert list(mech.bodies) == ['g', 'q', 'bpm']
    assert list(mech.sources) == ['vibration']


@pytest.mark.parametrize('patch', [
    dict(name=['missing'], shift_y=[0.]),
    dict(name=['g', 'g'], shift_y=[0., 0.]),
    dict(name=['g'], shift_z=[0.]),
    dict(name=['g'], shift_y=[np.nan]),
    dict(name=['g'], shift_y=[0., 0.]),
])
def test_sparse_patch_validation(patch):
    case = xt.mechanics.InstallationErrors('g', [[0., 2e-6, 0., 0., 0., 0.]])
    with pytest.raises(ValueError):
        case.patched(patch)
    with pytest.raises(ValueError):
        case.corrected(patch)
    assert case.values[0, 1] == 2e-6


def test_curved_named_survey_point_matches_aperture_placement():
    """A measured curved centre is distinct from the body's chord-centre pivot."""
    env = xt.Environment()
    env.new('bend', xt.Bend, length=1.5, angle=.2, rot_s_rad=.15)
    line = env.new_line(components=['bend'])
    nominal = line.survey(include_element_frames=True)
    # The aperture helper creates a temporary line referring to the element.
    # Use an independent copy so that mechanics retains unique field ownership.
    aperture_reference = line.copy()
    centre = nominal.get_frame('bend', which='ref_start') @ xt.Frame(
        aperture_reference.aperture._get_anchor_transform('bend', 'center'))
    body = line.mechanics.new_girder('g', elements=['bend'])
    mech = env.mechanics
    fiducial = body.nominal_frame.inverse() @ centre
    expected = xt.mechanics.InstallationErrors(
        'g', [[.001, -.002, .003, .003, .002, -.001]])
    expected.apply(mech)
    measured = mech.get_body_poses()['g'] @ fiducial
    survey = dict(name=['g'], **{key: [getattr(measured, key)]
                  for key in ('X', 'Y', 'Z', 'phi', 'theta', 'psi')})
    mech.reset_installation_errors()
    recovered = mech.installation_errors_from_survey(survey, survey_at='bend@center')
    np.testing.assert_allclose(recovered.values, expected.values,
                               atol=2e-14, rtol=0)
