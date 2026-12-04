"""Bulk mechanics preparation preserves live optics and assignment ownership."""
import numpy as np
import pytest

import xtrack as xt


def make_line():
    env = xt.Environment()
    env['lq'] = .4
    env['lb'] = 1.5
    env['bend_angle'] = .03
    env['kq'] = .8
    env.new('q1', xt.Quadrupole, length='lq', k1='kq', shift_x=3e-5)
    env.new('d', xt.Drift, length=.5)
    env.new('b', xt.Bend, length='lb', angle='bend_angle')
    env.new('q2', xt.Quadrupole, length='lq', k1='-kq')
    line = env.new_line(name='ring', components=['q1', 'd', 'b', 'q2'])
    return env, line


def test_bulk_resolves_one_survey_and_geometry_signature(monkeypatch):
    env, line = make_line()
    calls = {'survey': 0, 'signature': 0}
    survey = line.survey
    signature = line.mechanics._geometry_signature
    def measured_survey(*args, **kwargs):
        calls['survey'] += 1
        return survey(*args, **kwargs)
    def measured_signature():
        calls['signature'] += 1
        return signature()
    monkeypatch.setattr(line, 'survey', measured_survey)
    monkeypatch.setattr(line.mechanics, '_geometry_signature', measured_signature)
    line.mechanics.adopt_reference()
    bodies = line.mechanics.new_girders({
        'first': {'elements': ['b', 'q1']},
        'second': ['q2'],
    })
    assert calls == {'survey': 1, 'signature': 1}
    assert list(bodies) == ['first', 'second']
    assert bodies['first'].kind == 'girder'
    assert bodies['second'].kind == 'girder'
    # The span runs from the q1 entrance to the b exit in line order, not
    # input order; its centre s = 1.2 m lies 0.3 m into the 1.5 m bend.
    reference = survey(include_element_frames=True)
    expected = reference.get_frame('b', which='ref_start').copy().arc(
        length=.3, angle=.03 * .3 / 1.5)
    np.testing.assert_allclose(bodies['first'].nominal_frame.matrix, expected.matrix,
                               atol=1e-15, rtol=0)
    assert list(line.mechanics._attachments) == ['q1', 'b', 'q2']
    assert list(env.mechanics.get_table().rows.match(kind='girder').name) == ['first', 'second']
    assert list(line.mechanics.get_table().rows.match(body='first').name) == ['q1', 'b']
    assert list(env.mechanics.get_table(time_s=0.).rows['second'].name) == ['second']


def test_geometry_expressions_remain_live_but_geometry_changes_invalidate():
    env, line = make_line()
    line.mechanics.new_girders({'g1': ['q1'], 'g2': ['b', 'q2']})
    env['kq'] = 1.3
    line.mechanics.validate()
    assert line['q1'].k1 == 1.3
    assert line['q2'].k1 == -1.3
    assert env.ref['q1'].length._expr is not None
    assert env.ref['b'].angle._expr is not None
    env.mechanics.apply()
    assert env.ref['q1'].length._expr is not None
    assert env.ref['b'].angle._expr is not None
    env['lq'] = .41
    with pytest.raises(ValueError, match='reference geometry changed'):
        line.mechanics.validate()
    # Geometry ownership stays with Xdeps even after invalidation.
    assert line['q1'].length == .41
    assert env.ref['q1'].length._expr is not None


@pytest.mark.parametrize('assignments', [
    {'a': ['q1'], 'b': ['q1']},
    {'a': ['q1'], 'b': ['q2', 'missing']},
    {'a': ['q1'], 'b': {'elements': ['q2'], 'anchor': 'bad'}},
    {'a': ['q1'], 'b': {'elements': ['q2'], 'parent': 'missing'}},
    {'a': ['q1'], 'b': {'elements': ['q2'], 'unknown_option': 42}},
])
def test_invalid_batch_is_atomic(assignments):
    env, line = make_line()
    with pytest.raises(ValueError):
        line.mechanics.new_girders(assignments)
    assert not env.mechanics.bodies
    assert not line.mechanics._attachments


def test_alignment_expressions_stay_owned_and_aliases_remain_rejected():
    env, line = make_line()
    env['offset'] = 1e-5
    env.ref['q1'].shift_y = env.ref['offset']
    with pytest.raises(ValueError, match='expression-driven alignment'):
        line.mechanics.new_girders({'a': ['q1']})
    assert not env.mechanics.bodies
    env['offset'] = 2e-5
    assert line['q1'].shift_y == 2e-5
    # Repetition is still disallowed by the scalar-writing reference backend.
    other = env.new_line(name='other', components=['q2', 'q2'])
    other.mechanics.set_reference_frame(xt.Frame())
    with pytest.raises(ValueError, match='repeated'):
        other.mechanics.new_girders({'a': ['q2']})


def test_body_hierarchy_roundtrip_and_existing_parent():
    env, line = make_line()
    parent = env.mechanics.new_girder('floor', at=xt.Frame())
    env.mechanics.new_girders({'g': {'elements': ['q1', 'b'], 'parent': parent,
        'supports': dict(x=[-.3, .3], y=[-.5, -.5], s=[-.5, .5], contact_width=2e-3)}}, line=line)
    copied = env.copy()
    assert copied.mechanics['g'].parent == 'floor'
    assert copied.mechanics['g'].kind == 'girder'
    assert copied.mechanics['floor'].kind == 'girder'
    assert set(copied.lines['ring'].mechanics.get_table().body_parent) == {'floor'}
    assert copied.ref['q1'].length._expr is not None


def test_bulk_magnet_children_have_one_survey_and_preserve_body_kinds(monkeypatch):
    env, line = make_line()
    support = env.mechanics.new_girder('support', at=xt.Frame())
    calls = []
    survey = line.survey
    def measured_survey(*args, **kwargs):
        calls.append(None)
        return survey(*args, **kwargs)
    monkeypatch.setattr(line, 'survey', measured_survey)
    magnets = env.mechanics.new_bodies({
        'm1': dict(elements=['q1'], parent=support),
        'm2': dict(elements=['q2'], parent=support),
    }, line=line, kind='magnet')
    assert len(calls) == 1
    assert all(body.kind == 'magnet' and body.parent == support.name for body in magnets.values())
    assert list(env.mechanics.get_table().rows.match(kind='girder').name) == ['support']
    assert list(env.mechanics.get_table().rows.match(kind='magnet').name) == ['m1', 'm2']
    support.shift_y = 2e-6
    magnets['m2'].installation.shift_y = 3e-6
    env.mechanics.apply()
    assert line['q1'].shift_y == pytest.approx(2e-6)
    assert line['q2'].shift_y == pytest.approx(5e-6)
    copied = env.copy(with_progress=False)
    assert copied.mechanics['m1'].kind == 'magnet'
    assert copied.mechanics['m1'].parent == 'support'
    copied.mechanics.clear()
    assert copied['q1'].shift_x == 3e-5
    assert copied['q2'].shift_y == 0.


def test_invalid_bulk_body_kind_does_not_install_any_attachment():
    env, line = make_line()
    with pytest.raises(ValueError, match='body kind'):
        line.mechanics.new_bodies({'m1': ['q1'], 'm2': ['q2']}, kind='')
    assert not env.mechanics.bodies
    assert not line.mechanics._attachments


def test_bulk_attach_existing_bodies_reverse_line(monkeypatch):
    env = xt.Environment()
    for name in ('q1', 'q2', 'q1.reverse', 'q2.reverse'):
        env.new(name, xt.Quadrupole, length=1., k1=.1)
    forward = env.new_line(name='forward', components=['q1', 'q2'])
    reverse = env.new_line(name='reverse', components=['q2.reverse', 'q1.reverse'])
    reverse.mechanics.set_reference_frame(xt.Frame.from_survey_angles(Z=2., theta=np.pi))
    forward.mechanics.new_girders({'g1': ['q1'], 'g2': ['q2']})
    calls = {'survey': 0, 'signature': 0}
    survey, signature = reverse.survey, reverse.mechanics._geometry_signature

    def measured_survey(*args, **kwargs):
        calls['survey'] += 1
        return survey(*args, **kwargs)

    def measured_signature():
        calls['signature'] += 1
        return signature()

    monkeypatch.setattr(reverse, 'survey', measured_survey)
    monkeypatch.setattr(reverse.mechanics, '_geometry_signature', measured_signature)
    env.mechanics.attach_bodies({'g1': ['q1.reverse'], 'g2': ['q2.reverse']}, line=reverse)
    assert calls == {'survey': 1, 'signature': 1}
    assert len(env.mechanics.bodies) == 2
    assert reverse.mechanics.get_table()['body', 'q1.reverse'] == 'g1'
    env.mechanics['g1'].shift_x = 2e-6
    env.mechanics['g2'].shift_x = 3e-6
    env.mechanics.apply(time_s=0.)
    assert forward['q1'].shift_x == pytest.approx(2e-6)
    assert reverse['q1.reverse'].shift_x == pytest.approx(-2e-6)
    assert forward['q2'].shift_x == pytest.approx(3e-6)
    assert reverse['q2.reverse'].shift_x == pytest.approx(-3e-6)


@pytest.mark.parametrize('assignments', [
    {'g1': ['q1'], 'missing': ['q2']},
    {'g1': ['q1'], 'g2': ['q1']},
    {'g1': ['q1'], 'g2': ['missing']},
    {'g1': ['q1'], 'g2': []},
])
def test_invalid_existing_body_batch_is_atomic(assignments):
    env, line = make_line()
    env.mechanics.new_girder('g1', at=xt.Frame())
    env.mechanics.new_girder('g2', at=xt.Frame())
    revision = env.mechanics._revision
    with pytest.raises(ValueError):
        line.mechanics.attach_bodies(assignments)
    assert not line.mechanics._attachments
    assert env.mechanics._revision == revision


def test_bulk_survey_placements_and_common_local_anchor_offset(monkeypatch):
    """Locate supports first, then attach child magnets in one survey per batch."""
    env, line = make_line()
    reference = xt.Frame.from_survey_angles(X=3., Y=1., Z=8., theta=.2, psi=.08)
    line.mechanics.set_reference_frame(reference)
    nominal = line.survey(include_element_frames=True)
    calls = []
    survey = line.survey

    def counted_survey(*args, **kwargs):
        calls.append(None)
        return survey(*args, **kwargs)

    monkeypatch.setattr(line, 'survey', counted_survey)
    girders = line.mechanics.new_girders(
        {'g1': dict(at='d@center'), 'g2': dict(at='q2@centre')},
        offset=(0., -1., 0.))
    assert len(calls) == 1
    assert not line.mechanics._attachments
    # A drift can locate the physical support without claiming its alignment.
    expected = reference @ nominal.get_frame('d', which='ref_start')
    expected.translate_s(.25).translate_y(-1.)
    np.testing.assert_allclose(girders['g1'].nominal_frame.matrix,
                               expected.matrix, atol=2e-14, rtol=0)

    magnets = line.mechanics.new_bodies({
        'm1': dict(elements=['q1'], parent=girders['g1']),
        'm2': dict(elements=['q2'], parent=girders['g2'],
                   offset=(.03, -.3, .01)),
    }, kind='magnet', offset=(0., -.2, 0.))
    assert len(calls) == 2
    assert list(line.mechanics._attachments) == ['q1', 'q2']
    for name, quad, offset in [
            ('m1', 'q1', [0., -.2, 0.]), ('m2', 'q2', [.03, -.3, .01])]:
        expected = reference @ nominal.get_frame(quad, which='ref_start')
        expected.translate_s(.2)
        expected.transform(displacement=offset)
        np.testing.assert_allclose(magnets[name].nominal_frame.matrix,
                                   expected.matrix, atol=2e-14, rtol=0)

    girders['g1'].installation.shift_y = 2e-6
    magnets['m1'].installation.shift_y = 3e-6
    env.mechanics.apply()
    assert line['q1'].shift_y == pytest.approx(5e-6)
    assert line['q2'].shift_y == pytest.approx(0.)
    copied = env.copy(with_progress=False)
    for name, body in env.mechanics.bodies.items():
        np.testing.assert_array_equal(
            copied.mechanics[name].nominal_frame.matrix, body.nominal_frame.matrix)


def test_survey_placement_and_invalid_offset_are_atomic():
    env, line = make_line()
    with pytest.raises(ValueError, match='finite XYZ'):
        line.mechanics.new_girders({
            'g1': dict(at='q1@center'),
            'g2': dict(at='q2@center', offset=(0., np.nan, 0.)),
        })
    assert not env.mechanics.bodies
    assert not line.mechanics._attachments

    stand = line.mechanics.new_girder(
        'stand', at='q1@start', offset=(0., -1., 0.))
    assert not line.mechanics._attachments
    magnet = env.mechanics.new_body(
        'magnet', elements=['q1'], line=line, parent=stand,
        offset=(0., -.2, 0.))
    np.testing.assert_allclose(magnet.nominal_frame.XYZ, [0., -.2, .2],
                               atol=2e-14, rtol=0)
    assert list(line.mechanics._attachments) == ['q1']


def test_body_first_bulk_construction_without_a_line():
    """Physical support definitions need no line, and attachments are explicit."""
    env = xt.Environment()
    mech = env.mechanics
    supports = mech.new_girders({
        'stand1': dict(at=xt.Frame.from_survey_angles(X=0., Y=-1., Z=.25)),
        'stand2': dict(at=xt.Frame.from_survey_angles(X=0., Y=-1., Z=1.25)),
    })
    magnets = mech.new_bodies({
        'm1': dict(parent=supports['stand1'], offset=(0., .8, 0.)),
        'm2': dict(parent=supports['stand2'], offset=(0., .8, 0.)),
    }, kind='magnet')
    assert not env.lines
    env.new('q1', xt.Quadrupole, length=.5)
    env.new('gap', xt.Drift, length=.5)
    env.new('q2', xt.Quadrupole, length=.5)
    line = env.new_line(components=['q1', 'gap', 'q2'])
    assert not line.mechanics._attachments
    line.mechanics.attach_bodies({'m1': ['q1'], 'm2': ['q2']})
    supports['stand1'].installation.shift_y = 2e-6
    magnets['m1'].installation.shift_y = .3e-6
    mech.apply()
    assert line['q1'].shift_y == pytest.approx(2.3e-6)
    assert line['q2'].shift_y == 0.


def test_survey_placement_and_attachment_share_one_survey(monkeypatch):
    env, line = make_line()
    count = []
    survey = line.survey

    def counted_survey(*args, **kwargs):
        count.append(None)
        return survey(*args, **kwargs)

    monkeypatch.setattr(line, 'survey', counted_survey)
    bodies = line.mechanics.new_bodies({
        's': dict(at='d@center'),
        'm1': dict(at='q1@center', elements=['q1']),
        'm2': dict(at='q2@end', elements=['q2']),
    }, offset=(0., -.2, 0.))
    assert len(count) == 1
    assert list(line.mechanics._attachments) == ['q1', 'q2']
    np.testing.assert_allclose(bodies['s'].nominal_frame.XYZ, [0., -.2, .65])
    np.testing.assert_allclose(bodies['m1'].nominal_frame.XYZ, [0., -.2, .2])


def test_curved_at_uses_native_aperture_center_convention():
    """Curved centres are true surveyed path centres, not chord midpoints."""
    env = xt.Environment()
    env.new('b1', xt.Bend, length=1.5, angle=.2, rot_s_rad=.15)
    env.new('b2', xt.Bend, length=1., angle=-.1)
    line = env.new_line(components=['b1', 'b2'])
    survey = line.survey(include_element_frames=True)
    # Reverse request order to exercise the sorted batched interpolation.
    bodies = line.mechanics.new_girders({
        'g2': dict(at='b2@centre'),
        'g1': dict(at='b1@center'),
    })
    for name, element in [('g1', 'b1'), ('g2', 'b2')]:
        expected = survey.get_frame(element, which='ref_start') @ xt.Frame(
            line.aperture._get_anchor_transform(element, 'center'))
        np.testing.assert_allclose(bodies[name].nominal_frame.matrix,
                                   expected.matrix, atol=2e-14, rtol=0)
    assert not line.mechanics._attachments


def test_at_requires_explicit_occurrence_and_unambiguous_placement():
    env = xt.Environment()
    env.new('d', xt.Drift, length=.5)
    line = env.new_line(components=['d', 'd'])
    with pytest.raises(ValueError, match='unique survey occurrence'):
        line.mechanics.new_girder('g', at='d@center')
    with pytest.raises(ValueError, match='element@start'):
        line.mechanics.new_girder('g', at='d::1')
    with pytest.raises(ValueError, match='xt.Frame'):
        line.mechanics.new_girder('g', at=(0., 0., .75))
    assert not env.mechanics.bodies
    body = line.mechanics.new_girder('g', at='d::1@center')
    np.testing.assert_allclose(body.nominal_frame.XYZ, [0., 0., .75])
    assert not line.mechanics._attachments


def test_native_inventory_tables_define_and_attach_separately(monkeypatch):
    """Table rows define physical bodies and explicit tracking attachments."""
    env, line = make_line()
    view = line.mechanics
    calls = []
    survey = line.survey

    def counted_survey(*args, **kwargs):
        calls.append(None)
        return survey(*args, **kwargs)

    monkeypatch.setattr(line, 'survey', counted_survey)
    supports = xt.Table(dict(
        name=np.array(['g1', 'g2']),
        at=np.array(['q1@center', 'q2@center']),
        offset_y=np.array([-1., -.8]),
        parent=np.array(['', '']),
    ))
    girders = view.new_girders(supports)
    magnets = xt.Table(dict(
        name=np.array(['m1', 'm2']),
        parent=np.array(['g1', 'g2']),
        at=np.array(['q1@center', 'q2@center']),
        offset_y=np.array([-.2, -.3]),
    ))
    bodies = view.new_bodies(magnets, kind='magnet')
    assert len(calls) == 2
    assert not view._attachments
    assert bodies['m2'].parent == 'g2'
    assert bodies['m2'].kind == 'magnet'
    np.testing.assert_allclose(
        [girders['g1'].nominal_frame.Y, girders['g2'].nominal_frame.Y,
         bodies['m1'].nominal_frame.Y, bodies['m2'].nominal_frame.Y],
        [-1., -.8, -.2, -.3], atol=1e-15, rtol=0)

    attachments = line.get_table().rows[['q1', 'q2']]
    attachments['body'] = np.array(['m1', 'm2'])
    view.attach_bodies(attachments)
    assert len(calls) == 3
    assert list(view.get_table().body) == ['m1', 'm2']
    girders['g1'].installation.shift_y = 2e-6
    bodies['m1'].installation.shift_y = .3e-6
    env.mechanics.apply()
    assert line['q1'].shift_y == pytest.approx(2.3e-6)
    assert line['q2'].shift_y == 0.


def test_inventory_tables_validate_before_writing():
    env, line = make_line()
    view = line.mechanics
    repeated = xt.Table(dict(
        name=np.array(['g', 'g']), at=np.array(['q1@center', 'q2@center'])))
    with pytest.raises(ValueError, match='unique nonempty'):
        view.new_girders(repeated)
    invalid = xt.Table(dict(
        name=np.array(['g1', 'g2']), at=np.array(['q1@center', 'missing@center'])))
    with pytest.raises(ValueError, match='unknown survey reference'):
        view.new_girders(invalid)
    assert not env.mechanics.bodies
    assert not view._attachments
    conflicting_offsets = xt.Table(dict(
        name=np.array(['g']), at=np.array(['q1@center']),
        offset=np.array([[0., -1., 0.]]),
        offset_y=np.array([-1.])))
    with pytest.raises(ValueError, match='not both'):
        view.new_girders(conflicting_offsets)
    assert not env.mechanics.bodies

    table = xt.Table(dict(
        name=np.array(['g']), X=np.array([0.]), Y=np.array([-1.]), Z=np.array([.2])))
    np.testing.assert_array_equal(env.mechanics.new_girders(table)['g'].nominal_frame.XYZ,
                                  [0., -1., .2])
    for elements, bodies in [
        (['q1', 'q2'], ['g', 'missing']),
        (['q1', 'q1'], ['g', 'g']),
    ]:
        attachments = xt.Table(dict(name=np.array(elements), body=np.array(bodies)))
        with pytest.raises(ValueError):
            view.attach_bodies(attachments)
        assert not view._attachments


def test_same_name_physical_body_and_element_namespaces():
    """Physical names can match element names without implying an attachment."""
    env, line = make_line()
    mech = env.mechanics
    view = line.mechanics
    body = view.new_body('q1', at='q1@center', kind='magnet')
    assert mech['q1'] is body
    assert isinstance(env.get('q1'), xt.Quadrupole)
    assert not view._attachments

    with pytest.raises(ValueError, match='elements'):
        view.attach('q1')
    assert not view._attachments
    view.attach('q1', elements=['q1'])
    assert view.get_table()['body', 'q1'] == 'q1'
    body.installation.shift_y = 2e-6
    mech.apply()
    assert line['q1'].shift_y == pytest.approx(2e-6)
    copied = env.copy(with_progress=False)
    assert copied.mechanics['q1'] is not body
    assert copied['ring'].mechanics.get_table()['body', 'q1'] == 'q1'
    copied.mechanics.clear()
    assert isinstance(copied.get('q1'), xt.Quadrupole)
    assert copied['q1'].shift_y == 0.


def test_same_name_bulk_attachments_are_explicit_and_atomic():
    env, line = make_line()
    view = line.mechanics
    view.new_bodies(xt.Table(dict(
        name=np.array(['q1', 'q2']),
        at=np.array(['q1@center', 'q2@center']),
    )), kind='magnet')
    assert not view._attachments
    with pytest.raises(ValueError, match='explicit'):
        view.attach_bodies(['q1', 'q2'])
    with pytest.raises(ValueError, match='body must belong'):
        view.attach_bodies({'q1': ['q1'], 'missing': ['q2']})
    assert not view._attachments
    view.attach_bodies({'q1': ['q1'], 'q2': ['q2']})
    np.testing.assert_array_equal(view.get_table().name, view.get_table().body)


def test_coincident_names_do_not_override_explicit_attachments():
    """An explicit assignment wins over a coincident lattice name."""
    env, line = make_line()
    view = line.mechanics
    view.new_body('q1', at='q1@center', elements=['b'])
    view.new_body('q2', at='q2@center')
    with pytest.raises(ValueError, match='explicit'):
        view.attach_bodies(['q2', 'q1'])
    assert list(view.get_table().name) == ['b']
    assert view.get_table()['body', 'b'] == 'q1'
    with pytest.raises(ValueError, match='elements'):
        view.attach('q1')
    view.attach('q1', elements=['q1'])
    assert view.get_table()['body', 'q1'] == 'q1'
