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
        'first': {'elements': ['b', 'q1'], 'support_class': 'combined'},
        'second': ['q2'],
    }, support_class='quad')
    assert calls == {'survey': 1, 'signature': 1}
    assert list(bodies) == ['first', 'second']
    assert bodies['first'].kind == 'girder'
    assert bodies['first'].support_class == 'combined'
    assert bodies['second'].support_class == 'quad'
    # Each group's centre uses entrance/exit in line order, not input order.
    reference = survey(include_element_frames=True)
    expected = (reference.get_frame('q1', which='ref_start').XYZ
                + reference.get_frame('b', which='ref_end').XYZ)/2
    np.testing.assert_array_equal(bodies['first'].nominal_frame.XYZ, expected)
    assert list(line.mechanics._attachments) == ['q1', 'b', 'q2']
    assert list(env.mechanics.get_table().rows.match(support_class='combined').name) == ['first']
    assert list(line.mechanics.get_table().rows.match(support_class='combined').name) == ['q1', 'b']
    assert list(env.mechanics.get_table(time_s=0.).rows.match(support_class='quad').name) == ['second']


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
    {'a': ['q1'], 'b': {'elements': ['q2'], 'support_class': 42}},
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


def test_support_class_roundtrip_and_existing_parent():
    env, line = make_line()
    parent = env.mechanics.new_girder('floor', anchor=xt.Frame(), support_class='floor')
    env.mechanics.new_girders({'g': {'elements': ['q1', 'b'], 'parent': parent,
        'feet_local_m': [[-.3, -.5, -.5], [.3, -.5, .5]], 'support_class': 'arc'}}, line=line)
    copied = env.copy()
    assert copied.mechanics['g'].parent == 'floor'
    assert copied.mechanics['g'].support_class == 'arc'
    assert copied.mechanics['floor'].support_class == 'floor'
    assert set(copied.lines['ring'].mechanics.get_table().support_class) == {'arc'}
    assert copied.ref['q1'].length._expr is not None


def test_bulk_magnet_children_have_one_survey_and_preserve_body_kinds(monkeypatch):
    env, line = make_line()
    support = env.mechanics.new_girder('support', anchor=xt.Frame(), support_class='arc')
    calls = []
    survey = line.survey
    def measured_survey(*args, **kwargs):
        calls.append(None)
        return survey(*args, **kwargs)
    monkeypatch.setattr(line, 'survey', measured_survey)
    magnets = env.mechanics.new_bodies({
        'm1': dict(elements=['q1'], parent=support, support_class='arc'),
        'm2': dict(elements=['q2'], parent=support, support_class='arc'),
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
    env.mechanics.new_girder('g1', anchor=xt.Frame())
    env.mechanics.new_girder('g2', anchor=xt.Frame())
    revision = env.mechanics._revision
    with pytest.raises(ValueError):
        line.mechanics.attach_bodies(assignments)
    assert not line.mechanics._attachments
    assert env.mechanics._revision == revision


def test_bulk_reference_spans_and_common_local_anchor_offset(monkeypatch):
    """Create support spans first, then independent child magnets in one survey."""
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
        {'g1': ['q1', 'd'], 'g2': ['q2']},
        anchor_offset=(0., -1., 0.), attach=False, support_class='stand')
    assert len(calls) == 1
    assert not line.mechanics._attachments
    # Reference spans can include a drift without claiming its alignment.
    expected = reference @ nominal.get_frame('q1', which='ref_start')
    expected.XYZ[:] = .5 * (
        (reference @ nominal.get_frame('q1', which='ref_start')).XYZ
        + (reference @ nominal.get_frame('d', which='ref_end')).XYZ)
    expected.translate_y(-1.)
    np.testing.assert_allclose(girders['g1'].nominal_frame.matrix,
                               expected.matrix, atol=2e-14, rtol=0)

    magnets = line.mechanics.new_bodies({
        'm1': dict(elements=['q1'], parent=girders['g1']),
        'm2': dict(elements=['q2'], parent=girders['g2'],
                   anchor_offset=(.03, -.3, .01)),
    }, kind='magnet', anchor_offset=(0., -.2, 0.), support_class='quad')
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


def test_reference_only_span_and_invalid_offset_are_atomic():
    env, line = make_line()
    with pytest.raises(ValueError, match='finite XYZ'):
        line.mechanics.new_girders({
            'g1': ['q1'], 'g2': dict(elements=['q2'], anchor_offset=(0., np.nan, 0.)),
        }, attach=False)
    assert not env.mechanics.bodies
    assert not line.mechanics._attachments

    stand = line.mechanics.new_girder(
        'stand', elements=['q1'], anchor='start', anchor_offset=(0., -1., 0.),
        attach=False)
    assert not line.mechanics._attachments
    magnet = env.mechanics.new_body(
        'magnet', elements=['q1'], line=line, parent=stand,
        anchor_offset=(0., -.2, 0.))
    np.testing.assert_allclose(magnet.nominal_frame.XYZ, [0., -.2, .2],
                               atol=2e-14, rtol=0)
    assert list(line.mechanics._attachments) == ['q1']
