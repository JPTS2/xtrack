# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

import numpy as np
import pytest
import xtrack as xt
from xobjects.test_helpers import for_all_test_contexts


def _field():
    return xt.SplineBoris(
        length=.5, n_steps=8,
        bs=xt.Spline4(0., 0., 0., 0., .03),
        by=(xt.Spline4(.01, 0., .01, 0., .01),
            xt.Spline4(2., 0., 2., 0., 2.)),
        shift_x=2e-4, shift_y=-1e-4, knl=[0., .005])


def _line():
    env = xt.Environment()
    env.elements['map'] = _field()
    env.elements['drift'] = xt.Drift(length=.5, model='exact')
    line = env.new_line(name='line', components=['map', 'drift'])
    line.particle_ref = xt.Particles(p0c=4.5e9)
    return env, line


def _state(context, particles):
    return np.array([context.nparray_from_context_array(
        getattr(particles, key)) for key in ('x', 'px', 'y', 'py', 'zeta', 'delta')])


@for_all_test_contexts(excluding=('ContextCupy', 'ContextPyopencl'))
def test_rigid_section_matches_intrinsic_field_shift(test_context):
    """A complete field map moves without changing its intrinsic field inputs."""
    env, line = _line()
    body = line.mechanics.new_body('assembly', rigid_section=('map', 'map'))
    body.installation.shift_x = .001
    body.installation.shift_y = -.0004
    env.mechanics.apply()
    line.build_tracker(_context=test_context)
    expected = _field()
    expected.shift_x += .001
    expected.shift_y -= .0004
    ref = xt.Line(elements=[expected, xt.Drift(length=.5, model='exact')])
    ref.build_tracker(_context=test_context)
    p = xt.Particles(_context=test_context, p0c=4.5e9,
                     x=[.001, -.0003], y=[0., .0002], delta=[0., .01])
    q = p.copy()
    before = _state(test_context, p)
    line.track(p)
    ref.track(q)
    np.testing.assert_allclose(_state(test_context, p), _state(test_context, q),
                               rtol=0., atol=1e-13)
    line.track(p, backtrack=True)
    np.testing.assert_allclose(_state(test_context, p), before, rtol=0., atol=1e-13)
    assert line['map'].shift_x == 2e-4
    assert line['map'].shift_y == -1e-4


@for_all_test_contexts(excluding=('ContextCupy', 'ContextPyopencl'))
@pytest.mark.parametrize('sampling_backend', ['reference', 'compiled'])
def test_rigid_section_dynamic_matches_frozen_updates(test_context, sampling_backend):
    """A section-only line uses the same physical clock and restores its maps."""
    env, line = _line()
    body = line.mechanics.new_body('assembly', rigid_section=('map', 'map'))
    body.installation.shift_x = .001
    env.mechanics.add_source('pitch', xt.mechanics.Harmonic(
        amplitude=2e-4, frequency_hz=8e6, unit='rad'), targets='assembly', component='pitch')
    frozen = env.copy()
    line.build_tracker(_context=test_context)
    frozen['line'].build_tracker(_context=test_context)
    p = xt.Particles(_context=test_context, p0c=4.5e9, x=.001, y=.0002)
    q = p.copy()
    line.mechanics.enable_vibrations(backend=sampling_backend)
    line.track(p, num_turns=8)
    line.mechanics.freeze_updates()
    for _ in range(8):
        frozen.mechanics.apply(time_s=float(q.time_s))
        frozen['line'].track(q)
    np.testing.assert_allclose(_state(line._context, p),
                               _state(frozen['line']._context, q), rtol=0., atol=1e-13)
    np.testing.assert_allclose(line.mechanics.get_applied_table().pose,
                               frozen['line'].mechanics.get_applied_table().pose,
                               rtol=0., atol=1e-14)
    assert len(line.element_names) == 6
    line.mechanics.disable_vibrations()
    assert len(line.element_names) == 6
    env.mechanics.restore()
    assert all(r['last_written'].tolist() == [0., 0., 0.]
               for r in line.mechanics._numeric_attachments())
    assert line['map'].shift_x == 2e-4
    env.mechanics.clear()
    assert line.element_names == ['map', 'drift']
    assert set(env._element_dict) == {'map', 'drift'}


@for_all_test_contexts(excluding=('ContextCupy', 'ContextPyopencl'))
def test_mixed_rigid_section_and_direct_attachment_split_tracking(test_context):
    """Reuse a prepared runtime containing different alignment record lengths."""
    env, line = _line()
    env.new('q', xt.Quadrupole, length=.2, k1=.1)
    line.element_names = ['map', 'drift', 'q']
    line.mechanics.new_body('magnet', elements=['q'])
    line.mechanics.new_body('assembly', rigid_section=('map', 'map'))
    env.mechanics.add_source('motion', xt.mechanics.Harmonic(1e-6, 0., np.pi/2),
                             targets=['magnet', 'assembly'])
    line.build_tracker(_context=test_context)
    nominal_y = line.mechanics.get_applied_table().Y.copy()
    p = xt.Particles(_context=test_context, p0c=4.5e9, x=.001)
    line.mechanics.enable_vibrations(backend='compiled')
    line.track(p, num_turns=2)
    line.track(p, num_turns=2)
    assert int(test_context.nparray_from_context_array(p.at_turn)[0]) == 4
    table = line.mechanics.get_applied_table()
    np.testing.assert_allclose(table.Y - nominal_y, 1e-6, rtol=0., atol=1e-15)


def test_rigid_section_inspection_and_serialization():
    """Requested, applied and nominal survey poses retain distinct meanings."""
    env, line = _line()
    body = line.mechanics.new_body('assembly', rigid_section=('map', 'map'))
    body.installation.shift_x = .001
    body.installation.rot_x_rad = 1e-3
    env.mechanics.apply(time_s=.2)
    sv = line.survey(include_mechanics=True, include_element_frames=True)
    assert sv.mechanics_time_s == .2
    assert sv['mechanical_body', 'map'] == 'assembly'
    assert sv['mechanical_section', 'map'] == 'assembly'
    assert np.count_nonzero(sv.mechanics_boundary) == 4
    np.testing.assert_allclose(sv.rows['map'].XYZ_nominal[0], [0., 0., 0.])
    np.testing.assert_allclose(sv.rows['_end_point'].XYZ_nominal,
                               sv.rows['_end_point'].XYZ, atol=1e-14)
    pose = line.mechanics.get_table(time_s=.2).rows['map'].total_matrix
    np.testing.assert_allclose(pose, line.mechanics.get_applied_table().pose, atol=1e-14)
    assert line.mechanics.get_table().rows['map'].get_body() is body
    assert line.mechanics.get_table().rows['map'].get_element() is line.get('map')
    sv2 = sv.reverse().reverse()
    np.testing.assert_allclose(sv2.XYZ_nominal, sv.XYZ_nominal, atol=1e-14)
    np.testing.assert_array_equal(sv2.mechanical_body, sv.mechanical_body)
    loaded = env.copy()
    np.testing.assert_allclose(loaded['line'].mechanics.get_applied_table().pose, pose, atol=1e-14)
    loaded.mechanics.clear()
    assert loaded['line'].element_names == ['map', 'drift']
    assert line.element_names != loaded['line'].element_names


def test_repeated_field_maps_have_independent_section_poses():
    """Mechanical charts own occurrences rather than shared field parameters."""
    env = xt.Environment()
    env.elements['map'] = _field()
    line = env.new_line(name='line', components=['map', 'map'])
    first = line.mechanics.new_body('first', rigid_section=('map::0', 'map::0'))
    second = line.mechanics.new_body('second', rigid_section=('map::1', 'map::1'))
    first.installation.shift_x = .001
    second.installation.shift_x = -.002
    env.mechanics.apply()
    table = line.mechanics.get_applied_table()
    np.testing.assert_allclose(table.X, [.001, -.002], atol=1e-14)
    assert line.mechanics.get_table().rows['map::0'].get_element() is line.get('map')
    assert line.mechanics.get_table().rows['map::1'].get_element() is line.get('map')
    assert line['map'].shift_x == 2e-4


def test_rigid_section_guard_and_clear():
    """Generated maps are protected but deliberate field changes remain live."""
    env, line = _line()
    line.mechanics.new_body('assembly', rigid_section=('map', 'map'))
    seq = list(line.element_names)
    with pytest.raises(ValueError, match='overlap'):
        line.mechanics.new_body('other', rigid_section=('map', 'map'))
    assert list(line.element_names) == seq
    assert 'other' not in env.mechanics.bodies
    line['map'].scale_b = 2.
    env.mechanics.apply()
    with pytest.raises(ValueError, match='one common pose'):
        line.mechanics.enable_vibrations(sampling='passage')
    entry = line.get(seq[0])
    entry.shift_x = .01
    with pytest.raises(ValueError, match='alignment edited'):
        env.mechanics.apply()
    with pytest.raises(ValueError, match='alignment was edited'):
        env.mechanics.clear()
    entry.shift_x = 0.
    env.mechanics.clear()
    assert line['map'].scale_b == 2.


def test_rigid_section_wraps_closed_ring_without_changing_turn_chart():
    """The two intervals on opposite sides of a turn seam share one body."""
    env = xt.Environment()
    for i in range(4):
        env.elements[f'b{i}'] = xt.Bend(length=1., angle=np.pi/2)
    line = env.new_line(name='ring', components=[f'b{i}' for i in range(4)])
    body = line.mechanics.new_body('assembly', rigid_section=('b3', 'b0'))
    body.installation.shift_y = .001
    env.mechanics.apply()
    sv = line.survey(include_mechanics=True)
    assert sv['mechanical_body', 'b0'] == 'assembly'
    assert sv['mechanical_body', 'b3'] == 'assembly'
    assert sv['mechanical_body', 'b1'] == ''
    assert np.count_nonzero(sv.mechanics_boundary) == 8
    np.testing.assert_allclose(sv.XYZ[0], sv.XYZ[-1], atol=1e-12)
    env.mechanics.clear()
    assert line.element_names == [f'b{i}' for i in range(4)]


def test_rigid_section_rejects_nonzero_solenoid_interface():
    """A variable-solenoid field must not be split by a free-ray chart map."""
    line = xt.Line(elements={'sol': xt.VariableSolenoid(length=.5, ks_profile=(.1, .1))})
    with pytest.raises(ValueError, match='nonzero solenoid profile'):
        line.mechanics.new_body('assembly', rigid_section=('sol', 'sol'))
    assert list(line.element_names) == ['sol']


@pytest.mark.parametrize('backend', ['reference', 'compiled'])
def test_rigid_section_independent_limits(backend):
    """A fixed aperture and a carried aperture are distinct physical objects."""
    env = xt.Environment()
    env.elements['fixed'] = xt.LimitRect(min_x=-.005, max_x=.005,
                                         min_y=-.005, max_y=.005)
    env.elements['carried'] = env.elements['fixed'].copy()
    env.elements['d'] = xt.Drift(length=1.)
    line = env.new_line(name='line', components=['fixed', 'd', 'carried'])
    line.particle_ref = xt.Particles(p0c=4.5e9)
    body = line.mechanics.new_body('assembly', rigid_section=('fixed', 'carried'))
    line.mechanics.new_body('floor_limit', elements=['fixed'])
    env.mechanics.add_source('sway', xt.mechanics.Harmonic(
        amplitude=.001, frequency_hz=1., phase_rad=np.pi/2),
        targets=body.name, component='x')
    frozen = env.copy()
    p = xt.Particles(p0c=4.5e9, x=[-.0055, -.0045, .0045, .0055])
    q = p.copy()
    line.mechanics.enable_vibrations(backend=backend)
    line.track(p)
    line.mechanics.freeze_updates()
    frozen.mechanics.apply(time_s=0.)
    frozen['line'].track(q)
    np.testing.assert_array_equal(p.state, q.state)
    # Both windows must transmit: the fixed one at x=0, the carried one at +1 mm.
    assert set(p.particle_id[p.state > 0]) == {2}
    np.testing.assert_allclose(line['fixed'].shift_x, -.001, atol=1e-15)
    applied = line.mechanics.get_applied_table()
    np.testing.assert_allclose(applied['X', ['fixed', 'carried']], [0., .001],
                               atol=1e-15)
    np.testing.assert_allclose(
        line.mechanics.get_table(time_s=0.).total_matrix, applied.pose, atol=1e-14)


def test_rigid_section_cycle_outside_chart():
    """A closed-ring cycle preserves world poses when the seam stays outside."""
    env = xt.Environment()
    for i in range(4):
        env.elements[f'b{i}'] = xt.Bend(length=1., angle=np.pi/2)
    line = env.new_line(name='ring', components=[f'b{i}' for i in range(4)])
    body = line.mechanics.new_body('assembly', rigid_section=('b1', 'b2'))
    body.installation.shift_y = .001
    body.installation.rot_x_rad = .002
    env.mechanics.apply()
    before = line.mechanics.get_applied_table().pose.copy()
    line.cycle(name_first_element='b3', inplace=True)
    env.mechanics.apply()
    np.testing.assert_allclose(line.mechanics.get_applied_table().pose, before, atol=1e-13)
    line.cycle(name_first_element='b2', inplace=True)
    with pytest.raises(ValueError, match='outside rigid sections'):
        env.mechanics.apply()


def test_rigid_section_cycle_that_renumbers_repeated_occurrences_needs_a_rebuild():
    """Occurrence names are current ordinals, as for aperture placements."""
    env = xt.Environment()
    env.new('b', xt.Bend, length=1., angle=np.pi/2)
    for i in range(4):
        env.new(f'm{i}', xt.Marker)
    line = env.new_line(name='ring', components=[
        'm0', 'b', 'm1', 'b', 'm2', 'b', 'm3', 'b'])
    body = line.mechanics.new_body('assembly', rigid_section=('b::0', 'b::0'))
    body.installation.shift_y = .001
    env.mechanics.apply()
    before = line.mechanics.get_applied_table().pose.copy()
    # A seam at the section entry keeps every ordinal: the cycle is followed.
    line.cycle(name_first_element='assembly..entry_translation', inplace=True)
    env.mechanics.apply()
    np.testing.assert_allclose(line.mechanics.get_applied_table().pose, before, atol=1e-13)
    env.copy(with_progress=False)
    line.cycle(name_first_element='m2', inplace=True)
    with pytest.raises(ValueError, match='renumbers repeated occurrences'):
        env.mechanics.apply()
    line.mechanics.clear()
    assert not any('assembly' in name for name in line.element_names)


@for_all_test_contexts
@pytest.mark.parametrize('backend', ['reference', 'compiled'])
def test_rigid_section_relative_rotation(test_context, backend):
    """Independent member poses remain correct for finite chart rotations."""
    env = xt.Environment()
    env.elements['q'] = xt.Quadrupole(length=.4, k1=.2, shift_x=.0002,
                                     rot_y_rad=.003, rot_shift_anchor=.1)
    env.elements['d1'] = xt.Drift(length=.2, model='exact')
    env.elements['d2'] = xt.Drift(length=.3, model='exact')
    line = env.new_line(name='line', components=['d1', 'q', 'd2'])
    line.particle_ref = xt.Particles(p0c=4.5e9)
    design = line.survey(include_element_frames=True).get_frame('q', which='elem_start')
    chart = line.mechanics.new_body('chart', rigid_section=('d1', 'd2'))
    body = line.mechanics.new_body('magnet', elements=['q'], at='q@centre')
    chart.installation = xt.mechanics.RigidOffset(.001, -.002, .0003, .02, -.01, .03)
    body.installation = xt.mechanics.RigidOffset(-.002, .003, -.0002, -.01, .03, -.02)
    reference = env.mechanics.get_body_poses()[body.name] @ body.nominal_frame.inverse() @ design
    line.build_tracker(_context=test_context)
    line.mechanics.enable_vibrations(backend=backend)
    line.track(xt.Particles(_context=test_context, p0c=4.5e9))
    line.mechanics.freeze_updates()
    applied = line.mechanics.get_applied_table()
    np.testing.assert_allclose(applied['pose', 'q'], reference.matrix, atol=1e-13)
    loaded = env.copy()
    loaded.mechanics.apply()
    np.testing.assert_allclose(loaded['line'].mechanics.get_applied_table().pose,
                               applied.pose, atol=1e-13)


def test_rigid_section_boundary_names_do_not_overwrite_existing_objects():
    """Use the assembly name, reserving a common suffix only on collision."""
    env, line = _line()
    env.elements['assembly..entry_translation'] = xt.Marker()
    env['assembly.1..exit_rotation'] = 1.
    collision = env.get('assembly..entry_translation')
    line.mechanics.new_body('assembly', rigid_section=('map', 'map'))
    assert line.element_names == [
        'assembly.2..entry_translation', 'assembly.2..entry_rotation',
        'map', 'assembly.2..exit_translation', 'assembly.2..exit_rotation',
        'drift',
    ]
    env.mechanics.clear()
    assert env.get('assembly..entry_translation') is collision
    assert env['assembly.1..exit_rotation'] == 1.
    assert line.element_names == ['map', 'drift']


def test_rigid_section_boundary_names_use_assembly_name():
    """One section has no redundant numerical suffix."""
    env, line = _line()
    line.mechanics.new_body('assembly', rigid_section=('map', 'map'))
    assert line.element_names == [
        'assembly..entry_translation', 'assembly..entry_rotation',
        'map', 'assembly..exit_translation', 'assembly..exit_rotation',
        'drift',
    ]
