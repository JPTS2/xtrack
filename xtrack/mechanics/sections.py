# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

"""Rigid tracking charts, with native and explicitly owned boundary maps."""

import numpy as np

from .local_deformations import inherit
from .motion import angles_from_matrix


TRANSLATION_FIELDS = ('shift_x', 'shift_y', 'shift_s')
ROTATION_FIELDS = ('rot_x_rad', 'rot_y_rad', 'rot_s_rad')


def nominal_survey(view, **kwargs):
    """Keep deliberate frame changes, neutralizing only generated section maps."""
    from ..beam_elements.marker import Marker
    from ..survey.survey import survey_from_line

    line = view.line
    if not view._sections:
        return line.survey(**kwargs)
    if not line._has_valid_tracker():
        line.build_tracker()
    names = view._section_boundary_names()
    elements = [Marker() if name in names else element
                for name, element in zip(line.element_names, line._elements)]
    return survey_from_line(line, _elements=elements, **kwargs)


def prepare_sections(view, interval):
    """Validate the full cyclic interval before inserting any element."""
    from ..aperture.aperture import _survey_is_closed
    from ..line import _is_collective
    from ..beam_elements.variable_solenoid import VariableSolenoid

    view.manager._check_aliases()
    view._check()
    if view.automatic_updates_enabled:
        raise ValueError('Freeze automatic updates before attaching a rigid section')
    if not view._reference_is_explicit and any(
            other is not view and other._element_names is not None
            for other in view.manager._line_views.values()):
        raise ValueError('Set an explicit survey reference frame before attaching a second line')
    if view._pipes is not None or not view.line.aperture.empty:
        raise ValueError('Rigid sections with installed pipe geometry require a separate frozen chart model')
    if not isinstance(interval, (tuple, list)) or len(interval) != 2:
        raise ValueError('Use rigid_section=(first, last), with inclusive occurrence names')
    line = view.line
    survey = nominal_survey(view, include_element_frames=True)
    names = list(survey.name[:-1])
    try:
        first, last = (names.index(name) for name in interval)
    except ValueError as exc:
        raise ValueError('Select exact existing occurrence names for both section ends') from exc
    if first > last:
        if not _survey_is_closed(survey):
            raise ValueError('A rigid section can cross the origin only on a closed ring')
        spans = [(0, last + 1), (first, len(names))]
    else:
        spans = [(first, last + 1)]
    occupied = set(view._physical_attachments())
    boundaries = view._section_boundary_names()
    view._geometry_signature()
    parts = []
    for start, stop in spans:
        selected = names[start:stop]
        if occupied.intersection(selected) or boundaries.intersection(selected):
            raise ValueError('Rigid sections cannot overlap existing attachments or sections')
        elements = line._elements
        for i in range(start, stop):
            if _is_collective(elements[i], line):
                raise ValueError(f'{selected[i-start]}: collective tracking inside a rigid chart is not supported')
        # For explicit variable-solenoid maps, do not cut a field profile.
        # Other field-map interfaces remain the user's gauge-consistency contract.
        for index, side in ((start, 0), (stop - 1, 1)):
            step = 1 if side == 0 else -1
            while start <= index < stop:
                element = elements[index]
                if isinstance(element, VariableSolenoid) and element.ks_profile[side] != 0:
                    raise ValueError('Rigid-section boundaries must not cut a nonzero solenoid profile')
                if getattr(element, 'isthick', False):
                    break
                index += step
        members = {}
        for i in range(start, stop):
            name = names[i]
            members[name] = {
                'element': line.element_names[i],
                'ref_start': (view._reference @ survey.get_frame(i, which='ref_start')).matrix,
                'ref_end': (view._reference @ survey.get_frame(i, which='ref_end')).matrix,
                'base_element': (view._reference @ survey.get_frame(i, which='elem_start')).matrix,
                'base_element_end': (view._reference @ survey.get_frame(i, which='elem_end')).matrix,
                'section_member': True,
            }
        parts.append({
            'start': start, 'stop': stop, 'members': members,
            'frames': np.array([members[selected[0]]['ref_start'],
                                members[selected[-1]]['ref_end']]),
        })
    midpoint = float((survey.s[first] + survey.s[last] + survey.drift_length[last]
                      + (survey.s[-1] if first > last else 0.)) / 2)
    if first > last:
        midpoint %= float(survey.s[-1])
    return parts, midpoint, survey


def _boundary_record(view, name, fields, body):
    element = view.line.element_dict[name]
    return {
        'element': name, 'body': body, 'fields': fields,
        'baseline': np.zeros(3),
        'last_written': np.array([float(getattr(element, field)) for field in fields]),
        'object_id': id(element),
    }


def install_sections(view, body, parts):
    from ..beam_elements.translation import Translation
    from ..beam_elements.rotation import Rotation

    line = view.line
    env = line.env
    original = list(line.element_names)
    generated = {}
    index = 0
    sections = []
    for part in parts:
        while True:
            stem = body if index == 0 else f'{body}.{index}'
            names = [f'{stem}..{suffix}' for suffix in (
                'entry_translation', 'entry_rotation', 'exit_translation', 'exit_rotation')]
            index += 1
            if any(name in env._element_dict or name in generated for name in names):
                continue
            try:
                for name in names:
                    env._check_name_clashes(name)
            except ValueError:
                continue
            break
        generated.update(zip(names, (Translation(), Rotation(), Translation(), Rotation())))
        sections.append((part, names))
    sequence = original[:]
    # Insert by occurrence index, not by the ambiguous s of thin elements.
    for part, names in sorted(sections, key=lambda item: item[0]['start'], reverse=True):
        sequence[part['stop']:part['stop']] = names[2:]
        sequence[part['start']:part['start']] = names[:2]
    line.discard_tracker()
    for name, element in generated.items():
        env.elements[name] = element
    line.element_names = sequence
    for part, names in sections:
        members = part['members']
        for member in members.values():
            member['body'] = body
        numeric = [_boundary_record(view, name, fields, body)
                   for name, fields in zip(names, (TRANSLATION_FIELDS, ROTATION_FIELDS)*2)]
        view._sections[names[0]] = {
            'body': body, 'members': members,
            'frames': part['frames'], 'boundary_names': tuple(names), 'numeric': numeric,
        }
    view._element_names = tuple(sequence)
    view._line_geometry = view._geometry_signature()
    view._bound_line = line
    view._runtime = None
    view.manager._revision += 1


def boundary_values(body, section, deformation):
    """Compute both maps using small local increments at fixed endpoints."""
    rows = []
    for side, frame in enumerate(section['frames']):
        shift, increment = inherit(deformation, body._nominal, frame)
        if side:
            shift = -shift - increment.T @ shift
            increment = increment.T
        pitch, yaw, roll = angles_from_matrix(np.eye(3) + increment)
        rows.extend((shift, np.array([-pitch, yaw, roll])))
    return rows


def serialize_sections(view):
    return [{
        'body': section['body'],
        'boundary_names': list(section['boundary_names']),
        'frames': section['frames'].tolist(),
        'members': {name: {key: value.tolist() if isinstance(value, np.ndarray) else value
                           for key, value in member.items()}
                    for name, member in section['members'].items()},
    } for section in view._sections.values()]


def load_sections(view, stored):
    """Bind already serialized native maps; never insert a second pair."""
    from ..beam_elements.translation import Translation
    from ..beam_elements.rotation import Rotation

    sequence = list(view.line.element_names)
    all_names, all_members = set(), set()
    for section in stored:
        body = section['body']
        view.manager[body]
        names = tuple(section['boundary_names'])
        if len(names) != 4 or len(set(names)) != 4 or any(
                sequence.count(name) != 1 or name in all_names for name in names):
            raise ValueError('Invalid stored rigid-section boundary names')
        indices = [sequence.index(name) for name in names]
        if not (indices[0]+1 == indices[1] < indices[2] == indices[3]-1):
            raise ValueError('Stored rigid-section boundary sequence changed')
        for name, cls in zip(names, (Translation, Rotation)*2):
            element = view.line.element_dict[name]
            if type(element) is not cls or (cls is Rotation and element.seq != 'yxs'):
                raise ValueError('Invalid stored rigid-section boundary element')
        all_names.update(names)
        members = {}
        for name, member in section['members'].items():
            members[name] = {key: np.asarray(value, dtype=float) if key in (
                'ref_start', 'ref_end', 'base_element', 'base_element_end') else value
                for key, value in member.items()}
            if members[name]['body'] != body:
                raise ValueError('Stored rigid-section member owner changed')
        member_names = list(view.line.get_table().name[indices[1]+1:indices[2]])
        if set(member_names) != set(members) or all_members.intersection(member_names):
            raise ValueError('Stored rigid-section member sequence changed')
        members = {name: members[name] for name in member_names}
        all_members.update(member_names)
        for index, name in enumerate(member_names, start=indices[1] + 1):
            if members[name]['element'] != sequence[index]:
                raise ValueError('Stored rigid-section occurrence changed')
        frames = np.asarray(section['frames'], dtype=float)
        if frames.shape != (2,4,4) or not np.all(np.isfinite(frames)):
            raise ValueError('Invalid stored rigid-section endpoint frames')
        numeric = [_boundary_record(view, name, fields, body)
                   for name, fields in zip(names, (TRANSLATION_FIELDS, ROTATION_FIELDS)*2)]
        view._sections[names[0]] = {
            'body': body, 'members': members, 'frames': frames,
            'boundary_names': names, 'numeric': numeric,
        }
    if view._sections:
        survey = nominal_survey(view, include_element_frames=True)
        for section in view._sections.values():
            for name, member in section['members'].items():
                for key in ('ref_start', 'ref_end'):
                    ref = (view._reference @ survey.get_frame(name, which=key)).matrix
                    if not np.allclose(ref, member[key], atol=1e-12, rtol=0.):
                        raise ValueError('Stored rigid-section nominal geometry changed')
            endpoints = [next(iter(section['members'].values()))['ref_start'],
                         list(section['members'].values())[-1]['ref_end']]
            if not np.array_equal(section['frames'], endpoints):
                raise ValueError('Stored rigid-section endpoints are inconsistent')
        view._bound_line = view.line
        view._element_names = tuple(sequence)
        view._line_geometry = view._geometry_signature()


def add_survey_columns(line, survey):
    """Annotate the applied chart without evaluating live motion providers."""
    manager = line.env.__dict__.get('_mechanics')
    view = None if manager is None else manager._line_views.get(line)
    physical, charts, generated = {}, {}, set()
    nominal = survey
    if view is not None:
        view._check()
        physical = view._physical_attachments()
        generated = view._section_boundary_names()
        for section in view._sections.values():
            for name in (*section['members'], *section['boundary_names']):
                charts[name] = section['body']
        if view._sections:
            # Both surveys must use the same external reference, even when
            # element0 was set inside a moved chart.
            start = survey.get_frame(0)
            nominal = nominal_survey(
                view, X0=start.X, Y0=start.Y, Z0=start.Z,
                theta0=start.theta, phi0=start.phi, psi0=start.psi,
            )
    survey['mechanical_body'] = np.array(
        [physical.get(name, {}).get('body', '') for name in survey.name], dtype=str)
    survey['mechanical_section'] = np.array(
        [charts.get(name, '') for name in survey.name], dtype=str)
    survey['mechanics_boundary'] = np.array([name in generated for name in survey.name])
    survey['XYZ_nominal'] = nominal.XYZ.copy()
    survey['E_nominal'] = nominal.E_matrix.copy()
    survey._data['mechanics_time_s'] = None if view is None else view.last_applied_time_s
