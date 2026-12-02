# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator
import numpy as np
import xtrack as xt

################################################################################
# User parameters
################################################################################

########################################
# Illustrative physical assembly
########################################
QUAD_LENGTH_M    = .5
GAP_M            = .5
MAGNET_HEIGHT_M  = .4
MAGNET_WIDTH_M   = .28
GIRDER_HEIGHT_M  = .25
GIRDER_WIDTH_M   = .36
STAND_HEIGHT_M   = .5
STAND_WIDTH_M    = .25
MOUNT_HEIGHT_M   = .08

########################################
# Frozen translations and rotations
########################################
SHIFT_M          = 50e-9
PITCH_RAD        = 200e-9
YAW_RAD          = 300e-9
ROLL_RAD         = 400e-9

########################################
# Display magnification (not used in tracking)
########################################
TRANSLATION_GAIN = 1e6
ROTATION_GAIN    = 5e5

################################################################################
# Setup
################################################################################

########################################
# Build the design line
########################################
env = xt.Environment()
env.new('q1', xt.Quadrupole, length = QUAD_LENGTH_M, k1 = .2)
env.new('gap', xt.Drift, length = GAP_M)
env.new('q2', xt.Quadrupole, length = QUAD_LENGTH_M, k1 = -.2)
env.new('observation_drift', xt.Drift, length = 10.)

line = env.new_line(
    name        = 'line',
    components  = ['q1', 'gap', 'q2', 'observation_drift'],
)
line.set_particle_ref('proton', p0c = 7e12)
line.build_tracker()

########################################
# Survey the nominal mechanical placement
########################################
design     = line.survey(include_element_frames = True).rows['q.*']
centres_s  = .5 * (design.Z_elem_start + design.Z_elem_end)
length_m   = design.Z_elem_end[-1] - design.Z_elem_start[0]
support_s  = .5 * (design.Z_elem_start[0] + design.Z_elem_end[-1])
height_m   = STAND_HEIGHT_M + GIRDER_HEIGHT_M + MOUNT_HEIGHT_M + MAGNET_HEIGHT_M / 2

########################################
# Define the support base and the two magnet mounting frames
########################################
mech      = env.mechanics
line_mech = line.mechanics
line_mech.adopt_reference()

# The stand is centred below the gap, at the floor-level rotation anchor.
# Its location is not an element attachment.
support = line_mech.new_girder(
    'support',
    at            = 'gap@center',
    anchor_offset = (0., -height_m, 0.),
)

# q1: locate the magnet's bottom mounting point from the existing survey.
# q2: explicitly locate its rotation centre in the support's local frame.
# Both methods establish a complete nominal mounting frame.
magnets = line_mech.new_bodies(
    {
        'magnet.q1': dict(
            elements      = ['q1'],
            parent        = support,
            at            = 'q1@center',
            anchor_offset = (0., -MAGNET_HEIGHT_M / 2, 0.),
        ),
        'magnet.q2': dict(
            elements = ['q2'],
            parent   = support,
            mount    = (0., height_m, (GAP_M + QUAD_LENGTH_M) / 2),
        ),
    },
    kind = 'magnet',
)
magnet1 = magnets['magnet.q1']
magnet2 = magnets['magnet.q2']

print('Nominal mechanical anchors [m]\n------------------------------')
mech.get_table(time_s = 0.).cols['name parent nominal_X nominal_Y nominal_Z'].show()

################################################################################
# Apply the rigid transformations and track
################################################################################

########################################
# Define independent frozen motion cases
########################################
# First move the entire support; then rotate each magnet relative to it.
cases = {
    'Horizontal shift':    (support, 'shift_x', SHIFT_M),
    'Vertical shift':      (support, 'shift_y', SHIFT_M),
    'Longitudinal shift':  (support, 'shift_s', SHIFT_M),
    'Pitch':               (support, 'rot_x_rad', PITCH_RAD),
    'Yaw':                 (support, 'rot_y_rad', YAW_RAD),
    'Roll at base':        (support, 'rot_s_rad', ROLL_RAD),
    'q1 roll at mount':    (magnet1, 'rot_s_rad', ROLL_RAD),
    'q2 roll at axis':     (magnet2, 'rot_s_rad', ROLL_RAD),
}

########################################
# Track an identical launch for each actual alignment
########################################
launch    = line.build_particles(x = .5e-3, y = .25e-3)
particles = launch.copy()
line.track(particles)
reference_exit = np.array([particles.x[0], particles.y[0]])
design_centres = .5 * (design.XYZ_elem_start + design.XYZ_elem_end)

axis_shifts  = {}
beam_changes = {}
for label, (body, field, value) in cases.items():
    # Each case starts from the original installation layer, not the last pose.
    mech.reset_installation_errors()
    setattr(body.installation, field, value)
    mech.apply()

    # Read the actual installed magnetic axes from the native line survey.
    survey  = line.survey(include_element_frames = True).rows['q.*']
    centres = .5 * (survey.XYZ_elem_start + survey.XYZ_elem_end)
    axis_shifts[label] = centres - design_centres

    particles = launch.copy()
    line.track(particles)
    beam_changes[label] = np.array([particles.x[0], particles.y[0]]) - reference_exit

mech.reset_installation_errors()
mech.apply()

################################################################################
# Inspect the actual magnetic-axis and beam displacements
################################################################################

########################################
# Compare magnetic-axis centres for all six rigid coordinates
########################################
names  = np.array(list(cases))
shifts = np.array([axis_shifts[label] for label in names]) * 1e9
axis_table = xt.Table(
    data = {
        'name':   names,
        'q1 dX':  shifts[:, 0, 0],
        'q1 dY':  shifts[:, 0, 1],
        'q1 dZ':  shifts[:, 0, 2],
        'q2 dX':  shifts[:, 1, 0],
        'q2 dY':  shifts[:, 1, 1],
        'q2 dZ':  shifts[:, 1, 2],
    },
)
print('\nMagnetic-axis centre displacements [nm]\n'
      '--------------------------------------')
axis_table.show(maxwidth = 'full')

########################################
# Compare the measured beam coordinates at the line exit
########################################
changes = np.array([beam_changes[label] for label in names]) * 1e9
beam_table = xt.Table(
    data = {
        'name': names,
        'dx':   changes[:, 0],
        'dy':   changes[:, 1],
    },
)
print('\nMatched one-pass beam change at the observation point [nm]\n'
      '---------------------------------------------------------')
beam_table.show()

################################################################################
# Prepare the physical diagrams
################################################################################

########################################
# Evaluate magnified poses with the native rigid hierarchy
########################################
# Query display poses only. Never apply these amplified values to tracking.
display_bodies   = {}
display_elements = {}
for label, (body, field, value) in cases.items():
    mech.reset_installation_errors()
    gain = ROTATION_GAIN if field.startswith('rot_') else TRANSLATION_GAIN
    setattr(body.installation, field, gain * value)

    display_bodies[label]   = mech.get_body_poses()
    display_elements[label] = line_mech.get_element_poses()

mech.reset_installation_errors()

########################################
# Describe illustrative envelopes relative to their physical anchors
########################################
# Box dimensions and centres are independent of the magnetic-axis positions.
# The stand and girder are rigid parts of the same support body.
envelopes = [
    (support, [0., STAND_HEIGHT_M / 2, 0.],
     [STAND_WIDTH_M, STAND_HEIGHT_M, STAND_WIDTH_M], '#b5b5b5'),
    (support, [0., STAND_HEIGHT_M + GIRDER_HEIGHT_M / 2, 0.],
     [GIRDER_WIDTH_M, GIRDER_HEIGHT_M, length_m], '#d8ad72'),
    (magnet1, [0., MAGNET_HEIGHT_M / 2, 0.],
     [MAGNET_WIDTH_M, MAGNET_HEIGHT_M, QUAD_LENGTH_M], 'tab:blue'),
    (magnet2, [0., 0., 0.],
     [MAGNET_WIDTH_M, MAGNET_HEIGHT_M, QUAD_LENGTH_M], 'tab:orange'),
]

################################################################################
# Plot the rigid assembly and compare the rotation anchors
################################################################################

########################################
# Select views that reveal each physical transformation
########################################
# Group top and side views so each projection retains a physical aspect ratio.
fig  = plt.figure(figsize = (11, 7))
grid = fig.add_gridspec(2, 6, height_ratios = [.65, 1.35])

top_left   = fig.add_subplot(grid[0, :3])
top_right  = fig.add_subplot(grid[0, 3:], sharex = top_left, sharey = top_left)
side_left  = fig.add_subplot(grid[1, :2])
side_mid   = fig.add_subplot(grid[1, 2:4], sharex = side_left, sharey = side_left)
side_right = fig.add_subplot(grid[1, 4:], sharex = side_left, sharey = side_left)

views = [
    ('Horizontal shift',   (2, 0), None, f'Horizontal translation ({SHIFT_M*1e9:g} nm)'),
    ('Yaw',                (2, 0), None, f'Yaw ({YAW_RAD*1e6:g} µrad)'),
    ('Vertical shift',     (2, 1), None, f'Vertical translation ({SHIFT_M*1e9:g} nm)'),
    ('Longitudinal shift', (2, 1), None, f'Longitudinal translation ({SHIFT_M*1e9:g} nm)'),
    ('Pitch',              (2, 1), None, f'Pitch ({PITCH_RAD*1e6:g} µrad)'),
]
panels = list(zip((top_left, top_right, side_left, side_mid, side_right), views))

########################################
# Compare a support rotation and the two local magnet rotations
########################################
fig_anchors, anchor_axes = plt.subplots(
    1, 3,
    figsize = (7., 5.8),
    sharex  = True,
    sharey  = True,
)
anchor_views = [
    ('Roll at base',     (0, 1), 'q1', 'Support base'),
    ('q1 roll at mount', (0, 1), 'q1', 'Magnet mount'),
    ('q2 roll at axis',  (0, 1), 'q2', 'Magnetic axis'),
]
panels.extend(zip(anchor_axes, anchor_views))

########################################
# Draw each rigid envelope and the actual magnetic axis
########################################
for ax, (label, plane, end_magnet, title) in panels:
    body_poses = display_bodies[label]
    elem_poses = display_elements[label]
    horizontal, vertical = plane

    # The adjustable connector spans the girder top and the magnet bottom.
    for name, body, station, bottom_y in zip(
        ('q1', 'q2'), (magnet1, magnet2), centres_s, (0., -MAGNET_HEIGHT_M / 2)
    ):
        if end_magnet is not None and name != end_magnet:
            continue
        top_frame    = body_poses[support.name]
        bottom_frame = body_poses[body.name]

        top    = top_frame.XYZ + top_frame.E_matrix @ [
            0., STAND_HEIGHT_M + GIRDER_HEIGHT_M, station - support_s]
        bottom = bottom_frame.XYZ + bottom_frame.E_matrix @ [0., bottom_y, 0.]
        ax.plot(
            [top[horizontal], bottom[horizontal]],
            [top[vertical], bottom[vertical]],
            color          = '.45',
            lw             = 5,
            solid_capstyle = 'butt',
            zorder         = 1,
        )

    # All motions are in the selected projection plane, so four corners suffice.
    for body, centre, size, colour in envelopes:
        if end_magnet is not None and body.kind == 'magnet' and body.name != f'magnet.{end_magnet}':
            continue
        corners = np.tile(centre, (4, 1))
        corners[:, horizontal] += size[horizontal] * np.array([-.5, .5, .5, -.5])
        corners[:, vertical]   += size[vertical] * np.array([-.5, -.5, .5, .5])

        nominal = body.nominal_frame
        pose    = body_poses[body.name]

        design_points = corners @ nominal.E_matrix.T + nominal.XYZ
        moved_points  = corners @ pose.E_matrix.T + pose.XYZ

        ax.add_patch(Polygon(
            moved_points[:, plane],
            facecolor = colour,
            edgecolor = '.25',
            alpha     = .85,
        ))
        ax.add_patch(Polygon(
            design_points[:, plane],
            fill      = False,
            ls        = '--',
            edgecolor = '.4',
            lw        = 1.,
        ))

    for name in ('q1', 'q2'):
        if end_magnet is not None and name != end_magnet:
            continue
        entry  = elem_poses[name]
        exit_  = entry.copy().translate_s(QUAD_LENGTH_M)
        points = np.array([entry.XYZ, exit_.XYZ])[:, plane]
        if end_magnet is None:
            ax.plot(*points.T, color = 'white', lw = 2, zorder = 4)
        else:
            ax.plot(*points[0], 'wo', mec = '.2', ms = 5, zorder = 4)

    pivot = cases[label][0].nominal_frame
    ax.plot(*pivot.XYZ[list(plane)], 'D', mfc = 'none', mec = 'k', ms = 7, zorder = 5)
    ax.set(
        title   = title,
        xlabel  = ('X', 'Y', 'Z')[horizontal] + ' [m]',
        ylabel  = ('X', 'Y', 'Z')[vertical] + ' [m]',
        aspect  = 'equal',
    )
    ax.autoscale_view()
    ax.margins(.12)
    if end_magnet is not None:
        ax.xaxis.set_major_locator(MaxNLocator(nbins = 3))

########################################
# Label the rotation comparison with actual, unmagnified displacements
########################################
for ax, (label, plane, name, title) in zip(anchor_axes, anchor_views):
    index = 0 if name == 'q1' else 1
    dx = axis_shifts[label][index, 0] * 1e9
    ax.set_title(f'{title} ({name})\nAxis dX = {dx:+.1f} nm')

legend = [
    Patch(facecolor = '#b5b5b5', edgecolor = '.25', label = 'Stand'),
    Patch(facecolor = '#d8ad72', edgecolor = '.25', label = 'Girder'),
    Patch(facecolor = 'tab:blue', edgecolor = '.25', label = 'q1'),
    Patch(facecolor = 'tab:orange', edgecolor = '.25', label = 'q2'),
    Line2D([0], [0], ls = '--', color = '.4', label = 'Design'),
    Line2D([0], [0], marker = 'D', mfc = 'none', ls = 'none', color = 'k', label = 'Nominal pivot'),
    Line2D([0], [0], marker = 'o', mfc = 'white', ls = 'none', color = '.2', label = 'Magnetic axis'),
]
fig.suptitle(
    f'Rigid support motion — top and side projections\n'
    f'Translations ×{TRANSLATION_GAIN:,.0f}; rotations ×{ROTATION_GAIN:,.0f}'
)
fig_anchors.suptitle(
    f'Same {ROLL_RAD*1e6:g} µrad roll about three physical pivots\n'
    f'End projections; rotation display ×{ROTATION_GAIN:,.0f}'
)
fig.legend(handles = legend, loc = 'lower center', ncol = 7, fontsize = 9)
fig.tight_layout(rect = (0., .075, 1., 1.), h_pad = 1.3)
fig_anchors.legend(
    handles        = legend,
    loc            = 'lower center',
    bbox_to_anchor = (.5, .015),
    ncol           = 4,
    fontsize       = 9,
)
for ax in anchor_axes[1:]:
    ax.set_ylabel('')
fig_anchors.subplots_adjust(
    left   = .08,
    right  = .98,
    bottom = .215,
    top    = .79,
    wspace = .12,
)

plt.show()
