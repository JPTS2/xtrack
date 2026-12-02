# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import xtrack as xt

################################################################################
# User parameters
################################################################################

########################################
# Line geometry and design alignment
########################################
QUAD_LENGTH_M = .5
QUAD_STARTS_M = (0., 1., 3., 4.)
DESIGN_Y_M    = .5e-6                   # Deliberate q1 magnetic-axis offset [m]

########################################
# Illustrative mechanical dimensions
########################################
MAGNET_HEIGHT_M = .28
GIRDER_HEIGHT_M = .15
MOUNT_HEIGHT_M  = .10
DISPLAY_GAIN    = 40_000.               # Magnify offsets, not dimensions

########################################
# Supplied world survey of physical body origins
########################################
# The girder origins are at their centres; the magnet origins are at the
# mechanical centres, not necessarily at the magnetic axes.
# X, Y, Z in survey metres; phi, theta, psi in survey radians.
SUPPLIED_SURVEY = dict(
    name  = np.array(['g1', 'g2', 'm.q1', 'm.q2', 'm.q3', 'm.q4']),
    X     = np.array([0., 0., 0., 0., 0., 0.]),
    Y     = np.array([-.314998, -.315002, 2.3e-6, 1.6e-6, -1.5e-6, -2.2e-6]),
    Z     = np.array([.75, 3.75, .25, 1.25, 3.25, 4.25]),
    phi   = np.array([0., 0., 0., 0., 0., 0.]),
    theta = np.array([0., 0., 0., 0., 0., 0.]),
    psi   = np.array([0., 0., 10e-6, -15e-6, 20e-6, -5e-6]),
)
########################################
# Random installation tolerances
########################################
SEEDS            = (956, 957)
GIRDER_SIGMA_M   = (0., 3e-6, 0.)
MAGNET_SIGMA_M   = (0., .5e-6, 0.)
MAGNET_SIGMA_RAD = (0., 0., 20e-6)
TRUNCATE_SIGMA   = 3.                   # Truncate the Gaussian at three sigma

################################################################################
# Setup
################################################################################

########################################
# Build the design line
########################################
env = xt.Environment()
quad_names = ['q1', 'q2', 'q3', 'q4']
for index, name in enumerate(quad_names):
    env.new(name, xt.Quadrupole, length = QUAD_LENGTH_M, k1 = (-1)**index * .2)

line = env.new_line(
    name        = 'line',
    refer       = 'start',
    components  = [env.place(name, at = start)
                   for name, start in zip(quad_names, QUAD_STARTS_M)],
)
line['q1'].shift_y = DESIGN_Y_M

# Read the original alignment from the lattice, before adopting it.
design = line.get_table(attr = True).rows['q.*']

########################################
# Create the mechanical hierarchy
########################################
mech      = env.mechanics
line_mech = line.mechanics
line_mech.adopt_reference()

# Place each girder below its two magnets, leaving room for their mounts.
girder_y = -(MAGNET_HEIGHT_M / 2 + MOUNT_HEIGHT_M + GIRDER_HEIGHT_M / 2)
girder_groups = {'g1': ['q1', 'q2'], 'g2': ['q3', 'q4']}
for name, members in girder_groups.items():
    centre_s = (design['s', members[0]] + design['s', members[-1]]
                + QUAD_LENGTH_M) / 2

    girder = mech.new_girder(
        name,
        anchor = xt.Frame.from_survey_angles(Y = girder_y, Z = centre_s),
    )

    # Each magnet has its own anchor at the centre of its nominal element.
    for member in members:
        mech.new_body(
            f'm.{member}',
            anchor   = 'center',
            parent   = girder,
            kind     = 'magnet',
            elements = [member],
            line     = line,
        )

bodies      = mech.get_table()
attachments = line_mech.get_table()

print('Mechanical bodies\n-----------------')
bodies.cols['name kind parent'].show()
print('\nElement attachments\n-------------------')
attachments.cols['name body'].show()

################################################################################
# Apply the supplied installation errors
################################################################################

########################################
# Convert global survey poses to local installation errors
########################################
# By default survey_at locates the body anchors defined in the setup above.
survey   = xt.Table(data = SUPPLIED_SURVEY)
supplied = mech.installation_errors_from_survey(survey)
supplied.apply(mech)
mech.apply()

########################################
# Inspect the body offsets and the resulting magnet alignment
########################################
# Each magnet inherits its girder motion and adds its own installation error.
# Mechanical roll is lowered into the element's rot_s_rad_no_frame field.
supplied_bodies = mech.get_table(time_s = 0.)
supplied_line   = line.get_table(attr = True).rows['q.*']
local_errors    = supplied.get_table()

survey_comparison = xt.Table(
    data = {
        'name':              survey.name,
        'Survey Y [m]':      survey.Y,
        'Local y [µm]':      local_errors.shift_y * 1e6,
        'Local roll [µrad]': local_errors.rot_s_rad * 1e6,
    },
)

print('\nWorld survey and recovered local installation errors\n'
      '----------------------------------------------------')
survey_comparison.show(maxwidth = 'full')

################################################################################
# Generate independent random installation cases
################################################################################

########################################
# Use different tolerances for supports and individual magnet mounts
########################################
girder_names = bodies.rows.match(kind = 'girder').name
magnet_names = bodies.rows.match(kind = 'magnet').name

seed_bodies = []
seed_lines  = []
draw_seeds  = (*SEEDS, SEEDS[0])        # Revisit the first case after the others
for seed in draw_seeds:
    girder_errors = mech.generate_installation_errors(
        seed                = seed,
        bodies              = girder_names,
        translation_sigma_m = GIRDER_SIGMA_M,
        truncate_sigma      = TRUNCATE_SIGMA,
    )
    magnet_errors = mech.generate_installation_errors(
        seed                = seed,
        bodies              = magnet_names,
        translation_sigma_m = MAGNET_SIGMA_M,
        rotation_sigma_rad  = MAGNET_SIGMA_RAD,
        truncate_sigma      = TRUNCATE_SIGMA,
    )

    # Replace all six offsets on the named bodies; other bodies are unchanged.
    girder_errors.apply(mech)
    magnet_errors.apply(mech)
    mech.apply()

    seed_bodies.append(mech.get_table(time_s = 0.))
    seed_lines.append(line.get_table(attr = True).rows['q.*'])

########################################
# Revisit the first seed after the other cases
########################################
# Reapplying the first seed returns exactly the same alignment.
assert np.array_equal(seed_lines[0].shift_y, seed_lines[-1].shift_y)
assert np.array_equal(seed_lines[0].rot_s_rad_no_frame, seed_lines[-1].rot_s_rad_no_frame)

################################################################################
# Reset installation errors while retaining the mechanical hierarchy
################################################################################
mech.reset_installation_errors()
mech.apply()
restored = line.get_table(attr = True).rows['q.*']

################################################################################
# Compare the applied magnet alignment across cases
################################################################################

########################################
# Use the native line tables, including the restored design
########################################
alignments = {'Design': design, 'Supplied': supplied_line}
for seed, placement in zip(SEEDS, seed_lines[:-1]):
    alignments[f'Seed {seed}'] = placement
alignments['Restored'] = restored

vertical = xt.Table(
    data = {
        'name': design.name,
        **{label: table.shift_y * 1e6 for label, table in alignments.items()},
    },
)
roll = xt.Table(
    data = {
        'name': design.name,
        **{label: table.rot_s_rad_no_frame * 1e6 for label, table in alignments.items()},
    },
)

print('\nActual vertical magnetic-axis alignment [µm]\n'
      '-------------------------------------------')
vertical.show(maxwidth = 'full')

print('\nActual mechanical roll [µrad]\n'
      '-----------------------------')
roll.show(maxwidth = 'full')

################################################################################
# Plot the installed physical hierarchy
################################################################################

########################################
# Compare two random installations with the supplied survey
########################################
cases = [('Supplied survey', supplied_bodies, supplied_line)]
for seed, body_table, element_table in zip(SEEDS, seed_bodies[:-1], seed_lines[:-1]):
    cases.append((f'Seed {seed}', body_table, element_table))

fig, axes = plt.subplots(
    len(cases), 1,
    figsize = (9, 2.55 * len(cases)),
    sharex  = True,
    sharey  = True,
)

########################################
# Draw the girder, adjustable mounts and magnet envelopes
########################################
# A side elevation of the illustrative assembly. Magnify vertical
# translations and magnetic-axis offsets only; the roll is reported above.
# Dimensions and adjustable mounting lengths are not alignment errors.
for ax, (label, body_table, element_table) in zip(axes, cases):
    ax.axhline(0., color = '.7', ls = ':', lw = 1, label = 'Nominal beam axis')

    for name, members in girder_groups.items():
        start = design['s', members[0]]
        end   = design['s', members[-1]] + QUAD_LENGTH_M
        y     = body_table['reference_Y', name] + DISPLAY_GAIN * body_table['installation_Y', name]
        top   = y + GIRDER_HEIGHT_M / 2

        ax.add_patch(Rectangle(
            (start, y - GIRDER_HEIGHT_M / 2), end - start, GIRDER_HEIGHT_M,
            facecolor = 'tab:orange',
            edgecolor = '.3',
            alpha     = .55,
            label     = 'Girder' if name == 'g1' else None,
        ))
        ax.text((start + end) / 2, y, name, ha = 'center', va = 'center')

        for member in members:
            s      = design['s', member]
            centre = s + QUAD_LENGTH_M / 2
            body   = attachments['body', member]
            y_body = body_table['reference_Y', body] + DISPLAY_GAIN * body_table['installation_Y', body]
            bottom = y_body - MAGNET_HEIGHT_M / 2
            axis_y = DISPLAY_GAIN * element_table['shift_y', member]

            # Mounts span the gap; magnet and girder envelopes do not overlap.
            ax.plot([centre, centre], [top, bottom], lw = 5, color = '.5', solid_capstyle = 'butt')
            ax.add_patch(Rectangle(
                (s, bottom), QUAD_LENGTH_M, MAGNET_HEIGHT_M,
                facecolor = '#b6d7ea',
                edgecolor = 'tab:blue',
                label     = 'Magnet' if member == 'q1' else None,
            ))

            # The magnetic axis can be displaced within the physical body.
            ax.hlines(
                axis_y, s, s + QUAD_LENGTH_M,
                color = 'tab:blue',
                lw    = 2,
                label = 'Magnetic axis' if member == 'q1' else None,
            )
            ax.text(centre, y_body + MAGNET_HEIGHT_M / 2 + .025, member, ha = 'center')

    ax.set(
        title  = label,
        ylabel = 'Displayed Y [m]',
        aspect = 'equal',
    )
    ax.margins(x = .04, y = .16)

axes[0].legend(loc = 'upper center', bbox_to_anchor = (.5, 1.48), ncol = 4)
axes[-1].set(xlabel = 'Reference longitudinal coordinate s [m]')
fig.suptitle(f'Installation offsets × {DISPLAY_GAIN:,.0f}; physical dimensions unchanged')
fig.tight_layout()
plt.show()
