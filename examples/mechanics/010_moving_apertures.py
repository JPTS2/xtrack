# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
import xtrack as xt

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

################################################################################
# User parameters
################################################################################

########################################
# Deliberate magnetic geometry and installed mechanical positions
########################################
QUAD_LENGTH_M       = .5
QUAD_K1_M2          = 1.2
DELIBERATE_X_M      = .6e-3
DELIBERATE_Y_M      = 50e-6
GIRDER_INSTALL_Y_M  = .1e-3
MAGNET_INSTALL_Y_M  = 20e-6

########################################
# Stated displacement inputs, enlarged to reveal aperture consequences
########################################
# These are deliberately large prescribed motions, not a ground-noise budget.
GIRDER_PEAK_M  = .45e-3
MAGNET_PEAK_M  = .97e-3
INSPECT_TIME_S = .25

########################################
# Chamber geometry, independent of the intentional magnetic-axis offsets
########################################
PIPE_HALF_X_M = 2e-3
PIPE_HALF_Y_M = 1e-3
PIPE_X_M      = .2e-3

########################################
# Frozen beam probe
########################################
PROBE_X_M     = np.linspace(-7e-3, 7e-3, 71)
PROBE_Y_M     = np.linspace(-2.5e-3, 2.5e-3, 61)
P0C_EV        = 45.6e9

########################################
# Schematic magnet envelopes for the diagram only
########################################
DRAW_MAGNET_HALF_Y_M = 2.2e-3

################################################################################
# Compare three mechanical ownership choices
################################################################################

########################################
# Keep identical magnet physics and input particles in every case
########################################
cases  = {}
labels = {
    'fixed':  'Fixed installed pipe',
    'girder': 'Pipe follows girder',
    'magnet': 'Pipe follows q1 body',
}

line_length_m = 1.5 + 2 * QUAD_LENGTH_M
check_s_m     = 1. + QUAD_LENGTH_M
probe_x, probe_y = np.meshgrid(PROBE_X_M, PROBE_Y_M)
probe_x, probe_y = probe_x.ravel(), probe_y.ravel()

for policy in labels:

    ########################################
    # Construct the same two deliberately offset magnets
    ########################################
    env = xt.Environment()
    env.new('up', xt.Drift, length = .5)
    env.new('gap', xt.Drift, length = .5)
    env.new('down', xt.Drift, length = .5)
    env.new(
        'q1', xt.Quadrupole,
        length  = QUAD_LENGTH_M,
        k1      = QUAD_K1_M2,
        shift_x = DELIBERATE_X_M,
        shift_y = DELIBERATE_Y_M,
    )
    env.new('q2', xt.Quadrupole, length = QUAD_LENGTH_M, k1 = -QUAD_K1_M2)
    line = env.new_line(
        name       = 'line',
        components = ['up', 'q1', 'gap', 'q2', 'down'],
    )
    line.set_particle_ref('positron', p0c = P0C_EV)

    ########################################
    # Put the magnets above a shared girder and give q1 relative motion
    ########################################
    mech      = env.mechanics
    line_mech = line.mechanics
    line_mech.adopt_reference()

    girder = line_mech.new_girder(
        'girder',
        at     = .75 + QUAD_LENGTH_M,
        offset = (0., -.6, 0.),
    )
    half_spacing_m = (QUAD_LENGTH_M + .5) / 2
    magnet = line_mech.new_body(
        'magnet1',
        parent   = girder,
        kind     = 'magnet',
        at       = 'parent',
        offset   = (0., .6, -half_spacing_m),
        elements = ['q1'],
    )
    line_mech.new_body(
        'magnet2',
        parent   = girder,
        kind     = 'magnet',
        at       = 'parent',
        offset   = (0., .6, half_spacing_m),
        elements = ['q2'],
    )

    ########################################
    # Apply installation errors and independent prescribed motion
    ########################################
    girder.installation.shift_y = GIRDER_INSTALL_Y_M
    magnet.installation.shift_y = MAGNET_INSTALL_Y_M

    girder_motion = xt.mechanics.Harmonic(
        amplitude    = GIRDER_PEAK_M,
        frequency_hz = 1.,
    )
    magnet_motion = xt.mechanics.Harmonic(
        amplitude    = MAGNET_PEAK_M,
        frequency_hz = 2.,
        phase_rad    = np.pi / 2,
    )
    mech.add_source('girder_y', girder_motion, targets = 'girder', component = 'y')
    mech.add_source('magnet_y', magnet_motion, targets = 'magnet1', component = 'y')

    ########################################
    # Define one physical chamber independently of the magnetic-axis reference
    ########################################
    profile = env.aperture.new_profile(
        'section', 'Rectangle',
        max_x = PIPE_HALF_X_M,
        max_y = PIPE_HALF_Y_M,
    )
    pipe = env.aperture.new_pipe(
        'chamber_shape',
        positions = [profile.place(at = .1), profile.place(at = line_length_m - .1)],
    )
    line.aperture.place_pipe('chamber', pipe, at = 'up', shift_x = PIPE_X_M)
    owner = {'fixed': None, 'girder': girder, 'magnet': magnet}[policy]
    line_mech.attach_pipe('chamber', body = owner)

    ########################################
    # Inspect the declared ownership before calculating a pose
    ########################################
    ownership = line_mech.get_pipe_table()

    ########################################
    # Freeze magnet fields and pipe cuts from one mechanical state
    ########################################
    # Automatic moving-pipe tracking is not implemented: sample a frozen pose.
    frozen = line_mech.freeze_at(
        time_s        = INSPECT_TIME_S,
        aperture_at_s = [check_s_m],
    )
    pipe_table = frozen.pipe_table
    aperture = frozen.aperture

    ########################################
    # Inspect the same magnet poses and sampled aperture before q2
    ########################################
    limit = frozen.limits[check_s_m]
    magnet_poses = frozen.element_poses
    magnetic_y = np.array([magnet_poses[name].Y for name in ('q1', 'q2')])
    magnetic_x = np.array([magnet_poses[name].X for name in ('q1', 'q2')])

    ########################################
    # Track a frozen copy of the upstream transport and this sampled limit
    ########################################
    # Copy elements, rather than attaching a second physical line to the bodies.
    # The copied numeric magnet fields and aperture both belong to this time.
    probe = xt.Line(
        elements      = [line.element_dict[name].copy()
                         for name in ('up', 'q1', 'gap')] + [limit],
        element_names = ['up', 'q1', 'gap', 'pipe_check'],
    )
    probe.particle_ref = line.particle_ref.copy()
    particles = probe.build_particles(x = probe_x, y = probe_y)
    probe.track(particles)
    order   = np.argsort(particles.particle_id)
    alive   = np.array(particles.state)[order] > 0
    beam_xy = np.column_stack((particles.x, particles.y))[order]

    cases[policy] = {
        'env':           env,
        'line':          line,
        'aperture':      aperture,
        'ownership':     ownership,
        'pipe_table':    pipe_table,
        'magnetic_x':    magnetic_x,
        'magnetic_y':    magnetic_y,
        'alive':         alive,
        'beam_xy':       beam_xy,
    }

################################################################################
# Read the mechanical reference and beam acceptance together
################################################################################

########################################
# Compare millimetre chamber positions with the common magnetic-axis position
########################################
print('Chamber ownership\n-----------------')
ownership_table = xt.Table(data = {
    'name':   np.array(list(cases)),
    'pipe':   np.array([case['ownership'].name[0] for case in cases.values()]),
    'body':   np.array([case['ownership'].body[0] for case in cases.values()]),
    'motion': np.array([case['ownership'].motion[0] for case in cases.values()]),
})
ownership_table.show(maxwidth = 'full')

print('\nFrozen mechanical state and aperture checks\n------------------------------------------')
print(f'Physical time [s]           : {INSPECT_TIME_S:g}')
print(f'Aperture check position [m] : {check_s_m:g}')
print(f'Incident probe grid         : {len(PROBE_X_M)} × {len(PROBE_Y_M)}')
print('The deliberate magnetic-axis offsets are independent of the chamber placement.')

reference_beam = cases['fixed']['beam_xy']
max_difference = max(np.max(np.abs(case['beam_xy'] - reference_beam))
                     for case in cases.values())
print(f'Maximum change in incident probe coordinates [nm]: {max_difference * 1e9:g}')

accepted_intervals = []
for case in cases.values():
    accepted_y = probe_y[case['alive']] * 1e3
    interval = (f'[{accepted_y.min():+.3f}, {accepted_y.max():+.3f}]'
                if len(accepted_y) else 'No surviving probes')
    accepted_intervals.append(interval)

summary = xt.Table(data = {
    'name':                    np.array(list(cases)),
    'Chamber Y [mm]':          np.array([case['pipe_table'].total_Y[0] for case in cases.values()]) * 1e3,
    'q1 axis Y [mm]':          np.array([case['magnetic_y'][0] for case in cases.values()]) * 1e3,
    'q2 axis Y [mm]':          np.array([case['magnetic_y'][1] for case in cases.values()]) * 1e3,
    'Surviving probes':        np.array([np.count_nonzero(case['alive']) for case in cases.values()]),
    'Accepted incident y [mm]': np.array(accepted_intervals),
})
summary.show(maxwidth = 'full', digits = 3, fixed = 'f')

print('The original installed aperture retains the adopted reference geometry.')
print('Each check uses a frozen section, not continuous wall interception.')

################################################################################
# Plotting
################################################################################

########################################
# Display the frozen installed pipes with the native 3D viewer
########################################
chamber_y = np.array([case['pipe_table'].total_Y[0] for case in cases.values()])
vertical_limits = (chamber_y.min() - 1.2 * PIPE_HALF_Y_M,
                   chamber_y.max() + 1.2 * PIPE_HALF_Y_M)

fig = plt.figure(figsize = (13., 5.5))
fig.suptitle('Native viewer: installed chambers at the same mechanical time', y = .98)

for column, (policy, case) in enumerate(cases.items(), start = 1):
    ax = fig.add_subplot(1, 3, column, projection = '3d')
    case['aperture'].pipe_positions['chamber'].plot_3d(ax = ax, len_points = 13)

    ax.set(
        title  = f'{labels[policy]}\nChamber y = {case["pipe_table"].total_Y[0] * 1e3:+.2f} mm',
        xlim   = (0., line_length_m),
        ylim   = (PIPE_X_M - 1.2 * PIPE_HALF_X_M, PIPE_X_M + 1.2 * PIPE_HALF_X_M),
        zlim   = vertical_limits,
        xlabel = 'Z [m]',
        ylabel = 'X [mm]',
        zlabel = 'Y [mm]' if column == 3 else '',
    )

    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value * 1e3:g}'))
    ax.zaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value * 1e3:g}'))
    ax.set_box_aspect((2.6, 1.4, 1.6))
    ax.view_init(elev = 20, azim = -55)
    ax.grid(False)

    handles, legend_labels = ax.get_legend_handles_labels()
    ax.legend().remove()

fig.legend(handles, legend_labels, loc = 'lower center', ncol = 1, frameon = False)
fig.text(.5, .92, 'Transverse scale enlarged relative to the longitudinal scale.',
         ha = 'center', fontsize = 10)
fig.subplots_adjust(left = .01, right = .94, bottom = .13, top = .79, wspace = .12)

########################################
# Explain the relative positions with a schematic side view
########################################
colours = {'fixed': '.4', 'girder': 'tab:blue', 'magnet': 'tab:orange'}

fig, axes = plt.subplots(1, 3, figsize = (12., 4.2), sharex = True, sharey = True)
fig.suptitle('Same magnetic axes, three chamber attachments', y = .98)

for ax, (policy, case) in zip(axes, cases.items()):
    colour = colours[policy]
    pipe_y = case['pipe_table'].total_Y[0] * 1e3

    # Rectangles provide an explanatory envelope, not magnet engineering dimensions.
    ax.add_patch(Rectangle(
        (.1, pipe_y - PIPE_HALF_Y_M * 1e3),
        line_length_m - .2, 2 * PIPE_HALF_Y_M * 1e3,
        facecolor = colour, alpha = .15, edgecolor = colour,
    ))
    ax.plot([.1, line_length_m - .1], [pipe_y, pipe_y], '--', color = colour, lw = 1.4)

    for index, start_s in enumerate((.5, check_s_m)):
        magnet_y = case['magnetic_y'][index] * 1e3
        half_y   = DRAW_MAGNET_HALF_Y_M * 1e3
        ax.add_patch(Rectangle(
            (start_s, magnet_y - half_y), QUAD_LENGTH_M, 2 * half_y,
            fill = False, edgecolor = '.25', linewidth = 1.5,
        ))
        ax.plot([start_s, start_s + QUAD_LENGTH_M], [magnet_y, magnet_y],
                color = 'black', lw = 2.4)
        ax.text(start_s + QUAD_LENGTH_M / 2, magnet_y + half_y + .15,
                f'q{index + 1}', ha = 'center')

    ax.axhline(0., color = '.55', ls = ':', linewidth = .9)
    ax.set(
        title  = labels[policy],
        xlabel = 's [m]',
        xlim   = (0., line_length_m),
        ylim   = (-3.3, 3.6),
    )
    ax.grid(alpha = .12)

axes[0].set_ylabel('Vertical position [mm]')
fig.legend(handles = [
    Line2D([], [], color = '.4', ls = '--', label = 'Chamber axis'),
    Line2D([], [], color = 'black', lw = 2.4, label = 'Magnetic axes'),
    Line2D([], [], marker = 's', mfc = 'white', mec = '.25', ls = '', label = 'Schematic magnet envelope'),
], loc = 'lower center', ncol = 3, frameon = False, fontsize = 9)
fig.tight_layout(rect = (0., .09, 1., .92))

########################################
# Plot the native transverse section and overlay the tracked probes
########################################
fig, axes = plt.subplots(1, 3, figsize = (11.5, 5.3), sharex = True, sharey = True)
fig.suptitle(f'Frozen aperture check at s = {check_s_m:g} m, t = {INSPECT_TIME_S:g} s',
             fontsize = 13, y = .98)

# Zoom to the same physical region in each case, inside the probe grid.
span_m   = max(2.6 * PIPE_HALF_X_M, vertical_limits[1] - vertical_limits[0] + .4e-3)
centre_y = (vertical_limits[0] + vertical_limits[1]) / 2

for ax, (policy, case) in zip(axes, cases.items()):
    if policy != 'fixed':
        cases['fixed']['aperture'].plot_transverse(
            s_positions   = [check_s_m],
            show_envelope = False,
            ax            = ax,
        )

    case['aperture'].plot_transverse(
        s_positions   = [check_s_m],
        show_envelope = False,
        ax            = ax,
    )

    # The native renderer draws the section; style its line for comparison.
    ax.lines[-1].set_color(colours[policy])
    ax.lines[-1].set_linestyle('-')
    ax.lines[-1].set_linewidth(2.)
    ax.lines[-1].set_zorder(4)

    beam = case['beam_xy']
    for accepted, colour in [(False, '#ba4e4e'), (True, '#257a45')]:
        selected = case['alive'] == accepted
        ax.scatter(beam[selected, 0], beam[selected, 1],
                   s = 5, color = colour, alpha = .65, zorder = 3)

    ax.plot(case['magnetic_x'][1], case['magnetic_y'][1], '+',
            color = 'black', ms = 12, mew = 1.7, zorder = 5)
    ax.plot(case['pipe_table'].total_X[0], case['pipe_table'].total_Y[0], 'o',
            mfc = 'white', mec = colours[policy], ms = 5, zorder = 5)

    ax.set_title(f'{labels[policy]}\nChamber y = {case["pipe_table"].total_Y[0] * 1e3:+.3f} mm',
                 fontsize = 11, pad = 12)
    ax.set(
        xlabel = 'x [mm]',
        xlim   = (PIPE_X_M - span_m / 2, PIPE_X_M + span_m / 2),
        ylim   = (centre_y - span_m / 2, centre_y + span_m / 2),
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value * 1e3:g}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value * 1e3:g}'))
    ax.legend().remove()
    ax.grid(alpha = .15)

axes[0].set_ylabel('y [mm]')
fig.legend(handles = [
    Line2D([], [], color = 'gray', ls = '--', label = 'Adopted chamber section'),
    Line2D([], [], color = '.3', lw = 2., label = 'Frozen chamber section'),
    Line2D([], [], marker = '+', color = 'black', ls = '', ms = 10, label = 'q2 magnetic axis'),
    Line2D([], [], marker = 'o', mfc = 'white', mec = '.4', color = '.4', ls = '', label = 'Chamber centre'),
    Line2D([], [], marker = '.', color = '#257a45', ls = '', label = 'Survives aperture check'),
    Line2D([], [], marker = '.', color = '#ba4e4e', ls = '', label = 'Lost at aperture check'),
], loc = 'lower center', ncol = 3, frameon = False, fontsize = 9)
fig.subplots_adjust(left = .07, right = .98, bottom = .20, top = .79, wspace = .12)

plt.show()
