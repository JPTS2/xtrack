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

################################################################################
# User parameters
################################################################################

########################################
# Three consecutive field segments
########################################
SEGMENT_LENGTH_M = .5
KS_PER_M         = .12
K1L_PER_M        = .08       # Normal quadrupole integral in the middle segment
P0C_EV           = 45.6e9

########################################
# Deliberate, installed and dynamic positions
########################################
CHART_DESIGN_X_M     = -5e-6
SOLENOID_DESIGN_X0_M = 25e-6  # Measured relative to the multipole chart
CHART_INSTALL_X_M    = 10e-6
AXIS_INSTALL_X_M     = -8e-6
CHART_VIBRATION_M    = 20e-6
CHART_VIBRATION_HZ   = 6.
AXIS_VIBRATION_M     = 6e-6
AXIS_VIBRATION_HZ    = 27.
INSPECT_TIME_S       = .05

################################################################################
# Setup
################################################################################

########################################
# One solenoid profile, with multipoles in its central interval
########################################
env = xt.Environment()

names    = ['sol.entrance', 'sol.overlap', 'sol.exit']
profiles = [(0., KS_PER_M), (KS_PER_M, KS_PER_M), (KS_PER_M, 0.)]
for name, profile in zip(names, profiles):
    env.new(
        name, xt.VariableSolenoid,
        length     = SEGMENT_LENGTH_M,
        ks_profile = profile,
        knl        = [0., K1L_PER_M if name == 'sol.overlap' else 0.],
        shift_x    = CHART_DESIGN_X_M,
        x0         = SOLENOID_DESIGN_X0_M,
    )
line = env.new_line(name = 'line', components = names)
line.set_particle_ref('positron', p0c = P0C_EV)
line.build_tracker()

########################################
# Inspect and track the design field
########################################
design_chart = line['sol.overlap'].shift_x
design_x0    = line['sol.overlap'].x0

launch = line.build_particles(x = 2e-5, y = 1e-5)
particles = launch.copy()
line.track(particles)
design_exit = np.array([particles.x[0], particles.px[0],
                        particles.y[0], particles.py[0]])

################################################################################
# Assign physical owners to the field
################################################################################

########################################
# Adopt the existing chart alignment and relative solenoid centres
########################################
mech      = env.mechanics
line_mech = line.mechanics
line_mech.adopt_reference()

# The chart carries the multipoles and the entire tracking coordinate system.
chart = line_mech.new_girder('multipole_chart', elements = names)

# One axis for all three segments, relative to the common chart.
# Existing x0/y0 are automatically adopted: no alignment is entered again.
axis = line_mech.new_solenoid_axis('solenoid_axis', elements = names)

########################################
# Set static installation errors of the two owners
########################################
chart.installation.shift_x = CHART_INSTALL_X_M
axis.installation.shift_x  = AXIS_INSTALL_X_M

########################################
# Add motion common to both fields, and motion relative to the chart
########################################
chart_motion = xt.mechanics.Harmonic(
    amplitude    = CHART_VIBRATION_M,
    frequency_hz = CHART_VIBRATION_HZ,
)
axis_motion = xt.mechanics.Harmonic(
    amplitude    = AXIS_VIBRATION_M,
    frequency_hz = AXIS_VIBRATION_HZ,
)

mech.add_source('support_sway', chart_motion, targets = chart.name, component = 'x')
mech.add_source('axis_motion', axis_motion, targets = axis.name, component = 'x')

# The relative axis accepts transverse x/y only. For a common finite rigid
# rotation or longitudinal shift, move the chart body. Independent tilt or
# longitudinal deformation of the field profile is not represented by x0/y0.

################################################################################
# Inspect the installed and moving field axes
################################################################################

########################################
# Apply installation only
########################################
mech.apply(disabled_sources = tuple(mech.sources))
installed_chart = line['sol.overlap'].shift_x
installed_x0    = line['sol.overlap'].x0

particles = launch.copy()
line.track(particles)
installed_exit = np.array([particles.x[0], particles.px[0],
                           particles.y[0], particles.py[0]])

########################################
# Freeze chart vibration with the relative axis held at its installed offset
########################################
mech.apply(time_s = INSPECT_TIME_S, disabled_sources = 'axis_motion')
chart_only_shift = line['sol.overlap'].shift_x
chart_only_x0    = line['sol.overlap'].x0

particles = launch.copy()
line.track(particles)
chart_only_exit = np.array([particles.x[0], particles.px[0],
                           particles.y[0], particles.py[0]])

########################################
# Freeze both fields at a chosen physical time
########################################
mech.apply(time_s = INSPECT_TIME_S)
moving_chart = line['sol.overlap'].shift_x
moving_x0    = line['sol.overlap'].x0

particles = launch.copy()
line.track(particles)
moving_exit = np.array([particles.x[0], particles.px[0],
                        particles.y[0], particles.py[0]])

########################################
# The usual tables expose both physical owners
########################################
print('Field assembly hierarchy\n------------------------')
print('Each tracking segment appears under its chart and its independent field-axis binding.')
line_mech.get_hierarchy_table().cols['name parent binding depth'].show(maxwidth = 'full')

print(f'\nLocal solenoid-axis offsets at t = {INSPECT_TIME_S:.3f} s [m]')
line_mech.get_solenoid_axis_table().show(maxwidth = 'full')
print('The independent solenoid axis can translate in x and y; rigid rotations belong to the chart.')

########################################
# Compare the design, installed and moving field-centre positions
########################################
states = ['Design', 'Installed', 'Chart vibration only', 'Chart and axis vibration']
chart_x = np.array([design_chart, installed_chart, chart_only_shift, moving_chart])
axis_x0 = np.array([design_x0, installed_x0, chart_only_x0, moving_x0])

positions = xt.Table(data = {
    'name':         np.array(states),
    'Chart [µm]':   chart_x * 1e6,
    'Solenoid [µm]': (chart_x + axis_x0) * 1e6,
    'Local x0 [µm]': axis_x0 * 1e6,
})
print('\nHorizontal field-centre positions in survey coordinates')
positions.show(maxwidth = 'full', digits = 3, fixed = 'f')

########################################
# Compare the tracked beam exits
########################################
exits = np.array([design_exit, installed_exit, chart_only_exit, moving_exit])
delta = (exits - design_exit) * 1e6

exit_table = xt.Table(data = {
    'name':      np.array(states),
    'x [µm]':    delta[:, 0],
    'px [µrad]': delta[:, 1],
    'y [µm]':    delta[:, 2],
    'py [µrad]': delta[:, 3],
})
print('\nChanges in beam exit relative to design')
exit_table.show(maxwidth = 'full', digits = 4, fixed = 'f')

########################################
# Read the native field profile and complete pose histories
########################################
times         = np.linspace(0., .4, 241)
chart_history = line_mech.get_table().rows['sol.overlap'].get_time_series(time_s = times)
axis_history  = mech.get_table().rows[axis.name].get_time_series(time_s = times)

boundaries = np.append(line.get_table().rows[names].s, line.get_length())
field_ks   = np.array([
    line[name].ks_profile[0] for name in names
] + [line[names[-1]].ks_profile[-1]])

################################################################################
# Plotting
################################################################################

########################################
# Field profile and frozen geometry
########################################
midpoint = .5 * (boundaries[1] + boundaries[2])
figure = plt.figure(figsize = (11, 6.2), layout = 'constrained')
grid = figure.add_gridspec(2, 2, height_ratios = [1., 1.5])
ax_profile = figure.add_subplot(grid[0, :])
ax_positions = figure.add_subplot(grid[1, 0])
ax_history = figure.add_subplot(grid[1, 1])

chart_color = '#255c99'
axis_color = '#bd601b'
overlap_color = '#dbe8f4'

ax_profile.axvspan(boundaries[1], boundaries[2], color = overlap_color)
ax_profile.plot(boundaries, field_ks,
                color = axis_color, lw = 2.5, label = 'Longitudinal solenoid field')
ax_profile.text(midpoint, .3*KS_PER_M, 'Quadrupole field in this chart interval',
                ha = 'center', color = chart_color)
for boundary in boundaries[1:-1]:
    ax_profile.axvline(boundary, color = '.55', ls = ':')
ax_profile.set(xlabel = 'Reference longitudinal position s [m]',
               ylabel = r'$k_s$ [m$^{-1}$]', xlim = (0., boundaries[-1]),
               ylim = (0., KS_PER_M*1.24), title = 'One field profile, three tracking segments')
ax_profile.legend(loc = 'upper left', frameon = False)

ax_positions.axvspan(boundaries[1], boundaries[2], color = overlap_color)
ax_positions.axhline(design_chart * 1e6, color = chart_color, ls = ':', alpha = .8)
ax_positions.axhline((design_chart + design_x0) * 1e6,
                     color = axis_color, ls = ':', alpha = .8)
ax_positions.plot(boundaries, np.full(4, moving_chart*1e6),
                  color = chart_color, lw = 2.5, label = 'Multipole chart')
ax_positions.plot(boundaries, np.full(4, (moving_chart+moving_x0)*1e6),
                  color = axis_color, lw = 2.5, label = 'Solenoid field axis')
ax_positions.annotate('', xy = (midpoint, (moving_chart+moving_x0)*1e6),
                      xytext = (midpoint, moving_chart*1e6),
                      arrowprops = {'arrowstyle': '<->', 'color': '.25'})
ax_positions.text(midpoint+.08*SEGMENT_LENGTH_M, (moving_chart+.5*moving_x0)*1e6, r'$x_0$',
                  va = 'center', color = '.25')
ax_positions.set(xlim = (0., boundaries[-1]),
                 xlabel = 's [m]', ylabel = 'Horizontal position [µm]',
                 title = f'Frozen geometry at {INSPECT_TIME_S:.3f} s\nDotted lines: deliberate design')
ax_positions.legend(loc = 'center right', bbox_to_anchor = (1., .25),
                    frameon = False)

ax_history.plot(times, chart_history.total_X*1e6, color = chart_color,
                lw = 2., label = 'Multipole chart')
ax_history.plot(times, axis_history.total_X*1e6, color = axis_color,
                lw = 2., label = 'Solenoid field axis')
ax_history.axvline(INSPECT_TIME_S, ls = ':', color = '.3')
ax_history.set(xlabel = 'Physical time [s]', ylabel = 'Horizontal position [µm]',
               title = 'Common sway and additional relative axis motion')
ax_history.grid(alpha = .2)

plt.show()
