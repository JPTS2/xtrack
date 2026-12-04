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
from matplotlib.patches import Polygon

################################################################################
# User parameters
################################################################################

########################################
# Wiggler field and mechanical motion
########################################
N_POLES               = 7
SEGMENTS_PER_POLE     = 4
POLE_LENGTH_M         = .4
FIELD_FREE_LENGTH_M   = .1
FIELD_PEAK_T          = 1.2
GRADIENT_PEAK_T_PER_M = 2.
FIELD_OFFSET_X_M      = 20e-6
P0C_EV                = 4.5e9

WIGGLER_INSTALL_X_M = 50e-6
WIGGLER_SWAY_M      = 100e-6
WIGGLER_SWAY_HZ     = 5.
WIGGLER_YAW_RAD     = 80e-6
WIGGLER_YAW_HZ      = 8.

########################################
# Independent axis of a solenoid
########################################
SOL_SEGMENT_LENGTH_M = .5
KS_PER_M             = .12
K1L_PER_M            = .08

CHART_DESIGN_X_M = -5e-6
AXIS_DESIGN_X_M  = 25e-6
AXIS_DESIGN_Y_M  = -10e-6
CHART_INSTALL_M  = 10e-6
AXIS_INSTALL_M   = -8e-6
CHART_SWAY_M     = 20e-6
CHART_SWAY_HZ    = 6.
AXIS_SWAY_X_M    = 6e-6
AXIS_SWAY_Y_M    = 4e-6
AXIS_SWAY_HZ     = 27.

########################################
# Inspection and visualisation
########################################
INSPECT_TIME_S  = .05
DISPLAY_GAIN    = 1000.
WIGGLER_WIDTH_M = .3

wiggler_times  = np.linspace(0., .6, 121)
solenoid_times = np.linspace(0., .6, 601)

################################################################################
# A. Move the complete field map of a wiggler
################################################################################

########################################
# Build a continuous alternating field
########################################
wiggler_env = xt.Environment()

# A smooth quartic pole profile, with zero field and slope at each pole edge.
u     = np.linspace(0., 1., SEGMENTS_PER_POLE + 1)
shape = 16 * u**2 * (1 - u)**2
slope = 32 * u * (1 - u) * (1 - 2*u) / POLE_LENGTH_M
area  = 16 * (u**3/3 - u**4/2 + u**5/5)
mean  = np.diff(area) / np.diff(u)

segment_length = POLE_LENGTH_M / SEGMENTS_PER_POLE
segments       = []

for pole in range(N_POLES):

    # Half-strength end poles approximately close the reference excursion.
    strength = (-1)**pole * FIELD_PEAK_T
    if pole in (0, N_POLES - 1):
        strength *= .5

    for index in range(SEGMENTS_PER_POLE):
        name = f'wiggler.p{pole + 1}.s{index + 1}'

        coefficients = np.array([
            shape[index],     slope[index],
            shape[index + 1], slope[index + 1],
            mean[index],
        ])

        # A small gradient makes the orbit sensitive to transverse displacement.
        wiggler_env.elements[name] = xt.SplineBoris(
            length  = segment_length,
            n_steps = 8,
            shift_x = FIELD_OFFSET_X_M,
            by      = (
                xt.Spline4(*(strength * coefficients)),
                xt.Spline4(*(GRADIENT_PEAK_T_PER_M * coefficients)),
            ),
        )
        segments.append(name)

# Place the chart changes in field-free regions, outside the field map.
for name in ('wiggler.entrance', 'wiggler.exit'):
    wiggler_env.new(name, xt.Drift, length = FIELD_FREE_LENGTH_M, model = 'exact')

wiggler_env.new('observation', xt.Drift, length = .5, model = 'exact')
assembly_elements = ['wiggler.entrance', *segments, 'wiggler.exit']
wiggler           = wiggler_env.new_line(
    name       = 'wiggler_line',
    components = assembly_elements + ['observation'],
)
wiggler.set_particle_ref('positron', p0c = P0C_EV)

########################################
# Survey and track the design field
########################################
design_survey = wiggler.survey(include_element_frames = True)
launch        = wiggler.build_particles(x = 0., y = 0.)
particles     = launch.copy()

wiggler.track(particles, turn_by_turn_monitor = 'ONE_TURN_EBE')
monitor = wiggler.record_last_track

design_trajectory = (
    design_survey.XYZ
    + monitor.x[0, :, None] * design_survey.ex
    + monitor.y[0, :, None] * design_survey.ey
)
design_exit_x = particles.x[0]

########################################
# Assign one mechanical body to the complete field map
########################################
wiggler_mech = wiggler_env.mechanics

# SplineBoris has internal field offsets, not general mechanical alignment.
assembly = wiggler.mechanics.new_body(
    'wiggler',
    rigid_section = ('wiggler.entrance', 'wiggler.exit'),
)

assembly.installation.shift_x = WIGGLER_INSTALL_X_M

sway = xt.mechanics.Harmonic(
    amplitude    = WIGGLER_SWAY_M,
    frequency_hz = WIGGLER_SWAY_HZ,
)
yaw = xt.mechanics.Harmonic(
    amplitude    = WIGGLER_YAW_RAD,
    frequency_hz = WIGGLER_YAW_HZ,
    unit         = 'rad',
)

wiggler_mech.add_source('sway', sway, targets = assembly.name, component = 'x')
wiggler_mech.add_source('yaw', yaw, targets = assembly.name, component = 'yaw')

########################################
# Apply a pose and track through the moved field
########################################
wiggler_mech.apply(time_s = INSPECT_TIME_S)

moving_survey = wiggler.survey(
    include_element_frames = True,
    include_mechanics      = True,
)

particles = launch.copy()
wiggler.track(particles, turn_by_turn_monitor = 'ONE_TURN_EBE')
monitor = wiggler.record_last_track

moving_trajectory = (
    moving_survey.XYZ
    + monitor.x[0, :, None] * moving_survey.ex
    + monitor.y[0, :, None] * moving_survey.ey
)

# Compare corresponding element entrances in world coordinates.
# The entrance planes inside the moved chart are themselves displaced.
same_elements = np.isin(moving_survey.name, design_survey.name)
orbit_change  = moving_trajectory[same_elements, 0] - design_trajectory[:, 0]

print('A. Rigid wiggler field assembly\n------------------------------')
print('Tracking sequence (first and last field segments shown)\n'
      '-------------------------------------------------------')
table = wiggler.get_table()
table.rows[
    ['wiggler..entry_translation', 'wiggler..entry_rotation',
     'wiggler.entrance', segments[0], segments[-1], 'wiggler.exit',
     'wiggler..exit_translation', 'wiggler..exit_rotation', 'observation'],
].cols['name element_type s'].show(maxwidth = 'full')

print(f'\nApplied tracking chart at t = {INSPECT_TIME_S:.3f} s\n'
      '--------------------------------------')
moving_survey.rows[[segments[0], segments[-1]]].cols[
    'name mechanical_body X Z'
].show()

print('\nIntrinsic field offsets remain unchanged [m]\n'
      '--------------------------------------------')
wiggler.get_table(attr = True).rows[[segments[0], segments[-1]]].cols[
    'name shift_x'
].show()

########################################
# Track independent injections through successive frozen poses
########################################
exit_x = np.zeros(len(wiggler_times))

for index, time_s in enumerate(wiggler_times):
    wiggler_mech.apply(time_s = time_s)
    particles = launch.copy()
    wiggler.track(particles)
    exit_x[index] = particles.x[0]

########################################
# Read the field profile and both assembly reference axes
########################################
profile_s = []
profile_b = []

for index, name in enumerate(segments):
    local_s = np.linspace(0., segment_length, 20)
    profile_s.extend(FIELD_FREE_LENGTH_M + index * segment_length + local_s)
    profile_b.extend(wiggler[name].get_field(FIELD_OFFSET_X_M, 0., local_s)[1])

faces = [(name, 'elem_start') for name in assembly_elements]
faces.append(('wiggler.exit', 'elem_end'))

design_axis = np.array([design_survey.get_frame(n, which=w).XYZ for n, w in faces])
moving_axis = np.array([moving_survey.get_frame(n, which=w).XYZ for n, w in faces])

########################################
# Restore the original tracking sequence
########################################
wiggler_mech.clear()

print('\nRestored tracking sequence\n--------------------------')
print(f'{len(segments)} field segments and three drifts; '
      f'{len(wiggler.element_names)} elements in total.')

################################################################################
# B. Move a solenoid axis relative to its multipole chart
################################################################################

########################################
# Build an overlapping solenoid and quadrupole field
########################################
solenoid_env = xt.Environment()

solenoid_names = ['sol.entrance', 'sol.overlap', 'sol.exit']
profiles       = [(0., KS_PER_M), (KS_PER_M, KS_PER_M), (KS_PER_M, 0.)]

for name, profile in zip(solenoid_names, profiles):
    solenoid_env.new(
        name, xt.VariableSolenoid,
        length     = SOL_SEGMENT_LENGTH_M,
        ks_profile = profile,
        knl        = [0., K1L_PER_M if name == 'sol.overlap' else 0.],
        shift_x    = CHART_DESIGN_X_M,
        x0         = AXIS_DESIGN_X_M,
        y0         = AXIS_DESIGN_Y_M,
    )

solenoid = solenoid_env.new_line(name = 'solenoid_line', components = solenoid_names)
solenoid.set_particle_ref('positron', p0c = P0C_EV)

solenoid_launch = solenoid.build_particles(x = 20e-6, y = 10e-6)
particles       = solenoid_launch.copy()
solenoid.track(particles)
solenoid_design_exit = np.array([particles.x[0], particles.y[0]])

########################################
# Adopt the existing alignment of both fields
########################################
solenoid_mech = solenoid_env.mechanics
solenoid.mechanics.adopt_reference()

chart = solenoid.mechanics.new_body('multipole_chart', elements = solenoid_names)

# The local x0/y0 fields describe an independent axis in the common chart.
axis = solenoid.mechanics.new_solenoid_axis('solenoid_axis', elements = solenoid_names)

chart.installation.shift_x = CHART_INSTALL_M
axis.installation.shift_x  = AXIS_INSTALL_M

########################################
# Add common sway and independent transverse motion
########################################
chart_sway = xt.mechanics.Harmonic(
    amplitude    = CHART_SWAY_M,
    frequency_hz = CHART_SWAY_HZ,
)

axis_sway_x = xt.mechanics.Harmonic(
    amplitude    = AXIS_SWAY_X_M,
    frequency_hz = AXIS_SWAY_HZ,
)

axis_sway_y = xt.mechanics.Harmonic(
    amplitude    = AXIS_SWAY_Y_M,
    frequency_hz = AXIS_SWAY_HZ,
    phase_rad    = np.pi / 2,
)

solenoid_mech.add_source('chart_sway', chart_sway, targets = chart.name, component = 'x')
solenoid_mech.add_source('axis_x', axis_sway_x, targets = axis.name, component = 'x')
solenoid_mech.add_source('axis_y', axis_sway_y, targets = axis.name, component = 'y')

########################################
# Inspect the common chart and independent local axis
########################################
solenoid_mech.apply(time_s = INSPECT_TIME_S)

print('\nB. Independent solenoid axis\n----------------------------')
print(f'Local x0/y0 at t = {INSPECT_TIME_S:.3f} s [m]\n'
      '------------------------------')
solenoid.mechanics.get_solenoid_axis_table().show(maxwidth = 'full')

print('\nCommon chart alignment [m]\n--------------------------')
solenoid.get_table(attr = True).rows[solenoid_names].cols['name shift_x shift_y'].show()

particles = solenoid_launch.copy()
solenoid.track(particles)
solenoid_exit_change = (np.array([particles.x[0], particles.y[0]])
                        - solenoid_design_exit)
print(f'\nBeam exit change from design: '
      f'x = {solenoid_exit_change[0]*1e6:+.3f} µm, '
      f'y = {solenoid_exit_change[1]*1e6:+.3f} µm')

########################################
# Read physical axes and their time histories
########################################
chart_history = solenoid.mechanics.get_table().rows['sol.overlap'].get_time_series(
    time_s = solenoid_times,
)
axis_history = solenoid_mech.get_table().rows[axis.name].get_time_series(
    time_s = solenoid_times,
)

chart_design = np.array([CHART_DESIGN_X_M, 0.])
axis_design  = chart_design + np.array([AXIS_DESIGN_X_M, AXIS_DESIGN_Y_M])

chart_applied = np.array([solenoid['sol.overlap'].shift_x, solenoid['sol.overlap'].shift_y])
axis_local    = np.array([solenoid['sol.overlap'].x0, solenoid['sol.overlap'].y0])
axis_applied  = chart_applied + axis_local

# Read the actual solenoid profile and the interval containing the quadrupole.
solenoid_table = solenoid.get_table().rows[solenoid_names]
solenoid_s     = np.r_[solenoid_table.s, solenoid.get_length()]
solenoid_ks    = np.r_[[solenoid[name].ks_profile[0] for name in solenoid_names],
                       solenoid[solenoid_names[-1]].ks_profile[-1]]
quad_start, quad_end = solenoid_s[1:3]

# Relative pitch, yaw or longitudinal displacement is not represented by x0/y0.

################################################################################
# Plotting
################################################################################

########################################
# A. Wiggler field, assembly and tracked beam
########################################
fig        = plt.figure(figsize = (11.5, 8.2), layout = 'constrained')
grid       = fig.add_gridspec(2, 2, height_ratios = [1., 1.4])
orbit_grid = grid[1, 0].subgridspec(2, 1, height_ratios = [1., .8])

ax_field    = fig.add_subplot(grid[0, 0])
ax_geometry = fig.add_subplot(grid[0, 1])
ax_orbit    = fig.add_subplot(orbit_grid[0])
ax_delta    = fig.add_subplot(orbit_grid[1], sharex = ax_orbit)
ax_exit     = fig.add_subplot(grid[1, 1])
fig.suptitle('A. One physical wiggler, many field-map segments', fontweight = 'bold')

ax = ax_field
ax.plot(profile_s, profile_b, color = '#396b9c', lw = 2.)
ax.axhline(0., color = '.45', lw = .8)
for s in FIELD_FREE_LENGTH_M + np.arange(N_POLES + 1) * POLE_LENGTH_M:
    ax.axvline(s, color = '.75', lw = .7, ls = ':')
ax.set(xlabel = 's [m]', ylabel = r'$B_y$ [T]', title = 'Alternating vertical field')
ax.set_xlim(0., 2 * FIELD_FREE_LENGTH_M + N_POLES * POLE_LENGTH_M)

ax           = ax_geometry
display_axis = design_axis + DISPLAY_GAIN * (moving_axis - design_axis)
for axis_points, color, style, label in [
    (design_axis, '.45', '--', 'Nominal'),
    (display_axis, '#396b9c', '-', 'Applied'),
]:
    ends       = axis_points[[0, -1]][:, [2, 0]]
    direction  = ends[1] - ends[0]
    normal     = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    half_width = WIGGLER_WIDTH_M / 2 * normal
    corners    = np.array([ends[0]-half_width, ends[1]-half_width,
                        ends[1]+half_width, ends[0]+half_width])
    ax.add_patch(Polygon(
        corners, closed = True, facecolor = color if style == '-' else 'none',
        edgecolor = color, alpha = .24 if style == '-' else .8, ls = style, lw = 1.5,
    ))
    ax.plot(axis_points[:, 2], axis_points[:, 0], color = color, ls = style, label = label)

# Pole divisions show that the whole segmented field moves together.
for index in range(1, len(display_axis) - 1, SEGMENTS_PER_POLE):
    point = display_axis[index, [2, 0]]
    ax.plot([point[0]-half_width[0], point[0]+half_width[0]],
            [point[1]-half_width[1], point[1]+half_width[1]],
            color = '#396b9c', alpha = .5, lw = .9)

ax.autoscale()
ax.margins(y = .25)
ax.set(xlabel = 'Z [m]', ylabel = 'X [m]',
       title = f'Assembly pose at {INSPECT_TIME_S:.2f} s (motion ×{DISPLAY_GAIN:.0f})')
ax.legend(frameon = False, loc = 'upper left')

ax = ax_orbit
ax.plot(design_trajectory[:, 2], design_trajectory[:, 0] * 1e3,
        color = '.45', lw = 1.8)
ax.axvline(2 * FIELD_FREE_LENGTH_M + N_POLES * POLE_LENGTH_M, color = '.5', ls = ':')
ax.set(ylabel = 'Beam X [mm]', title = 'Design beam trajectory')
ax.tick_params(labelbottom = False)

ax = ax_delta
ax.plot(design_survey.s, orbit_change * 1e6, color = '#396b9c', lw = 1.7)
ax.plot(design_survey.s[-1], orbit_change[-1] * 1e6,
        'o', color = '#396b9c', ms = 5)
ax.axhline(0., color = '.5', lw = .8)
ax.axvline(2 * FIELD_FREE_LENGTH_M + N_POLES * POLE_LENGTH_M, color = '.5', ls = ':')
ax.set(xlabel = 'Corresponding design s [m]', ylabel = 'Change in X [µm]',
       title = f'Beam displacement at {INSPECT_TIME_S:.2f} s')

ax = ax_exit
ax.plot(wiggler_times, (exit_x - design_exit_x) * 1e6, color = '#396b9c', lw = 2.)
ax.axvline(INSPECT_TIME_S, color = '.5', ls = ':')
ax.plot(INSPECT_TIME_S, orbit_change[-1] * 1e6, 'o', color = '#396b9c', ms = 5)
ax.annotate(f'{orbit_change[-1]*1e6:.1f} µm',
            xy = (INSPECT_TIME_S, orbit_change[-1]*1e6),
            xytext = (12, 8), textcoords = 'offset points', color = '#396b9c')
ax.set(xlabel = 'Physical time [s]', ylabel = 'Beam exit change [µm]',
       title = 'Response to assembly vibration')

for ax in (ax_field, ax_geometry, ax_orbit, ax_delta, ax_exit):
    ax.grid(alpha = .15)

########################################
# B. Independent solenoid x0/y0 and common motion
########################################
fig, axes = plt.subplots(2, 2, figsize = (11.5, 6.6), layout = 'constrained')
ax_profile, ax_world, ax_cross, ax_local = axes.ravel()
fig.suptitle('B. Independent transverse solenoid axis', fontweight = 'bold')

chart_color = '#396b9c'
axis_color  = '#b76d32'

########################################
# Locate the two overlapping fields
########################################
ax_profile.axvspan(quad_start, quad_end, color = chart_color, alpha = .16)
ax_profile.plot(solenoid_s, solenoid_ks, color = axis_color, lw = 2.)
ax_profile.text((quad_start + quad_end)/2, .5*KS_PER_M,
                'Embedded quadrupole', ha = 'center', color = chart_color)
ax_profile.set(xlabel = 's [m]', ylabel = r'$k_s$ [m$^{-1}$]',
               title = 'One solenoid profile, embedded multipole')
ax_profile.set_ylim(0., 1.15*KS_PER_M)
ax_profile.grid(alpha = .15)

########################################
# Inspect local offsets in the displaced chart
########################################
for design, applied, color in [
    (chart_design, chart_applied, chart_color),
    (axis_design, axis_applied, axis_color),
]:
    ax_cross.plot(*(design * 1e6), marker = 'o', mfc = 'none', mec = color,
                  ms = 7, ls = 'none', alpha = .6)
    ax_cross.plot(*(applied * 1e6), marker = 'o', color = color,
                  ms = 9, ls = 'none')

start  = chart_applied * 1e6
stop   = axis_applied * 1e6
corner = np.array([stop[0], start[1]])

ax_cross.annotate('', xy = corner, xytext = start,
                  arrowprops = {'arrowstyle': '<->', 'color': '.3'})
ax_cross.annotate('', xy = stop, xytext = corner,
                  arrowprops = {'arrowstyle': '<->', 'color': '.3'})
ax_cross.text((start[0] + stop[0])/2, start[1] + 1.7,
              fr'$x_0$ = {axis_local[0]*1e6:.1f} µm', ha = 'center')
ax_cross.text(stop[0] - 1.8, (start[1] + stop[1])/2,
              fr'$y_0$ = {axis_local[1]*1e6:.1f} µm',
              ha = 'right', va = 'center')
ax_cross.text(start[0] - 2., start[1] + 3.5, 'Multipole axis',
              ha = 'right', color = chart_color)
ax_cross.text(stop[0], stop[1] - 4., 'Solenoid axis',
              ha = 'center', color = axis_color)
ax_cross.set(xlabel = 'World X [µm]', ylabel = 'World Y [µm]',
             title = f'Transverse section at {INSPECT_TIME_S:.2f} s\nOpen markers: design')
ax_cross.set_aspect('equal', adjustable = 'box')
ax_cross.set_xlim(-12., 62.)
ax_cross.set_ylim(-23., 12.)
ax_cross.grid(alpha = .15)

########################################
# Separate absolute and relative motion
########################################
ax_world.plot(solenoid_times, chart_history.total_X * 1e6,
              color = chart_color, label = 'Multipole chart')
ax_world.plot(solenoid_times, axis_history.total_X * 1e6,
              color = axis_color, label = 'Solenoid axis')
ax_world.axvline(INSPECT_TIME_S, color = '.5', ls = ':')
ax_world.set(xlabel = 'Physical time [s]', ylabel = 'World X [µm]',
             title = 'Common sway with additional axis motion')
ax_world.legend(frameon = False, ncol = 2, loc = 'upper center')
ax_world.set_ylim(top = 61.)
ax_world.grid(alpha = .15)

ax_local.plot(solenoid_times, (axis_history.total_X - chart_history.total_X)*1e6,
              color = axis_color, label = r'$x_0$')
ax_local.plot(solenoid_times, (axis_history.total_Y - chart_history.total_Y)*1e6,
              color = '#578c79', label = r'$y_0$')
ax_local.axvline(INSPECT_TIME_S, color = '.5', ls = ':')
ax_local.set(xlabel = 'Physical time [s]', ylabel = 'Local offset [µm]',
             title = 'Relative vibration in the moving chart')
ax_local.grid(alpha = .15)
ax_local.legend(frameon = False, ncol = 2, loc = 'center right')

plt.show()
