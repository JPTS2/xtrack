# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import numpy as np
import xtrack as xt

################################################################################
# User parameters
################################################################################

########################################
# Alternative support geometries at the same nominal location
########################################
SUPPORT_LENGTH_M = 2.2
SUPPORT_WIDTH_M  = .8
SUPPORT_HEIGHT_M = .5
CONTACT_WIDTH_M  = .2                     # Floor contact of each foot
PILLAR_SPACING_M = 1.8
FOOT_SPACING_M   = .6
GROUND_PEAK_M    = .8e-6
GROUND_HZ        = 10.
WAVE_SPEED_M_S   = 35.
RIGID_TIME_S     = .015
WAVELENGTHS_M    = np.geomspace(.5, 100., 161)

########################################
# Illustrative cantilever geometry
########################################
LENGTH_M          = 3.0
STATIONS_M        = np.array([0.9, 2.4])   # Distance from the clamp [m]
MAGNET_LENGTH_M   = 0.5
MAGNET_HEIGHT_M   = 0.4
AXIS_HEIGHT_M     = 0.3                   # Magnetic axis above neutral axis [m]
BOLT_CONTACT_M    = 0.03                  # Bolt washer on the wall plate [m]
BRACKET_CONTACT_M = 0.1                   # Magnet bracket on its port [m]

########################################
# Prescribed clamp motion and bending
########################################
CLAMP_PEAK_M      = 0.2e-6
CLAMP_HZ          = 5.0
TIP_PEAK_M        = 1.0e-6                # Bending relative to the clamp [m]
BENDING_HZ        = 10.0
TWIST_PEAK_RAD    = 1.5e-6
TWIST_HZ          = 15.
INSPECT_TIME_S    = 0.025
HISTORY_S         = 0.2
DISPLAY_GAIN      = 2e5                   # Magnifies displacement and angle for display

################################################################################
# Compare three alternative rigid support arrangements
################################################################################

########################################
# Define a common survey reference for the three alternatives
########################################
# These are alternative models of the same support, not three co-located
# accelerator assemblies. A survey marker locates the top centre of each
# support; no tracking element needs to be attached to the alternatives.
floor_env  = xt.Environment()
floor_mech = floor_env.mechanics
floor_env.new('support_centre', xt.Marker)
floor_line = floor_env.new_line(components = ['support_centre'])
half_s       = PILLAR_SPACING_M / 2
half_x       = FOOT_SPACING_M / 2

########################################
# Describe where each support rests on the floor
########################################
# Each body only describes how it rests on the body below it: here, the
# floor. Supports are columns of body-frame coordinates (x, y, s) [m] from
# the datum; all feet lie on the floor, 0.5 m below it. Their floor normal
# is the default body-local +y, and each foot touches the floor across its
# contact width. The fit does not solve for the forces on a bolted, sliding
# or resting support.
foot_y = -SUPPORT_HEIGHT_M
stand = floor_line.mechanics.new_girder(
    'stand',
    at       = 'support_centre@centre',
    supports = dict(x = [0.], y = [foot_y], s = [0.],
                    contact_width = CONTACT_WIDTH_M),
)
pillars = floor_line.mechanics.new_girder(
    'pillars',
    at       = 'support_centre@centre',
    supports = dict(x = [0., 0.], y = [foot_y] * 2, s = [-half_s, half_s],
                    contact_width = CONTACT_WIDTH_M),
)
table = floor_line.mechanics.new_girder(
    'table',
    at       = 'support_centre@centre',
    supports = dict(x = [-half_x, half_x, -half_x, half_x],
                    y = [foot_y] * 4,
                    s = [-half_s, -half_s, half_s, half_s],
                    contact_width = CONTACT_WIDTH_M),
)

print('Nominal supports on the floor [m]\n----------------------------------')
connections = floor_mech.get_connection_table()
connections.cols['name to x y s X Y Z'].show(maxwidth = 'full', digits = 3, fixed = 'f')

################################################################################
# Apply the same travelling ground wave to all three supports
################################################################################

########################################
# Define the coherent vertical ground wave
########################################
times = np.linspace(0., HISTORY_S, 401)
harmonic = xt.mechanics.Harmonic(
    amplitude    = GROUND_PEAK_M,
    frequency_hz = GROUND_HZ,
)
wave = xt.mechanics.PlaneWave(
    source       = harmonic,
    direction    = (1., 0., 1.),
    speed_m_s    = WAVE_SPEED_M_S,
    polarization = (0., 1., 0.),
)

########################################
# Bind the ground wave to the supported bodies
########################################
# The ground is a source: each target samples the field across the floor
# contacts of its supports, and moves as the rigid body that best follows
# them. A single stand therefore tilts with the floor, and two pillars roll
# with the floor beneath them. One rule applies to every body.
floor_mech.add_source('ground', wave, targets = ['stand', 'pillars', 'table'])

########################################
# Inspect the same fit with its residual
########################################
# compute_support_motion evaluates what the bound source applies, and
# returns how far each body cannot follow its supports. It binds nothing.
motion, residual = floor_mech.compute_support_motion(
    wave,
    time_s = times,
)

########################################
# Inspect the motion at a chosen physical time
########################################
supports      = (stand, pillars, table)
index         = np.argmin(np.abs(times - RIGID_TIME_S))
floor_poses = floor_mech.get_body_poses(time_s = RIGID_TIME_S)
pose_table    = xt.Table(data = {
    'name':              np.array([body.name for body in supports]),
    'Supports':          np.array([len(body.supports) for body in supports]),
    'X [µm]':           np.array([floor_poses[body.name].X for body in supports]) * 1e6,
    'Y [µm]':           np.array([floor_poses[body.name].Y - body.nominal_frame.Y
                                  for body in supports]) * 1e6,
    'Pitch [µrad]':     np.array([floor_poses[body.name].phi for body in supports]) * 1e6,
    'Roll [µrad]':      np.array([floor_poses[body.name].psi for body in supports]) * 1e6,
    'Fit RMS [µm]':     residual[index] * 1e6,
})
print(f'\nMotion of support anchors at t = {RIGID_TIME_S * 1e3:g} ms\n'
      '----------------------------------------')
pose_table.show(maxwidth = 'full', digits = 3, fixed = 'f')
print('Fit RMS measures incompatible support displacement, not force or lift-off.')

################################################################################
# Visualise the rigid support arrangements
################################################################################

########################################
# Compare the physical elevation and support footprints
########################################
fig, axes = plt.subplots(2, 3, figsize = (12., 4.9))
labels  = ('Central stand', 'Two pillars', 'Four-legged table')
colours = ('#bd8b42', 'tab:blue', 'tab:green')
for column, (body, label, colour) in enumerate(zip(supports, labels, colours)):
    feet_table = body.supports
    field = xt.mechanics.sample_field(
        wave,
        time_s      = times,
        positions_m = np.column_stack((feet_table.X, feet_table.Y, feet_table.Z)),
    )
    feet = np.column_stack((feet_table.x, feet_table.y, feet_table.s))
    ax   = axes[0, column]

    # Nominal elevation. The front and back table legs overlap in this view.
    ax.add_patch(Rectangle((-1.25, -.07), 2.5, .07,
                           facecolor = '.75', edgecolor = '.5'))
    for station in np.unique(feet[:, 2]):
        width = .28 if len(feet) == 1 else .14
        ax.add_patch(Rectangle((station-width/2, 0.), width, SUPPORT_HEIGHT_M,
                               facecolor = '.65', edgecolor = '.3'))
    ax.add_patch(Rectangle((-SUPPORT_LENGTH_M/2, SUPPORT_HEIGHT_M),
                           SUPPORT_LENGTH_M, .12, facecolor = colour,
                           edgecolor = '.25'))
    ax.plot(0., SUPPORT_HEIGHT_M, marker = '+', color = '.15', ms = 12, mew = 1.8)
    ax.set(xlim = (-1.4, 1.4), ylim = (-.12, .78), aspect = 'equal', title = label)
    ax.set_xlabel('Local s [m]')
    if column == 0:
        ax.set_ylabel('Height above floor [m]')

    # Plan view of the supports with their instantaneous floor displacements.
    ax = axes[1, column]
    ax.add_patch(Rectangle((-SUPPORT_LENGTH_M/2, -SUPPORT_WIDTH_M/2),
                           SUPPORT_LENGTH_M, SUPPORT_WIDTH_M,
                           facecolor = colour, alpha = .15, edgecolor = colour))
    ax.scatter(feet[:, 2], feet[:, 0], color = colour, s = 45, zorder = 3)
    for foot, dy in zip(feet, field.values[index, :, 1]):
        label_y = (.53 if foot[0] >= 0 else -.53) if len(feet) > 2 else .19
        ax.text(foot[2], label_y, f'{dy*1e6:+.2f} µm',
                ha = 'center', va = 'center', fontsize = 9)
    ax.set(xlim = (-1.4, 1.4), ylim = (-.7, .7), aspect = 'equal',
           xlabel = 'Local s [m]')
    if column == 0:
        ax.set_ylabel('Local x [m]')
fig.suptitle(f'Alternative supports: nominal elevation and floor displacement at '
             f'{RIGID_TIME_S*1e3:g} ms')
fig.tight_layout()

########################################
# Scan the wavelength at fixed ground displacement amplitude
########################################
# The sine and cosine samples give the harmonic amplitude. The finite-pose
# correction is negligible at this micrometre-scale displacement.
phase_times = np.array([0., 1 / (4 * GROUND_HZ)])
gains       = np.zeros((len(WAVELENGTHS_M), len(supports)))
for index, wavelength in enumerate(WAVELENGTHS_M):
    scan_wave = xt.mechanics.PlaneWave(
        source       = harmonic,
        direction    = (1., 0., 1.),
        speed_m_s    = wavelength * GROUND_HZ,
        polarization = (0., 1., 0.),
    )
    scan_motion, _ = floor_mech.compute_support_motion(scan_wave, time_s = phase_times)
    gains[index] = np.linalg.norm(scan_motion.values[:, :, 1], axis = 0) / GROUND_PEAK_M

########################################
# Compare vertical motion, sway, tilt and wavelength response
########################################
fig, axes = plt.subplots(2, 2, figsize = (11., 6.7))
for body, label, colour, style in zip(supports, labels, colours, ('--', '-.', '-')):
    history = motion.get_table(target = body.name)
    for ax, coordinate in zip(axes.flat, ('shift_y', 'shift_x', 'rot_s_rad')):
        ax.plot(times * 1e3, history[coordinate] * 1e6,
                label = label, color = colour, ls = style)

for ax in axes.flat[:3]:
    ax.axvline(RIGID_TIME_S * 1e3, ls = ':', color = '.6', zorder = 0)

for index, (label, colour, style) in enumerate(zip(labels, colours, ('--', '-.', '-'))):
    axes[1, 1].semilogx(WAVELENGTHS_M, gains[:, index], color = colour, ls = style)

axes[0, 0].set(ylabel = 'Vertical displacement [µm]', title = 'At the support anchor')
axes[0, 1].set(ylabel = 'Horizontal displacement [µm]', title = 'Sway from the elevated anchor')
axes[1, 0].set(ylabel = 'Roll [µrad]', title = 'Roll with the floor contacts')
for ax in axes.flat[:3]:
    ax.set_xlabel('Physical time [ms]')
axes[1, 1].axvline(WAVE_SPEED_M_S / GROUND_HZ, ls = ':', color = '.5')
axes[1, 1].set(xlabel = 'Ground wavelength [m]', ylabel = 'Vertical amplitude / ground amplitude',
               title = 'Long waves move all three supports together', ylim = (-.03, 1.08))
handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc = 'lower center', ncol = 3, frameon = False)
fig.tight_layout(rect = (0., .07, 1., 1.))

################################################################################
# Build two quadrupoles and their cantilever support
################################################################################

########################################
# Locate the magnetic axes above the support
########################################
env = xt.Environment()
quad_names = ('q1', 'q2')
port_names = ('mount.q1', 'mount.q2')
for name, k1 in zip(quad_names, (0.2, -0.2)):
    env.new(name, xt.Quadrupole, length = MAGNET_LENGTH_M, k1 = k1)
line = env.new_line(
    name       = 'telescope',
    length     = LENGTH_M,
    components = [env.place(name, at = station)
                  for name, station in zip(quad_names, STATIONS_M)],
)

########################################
# Clamp the cantilever to a wall at s = 0
########################################
# The datum is the clamp, on the neutral axis below the beam line. Its
# supports are the four bolts in the wall plate, whose surface faces +s.
mech = env.mechanics
line.mechanics.adopt_reference()
bolt = .1
cantilever = line.mechanics.new_girder(
    'cantilever',
    at       = 0.,
    offset   = (0., -AXIS_HEIGHT_M, 0.),
    supports = dict(x  = [-bolt, bolt, -bolt, bolt],
                    y  = [-bolt, -bolt, bolt, bolt],
                    s  = [0.] * 4,
                    nx = [0.] * 4, ny = [0.] * 4, ns = [1.] * 4,
                    contact_width = BOLT_CONTACT_M),
)

########################################
# Bolt each magnet to a station on the cantilever
########################################
# A port is a station on the neutral axis; it moves with the beam there.
# Each magnet rests on its port through one bracket below its axis.
for name, port_name, station in zip(quad_names, port_names, STATIONS_M):
    port = mech.new_body(
        port_name,
        parent = cantilever,
        kind   = 'mount',
        offset = (0., 0., station),
    )
    line.mechanics.new_body(
        f'magnet.{name}',
        parent   = port,
        kind     = 'magnet',
        at       = 'parent',
        offset   = (0., AXIS_HEIGHT_M, 0.),
        elements = [name],
        supports = dict(x = [0.], y = [-AXIS_HEIGHT_M], s = [0.],
                        contact_width = BRACKET_CONTACT_M),
    )
# These supports describe the assembly. They are boundary conditions of
# the prescribed structural model below, not an elastic calculation.

################################################################################
# Prescribe the asymmetric deformation
################################################################################

########################################
# Common clamp displacement
########################################
clamp = xt.mechanics.Harmonic(
    amplitude    = CLAMP_PEAK_M,
    frequency_hz = CLAMP_HZ,
)
mech.add_source(
    'clamp', clamp,
    targets   = cantilever.name,
    component = 'y',
)

########################################
# Vertical bending of the cantilever relative to its clamp
########################################
# Use the static end-load shape of a uniform Euler-Bernoulli cantilever.
# This is a prescribed shape with an oscillating amplitude, not an eigenmode.
# Its displacement and slope vanish at the clamped end.
times = np.linspace(0., HISTORY_S, 401)
u = STATIONS_M / LENGTH_M
shapes = np.zeros((2, len(port_names), 6))  # [mode, mount, x/y/s/pitch/yaw/roll]
shapes[0, :, 1] = u**2 * (3 - u) / 2
shapes[0, :, 3] = (6 * u - 3 * u**2) / (2 * LENGTH_M)
shapes[1, :, 5] = u                       # Prescribed twist, zero at the clamp
bending = TIP_PEAK_M * np.sin(2 * np.pi * BENDING_HZ * times)
twist   = TWIST_PEAK_RAD * np.sin(2 * np.pi * TWIST_HZ * times)
flexure = xt.mechanics.ModalMotion(
    time_s       = times,
    amplitudes   = np.column_stack((bending, twist)),
    mode_shapes  = shapes,
    target_names = port_names,
    mode_names   = ('vertical bending', 'torsion'),
)
mech.add_source('cantilever_bending', flexure, targets = port_names)

################################################################################
# Inspect the mounting stations and the rigid magnets
################################################################################

########################################
# Inspect a frozen pose without moving the reference line
########################################
poses = mech.get_body_poses(time_s = INSPECT_TIME_S)
quads = mech.get_table(time_s = INSPECT_TIME_S).rows.match(kind = 'magnet')

print('\nCantilever with two rigid quadrupoles\n'
      '-------------------------------------')
print(f'Length: {LENGTH_M:g} m; clamp at s = 0 m.')
print('Prescribed asymmetric bending and twist; every magnet remains rigid.')
print('\nHow each body rests on the one below it [m]')
connections = mech.get_connection_table()
connections.cols['name to explicit x y s to_x to_y to_s'].show(
    maxwidth = 'full', digits = 3, fixed = 'f')
print("Rows marked explicit=False have no supports: the body's datum.")
print(f'Pose at t = {INSPECT_TIME_S * 1e3:g} ms:')
clamp_y = poses[cantilever.name].Y - cantilever.nominal_frame.Y
bend    = np.interp(INSPECT_TIME_S, times, bending)
mount_table = xt.Table(data = {
    'name':            np.array(port_names),
    'Station [m]':     STATIONS_M,
    'Bending dy [µm]': np.array([poses[name].Y - mech[name].nominal_frame.Y - clamp_y
                                 for name in port_names]) * 1e6,
    'Pitch [µrad]':    np.array([poses[name].phi for name in port_names]) * 1e6,
    'Roll [µrad]':     np.array([poses[name].psi for name in port_names]) * 1e6,
})
mount_table.show(maxwidth = 'full', digits = 3, fixed = 'f')
print(f'Common clamp displacement [µm]: {clamp_y * 1e6:+.6f}')

########################################
# Obtain both complete magnet histories from the same source record
########################################
histories = [quads.rows[f'magnet.{name}'].get_time_series(time_s = times) for name in quad_names]

################################################################################
# Plot the support shape and both rigid magnets
################################################################################

########################################
# Visualize the magnified shape at the selected physical time
########################################
fig = plt.figure(figsize = (10., 6.7))
grid = fig.add_gridspec(2, 2, height_ratios = [1.15, 1.])
axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
ax = axes[0]
s = np.linspace(0., LENGTH_M, 201)
u = s / LENGTH_M
ax.plot(s, np.full_like(s, -AXIS_HEIGHT_M), '--', color = '0.55', label = 'Design neutral axis')
ax.plot(s, -AXIS_HEIGHT_M + DISPLAY_GAIN * (clamp_y + bend * u**2 * (3-u) / 2),
        color = '0.25', lw = 5, solid_capstyle = 'butt', label = 'Moving cantilever')
ax.add_patch(Rectangle((-.12, -AXIS_HEIGHT_M - .17 + DISPLAY_GAIN * clamp_y),
                       .12, .34, color = '0.6', hatch = '///'))
ax.text(-.13, -AXIS_HEIGHT_M + .25, 'Clamp', ha = 'left', fontsize = 9)
colors = ('tab:blue', 'tab:orange')
for name, port_name, color in zip(quad_names, port_names, colors):
    body = mech[f'magnet.{name}']
    nominal = body.nominal_frame
    pose = poses[body.name]
    centre = nominal.XYZ + DISPLAY_GAIN * (pose.XYZ - nominal.XYZ)
    moved_port = mech[port_name].nominal_frame.XYZ + DISPLAY_GAIN * (
        poses[port_name].XYZ - mech[port_name].nominal_frame.XYZ)
    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    corners *= [MAGNET_LENGTH_M, MAGNET_HEIGHT_M]
    pitch = DISPLAY_GAIN * pose.phi
    rotation = np.array([[np.cos(pitch), -np.sin(pitch)],
                         [np.sin(pitch), np.cos(pitch)]])
    base = centre[[2, 1]] + rotation @ [0., -MAGNET_HEIGHT_M / 2]
    ax.plot([moved_port[2], base[0]], [moved_port[1], base[1]], color = color, lw = 3)
    ax.add_patch(Rectangle((nominal.Z - MAGNET_LENGTH_M / 2, nominal.Y - MAGNET_HEIGHT_M / 2),
                           MAGNET_LENGTH_M, MAGNET_HEIGHT_M, fill = False,
                           ls = '--', edgecolor = '0.65'))
    ax.add_patch(Polygon(corners @ rotation.T + centre[[2, 1]],
                         facecolor = color, edgecolor = '0.2'))
    ax.text(centre[2], centre[1] + .28, name, ha = 'center', color = color)
ax.set(xlabel = 'Distance from clamp [m]', ylabel = 'Vertical position [m]',
       title = f'Cantilever side projection at {INSPECT_TIME_S * 1e3:g} ms (motion ×{DISPLAY_GAIN:,.0f})',
       xlim = (-.25, LENGTH_M + .2), ylim = (-.6, .65))
ax.set_aspect('equal')
ax.legend(loc = 'lower right', fontsize = 9)

########################################
# View the roll of the two rigid magnets in transverse projection
########################################
# Show the transverse displacement and roll in the nominal transverse plane.
# For the drawing only, magnify the motion while retaining nominal dimensions.
for ax, name, port_name, colour in zip(axes[1:], quad_names, port_names, colors):
    body = mech[f'magnet.{name}']
    pose = poses[body.name]
    port = mech[port_name]
    centre = body.nominal_frame.XYZ + DISPLAY_GAIN * (pose.XYZ - body.nominal_frame.XYZ)
    mount  = port.nominal_frame.XYZ + DISPLAY_GAIN * (
        poses[port_name].XYZ - port.nominal_frame.XYZ)
    roll = DISPLAY_GAIN * pose.psi
    rotation = np.array([[np.cos(roll), -np.sin(roll)],
                         [np.sin(roll), np.cos(roll)]])
    corners = MAGNET_HEIGHT_M * np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    base = centre[:2] + rotation @ [0., -MAGNET_HEIGHT_M/2]

    ax.add_patch(Rectangle((-MAGNET_HEIGHT_M/2, -MAGNET_HEIGHT_M/2),
                           MAGNET_HEIGHT_M, MAGNET_HEIGHT_M, fill = False,
                           ls = '--', edgecolor = '.65'))
    ax.plot([mount[0], base[0]], [mount[1], base[1]], color = colour, lw = 3)
    ax.plot(mount[0], mount[1], 'o', color = '.25', ms = 5)
    ax.add_patch(Polygon(corners @ rotation.T + centre[:2],
                         facecolor = colour, edgecolor = '.25'))
    ax.plot(centre[0], centre[1], '+', color = 'white', ms = 8)
    ax.axvline(0., ls = ':', color = '.65', lw = .8, zorder = 0)
    ax.set(xlabel = 'Horizontal position [m]', ylabel = 'Vertical position [m]',
           xlim = (-.36, .36), ylim = (-.4, .43), aspect = 'equal',
           title = f'{name}: transverse projection')
fig.tight_layout()

################################################################################
# Compare the unscaled physical motion of the magnets
################################################################################

########################################
# Plot the vertical and horizontal time histories
########################################
fig, axes = plt.subplots(1, 2, figsize = (10., 3.8))
ax = axes[0]
ax.plot(times * 1e3, CLAMP_PEAK_M * np.sin(2 * np.pi * CLAMP_HZ * times) * 1e6,
        '--', color = '0.35', label = 'Clamp')
for name, history, color in zip(quad_names, histories, colors):
    ax.plot(times * 1e3, history.dynamic_Y * 1e6, color = color, label = name)
ax.axvline(INSPECT_TIME_S * 1e3, ls = ':', color = '0.4')
ax.set(xlabel = 'Physical time [ms]', ylabel = 'Vertical displacement [µm]',
       title = 'Common clamp motion plus local bending')
ax = axes[1]
for name, history, color in zip(quad_names, histories, colors):
    ax.plot(times * 1e3, history.dynamic_X * 1e6, color = color, label = name)
ax.axvline(INSPECT_TIME_S * 1e3, ls = ':', color = '0.4')
ax.set(xlabel = 'Physical time [ms]', ylabel = 'Horizontal displacement [µm]',
       title = 'Twist sways elevated magnetic axes')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc = 'lower center', ncol = 3, frameon = False)
fig.tight_layout(rect = (0., .11, 1., 1.))
plt.show()
