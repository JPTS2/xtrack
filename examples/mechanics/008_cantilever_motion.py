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
from matplotlib.patches import Polygon, Rectangle

################################################################################
# User parameters
################################################################################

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
CLAMP_PEAK_M   = 0.2e-6
CLAMP_HZ       = 5.0
TIP_PEAK_M     = 1.0e-6                # Bending relative to the clamp [m]
BENDING_HZ     = 10.0
TWIST_PEAK_RAD = 1.5e-6
TWIST_HZ       = 15.
INSPECT_TIME_S = 0.025
HISTORY_S      = 0.2
DISPLAY_GAIN   = 2e5                   # Magnifies displacement and angle for display

################################################################################
# Build two quadrupoles and their cantilever support
################################################################################

########################################
# Locate the magnetic axes above the support
########################################
env        = xt.Environment()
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
# Set the cantilever reference at the wall clamp
########################################
# The reference point is the clamp, below the beam line. Its
# supports are the four bolts in the wall plate, whose surface faces +s.
mech = env.mechanics
line.mechanics.adopt_reference()
bolt       = .1
cantilever = line.mechanics.new_girder(
    'cantilever',
    at       = 0.,
    offset   = (0., -AXIS_HEIGHT_M, 0.),
    supports = {
        'name':          ['bolt.1', 'bolt.2', 'bolt.3', 'bolt.4'],
        'x':             [-bolt, bolt, -bolt, bolt],
        'y':             [-bolt, -bolt, bolt, bolt],
        's':             [0.] * 4,
        'nx':            [0.] * 4,
        'ny':            [0.] * 4,
        'ns':            [1.] * 4,
        'contact_width': BOLT_CONTACT_M,
    },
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
        supports = {
            'x':             [0.],
            'y':             [-AXIS_HEIGHT_M],
            's':             [0.],
            'contact_width': BRACKET_CONTACT_M,
        },
    )

# The support geometry is documented here; it does not solve the deformation.

################################################################################
# Prescribe the asymmetric deformation
################################################################################

########################################
# Common clamp displacement
########################################
# Prescribe motion at the clamp directly, without fitting a world field.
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
times  = np.linspace(0., HISTORY_S, 401)
u      = STATIONS_M / LENGTH_M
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
poses      = mech.get_body_poses(time_s = INSPECT_TIME_S)
body_table = mech.get_table(time_s = INSPECT_TIME_S)
quads      = body_table.rows.match(kind = 'magnet')

print('\nCantilever with two rigid quadrupoles\n'
      '-------------------------------------')
print(f'Length: {LENGTH_M:g} m; clamp at s = 0 m.')
print('Prescribed bending and twist at the two mounts; each magnet remains rigid.')
print('\nMechanical hierarchy')
mech.get_table().cols['name kind parent'].show(maxwidth = 'full')

print('\nDeclared contacts [m]: four wall bolts and two magnet brackets')
connections = mech.get_connection_table()
connections.rows[connections.explicit].cols['name body to x y s contact_width ny ns'].show(
    maxwidth = 'full', digits = 3, fixed = 'f')
print(f'\nMount positions at t = {INSPECT_TIME_S * 1e3:g} ms:')
clamp_y     = poses[cantilever.name].Y - cantilever.nominal_frame.Y
bend        = np.interp(INSPECT_TIME_S, times, bending)
mount_table = xt.Table(data = {
    'name':            np.array(port_names),
    'Station [m]':     STATIONS_M,
    'Bending dy [µm]': np.array([poses[name].Y - mech[name].nominal_frame.Y - clamp_y
                                 for name in port_names]) * 1e6,
    'Pitch [µrad]': np.array([poses[name].phi for name in port_names]) * 1e6,
    'Roll [µrad]':  np.array([poses[name].psi for name in port_names]) * 1e6,
})
mount_table.show(maxwidth = 'full', digits = 3, fixed = 'f')
print(f'Common clamp displacement [µm]: {clamp_y * 1e6:+.6f}')

########################################
# Obtain both complete magnet histories from the same source record
########################################
clamp_history    = body_table.rows['cantilever'].get_time_series(time_s = times)
magnet_histories = [quads.rows[f'magnet.{name}'].get_time_series(time_s = times)
                    for name in quad_names]

########################################
# Read the reference and moving frames for the diagrams
########################################
magnet_names  = [f'magnet.{name}' for name in quad_names]
magnet_design = [mech[name].nominal_frame for name in magnet_names]
magnet_poses  = [poses[name] for name in magnet_names]
mount_design  = [mech[name].nominal_frame for name in port_names]
mount_poses   = [poses[name] for name in port_names]

################################################################################
# Plotting
################################################################################

########################################
# Visualize the magnified shape at the selected physical time
########################################
# Magnified translations and angles are illustrative, not a deformed solid model.
fig  = plt.figure(figsize = (10., 6.7))
grid = fig.add_gridspec(2, 2, height_ratios = [1.15, 1.])
axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
ax   = axes[0]
s    = np.linspace(0., LENGTH_M, 201)
u    = s / LENGTH_M
ax.plot(s, np.full_like(s, -AXIS_HEIGHT_M), '--', color = '0.55', label = 'Design neutral axis')
ax.plot(s, -AXIS_HEIGHT_M + DISPLAY_GAIN * (clamp_y + bend * u**2 * (3-u) / 2),
        color = '0.25', lw = 5, solid_capstyle = 'butt', label = 'Moving cantilever')
ax.add_patch(Rectangle((-.12, -AXIS_HEIGHT_M - .17 + DISPLAY_GAIN * clamp_y),
                       .12, .34, color = '0.6', hatch = '///'))
ax.text(-.13, -AXIS_HEIGHT_M + .25, 'Clamp', ha = 'left', fontsize = 9)
colors = ('tab:blue', 'tab:orange')
for index, (name, color) in enumerate(zip(quad_names, colors)):
    nominal    = magnet_design[index]
    pose       = magnet_poses[index]
    centre     = nominal.XYZ + DISPLAY_GAIN * (pose.XYZ - nominal.XYZ)
    moved_port = mount_design[index].XYZ + DISPLAY_GAIN * (
        mount_poses[index].XYZ - mount_design[index].XYZ)
    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    corners *= [MAGNET_LENGTH_M, MAGNET_HEIGHT_M]
    pitch    = DISPLAY_GAIN * pose.phi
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
       title = f'Cantilever bending at {INSPECT_TIME_S * 1e3:g} ms (motion ×{DISPLAY_GAIN:,.0f})',
       xlim  = (-.25, LENGTH_M + .2), ylim = (-.6, .65))
ax.set_aspect('equal')
ax.legend(loc = 'lower right', fontsize = 9)

########################################
# View the roll of the two rigid magnets in transverse projection
########################################
# Show the transverse displacement and roll in the nominal transverse plane.
# For the drawing only, magnify the motion while retaining nominal dimensions.
for index, (ax, name, colour) in enumerate(zip(axes[1:], quad_names, colors)):
    nominal = magnet_design[index]
    pose    = magnet_poses[index]
    centre  = nominal.XYZ + DISPLAY_GAIN * (pose.XYZ - nominal.XYZ)
    mount   = mount_design[index].XYZ + DISPLAY_GAIN * (
        mount_poses[index].XYZ - mount_design[index].XYZ)
    roll     = DISPLAY_GAIN * pose.psi
    rotation = np.array([[np.cos(roll), -np.sin(roll)],
                         [np.sin(roll), np.cos(roll)]])
    corners = MAGNET_HEIGHT_M * np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    base    = centre[:2] + rotation @ [0., -MAGNET_HEIGHT_M/2]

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
           xlim  = (-.36, .36), ylim = (-.4, .43), aspect = 'equal',
           title = f'{name}: transverse view')
fig.tight_layout()

########################################
# Plot the vertical and horizontal time histories
########################################
fig, axes = plt.subplots(1, 2, figsize = (10., 3.8))
ax = axes[0]
ax.plot(times * 1e3, clamp_history.dynamic_Y * 1e6,
        '--', color = '0.35', label = 'Clamp')
for name, history, color in zip(quad_names, magnet_histories, colors):
    ax.plot(times * 1e3, history.dynamic_Y * 1e6, color = color, label = name)
ax.axvline(INSPECT_TIME_S * 1e3, ls = ':', color = '0.4')
ax.set(xlabel = 'Physical time [ms]', ylabel = 'Vertical displacement [µm]',
       title = 'Vertical motion: clamp and bending')
ax = axes[1]
for name, history, color in zip(quad_names, magnet_histories, colors):
    ax.plot(times * 1e3, history.dynamic_X * 1e6, color = color, label = name)
ax.axvline(INSPECT_TIME_S * 1e3, ls = ':', color = '0.4')
ax.set(xlabel = 'Physical time [ms]', ylabel = 'Horizontal displacement [µm]',
       title = 'Horizontal motion from twist')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc = 'lower center', ncol = 3, frameon = False)
fig.tight_layout(rect = (0., .11, 1., 1.))
plt.show()
