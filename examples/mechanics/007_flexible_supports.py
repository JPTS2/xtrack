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
# Illustrative cantilever geometry
########################################
LENGTH_M          = 3.0
STATIONS_M        = np.array([0.9, 2.4])   # Distance from the clamp [m]
MAGNET_LENGTH_M   = 0.5
MAGNET_HEIGHT_M   = 0.4
AXIS_HEIGHT_M     = 0.3                   # Magnetic axis above neutral axis [m]

########################################
# Prescribed clamp motion and bending
########################################
CLAMP_PEAK_M      = 0.2e-6
CLAMP_HZ          = 5.0
TIP_PEAK_M        = 1.0e-6                # Bending relative to the clamp [m]
BENDING_HZ        = 10.0
TWIST_PEAK_RAD    = .3e-6
TWIST_HZ          = 15.
INSPECT_TIME_S    = 0.025
HISTORY_S         = 0.2
DISPLAY_GAIN      = 2e5                   # Magnifies displacement and angle for display

################################################################################
# Build two quadrupoles and their mechanical supports
################################################################################

########################################
# Locate the magnetic axes above the support
########################################
env = xt.Environment()
quad_names = ('q1', 'q2')
port_names = ('mount.q1', 'mount.q2')
for name, k1 in zip(quad_names, (0.2, -0.2)):
    env.new(name, xt.Quadrupole, length = MAGNET_LENGTH_M, k1 = k1)
line = env.new_line(name = 'telescope', length = LENGTH_M, components = [
    env.place(name, at = station) for name, station in zip(quad_names, STATIONS_M)
])

########################################
# Give the clamp and the two mounting stations explicit frames
########################################
mech = env.mechanics
line.mechanics.adopt_reference()
cantilever = mech.new_girder('cantilever',
    anchor = xt.Frame.from_survey_angles(Y = -AXIS_HEIGHT_M),
)
for name, port_name, station in zip(quad_names, port_names, STATIONS_M):
    port = mech.new_body(port_name, parent = cantilever, kind = 'mount',
                         mount = xt.Frame.from_survey_angles(Z = station))
    mech.new_body(f'magnet.{name}', parent = port, kind = 'magnet',
                  mount = xt.Frame.from_survey_angles(Y = AXIS_HEIGHT_M),
                  elements = [name], line = line)

################################################################################
# Prescribe the asymmetric deformation
################################################################################

########################################
# Common clamp displacement
########################################
mech.add_source('clamp', xt.mechanics.Harmonic(
    amplitude = CLAMP_PEAK_M, frequency_hz = CLAMP_HZ,
), targets = cantilever.name, component = 'y')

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
    times, np.column_stack((bending, twist)), shapes,
    target_names = port_names, mode_names = ('vertical bending', 'torsion'),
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

print('Cantilever with two rigid quadrupoles\n'
      '-------------------------------------')
print(f'Length: {LENGTH_M:g} m; clamp at s = 0 m.')
print('Prescribed asymmetric bending and twist; every magnet remains rigid.')
print(f'Pose at t = {INSPECT_TIME_S * 1e3:g} ms:')
print(f'{"Mount":<12} {"Station [m]":>12} {"Bending dy [µm]":>18} {"Pitch [µrad]":>16} {"Roll [µrad]":>16}')
clamp_y = poses[cantilever.name].Y - cantilever.nominal_frame.Y
bend = np.interp(INSPECT_TIME_S, times, bending)
for name, station in zip(port_names, STATIONS_M):
    dy = poses[name].Y - mech[name].nominal_frame.Y - clamp_y
    print(f'{name:<12} {station:12.3f} {dy * 1e6:18.6f} {poses[name].phi * 1e6:16.6f}'
          f' {poses[name].psi * 1e6:16.6f}')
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
fig = plt.figure(figsize = (10, 6.5))
grid = fig.add_gridspec(2, 2, height_ratios = [1.3, 1])
axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
ax = axes[0]
s = np.linspace(0., LENGTH_M, 201)
u = s / LENGTH_M
ax.plot(s, np.full_like(s, -AXIS_HEIGHT_M), '--', color = '0.55', label = 'Design neutral axis')
ax.plot(s, -AXIS_HEIGHT_M + DISPLAY_GAIN * (clamp_y + bend * u**2 * (3-u) / 2),
        color = '0.25', lw = 5, solid_capstyle = 'butt', label = 'Moving cantilever')
ax.add_patch(Rectangle((-.12, -AXIS_HEIGHT_M - .17 + DISPLAY_GAIN * clamp_y),
                       .12, .34, color = '0.6', hatch = '///'))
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
       title = f'Cantilever side projection at {INSPECT_TIME_S * 1e3:g} ms (motion ×{DISPLAY_GAIN:g})',
       xlim = (-.25, LENGTH_M + .2), ylim = (-.6, .65))
ax.set_aspect('equal')
ax.legend(loc = 'lower right', fontsize = 9)

########################################
# Compare the physical motion of the clamp and two magnets
########################################
ax = axes[1]
ax.plot(times * 1e3, CLAMP_PEAK_M * np.sin(2 * np.pi * CLAMP_HZ * times) * 1e6,
        '--', color = '0.35', label = 'Clamp')
for name, history, color in zip(quad_names, histories, colors):
    ax.plot(times * 1e3, history.dynamic_Y * 1e6, color = color, label = name)
ax.axvline(INSPECT_TIME_S * 1e3, ls = ':', color = '0.4')
ax.set(xlabel = 'Physical time [ms]', ylabel = 'Vertical displacement [µm]',
       title = 'Common clamp motion plus local bending')
ax.legend(ncol = 3)
ax = axes[2]
for name, history, color in zip(quad_names, histories, colors):
    ax.plot(times * 1e3, history.dynamic_X * 1e6, color = color, label = name)
ax.axvline(INSPECT_TIME_S * 1e3, ls = ':', color = '0.4')
ax.set(xlabel = 'Physical time [ms]', ylabel = 'Horizontal displacement [µm]',
       title = 'Twist sways elevated magnetic axes')
ax.legend()
fig.tight_layout()
plt.show()
