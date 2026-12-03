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
from matplotlib.patches import Rectangle

################################################################################
# User parameters
################################################################################

########################################
# Alternative support geometries at the same nominal location
########################################
SUPPORT_LENGTH_M = 2.2
SUPPORT_WIDTH_M  = .8
SUPPORT_HEIGHT_M = .5
CONTACT_WIDTH_M  = .2                    # Full width of each floor contact [m]
PILLAR_SPACING_M = 1.8
FOOT_SPACING_M   = .6
GROUND_PEAK_M    = .8e-6
GROUND_HZ        = 10.
WAVE_SPEED_M_S   = 35.
RIGID_TIME_S     = .015
WAVELENGTHS_M    = np.geomspace(.5, 100., 161)
HISTORY_S        = .2

################################################################################
# Setup: three alternative rigid support arrangements
################################################################################

########################################
# Define a common survey reference for the three alternatives
########################################
# These are alternative models of the same support, not three co-located
# accelerator assemblies. A survey marker locates the reference point of each
# support; no tracking element needs to be attached to the alternatives.
floor_env  = xt.Environment()
floor_mech = floor_env.mechanics
floor_env.new('support_centre', xt.Marker)
floor_line = floor_env.new_line(components = ['support_centre'])

half_s = PILLAR_SPACING_M / 2
half_x = FOOT_SPACING_M / 2

########################################
# Describe where each support rests on the floor
########################################
# Each body only describes how it rests on the body below it: here, the
# floor. Supports are columns of body-frame coordinates (x, y, s) [m] from
# the reference point; all feet lie on the floor, 0.5 m below it. Their floor normal
# is the default body-local +y, and each foot touches the floor across its
# contact width. The fit does not solve for the forces on a bolted, sliding
# or resting support.
foot_y = -SUPPORT_HEIGHT_M
stand = floor_line.mechanics.new_girder(
    'stand',
    at       = 'support_centre@centre',
    supports = {
        'x':             [0.],
        'y':             [foot_y],
        's':             [0.],
        'contact_width': CONTACT_WIDTH_M,
    },
)
pillars = floor_line.mechanics.new_girder(
    'pillars',
    at       = 'support_centre@centre',
    supports = {
        'x':             [0., 0.],
        'y':             [foot_y] * 2,
        's':             [-half_s, half_s],
        'contact_width': CONTACT_WIDTH_M,
    },
)
table = floor_line.mechanics.new_girder(
    'table',
    at       = 'support_centre@centre',
    supports = {
        'name':          ['table.1', 'table.2', 'table.3', 'table.4'],
        'x':             [-half_x, half_x, -half_x, half_x],
        'y':             [foot_y] * 4,
        's':             [-half_s, -half_s, half_s, half_s],
        'contact_width': CONTACT_WIDTH_M,
    },
)

print('Floor contacts in each body reference frame [m]\n'
      '----------------------------------------------')
print('One row per contact; repeated body names use Xsuite occurrence notation.')
connections = floor_mech.get_connection_table()
connections.cols['name body to x y s contact_width'].show(
    maxwidth = 'full', digits = 3, fixed = 'f')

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
# All three bodies fit the ground motion at five points per contact.
# A single stand therefore tilts with its finite contact as well as translating.
floor_mech.add_source('ground', wave, targets = ['stand', 'pillars', 'table'])

########################################
# Inspect the same fit with its residual
########################################
# Inspect the rigid fit without binding another source. The residual is the
# RMS displacement mismatch at the contact centres, not at all five samples.
motion, residual = floor_mech.compute_support_motion(
    wave,
    time_s = times,
)

########################################
# Inspect the motion at a chosen physical time
########################################
floor_bodies = (stand, pillars, table)
index        = np.argmin(np.abs(times - RIGID_TIME_S))
rigid_time   = times[index]
floor_poses  = floor_mech.get_body_poses(time_s = rigid_time)
pose_table   = xt.Table(data = {
    'name':             np.array([body.name for body in floor_bodies]),
    'Supports':         np.array([len(body.supports) for body in floor_bodies]),
    'X [µm]':           np.array([floor_poses[body.name].X for body in floor_bodies]) * 1e6,
    'Y [µm]':           np.array([floor_poses[body.name].Y - body.nominal_frame.Y
                                  for body in floor_bodies]) * 1e6,
    'Pitch [µrad]':     np.array([floor_poses[body.name].phi for body in floor_bodies]) * 1e6,
    'Roll [µrad]':      np.array([floor_poses[body.name].psi for body in floor_bodies]) * 1e6,
    'Centre RMS [nm]':   residual[index] * 1e9,
})
print(f'\nMotion of the body reference points at t = {rigid_time * 1e3:g} ms\n'
      '----------------------------------------')
pose_table.show(maxwidth = 'full', digits = 3, fixed = 'f')
print('Centre RMS is a displacement mismatch, not a measure of force or lift-off.')

########################################
# Read the floor contact motion and rigid body histories
########################################
floor_contacts        = {}
contact_positions     = {}
contact_displacements = {}
floor_histories       = {}

for body in floor_bodies:
    contacts = body.supports
    field = xt.mechanics.sample_field(
        wave,
        time_s      = times,
        positions_m = np.column_stack((contacts.X, contacts.Y, contacts.Z)),
    )

    floor_contacts[body.name]        = contacts
    contact_positions[body.name]     = np.column_stack((contacts.x, contacts.y, contacts.s))
    contact_displacements[body.name] = field.values[index, :, 1]
    floor_histories[body.name]       = motion.get_table(target = body.name)

########################################
# Scan the wavelength at fixed ground displacement amplitude
########################################
# The sine and cosine samples give the harmonic amplitude. The finite-pose
# correction is negligible at this micrometre-scale displacement.
phase_times = np.array([0., 1 / (4 * GROUND_HZ)])
gains       = np.zeros((len(WAVELENGTHS_M), len(floor_bodies)))
for index, wavelength in enumerate(WAVELENGTHS_M):
    scan_wave = xt.mechanics.PlaneWave(
        source       = harmonic,
        direction    = (1., 0., 1.),
        speed_m_s    = wavelength * GROUND_HZ,
        polarization = (0., 1., 0.),
    )
    scan_motion, _ = floor_mech.compute_support_motion(scan_wave, time_s = phase_times)
    gains[index] = np.linalg.norm(scan_motion.values[:, :, 1], axis = 0) / GROUND_PEAK_M

################################################################################
# Plotting
################################################################################

########################################
# Compare the physical elevation and support footprints
########################################
fig, axes = plt.subplots(2, 3, figsize = (12., 4.9))
labels  = ('Central stand', 'Two pillars', 'Four-legged table')
colours = ('#bd8b42', 'tab:blue', 'tab:green')
for column, (body, label, colour) in enumerate(zip(floor_bodies, labels, colours)):
    feet_table = floor_contacts[body.name]
    feet       = contact_positions[body.name]
    ground_y   = contact_displacements[body.name]
    ax = axes[0, column]

    # Nominal elevation. The front and back table legs overlap in this view.
    ax.add_patch(Rectangle((-1.25, -.07), 2.5, .07,
                           facecolor = '.75', edgecolor = '.5'))
    for station in np.unique(feet[:, 2]):
        width = CONTACT_WIDTH_M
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
    # Draw the five field samples across each finite floor contact.
    for foot, width, dy in zip(feet, feet_table.contact_width, ground_y):
        x, _, station = foot
        half_width = width / 2
        ax.plot([station-half_width, station+half_width], [x, x],
                color = colour, lw = 1.5, marker = '.', ms = 5)
        ax.plot([station, station], [x-half_width, x+half_width],
                color = colour, lw = 1.5, marker = '.', ms = 5)
        ax.scatter(station, x, color = colour, s = 22, zorder = 3)
        label_y = (.53 if foot[0] >= 0 else -.53) if len(feet) > 2 else .19
        ax.text(foot[2], label_y, f'{dy*1e6:+.2f} µm',
                ha = 'center', va = 'center', fontsize = 9)
    ax.set(xlim = (-1.4, 1.4), ylim = (-.7, .7), aspect = 'equal',
           xlabel = 'Local s [m]')
    if column == 0:
        ax.set_ylabel('Local x [m]')
fig.suptitle(f'Floor contact geometry and displacement at {rigid_time*1e3:g} ms')
fig.tight_layout()

########################################
# Compare vertical motion, sway, tilt and wavelength response
########################################
fig, axes = plt.subplots(2, 2, figsize = (11., 6.7))
for body, label, colour, style in zip(floor_bodies, labels, colours, ('--', '-.', '-')):
    history = floor_histories[body.name]
    for ax, coordinate in zip(axes.flat, ('shift_y', 'shift_x', 'rot_s_rad')):
        ax.plot(times * 1e3, history[coordinate] * 1e6,
                label = label, color = colour, ls = style,
                zorder = 3 if body is pillars else 2)

for ax in axes.flat[:3]:
    ax.axvline(rigid_time * 1e3, ls = ':', color = '.6', zorder = 0)

for index, (label, colour, style) in enumerate(zip(labels, colours, ('--', '-.', '-'))):
    axes[1, 1].semilogx(WAVELENGTHS_M, gains[:, index], color = colour, ls = style,
                         zorder = 3 if index == 1 else 2)

axes[0, 0].set(ylabel = 'Vertical displacement [µm]', title = 'Vertical motion')
axes[0, 1].set(ylabel = 'Horizontal displacement [µm]', title = 'Horizontal sway')
axes[1, 0].set(ylabel = 'Roll [µrad]', title = 'Roll')
for ax in axes.flat[:3]:
    ax.set_xlabel('Physical time [ms]')
axes[1, 1].axvline(WAVE_SPEED_M_S / GROUND_HZ, ls = ':', color = '.5')
axes[1, 1].set(xlabel = 'Ground wavelength [m]', ylabel = 'Vertical amplitude / ground amplitude',
               title = 'Vertical response versus wavelength', ylim = (-.03, 1.08))
handles, legend_labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, legend_labels, loc = 'lower center', ncol = 3, frameon = False)
fig.tight_layout(rect = (0., .07, 1., 1.))

plt.show()
