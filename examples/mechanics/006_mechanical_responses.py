# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
import numpy as np
import xtrack as xt

################################################################################
# User parameters
################################################################################

########################################
# Contact footprint and floor input
########################################
FEET_LOCAL_M = [(-.3,-.5,-1.), (.3,-.5,-1.), (-.3,-.5,1.), (.3,-.5,1.)]
FLOOR_PEAK_M = 50e-9
FLOOR_HZ     = 10.
N_SAMPLES    = 1001
DURATION_S   = 2.                       # Integer cycles for periodic response replay
DT_S         = DURATION_S / N_SAMPLES
INSPECT_S    = .12

########################################
# Illustrative vertical response of a loaded two-mass support
########################################
GIRDER_MASS_KG = 500.
MAGNET_MASS_KG = 150.
GIRDER_HZ      = 12.
MAGNET_HZ      = 35.
BPM_HZ         = 80.
DAMPING        = .15

################################################################################
# Build the mounting hierarchy
################################################################################
env = xt.Environment()
env.new('q', xt.Quadrupole, length = .5, k1 = .1)
env.elements['bpm'] = xt.BeamStatsMonitor(stop_at_turn = 1, stats = ['mean_y'])
line = env.new_line(name = 'line', components = ['q', 'bpm'])
mech = env.mechanics
girder = mech.new_girder('girder', anchor = xt.Frame.from_survey_angles(Z = .25),
                         feet_local_m = FEET_LOCAL_M)
magnet = mech.new_body('magnet', parent = girder, kind = 'magnet',
                        mount = xt.Frame(), elements = ['q'], line = line)
pickup = mech.new_body('pickup', parent = magnet, kind = 'pickup',
                        mount = xt.Frame.from_survey_angles(Z = .25), elements = ['bpm'], line = line)

################################################################################
# Sample the floor and fit a rigid support at its four contacts
################################################################################
times = np.arange(N_SAMPLES) * DT_S
wave = xt.mechanics.PlaneWave(
    amplitude    = FLOOR_PEAK_M,
    frequency_hz = FLOOR_HZ,
    speed_m_s    = 40.,
    direction    = (1., 0., 1.),
    polarization = (0., 1., 0.),
)
floor = xt.mechanics.sample_field(wave, time_s = times, positions_m = girder.nominal_feet_m)
fitted, residual = floor.fit_rigid_bodies(
    frames = [girder.nominal_frame], feet_local_m = FEET_LOCAL_M,
    target_names = (girder.name,),
)

########################################
# Isolate translation y for the scalar response model
########################################
# The fit also returns rotations and contact mismatch. Here the three response
# stages are defined for vertical translation only, not for all six channels.
vertical = np.zeros_like(fitted.values)
vertical[:, :, 1] = fitted.values[:, :, 1]
base = xt.mechanics.RigidMotion(times, vertical, (girder.name,))

################################################################################
# Define the loaded girder, magnet and pickup responses
################################################################################
omega_g = 2 * np.pi * GIRDER_HZ
omega_m = 2 * np.pi * MAGNET_HZ
parameters = dict(
    girder_mass_kg       = GIRDER_MASS_KG,
    magnet_mass_kg       = MAGNET_MASS_KG,
    floor_stiffness_n_m = GIRDER_MASS_KG * omega_g**2,
    magnet_stiffness_n_m = MAGNET_MASS_KG * omega_m**2,
    floor_damping_ns_m  = 2 * DAMPING * GIRDER_MASS_KG * omega_g,
    magnet_damping_ns_m = 2 * DAMPING * MAGNET_MASS_KG * omega_m,
)
floor_to_girder = xt.mechanics.LoadedTwoMass(**parameters, stage = 'floor_to_girder')
girder_to_magnet = xt.mechanics.LoadedTwoMass(**parameters, stage = 'girder_to_magnet')

########################################
# Supply a sampled complex pickup transfer function
########################################
# Illustrative table generated from an oscillator; measured complex response
# data can be supplied in the same way. Include the complete record band.
response_f = np.linspace(0., .5 / DT_S, 251)
response_h = xt.mechanics.BaseExcitedOscillator(BPM_HZ, DAMPING).evaluate(response_f)
magnet_to_pickup = xt.mechanics.TabulatedResponse(response_f, response_h)

########################################
# Propagate one common record through all three stages
########################################
# These are conditional responses: no separate force acts on the magnet and
# pickup reaction loading is neglected. FFT filtering uses periodic replay.
girder_motion = base.through(floor_to_girder)
magnet_carried = girder_motion.transport(from_frames = [girder.nominal_frame],
    to_frames = [magnet.nominal_frame], target_names = (magnet.name,))
magnet_motion = magnet_carried.through(girder_to_magnet)
pickup_carried = magnet_motion.transport(from_frames = [magnet.nominal_frame],
    to_frames = [pickup.nominal_frame], target_names = (pickup.name,))
pickup_motion = pickup_carried.through(magnet_to_pickup)

########################################
# Bind the differential child responses, not the absolute response twice
########################################
for name, motion in [('girder_response', girder_motion),
                     ('magnet_relative', magnet_motion.relative_to(magnet_carried)),
                     ('pickup_relative', pickup_motion.relative_to(pickup_carried))]:
    mech.add_source(name, motion, targets = motion.target_names)
mech.apply(time_s = INSPECT_S)

################################################################################
# Compare all response stages and the contact mismatch
################################################################################
records = (base, girder_motion, magnet_motion, pickup_motion)
labels  = ('Fitted floor y', 'Girder', 'Magnet', 'Pickup')
print('Loaded support: one scalar vertical response path\n------------------------------------------------')
print(f'Four-contact rigid-fit residual RMS [nm]: {np.sqrt(np.mean(residual**2))*1e9:.3f}')
print('The fitted rotations are not passed through the vertical transfer model.')
print(f'{"Port":<18} {"Record RMS [nm]":>18} {"At selected time [nm]":>23}')
for label, motion in zip(labels, records):
    y = motion.values[:,0,1]
    print(f'{label:<18} {np.std(y)*1e9:18.3f} {np.interp(INSPECT_S,times,y)*1e9:23.3f}')
print('The child source contains only motion relative to its carried parent port.')

########################################
# Plot contact geometry and the absolute and relative response
########################################
fig, axes = plt.subplots(2, 2, figsize = (10, 6.5))
ax = axes[0,0]
feet = np.asarray(FEET_LOCAL_M)
ax.scatter(feet[:,2], feet[:,0], color = 'tab:blue', s = 55, label = 'Floor contacts')
ax.scatter(0., 0., marker = 'D', color = '0.3', label = 'Girder reference')
index = np.argmin(np.abs(times - INSPECT_S))
for name, foot, dy in zip('ABCD', feet, floor.values[index,:,1]):
    ax.annotate(f'{name}: {dy*1e9:+.1f} nm', (foot[2], foot[0]),
                xytext = (5, 8), textcoords = 'offset points', fontsize = 8)
ax.set(xlabel = 'Local s [m]', ylabel = 'Local x [m]', title = f'Floor inputs at {times[index]*1e3:.1f} ms',
       xlim = (-1.3,1.5), ylim = (-.5,.55))
ax.set_aspect('equal')
ax.legend(fontsize = 9)
ax = axes[0,1]
freq = np.geomspace(.5, 100., 300)
for response, label in [(floor_to_girder,'Floor → girder'), (girder_to_magnet,'Girder → magnet'),
                        (magnet_to_pickup,'Magnet → pickup')]:
    ax.semilogx(freq, np.abs(response.evaluate(freq)), label = label)
ax.set(xlabel = 'Frequency [Hz]', ylabel = '|H| [m/m]', title = 'Conditional stage gains')
ax.legend(fontsize = 9)
mask = times <= .5
ax = axes[1,0]
for label, motion in zip(labels, records):
    ax.plot(times[mask], motion.values[mask,0,1]*1e9, label = label)
ax.set(xlabel = 'Time [s]', ylabel = 'Displacement [nm]', title = 'Absolute vertical motion')
ax.legend(fontsize = 8)
ax = axes[1,1]
for label, motion in [('Magnet relative to girder', magnet_motion.relative_to(magnet_carried)),
                      ('Pickup relative to magnet', pickup_motion.relative_to(pickup_carried))]:
    ax.plot(times[mask], motion.values[mask,0,1]*1e9, label = label)
ax.set(xlabel = 'Time [s]', ylabel = 'Displacement [nm]', title = 'Differential motion at the mounts')
ax.legend(fontsize = 8)
fig.tight_layout()
plt.show()
