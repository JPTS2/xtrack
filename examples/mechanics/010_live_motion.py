# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
import numpy as np
from scipy.constants import c
import xtrack as xt

################################################################################
# User parameters
################################################################################
POSITIONS_M     = (0., 2e-6, -1e-6)    # Applied positions, one per tracking block
GROUND_PEAK_M   = 50e-9
GROUND_HZ       = 20.
INSTALLATION_M  = .2e-6
TURN_PERIOD_S   = .3e-3                # Reference period of a toy transport map
BLOCK_TURNS     = 64

################################################################################
# Define a reader of the currently applied position
################################################################################
# The provider returns physical applied positions, not requested actuator
# setpoints. It does not advance a controller or actuator state.
class AppliedPosition:
    frame = 'body_local'
    unit  = 'm'

    def __init__(self, value):
        self.value = value

    def evaluate(self, time_s, positions_m):
        return np.full((len(time_s), len(positions_m)), self.value)

################################################################################
# Build one mounted mover and its magnet
################################################################################
env = xt.Environment()
env.new('q', xt.Quadrupole, length = .5, k1 = .12)
reference = xt.Particles(p0c = 7e12)
env.elements['arc'] = xt.LineSegmentMap(
    length = float(reference.beta0[0])*c*TURN_PERIOD_S - .5,
    qx = .28, qy = .31, betx = 10., bety = 10.,
)
line = env.new_line(name = 'ring', components = ['q', 'arc'])
line.particle_ref = reference
line.build_tracker()
mech = env.mechanics
girder = mech.new_girder('girder', at = xt.Frame.from_survey_angles(Y = -.6, Z = .25))
girder.installation.shift_y = INSTALLATION_M
carriage = mech.new_body('carriage', parent = girder, kind = 'mover',
                         offset = xt.Frame.from_survey_angles(Y = .4))
mech.new_body('magnet', parent = carriage, kind = 'magnet',
              at = 'parent', offset = xt.Frame.from_survey_angles(Y = .2),
              elements = ['q'], line = line)

########################################
# Classify the prescribed disturbance and live control separately
########################################
mech.add_source('ground', xt.mechanics.Harmonic(GROUND_PEAK_M, GROUND_HZ), targets = girder.name)
provider = AppliedPosition(POSITIONS_M[0])
mech.add_source('mover', provider, targets = carriage.name, role = 'control', live = True)
print('Motion sources\n--------------')
mech.get_source_table().show(cols = ['name', 'role', 'capability', 'component'])
particles = line.build_particles()

################################################################################
# Track two blocks and capture the applied inputs
################################################################################
line.mechanics.enable_vibrations()
recorder = line.mechanics.record_applied_sources(sources = ['mover'], max_samples = 2*BLOCK_TURNS)
line.track(particles, num_turns = BLOCK_TURNS)
provider.value = POSITIONS_M[1]
line.track(particles, num_turns = BLOCK_TURNS)
history_on = recorder.snapshot()
recorder.stop()

################################################################################
# Remove vibration while retaining control
################################################################################
line.mechanics.disable_vibrations()
vibration_removed_s = float(particles.time_s)

########################################
# A changed source selection starts a new capture segment
########################################
recorder = line.mechanics.record_applied_sources(sources = ['mover'], max_samples = BLOCK_TURNS)
provider.value = POSITIONS_M[2]
line.track(particles, num_turns = BLOCK_TURNS)
history_off = recorder.snapshot()
recorder.stop()

################################################################################
# Replay the actual applied motion without reading the current provider
################################################################################
quad = line.mechanics.get_table().rows['q']
provider.value = 10e-6                # Deliberately different from the recorded positions
quad_on  = quad.get_time_series(applied_history = history_on)
quad_off = quad.get_time_series(applied_history = history_off)

times = np.concatenate((quad_on.time_s, quad_off.time_s))
control_y = np.concatenate((history_on.values['mover'][:,0,1], history_off.values['mover'][:,0,1]))
dynamic_y = np.concatenate((quad_on.dynamic_Y, quad_off.dynamic_Y))
ground_y = dynamic_y - control_y
line.mechanics.freeze_updates()
mech.clear()

################################################################################
# Compare the actual recorded positions
################################################################################
print('\nThree blocks of tracking, one physical clock\n--------------------------------------------')
print(f'{"Block":<24} {"Last freeze [ms]":>18} {"Control [µm]":>16} {"Ground [nm]":>16}')
for block, label in enumerate(['First: vibration on', 'Second: vibration on', 'Third: vibration off']):
    index = (block+1)*BLOCK_TURNS-1
    print(f'{label:<24} {times[index]*1e3:18.3f} {control_y[index]*1e6:16.3f} {ground_y[index]*1e9:16.3f}')
print('A later provider value of 10 µm does not change the recorded history.')
print('Clearing mechanics restores the design placement.')

########################################
# Plot the applied mover and disturbance on their respective scales
########################################
fig, axes = plt.subplots(2, 1, figsize = (8, 5.5), sharex = True)
axes[0].step(times*1e3, control_y*1e6, where = 'post', color = 'tab:green', label = 'Applied mover')
axes[0].plot(times*1e3, dynamic_y*1e6, color = 'tab:blue', label = 'Magnet motion')
axes[0].set(ylabel = 'Vertical motion [µm]', title = 'Control remains active')
axes[0].legend()
axes[1].plot(times*1e3, ground_y*1e9, label = 'Magnet minus mover')
axes[1].set(xlabel = 'Physical freeze time [ms]', ylabel = 'Ground contribution [nm]',
            title = 'Vibration removed, history preserved')
for ax in axes:
    ax.axvline(vibration_removed_s*1e3, ls = ':', color = '0.4')
    ax.axvspan(vibration_removed_s*1e3, times[-1]*1e3, color = '0.94', zorder = -1)
fig.tight_layout()
plt.show()
