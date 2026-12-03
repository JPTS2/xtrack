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

########################################
# Toy ring and tracked bunch
########################################
N_BPMS          = 3
N_TURNS         = 300
N_PARTICLES     = 8
ARC_LENGTH_M    = 10_000.0             # Sets the illustrative revolution clock

########################################
# Prescribed vertical support motion
########################################
MOTION_PEAK_M   = 0.5e-6
MOTION_HZ       = 40.0
PHASE_STEP_RAD  = np.pi / 3             # Illustrative phase difference between supports
SECOND_ORIGIN_S = .005                  # Independent second launch at a different physical time

################################################################################
# Build the ordinary line and native centroid monitors
################################################################################

########################################
# Pair a fixed observer with each mechanically attached pickup
########################################
env = xt.Environment()
bpm_names = [f'bpm{i + 1}' for i in range(N_BPMS)]
fixed_names = [f'fixed{i + 1}' for i in range(N_BPMS)]
quad_names = [f'q{i + 1}' for i in range(N_BPMS)]
components = []
for index, (quad, fixed, bpm) in enumerate(zip(quad_names, fixed_names, bpm_names)):
    arc = f'arc{index + 1}'
    env.new(quad, xt.Quadrupole, length = .2, k1 = .02)
    env.elements[arc] = xt.LineSegmentMap(
        length = ARC_LENGTH_M, qx = .08, qy = .09, betx = 10., bety = 10.,
    )
    for name in (fixed, bpm):
        env.elements[name] = xt.BeamStatsMonitor(
            stop_at_turn    = N_TURNS,
            stats           = ['mean_x', 'mean_y', 'num_particles'],
        )
    components.extend([quad, fixed, bpm, arc])
line = env.new_line(name = 'ring', components = components)
line.set_particle_ref('proton', p0c = 7e12)
line.build_tracker()
length_m = line.get_length()
period_s = length_m / (float(line.particle_ref.beta0[0]) * c)

################################################################################
# Configure the common mechanical supports
################################################################################
mech = env.mechanics
line.mechanics.adopt_reference()
assignments = {f'girder{i + 1}': [quad, bpm]
               for i, (quad, bpm) in enumerate(zip(quad_names, bpm_names))}
line.mechanics.new_girders(assignments)
for index, name in enumerate(assignments):
    mech.add_source(f'motion.{name}', xt.mechanics.Harmonic(
        amplitude    = MOTION_PEAK_M,
        frequency_hz = MOTION_HZ,
        phase_rad    = index * PHASE_STEP_RAD,
    ), targets = name, component = 'y')

################################################################################
# Track the bunch with automatic vibration updates
################################################################################
# Each native monitor accumulates the weighted beam centroid directly, rather
# than recording every particle at every location. All particles use the
# common turn-held mechanical pose in this example.
launch = line.build_particles(
    x = np.linspace(-1e-6, 1e-6, N_PARTICLES),
    y = np.linspace(-2e-6, 2e-6, N_PARTICLES),
)
particles = launch.copy()
line.mechanics.enable_vibrations()
line.track(particles, num_turns = N_TURNS)

################################################################################
# Read the BPM-by-BPM and turn-by-turn centroids
################################################################################

########################################
# Each row is a turn; each column is a named observation location
########################################
turns = np.arange(N_TURNS)
times = turns * period_s
fixed_y = np.column_stack([line.get(name).mean_y for name in fixed_names])
bpm_y   = np.column_stack([line.get(name).mean_y for name in bpm_names])
bpm_x   = np.column_stack([line.get(name).mean_x for name in bpm_names])
weights = np.column_stack([line.get(name).num_particles for name in bpm_names])

########################################
# Check the measured electrical offset against the prescribed displacement
########################################
phases = np.arange(N_BPMS) * PHASE_STEP_RAD
displacement = MOTION_PEAK_M * np.sin(2 * np.pi * MOTION_HZ * times[:, None] + phases)
valid = weights > 0
expected = fixed_y - displacement

print('Native centroid monitoring with a moving electrical reference\n'
      '-----------------------------------------------------------')
print(f'{N_BPMS} BPMs × {N_TURNS} turns, {N_PARTICLES} launched macroparticles.')
print(f'Reference turn interval [µs]: {period_s * 1e6:.3f}')
print('Both fixed and moving monitors record one centroid per turn.')
print(f'Support motion phase step [deg]: {np.rad2deg(PHASE_STEP_RAD):g}')
print(f'{"BPM":<10} {"Design s [m]":>14} {"Peak |fixed y| [µm]":>22}'
      f' {"Peak |BPM y| [µm]":>20} {"Final weight":>15}')
table = line.get_table()
for index, name in enumerate(bpm_names):
    print(f'{name:<10} {table["s", name]:14.3f}'
          f' {np.max(np.abs(fixed_y[:, index])) * 1e6:22.6f}'
          f' {np.max(np.abs(bpm_y[:, index])) * 1e6:20.6f}'
          f' {weights[-1, index]:15.3f}')
print('For pure vertical translation: measured y = fixed-frame y - BPM displacement.')

# Report rounding-level differences as a bound, not as significant digits.
discrepancy_nm = np.max(np.abs(bpm_y[valid] - expected[valid])) * 1e9
if discrepancy_nm < 1e-10:
    print('Maximum discrepancy [nm]: < 1e-10')
else:
    print(f'Maximum discrepancy [nm]: {discrepancy_nm:.6g}')

################################################################################
# Sample a second independent launch at a different physical phase
################################################################################
# Retain the first record above; clear only the acquisition buffers. This
# compares independent bunches, not packed multibunch tracking.
line.mechanics.disable_vibrations()
for name in fixed_names + bpm_names:
    line.get(name).clear()
line.mechanics.enable_vibrations(time_origin_s = SECOND_ORIGIN_S)
second_particles = launch.copy()
line.track(second_particles, num_turns = N_TURNS)
second_y = np.column_stack([line.get(name).mean_y for name in bpm_names])
print(f'First BPM reading on turn 0 [µm]: {bpm_y[0,0]*1e6:+.6f} at t = 0;'
      f' {second_y[0,0]*1e6:+.6f} at t = {SECOND_ORIGIN_S*1e3:g} ms.')

################################################################################
# Plot the measured electrical centroids and their physical reference
################################################################################

########################################
# Compare beam motion and electrical readout at one BPM
########################################
fig = plt.figure(figsize = (10, 7), layout = 'constrained')
grid = fig.add_gridspec(2, 2)
axes = [fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
ax = axes[0]
ax.plot(turns, fixed_y[:, 0] * 1e6, color = 'tab:blue', label = 'Fixed-frame centroid')
ax.plot(turns, bpm_y[:, 0] * 1e6, color = 'tab:orange', label = 'Moving BPM reading')
ax.plot(turns, displacement[:, 0] * 1e6, '--', color = '0.4', label = 'BPM displacement')
ax.set(xlabel = 'Turn', ylabel = 'Vertical position [µm]', title = bpm_names[0])
ax.legend(ncol = 3, fontsize = 9, loc = 'lower center', bbox_to_anchor = (.5, 1.08))

########################################
# Display every BPM and every turn in one heatmap
########################################
limit = max(np.max(np.abs(bpm_y)), np.max(np.abs(second_y))) * 1e6
for ax, data, origin in [(axes[1], bpm_y, 0.), (axes[2], second_y, SECOND_ORIGIN_S)]:
    image = ax.imshow(data.T * 1e6, aspect = 'auto', origin = 'lower', interpolation = 'nearest',
                      extent = (-.5, N_TURNS - .5, -.5, N_BPMS - .5),
                      cmap = 'RdBu_r', vmin = -limit, vmax = limit)
    ax.set(xlabel = 'Turn', yticks = np.arange(N_BPMS), yticklabels = bpm_names,
           title = f'Launch at t = {origin*1e3:g} ms')
fig.colorbar(image, ax = axes[1:], label = 'Measured BPM y [µm]')
plt.show()
