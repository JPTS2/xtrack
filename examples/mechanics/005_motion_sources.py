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
# Support positions and record grid
########################################
STATIONS_M    = np.arange(8) * 4.
N_SAMPLES     = 2048
SAMPLE_STEP_S = 1 / 256
INSPECT_S     = .125

########################################
# Correlated ground, noisy region and pump
########################################
PSD_F_HZ       = [0., 1., 2., 30., 40.]
PSD_M2_HZ      = [0., 0., 1e-18, 1e-18, 0.]
SEED           = 956
CORRELATION_M  = 8.
REGION_WIDTH_M = 5.
PUMP_DECAY_M   = 6.
WAVE_SPEED_M_S = 80.

################################################################################
# Build one small surveyed line and its support inventory
################################################################################
env = xt.Environment()
quad_names = [f'q{i+1}' for i in range(len(STATIONS_M))]
for name in quad_names:
    env.new(name, xt.Quadrupole, length = .4, k1 = .1)
line = env.new_line(name = 'line', components = [
    env.place(name, at = station + .2) for name, station in zip(quad_names, STATIONS_M)
])
mech = env.mechanics
girders = line.mechanics.new_girders({f'g.{name}': [name] for name in quad_names})
targets = tuple(girders)
positions = np.array([girder.nominal_frame.XYZ for girder in girders.values()])
near, far = 2, len(targets)-1

################################################################################
# Define different kinds of motion on the same physical supports
################################################################################

########################################
# Stated time-domain inputs
########################################
mech.add_source('harmonic', xt.mechanics.Harmonic(50e-9, 5.), targets = targets)
mech.add_source('measured', xt.mechanics.MeasuredMotion(
    time_s       = [0., .1, .2, .3, (N_SAMPLES-1)*SAMPLE_STEP_S],
    displacement = [0., 30e-9, -15e-9, 0., 0.],
), targets = targets[near])

########################################
# Directional wave and seeded correlated ground
########################################
mech.add_source('plane_wave', xt.mechanics.PlaneWave(
    amplitude    = 50e-9,
    frequency_hz = 5.,
    speed_m_s    = WAVE_SPEED_M_S,
    direction    = (0., 0., 1.),
    polarization = (0., 1., 0.),
), targets = targets)
background = xt.mechanics.DisplacementPSD(
    frequency_hz = PSD_F_HZ, density = PSD_M2_HZ, seed = SEED,
    correlation_length_m = CORRELATION_M,
)

########################################
# Add a regional excess to the same background
########################################
excess = xt.mechanics.DisplacementPSD(
    frequency_hz = PSD_F_HZ, density = np.array(PSD_M2_HZ) * 6,
    seed = SEED + 1, correlation_length_m = CORRELATION_M,
)
regional = xt.mechanics.RegionalGroundMotion(
    background = background,
    regions = (xt.mechanics.GaussianRegion(excess, positions[near], REGION_WIDTH_M),),
)
mech.add_source('ground', regional, targets = targets)

########################################
# Locate a prescribed local pump displacement source
########################################
pump = mech.new_body('pump', parent = girders[targets[near]], kind = 'equipment',
                     mount = xt.Frame.from_survey_angles(X = .3))
mech.add_source('pump', xt.mechanics.LocatedSource(
    waveform       = xt.mechanics.Harmonic(80e-9, 12.),
    position_m     = pump.nominal_frame.XYZ,
    decay_length_m = PUMP_DECAY_M,
    speed_m_s      = WAVE_SPEED_M_S,
    polarization   = (0., 1., 0.),
), targets = targets)

################################################################################
# Calculate one reusable motion record and inspect contributions
################################################################################
times = np.arange(N_SAMPLES) * SAMPLE_STEP_S
motion = mech.compute_time_series(time_s = times)
mech.apply(time_s = INSPECT_S, time_series = motion)
values = motion.values
background_y = background.evaluate(times, positions)
source_y = values['ground'][:, :, 1]
print('Motion sources on one surveyed support inventory\n-----------------------------------------------')
mech.get_source_table().show(cols = ['name', 'model', 'n_targets'])
print('The applied pose combines the bindings; the comparisons below isolate their contributions.')
print('\nFinite-record vertical RMS [nm]\n------------------------------')
print(f'{"Support":<10} {"World Z [m]":>12} {"Background":>13} {"With region":>13} {"Pump only":>13}')
for index, name in enumerate(targets):
    rms = [np.std(data[:, index])*1e9 for data in (background_y, source_y, values['pump'][:,:,1])]
    print(f'{name:<10} {positions[index,2]:12.3f} {rms[0]:13.3f} {rms[1]:13.3f} {rms[2]:13.3f}')
print('PSD density is one-sided; finite-record RMS is not the ensemble target.')
print('Pump attenuation and delay are supplied displacement laws, not inferred elasticity.')

################################################################################
# Visualize the spatial and temporal differences
################################################################################
fig, axes = plt.subplots(2, 2, figsize = (10, 6.5))
mask = times <= .5
ax = axes[0,0]
ax.plot(times[mask], values['harmonic'][mask,near,1]*1e9, label = 'Harmonic')
ax.plot(times[mask], values['measured'][mask,0,1]*1e9, label = 'Supplied samples')
ax.set(xlabel = 'Time [s]', ylabel = 'Displacement [nm]', title = 'Stated time-domain motion')
ax.legend()
ax = axes[0,1]
for time, style in [(0., '-'), (INSPECT_S, '--')]:
    index = np.argmin(np.abs(times-time))
    ax.plot(positions[:,2], values['plane_wave'][index,:,1]*1e9, 'o'+style,
            label = f't = {times[index]:g} s')
ax.set(xlabel = 'World Z [m]', ylabel = 'Displacement [nm]', title = 'One plane wave at every support')
ax.set_ylim(-65,65)
ax.legend(ncol = 2, loc = 'upper center', fontsize = 8)
ax = axes[1,0]
ax.plot(positions[:,2], np.std(background_y, axis = 0)*1e9, 'o-', label = 'Background')
ax.plot(positions[:,2], np.std(source_y, axis = 0)*1e9, 's-', label = 'With regional excess')
ax.axvline(positions[near,2], ls = ':', color = '0.5')
ax.set(xlabel = 'World Z [m]', ylabel = 'RMS [nm]', title = 'Correlated PSD and noisy region')
ax.legend()
ax = axes[1,1]
for index, label in [(near, 'Near pump'), (far, 'Far from pump')]:
    ax.plot(times[mask], values['pump'][mask,index,1]*1e9, label = label)
ax.set(xlabel = 'Time [s]', ylabel = 'Displacement [nm]', title = 'Localized source: gain and delay')
ax.legend()
fig.tight_layout()

########################################
# Inspect the prescribed spectrum and the finite spatial correlations
########################################
fig, axes = plt.subplots(1, 2, figsize = (8, 3.5))
axes[0].plot(PSD_F_HZ, np.array(PSD_M2_HZ)*1e18, 'o-')
axes[0].set(xlabel = 'Frequency [Hz]', ylabel = 'PSD [nm²/Hz]', title = 'Background input spectrum')
distance = np.linalg.norm(positions - positions[0], axis = 1)
correlation = np.corrcoef(background_y, rowvar = False)[0]
axes[1].plot(distance, np.exp(-distance/CORRELATION_M), '--', color = '0.35', label = 'Ensemble target')
axes[1].plot(distance, correlation, 'o', label = 'Finite record')
axes[1].set(xlabel = 'Distance from first support [m]', ylabel = 'Correlation',
            title = f'Correlation length {CORRELATION_M:g} m')
axes[1].legend(fontsize = 9)
fig.tight_layout()
plt.show()
