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
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

################################################################################
# User parameters
################################################################################

########################################
# Support positions and record grid
########################################
STATIONS_M         = np.arange(8) * 4.
QUAD_LENGTH_M      = .4
N_SAMPLES          = 8192
SAMPLE_STEP_S      = 1 / 256
INSPECT_TIME_S     = .125
NEAR_SUPPORT_INDEX = 2

########################################
# Prescribed motion and travelling wave
########################################
AMPLITUDE_M        = 50e-9
FREQUENCY_HZ       = 5.
SECOND_FREQ_HZ     = 12.
SECOND_AMPLITUDE_M = 10e-9
WAVE_SPEED_M_S     = 80.
WAVE_SNAPSHOT_S    = .05
WAVE_DIRECTION_XYZ = (.6, 0., .8)
FREEZE_STEP_S      = .037
SAMPLED_TIME_S     = [0., .1, .2, .3, (N_SAMPLES - 1) * SAMPLE_STEP_S]
SAMPLED_Y_M        = [0., 30e-9, -15e-9, 0., 0.]

########################################
# Ground spectrum and regional excess
########################################
PSD_F_HZ            = np.geomspace(.25, 100., 300)
PSD_M2_HZ           = 1e-17 * (PSD_F_HZ / 1.)**-2  # Illustrative 1/f² spectrum
SEED                = 956
CORRELATION_M       = 8.
REGION_WIDTH_M      = 5.
REGION_PSD_FACTOR   = .5
REGION_RESONANCE_HZ = 8.
REGION_DAMPING      = .04
JOINT_X_Y_GAIN      = .5
JOINT_CENTRE_HZ     = 8.
JOINT_WIDTH_HZ      = .3
JOINT_PSD_PEAK      = 1e-16

########################################
# Local pump displacement source
########################################
PUMP_AMPLITUDE_M  = 80e-9
PUMP_FREQUENCY_HZ = 12.
PUMP_OFFSET_M     = .3
PUMP_DECAY_M      = 6.
SUPPORT_WIDTH_M   = 1.2
SUPPORT_LENGTH_M  = .8
CONTACT_WIDTH_M   = .2                # Floor contact of each support stand

################################################################################
# Setup
################################################################################

########################################
# Build the design line
########################################
env        = xt.Environment()
quad_names = [f'q{i+1}' for i in range(len(STATIONS_M))]
for name in quad_names:
    env.new(name, xt.Quadrupole, length = QUAD_LENGTH_M, k1 = .1)

line = env.new_line(
    name       = 'line',
    components = [env.place(name, at = station + QUAD_LENGTH_M / 2)
                  for name, station in zip(quad_names, STATIONS_M)],
)

########################################
# Assign one support per quadrupole
########################################
mech      = env.mechanics
line_mech = line.mechanics
girders   = line_mech.new_girders({f'g.{name}': [name] for name in quad_names})
targets   = tuple(girders)
# Each girder stands on one floor contact at its datum.
mech.set_supports(targets, {'x': [0.], 'y': [0.], 's': [0.],
                                'contact_width': CONTACT_WIDTH_M})
positions = np.array([girder.nominal_frame.XYZ for girder in girders.values()])
near      = NEAR_SUPPORT_INDEX
adjacent  = near + 1

################################################################################
# Primitive motion inputs
################################################################################

########################################
# Supply a time series
########################################
# Supplied samples can come from measurements, simulation or chosen values.
sampled = xt.mechanics.TimeSeries(
    time_s        = SAMPLED_TIME_S,
    values        = SAMPLED_Y_M,
    interpolation = 'linear',
)
mech.add_source(
    'samples', sampled,
    targets   = [targets[near]],
    component = 'y',
)

########################################
# Define a deterministic spectrum
########################################
# Peak amplitudes in metres, frequencies in Hz, phases in radians at t = 0.
# The two spectral lines are evaluated analytically at the requested time.
spectrum = xt.mechanics.Spectrum(
    frequency_hz = [FREQUENCY_HZ, SECOND_FREQ_HZ],
    amplitude    = [AMPLITUDE_M, SECOND_AMPLITUDE_M],
    phase_rad    = [0., .3],
)
mech.add_source(
    'spectrum', spectrum,
    targets   = targets,
    component = 'y',
)

########################################
# Define a correlated scalar PSD
########################################
# One-sided density in m²/Hz. The numerical realization is separate from the
# supplied spectrum; log-log interpolation describes the input between knots.
# Correlation length defines receiver coherency, not travel distance or delay.
# As the vertical (world Y) floor field it is sampled under each girder, which
# follows its floor contact rigidly, as for the travelling wave below.
# For this exponential spatial covariance the contact width is a physical
# input to the angular response (see lesson 006 for supports).
# A scalar PSD bound directly with component='y' instead prescribes motion
# at the body datum, without sampling the floor contact.
background = xt.mechanics.PSD(
    frequency_hz         = PSD_F_HZ,
    density              = PSD_M2_HZ,
    seed                 = SEED,
    correlation_length_m = CORRELATION_M,
    interpolation        = 'loglog',
)
vertical_floor = xt.mechanics.VectorGroundMotion(components = (None, background, None))
mech.add_source('ground', vertical_floor, targets = targets)

########################################
# Add an independent regional PSD with a resonant response
########################################
# Gaussian amplitude width and receiver correlation length are different laws.
# Shape an independent excitation spectrum using |H|², not the coherent floor.
region_response = xt.mechanics.BaseExcitedOscillator(
    frequency_hz  = REGION_RESONANCE_HZ,
    damping_ratio = REGION_DAMPING,
)
region_gain = np.abs(region_response.evaluate(PSD_F_HZ))
excess_psd  = REGION_PSD_FACTOR * PSD_M2_HZ * region_gain**2
regional    = xt.mechanics.PSD(
    frequency_hz         = PSD_F_HZ,
    density              = excess_psd,
    seed                 = SEED + 1,
    correlation_length_m = CORRELATION_M,
    interpolation        = 'loglog',
    region_center_m      = positions[near],
    region_width_m       = REGION_WIDTH_M,
)
regional_floor = xt.mechanics.VectorGroundMotion(components = (None, regional, None))
mech.add_source('regional_excess', regional_floor, targets = targets)

########################################
# Supply a joint six-coordinate PSD at one support
########################################
# Canonical coordinate order: x, y, s, pitch, yaw, roll. The diagonal contains
# the physical PSD of each coordinate; complex off-diagonal terms set relative
# phase and coherence. Here X has half the amplitude of Y and leads Y by 90°
# in the positive-frequency representation. No extra independent X/Y seeds.
joint_density = JOINT_PSD_PEAK * np.exp(-.5*((PSD_F_HZ-JOINT_CENTRE_HZ)/JOINT_WIDTH_HZ)**2)
joint_density[joint_density < JOINT_PSD_PEAK*1e-10] = 0.
csd = np.zeros((len(PSD_F_HZ), 6, 6), dtype = complex)
csd[:, 0, 0] = JOINT_X_Y_GAIN**2 * joint_density
csd[:, 1, 1] = joint_density
csd[:, 0, 1] = 1j * JOINT_X_Y_GAIN * joint_density
csd[:, 1, 0] = csd[:, 0, 1].conj()
joint = xt.mechanics.PSD(
    frequency_hz  = PSD_F_HZ,
    density       = csd,
    seed          = SEED + 2,
    interpolation = 'loglog',
)
mech.add_source('joint', joint, targets = [targets[near]])

################################################################################
# Derived helpers
################################################################################

########################################
# A single harmonic and a directional plane wave
########################################
# Harmonic is the single-frequency convenience input. The plane-wave helper
# uses a shared waveform with uniform gain and directional propagation delay.
# Polarization specifies displacement, independently of propagation direction.
harmonic = xt.mechanics.Harmonic(
    amplitude    = AMPLITUDE_M,
    frequency_hz = FREQUENCY_HZ,
)
plane_wave = xt.mechanics.PlaneWave(
    source       = harmonic,
    speed_m_s    = WAVE_SPEED_M_S,
    direction    = WAVE_DIRECTION_XYZ,
    polarization = (0., 1., 0.),
)
mech.add_source('plane_wave', plane_wave, targets = targets)

########################################
# Locate a prescribed point excitation
########################################
# The mounted equipment identifies a nominal source position. Exponential gain
# and direct-distance delay describe prescribed displacement, not structural
# force transmission. Mechanical coupling to a neighbouring girder requires
# separately supplied transfer responses between physical reference ports.
pump = mech.new_body(
    'pump',
    parent = girders[targets[near]],
    kind   = 'equipment',
    offset = (PUMP_OFFSET_M, 0., 0.),
)
pump_waveform = xt.mechanics.Harmonic(
    amplitude    = PUMP_AMPLITUDE_M,
    frequency_hz = PUMP_FREQUENCY_HZ,
)
pump_motion = xt.mechanics.PointSource(
    source               = pump_waveform,
    position_m           = pump.nominal_frame.XYZ,
    attenuation_length_m = PUMP_DECAY_M,
    speed_m_s            = WAVE_SPEED_M_S,
    polarization         = (0., 1., 0.),
)
mech.add_source('pump', pump_motion, targets = targets)

################################################################################
# Calculate one reusable motion record
################################################################################

########################################
# Inspect the source definitions
########################################
print('Motion sources\n--------------')
mech.get_source_table().cols['name model component n_targets'].show(maxwidth = 'full')
print(f'Supplied samples and pump location: {targets[near]}')

########################################
# Compute and apply the combined motion
########################################
times  = np.arange(N_SAMPLES) * SAMPLE_STEP_S
motion = mech.compute_time_series(time_s = times)
mech.apply(time_s = INSPECT_TIME_S, time_series = motion)

# Compare the requested pose with the native survey of the installed fields.
requested = line_mech.get_table(time_s = INSPECT_TIME_S, time_series = motion)
applied   = line_mech.get_applied_table()
readback  = xt.Table(
    data = {
        'name':             applied.name,
        'body':             applied.body,
        'Requested Y [nm]': requested.total_Y * 1e9,
        'Installed Y [nm]': applied.Y * 1e9,
    },
)
print(f'\nCombined motion at t = {INSPECT_TIME_S:g} s\n'
      '-----------------------------------')
readback.rows[[quad_names[near], quad_names[adjacent], quad_names[-1]]].show(maxwidth = 'full')

################################################################################
# Inspect the individual contributions
################################################################################

########################################
# Compare the background, regional excess and pump
########################################
values         = motion.values
background_y   = values['ground'][:, :, 1]
ground_y       = background_y + values['regional_excess'][:, :, 1]
pump_y         = values['pump'][:, :, 1]
background_rms = np.std(background_y, axis = 0) * 1e9
ground_rms     = np.std(ground_y, axis = 0) * 1e9

print('\nGround motion\n-------------')
print(f'One-sided PSD; record duration {N_SAMPLES * SAMPLE_STEP_S:g} s')
print(f'Background correlation length: {CORRELATION_M:g} m')
print(f'Regional Gaussian width: {REGION_WIDTH_M:g} m')
print(f'Regional response resonance: {REGION_RESONANCE_HZ:g} Hz, damping ratio {REGION_DAMPING:g}')

print('\nJoint PSD\n---------')
joint_fft = np.fft.rfft(values['joint'][:, 0, :2], axis = 0)
peak_bin  = np.argmax(np.abs(joint_fft[:, 1]))
xy_ratio  = joint_fft[peak_bin, 0] / joint_fft[peak_bin, 1]
print(f'Realized X/Y amplitude ratio: {abs(xy_ratio):.3f}')
print(f'Realized X phase lead: {np.angle(xy_ratio, deg = True):.1f} deg')

print('\nLocalized displacement\n----------------------')
print(f'Exponential attenuation length: {PUMP_DECAY_M:g} m')
print(f'Propagation speed: {WAVE_SPEED_M_S:g} m/s')

########################################
# Inspect the actual alignment at illustrative freeze times
########################################
# Use off-grid freeze times to distinguish interpolating supplied samples from
# evaluating an analytical source. The step plot holds each installed value.
# This is an explicit freeze schedule; example 004 demonstrates turn clocks.
# A line's revolution period does not define the physical source waveform.
freeze_times = np.arange(0., .5 + FREEZE_STEP_S, FREEZE_STEP_S)
frozen_y     = {}
for source_name in ('spectrum', 'samples'):
    disabled = [name for name in mech.sources if name != source_name]
    shifts   = []
    for time in freeze_times:
        mech.apply(time_s = time, time_series = motion, disabled_sources = disabled)
        shifts.append(line[quad_names[near]].shift_y)
    frozen_y[source_name] = np.array(shifts)

# Leave the line in the combined state at the requested inspection time.
mech.apply(time_s = INSPECT_TIME_S, time_series = motion)

################################################################################
# Plot time-dependent inputs and frozen alignments
################################################################################

########################################
# Evaluate each input and compare to the actual installed values
########################################
fig, axes = plt.subplots(1, 2, figsize = (10, 4.3), sharey = True)
plot_times = np.linspace(0., .5, 500)
for ax, name, source, title in [
    (axes[0], 'spectrum', spectrum, 'Analytical spectrum: two frequencies'),
    (axes[1], 'samples', sampled, 'Linear interpolation of supplied samples'),
]:
    continuous = source.evaluate(time_s = plot_times, positions_m = positions[near:near+1])
    ax.plot(plot_times, continuous[:, 0] * 1e9, '--', color = '.4',
            label = 'Source evaluation')
    ax.step(freeze_times, frozen_y[name] * 1e9, where = 'post', color = 'tab:blue',
            label = f'Installed alignment, updated every {FREEZE_STEP_S*1e3:g} ms')
    ax.plot(freeze_times, frozen_y[name] * 1e9, 'o', color = 'tab:blue', ms = 3)
    ax.set(xlabel = 'Physical time [s]', title = title, xlim = (0., .5))

axes[0].set_ylabel('Vertical displacement [nm]')
axes[1].plot(SAMPLED_TIME_S[:-1], np.array(SAMPLED_Y_M[:-1]) * 1e9,
             's', mfc = 'none', mec = 'k', ms = 7, label = 'Supplied samples')
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc = 'lower center', ncol = 3, frameon = False, fontsize = 9)
fig.tight_layout(rect = (0., .095, 1., 1.))

################################################################################
# Plot the stochastic ground motion and its regional excess
################################################################################

########################################
# Compare the spectra and the regional transfer function
########################################
fig, axes = plt.subplots(2, 2, figsize = (10.5, 7.))
ax = axes[0, 0]
ax.loglog(PSD_F_HZ, PSD_M2_HZ * 1e18, label = 'Background')
ax.loglog(PSD_F_HZ, (PSD_M2_HZ + excess_psd) * 1e18, label = 'At regional centre')
ax.axvline(REGION_RESONANCE_HZ, ls = ':', color = '.5')
ax.set(
    xlabel = 'Frequency [Hz]',
    ylabel = 'Displacement PSD [nm²/Hz]',
    title  = 'Displacement spectra supplied to mechanics',
)
ax.legend(fontsize = 9)

ax = axes[0, 1]
ax.loglog(PSD_F_HZ, region_gain, color = 'tab:orange')
ax.axvline(REGION_RESONANCE_HZ, ls = ':', color = '.5')
ax.set(
    xlabel = 'Frequency [Hz]',
    ylabel = 'Displacement gain |H| [m/m]',
    title  = f'Local response: {REGION_RESONANCE_HZ:g} Hz resonance',
)

########################################
# Compare the spatial correlation and RMS of the realized motion
########################################
ax           = axes[1, 0]
distances    = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis = 2)
correlations = np.corrcoef(background_y, rowvar = False)
row, col     = np.triu_indices(len(targets), k = 1)
distance     = np.linspace(0., distances.max(), 300)
ax.plot(distance, np.exp(-distance / CORRELATION_M), '--', color = '.35',
        label = 'Ensemble target')
ax.scatter(distances[row, col], correlations[row, col], s = 20, alpha = .65,
           label = 'Finite record')
ax.set(
    xlabel = 'Separation [m]',
    ylabel = 'Correlation',
    title  = f'Background: correlation length {CORRELATION_M:g} m',
)
ax.legend(fontsize = 9)

ax       = axes[1, 1]
centre_z = positions[near, 2]
ax.axvspan(centre_z - REGION_WIDTH_M, centre_z + REGION_WIDTH_M,
           color = 'tab:orange', alpha = .12)
ax.axvline(centre_z, ls = ':', color = 'tab:orange')
ax.plot(positions[:, 2], background_rms, 'o-', label = 'Background')
ax.plot(positions[:, 2], ground_rms, 's-', color = 'tab:orange', label = 'With excess')
ax.set(
    xlabel = 'World Z [m]',
    ylabel = 'Vertical RMS [nm]',
    title  = f'Local excess: Gaussian width {REGION_WIDTH_M:g} m',
)
ax.legend(fontsize = 9)
fig.tight_layout()

################################################################################
# Plot joint-coordinate motion from a matrix PSD
################################################################################

########################################
# Compare coherent motion in time and in the transverse plane
########################################
fig, axes = plt.subplots(1, 2, figsize = (9.5, 4.),
                         gridspec_kw = {'width_ratios': [2.1, 1.]})
xy   = values['joint'][:, 0, :2] * 1e9
mask = times <= .5
axes[0].plot(times[mask], xy[mask, 0], label = 'X')
axes[0].plot(times[mask], xy[mask, 1], label = 'Y')
axes[0].set(xlabel = 'Time [s]', ylabel = 'Displacement [nm]',
            title = f'Joint motion at {targets[near]}')
axes[0].legend(loc = 'upper right', frameon = False, ncol = 2)
axes[1].plot(xy[mask, 0], xy[mask, 1], color = 'tab:purple')
axes[1].axhline(0., color = '.8', lw = .8, zorder = 0)
axes[1].axvline(0., color = '.8', lw = .8, zorder = 0)
axes[1].plot(*xy[0], 'o', color = 'tab:purple')
axes[1].annotate('Start', xy = xy[0], xytext = (9, -5),
                 textcoords = 'offset points', fontsize = 9)
axes[1].set(xlabel = 'X [nm]', ylabel = 'Y [nm]', aspect = 'equal',
            title = 'Joint displacement trajectory')
axes[1].margins(x = .35, y = .1)
fig.suptitle(f'Coherent X/Y motion — {JOINT_CENTRE_HZ:g} Hz band, amplitude ratio {JOINT_X_Y_GAIN:g}, X leads by 90°')
fig.tight_layout()

################################################################################
# Plot a travelling plane wave in the surveyed geometry
################################################################################

########################################
# Evaluate the spatial field at two physical times
########################################
z = np.linspace(positions[0, 2] - 1., positions[-1, 2] + 1., 400)
x = np.linspace(-4., 4., 160)
Z, X = np.meshgrid(z, x)
surface_positions = np.column_stack((X.ravel(), np.zeros(X.size), Z.ravel()))
wave_times        = np.array([0., WAVE_SNAPSHOT_S])
wave_field        = plane_wave.evaluate(time_s = wave_times, positions_m = surface_positions)
peak_nm           = AMPLITUDE_M * 1e9

########################################
# Compare the phase fronts and the fixed support locations
########################################
fig  = plt.figure(figsize = (12., 4.4))
grid = fig.add_gridspec(2, 3, width_ratios = [1., 1., .035])
# Isolate the plane wave and read the local vertical motion of each support.
disabled  = [name for name in mech.sources if name != 'plane_wave']
support_y = []
for time in wave_times:
    poses = mech.get_table(time_s = time, time_series = motion, disabled_sources = disabled)
    support_y.append([poses['dynamic_Y', name] * 1e9 for name in targets])
support_y = np.array(support_y)

axis_y     = plane_wave.evaluate(time_s = wave_times,
                                positions_m = np.column_stack((z*0., z*0., z)))[..., 1] * 1e9
cmap       = plt.get_cmap('RdBu_r')
norm       = Normalize(vmin = -peak_nm, vmax = peak_nm)
box_aspect = (x[-1] - x[0]) / (z[-1] - z[0])
for index, time in enumerate(wave_times):
    ax       = fig.add_subplot(grid[index, 0])
    wave_y   = wave_field[index, :, 1].reshape(Z.shape) * 1e9
    contours = ax.pcolormesh(Z, X, wave_y, shading = 'auto', cmap = cmap, norm = norm)
    for (X_body, _, Z_body), height in zip(positions, support_y[index]):
        corner = (Z_body - SUPPORT_LENGTH_M / 2, X_body - SUPPORT_WIDTH_M / 2)
        ax.add_patch(Rectangle(
            corner, SUPPORT_LENGTH_M, SUPPORT_WIDTH_M,
            facecolor = cmap(norm(height)), edgecolor = 'white', lw = 3.5,
        ))
        ax.add_patch(Rectangle(
            corner, SUPPORT_LENGTH_M, SUPPORT_WIDTH_M,
            facecolor = 'none', edgecolor = '.15', lw = 1.2,
        ))
    ax.set(ylabel = 'World X [m]', title = f'Survey — t = {time:g} s',
           xlim = (z[0], z[-1]), ylim = (x[0], x[-1]), aspect = 'equal')
    if index == 1:
        arrow_start = np.array([positions[-3, 2], -3.])
        arrow_delta = WAVE_SPEED_M_S * WAVE_SNAPSHOT_S * np.array(plane_wave.direction)[[2, 0]]
        ax.annotate('', xy = arrow_start + arrow_delta, xytext = arrow_start,
                    arrowprops = {'arrowstyle': '->', 'color': 'white', 'lw': 2.5})
        ax.text(*arrow_start, 'Propagation', ha = 'right', va = 'top',
                color = 'white', fontsize = 8, weight = 'bold')
        ax.set_xlabel('World Z [m]')

    ax = fig.add_subplot(grid[index, 1])
    ax.set_box_aspect(box_aspect)
    ax.axhline(0., ls = '--', color = '.65', lw = .9)
    ax.plot(z, axis_y[index], color = '.45', lw = 1.1, alpha = .8)
    for station, height in zip(positions[:, 2], support_y[index]):
        ax.add_patch(Rectangle(
            (station - SUPPORT_LENGTH_M/2, height - 5.), SUPPORT_LENGTH_M, 10.,
            facecolor = cmap(norm(height)), edgecolor = '.15', lw = 1.2,
            zorder    = 3,
        ))
    ax.set(ylabel = 'Y displacement [nm]', title = f'Elevation — t = {time:g} s',
           xlim = (z[0], z[-1]), ylim = (-1.3*peak_nm, 1.3*peak_nm))
    if index == 1:
        ax.set_xlabel('World Z [m]')
cax = fig.add_subplot(grid[:, 2])
fig.colorbar(contours, cax = cax, label = 'Vertical displacement [nm]')
fig.suptitle(f'Plane wave — {FREQUENCY_HZ:g} Hz, {WAVE_SPEED_M_S:g} m/s\n'
             'Local displacement of each support (elevation boxes schematic)', fontsize = 12)
fig.tight_layout()

################################################################################
# Plot a local excitation in the surveyed geometry
################################################################################

########################################
# Show the pump position, attenuation and propagation delay
########################################
fig           = plt.figure(figsize = (10.5, 6.))
grid          = fig.add_gridspec(2, 2, height_ratios = [1.4, 1.], width_ratios = [1., .035])
ax            = fig.add_subplot(grid[0, 0])
pump_position = pump.nominal_frame.XYZ
pump_distance = np.linalg.norm(positions - pump_position, axis = 1)
distance_map  = np.sqrt((Z - pump_position[2])**2 + (X - pump_position[0])**2
                       + pump_position[1]**2)
gain_map  = np.exp(-distance_map / PUMP_DECAY_M)
delay_map = distance_map / WAVE_SPEED_M_S * 1e3
contours  = ax.contourf(Z, X, gain_map, levels = np.linspace(0., 1., 11), cmap = 'Blues')
lag_lines = ax.contour(Z, X, delay_map, levels = [50., 100., 200.], colors = '.4',
                       linestyles = 'dashed', linewidths = .8)
ax.clabel(lag_lines, fmt = '%g ms', fontsize = 8)
for index, (X_body, _, Z_body) in enumerate(positions):
    ax.add_patch(Rectangle(
        (Z_body - SUPPORT_LENGTH_M / 2, X_body - SUPPORT_WIDTH_M / 2),
        SUPPORT_LENGTH_M, SUPPORT_WIDTH_M,
        facecolor = 'white', edgecolor = '.25', zorder = 3,
    ))
    ax.text(Z_body, X_body - SUPPORT_WIDTH_M / 2 - .3, targets[index],
            ha = 'center', va = 'top', fontsize = 8)
ax.plot(pump_position[2], pump_position[0], '*', color = 'tab:orange', mec = '.2',
        ms = 13, zorder = 5)
ax.annotate(
    'Pump',
    xy         = (pump_position[2], pump_position[0]),
    xytext     = (pump_position[2] - 1.6, pump_position[0] + 2.1),
    arrowprops = {'arrowstyle': '->', 'color': '.15'},
    ha         = 'center',
)
ax.set(
    xlabel = 'World Z [m]',
    ylabel = 'World X [m]',
    title  = f'Point excitation: gain exp(−r/{PUMP_DECAY_M:g} m), delay r/({WAVE_SPEED_M_S:g} m/s)',
    xlim   = (z[0], z[-1]),
    ylim   = (x[0], x[-1]),
    aspect = 'equal',
)
cax = fig.add_subplot(grid[0, 1])
fig.colorbar(contours, cax = cax, label = 'Displacement gain [m/m]')

########################################
# Compare the propagated waveform at two actual supports
########################################
ax        = fig.add_subplot(grid[1, 0])
pump_mask = times <= 2 / PUMP_FREQUENCY_HZ
input_y   = pump_waveform.evaluate(time_s = times[pump_mask], positions_m = pump_position[None, :])
ax.plot(times[pump_mask] * 1e3, input_y[:, 0] * 1e9, '--', color = '.5', label = 'At pump')
for index in (near, adjacent):
    delay_ms = 1e3 * pump_distance[index] / WAVE_SPEED_M_S
    gain     = np.exp(-pump_distance[index] / PUMP_DECAY_M)
    ax.plot(times[pump_mask] * 1e3, pump_y[pump_mask, index] * 1e9,
            label = f'{targets[index]}: gain {gain:.2f}, delay {delay_ms:.1f} ms')
ax.set(
    xlabel = 'Physical time [ms]',
    ylabel = 'Vertical motion [nm]',
    title  = 'Same pump waveform at two support centres',
)
ax.legend(ncol = 3, loc = 'upper center', bbox_to_anchor = (.5, -.22),
          fontsize = 9, frameon = False)
fig.tight_layout()
plt.show()
