# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import xtrack as xt

################################################################################
# User parameters
################################################################################

########################################
# Illustrative mechanical assembly
########################################
QUAD_LENGTH_M   = .5
BPM_GAP_M       = .15
GIRDER_Y_M      = -.35
GIRDER_HEIGHT_M = .2
GIRDER_LENGTH_M = 2.2
MAGNET_HEIGHT_M = .3
FLOOR_Y_M       = -.75

########################################
# Floor displacement and record grid
########################################
FLOOR_PEAK_M    = [50e-9, 20e-9, 10e-9]
FLOOR_HZ        = [10., 35., 80.]
N_SAMPLES       = 1000
DURATION_S      = 2.                    # Integer cycles for periodic replay
DT_S            = DURATION_S / N_SAMPLES
INSPECT_TIME_S  = .12

########################################
# Illustrative conditional response parameters
########################################
GIRDER_MASS_KG  = 500.
MAGNET_MASS_KG  = 150.
GIRDER_HZ       = 12.                   # Unloaded frequency used to set stiffness
MAGNET_HZ       = 35.
BPM_HZ          = 80.
DAMPING         = .15

################################################################################
# Setup
################################################################################

########################################
# Build the design line
########################################
env = xt.Environment()
env.new('q', xt.Quadrupole, length = QUAD_LENGTH_M, k1 = .1)
env.new('gap', xt.Drift, length = BPM_GAP_M)
env.elements['bpm'] = xt.BeamStatsMonitor(stop_at_turn = 1, stats = ['mean_y'])
line = env.new_line(
    name       = 'line',
    components = ['q', 'gap', 'bpm'],
)

########################################
# Define the mechanical hierarchy
########################################
mech      = env.mechanics
line_mech = line.mechanics
line_mech.adopt_reference()

girder = line_mech.new_girder(
    'girder',
    at     = 'q@center',
    offset = (0., GIRDER_Y_M, 0.),
)
magnet = line_mech.new_body(
    'magnet',
    parent   = girder,
    kind     = 'magnet',
    at       = 'parent',
    offset   = (0., -GIRDER_Y_M, 0.),
    elements = ['q'],
)
pickup = line_mech.new_body(
    'pickup',
    parent   = magnet,
    kind     = 'pickup',
    at       = 'parent',
    offset   = (0., 0., QUAD_LENGTH_M / 2 + BPM_GAP_M),
    elements = ['bpm'],
)

################################################################################
# Specify the input ground motion
################################################################################

########################################
# Sample the ground field at the girder reference
########################################
# This example uses uniform vertical motion and an effective floor input.
# Contact geometry is not required: a uniform floor moves without rotation.
times    = np.arange(N_SAMPLES) * DT_S
waveform = xt.mechanics.Spectrum(
    amplitude    = FLOOR_PEAK_M,
    frequency_hz = FLOOR_HZ,
)
floor = xt.mechanics.sample_field(
    xt.mechanics.VectorGroundMotion(components = (None, waveform, None)),
    time_s      = times,
    positions_m = [girder.nominal_frame.XYZ],
)
base = floor.to_rigid_motion(
    frames       = [girder.nominal_frame],
    target_names = (girder.name,),
)

################################################################################
# Define the transfer functions
################################################################################

########################################
# Loaded girder and magnet model
########################################
# The two-mass model supplies conditional absolute displacement ratios.
# It accounts for the magnet loading the girder, with no independent magnet force.
omega_g = 2 * np.pi * GIRDER_HZ
omega_m = 2 * np.pi * MAGNET_HZ

parameters = dict(
    girder_mass_kg       = GIRDER_MASS_KG,
    magnet_mass_kg       = MAGNET_MASS_KG,
    floor_stiffness_n_m  = GIRDER_MASS_KG * omega_g**2,
    magnet_stiffness_n_m = MAGNET_MASS_KG * omega_m**2,
    floor_damping_ns_m   = 2 * DAMPING * GIRDER_MASS_KG * omega_g,
    magnet_damping_ns_m  = 2 * DAMPING * MAGNET_MASS_KG * omega_m,
)
floor_to_girder  = xt.mechanics.LoadedTwoMass(**parameters, stage = 'floor_to_girder')
girder_to_magnet = xt.mechanics.LoadedTwoMass(**parameters, stage = 'girder_to_magnet')

########################################
# Supply a tabulated complex BPM response
########################################
# A response table contains complex H(f), not just the gain. Here it is generated
# from an illustrative oscillator; a measured response can be supplied instead.
# The pickup is taken to have negligible reaction loading on the magnet.
bpm_oscillator = xt.mechanics.BaseExcitedOscillator(
    frequency_hz  = BPM_HZ,
    damping_ratio = DAMPING,
)
response_f = np.linspace(0., .5 / DT_S, 251)
response_h = bpm_oscillator.evaluate(response_f)

magnet_to_pickup = xt.mechanics.TabulatedResponse(
    frequency_hz = response_f,
    response     = response_h,
)

################################################################################
# Propagate the motion through the hierarchy
################################################################################

########################################
# Compute the absolute response at each physical reference point
########################################
# Offline FFT filtering assumes periodic replay of the supplied record.
girder_motion = base.through(floor_to_girder)

# Transport the carried motion to the magnet's nominal reference frame.
magnet_carried = girder_motion.transport(
    from_frames  = [girder.nominal_frame],
    to_frames    = [magnet.nominal_frame],
    target_names = (magnet.name,),
)
magnet_motion = magnet_carried.through(girder_to_magnet)

# The BPM is at a different longitudinal port on the magnet assembly.
pickup_carried = magnet_motion.transport(
    from_frames  = [magnet.nominal_frame],
    to_frames    = [pickup.nominal_frame],
    target_names = (pickup.name,),
)
pickup_motion = pickup_carried.through(magnet_to_pickup)

########################################
# Apply only the relative motion at child mounts
########################################
# Children already inherit the motion of their parent. Binding their total
# response again would count the parent's motion twice.
magnet_relative = magnet_motion.relative_to(magnet_carried)
pickup_relative = pickup_motion.relative_to(pickup_carried)

mech.add_source('girder_response', girder_motion, targets = [girder.name])
mech.add_source('magnet_relative', magnet_relative, targets = [magnet.name])
mech.add_source('pickup_relative', pickup_relative, targets = [pickup.name])
mech.apply(time_s = INSPECT_TIME_S)

################################################################################
# Inspect the response and installed alignments
################################################################################

########################################
# Compare the absolute and differential motion
########################################
records = (base, girder_motion, magnet_motion, pickup_motion)
labels  = ('Floor input', 'Girder', 'Magnet', 'BPM')
colours = ('.35', '#c39040', 'tab:blue', 'tab:green')
print('Mechanical hierarchy\n--------------------')
mech.get_table().cols['name kind parent'].show()
print('\nGround input\n------------')
print('Uniform vertical displacement; no explicit contact geometry.')
print('See example 006 for explicit support and contact arrangements.')

rms     = np.array([np.std(record.values[:, 0, 1]) for record in records]) * 1e9
at_time = np.array([np.interp(INSPECT_TIME_S, times, record.values[:, 0, 1])
                    for record in records]) * 1e9
response_table = xt.Table(
    data = {
        'name':     np.array(labels),
        'RMS [nm]': rms,
        'Y [nm]':   at_time,
    },
)
print(f'\nAbsolute vertical response at t = {INSPECT_TIME_S:g} s\n'
      '--------------------------------------------')
response_table.show(maxwidth = 'full', digits = 3, fixed = 'f')

########################################
# Read the applied element poses
########################################
applied = line_mech.get_applied_table()
readback = xt.Table(
    data = {
        'name':            applied.name,
        'body':            applied.body,
        'Expected Y [nm]': at_time[2:],
        'Applied Y [nm]':  applied.Y * 1e9,
    },
)
print('\nRequested versus applied dynamic placement\n------------------------------------------')
readback.show(maxwidth = 'full', digits = 3, fixed = 'f')

################################################################################
# Plot the physical response hierarchy
################################################################################

########################################
# Show the nominal bodies and effective floor input in elevation
########################################
fig, ax = plt.subplots(figsize = (8., 4.))
ax.add_patch(Rectangle((-1.2, FLOOR_Y_M-.07), 2.4, .07,
                       facecolor = '.75', edgecolor = '.4'))

# The dashed arrow denotes the input to the response, not a specified footing.
ax.annotate('', xy = (0., GIRDER_Y_M-GIRDER_HEIGHT_M/2),
            xytext = (0., FLOOR_Y_M), arrowprops = dict(arrowstyle = '->',
            linestyle = '--', color = '.3'))
ax.text(.08, (FLOOR_Y_M + GIRDER_Y_M - GIRDER_HEIGHT_M/2)/2,
        'Effective response\n(support geometry unspecified)', va = 'center', fontsize = 9)
ax.add_patch(Rectangle((-GIRDER_LENGTH_M/2, GIRDER_Y_M-GIRDER_HEIGHT_M/2),
                       GIRDER_LENGTH_M, GIRDER_HEIGHT_M,
                       facecolor = colours[1], edgecolor = '.25'))
ax.add_patch(Rectangle((-.075, GIRDER_Y_M+GIRDER_HEIGHT_M/2), .15,
                       -MAGNET_HEIGHT_M/2-GIRDER_Y_M-GIRDER_HEIGHT_M/2,
                       facecolor = '.55', edgecolor = '.3'))
ax.add_patch(Rectangle((-QUAD_LENGTH_M/2, -MAGNET_HEIGHT_M/2),
                       QUAD_LENGTH_M, MAGNET_HEIGHT_M,
                       facecolor = colours[2], edgecolor = '.25'))
bpm_s = QUAD_LENGTH_M/2 + BPM_GAP_M

# Illustrative bracket carries the BPM from the magnet assembly.
ax.plot([QUAD_LENGTH_M/2, bpm_s, bpm_s], [-.12, -.12, -.08],
        color = '.4', lw = 5, solid_capstyle = 'butt')
ax.add_patch(Rectangle((bpm_s-.035, -.08), .07, .16,
                       facecolor = colours[3], edgecolor = '.25'))
ax.axhline(0., ls = '--', lw = .8, color = '.4', zorder = 0)
ax.text(0., GIRDER_Y_M, 'Girder', ha = 'center', va = 'center', color = 'white')
ax.text(0., .19, 'Magnet', ha = 'center', color = colours[2])
ax.text(bpm_s+.065, .085, 'BPM', va = 'bottom', color = colours[3])
ax.text(0., FLOOR_Y_M-.035, 'Floor input', va = 'center', ha = 'center', fontsize = 9)
ax.set(xlabel = 'Local s [m]', ylabel = 'World Y [m]',
       title = 'Floor → girder → magnet → BPM',
       xlim = (-1.5, 1.5), ylim = (-.9, .35), aspect = 'equal')
fig.tight_layout()

################################################################################
# Plot the transfer functions
################################################################################

########################################
# Compare gain and phase of the conditional responses
########################################
fig, axes = plt.subplots(1, 2, figsize = (10., 4.))
freq = np.geomspace(.5, 150., 400)
for response, label, colour in [
    (floor_to_girder, 'Floor → girder', colours[1]),
    (girder_to_magnet, 'Girder → magnet', colours[2]),
    (magnet_to_pickup, 'Magnet → BPM', colours[3]),
]:
    transfer = response.evaluate(freq)
    axes[0].loglog(freq, np.abs(transfer), color = colour, label = label)
    axes[1].semilogx(freq, np.unwrap(np.angle(transfer))*180/np.pi, color = colour)
axes[0].axhline(1., ls = ':', color = '.6')
axes[0].set(xlabel = 'Frequency [Hz]', ylabel = 'Gain |H| [m/m]', title = 'Displacement gain')
axes[1].set(xlabel = 'Frequency [Hz]', ylabel = 'Phase [deg]', title = 'Response phase')
for ax in axes:
    for f in FLOOR_HZ:
        ax.axvline(f, ls = '--', color = '.6', lw = .9)
handles, labels_ = axes[0].get_legend_handles_labels()
fig.legend(handles, labels_, loc = 'lower center', ncol = 3, frameon = False)
fig.suptitle('Conditional transfer functions (dashed: floor excitation frequencies)')
fig.tight_layout(rect = (0., .09, 1., 1.))

################################################################################
# Plot the absolute and differential motion
################################################################################

########################################
# Separate inherited motion from additional movement at each mount
########################################
fig, axes = plt.subplots(3, 1, figsize = (9., 7.7), sharex = True)
mask = times <= .4
for label, record, colour, style in zip(labels, records, colours, ('--', '-', '-', '--')):
    axes[0].plot(times[mask], record.values[mask, 0, 1]*1e9,
                 label = label, color = colour, ls = style)
axes[0].set(ylabel = 'Displacement [nm]')
axes[0].set_title('Absolute vertical motion', pad = 26)
axes[0].legend(loc = 'lower center', bbox_to_anchor = (.5, 1.),
               ncol = 4, frameon = False, fontsize = 9)

for ax, label, record, colour in [
    (axes[1], 'Magnet relative to girder', magnet_relative, colours[2]),
    (axes[2], 'BPM relative to magnet', pickup_relative, colours[3]),
]:
    ax.plot(times[mask], record.values[mask, 0, 1]*1e9, color = colour)
    ax.set(ylabel = 'Displacement [nm]', title = label)
    ax.axhline(0., ls = ':', color = '.6', lw = .8)

axes[2].set_xlabel('Physical time [s]')
for ax in axes:
    ax.axvline(INSPECT_TIME_S, ls = ':', color = '.5')
fig.tight_layout()
plt.show()
