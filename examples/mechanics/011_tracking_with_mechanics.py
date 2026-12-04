# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
import xtrack as xt

import numpy as np
from scipy.constants import c

import matplotlib.pyplot as plt

################################################################################
# User parameters
################################################################################

########################################
# Toy ring and tracked bunch
########################################
N_BPMS          = 3
BLOCK_TURNS     = 250
N_PARTICLES     = 8
ARC_LENGTH_M    = 10_000.
P0C_EV          = 45.6e9
DAMPING_PER_ARC = .015                 # Linear amplitude damping per arc map

########################################
# Prescribed vibration and applied mover positions
########################################
MOTION_PEAK_M  = .5e-6
MOTION_HZ      = 40.
PHASE_STEP_RAD = np.pi / 3
MOVER_ON_M     = 2e-6
MOVER_OFF_M    = -1e-6
RAMP_STEPS     = 20
TURNS_PER_STEP = 5

################################################################################
# Setup
################################################################################

########################################
# Pair a fixed observer with each mechanically attached pickup
########################################
env = xt.Environment()

bpm_names   = [f'bpm{i + 1}' for i in range(N_BPMS)]
fixed_names = [f'fixed{i + 1}' for i in range(N_BPMS)]
quad_names  = [f'q{i + 1}' for i in range(N_BPMS)]
components  = []

for index, (quad, fixed, bpm) in enumerate(zip(quad_names, fixed_names, bpm_names)):
    arc = f'arc{index + 1}'
    env.new(quad, xt.Quadrupole, length = .2, k1 = .02)
    # The transport map damps the free oscillation; this is not a radiation model.
    env.elements[arc] = xt.LineSegmentMap(
        length          = ARC_LENGTH_M,
        qx              = .08,
        qy              = .09,
        betx            = 10.,
        bety            = 10.,
        damping_rate_x  = DAMPING_PER_ARC,
        damping_rate_px = DAMPING_PER_ARC,
        damping_rate_y  = DAMPING_PER_ARC,
        damping_rate_py = DAMPING_PER_ARC,
    )
    for name in (fixed, bpm):
        env.elements[name] = xt.BeamStatsMonitor(
            stop_at_turn = 3 * BLOCK_TURNS,
            stats        = ['mean_x', 'mean_y', 'num_particles'],
        )
    components.extend([quad, fixed, bpm, arc])

########################################
# Construct the ring and prepare tracking
########################################
line = env.new_line(name = 'ring', components = components)
line.set_particle_ref('positron', p0c = P0C_EV)
line.build_tracker()

length_m       = line.get_length()
period_s       = length_m / (float(line.particle_ref.beta0[0]) * c)
damping_time_s = -period_s / (N_BPMS * np.log1p(-DAMPING_PER_ARC))

################################################################################
# Configure the mechanics
################################################################################

########################################
# Mount the magnets and BPMs on their respective girders
########################################
mech      = env.mechanics
line_mech = line.mechanics
line_mech.adopt_reference()

assignments = {f'girder{i + 1}': [quad, bpm]
               for i, (quad, bpm) in enumerate(zip(quad_names, bpm_names))}
assignments['girder1'] = ['bpm1']
line_mech.new_girders(assignments)

# Only q1 has an independent mover; bpm1 remains attached to girder1.
carriage = line_mech.new_body(
    'carriage',
    parent   = 'girder1',
    elements = ['q1'],
    kind     = 'mover',
)

########################################
# Prescribe the vibration of each girder
########################################
for index, name in enumerate(assignments):
    motion = xt.mechanics.Harmonic(
        amplitude    = MOTION_PEAK_M,
        frequency_hz = MOTION_HZ,
        phase_rad    = index * PHASE_STEP_RAD,
    )
    mech.add_source(
        f'motion.{name}',
        motion,
        targets   = name,
        component = 'y',
    )

################################################################################
# Track with prescribed vibration
################################################################################

########################################
# Prepare the initial bunch
########################################
particles = line.build_particles(
    x = np.linspace(-1e-6, 1e-6, N_PARTICLES),
    y = np.linspace(-2e-6, 2e-6, N_PARTICLES),
)

########################################
# Track the first block with one mechanical update per turn
########################################
line_mech.enable_vibrations()
line.track(particles, num_turns = BLOCK_TURNS)

########################################
# Inspect the prescribed motion on the physical turn clock
########################################
first_times = np.arange(BLOCK_TURNS) * period_s
first_poses = line_mech.get_table(time_s = 0.)
first_quad  = first_poses.rows['q1'].get_time_series(time_s = first_times)
first_bpms  = [first_poses.rows[name].get_time_series(time_s = first_times)
               for name in bpm_names]

################################################################################
# Apply a live magnet mover while the beam remains stored
################################################################################

########################################
# Add the live control source
########################################
line_mech.freeze_updates()
mover = xt.mechanics.LiveValue(0.)
mech.add_source(
    'mover',
    mover,
    targets   = carriage.name,
    component = 'y',
    role      = 'control',
    live      = True,
)

print('Mechanical hierarchy\n--------------------')
hierarchy = line_mech.get_hierarchy_table()
hierarchy.cols['name parent kind depth'].show(maxwidth = 'full')

print('\nMotion sources\n--------------')
mech.get_source_table().cols['name role capability component target_names'].show()

########################################
# Track the next block and record the actual applied inputs
########################################
line_mech.enable_vibrations()
recorder = line_mech.record_applied_sources(
    sources     = ['mover'],
    max_samples = BLOCK_TURNS,
    case_scope  = 'line',
)

# Ramp the mover gradually rather than excite a large betatron transient.
for position in np.linspace(0., MOVER_ON_M, RAMP_STEPS + 1)[1:]:
    mover.value = position
    line.track(particles, num_turns = TURNS_PER_STEP)

line.track(particles, num_turns = BLOCK_TURNS - RAMP_STEPS * TURNS_PER_STEP)
history_on = recorder.snapshot()
recorder.stop()

################################################################################
# Remove vibration while keeping the mover active
################################################################################

########################################
# Remove the disturbance, then ramp the mover to its new position
########################################
line_mech.disable_vibrations()

recorder = line_mech.record_applied_sources(
    sources     = ['mover'],
    max_samples = BLOCK_TURNS,
    case_scope  = 'line',
)

for position in np.linspace(MOVER_ON_M, MOVER_OFF_M, RAMP_STEPS + 1)[1:]:
    mover.value = position
    line.track(particles, num_turns = TURNS_PER_STEP)

line.track(particles, num_turns = BLOCK_TURNS - RAMP_STEPS * TURNS_PER_STEP)
history_off = recorder.snapshot()
recorder.stop()

################################################################################
# Inspect the measurements and recorded mechanics
################################################################################

########################################
# Read horizontal and vertical centroids at every BPM on every turn
########################################
fixed_y       = np.column_stack([line.get(name).mean_y for name in fixed_names])
fixed_weights = np.column_stack([line.get(name).num_particles for name in fixed_names])
bpm_y         = np.column_stack([line.get(name).mean_y for name in bpm_names])
bpm_x         = np.column_stack([line.get(name).mean_x for name in bpm_names])
weights       = np.column_stack([line.get(name).num_particles for name in bpm_names])

# Empty acquisition bins have no measured centroid.
fixed_y = np.where(fixed_weights > 0, fixed_y, np.nan)
bpm_y   = np.where(weights > 0, bpm_y, np.nan)
bpm_x   = np.where(weights > 0, bpm_x, np.nan)

########################################
# Reconstruct the recorded history without reading the current mover value
########################################
mover.value = 10e-6

mechanical_table = line_mech.get_table()
quad             = mechanical_table.rows['q1']

quad_on  = quad.get_time_series(applied_history = history_on)
quad_off = quad.get_time_series(applied_history = history_off)
bpms_on  = [mechanical_table.rows[name].get_time_series(applied_history = history_on)
            for name in bpm_names]
bpms_off = [mechanical_table.rows[name].get_time_series(applied_history = history_off)
            for name in bpm_names]

times    = np.concatenate((first_times, quad_on.time_s, quad_off.time_s))
magnet_y = np.concatenate((first_quad.dynamic_Y, quad_on.dynamic_Y, quad_off.dynamic_Y))
mover_y  = np.concatenate((np.zeros(BLOCK_TURNS),
                            history_on.values['mover'][:, 0, 1],
                            history_off.values['mover'][:, 0, 1]))
pickup_y  = np.column_stack([
    np.concatenate((first.dynamic_Y, on.dynamic_Y, off.dynamic_Y))
    for first, on, off in zip(first_bpms, bpms_on, bpms_off)
])

########################################
# Compare the three tracking stages on the same physical clock
########################################
last = np.arange(1, 4) * BLOCK_TURNS - 1

print('\nThree blocks of tracking on one physical clock\n'
      '---------------------------------------------')
print(f'Number of BPMs                      : {N_BPMS}')
print(f'Number of tracked turns             : {3 * BLOCK_TURNS}')
print(f'Initial bunch size [macroparticles] : {N_PARTICLES}')
print(f'Reference revolution period [µs]    : {period_s * 1e6:.3f}')
print(f'Toy-map amplitude damping time [ms]  : {damping_time_s * 1e3:.3f}')
print(f'Mover transition duration [ms]      : {RAMP_STEPS * TURNS_PER_STEP * period_s * 1e3:.3f}')

summary = xt.Table(data = {
    'name':             np.array(['Vibration only', 'Vibration + mover', 'Mover only']),
    'Last turn':        last,
    'Freeze time [ms]': times[last] * 1e3,
    'Mover [µm]':       mover_y[last] * 1e6,
    'Girder 1 [µm]':    pickup_y[last, 0] * 1e6,
    'q1 [µm]':          magnet_y[last] * 1e6,
    'Surviving weight': weights[last, 0],
})
summary.show(maxwidth = 'full', digits = 3, fixed = 'f')
print('Changing the live mover value to 10 µm did not change the recorded motion.')

########################################
# Compare the physical beam centroid and the moving BPM reading
########################################
valid       = (weights > 0) & (fixed_weights > 0)
expected    = fixed_y - pickup_y
residual_nm = np.max(np.abs(bpm_y[valid] - expected[valid])) * 1e9

print('\nVibration-only peak amplitude and final mover-only position [µm]')
centroid_summary = xt.Table(data = {
    'name':            np.array(bpm_names),
    'Vibration: beam': np.nanmax(np.abs(fixed_y[:BLOCK_TURNS]), axis = 0) * 1e6,
    'Vibration: BPM':  np.nanmax(np.abs(bpm_y[:BLOCK_TURNS]), axis = 0) * 1e6,
    'Final beam':      fixed_y[-1] * 1e6,
    'Final BPM':       bpm_y[-1] * 1e6,
})
centroid_summary.show(maxwidth = 'full', digits = 3, fixed = 'f')

print('\nMeasured centroid = fixed-frame centroid - BPM displacement')
print(f'Maximum discrepancy [nm]: {residual_nm:.2g}' if residual_nm >= 1e-10
      else 'Maximum discrepancy [nm]: < 1e-10')

line_mech.freeze_updates()

################################################################################
# Plotting
################################################################################

########################################
# Display the mechanical hierarchy
########################################
hierarchy_ax = line_mech.plot_hierarchy()
hierarchy_ax.set_title('Mechanical hierarchy')
hierarchy_ax.figure.tight_layout()

########################################
# Compare the mechanical motion and actual beam response
########################################
t_ms   = times * 1e3
stages = t_ms[np.array([0, BLOCK_TURNS, 2 * BLOCK_TURNS])]
titles = ('Vibration only', 'Vibration + mover', 'Mover only')

fig, axes = plt.subplots(2, 1, figsize = (10., 6.), sharex = True)

ax = axes[0]
ax.plot(t_ms, magnet_y * 1e6, color = 'tab:blue', label = 'Quadrupole 1')
ax.plot(t_ms, pickup_y[:, 0] * 1e6, '--', color = '0.4', label = 'Girder 1 / BPM 1')
ax.step(t_ms, mover_y * 1e6, where = 'post', color = 'tab:green', label = 'Applied mover')
ax.set_ylabel('Displacement [µm]')
ax.legend(loc = 'lower left', ncol = 3, fontsize = 9)

ax = axes[1]
ax.plot(t_ms, fixed_y[:, 0] * 1e9, color = 'tab:blue')
ax.set(
    title  = 'Physical beam centroid at BPM 1 (fixed reference)',
    xlabel = 'Physical time [ms]',
    ylabel = 'Beam position [nm]',
)

for ax in axes:
    for boundary in stages[1:]:
        ax.axvline(boundary, ls = ':', color = '.4', zorder = 0)
    ax.set_xlim(t_ms[0], t_ms[-1])

for start, stop, title in zip(stages, [*stages[1:], t_ms[-1]], titles):
    axes[0].text((start + stop) / 2, 1.04, title, ha = 'center',
                 transform = axes[0].get_xaxis_transform(), fontsize = 10)

fig.tight_layout()

########################################
# Compare the electrical and fixed-frame readings at every BPM
########################################
fig, axes = plt.subplots(N_BPMS, 1, figsize = (10., 7.), sharex = True, sharey = True)
axes = np.atleast_1d(axes)

for index, (ax, name) in enumerate(zip(axes, bpm_names)):
    ax.plot(
        t_ms, pickup_y[:, index] * 1e6,
        color = '0.5', ls = '--', label = 'BPM displacement',
    )
    ax.plot(
        t_ms, bpm_y[:, index] * 1e6,
        color = 'tab:orange', lw = 1.8, label = 'Moving BPM reading',
    )
    ax.plot(
        t_ms, fixed_y[:, index] * 1e6,
        color = 'tab:blue', lw = 1.2, ls = '--', label = 'Fixed-frame centroid',
    )

    for boundary in stages[1:]:
        ax.axvline(boundary, ls = ':', color = '.4', zorder = 0)

    ax.set_ylabel(f'{name} [µm]')
    ax.set_xlim(t_ms[0], t_ms[-1])

for start, stop, title in zip(stages, [*stages[1:], t_ms[-1]], titles):
    axes[0].text((start + stop) / 2, 1.04, title, ha = 'center',
                 transform = axes[0].get_xaxis_transform(), fontsize = 10)

axes[-1].set_xlabel('Physical time [ms]')
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc = 'lower center', ncol = 3, frameon = False)
fig.tight_layout(rect = (0., .06, 1., 1.))
plt.show()
