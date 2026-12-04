# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #

################################################################################
# Required packages
################################################################################
from pathlib import Path

import xtrack as xt

import numpy as np
from scipy.constants import c

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

################################################################################
# User parameters
################################################################################

########################################
# Nominal demonstration ring and pilot bunch
########################################
LATTICE_FILE = Path(__file__).resolve().parents[2] / 'test_data/example_lattices/demo_ring/lattice.py'
N_TURNS      = 20000
N_PARTICLES  = 8
PILOT_X_M    = 1e-6
PILOT_Y_M    = 1e-6

########################################
# Illustrative support geometry and installation tolerances
########################################
AXIS_HEIGHT_M     = .6
CONTACT_WIDTH_M   = .2
SHORT_SPACING_M   = 1.2
BEND_SPACING_M    = 3.6
INSTALLATION_SEED = 956
SUPPORT_SIGMA_M   = (2e-7, 2e-7, 0.)
MAGNET_SIGMA_M    = (5e-8, 5e-8, 0.)

########################################
# Common correlated ground motion and final-focus deformation
########################################
GROUND_SEED    = 957
GROUND_F_HZ    = np.geomspace(20., 150., 100)
GROUND_PSD     = 1e-15 * (GROUND_F_HZ / 10.)**-2
CORRELATION_M  = 15.
N_MODES        = 128
TIP_PEAK_M     = 100e-9
BENDING_HZ     = 37.
N_POSE_SAMPLES = 1001
BPM_BIN_TURNS  = 50

################################################################################
# Setup
################################################################################

########################################
# Load the shared demonstration ring and install BPM monitors
########################################
# The lattice retains reusable construction sublines sharing its elements.
# Copy the assembled line before giving the physical occurrences independent motion.
design_env = xt.load(LATTICE_FILE)
line       = design_env['demo'].copy()
env        = line.env

period_s = line.get_length() / (float(line.particle_ref.beta0[0]) * c)

bpm_names     = list(line.get_table().rows['bpm[.].*'].name)
monitor_names = [f'measure.{name}' for name in bpm_names]

line.insert([
    env.place(name, xt.BeamStatsMonitor(
        stop_at_turn = N_TURNS,
        stats        = ['mean_x', 'mean_y', 'num_particles'],
    ), at = bpm)
    for name, bpm in zip(monitor_names, bpm_names)
], with_progress = False)
line.insert(env.place('measure.ip', xt.BeamStatsMonitor(
    stop_at_turn = N_TURNS,
    stats        = ['mean_y', 'num_particles'],
), at = 'ip.1'), with_progress = False)

########################################
# Read the design geometry and adopt the alignment
########################################
table     = line.get_table()
survey    = line.survey()
mech      = env.mechanics
line_mech = line.mechanics
line_mech.adopt_reference()

times = np.linspace(0., N_TURNS * period_s, N_POSE_SAMPLES)

################################################################################
# Build the repeated arc and straight-section supports
################################################################################

########################################
# Group the focusing and defocusing magnet packages
########################################
# The two focusing half-quadrupoles at adjacent cells share one support.
short_girders = {}
bend_girders  = {}
bpm_owners    = {}

for sector in range(1, 7):
    for cell in range(1, 5):
        prefix = f'arc.s{sector}.c{cell}'
        focus  = [f'{prefix}.qf.in']
        defoc  = [f'{prefix}.qd']

        if cell > 1:
            focus.insert(0, f'arc.s{sector}.c{cell - 1}.qf.out')

        for family, package in [('sf', focus), ('sd', defoc)]:
            sextupole = f'{prefix}.{family}'
            if table['element_type', sextupole] == 'Multipole':
                package.append(sextupole)

        if cell == 3:
            focus.append(f'cor.s{sector}')
        if (sector, cell) == (2, 1):
            focus.append('oct.f')
        if (sector, cell) == (5, 1):
            defoc.append('oct.d')

        focus_name = f'girder.s{sector}.c{cell}.f'
        defoc_name = f'girder.s{sector}.c{cell}.d'
        short_girders[focus_name] = focus
        short_girders[defoc_name] = defoc

        for bend in ('b1', 'b2'):
            bend_girders[f'girder.s{sector}.c{cell}.{bend}'] = [f'{prefix}.{bend}']

        if cell == 1:
            bpm_owners[f'bpm.s{sector}.f'] = focus_name
        if cell == 2:
            bpm_owners[f'bpm.s{sector}.d'] = defoc_name

    short_girders[f'girder.s{sector}.end'] = [f'arc.s{sector}.c4.qf.out']

line_mech.new_girders({**short_girders, **bend_girders})

########################################
# Give the repeated girder classes independent copies of common layouts
########################################
for names, spacing in [(list(short_girders), SHORT_SPACING_M),
                       (list(bend_girders), BEND_SPACING_M)]:
    supports = {
        'x':             [0., 0.],
        'y':             [-AXIS_HEIGHT_M] * 2,
        's':             [-spacing / 2, spacing / 2],
        'contact_width': CONTACT_WIDTH_M,
    }
    mech.set_supports(names, supports)

########################################
# Use individual stands outside the low-beta magnet doublets
########################################
straight_quads = list(table.rows['straight[.]s.*[.]q[0-7]'].name)
final_quads    = [f'straight.s1.{side}.q{index}' for side in ('l', 'r')
                  for index in (0, 1)]
stands = {f'stand.{name}': [name] for name in straight_quads if name not in final_quads}

stands['stand.straight.s1.l.q5'].append('cor.ip.1')
stands['stand.straight.s1.r.q3'].append('cor.ip.3')

line_mech.new_bodies(stands, kind = 'stand')
mech.set_supports(list(stands), {
    'x':             [0.],
    'y':             [-AXIS_HEIGHT_M],
    's':             [0.],
    'contact_width': CONTACT_WIDTH_M,
})

################################################################################
# Build the two final-focus cantilevers
################################################################################

########################################
# Place the clamps outside the two quadrupoles nearest the IP
########################################
cantilevers     = []
mounts          = []
mode_shapes     = []
clamp_s_by_side = {}
tip_s_by_side   = {}

for side, clamp_face in [('l', 'start'), ('r', 'end')]:
    q0      = f'straight.s1.{side}.q0'
    q1      = f'straight.s1.{side}.q1'
    clamp_s = table['s', q1] + (table['length', q1] if side == 'r' else 0.)

    cantilever = line_mech.new_body(
        f'cantilever.{side}',
        kind     = 'cantilever',
        at       = f'{q1}@{clamp_face}',
        offset   = (0., -AXIS_HEIGHT_M, 0.),
        supports = {
            'x':             [-.1, .1, -.1, .1],
            'y':             [-.1, -.1, .1, .1],
            's':             [0.] * 4,
            'nx':            [0.] * 4,
            'ny':            [0.] * 4,
            'ns':            [1.] * 4,
            'contact_width': .1,
        },
    )
    cantilevers.append(cantilever.name)

    # The two cantilevers point toward the IP in opposite directions.
    tip_s  = table['s', q0] + (table['length', q0] if side == 'l' else 0.)
    length = abs(tip_s - clamp_s)
    clamp_s_by_side[side] = clamp_s
    tip_s_by_side[side]   = tip_s

    for name in (q0, q1):
        centre_s = table['s', name] + table['length', name] / 2
        station  = centre_s - clamp_s

        mount = mech.new_body(
            f'mount.{name}',
            parent = cantilever,
            kind   = 'mount',
            offset = (0., 0., station),
        )
        magnets = [name, 'cor.ip.2'] if name == 'straight.s1.l.q1' else [name]
        line_mech.new_body(
            f'magnet.{name}',
            parent   = mount,
            kind     = 'magnet',
            at       = 'parent',
            offset   = (0., AXIS_HEIGHT_M, 0.),
            elements = magnets,
        )
        mounts.append(mount.name)

        # Prescribed end-load displacement and slope, with signed local s.
        u = abs(station) / length
        mode_shapes.append([0., u**2 * (3 - u) / 2, 0.,
                            np.sign(station) * (6*u - 3*u**2) / (2*length), 0., 0.])

    bpm_owners[f'bpm.ip.{side}'] = f'magnet.{q0}'

########################################
# Locate each physical pickup and attach its measurement element
########################################
pickups = {
    f'pickup.{bpm}': {
        'parent':   bpm_owners[bpm],
        'kind':     'pickup',
        'elements': [bpm, monitor],
    }
    for bpm, monitor in zip(bpm_names, monitor_names)
}
line_mech.new_bodies(pickups)

################################################################################
# Install the machine and prescribe its motion
################################################################################

########################################
# Generate independent installation cases for the supports and final-focus magnets
########################################
root_names = list(short_girders) + list(bend_girders) + list(stands) + cantilevers

installation = mech.generate_installation_errors(
    seed                = INSTALLATION_SEED,
    bodies              = root_names,
    translation_sigma_m = SUPPORT_SIGMA_M,
)
installation.apply(mech)

magnet_errors = mech.generate_installation_errors(
    seed                = INSTALLATION_SEED + 1,
    bodies              = [f'magnet.{name}' for name in final_quads],
    translation_sigma_m = MAGNET_SIGMA_M,
)
magnet_errors.apply(mech)

########################################
# Apply one spatially correlated ground field across the ring
########################################
ground = xt.mechanics.PSD(
    frequency_hz         = GROUND_F_HZ,
    density              = GROUND_PSD,
    correlation_length_m = CORRELATION_M,
    seed                 = GROUND_SEED,
    interpolation        = 'loglog',
    method               = 'modes',
    n_modes              = N_MODES,
)
floor = xt.mechanics.VectorGroundMotion((None, ground, None))
mech.add_source('ground', floor, targets = root_names)

########################################
# Prescribe an additional flexure mode for each final-focus cantilever
########################################
shapes = np.zeros((2, len(mounts), 6))
shapes[0, :2] = np.array(mode_shapes[:2])
shapes[1, 2:] = np.array(mode_shapes[2:])

tip_motion = TIP_PEAK_M * np.sin(2 * np.pi * BENDING_HZ * times)
flexure    = xt.mechanics.ModalMotion(
    time_s       = times,
    amplitudes   = np.column_stack((tip_motion, -tip_motion)),
    mode_shapes  = shapes,
    target_names = mounts,
    mode_names   = ('left bending', 'right bending'),
)
mech.add_source('final_focus_flexure', flexure, targets = mounts)

################################################################################
# Track the beam in the moving ring
################################################################################

########################################
# Start near the frozen closed orbit at the first physical time
########################################
# Retain the demo ring's nominal fixed-energy, undamped operating model.
mech.apply(time_s = 0.)
twiss = line.twiss4d()
co    = twiss.particle_on_co

launch = line.build_particles(
    x     = co.x[0] + np.linspace(-PILOT_X_M, PILOT_X_M, N_PARTICLES),
    px    = co.px[0],
    y     = co.y[0] + np.linspace(-PILOT_Y_M, PILOT_Y_M, N_PARTICLES),
    py    = co.py[0],
    delta = co.delta[0],
)

########################################
# Track a reference bunch with the initial mechanical state held fixed
########################################
reference_particles = launch.copy()
line.track(reference_particles, num_turns = N_TURNS, time = True)
frozen_tracking_s    = line.time_last_track
reference_bpm        = np.column_stack([line.get(name).mean_y for name in monitor_names])
reference_ip         = np.array(line.get('measure.ip').mean_y)
reference_weights    = np.column_stack([line.get(name).num_particles for name in monitor_names])
reference_ip_weights = np.array(line.get('measure.ip').num_particles)

for name in monitor_names + ['measure.ip']:
    line.get(name).clear()

########################################
# Track the same initial bunch with automatic motion updates
########################################
particles = launch.copy()
line_mech.enable_vibrations()
line.track(particles, num_turns = N_TURNS, time = True)
moving_tracking_s = line.time_last_track
line_mech.freeze_updates()

bpm_y   = np.column_stack([line.get(name).mean_y for name in monitor_names])
weights = np.column_stack([line.get(name).num_particles for name in monitor_names])
ip_y    = np.array(line.get('measure.ip').mean_y)

bpm_delta  = np.where((weights > 0) & (reference_weights > 0),
                      bpm_y - reference_bpm, np.nan)
ip_delta   = np.where((line.get('measure.ip').num_particles > 0) & (reference_ip_weights > 0),
                      ip_y - reference_ip, np.nan)

################################################################################
# Inspect the completed machine model and measurements
################################################################################

########################################
# Mechanical inventory and tracking result
########################################
attachments       = line_mech.get_table()
magnetic_elements = table.rows.match(element_type = 'Quadrupole|Bend|Multipole')
magnetic_attached = np.count_nonzero(np.isin(magnetic_elements.name, attachments.name))

print('Machine inventory\n-----------------')
inventory = xt.Table(data = {
    'name':  np.array([
        'Magnetic tracking elements',
        'Arc magnet girders',
        'Dipole girders',
        'Individual stands',
        'Final-focus cantilevers',
        'Independently mounted final-focus quadrupoles',
        'BPMs',
    ]),
    'Count': np.array([
        len(magnetic_elements), len(short_girders), len(bend_girders),
        len(stands), len(cantilevers), len(final_quads), len(bpm_names),
    ]),
})
inventory.show(maxwidth = 'full')
print('Arc and other straight magnets are attached directly to their supports.')

print('\nTracking with mechanics\n-----------------------')
print(f'Circumference [m]          : {line.get_length():.1f}')
print(f'Attached magnetic elements : {magnetic_attached} / {len(magnetic_elements)}')
print(f'Attached elements          : {len(attachments)}')
print(f'Number of BPMs             : {len(bpm_names)}')
print(f'Number of tracked turns    : {N_TURNS}')
print(f'Physical tracking time [s] : {N_TURNS * period_s:.6f}')
print(f'Frozen-reference survival  : {np.count_nonzero(reference_particles.state > 0)} / {N_PARTICLES}')
print(f'Moving-machine survival    : {np.count_nonzero(particles.state > 0)} / {N_PARTICLES}')
print(f'Frozen CPU tracking [s]    : {frozen_tracking_s:.2f}')
print(f'Moving CPU tracking [s]    : {moving_tracking_s:.2f}')

bpm_summary = xt.Table(data = {
    'name':                np.array(bpm_names),
    's [m]':               table.rows[bpm_names].s,
    'RMS difference [µm]': np.sqrt(np.nanmean(bpm_delta**2, axis = 0)) * 1e6,
    'Final weight':        weights[-1],
})
print('\nVertical BPM measurements relative to the frozen reference')
bpm_summary.show(maxwidth = 'full', digits = 3, fixed = 'f')
print(f'IP centroid RMS difference [nm]: {np.sqrt(np.nanmean(ip_delta**2)) * 1e9:.3f}')

########################################
# Average measurements over short bins for display only
########################################
# Keep turn-by-turn measurements for the RMS calculation above.
bin_starts = np.arange(0, N_TURNS, BPM_BIN_TURNS)
bin_sizes  = np.diff(np.append(bin_starts, N_TURNS))
bin_time   = (bin_starts + (bin_sizes - 1) / 2) * period_s
bpm_plot   = np.add.reduceat(bpm_delta, bin_starts, axis = 0) / bin_sizes[:, None]
ip_plot    = np.add.reduceat(ip_delta, bin_starts) / bin_sizes

########################################
# Inspect the mechanical positions and the final-focus magnet histories
########################################
pose_table = mech.get_table(time_s = 0.)
root_poses = pose_table.rows[root_names]
ff_history = [pose_table.rows[f'magnet.{name}'].get_time_series(time_s = times)
              for name in final_quads]
ip_s       = table['s', 'ip.1']
ff_starts  = table.rows[final_quads].s - ip_s
ff_lengths = table.rows[final_quads].length

################################################################################
# Plotting
################################################################################

########################################
# Locate the support families and inspect the final-focus assembly
########################################
fig, (ax, ir_ax) = plt.subplots(1, 2, figsize = (12., 6.2),
                               gridspec_kw = {'width_ratios': [1.05, 1.]})
ax.plot(survey.Z, survey.X, color = '.7', lw = 1.5, label = 'Reference path')

for names, label, colour in [
    (list(short_girders), 'Arc magnet girders', 'tab:blue'),
    (list(bend_girders), 'Dipole girders', 'tab:green'),
    (list(stands), 'Individual stands', '.5'),
]:
    roots = root_poses.rows[names]
    ax.scatter(roots.nominal_Z, roots.nominal_X, s = 20, color = colour, label = label)

ip = survey.rows['ip.1']
ax.scatter(ip.Z, ip.X, marker = '*', s = 120, color = 'tab:red', label = 'IP', zorder = 4)

# The two clamps are too close to distinguish on the full-ring scale.
roots = root_poses.rows[cantilevers]
ax.scatter(roots.nominal_Z, roots.nominal_X, s = 280, facecolors = 'none',
           edgecolors = 'tab:orange', linewidths = 1.5, zorder = 5,
           label      = 'Final-focus cantilevers')
ax.set(xlabel = 'Z [m]', ylabel = 'X [m]', title = 'Support families around the ring')
ax.set_aspect('equal')
ax.legend(loc = 'center', fontsize = 9, frameon = False)

# The magnet envelopes are schematic; longitudinal placement and mount height are real.
ir_ax.axhline(0., color = '.65', ls = ':')
for side, colour in [('l', 'tab:blue'), ('r', 'tab:orange')]:
    clamp = clamp_s_by_side[side] - ip_s
    tip   = tip_s_by_side[side] - ip_s
    ir_ax.add_patch(Rectangle(
        (min(clamp, tip), -AXIS_HEIGHT_M - .08),
        abs(tip - clamp), .16,
        facecolor = colour, edgecolor = '.3',
    ))
    ir_ax.add_patch(Rectangle(
        (clamp - .05, -AXIS_HEIGHT_M - .16),
        .10, .32, facecolor = '.55', edgecolor = '.3', hatch = '///',
    ))
    ir_ax.text(clamp, -AXIS_HEIGHT_M - .25, 'Clamp', ha = 'center', fontsize = 9)

for name, start, length in zip(final_quads, ff_starts, ff_lengths):
    centre = start + length / 2
    colour = 'tab:blue' if '.l.' in name else 'tab:orange'
    ir_ax.plot([centre, centre], [-AXIS_HEIGHT_M + .08, -.2], color = '.35', lw = 2)
    ir_ax.add_patch(Rectangle((start, -.2), length, .4,
                              facecolor = colour, edgecolor = '.3'))
    ir_ax.text(centre, .29, name.replace('straight.s1.', ''), ha = 'center')

ir_ax.axvline(0., color = 'tab:red', ls = '--', label = 'IP')
ir_ax.set(xlabel = 'Distance from IP [m]', ylabel = 'Vertical position [m]',
          title = 'Final-focus supports (schematic envelopes)',
          xlim  = (min(clamp_s_by_side.values()) - ip_s - .5,
                  max(clamp_s_by_side.values()) - ip_s + .5),
          ylim = (-1., .5))
ir_ax.set_aspect('equal')
fig.tight_layout()

########################################
# Compare final-focus motion and measured beam displacement
########################################
fig, axes = plt.subplots(3, 1, figsize = (10., 7.6), sharex = True)
for name, history in zip(final_quads, ff_history):
    colour = 'tab:blue' if '.l.' in name else 'tab:orange'
    style  = '-' if name.endswith('q0') else '--'
    axes[0].plot(times, (history.dynamic_Y - history.dynamic_Y[0]) * 1e9,
                 color = colour, ls = style, label = name.replace('straight.s1.', ''))
axes[0].set(ylabel = 'Magnet motion [nm]', title = 'Final-focus magnet motion relative to initial state')
axes[0].legend(ncol = 4, frameon = False)

for name, colour in [('bpm.ip.l', 'tab:blue'), ('bpm.ip.r', 'tab:orange')]:
    index = bpm_names.index(name)
    axes[1].plot(bin_time, bpm_plot[:, index] * 1e6, color = colour, label = name)
axes[1].set(ylabel = 'BPM difference [µm]', title = 'Measured centroid difference at the two IP BPMs (bin averages)')
axes[1].legend(ncol = 2, frameon = False)

axes[2].plot(bin_time, ip_plot * 1e9, color = 'black', lw = 1.2)
axes[2].set(xlabel = 'Physical time [s]', ylabel = 'IP difference [nm]',
            title = 'Beam centroid difference at the IP (fixed observer, bin averages)')
for ax in axes:
    ax.grid(alpha = .15)
fig.tight_layout()

########################################
# Compare the focusing and defocusing BPMs in each arc
########################################
fig, axes = plt.subplots(3, 2, figsize = (11., 8.),
                         sharex = True, sharey = True, layout = 'constrained')

for sector, ax in enumerate(axes.flat, start = 1):
    for family, label, colour in [('f', 'Focusing BPM', 'tab:blue'),
                                  ('d', 'Defocusing BPM', 'tab:orange')]:
        name  = f'bpm.s{sector}.{family}'
        index = bpm_names.index(name)
        ax.plot(bin_time, bpm_plot[:, index] * 1e6, color = colour, label = label)

    ax.set(title = f'Arc {sector}')
    ax.axhline(0., color = '.5', lw = .7)
    ax.grid(alpha = .15)
    ax.label_outer()

axes[0, 0].legend(loc = 'upper right', frameon = False, fontsize = 9)
fig.supxlabel('Physical time [s]')
fig.supylabel('Vertical BPM difference [µm]')
fig.suptitle(f'Arc BPM readings relative to the frozen machine — {BPM_BIN_TURNS}-turn averages')
plt.show()
