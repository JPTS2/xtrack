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
# Illustrative geometry and beam clocks
########################################
QUAD_LENGTH_M     = 1.
FORWARD_LENGTH_M  = 100_000.             # Return drift sets the clock, not the geometry
BACKWARD_LENGTH_M = 180_000.
N_TURNS_FORWARD   = 24
N_TURNS_BACKWARD  = 14
TIME_ORIGIN_S     = 0.                   # Common physical time origin

########################################
# Shared horizontal vibration
########################################
AMPLITUDE_M       = 50e-9
FREQUENCY_HZ      = 500.
INSPECT_TIME_S    = .002

################################################################################
# Setup
################################################################################

########################################
# Build the two independent beamlines
########################################
env = xt.Environment()
env.new('q.forward', xt.Quadrupole, length = QUAD_LENGTH_M, k1 = 0.)
env.new('q.backward', xt.Quadrupole, length = QUAD_LENGTH_M, k1 = 0.)
env.new('return.forward', xt.Drift, length = FORWARD_LENGTH_M)
env.new('return.backward', xt.Drift, length = BACKWARD_LENGTH_M)

forward = env.new_line(
    name       = 'forward',
    components = ['q.forward', 'return.forward'],
)
backward = env.new_line(
    name       = 'backward',
    components = ['q.backward', 'return.backward'],
)
lines = {'forward': forward, 'backward': backward}
for line in lines.values():
    line.set_particle_ref('proton', p0c = 7e12)
    line.build_tracker()

########################################
# Give the reversed beam its world reference frame
########################################
backward.mechanics.set_reference_frame(
    xt.Frame.from_survey_angles(Z = QUAD_LENGTH_M, theta = np.pi),
)

########################################
# Give both tracking representations one physical support
########################################
mech   = env.mechanics
girder = forward.mechanics.new_girder('shared', elements = ['q.forward'])
backward.mechanics.attach(girder, elements = ['q.backward'])

########################################
# Inspect the two surveyed representations of the shared support
########################################
attachments = {name: line.mechanics.get_table() for name, line in lines.items()}
frames      = {name: line.mechanics.get_element_poses()[f'q.{name}']
               for name, line in lines.items()}

geometry = xt.Table(
    data = {
        'name':         np.array(list(lines)),
        'element':      np.array([attachments[name].name[0] for name in lines]),
        'body':         np.array([attachments[name].body[0] for name in lines]),
        'Z start [m]':  np.array([frames[name].XYZ[2] for name in lines]),
        'Z end [m]':    np.array([frames[name].copy().translate_s(QUAD_LENGTH_M).XYZ[2]
                                  for name in lines]),
        'Local x in X': np.array([frames[name].E_matrix[0, 0] for name in lines]),
    },
)
print('Two tracking representations of one physical support\n'
      '---------------------------------------------------')
geometry.show(maxwidth = 'full')

################################################################################
# Apply one common physical displacement to both beamlines
################################################################################

########################################
# Define the vibration once on the shared support
########################################
horizontal = xt.mechanics.Harmonic(
    amplitude    = AMPLITUDE_M,
    frequency_hz = FREQUENCY_HZ,
    phase_rad    = np.pi / 2,
)
mech.add_source(
    'horizontal', horizontal,
    targets   = [girder.name],
    component = 'x',
)

########################################
# Inspect the same physical instant on both lines
########################################
mech.apply(time_s = INSPECT_TIME_S)
local_x = np.array([env['q.forward'].shift_x, env['q.backward'].shift_x])

########################################
# Verify that opposite local signs describe the same physical magnet centre
########################################
world_centres = []
for name, line in lines.items():
    frame = line.mechanics.get_element_poses(time_s = INSPECT_TIME_S)[f'q.{name}']
    world_centres.append(frame.XYZ + frame.E_matrix @ [0., 0., QUAD_LENGTH_M / 2])

################################################################################
# Track each line with its own revolution clock
################################################################################

########################################
# Log the actual alignment at each turn freeze
########################################
histories = {}
n_turns   = {'forward': N_TURNS_FORWARD, 'backward': N_TURNS_BACKWARD}
for name, line in lines.items():
    particles = line.build_particles()
    line.mechanics.enable_vibrations(time_origin_s = TIME_ORIGIN_S)
    line.track(
        particles,
        num_turns = n_turns[name],
        log       = xt.Log(
            time_s  = lambda ll, pp: pp.time_s,
            shift_x = lambda ll, pp: float(ll[f'q.{name}'].shift_x),
        ),
    )
    line.mechanics.disable_vibrations()
    time_s = np.array(line.log_last_track['time_s']) + TIME_ORIGIN_S
    shifts = np.array(line.log_last_track['shift_x'])
    histories[name] = (time_s, shifts)

################################################################################
# Report the world-coordinate and local-coordinate comparison
################################################################################

########################################
# Compare local and world coordinates at the same physical time
########################################
print('\nShared support motion\n---------------------')
print(f'At the same physical time, {INSPECT_TIME_S*1e3:g} ms:')
comparison = xt.Table(
    data = {
        'name':         np.array(list(lines)),
        'World X [nm]': np.array(world_centres)[:, 0] * 1e9,
        'Local x [nm]': local_x * 1e9,
    },
)
comparison.show(maxwidth = 'full')

########################################
# Compare the actual tracking clocks
########################################
turn_time_ms    = np.array([np.mean(np.diff(histories[name][0])) for name in lines]) * 1e3
number_of_turns = np.array([len(histories[name][0]) for name in lines])
last_freeze_ms  = np.array([histories[name][0][-1] for name in lines]) * 1e3

clocks = xt.Table(
    data = {
        'name':             np.array(list(lines)),
        'Turn time [ms]':   turn_time_ms,
        'Number of turns':  number_of_turns,
        'Last freeze [ms]': last_freeze_ms,
    },
)
print('\nIndependent tracking clocks\n---------------------------')
clocks.show(maxwidth = 'full')

################################################################################
# Plot the common motion and independent tracking clocks
################################################################################

########################################
# Plot the shared geometry and opposite beam directions
########################################
fig, axes = plt.subplots(1, 2, figsize = (10, 4))
ax = axes[0]
ax.fill_between([0., QUAD_LENGTH_M], [-.08, -.08], [.08, .08], color = '0.75')
ax.text(QUAD_LENGTH_M / 2, -.045, 'Shared girder', ha = 'center', fontsize = 9)
for name, ordinate, station, color in [
    ('forward', .17, .25, 'tab:blue'),
    ('backward', -.17, .75, 'tab:orange'),
]:
    start = geometry['Z start [m]', name]
    end   = geometry['Z end [m]', name]
    sign  = geometry['Local x in X', name]
    ax.annotate(
        '',
        xy         = (end, ordinate),
        xytext     = (start, ordinate),
        arrowprops = dict(arrowstyle = '->', color = color, lw = 2),
    )
    ax.text(QUAD_LENGTH_M / 2, ordinate + .035, f'{name.capitalize()} +s',
            ha = 'center', color = color)
    station *= QUAD_LENGTH_M
    ax.annotate(
        '',
        xy         = (station, sign*.065),
        xytext     = (station, -sign*.065),
        arrowprops = dict(arrowstyle = '->', color = color, lw = 2),
    )
    ax.text(station+.025, 0., 'local +x', va = 'center', color = color, fontsize = 9)
ax.set(xlabel = 'World Z [m]', ylabel = 'World X [m]', title = 'Same surveyed assembly',
       xlim = (-.1, QUAD_LENGTH_M + .1), ylim = (-.3, .3))
ax.set_aspect('equal')

########################################
# Compare the recorded world motion from both beam clocks
########################################
ax = axes[1]

# Express both recorded local shifts in the common world X coordinate.
time_s = np.linspace(TIME_ORIGIN_S, max(time[-1] for time, _ in histories.values()), 400)
world  = mech.get_table().rows[girder.name].get_time_series(time_s = time_s)
ax.plot(time_s * 1e3, world.dynamic_X * 1e9, '--', color = '.5', label = 'Common motion')
for name, color in [('forward', 'tab:blue'), ('backward', 'tab:orange')]:
    time, shift = histories[name]
    world_shift = shift * lines[name].mechanics.reference_frame.E_matrix[0, 0]
    ax.step(time*1e3, world_shift*1e9, where = 'post', color = color, label = name.capitalize())
ax.set(xlabel = 'Physical time [ms]', ylabel = 'World X displacement [nm]',
       title = 'One vibration, independent turn freezes')
ax.legend(loc = 'upper center', bbox_to_anchor = (.5, -.18), ncol = 3, frameon = False)
fig.tight_layout()
plt.show()
