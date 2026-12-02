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
FORWARD_LENGTH_M  = 100_000.
BACKWARD_LENGTH_M = 180_000.
AMPLITUDE_M       = 50e-9
FREQUENCY_HZ      = 500.
N_TURNS           = 20
INSPECT_TIME_S    = .002
TIME_ORIGIN_S     = 0.                   # Common physical origin, not a common turn counter

################################################################################
# Build two independent line occurrences in the same physical space
################################################################################
env = xt.Environment()
lines = {}
for name, length in [('forward', FORWARD_LENGTH_M), ('backward', BACKWARD_LENGTH_M)]:
    env.new(f'q.{name}', xt.Quadrupole, length = 1., k1 = 0.)
    env.new(f'return.{name}', xt.Drift, length = length)
    lines[name] = env.new_line(name = name, components = [f'q.{name}', f'return.{name}'])
    lines[name].set_particle_ref('proton', p0c = 7e12)
    lines[name].build_tracker()
forward  = lines['forward']
backward = lines['backward']

########################################
# Give the reversed beam its world reference frame
########################################
backward.mechanics.set_reference_frame(xt.Frame.from_survey_angles(Z = 1., theta = np.pi))
mech = env.mechanics
girder = forward.mechanics.new_girder('shared', elements = ['q.forward'])
backward.mechanics.attach(girder, elements = ['q.backward'])

################################################################################
# Apply one common physical displacement to both beamlines
################################################################################
mech.add_source('horizontal', xt.mechanics.PlaneWave(
    amplitude    = AMPLITUDE_M,
    frequency_hz = FREQUENCY_HZ,
    phase_rad    = np.pi / 2,
    speed_m_s    = 2e4,
    direction    = (0., 0., 1.),
    polarization = (1., 0., 0.),
), targets = girder.name)
mech.apply(time_s = INSPECT_TIME_S)
local_x = np.array([env['q.forward'].shift_x, env['q.backward'].shift_x])

########################################
# Verify that opposite local signs describe the same physical magnet centre
########################################
world_centres = []
for name, line in lines.items():
    frame = line.mechanics.get_element_poses(time_s = INSPECT_TIME_S)[f'q.{name}']
    world_centres.append(frame.XYZ + frame.E_matrix @ [0., 0., .5])

################################################################################
# Track each line with its own revolution clock
################################################################################
histories = {}
for name, line in lines.items():
    particles = line.build_particles()
    times, shifts = [], []
    line.mechanics.enable_vibrations(time_origin_s = TIME_ORIGIN_S)
    line.track(particles, num_turns = N_TURNS, log = xt.Log(
        time_s = lambda ll, pp: times.append(pp.time_s) or pp.time_s,
        shift_x = lambda ll, pp: shifts.append(float(ll[f'q.{name}'].shift_x)) or shifts[-1],
    ))
    line.mechanics.disable_vibrations()
    histories[name] = (np.array(times) + TIME_ORIGIN_S, np.array(shifts))

################################################################################
# Report the world-coordinate and local-coordinate comparison
################################################################################
print('One physical girder, opposite beam directions\n---------------------------------------------')
print(f'At the same physical time, {INSPECT_TIME_S*1e3:g} ms:')
print(f'{"Beam":<12} {"World centre X [nm]":>22} {"Local shift x [nm]":>22} {"Turn interval [ms]":>22}')
for index, name in enumerate(lines):
    print(f'{name:<12} {world_centres[index][0]*1e9:+22.3f} {local_x[index]*1e9:+22.3f}'
          f' {np.mean(np.diff(histories[name][0]))*1e3:22.6f}')
print('Different signs and sampling times do not mean different physical supports.')

########################################
# Plot the shared geometry and the independent passage times
########################################
fig, axes = plt.subplots(1, 2, figsize = (10, 4))
ax = axes[0]
ax.fill_between([0., 1.], [-.08, -.08], [.08, .08], color = '0.75')
for ordinate, start, end, label, color in [(.17, 0., 1., 'Forward +s', 'tab:blue'),
                                           (-.17, 1., 0., 'Backward +s', 'tab:orange')]:
    ax.annotate('', xy = (end, ordinate), xytext = (start, ordinate),
                arrowprops = dict(arrowstyle = '->', color = color, lw = 2))
    ax.text(.5, ordinate + .035, label, ha = 'center', color = color)
for station, sign, color in [(.25, 1., 'tab:blue'), (.75, -1., 'tab:orange')]:
    ax.annotate('', xy = (station, sign*.065), xytext = (station, -sign*.065),
                arrowprops = dict(arrowstyle = '->', color = color, lw = 2))
    ax.text(station+.025, 0., 'local +x', va = 'center', color = color, fontsize = 9)
ax.set(xlabel = 'World Z [m]', ylabel = 'World X [m]', title = 'Same surveyed assembly',
       xlim = (-.1,1.1), ylim = (-.3,.3))
ax.set_aspect('equal')
ax = axes[1]
for name, color in [('forward', 'tab:blue'), ('backward', 'tab:orange')]:
    time, shift = histories[name]
    ax.step(time*1e3, shift*1e9, where = 'post', color = color, label = name.capitalize())
ax.set(xlabel = 'Physical time [ms]', ylabel = 'Local alignment x [nm]',
       title = 'Independent turn-held motion')
ax.legend()
fig.tight_layout()
plt.show()
