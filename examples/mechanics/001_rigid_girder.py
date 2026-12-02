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
# Deliberate design alignment
########################################
DESIGN_X_M      = 1e-3                  # Deliberate q1 horizontal offset [m]
DESIGN_Y_M      = .1e-6                 # Deliberate q1 vertical offset [m]
DESIGN_ROLL_RAD = .1                    # Deliberate q2 roll [rad]

########################################
# Installation error and vibration
########################################
INSTALLATION_Y_M = .2e-6                 # Common static girder offset [m]
VIBRATION_PEAK_M = 50e-9                 # Common vibration amplitude [m]
VIBRATION_HZ     = 5.
INSPECT_TIME_S   = .05

################################################################################
# Setup
################################################################################

########################################
# Build the design line with deliberate offsets
########################################
env = xt.Environment()
env.new(
    'q1', xt.Quadrupole,
    length  = .2,
    k1      = .2,
    shift_x = DESIGN_X_M,
    shift_y = DESIGN_Y_M,
)
env.new('gap', xt.Drift, length = 2.)
env.new(
    'q2', xt.Quadrupole,
    length    = .2,
    k1        = -.2,
    rot_s_rad = DESIGN_ROLL_RAD,
)
line = env.new_line(name = 'line', components = ['q1', 'gap', 'q2'])

########################################
# Inspect the existing design alignment and physical magnet faces
########################################
design = line.survey(include_element_frames = True).rows['q.*']
print('Design alignment\n-----------------')
line.get_table(attr = True).rows['q.*'].cols['name shift_x shift_y rot_s_rad'].show()

########################################
# Create the mechanical model
########################################
mech      = env.mechanics
line_mech = line.mechanics
line_mech.adopt_reference()

# The default girder anchor is the centre of the attached element span.
girder = line_mech.new_girder('girder', elements = ['q1', 'q2'])

################################################################################
# Apply a static installation error
################################################################################
girder.installation.shift_y = INSTALLATION_Y_M
mech.apply()

installed = line.survey(include_element_frames = True).rows['q.*']

################################################################################
# Add vibration to the installed girder
################################################################################

########################################
# Define and bind a common vertical displacement
########################################
vertical = xt.mechanics.Harmonic(
    amplitude    = VIBRATION_PEAK_M,
    frequency_hz = VIBRATION_HZ,
)
mech.add_source(
    'vertical', vertical,
    targets   = ['girder'],
    component = 'y',
)
mech.apply(time_s = INSPECT_TIME_S)
vibrating = line.survey(include_element_frames = True).rows['q.*']

########################################
# Inspect the source and mechanical ownership tables
########################################
print('\nMotion sources\n--------------')
sources = mech.get_source_table()
sources.cols['name model target_names component role source'].show(maxwidth = 'full')

print('\nPhysical bodies\n---------------')
bodies = mech.get_table()
bodies.cols['name kind parent installation_shift_y'].show()

print('\nElement attachments\n-------------------')
attachments = line_mech.get_table()
attachments.cols['name element_type body'].show()

########################################
# Select each magnet and inspect its vibration history
########################################
times      = np.linspace(0., 2 / VIBRATION_HZ, 161)
quads      = line_mech.get_table(time_s = INSPECT_TIME_S).rows.match(element_type = 'Quadrupole')
q1_history = quads.rows['q1'].get_time_series(time_s = times)
q2_history = quads.rows['q2'].get_time_series(time_s = times)

################################################################################
# Remove vibration and then restore the original design
################################################################################

########################################
# Remove only the vibration contribution
########################################
line_mech.disable_vibrations()
no_vibration = line.survey(include_element_frames = True).rows['q.*']

########################################
# Remove the mechanics model and all installation errors
########################################
mech.clear()
cleared = line.survey(include_element_frames = True).rows['q.*']

print('\nRestored design alignment\n-------------------------')
line.get_table(attr = True).rows['q.*'].cols['name shift_x shift_y rot_s_rad'].show()

################################################################################
# Compare the physical entrance and exit positions
################################################################################
# The survey coordinates are world Y, in metres. For these straight magnets,
# the entrance and exit are displaced equally by the common vertical motion.
states = [design, installed, vibrating, no_vibration, cleared]
labels = ['Design', 'Design + installation', 'Design + installation + vibration',
          'Vibration removed', 'Mechanics cleared']
placement = xt.Table(
    data = {
        'name':          np.array(labels),
        'q1 entry [µm]': np.array([table['Y_elem_start', 'q1'] for table in states]) * 1e6,
        'q1 exit [µm]':  np.array([table['Y_elem_end', 'q1'] for table in states]) * 1e6,
        'q2 entry [µm]': np.array([table['Y_elem_start', 'q2'] for table in states]) * 1e6,
        'q2 exit [µm]':  np.array([table['Y_elem_end', 'q2'] for table in states]) * 1e6,
    },
)
print(f'\nMechanical placement, vibration pose at t = {INSPECT_TIME_S:g} s\n'
      '--------------------------------------------------------')
placement.show(maxwidth = 'full')

################################################################################
# Plot the results
################################################################################

########################################
# Plot the placement lifecycle
########################################
fig, ax = plt.subplots(figsize = (8, 4.5))
index = np.arange(len(states))
for name, offset, color in [('q1', -.18, 'tab:blue'), ('q2', .18, 'tab:orange')]:
    bars = ax.bar(
        index + offset, placement[f'{name} entry [µm]'],
        width = .32,
        label = name,
        color = color,
    )
    ax.bar_label(bars, fmt = '%.3f', padding = 3)
ax.set(
    xticks      = index,
    xticklabels = ['Design', 'Design +\ninstallation', 'Design + installation\n+ vibration',
                   'Vibration\nremoved', 'Mechanics\ncleared'],
    ylabel      = 'Vertical magnet placement [µm]',
    title       = 'Design, installation and vibration',
)
ax.margins(y = .2)
ax.legend()
fig.tight_layout()

########################################
# Plot the actual vertical positions of both vibrating magnets
########################################
fig, ax = plt.subplots(figsize = (8, 4))
ax.plot(times * 1e3, q1_history.total_Y * 1e6, color = 'tab:blue', label = 'q1')
ax.plot(times * 1e3, q2_history.total_Y * 1e6, color = 'tab:orange', ls = '--', label = 'q2')
ax.axvline(
    INSPECT_TIME_S * 1e3,
    ls    = ':',
    color = '0.4',
    label = f'Applied pose: {INSPECT_TIME_S * 1e3:g} ms',
)
ax.set(
    xlabel = 'Physical time [ms]',
    ylabel = 'Vertical magnet position [µm]',
    title  = 'Shared girder motion preserves the relative alignment',
)
ax.legend()
fig.tight_layout()
plt.show()
