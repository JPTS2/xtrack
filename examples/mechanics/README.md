<!--
This file is part of the Xtrack Package.
Copyright (c) CERN, 2026.
-->

# Experimental mechanics

Define physical supports, installation errors and prescribed motion in an
Xtrack environment. Each beamline attaches its own elements to that common
mechanical model. Read the examples in order; every script runs independently
and leaves the Xsuite objects available for inspection after `%run`.

| Example | Lesson |
| --- | --- |
| [001_rigid_girder.py](001_rigid_girder.py) | Adopt the original alignment, share a girder, apply installation and vibration, inspect tables, and restore the design |
| [002_installation_errors.py](002_installation_errors.py) | Convert supplied world survey poses and generate independent girder/magnet installation cases; retain the adopted design |
| [003_rigid_transforms.py](003_rigid_transforms.py) | Specify physical mounts, all six rigid coordinates, and rotations about the support base, magnet mount and magnetic axis |
| [004_shared_supports.py](004_shared_supports.py) | Use one support in opposite beam directions with independent revolution clocks |
| [005_motion_sources.py](005_motion_sources.py) | Define time series, deterministic spectra and scalar/joint PSDs; compare a travelling plane wave, regional excess and point excitation |
| [006_support_geometry.py](006_support_geometry.py) | Compare the rigid response of stands, pillars and tables to a ground field using their contact geometry |
| [007_mechanical_responses.py](007_mechanical_responses.py) | Apply loaded transfer functions to an effective floor input, and bind differential magnet and pickup motion |
| [008_cantilever_motion.py](008_cantilever_motion.py) | Prescribe bending and torsion of a cantilever carrying two rigid magnets |
| [009_field_assemblies.py](009_field_assemblies.py) | Move a complete SplineBoris wiggler with a rigid tracking section and an independent VariableSolenoid axis through x0/y0 |
| [010_moving_apertures.py](010_moving_apertures.py) | Compare fixed, girder-owned and magnet-owned installed chambers at a frozen time |
| [011_tracking_with_mechanics.py](011_tracking_with_mechanics.py) | Track with vibration, measure fixed and moving centroids, operate a live mover, remove vibration and replay the applied motion on one physical clock |
| [012_demo_ring.py](012_demo_ring.py) | Assemble the shared demonstration ring with repeated girders, final-focus cantilevers, installation errors, correlated ground motion and turn-by-turn BPM tracking |

Run from the Xtrack checkout in an Xsuite Python environment:

```bash
PYTHONPATH=. python examples/mechanics/001_rigid_girder.py
```

Edit the **User parameters** in each script. Matplotlib displays the figures;
no generated output is written to the example folder. Display gains affect
only the diagrams. First use may compile kernels in a source installation.

## Mechanical and tracking conventions

- `env.mechanics` owns the physical bodies and sources; `line.mechanics`
  declares element attachments and line survey placement in that world.
- The design alignment, installation case and dynamic offsets are separate.
  `adopt_reference()` retains existing numeric alignment; `apply(time_s=...)`
  applies a frozen pose. `clear()` restores the adopted design and removes
  the model. `reset_installation_errors(bodies=...)` zeros just the selected
  installation offsets, retaining topology and sources.
- Each body has a nominal datum frame: its rotation origin and the axes of
  its local coordinates. It is a reference frame, not a centre of mass.
  `at` locates the datum and `offset` (an `(x, y, s)` translation [m] or a
  `Frame`) refines it in the frame `at` resolved to. Without `at`, a body
  with `elements` uses the reference-path frame at the middle (in s) of its
  attached span, and a body with only a `parent` uses the parent's datum.
  `at='element@start|centre|end'` and `at=s` use the reference path,
  `at='parent'` the parent's datum, and `at=Frame` a world placement. Every
  centre lies on the reference path, including on curved elements. On a
  closed ring, the attached span wraps across the origin if necessary;
  ambiguous spans require an explicit `at`. Once a line has placed or
  attached anything, cycling a closed ring can preserve world frames while
  moving the turn boundary. As for aperture placements, `name::k` means the
  k-th occurrence in the current order: a cycle that renumbers a repeated
  element inside a rigid section is rejected; clear and rebuild the section.
  Other sequence or geometry changes require reconstruction. As for
  aperture pipes, `at` never attaches anything. Only an explicit `elements`
  list or `line.mechanics.attach()` / `attach_bodies()` binds tracking maps.
  World and parent placements can be constructed in bulk before a line even
  exists. `new_girders()` / `new_bodies()` accept native definition tables
  with a `name` column and construction options; scalar `offset_x/y/s`
  columns [m] and `X/Y/Z` (with optional `theta/phi/psi`) world columns
  can replace the vector and frame forms.
  Element and body namespaces are separate: names may match, but attachment
  always requires an explicit mapping, `elements`, or a table with element
  `name` and `body` columns. Keep engineering
  catalogue dimensions separate from required kinematic inputs.
- Each body only describes how it rests on the body below it: its `parent`
  (the ground, for a root; `ground` is reserved as a body name) and its own
  `supports`. Supports are a dict or Table of equal-length columns `x, y, s`
  (body frame) or `X, Y, Z` (survey frame) [m], with optional unit normals of
  the supporting surface `nx, ny, ns` / `NX, NY, NZ` (default body-local +y,
  a floor). Each support also
  needs a `contact_width` [m], one value or a column: the size of its floor
  contact, sampled at its centre and +-width/2 along two tangents.
  `set_supports()` changes them. Nothing is assigned upward; `get_connection_table(body=...)`
  derives both directions: the body's own supports and those of every body
  resting on it. Repeated support rows retain the body name and use native
  table occurrence selectors, such as `girder::1`. Supply an optional
  `name` column to name contacts independently.
- A world ground field is a source like any other. Bound to root bodies,
  it is sampled across the floor contact of each support, and the body
  takes the least-squares rigid motion of those contacts, linear in the
  displacement. One support suffices: it tilts with its contact. A body
  driven by a world field must declare supports. For smooth fields the
  contact width is only a difference step; for fields with `exp(-d/L)`
  coherence it is physical: the RMS tilt scales as `contact_width**-0.5`
  only once `n_modes` resolves wavelengths near it, so check convergence in
  `n_modes`. Independent displacement
  samples do not define a physical floor tilt; use scalar body-coordinate
  noise for independent body motion. Finite analytic sources (including
  PSDs with `method='modes'`) reduce to per-coordinate harmonics in the
  tracking context. Correlated FFT fields use a dense spatial covariance;
  finite modes avoid that quadratic receiver-space cost. A scalar field such
  as a PSD becomes a floor field as a component of `VectorGroundMotion`; bound with
  `component=...` instead, a scalar source prescribes that body coordinate
  directly and samples no supports. The scalar component defaults to `y`;
  omit `component` for world fields or six-coordinate sources.
  `compute_support_motion()` returns the
  same motion with the fit residual, without binding anything. `mech.disable(source=...)` and
  `mech.enable(source=...)` select like `Optimize.disable/enable`: full-match
  regular expressions (escape literal dots with `re.escape`), a list of them,
  `True` for all or `False` for none. Selection is not a model change:
  computed time series include disabled sources and remain valid.
- `RayleighWaveField(frequency_hz, density, seed, speed_m_s, ellipticity=0.)`
  is a continuous world field with isotropic horizontal propagation,
  one-sided vertical displacement PSD [m²/Hz], phase speed [m/s], and signed
  radial/vertical amplitude ratio (positive retrograde, negative prograde).
  Speed and ellipticity may be scalars or tables on the PSD frequency knots.
  Its vertical coherency is `J0(2*pi*f*r/speed_m_s)` at horizontal separation
  r; total horizontal PSD is ellipticity squared times the vertical PSD.
  For a final-focus cantilever, sample the shared field with
  `compute_support_motion()`, filter the rigid record with
  `.through(BaseExcitedOscillator(...))` or a bending-mode matrix
  `TabulatedResponse`, and bind the resulting record instead of the raw field.
  Use an odd-length uniform grid for the offline FFT response to avoid an
  unrepresentable complex Nyquist response. The FFT assumes period N*dt;
  the resulting RigidMotion has finite replay bounds, so repeated long
  tracking requires explicitly tiling the record (and repeats every N*dt).
  Add independent local scalar PSD
  bindings (different seeds) on the corresponding bodies to dilute coherency.
  Translations add and finite rotations compose in source order. The oscillator
  is an effective transfer, not a structural cantilever calculation.
- `CrossSpectralDensity(frequency_hz, density, coherency, seed)` prescribes
  a joint continuous spectrum of a scalar body coordinate in binding-target
  order. It is not a spatial field. Supply auto-PSDs (frequencies, bodies)
  and a Hermitian positive semidefinite unit-diagonal coherency matrix
  (frequencies, bodies, bodies). For two bodies a coherency vector specifies
  the off-diagonal; a density vector shares one auto-PSD across all bodies.
  For magnitude-squared coherence K, supply sqrt(K)*exp(i*phase), with phase
  measured or explicitly assumed. Linear complex interpolation can dilute
  coherency magnitude when phase changes between frequency knots.
- `ATLGroundMotion(coefficient_m_s, s_m, circumference_m, time_ref_s,
  duration_s, min_period_s, min_wavelength_m, seed, n_modes)` is a scalar
  closed-path displacement field (ATL A [m/s]), with explicit s coordinates
  in binding order, zero ring mean and zero motion at the reference time.
  The ideal differential variance is A*T*L*(1-L/C), with finite-band
  restrictions. Choose min_period_s above the longest separately modelled
  vibration period (e.g. 100 s), to avoid double counting. Each exact sample
  costs O(n_modes × receivers). Default cadence='shot': apply once at shot
  time and freeze updates. For simultaneous turn-resolved vibrations use
  an ATL-only computed record at shot times with interpolation='previous'
  (include the last validity endpoint), leaving other sources unrecorded.
  cadence='turn' explicitly opts into costly exact turn updates. Evaluation
  and replay are bounded by [time_ref_s, time_ref_s+duration_s].
- Secular displacement rates need no new source: use a two-point linear
  `TimeSeries([t_ref, t_ref+duration], [initial, initial+duration*rate])`,
  with scalar or per-body columns in binding order, displacement in metres
  and rate in m/s. The source rejects extrapolation; compiled tracking
  currently evaluates this record on the host at each freeze. Long-term
  disturbances are open loop, and realistic multi-day simulations require
  orbit/alignment correction.
- Body-local coordinates are `(x, y, s, pitch, yaw, roll)` in metres and
  survey radians, with rotation `Ry(yaw) Rx(-pitch) Rz(roll)`. A child always
  inherits its parent's motion. A source on a mounted child supplies relative
  motion at that port, not a second absolute pose.
- `installation_errors_from_survey()` converts a table of named body poses
  in the common Xtrack survey frame (`X/Y/Z` in m, optional measured
  `phi/theta/psi` in rad) into relative static offsets. By default measurements
  refer to the body anchor; `survey_at` accepts attached-element anchor
  shortcuts, arbitrary body-local frames or a mapping by body name.
  Unregistered fiducials need a rigid placement fit first. Never supply
  nominal angles as measured angles.
- A case replaces all six coordinates on its named bodies, preserving the
  other bodies. `get_installation_errors()` snapshots the current local static
  case; `patched()` replaces named coordinates and `corrected()` adds
  small local alignment corrections. Both produce new immutable cases.
  Reapply a saved case to reload its values; no hidden history is retained.
- Tables inspect requested poses without changing tracking. Select a row and
  call `get_time_series(time_s=...)` for its history; `get_applied_table()`
  inspects the pose currently installed on the line.
- `enable_vibrations()` enables automatic turn-held updates using physical
  particle time. `disable_vibrations()` removes disturbance motion while
  retaining installation and controls. `freeze_updates()` holds the current
  applied fields. Freeze to a fixed time before Twiss.
- Computed records are bounded. Built-in continuous sources evaluate at the
  requested time; measured inputs retain their interpolation, and FFT spectra
  retain their prepared realization. Finite records do not extrapolate.
- `TimeSeries`, `Spectrum` and `PSD` are the primitive motion inputs.
  `Harmonic`, `PlaneWave` and `PointSource` are convenience helpers. PSD density
  can be scalar or a joint 6×6 matrix at each frequency in the canonical rigid
  coordinate order. Use explicit linear or log-log density interpolation;
  spatial correlation, regional amplitude, and propagation delay are separate.
  `replace_source()` and `remove_source()` require automatic updates to be
  frozen first; they invalidate prepared records and leave the installed pose
  held until it is explicitly applied again or restored.
- The supplied response and modal examples are kinematic or conditional linear
  models, not a structural stiffness/eigenmode solver. Specify port frames,
  reaction-loading assumptions and units when supplying external responses.
- `line.mechanics.get_hierarchy_table()` lists physical bodies and attached
  tracking elements, field-axis bindings and pipes in depth-first order.
  `line.mechanics.plot_hierarchy(body=...)` draws a selected subtree (omit
  the body to draw the whole line). These are read-only inspections.
- `LiveValue(value, unit=...)` supplies a held scalar applied position or angle.
  Bind it with `live=True` and change `value` between tracking calls. Its
  current value can be serialized, but replay requires recorded applied inputs.
- `BeamStatsMonitor` acquires weighted statistics. A moving pickup measures in
  its own electrical frame. Mask empty acquisition bins using the recorded weight.

## Current boundaries

The numeric alignment backend supports independent, unsliced alignment-capable
occurrences and rejects conflicting alignment expressions, aliases and stale
reference geometry. Use `rigid_section=(first, last)` for a complete contiguous
tracking interval, with inclusive occurrence names (lesson 009). This inserts
native Translation and Rotation elements at its endpoints. They remain visible
in the line table: disabling vibrations retains installation and controls,
`mech.restore()` makes the maps identity, and `mech.clear()` removes them.
Changing topology requires rebuilding the tracker, but pose updates do not.

Section interfaces must be field-free (consistent with the native ray maps);
a VariableSolenoid profile cannot be cut at a nonzero end field. The user is
responsible for this condition for general field maps. A section may span the
turn boundary of a closed ring if it can return to the external chart there.
Sections cannot overlap. Ordinary alignment-capable elements within a section
may be attached separately after the section is defined; their alignment is
then relative to that chart. The existing `new_solenoid_axis` API provides the
parallel transverse `VariableSolenoid` special case outside rigid sections.
Independently moving contributions already summed in a field map cannot be
inferred from that map.

Use `line.survey(include_mechanics=True, include_element_frames=True)` to
inspect the applied chart, including owner and nominal reference columns.
The survey does not advance or evaluate the mechanics clock. Use
`line.mechanics.get_table(time_s=...)` for read-only requested world poses.

Installed pipe ownership supports frozen geometry and generated tracking cuts,
not automatic moving-pipe loss checks. Frozen rigid-section backtracking is
tested for field-free section interfaces; general section-aware loss refinement
and backtracking through arbitrary installed aperture geometry are not yet qualified.
Packed bunch phases, long-duration streaming and actual GPU acceptance remain
separate work. CPU and OpenMP numerical tests do not establish GPU throughput.

Whole-environment serialization preserves supported serializable definitions,
not automatic enable flags, prepared records or live providers. As for the
aperture data, a deep `line.copy()` or `line.to_dict()` carries the whole
mechanics model into the copy's own environment; `env.copy()` keeps bodies
shared between lines. Use independent copies for independent scenarios.
