# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Experimental rigid-body mechanics owned by an Xtrack Environment."""

from .sources import (
    TimeSeries,
    Spectrum,
    PSD,
    CrossSpectralDensity,
    ATLGroundMotion,

    Harmonic,
    LiveValue,
    PlaneWave,
    PointSource,
    VectorGroundMotion,
    RayleighWaveField,
)
from .motion import RigidMotion, ModalMotion, FieldMotion, sample_field
from .responses import (
    BaseExcitedOscillator,
    LoadedTwoMass,
    TabulatedResponse,
    CausalResponse,
)
from .installation import RigidOffset, InstallationErrors
from .observation import project_to_bpm, BpmReading
from .model import MechanicsManager, LineMechanics, MechanicalTimeSeries, FrozenMechanicalState
from .tables import MechanicsTable, MotionHistoryTable
from .applied_history import AppliedSourceRecorder, AppliedSourceHistory
