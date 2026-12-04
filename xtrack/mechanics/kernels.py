# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Context kernels of prepared mechanics, registered like MultiSetter's.

Listed among the non-tracking classes, so Xsuite can prebuild them.
"""

import xobjects as xo


class KernelsUnavailable(NotImplementedError):
    """Neither prebuilt nor compilable under the current kernel policy."""


def _kernel_descriptions():
    def arg(dtype, name):
        return xo.Arg(dtype, name=name, pointer=True)

    body = [xo.Arg(xo.Int64, name='n')]
    body += [arg(xo.Int64, n) for n in ('paths_offsets', 'paths')]
    body += [arg(xo.Float64, n) for n in ('relations', 'static_local', 'dynamic_local')]
    body += [arg(xo.Float64, 'out')]
    lower = [xo.Arg(xo.Int64, name='n'), arg(xo.Int64, 'body_indices')]
    lower += [arg(xo.Float64, n) for n in ('geometry', 'baseline')]
    lower += [arg(xo.Int64, 'offsets'), arg(xo.Float64, 'bodyout')]
    lower += [arg(xo.Int8, 'buffer'), arg(xo.Float64, 'values')]
    section_lower = [xo.Arg(xo.Int64, name='n'), arg(xo.Int64, 'body_indices')]
    section_lower += [arg(xo.Float64, name) for name in ('relations', 'bodyout')]
    section_lower += [arg(xo.Int64, 'offsets'), arg(xo.Int8, 'buffer'),
                      arg(xo.Float64, 'values')]
    relative = [xo.Arg(xo.Int64, name='n'), arg(xo.Int64, 'pairs'),
                arg(xo.Float64, 'relations'), arg(xo.Float64, 'bodyout'),
                xo.Arg(xo.Int64, name='first_output')]
    axis_lower = [xo.Arg(xo.Int64, name='n'), arg(xo.Int64, 'body_indices')]
    axis_lower += [arg(xo.Float64, n) for n in ('projection', 'baseline')]
    axis_lower += [arg(xo.Int64, 'offsets')]
    axis_lower += [arg(xo.Float64, n) for n in ('static_local', 'dynamic_local')]
    axis_lower += [arg(xo.Int8, 'buffer'), arg(xo.Float64, 'values')]
    return {
        'mechanics_body_update': xo.Kernel(args=body, n_threads='n'),
        'mechanics_lower': xo.Kernel(args=lower, n_threads='n'),
        'mechanics_lower_sections': xo.Kernel(args=section_lower, n_threads='n'),
        'mechanics_relative_bodies': xo.Kernel(args=relative, n_threads='n'),
        'mechanics_lower_solenoid_axis': xo.Kernel(args=axis_lower, n_threads='n'),
        'mechanics_guard_gather': xo.Kernel(
            args=[
                xo.Arg(xo.Int64, name='n'),
                arg(xo.Int64, 'offsets'),
                arg(xo.Int8, 'sizes'),
                arg(xo.Int8, 'buffer'),
                arg(xo.UInt64, 'out'),
            ],
            n_threads='n',
        ),
        'mechanics_publish_clock': xo.Kernel(
            args=[
                arg(xo.Int8, 'buffer'),
                arg(xo.Int64, 'offsets'),
                xo.Arg(xo.Float64, name='time_s'),
                xo.Arg(xo.Float64, name='time_s_error'),
                xo.Arg(xo.Float64, name='reference_turns'),
                xo.Arg(xo.Float64, name='t_sim'),
            ],
            n_threads=1,
        ),
        'mechanics_source_phasors': xo.Kernel(
            args=[
                xo.Arg(xo.Int64, name='n'),
                arg(xo.Float64, 'phasors'),
                xo.Arg(xo.Float64, name='time_s'),
                xo.Arg(xo.Float64, name='time_s_error'),
                arg(xo.Float64, 'phasor_values'),
            ],
            n_threads='n',
        ),
        'mechanics_sources': xo.Kernel(
            args=[
                xo.Arg(xo.Int64, name='n'),
                arg(xo.Int64, 'source_starts'),
                arg(xo.Int64, 'source_rows'),
                arg(xo.Int64, 'source_terms'),
                arg(xo.Float64, 'source_coefficients'),
                arg(xo.Float64, 'phasor_values'),
                arg(xo.Float64, 'sample_values'),
                arg(xo.Float64, 'dynamic_local'),
            ],
            n_threads='n',
        ),
    }


class MechanicsKernels(xo.HybridClass):
    _xofields = {}
    _extra_c_sources = [
        '#include "xtrack/mechanics/runtime_src/update.h"',
        '#include "xtrack/mechanics/runtime_src/geometry_guard.h"',
    ]
    _kernels = _kernel_descriptions()


def compile_kernels(context):
    """Load prebuilt kernels, or compile them where policy allows.

    Raises KernelsUnavailable when neither is possible; the auto backend then
    falls back to reference evaluation.
    """
    try:
        MechanicsKernels._XoStruct.compile_class_kernels(context, only_if_needed=True)
    except (RuntimeError, ImportError) as error:
        if not xo.context_cpu.require_prebuilt_kernel(context, classes=[MechanicsKernels]):
            raise
        raise KernelsUnavailable(
            'Mechanics kernels are not prebuilt and kernel compilation is disabled'
        ) from error
