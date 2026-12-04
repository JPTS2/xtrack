// copyright ############################### //
// This file is part of the Xtrack Package.  //
// Copyright (c) CERN, 2026.                 //
// ######################################### //
#ifndef XTRACK_MECHANICS_UPDATE_H
#define XTRACK_MECHANICS_UPDATE_H

#include "xobjects/headers/common.h"
#ifdef XO_CONTEXT_CPU
    #include <math.h>
    #include <stdint.h>
#endif
#ifdef XO_CONTEXT_CL
    #pragma OPENCL EXTENSION cl_khr_fp64 : enable
#endif

/* Publish the shared reference clock at a kernel boundary. No particle thread
 * writes shared clock fields while another particle may still read them. */
/*gpukern*/ void mechanics_publish_clock(
        /*gpuglmem*/ int8_t* buffer,
        /*gpuglmem*/ const int64_t* offsets,
        const double time_s, const double time_s_error,
        const double reference_turns, const double t_sim) {
    VECTORIZE_OVER(thread, 1)
        *((/*gpuglmem*/ double*)(buffer+offsets[0])) = time_s;
        *((/*gpuglmem*/ double*)(buffer+offsets[1])) = reference_turns;
        *((/*gpuglmem*/ double*)(buffer+offsets[2])) = t_sim;
        // The native compensated clock owns the residual when available.
        if (offsets[3] >= 0)
            *((/*gpuglmem*/ double*)(buffer+offsets[3])) = time_s_error;
    END_VECTORIZE
}

/* A local affine deformation is stored as [d(3), E(9)], E = R - I.
 * Composition uses E_left + E_right + E_left E_right, avoiding the
 * subtraction of nearly equal world matrices for nanometre motion.
 */
GPUFUN void mechanics_compose(const double left[12], const double right[12],
                             double out[12]) {
    double result[12];
    for (int i = 0; i < 3; i++) {
        result[i] = left[i] + right[i];
        for (int j = 0; j < 3; j++)
            result[i] += left[3 + 3*i + j] * right[j];
        for (int j = 0; j < 3; j++) {
            double value = left[3 + 3*i + j] + right[3 + 3*i + j];
            for (int k = 0; k < 3; k++)
                value += left[3 + 3*i + k] * right[3 + 3*k + j];
            result[3 + 3*i + j] = value;
        }
    }
    for (int i = 0; i < 12; i++) out[i] = result[i];
}

/* relation = [C(9), r(3)], C=Rp^T Rc, r=Rp^T(pc-pp). */
GPUFUN void mechanics_inherit(const double parent[12], const double relation[12],
                             double out[12]) {
    double intermediate[9], translated[3];
    for (int i = 0; i < 3; i++) {
        translated[i] = parent[i];
        for (int k = 0; k < 3; k++)
            translated[i] += parent[3 + 3*i + k] * relation[9+k];
        for (int j = 0; j < 3; j++) {
            double value = 0.;
            for (int k = 0; k < 3; k++)
                value += parent[3 + 3*i + k] * relation[3*k+j];
            intermediate[3*i+j] = value;
        }
    }
    for (int i = 0; i < 3; i++) {
        out[i] = 0.;
        for (int k = 0; k < 3; k++) out[i] += relation[3*k+i] * translated[k];
        for (int j = 0; j < 3; j++) {
            double value = 0.;
            for (int k = 0; k < 3; k++)
                value += relation[3*k+i] * intermediate[3*k+j];
            out[3 + 3*i+j] = value;
        }
    }
}

GPUFUN void mechanics_rotation_product(const double left[9], const double right[9],
                                      double out[9]) {
    double result[9];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double value = left[3*i+j] + right[3*i+j];
            for (int k = 0; k < 3; k++) value += left[3*i+k] * right[3*k+j];
            result[3*i+j] = value;
        }
    }
    for (int i = 0; i < 9; i++) out[i] = result[i];
}

GPUFUN void mechanics_rotation_increment(const double phi, const double theta,
                                        const double psi, double out[9]) {
    double pitch[9] = {0.}, yaw[9] = {0.}, roll[9] = {0.}, intermediate[9];
    double half_sine = sin(phi/2.);
    pitch[4] = pitch[8] = -2.*half_sine*half_sine;
    pitch[5] = sin(phi);
    pitch[7] = -pitch[5];
    half_sine = sin(theta/2.);
    yaw[0] = yaw[8] = -2.*half_sine*half_sine;
    yaw[2] = sin(theta);
    yaw[6] = -yaw[2];
    half_sine = sin(psi/2.);
    roll[0] = roll[4] = -2.*half_sine*half_sine;
    roll[3] = sin(psi);
    roll[1] = -roll[3];
    mechanics_rotation_product(yaw, pitch, intermediate);
    mechanics_rotation_product(intermediate, roll, out);
}

/* Reduce the frequency-time product in cycles before conversion to radians.
 * This follows the native absolute RF phase arithmetic; the propagation
 * subtraction and compensated clock residual remain local time corrections. */
GPUFUN double mechanics_source_phase(double frequency, double time_s,
                                     double time_s_error, double delay,
                                     double phase) {
    const double local_time = time_s - delay;
    const double part = local_time - time_s;
    const double error = (time_s - (local_time - part)) + (-delay - part);
    const double cycles = frequency * local_time;
    const double residual = frequency * (error + time_s_error);
    if (fabs(cycles) < 1048576.)
        return (6.283185307179586476925286766559 * frequency)
            * (local_time + (error + time_s_error)) + phase;
    const double fraction = fma(frequency, local_time, -rint(cycles));
    return 6.283185307179586476925286766559 * ((fraction - rint(fraction)) + (residual - rint(residual))) + phase;
}

/* One phase per prepared (frequency, delay) entry: sin and cos, shared by
 * every analytic row referring to it. The delay is subtracted from time first. */
/*gpukern*/ void mechanics_source_phasors(
        const int64_t n,
        /*gpuglmem*/ const double* phasors,
        const double time_s,
        const double time_s_error,
        /*gpuglmem*/ double* phasor_values) {
    VECTORIZE_OVER(index, n)
    const double phase = mechanics_source_phase(
        phasors[2*index], time_s, time_s_error, phasors[2*index+1], 0.);
    phasor_values[2*index] = sin(phase);
    phasor_values[2*index+1] = cos(phase);
    END_VECTORIZE
}

/* Body-local CSR rows of all sources, in binding order. source_rows >= 0
 * selects an uploaded six-coordinate sample; -1 starts an analytic source and
 * -2 continues it. An analytic row's source_terms are [component, first
 * phasor, count, first coefficient]: it adds Im(c exp(i phase)) =
 * Re(c) sin + Im(c) cos over count consecutive phasors and coefficients.
 * Components 0..2 are local translations, 3..5 survey pitch/yaw/roll.
 * Each source is one finite increment, composed in binding order, because
 * composing rotations row by row would not commute. */
/*gpukern*/ void mechanics_sources(
        const int64_t n,
        /*gpuglmem*/ const int64_t* source_starts,
        /*gpuglmem*/ const int64_t* source_rows,
        /*gpuglmem*/ const int64_t* source_terms,
        /*gpuglmem*/ const double* source_coefficients,
        /*gpuglmem*/ const double* phasor_values,
        /*gpuglmem*/ const double* sample_values,
        /*gpuglmem*/ double* dynamic_local) {
    VECTORIZE_OVER(body, n)
    double result[12] = {0.};
    double values[6] = {0.};
    const int64_t stop = source_starts[body+1];
    for (int64_t row = source_starts[body]; row < stop; row++) {
        const int64_t sample = source_rows[row];
        if (sample >= 0) {
            for (int i = 0; i < 6; i++) values[i] = sample_values[6*sample+i];
        } else {
            /*gpuglmem*/ const int64_t* term = source_terms + 4*row;
            /*gpuglmem*/ const double* phasor = phasor_values + 2*term[1];
            /*gpuglmem*/ const double* coefficient = source_coefficients + 2*term[3];
            double sum = 0.;
            for (int64_t k = 0; k < term[2]; k++)
                sum += coefficient[2*k]*phasor[2*k] + coefficient[2*k+1]*phasor[2*k+1];
            values[term[0]] += sum;
        }
        if (row + 1 < stop && source_rows[row+1] == -2) continue;
        for (int i = 0; i < 3; i++) result[i] += values[i];
        if (values[3] != 0. || values[4] != 0. || values[5] != 0.) {
            double left[9], right[9], combined[9];
            mechanics_rotation_increment(values[3], values[4], values[5], left);
            for (int i = 0; i < 9; i++) right[i] = result[3+i];
            mechanics_rotation_product(left, right, combined);
            for (int i = 0; i < 9; i++) result[3+i] = combined[i];
        }
        for (int i = 0; i < 6; i++) values[i] = 0.;
    }
    for (int i = 0; i < 12; i++) dynamic_local[12*body+i] = result[i];
    END_VECTORIZE
}

/* Each body thread traverses immutable root-to-body indices independently.
 * No thread reads a parent's output, so no in-kernel global barrier is needed.
 * Each mounted body's local motion composes with its carried parent pose.
 */
/*gpukern*/ void mechanics_body_update(
        const int64_t n,
        /*gpuglmem*/ const int64_t* paths_offsets,
        /*gpuglmem*/ const int64_t* paths,
        /*gpuglmem*/ const double* relations,
        /*gpuglmem*/ const double* static_local,
        /*gpuglmem*/ const double* dynamic_local,
        /*gpuglmem*/ double* out) {
    VECTORIZE_OVER(body, n)
    double current[12] = {0.};
    for (int64_t position = paths_offsets[body];
         position < paths_offsets[body+1]; position++) {
        int64_t node = paths[position];
        double relation[12], local_static_transform[12], dynamic[12], inherited[12];
        for (int i = 0; i < 12; i++) {
            relation[i] = relations[12*node+i];
            local_static_transform[i] = static_local[12*node+i];
            dynamic[i] = dynamic_local[12*node+i];
        }
        mechanics_inherit(current, relation, inherited);
        // Relative translation adds to local static translation; dynamic
        // rotation left-multiplies the local static orientation only.
        double combined[12];
        for (int i = 0; i < 3; i++) combined[i] = local_static_transform[i] + dynamic[i];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double value = local_static_transform[3 + 3*i+j] + dynamic[3 + 3*i+j];
                for (int k = 0; k < 3; k++)
                    value += dynamic[3 + 3*i+k] * local_static_transform[3 + 3*k+j];
                combined[3 + 3*i+j] = value;
            }
        }
        mechanics_compose(inherited, combined, current);
    }
    for (int i = 0; i < 12; i++) out[12*body+i] = current[i];
    END_VECTORIZE
}

/* Extract survey pitch, yaw and roll from a finite rotation matrix. */
GPUFUN void mechanics_angles(const double rotation[9], double result[3]) {
    double cosine_pitch = hypot(rotation[3], rotation[4]);
    result[0] = atan2(rotation[5], cosine_pitch);
    result[2] = atan2(rotation[3], rotation[4]);
    result[1] = atan2(rotation[2], rotation[8]);
    if (cosine_pitch < .01) {
        // Near pitch lock, theta/psi are ill-conditioned separately. Their
        // observable combination is recovered from the well-scaled x/z
        // entries, retaining a rotation equivalent to the input matrix.
        result[1] = atan2(-rotation[6], rotation[0])
            - atan2(sin(result[0])*sin(result[2]), cos(result[2]));
        result[1] = atan2(sin(result[1]), cos(result[1]));
    }
}

/* geometry = [A(9), lever(3), entry_translation(3), entry_rotation(9)].
 * Offsets address prepared numeric alignment scalar fields in one buffer.
 * A distinct output row is retained for bounded guard/bookkeeping reads.
 */
/*gpukern*/ void mechanics_lower(
        const int64_t n,
        /*gpuglmem*/ const int64_t* body_indices,
        /*gpuglmem*/ const double* geometry,
        /*gpuglmem*/ const double* baseline,
        /*gpuglmem*/ const int64_t* offsets,
        /*gpuglmem*/ const double* bodyout,
        /*gpuglmem*/ int8_t* buffer,
        /*gpuglmem*/ double* values) {
    VECTORIZE_OVER(attachment, n)
    int64_t body = body_indices[attachment];
    double deformation[12], geom[24], result[7];
    int nonzero = 0;
    for (int i = 0; i < 12; i++) {
        deformation[i] = bodyout[12*body+i];
        nonzero |= deformation[i] != 0.;
    }
    if (!nonzero) {
        // The exact adopted deliberate values, including the anchor, survive.
        for (int i = 0; i < 7; i++) result[i] = baseline[7*attachment+i];
    } else {
        for (int i = 0; i < 24; i++) geom[i] = geometry[24*attachment+i];
        double local_shift[3], ae[9], increment[9], rotation[9];
        for (int i = 0; i < 3; i++) {
            local_shift[i] = deformation[i];
            for (int k = 0; k < 3; k++)
                local_shift[i] += deformation[3 + 3*i+k] * geom[9+k];
            for (int j = 0; j < 3; j++) {
                double value = 0.;
                for (int k = 0; k < 3; k++)
                    value += geom[3*i+k] * deformation[3 + 3*k+j];
                ae[3*i+j] = value;
            }
        }
        for (int i = 0; i < 3; i++) {
            result[i] = geom[12+i];
            for (int k = 0; k < 3; k++) result[i] += geom[3*i+k] * local_shift[k];
            for (int j = 0; j < 3; j++) {
                double value = 0.;
                for (int k = 0; k < 3; k++) value += ae[3*i+k] * geom[3*j+k];
                increment[3*i+j] = value;
            }
        }
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double value = geom[15 + 3*i+j];
                for (int k = 0; k < 3; k++)
                    value += increment[3*i+k] * geom[15 + 3*k+j];
                rotation[3*i+j] = value;
            }
        }
        mechanics_angles(rotation, result + 3);
        result[6] = 0.;
    }
    for (int i = 0; i < 7; i++) {
        values[7*attachment+i] = result[i];
        /*gpuglmem*/ double* destination = (/*gpuglmem*/ double*)(buffer + offsets[7*attachment+i]);
        *destination = result[i];
    }
    END_VECTORIZE
}

/* Extra body rows relative to a tracking chart; ordinary lowering is unchanged. */
/*gpukern*/ void mechanics_relative_bodies(
        const int64_t n,
        /*gpuglmem*/ const int64_t* pairs,
        /*gpuglmem*/ const double* relations,
        /*gpuglmem*/ double* bodyout,
        const int64_t first_output) {
    VECTORIZE_OVER(row, n)
    const int64_t body = pairs[2*row], chart = pairs[2*row+1];
    double parent[12], relation[12], inherited[12], difference[12];
    for (int i = 0; i < 12; i++) {
        parent[i] = bodyout[12*chart+i];
        relation[i] = relations[12*row+i];
    }
    mechanics_inherit(parent, relation, inherited);
    for (int i = 0; i < 12; i++)
        difference[i] = body == chart ? 0. : bodyout[12*body+i] - inherited[i];
    const int64_t offset = 12*(first_output+row);
    for (int i = 0; i < 3; i++) {
        double shift = difference[i];
        for (int k = 0; k < 3; k++) shift += inherited[3+3*k+i]*difference[k];
        bodyout[offset+i] = shift;
        for (int j = 0; j < 3; j++) {
            double value = difference[3+3*i+j];
            for (int k = 0; k < 3; k++)
                value += inherited[3+3*k+i]*difference[3+3*k+j];
            bodyout[offset+3+3*i+j] = value;
        }
    }
    END_VECTORIZE
}

/* Two endpoint maps per section, evaluated at the same body freeze. */
/*gpukern*/ void mechanics_lower_sections(
        const int64_t n,
        /*gpuglmem*/ const int64_t* body_indices,
        /*gpuglmem*/ const double* relations,
        /*gpuglmem*/ const double* bodyout,
        /*gpuglmem*/ const int64_t* offsets,
        /*gpuglmem*/ int8_t* buffer,
        /*gpuglmem*/ double* values) {
    VECTORIZE_OVER(section, n)
    double body[12];
    for (int j = 0; j < 12; j++) body[j] = bodyout[12*body_indices[section]+j];
    for (int side = 0; side < 2; side++) {
        double rel[12], endpoint[12], pose[6], r[9];
        for (int j = 0; j < 12; j++) rel[j] = relations[24*section+12*side+j];
        mechanics_inherit(body, rel, endpoint);
        for (int i = 0; i < 3; i++) {
            pose[i] = endpoint[i];
            if (side) {
                pose[i] = -endpoint[i];
                for (int k = 0; k < 3; k++)
                    pose[i] -= endpoint[3+3*k+i]*endpoint[k];
            }
            for (int j = 0; j < 3; j++) {
                r[3*i+j] = (i==j ? 1. : 0.) + (
                    side ? endpoint[3+3*j+i] : endpoint[3+3*i+j]);
            }
        }
        mechanics_angles(r, pose+3);
        pose[3] = -pose[3];  // Native Rotation uses right-handed x, not survey pitch.
        for (int j = 0; j < 6; j++) {
            const int64_t k = 12*section+6*side+j;
            values[k] = pose[j];
            *((/*gpuglmem*/ double*)(buffer+offsets[k])) = pose[j];
        }
    }
    END_VECTORIZE
}

/* A transverse-only axis is relative to its chart parent. Both share the
 * complete inherited rigid motion, so only the child's local x/y matter.
 * projection maps those two nominal axes into each segment's field chart.
 * No world-position subtraction or change of multipole strengths occurs.
 */
/*gpukern*/ void mechanics_lower_solenoid_axis(
        const int64_t n,
        /*gpuglmem*/ const int64_t* body_indices,
        /*gpuglmem*/ const double* projection,
        /*gpuglmem*/ const double* baseline,
        /*gpuglmem*/ const int64_t* offsets,
        /*gpuglmem*/ const double* static_local,
        /*gpuglmem*/ const double* dynamic_local,
        /*gpuglmem*/ int8_t* buffer,
        /*gpuglmem*/ double* values) {
    VECTORIZE_OVER(axis, n)
    const int64_t body = body_indices[axis];
    const double dx = static_local[12*body] + dynamic_local[12*body];
    const double dy = static_local[12*body+1] + dynamic_local[12*body+1];
    for (int i = 0; i < 2; i++) {
        double value = baseline[2*axis+i];
        if (dx != 0. || dy != 0.)
            value += projection[4*axis+2*i]*dx + projection[4*axis+2*i+1]*dy;
        values[2*axis+i] = value;
        /*gpuglmem*/ double* destination = (/*gpuglmem*/ double*)(buffer + offsets[2*axis+i]);
        *destination = value;
    }
    END_VECTORIZE
}

#endif
