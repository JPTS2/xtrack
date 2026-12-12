# copyright ############################### #
# This file is part of the Xtrack Package.  #
# Copyright (c) CERN, 2026.                 #
# ######################################### #
"""Memory-bounded spatial evaluation of fixed Rayleigh receiver geometry.

The interpolated path retains every sampled mode. Its tolerance bounds the
spatial interpolation remainder in world displacement, not floating-point
roundoff, support rotation error or a beam-observable error.
"""

from dataclasses import dataclass
import math

import numpy as np


_ORDER = 14
_SCRATCH_BYTES = 8 * 1024**2


def _interpolation_step(tolerance, amplitude_sum):
    # On the central interpolation interval the product of distances to the
    # equidistant nodes is maximised at the midpoint. Bound each Lagrange
    # basis separately over that same interval to bound the Lebesgue factor.
    p = _ORDER
    left, right = p//2-1, p//2
    product = math.prod(abs((p-1)/2-j) for j in range(p))
    # Bound the central interval in smaller subintervals rather than
    # multiplying incompatible maxima over the entire cell at once.
    lebesgue = max(sum(
        math.prod(max(abs(left+a/32-j), abs(left+(a+1)/32-j))
                  for j in range(p) if j != i)
        / (math.factorial(i)*math.factorial(p-1-i))
        for i in range(p)) for a in range(32))
    factor = math.sqrt(2)*product/math.factorial(p)*(1+lebesgue)
    if amplitude_sum == 0.:
        return .55
    return min(.55, (tolerance/(2*factor*amplitude_sum))**(1/p))


def _grid_size(coordinates, wavenumber, step):
    if wavenumber == 0.:
        return 1
    span = (coordinates.max()-coordinates.min())*wavenumber/step
    if not np.isfinite(span) or span > 2_000_000:
        return 2_000_001
    return int(np.ceil(span)) + _ORDER + 3


def _grid_axis(coordinates, wavenumber, step):
    if wavenumber == 0.:
        return (np.array([0.]), np.zeros((len(coordinates), 1), dtype=np.intp),
                np.ones((len(coordinates), 1)))
    spacing = step/wavenumber
    start = coordinates.min() - (_ORDER//2+1)*spacing
    grid = start + spacing*np.arange(_grid_size(coordinates, wavenumber, step))
    u = (coordinates-start)/spacing
    first = np.floor(u).astype(np.intp)-(_ORDER//2-1)
    indices = first[:, None] + np.arange(_ORDER)
    difference = u[:, None]-indices
    coefficients = np.array([(-1.)**i*math.comb(_ORDER-1, i) for i in range(_ORDER)])
    exact = difference == 0.
    weights = np.divide(coefficients, difference, out=np.zeros_like(difference), where=~exact)
    at_node = exact.any(axis=1)
    weights[~at_node] /= weights[~at_node].sum(axis=1)[:, None]
    weights[at_node] = exact[at_node]
    return grid, indices, weights


@dataclass(frozen=True)
class _GridBand:
    modes: np.ndarray
    x_phase: np.ndarray
    z_phase: np.ndarray
    order: np.ndarray
    groups: tuple
    wx: np.ndarray
    wz: np.ndarray

    def add(self, amplitudes, out):
        # A cell's receivers share the same tensor-product stencil. Apply
        # its small grid block to all their x weights in one matrix product,
        # rather than gathering the same p*p values independently per point.
        max_times = max(1, _SCRATCH_BYTES//(24*len(self.x_phase)*self.z_phase.shape[1]))
        for start in range(0, len(amplitudes), max_times):
            sl = slice(start, start+max_times)
            self._add_batch(amplitudes[sl], out[sl])

    def _add_batch(self, amplitudes, out):
        px, pz = self.wx.shape[1], self.wz.shape[1]
        n_times = len(amplitudes)
        grid = np.empty((len(self.x_phase), self.z_phase.shape[1], n_times, 3))
        for t, row in enumerate(amplitudes):
            for component in range(3):
                grid[:, :, t, component] = (
                    self.x_phase @ (row[self.modes, component, None]*self.z_phase)).imag
        block = max(1, _SCRATCH_BYTES//(8*pz*n_times*3))
        for i0, i1, ix, iz in self.groups:
            stencil = grid[ix:ix+px, iz:iz+pz].reshape(px, -1)
            for start in range(i0, i1, block):
                sl = slice(start, min(i1, start+block))
                intermediate = (self.wx[sl] @ stencil).reshape(-1, pz, n_times, 3)
                values = np.einsum('ri,ritc->trc', self.wz[sl], intermediate)
                out[:, self.order[sl]] += values


class RayleighSpatialPlan:
    """Fixed receiver plan; arbitrary receiver locations and support layouts."""

    frame = 'world'
    unit = 'm'

    def __init__(self, source, positions, *, tolerance_m, max_bytes):
        positions = np.array(positions, dtype=float, copy=True)
        if positions.ndim != 2 or positions.shape[1] != 3 or not np.all(np.isfinite(positions)):
            raise ValueError('Rayleigh receivers must be finite world XYZ positions')
        self.positions = positions
        self.positions.flags.writeable = False
        self.frequencies = source._frequencies
        self.coefficients = source._coefficients
        self.wavevectors = source._wavevectors[:, [0, 2]]
        self.bands = []
        self.direct_modes = np.arange(len(self.frequencies))
        self.direct_basis = None
        if not len(positions):
            return
        xy = positions[:, [0, 2]]
        k = np.max(np.abs(self.wavevectors), axis=1)
        step = _interpolation_step(tolerance_m, np.abs(self.coefficients).sum(axis=0).max())
        # Logarithmic spatial bands, independent of the temporal PSD or support
        # inventory. Choose each band by cost and storage, not a site-specific
        # frequency threshold. High-band sparse modes normally remain direct.
        positive = k > 0.
        if not np.any(positive) or step <= 0.:
            return
        groups = np.zeros(len(k), dtype=int)
        groups[positive] = np.floor((np.log(k[positive])-np.log(k[positive].min()))/np.log(4.)).astype(int)
        def cost(modes):
            km = np.abs(self.wavevectors[modes]).max(axis=0)
            nx, nz = (_grid_size(xy[:, axis], km[axis], step) for axis in range(2))
            px, pz = (_ORDER if value else 1 for value in km)
            return nx*nz*len(modes)+len(xy)*px*pz

        # Coalesce neighbouring bands when a larger grid costs less than a
        # second interpolation over all receivers.
        mode_groups = [np.flatnonzero(groups == group) for group in np.unique(groups)]
        merged = []
        for modes in mode_groups:
            if merged:
                combined = np.r_[merged[-1], modes]
                if cost(combined) <= cost(merged[-1])+cost(modes):
                    merged[-1] = combined
                    continue
            merged.append(modes)
        direct = []
        remaining = max_bytes
        for modes in merged:
            km = np.abs(self.wavevectors[modes]).max(axis=0)
            nx, nz = (_grid_size(xy[:, axis], km[axis], step) for axis in range(2))
            stencil_x, stencil_z = (_ORDER if value else 1 for value in km)
            size = (16*len(modes)*(nx+nz)
                    + 8*len(xy)*(stencil_x+stencil_z+5))
            # Conservative operation proxy: grid GEMM + receiver interpolation
            # versus direct receiver-mode evaluation. No large allocation yet.
            direct_cost = len(xy)*len(modes)
            grid_cost = nx*nz*len(modes) + len(xy)*stencil_x*stencil_z
            if size > remaining or nx*nz > 2_000_000 or grid_cost > 4*direct_cost:
                direct.extend(modes)
                continue
            gx, ix, wx = _grid_axis(xy[:, 0], km[0], step)
            gz, iz, wz = _grid_axis(xy[:, 1], km[1], step)
            order = np.lexsort((iz[:, 0], ix[:, 0]))
            cells = np.column_stack((ix[order, 0], iz[order, 0]))
            first = np.r_[0, np.flatnonzero(np.any(cells[1:] != cells[:-1], axis=1))+1]
            last = np.r_[first[1:], len(order)]
            cell_groups = tuple((int(a), int(b), *map(int, cells[a]))
                                for a, b in zip(first, last))
            self.bands.append(_GridBand(
                modes, np.exp(1j*gx[:, None]*self.wavevectors[modes, 0]),
                np.exp(1j*self.wavevectors[modes, 1, None]*gz[None, :]),
                order, cell_groups, wx[order], wz[order],
            ))
            remaining -= size
        self.direct_modes = np.asarray(direct, dtype=np.intp)
        if len(direct) and 16*len(xy)*len(direct) <= remaining:
            self.direct_basis = np.empty((len(xy), len(direct)), dtype=complex)
            block = max(1, _SCRATCH_BYTES//(32*len(direct)))
            wavevectors = self.wavevectors[self.direct_modes].T
            for start in range(0, len(xy), block):
                sl = slice(start, start+block)
                self.direct_basis[sl] = np.exp(1j*(xy[sl] @ wavevectors))

    def evaluate(self, time_s, positions_m, *, time_s_error=0.):
        from .sources import _mode_angles

        if not np.array_equal(positions_m, self.positions):
            raise ValueError('Prepared Rayleigh receiver geometry changed')
        out = np.zeros((len(time_s), len(self.positions), 3))
        batch = max(1, _SCRATCH_BYTES//(64*len(self.frequencies)))
        for start in range(0, len(time_s), batch):
            sl = slice(start, start+batch)
            phase = np.exp(1j*_mode_angles(self.frequencies, time_s[sl], time_s_error=time_s_error))
            amplitudes = phase[:, :, None]*self.coefficients[None, :, :]
            self._add(amplitudes, out[sl])
        return out

    def _add(self, amplitudes, out):
        for band in self.bands:
            band.add(amplitudes, out)
        if len(self.direct_modes):
            modes = self.direct_modes
            weights = amplitudes[:, modes].transpose(1, 0, 2).reshape(len(modes), -1)
            block = max(1, _SCRATCH_BYTES//(32*len(modes)))
            for start in range(0, len(self.positions), block):
                sl = slice(start, start+block)
                basis = (self.direct_basis[sl] if self.direct_basis is not None else
                         np.exp(1j*(self.positions[sl][:, [0, 2]] @ self.wavevectors[modes].T)))
                values = (basis @ weights).imag.reshape(len(basis), len(amplitudes), 3)
                out[:, sl] += values.transpose(1, 0, 2)
