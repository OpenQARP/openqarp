#pragma once

#include <Eigen/Dense>

#include <complex>
#include <cstddef>
#include <cstdint>

namespace qarpx {

/// Multiply every amplitude with qubits `c` and `t` both set by `phase`
/// (`CP`, `CS`, `CSdg`).  One pass over a quarter of the state, real and
/// imaginary parts split; parallel under the csim kernels' `OMPutil` gate.
/// `c` and `t` must be distinct and below log2(dim).
void apply_controlled_phase(uint32_t c, uint32_t t, std::complex<double> phase,
                            std::complex<double>* state, uint64_t dim);

/// Multiply every amplitude with qubit `c` set by `d0` where qubit `t` is 0
/// and by `d1` where it is 1 (`CRz`).  Same pass shape as
/// `apply_controlled_phase`, over half the state.
void apply_controlled_diagonal(uint32_t c, uint32_t t, std::complex<double> d0,
                               std::complex<double> d1,
                               std::complex<double>* state, uint64_t dim);

/// Multiply every amplitude by `diag[l]`, `l` its local index over `qubits`
/// (local bit b ↔ `qubits[b]`, LSB, §1).  `k` must be 1..8, `diag` 2^k long,
/// `qubits` distinct and below log2(dim).
void apply_diagonal_block(const uint32_t* qubits, std::size_t k,
                          const std::complex<double>* diag,
                          std::complex<double>* state, uint64_t dim);

/// True when every off-diagonal entry of `U` is exactly zero: dispatch then
/// runs `apply_diagonal_block`, and fusion prices the block as one.
bool is_diagonal(const Eigen::MatrixXcd& U);

}  // namespace qarpx
