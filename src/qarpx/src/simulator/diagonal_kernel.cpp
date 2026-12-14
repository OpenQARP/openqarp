#include "qarpx/simulator/diagonal_kernel.h"

#include "qarpx/simulator/dense_kernel.h"

#include <csim/utility.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qarpx {

namespace {

// Same gate as csim's kernels: OMPutil forks a team only from
// QULACS_PARALLEL_NQUBIT_THRESHOLD (exported by init_threading), which
// overrides this csim-matching fallback.
constexpr unsigned kParallelThreshold = 13;

// `std::complex` multiplication checks for infinities (C Annex G) unless
// built with fast-math; the split form is a plain multiply-add.
inline void scale(double* a, double re, double im) {
    const double x = a[0];
    const double y = a[1];
    a[0] = x * re - y * im;
    a[1] = x * im + y * re;
}

// `o` with a zero bit inserted at each of the ascending positions `sorted`.
inline uint64_t spread(uint64_t o, const uint32_t* sorted, std::size_t k) {
    for (std::size_t b = 0; b < k; ++b) {
        const uint64_t p   = sorted[b];
        const uint64_t low = o & ((uint64_t{1} << p) - 1);
        o = ((o >> p) << (p + 1)) | low;
    }
    return o;
}

// CZ_gate's index map: the quarter-state index `o` with zero bits inserted
// at the two qubit positions, as three masks.
struct PairIndex {
    uint64_t low, mid, high;
    PairIndex(uint32_t a, uint32_t b) {
        const uint32_t lo = std::min(a, b);
        const uint32_t hi = std::max(a, b);
        low  = (uint64_t{1} << lo) - 1;
        mid  = ((uint64_t{1} << (hi - 1)) - 1) ^ low;
        high = ~((uint64_t{1} << (hi - 1)) - 1);
    }
    uint64_t operator()(uint64_t o) const {
        return (o & low) | ((o & mid) << 1) | ((o & high) << 2);
    }
};

}  // namespace

void apply_controlled_phase(uint32_t c, uint32_t t, std::complex<double> phase,
                            std::complex<double>* state, uint64_t dim) {
    const PairIndex index(c, t);
    const uint64_t  set   = (uint64_t{1} << c) | (uint64_t{1} << t);
    const double    re    = phase.real();
    const double    im    = phase.imag();
    double*         s     = reinterpret_cast<double*>(state);
    const int64_t   outer = static_cast<int64_t>(dim >> 2);

#ifdef _OPENMP
    OMPutil::get_inst().set_qulacs_num_threads(static_cast<ITYPE>(dim), kParallelThreshold);
#endif
    if (c == 0 || t == 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t o = 0; o < outer; ++o)
            scale(s + 2 * (index(static_cast<uint64_t>(o)) | set), re, im);
    } else {
        // Neither qubit is bit 0: indices o and o + 1 land side by side.
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t o = 0; o < outer; o += 2) {
            double* a = s + 2 * (index(static_cast<uint64_t>(o)) | set);
            scale(a, re, im);
            scale(a + 2, re, im);
        }
    }
#ifdef _OPENMP
    OMPutil::get_inst().reset_qulacs_num_threads();
#endif
}

void apply_controlled_diagonal(uint32_t c, uint32_t t, std::complex<double> d0,
                               std::complex<double> d1,
                               std::complex<double>* state, uint64_t dim) {
    const PairIndex index(c, t);
    const uint64_t  control = uint64_t{1} << c;
    const uint64_t  target  = uint64_t{1} << t;
    double*         s       = reinterpret_cast<double*>(state);
    const int64_t   outer   = static_cast<int64_t>(dim >> 2);

#ifdef _OPENMP
    OMPutil::get_inst().set_qulacs_num_threads(static_cast<ITYPE>(dim), kParallelThreshold);
#pragma omp parallel for schedule(static)
#endif
    for (int64_t o = 0; o < outer; ++o) {
        const uint64_t i = index(static_cast<uint64_t>(o)) | control;
        scale(s + 2 * i, d0.real(), d0.imag());
        scale(s + 2 * (i | target), d1.real(), d1.imag());
    }
#ifdef _OPENMP
    OMPutil::get_inst().reset_qulacs_num_threads();
#endif
}

void apply_diagonal_block(const uint32_t* qubits, std::size_t k,
                          const std::complex<double>* diag,
                          std::complex<double>* state, uint64_t dim) {
    constexpr std::size_t kMax = kMaxDenseBlockQubits;
    if (k == 0 || k > kMax)
        throw std::invalid_argument("apply_diagonal_block: k must be 1.."
                                    + std::to_string(kMax));
    uint32_t sorted[kMax];
    std::copy(qubits, qubits + k, sorted);
    std::sort(sorted, sorted + k);

    const std::size_t d = std::size_t{1} << k;
    uint64_t masks[std::size_t{1} << kMax];
    double   dr[std::size_t{1} << kMax];
    double   di[std::size_t{1} << kMax];
    for (std::size_t l = 0; l < d; ++l) {
        uint64_t m = 0;
        for (std::size_t b = 0; b < k; ++b)
            if ((l >> b) & 1) m |= uint64_t{1} << qubits[b];
        masks[l] = m;
        dr[l]    = diag[l].real();
        di[l]    = diag[l].imag();
    }

    double*       s     = reinterpret_cast<double*>(state);
    const int64_t outer = static_cast<int64_t>(dim >> k);

#ifdef _OPENMP
    OMPutil::get_inst().set_qulacs_num_threads(static_cast<ITYPE>(dim), kParallelThreshold);
#pragma omp parallel for schedule(static)
#endif
    for (int64_t o = 0; o < outer; ++o) {
        const uint64_t base = spread(static_cast<uint64_t>(o), sorted, k);
        for (std::size_t l = 0; l < d; ++l) scale(s + 2 * (base | masks[l]), dr[l], di[l]);
    }
#ifdef _OPENMP
    OMPutil::get_inst().reset_qulacs_num_threads();
#endif
}

bool is_diagonal(const Eigen::MatrixXcd& U) {
    for (Eigen::Index c = 0; c < U.cols(); ++c)
        for (Eigen::Index r = 0; r < U.rows(); ++r)
            if (r != c && U(r, c) != std::complex<double>{0.0, 0.0}) return false;
    return true;
}

}  // namespace qarpx
