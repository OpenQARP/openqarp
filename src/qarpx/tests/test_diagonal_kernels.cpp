// ── Diagonal kernels (diagonal_kernel.h) and their dispatch ──
//
// Oracle: the gate-local matrices of tests/reference_unitary.h (analytic
// definitions, sharing no code with csim or the kernels), applied by a
// literal gather over every amplitude.  17 qubits is above the parallel
// threshold, so the kernels fork whenever the process has more than one thread.

#include "reference_unitary.h"

#include "qarpx/simulator/diagonal_kernel.h"
#include "qarpx/simulator/qarp_simulator.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <numeric>
#include <random>
#include <vector>

namespace qarpx::test {

namespace {

using cd  = std::complex<double>;
using Mat = Eigen::MatrixXcd;

constexpr int    kQubits = 17;
constexpr double kTol    = 1e-13;

std::vector<cd> random_state(int n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> g;
    std::vector<cd> psi(uint64_t{1} << n);
    double norm = 0.0;
    for (auto& a : psi) { a = {g(rng), g(rng)}; norm += std::norm(a); }
    for (auto& a : psi) a /= std::sqrt(norm);
    return psi;
}

// `g` (local bit b ↔ qubits[b]) applied to `psi` amplitude by amplitude.
std::vector<cd> apply_local(const Mat& g, const std::vector<uint32_t>& qubits,
                            const std::vector<cd>& psi) {
    std::vector<cd> out(psi.size());
    const std::size_t k = qubits.size();
    for (uint64_t i = 0; i < psi.size(); ++i) {
        uint64_t row = 0, rest = i;
        for (std::size_t b = 0; b < k; ++b) {
            row |= ((i >> qubits[b]) & 1) << b;
            rest &= ~(uint64_t{1} << qubits[b]);
        }
        cd acc{0.0, 0.0};
        for (uint64_t col = 0; col < (uint64_t{1} << k); ++col) {
            uint64_t j = rest;
            for (std::size_t b = 0; b < k; ++b)
                if ((col >> b) & 1) j |= uint64_t{1} << qubits[b];
            acc += g(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(col)) * psi[j];
        }
        out[i] = acc;
    }
    return out;
}

void expect_near(const std::vector<cd>& got, const std::vector<cd>& want) {
    ASSERT_EQ(got.size(), want.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::abs(got[i] - want[i]));
    EXPECT_LT(worst, kTol);
}

void expect_dispatch_matches(const Command& cmd, uint32_t seed) {
    const auto psi  = random_state(kQubits, seed);
    const auto want = apply_local(refu_detail::gate_matrix_of(cmd),
                                  std::vector<uint32_t>(cmd.qubits.begin(), cmd.qubits.end()), psi);
    auto got = psi;
    QarpSimulator().apply_command(cmd, got.data(), got.size());
    expect_near(got, want);
}

}  // namespace

TEST(DiagonalKernels, ControlledPhasesMatchTheirMatrices) {
    uint32_t seed = 1;
    for (auto [c, t] : {std::pair<uint32_t, uint32_t>{0, 1}, {1, 0}, {3, 16}, {16, 3}, {9, 2}}) {
        for (const Command& cmd : {Command(GateType::CP, c, t, Param(0.73)),
                                   Command(GateType::CP, c, t, Param(-2.9)),
                                   Command(GateType::CS, c, t), Command(GateType::CSdg, c, t),
                                   Command(GateType::CRz, c, t, Param(1.31)),
                                   Command(GateType::CRz, c, t, Param(-0.4))}) {
            expect_dispatch_matches(cmd, seed);
            // The kernel itself, fed the matrix's entries: control = local bit 0.
            const Mat g     = refu_detail::gate_matrix_of(cmd);
            const auto psi  = random_state(kQubits, seed);
            const auto want = apply_local(g, {c, t}, psi);
            auto direct     = psi;
            if (cmd.gate == GateType::CRz)
                apply_controlled_diagonal(c, t, g(1, 1), g(3, 3), direct.data(), direct.size());
            else
                apply_controlled_phase(c, t, g(3, 3), direct.data(), direct.size());
            expect_near(direct, want);
            ++seed;
        }
    }
}

TEST(DiagonalKernels, OneControlMCZIsCZ) {
    uint32_t seed = 100;
    for (auto [c, t] : {std::pair<uint32_t, uint32_t>{0, 5}, {5, 0}, {16, 11}}) {
        const Command mcz(GateType::MCZ, SmallVector<uint32_t, 2>{c, t});
        expect_dispatch_matches(mcz, seed);
        auto via_cz = random_state(kQubits, seed);
        QarpSimulator().apply_command(Command(GateType::CZ, c, t), via_cz.data(), via_cz.size());
        auto via_mcz = random_state(kQubits, seed);
        QarpSimulator().apply_command(mcz, via_mcz.data(), via_mcz.size());
        expect_near(via_mcz, via_cz);
        ++seed;
    }
}

TEST(DiagonalKernels, DiagonalBlocksMatchTheirMatrices) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> angle(-M_PI, M_PI);
    for (std::size_t k = 2; k <= kMaxDenseBlockQubits; ++k) {
        // The gather oracle costs 2^k per amplitude: wide blocks run on fewer
        // qubits, the fork is covered by the narrow ones.
        const int n = k < 6 ? kQubits : 13;
        std::vector<uint32_t> all(static_cast<std::size_t>(n));
        std::iota(all.begin(), all.end(), 0u);
        std::shuffle(all.begin(), all.end(), rng);
        const std::vector<uint32_t> qubits(all.begin(), all.begin() + static_cast<long>(k));
        const Eigen::Index d = Eigen::Index{1} << k;
        Mat diag = Mat::Zero(d, d);
        for (Eigen::Index l = 0; l < d; ++l) diag(l, l) = std::polar(1.0, angle(rng));
        ASSERT_TRUE(is_diagonal(diag));

        const auto psi  = random_state(n, static_cast<uint32_t>(200 + k));
        const auto want = apply_local(diag, qubits, psi);
        std::vector<cd> entries(static_cast<std::size_t>(d));
        for (Eigen::Index l = 0; l < d; ++l) entries[static_cast<std::size_t>(l)] = diag(l, l);
        auto direct = psi;
        apply_diagonal_block(qubits.data(), k, entries.data(), direct.data(), direct.size());
        expect_near(direct, want);

        SmallVector<uint32_t, 2> targets;
        for (auto q : qubits) targets.push_back(q);
        Command custom(GateType::Custom, std::move(targets));
        custom.unitary = std::make_shared<const Mat>(diag);
        auto dispatched = psi;
        QarpSimulator().apply_command(custom, dispatched.data(), dispatched.size());
        expect_near(dispatched, want);
    }
}

TEST(DiagonalKernels, OneNonzeroOffDiagonalEntryIsNotDiagonal) {
    Mat u = Mat::Identity(4, 4);
    EXPECT_TRUE(is_diagonal(u));
    u(2, 1) = cd{1e-300, 0.0};
    EXPECT_FALSE(is_diagonal(u));
}

}  // namespace qarpx::test
