#include <gtest/gtest.h>
#include "qarpx/qarpx.h"

#include <stdexcept>
#include <vector>

using namespace qarpx;

namespace {

double px(const PauliChannelRow& row) { return std::get<PauliChannel>(row.channel).p_x; }

// Rows after command i through the CSR offsets, over a 100-command list.
std::span<const PauliChannelRow> after(const PauliChannelTable& t, std::size_t i) {
    const auto off = t.offsets(100);
    return t.rows().subspan(off[i], off[i + 1] - off[i]);
}

std::array<double, 15> one_hot(std::size_t k) {
    std::array<double, 15> p{};
    p[k] = 1.0;
    return p;
}

}  // namespace

TEST(PauliChannelTable, RowsAreGroupedByCommandInInsertionOrder) {
    const auto t = PauliChannelTable::one_qubit(
        {3, 1, 3, 1}, {0, 0, 1, 2}, {{0.1, 0, 0}, {0.2, 0, 0}, {0.3, 0, 0}, {0.4, 0, 0}});
    ASSERT_EQ(after(t, 1).size(), 2u);
    EXPECT_DOUBLE_EQ(px(after(t, 1)[0]), 0.2);
    EXPECT_DOUBLE_EQ(px(after(t, 1)[1]), 0.4);
    ASSERT_EQ(after(t, 3).size(), 2u);
    EXPECT_DOUBLE_EQ(px(after(t, 3)[0]), 0.1);
    EXPECT_DOUBLE_EQ(px(after(t, 3)[1]), 0.3);
    EXPECT_TRUE(after(t, 0).empty());
    EXPECT_TRUE(after(t, 2).empty());
    EXPECT_TRUE(after(t, 99).empty());
}

TEST(PauliChannelTable, AllZeroRowsCountButNeverDraw) {
    const auto t = PauliChannelTable::one_qubit({0, 0}, {0, 1}, {{0, 0, 0}, {0, 0.5, 0}});
    EXPECT_EQ(t.size(), 2u);
    EXPECT_TRUE(t.active());
    ASSERT_EQ(after(t, 0).size(), 1u);
    EXPECT_EQ(after(t, 0)[0].qubits[0], 1u);

    const auto zero = PauliChannelTable::two_qubit({0}, {{{0, 1}}}, {std::array<double, 15>{}});
    EXPECT_EQ(zero.size(), 1u);
    EXPECT_FALSE(zero.active());
    EXPECT_TRUE(after(zero, 0).empty());
    EXPECT_FALSE(PauliChannelTable{}.active());
}

TEST(PauliChannelTable, SumKeepsLeftRowsFirst) {
    const auto a = PauliChannelTable::one_qubit({2, 0}, {0, 0}, {{0.1, 0, 0}, {0.2, 0, 0}});
    const auto b = PauliChannelTable::one_qubit({2, 2}, {1, 1}, {{0.3, 0, 0}, {0, 0, 0}});
    const auto ab = a + b;
    EXPECT_EQ(ab.size(), 4u);
    ASSERT_EQ(after(ab, 2).size(), 2u);
    EXPECT_DOUBLE_EQ(px(after(ab, 2)[0]), 0.1);
    EXPECT_DOUBLE_EQ(px(after(ab, 2)[1]), 0.3);
    const auto ba = b + a;
    EXPECT_DOUBLE_EQ(px(after(ba, 2)[0]), 0.3);
    EXPECT_DOUBLE_EQ(px(after(ba, 2)[1]), 0.1);
}

TEST(PauliChannelTable, BuildRejectsInvalidRows) {
    EXPECT_THROW(PauliChannelTable::one_qubit({0}, {0}, {{-0.1, 0, 0}}), std::invalid_argument);
    EXPECT_THROW(PauliChannelTable::one_qubit({0}, {0}, {{0.6, 0.5, 0}}), std::invalid_argument);
    EXPECT_THROW(PauliChannelTable::one_qubit({0}, {0}, {{std::nan(""), 0, 0}}),
                 std::invalid_argument);
    EXPECT_THROW(PauliChannelTable::one_qubit({0, 1}, {0}, {{0, 0, 0}}), std::invalid_argument);
    EXPECT_THROW(PauliChannelTable::two_qubit({0}, {{{1, 1}}}, {one_hot(0)}),
                 std::invalid_argument);
    EXPECT_NO_THROW(PauliChannelTable::one_qubit({0}, {0}, {{0.5, 0.5, 1e-13}}));
}

TEST(PauliChannelTable, ValidateChecksEveryRowAgainstTheCommands) {
    const std::vector<Command> cmds{Command(GateType::H, 0u), Command(GateType::Measure, 0u)};
    const auto zero_row = [](uint32_t c, uint32_t q) {
        return PauliChannelTable::one_qubit({c}, {q}, {{0, 0, 0}});
    };
    EXPECT_NO_THROW(zero_row(0, 1).validate(cmds, 2));
    EXPECT_THROW(zero_row(2, 0).validate(cmds, 2), std::invalid_argument);  // command range
    EXPECT_THROW(zero_row(0, 2).validate(cmds, 2), std::invalid_argument);  // qubit range
    EXPECT_THROW(zero_row(1, 0).validate(cmds, 2), std::invalid_argument);  // after Measure
}

TEST(PauliChannelTable, RowsFireAfterTheirCommand) {
    // A certain Z after the first H of H·H reads out as 1; placed before
    // that H (or after the second) it would leave the outcome 0.
    QarpSimulator sim;
    const std::vector<Command> hh{Command(GateType::H, 0u), Command(GateType::H, 0u)};
    const auto t = PauliChannelTable::one_qubit({0}, {0}, {{0, 0, 1.0}});
    const auto r = sim.run(hh, 1, 64, 7u, std::nullopt, &t);
    ASSERT_EQ(r.counts.size(), 1u);
    EXPECT_EQ(r.counts.at(1), 64);
    // Two-qubit row (X on qubits[0], Z on qubits[1]) = p[0b1101 - 1]; the Z
    // between the two H gates on qubit 1 reads out as a flip there.
    const std::vector<Command> cmds{Command(GateType::X, 0u), Command(GateType::H, 1u),
                                    Command(GateType::H, 1u)};
    const auto t2 = PauliChannelTable::two_qubit({1}, {{{0, 1}}}, {one_hot(0b1101 - 1)});
    const auto r2 = sim.run(cmds, 2, 64, 7u, std::nullopt, &t2);
    ASSERT_EQ(r2.counts.size(), 1u);
    EXPECT_EQ(r2.counts.at(0b10), 64);
}

TEST(PauliChannelTable, OffsetsRejectACommandBeyondTheList) {
    const auto t = PauliChannelTable::one_qubit({4}, {0}, {{0.1, 0, 0}});
    EXPECT_EQ(t.offsets(5).back(), 1u);
    EXPECT_THROW((void)t.offsets(4), std::out_of_range);
}

TEST(PauliChannelTable, BatchRunRejectsAWrongTableCount) {
    QarpSimulator sim;
    const std::vector<Command> cmds{Command(GateType::X, 0u)};
    const std::vector<std::unordered_map<std::string, double>> sets(3);
    const std::vector<PauliChannelTable> two(2);
    EXPECT_THROW((void)sim.batch_run(cmds, 1, 8, sets, 1u, two), std::invalid_argument);
    const std::vector<PauliChannelTable> one(1);
    EXPECT_EQ(sim.batch_run(cmds, 1, 8, sets, 1u, one).size(), 3u);
}

TEST(PauliChannelTable, ARowOnASkippedConditionalCommandDoesNotFire) {
    // The cbit register starts at 0, so a command conditioned on cbit 0 == 1
    // is skipped; its certain X row must be skipped with it.  The trailing
    // Measure (no row) gives the register width.
    QarpSimulator sim;
    Command x(GateType::X, 0u);
    x.condition_bits.push_back(0);
    x.condition_values.push_back(true);
    Command m(GateType::Measure, 1u);
    m.cbits.push_back(0);
    const std::vector<Command> cmds{x, m};
    const auto t = PauliChannelTable::one_qubit({0}, {0}, {{1.0, 0, 0}});
    const auto r = sim.run(cmds, 2, 64, 3u, std::nullopt, &t);
    ASSERT_EQ(r.counts.size(), 1u);
    EXPECT_EQ(r.counts.at(0), 64);
}
