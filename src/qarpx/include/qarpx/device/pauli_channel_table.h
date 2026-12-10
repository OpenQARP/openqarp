#pragma once

#include "../core/command.h"
#include "noise_model.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qarpx {

/// One row of a `PauliChannelTable`: after command `command` is applied,
/// draw `channel` on `qubits`.
struct PauliChannelRow {
    uint32_t              command = 0;
    std::vector<uint32_t> qubits;   // one qubit, or two distinct qubits
    Channel               channel;  // PauliChannel for one qubit, PauliChannel2q for two
};

/// Per-run Pauli channels attached to positions of a command list: a row
/// fires after the command it names, after that command's `NoiseModel`
/// channel, and draws from the shot's own RNG exactly as a `NoiseModel`
/// channel of the same kind.  An active table puts `QarpSimulator::run` on
/// the trajectory path.
class PauliChannelTable {
public:
    PauliChannelTable() = default;

    /// One-qubit rows (command[k], qubit[k], (p_x, p_y, p_z)[k]).  Throws
    /// std::invalid_argument on unequal lengths or invalid probabilities.
    static PauliChannelTable one_qubit(const std::vector<uint32_t>&             command,
                                       const std::vector<uint32_t>&             qubit,
                                       const std::vector<std::array<double, 3>>& probs);

    /// Two-qubit rows; probs[k] in `PauliChannel2q` order.  Also throws on
    /// equal qubits within a row.
    static PauliChannelTable two_qubit(const std::vector<uint32_t>&                 command,
                                       const std::vector<std::array<uint32_t, 2>>&  qubits,
                                       const std::vector<std::array<double, 15>>&   probs);

    /// Rows of `*this` precede rows of `other` after each command.
    [[nodiscard]] PauliChannelTable operator+(const PauliChannelTable& other) const;

    /// Every row, all-zero rows included.
    [[nodiscard]] std::size_t size() const { return rows_.size() + inert_.size(); }

    /// At least one row with a non-zero probability.
    [[nodiscard]] bool active() const { return !rows_.empty(); }

    /// Checks every row against the command list it will run with: command in
    /// range, qubits below `n_qubits`, and not after a `Measure` or a branch
    /// marker.  Throws std::invalid_argument naming the row.
    void validate(const std::vector<Command>& commands, int n_qubits) const;

    /// Rows with a non-zero probability, sorted by command; rows of one
    /// command keep their insertion order.
    [[nodiscard]] std::span<const PauliChannelRow> rows() const { return rows_; }

    /// CSR offsets over `rows()`: the rows after command i are
    /// rows()[offsets[i], offsets[i + 1]).  Call after `validate` against a
    /// list of `n_commands` commands, which bounds every row's command index.
    [[nodiscard]] std::vector<std::size_t> offsets(std::size_t n_commands) const;

private:
    void append(std::vector<PauliChannelRow> rows);

    // `rows_` holds the drawable rows stable-sorted by command; all-zero rows
    // sit in `inert_` so they are validated but never draw from the RNG.
    std::vector<PauliChannelRow> rows_;
    std::vector<PauliChannelRow> inert_;
};

}  // namespace qarpx
