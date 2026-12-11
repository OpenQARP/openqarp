#include "qarpx/device/pauli_channel_table.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace qarpx {

namespace {

std::string describe(const PauliChannelRow& row) {
    std::string s = "PauliChannelTable row (command " + std::to_string(row.command) + ", qubits [";
    for (std::size_t k = 0; k < row.qubits.size(); ++k)
        s += (k ? ", " : "") + std::to_string(row.qubits[k]);
    return s + "])";
}

template <std::size_t N>
bool check_probs(const std::array<double, N>& p, const PauliChannelRow& row) {
    double sum = 0.0;
    bool nonzero = false;
    for (const double x : p) {
        if (!std::isfinite(x) || x < 0.0)
            throw std::invalid_argument(describe(row) + ": probabilities must be finite and >= 0");
        sum += x;
        nonzero = nonzero || x > 0.0;
    }
    if (sum > 1.0 + 1e-12)
        throw std::invalid_argument(describe(row) + ": probabilities sum to "
                                    + std::to_string(sum) + " > 1");
    return nonzero;
}

void check_lengths(std::size_t a, std::size_t b, std::size_t c) {
    if (a != b || a != c)
        throw std::invalid_argument("PauliChannelTable: command, qubit and probs lengths differ ("
                                    + std::to_string(a) + ", " + std::to_string(b) + ", "
                                    + std::to_string(c) + ")");
}

bool by_command(const PauliChannelRow& a, const PauliChannelRow& b) {
    return a.command < b.command;
}

}  // namespace

PauliChannelTable PauliChannelTable::one_qubit(const std::vector<uint32_t>&             command,
                                               const std::vector<uint32_t>&             qubit,
                                               const std::vector<std::array<double, 3>>& probs) {
    check_lengths(command.size(), qubit.size(), probs.size());
    std::vector<PauliChannelRow> rows;
    rows.reserve(command.size());
    for (std::size_t k = 0; k < command.size(); ++k) {
        const auto& p = probs[k];
        rows.push_back({command[k], {qubit[k]}, PauliChannel{p[0], p[1], p[2]}});
    }
    PauliChannelTable t;
    t.append(std::move(rows));
    return t;
}

PauliChannelTable PauliChannelTable::two_qubit(const std::vector<uint32_t>&                command,
                                               const std::vector<std::array<uint32_t, 2>>& qubits,
                                               const std::vector<std::array<double, 15>>&  probs) {
    check_lengths(command.size(), qubits.size(), probs.size());
    std::vector<PauliChannelRow> rows;
    rows.reserve(command.size());
    for (std::size_t k = 0; k < command.size(); ++k) {
        PauliChannelRow row{command[k], {qubits[k][0], qubits[k][1]}, PauliChannel2q{probs[k]}};
        if (row.qubits[0] == row.qubits[1])
            throw std::invalid_argument(describe(row) + ": the two qubits must differ");
        rows.push_back(std::move(row));
    }
    PauliChannelTable t;
    t.append(std::move(rows));
    return t;
}

void PauliChannelTable::append(std::vector<PauliChannelRow> rows) {
    for (auto& row : rows) {
        const bool drawable = std::visit(
            [&row](const auto& ch) -> bool {
                using T = std::decay_t<decltype(ch)>;
                if constexpr (std::is_same_v<T, PauliChannel>)
                    return check_probs(std::array<double, 3>{ch.p_x, ch.p_y, ch.p_z}, row);
                else if constexpr (std::is_same_v<T, PauliChannel2q>)
                    return check_probs(ch.p, row);
                else
                    throw std::logic_error("PauliChannelTable: rows hold Pauli channels only");
            },
            row.channel);
        (drawable ? rows_ : inert_).push_back(std::move(row));
    }
    // Stable, so rows of one command keep their insertion order.
    std::stable_sort(rows_.begin(), rows_.end(), by_command);
}

PauliChannelTable PauliChannelTable::operator+(const PauliChannelTable& other) const {
    PauliChannelTable t = *this;
    t.inert_.insert(t.inert_.end(), other.inert_.begin(), other.inert_.end());
    t.append(other.rows_);
    return t;
}

void PauliChannelTable::validate(const std::vector<Command>& commands, int n_qubits) const {
    auto check = [&](const PauliChannelRow& row) {
        if (row.command >= commands.size())
            throw std::invalid_argument(describe(row) + ": command index out of range for "
                                        + std::to_string(commands.size()) + " commands");
        for (const uint32_t q : row.qubits)
            if (n_qubits < 0 || q >= static_cast<uint32_t>(n_qubits))
                throw std::invalid_argument(describe(row) + ": qubit out of range for "
                                            + std::to_string(n_qubits) + " qubits");
        switch (commands[row.command].gate) {
            case GateType::Measure:
                // The flip would reach the counts bit but not the recorded cbit.
                throw std::invalid_argument(describe(row) + ": a row may not follow a Measure");
            case GateType::BranchBegin:
            case GateType::BranchElse:
            case GateType::BranchEnd:
                throw std::invalid_argument(describe(row)
                                            + ": a row may not follow a branch marker");
            default:
                break;
        }
    };
    for (const auto& row : rows_) check(row);
    for (const auto& row : inert_) check(row);
}

std::vector<std::size_t> PauliChannelTable::offsets(std::size_t n_commands) const {
    std::vector<std::size_t> off(n_commands + 1, 0);
    for (const auto& row : rows_) {
        if (row.command >= n_commands)
            throw std::out_of_range(describe(row) + ": command index out of range for "
                                    + std::to_string(n_commands) + " commands");
        ++off[row.command + 1];
    }
    for (std::size_t i = 0; i < n_commands; ++i) off[i + 1] += off[i];
    return off;
}

}  // namespace qarpx
