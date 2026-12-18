#include "qarpx/simulator/program.h"

#include "qarpx/parallel/thread_pool.h"
#include "qarpx/simulator/dense_kernel.h"
#include "qarpx/simulator/qarp_simulator.h"

#include <csim/utility.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <deque>
#include <exception>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qarpx {

namespace {

// Same fork gate as the csim kernels and apply_dense_block: OMPutil forks a
// team only from QULACS_PARALLEL_NQUBIT_THRESHOLD.
constexpr unsigned kParallelThreshold = 13;

// Widest register a table may span: 2^26 entries is 512 MB of uint64.
constexpr std::size_t kMaxTableQubits = 26;

// Widest local unitary: 4^12 amplitudes is 256 MB.
constexpr std::size_t kMaxUnitaryQubits = 12;

using cd = std::complex<double>;

void check_distinct(const std::vector<uint32_t>& qubits, const char* what) {
    std::vector<uint32_t> s(qubits);
    std::sort(s.begin(), s.end());
    if (std::adjacent_find(s.begin(), s.end()) != s.end())
        throw std::invalid_argument(std::string(what) + ": qubits must be distinct");
}

uint64_t qubit_mask(const std::vector<uint32_t>& qubits) {
    uint64_t m = 0;
    for (auto q : qubits) m |= uint64_t{1} << q;
    return m;
}

// Local index of `i` over `qubits` (local bit b ↔ qubits[b]).
inline uint64_t extract_bits(uint64_t i, const uint32_t* qubits, std::size_t k) {
    uint64_t l = 0;
    for (std::size_t b = 0; b < k; ++b) l |= ((i >> qubits[b]) & 1) << b;
    return l;
}

inline uint64_t deposit_bits(uint64_t l, const uint32_t* qubits, std::size_t k) {
    uint64_t i = 0;
    for (std::size_t b = 0; b < k; ++b) i |= ((l >> b) & 1) << qubits[b];
    return i;
}

// One classical step: flip `target`, or swap `target` with `other`, wherever
// every bit of `controls` is set.
struct ClassicalStep {
    uint64_t controls = 0;
    uint32_t target   = 0;
    uint32_t other    = 0;
    bool     swap     = false;
};

// The classical steps of `local`, or nullopt when a command is not a
// basis-state permutation with trivial phase.  Reads gate types only, so a
// stream that is not classical costs no table.
std::optional<std::vector<ClassicalStep>> classical_steps(const std::vector<Command>& local) {
    std::vector<ClassicalStep> steps;
    steps.reserve(local.size());
    for (std::size_t i = 0; i < local.size(); ++i) {
        const Command& c = local[i];
        switch (c.gate) {
            case GateType::Barrier:
            case GateType::Id:
                break;
            case GateType::X:
                steps.push_back({0, c.qubits[0], 0, false});
                break;
            case GateType::CX:
                steps.push_back({uint64_t{1} << c.qubits[0], c.qubits[1], 0, false});
                break;
            case GateType::CCX:
                steps.push_back({(uint64_t{1} << c.qubits[0]) | (uint64_t{1} << c.qubits[1]),
                                 c.qubits[2], 0, false});
                break;
            case GateType::SWAP:
                steps.push_back({0, c.qubits[0], c.qubits[1], true});
                break;
            case GateType::CSWAP:
                steps.push_back({uint64_t{1} << c.qubits[0], c.qubits[1], c.qubits[2], true});
                break;
            case GateType::H: {
                // `mcx` emits H(t) · MCZ(controls…, t) · H(t) — a multi-controlled X.
                if (i + 2 >= local.size()) return std::nullopt;
                const Command& mcz = local[i + 1];
                const Command& h2  = local[i + 2];
                const uint32_t t   = c.qubits[0];
                if (mcz.gate != GateType::MCZ || h2.gate != GateType::H
                        || h2.qubits[0] != t || mcz.qubits.empty()
                        || mcz.qubits[mcz.qubits.size() - 1] != t)
                    return std::nullopt;
                uint64_t ctrl = 0;
                for (std::size_t q = 0; q + 1 < mcz.qubits.size(); ++q)
                    ctrl |= uint64_t{1} << mcz.qubits[q];
                steps.push_back({ctrl, t, 0, false});
                i += 2;
                break;
            }
            default:
                return std::nullopt;
        }
    }
    return steps;
}

std::optional<std::vector<uint64_t>> classical_table(
    const std::vector<Command>& local, std::size_t k) {
    const auto steps = classical_steps(local);
    if (!steps) return std::nullopt;
    const uint64_t n = uint64_t{1} << k;
    std::vector<uint64_t> table(n);
    for (uint64_t x = 0; x < n; ++x) {
        uint64_t v = x;
        for (const auto& s : *steps) {
            if ((v & s.controls) != s.controls) continue;
            if (!s.swap) {
                v ^= uint64_t{1} << s.target;
            } else if (((v >> s.target) & 1) != ((v >> s.other) & 1)) {
                v ^= (uint64_t{1} << s.target) | (uint64_t{1} << s.other);
            }
        }
        table[x] = v;
    }
    return table;
}

// A command as the restriction needs it: its local unitary (absent for MCZ),
// the qubits it may change, and whether it is a classical permutation gate.
struct GateView {
    const Command*   cmd = nullptr;
    Eigen::MatrixXcd unitary;
    uint64_t         changes   = 0;  // bit b: couples states differing in qubits[b]
    bool             classical = false;
};

// Largest matrix entry read as zero when classifying which qubits a gate
// couples; restricted_table lowers it for a tight tolerance.
constexpr double kZero = 1e-14;

bool is_classical_gate(GateType g) {
    switch (g) {
        case GateType::X: case GateType::CX: case GateType::CCX:
        case GateType::SWAP: case GateType::CSWAP:
            return true;
        default:
            return false;
    }
}

// A classical gate applied to the integer `v` (bit q ↔ qubit q).
uint64_t apply_classical(const Command& c, uint64_t v) {
    auto bit = [&](uint32_t q) { return (v >> q) & 1; };
    auto swap_bits = [&](uint32_t a, uint32_t b) {
        if (bit(a) != bit(b)) v ^= (uint64_t{1} << a) | (uint64_t{1} << b);
    };
    const auto& q = c.qubits;
    switch (c.gate) {
        case GateType::X:     v ^= uint64_t{1} << q[0]; break;
        case GateType::CX:    if (bit(q[0])) v ^= uint64_t{1} << q[1]; break;
        case GateType::CCX:   if (bit(q[0]) && bit(q[1])) v ^= uint64_t{1} << q[2]; break;
        case GateType::SWAP:  swap_bits(q[0], q[1]); break;
        case GateType::CSWAP: if (bit(q[0])) swap_bits(q[1], q[2]); break;
        default: break;
    }
    return v;
}

// A run of commands touching no fixed qubit (remapped onto the rest), or one
// command that touches a fixed qubit.
struct Op {
    bool                 dependent = false;
    std::size_t          gate      = 0;   // dependent: index into `gates`
    std::vector<Command> commands;        // independent: remapped run
};

// Dependent ops sliced once per distinct fixed-qubit value.  Ops that only
// move `cur` or only multiply the phase stay out of an assignment's key, so
// assignments differing only there share a reduced stream.
class Slicer {
public:
    // Key entry of an `MCZ` whose fixed qubits are not all 1.
    static constexpr uint32_t kSkip = UINT32_MAX;

    Slicer(const std::vector<GateView>& gates, const std::vector<Op>& ops,
           const std::vector<uint8_t>& is_rest, const std::vector<uint32_t>& rest_index)
        : gates_(gates), ops_(ops) {
        entries_.resize(ops.size());
        for (std::size_t i = 0; i < ops.size(); ++i) {
            if (!ops[i].dependent) continue;
            Entry& e        = entries_[i];
            const auto& g   = gates[ops[i].gate];
            const auto& qs  = g.cmd->qubits;
            bool touches_rest = false;
            for (std::size_t b = 0; b < qs.size(); ++b) {
                if (is_rest[qs[b]]) {
                    touches_rest = true;
                    e.live.push_back(rest_index[qs[b]]);
                    e.live_pos.push_back(b);
                } else {
                    e.fixed_pos.push_back(b);
                }
            }
            e.kind = g.classical && !touches_rest ? Kind::Cur
                   : g.cmd->gate == GateType::MCZ ? Kind::Mcz
                                                  : Kind::Slice;
            e.keyed = touches_rest;
            if (e.kind == Kind::Slice) {
                e.ids.assign(std::size_t{1} << e.fixed_pos.size(), kUnset);
                if (!e.keyed) e.phases.resize(e.ids.size());
            } else if (e.kind == Kind::Mcz && e.keyed) {
                Command active = e.live.size() == 1 ? Command(GateType::Z, e.live[0])
                                                    : Command(GateType::MCZ, e.live);
                e.ids.assign(1, static_cast<uint32_t>(variants_.size()));
                variants_.push_back(std::move(active));
            }
        }
    }

    // Walks `start` through the dependent ops and returns the tracked value.
    // Appends one id per keyed op to `key` and multiplies `phase` by the
    // phase-only ops, when given.  Serial: it fills the slice cache.
    uint64_t walk(uint64_t start, std::vector<uint32_t>* key, cd* phase = nullptr) {
        uint64_t cur = start;
        for (std::size_t i = 0; i < ops_.size(); ++i) {
            if (!ops_[i].dependent) continue;
            Entry&          e   = entries_[i];
            const Command&  cmd = *gates_[ops_[i].gate].cmd;
            if (e.kind == Kind::Cur) {
                cur = apply_classical(cmd, cur);
                continue;
            }
            uint64_t base = 0;  // fixed bits, compacted
            for (std::size_t j = 0; j < e.fixed_pos.size(); ++j)
                base |= ((cur >> cmd.qubits[e.fixed_pos[j]]) & 1) << j;
            if (e.kind == Kind::Mcz) {
                // −1 exactly where every qubit is 1: the fixed ones must read 1.
                const bool active = base == (uint64_t{1} << e.fixed_pos.size()) - 1;
                if (e.keyed) {
                    if (key) key->push_back(active ? e.ids[0] : kSkip);
                } else if (active && phase) {
                    *phase = -*phase;
                }
                continue;
            }
            if (e.ids[base] == kUnset) slice(e, gates_[ops_[i].gate].unitary, base);
            if (e.keyed) {
                if (key) key->push_back(e.ids[base]);
            } else if (phase) {
                *phase *= e.phases[base];
            }
        }
        return cur;
    }

    // The reduced stream for `key`, in op order: independent runs and the
    // keyed variants.  Read-only, so work items may share the slicer.
    std::vector<const Command*> stream(const uint32_t* key) const {
        std::vector<const Command*> out;
        std::size_t j = 0;
        for (std::size_t i = 0; i < ops_.size(); ++i) {
            if (!ops_[i].dependent) {
                for (const auto& c : ops_[i].commands) out.push_back(&c);
                continue;
            }
            if (!entries_[i].keyed) continue;
            const uint32_t id = key[j++];
            if (id != kSkip) out.push_back(&variants_[id]);
        }
        return out;
    }

private:
    enum class Kind { Cur, Mcz, Slice };
    static constexpr uint32_t kUnset = UINT32_MAX - 1;

    struct Entry {
        Kind                     kind  = Kind::Slice;
        bool                     keyed = false;
        SmallVector<uint32_t, 2> live;       // rest-local qubits
        std::vector<std::size_t> live_pos;   // their positions in the command
        std::vector<std::size_t> fixed_pos;
        std::vector<uint32_t>    ids;        // per compacted base: variant id
        std::vector<cd>          phases;     // per compacted base: unkeyed slices
        std::vector<uint32_t>    distinct;   // this op's variant ids
    };

    // The op's unitary restricted to the fixed bits `base` (compacted).
    void slice(Entry& e, const Eigen::MatrixXcd& unitary, uint64_t base) {
        uint64_t spread = 0;  // base at the fixed positions of the command
        for (std::size_t j = 0; j < e.fixed_pos.size(); ++j)
            spread |= ((base >> j) & 1) << e.fixed_pos[j];
        const Eigen::Index d = Eigen::Index{1} << e.live_pos.size();
        Eigen::MatrixXcd sub(d, d);
        for (Eigen::Index row = 0; row < d; ++row)
            for (Eigen::Index c = 0; c < d; ++c) {
                uint64_t rr = spread, cc = spread;
                for (std::size_t j = 0; j < e.live_pos.size(); ++j) {
                    rr |= ((static_cast<uint64_t>(row) >> j) & 1) << e.live_pos[j];
                    cc |= ((static_cast<uint64_t>(c) >> j) & 1) << e.live_pos[j];
                }
                sub(row, c) = unitary(static_cast<Eigen::Index>(rr), static_cast<Eigen::Index>(cc));
            }
        if (!e.keyed) {
            e.phases[base] = sub(0, 0);
            e.ids[base]    = 0;
            return;
        }
        for (auto id : e.distinct)
            if (*variants_[id].unitary == sub) {
                e.ids[base] = id;
                return;
            }
        Command custom(GateType::Custom, e.live);
        custom.unitary = std::make_shared<const Eigen::MatrixXcd>(std::move(sub));
        e.ids[base] = static_cast<uint32_t>(variants_.size());
        e.distinct.push_back(e.ids[base]);
        variants_.push_back(std::move(custom));
    }

    const std::vector<GateView>& gates_;
    const std::vector<Op>&       ops_;
    std::vector<Entry>           entries_;
    std::deque<Command>          variants_;
};

}  // namespace

namespace detail {

// "Fixed" qubits (only ever a control, a phase partner, or moved classically
// among themselves) are enumerated; the rest is simulated column by column,
// once per distinct sliced stream.
std::optional<std::vector<uint64_t>> restricted_table(
    const std::vector<Command>& local, std::size_t k,
    uint32_t max_rest, uint32_t max_work_log2, uint64_t* work, unsigned team, double tolerance) {
    const QarpSimulator sim;
    std::vector<GateView> gates;
    cd                    global_phase{1.0, 0.0};
    // A coupling read as zero is never simulated, so it escapes the checks
    // below: spread over the gates, the dropped entries stay within `tolerance`.
    const double zero =
        std::min(kZero, tolerance / static_cast<double>(std::max<std::size_t>(local.size(), 1)));
    for (const auto& c : local) {
        if (c.gate == GateType::Barrier || c.gate == GateType::Id) continue;
        if (c.gate == GateType::GPhase) {
            global_phase *= std::polar(1.0, c.params[0].value());
            continue;
        }
        GateView g;
        g.cmd       = &c;
        g.classical = is_classical_gate(c.gate);
        const std::size_t q = c.qubits.size();
        if (c.gate != GateType::MCZ) {
            if (q == 0 || q > kMaxDenseBlockQubits) return std::nullopt;
            g.unitary = sim.local_unitary(c);
            for (std::size_t b = 0; b < q; ++b) {
                bool couples = false;
                for (Eigen::Index r = 0; !couples && r < g.unitary.rows(); ++r)
                    for (Eigen::Index col = 0; col < g.unitary.cols(); ++col)
                        if ((((r ^ col) >> b) & 1) && std::abs(g.unitary(r, col)) > zero) {
                            couples = true;
                            break;
                        }
                if (couples) g.changes |= uint64_t{1} << b;
            }
        }
        gates.push_back(std::move(g));
    }

    // Rest: changed by a non-classical gate, or by a classical gate that
    // also reads a rest qubit (closure).
    std::vector<uint8_t> is_rest(k, 0);
    for (const auto& g : gates)
        if (!g.classical)
            for (std::size_t b = 0; b < g.cmd->qubits.size(); ++b)
                if ((g.changes >> b) & 1) is_rest[g.cmd->qubits[b]] = 1;
    for (bool grew = true; grew;) {
        grew = false;
        for (const auto& g : gates) {
            if (!g.classical) continue;
            bool reads_rest = false;
            for (auto q : g.cmd->qubits) reads_rest |= is_rest[q] != 0;
            if (!reads_rest) continue;
            for (std::size_t b = 0; b < g.cmd->qubits.size(); ++b)
                if (((g.changes >> b) & 1) && !is_rest[g.cmd->qubits[b]]) {
                    is_rest[g.cmd->qubits[b]] = 1;
                    grew = true;
                }
        }
    }
    std::vector<uint32_t> fixed, rest;
    std::vector<uint32_t> rest_index(k, UINT32_MAX);
    for (uint32_t q = 0; q < k; ++q) {
        if (is_rest[q]) {
            rest_index[q] = static_cast<uint32_t>(rest.size());
            rest.push_back(q);
        } else {
            fixed.push_back(q);
        }
    }
    if (rest.size() > max_rest) return std::nullopt;
    const uint64_t R = uint64_t{1} << rest.size();

    // Commands touching no fixed qubit, remapped once; a run of them longer
    // than one dense pass on the rest costs is compressed into that pass.
    std::vector<Op> ops;
    for (std::size_t i = 0; i < gates.size(); ++i) {
        bool dependent = false;
        for (auto q : gates[i].cmd->qubits) dependent |= !is_rest[q];
        if (dependent) {
            ops.push_back(Op{true, i, {}});
            continue;
        }
        if (ops.empty() || ops.back().dependent) ops.push_back(Op{false, 0, {}});
        ops.back().commands.push_back(gates[i].cmd->remap_qubits(rest_index));
    }
    std::vector<cd> column(R);
    double units = 0.0;  // per column: amplitude sweeps of length R
    for (auto& op : ops) {
        if (op.dependent) { units += 1.0; continue; }
        if (rest.size() <= kMaxDenseBlockQubits && static_cast<double>(op.commands.size()) > static_cast<double>(R)) {
            Eigen::MatrixXcd seg(static_cast<Eigen::Index>(R), static_cast<Eigen::Index>(R));
            for (uint64_t c = 0; c < R; ++c) {
                std::fill(column.begin(), column.end(), cd{0.0, 0.0});
                column[c] = {1.0, 0.0};
                for (const auto& cmd : op.commands) sim.apply_command(cmd, column.data(), R);
                for (uint64_t row = 0; row < R; ++row)
                    seg(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(c)) = column[row];
            }
            SmallVector<uint32_t, 2> all;
            for (uint32_t b = 0; b < rest.size(); ++b) all.push_back(b);
            Command dense(GateType::Custom, std::move(all));
            dense.unitary = std::make_shared<const Eigen::MatrixXcd>(std::move(seg));
            op.commands.assign(1, std::move(dense));
            units += static_cast<double>(R);
        } else {
            units += static_cast<double>(op.commands.size());
        }
    }
    // Work: groups × R columns × `units` sweeps of R amplitudes.  One group
    // is the least, so a span over the bound with one is rejected unenumerated.
    const double per_group = units * static_cast<double>(R) * static_cast<double>(R);
    const double bound     = std::ldexp(static_cast<double>(std::max<std::size_t>(local.size(), 1)),
                                        static_cast<int>(max_work_log2));
    if (per_group > bound) return std::nullopt;

    Slicer        slicer(gates, ops, is_rest, rest_index);
    const uint64_t n_fixed = uint64_t{1} << fixed.size();

    // Pass 1: each assignment's variant sequence, grouped by equality.  Every
    // key has one id per keyed op, so the keys sit in one array at a stride.
    std::vector<uint32_t>                                 group_of(n_fixed);
    std::vector<uint32_t>                                 keys;
    std::unordered_multimap<uint64_t, uint32_t>           by_hash;
    std::vector<uint32_t>                                 key;
    std::size_t                                           n_groups = 0;
    std::size_t                                           stride   = 0;
    for (uint64_t a = 0; a < n_fixed; ++a) {
        key.clear();
        slicer.walk(deposit_bits(a, fixed.data(), fixed.size()), &key);
        stride = key.size();
        uint64_t h = 0xcbf29ce484222325ULL;
        for (auto id : key) h = (h ^ id) * 0x100000001b3ULL;
        uint32_t g = UINT32_MAX;
        for (auto [it, end] = by_hash.equal_range(h); it != end; ++it)
            if (std::equal(key.begin(), key.end(), keys.begin() + it->second * stride)) {
                g = it->second;
                break;
            }
        if (g == UINT32_MAX) {
            g = static_cast<uint32_t>(n_groups++);
            keys.insert(keys.end(), key.begin(), key.end());
            by_hash.emplace(h, g);
            if (static_cast<double>(n_groups) * per_group > bound) return std::nullopt;
        }
        group_of[a] = g;
    }
    if (work) *work = n_groups;

    // Pass 2: per group, each column's row y(x) and amplitude col[y(x)], the
    // off-entries checked against 0.  Work items are (group, column slab).
    const unsigned T = team ? team : static_cast<unsigned>(configured_thread_count());
    const bool parallel = T > 1 && R * R >= (uint64_t{1} << kParallelNQubitThreshold);
    uint64_t S = 1;
    if (parallel) {
        const uint64_t want = (T + n_groups - 1) / n_groups;
        while (S < want && S < R) S <<= 1;
    }
    const uint64_t width = R / S;  // columns per slab
    std::vector<uint32_t> rows(n_groups * R);
    std::vector<cd>       peaks(n_groups * R);
    std::atomic<bool>     failed{false};
    std::exception_ptr    failure;
    const int64_t         items = static_cast<int64_t>(n_groups * S);

    auto run_item = [&](int64_t item) {
        const std::size_t g     = static_cast<std::size_t>(item) / S;
        const uint64_t    first = (static_cast<uint64_t>(item) % S) * width;
        const auto        stream = slicer.stream(keys.data() + g * stride);
        // Entry (row, x) at row + R·(x − first): a gate on rest qubit j
        // (< |rest|) acts on every column of the slab in one dispatch.
        std::vector<cd> slab(R * width, cd{0.0, 0.0});
        for (uint64_t x = 0; x < width; ++x) slab[first + x + R * x] = {1.0, 0.0};
        for (const Command* c : stream) {
            if (failed.load(std::memory_order_relaxed)) return;
            sim.apply_command(*c, slab.data(), R * width);
        }
        for (uint64_t x = 0; x < width; ++x) {
            const cd* col  = slab.data() + R * x;
            uint64_t  y    = 0;
            double    best = -1.0;
            for (uint64_t j = 0; j < R; ++j) {
                const double m = std::norm(col[j]);
                if (m > best) { best = m; y = j; }
            }
            for (uint64_t j = 0; j < R; ++j)
                if (j != y && std::abs(col[j]) > tolerance) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
            rows[g * R + first + x]  = static_cast<uint32_t>(y);
            peaks[g * R + first + x] = col[y];
        }
    };

#ifdef _OPENMP
    if (parallel) {
#pragma omp parallel for num_threads(static_cast<int>(T)) schedule(dynamic, 1)
        for (int64_t item = 0; item < items; ++item) {
            try {
                run_item(item);
            } catch (...) {
#pragma omp critical(qarpx_derivation_failure)
                if (!failure) failure = std::current_exception();
                failed.store(true, std::memory_order_relaxed);
            }
        }
    } else
#endif
    {
        for (int64_t item = 0; item < items && !failed.load(); ++item) run_item(item);
    }
    if (failure) std::rethrow_exception(failure);
    if (failed.load()) return std::nullopt;

    // A group's columns span its slabs: collisions are checked per group.
    std::vector<uint8_t> hit(R);
    for (std::size_t g = 0; g < n_groups; ++g) {
        std::fill(hit.begin(), hit.end(), 0);
        for (uint64_t x = 0; x < R; ++x) {
            const uint64_t y = rows[g * R + x];
            if (hit[y]) return std::nullopt;
            hit[y] = 1;
        }
    }

    // Pass 3: each assignment's own phase against its group's amplitudes,
    // then the table.
    std::vector<uint64_t> table(uint64_t{1} << k);
    for (uint64_t a = 0; a < n_fixed; ++a) {
        const uint64_t start = deposit_bits(a, fixed.data(), fixed.size());
        cd             phase = global_phase;
        const uint64_t cur   = slicer.walk(start, nullptr, &phase);
        const std::size_t g  = group_of[a];
        for (uint64_t x = 0; x < R; ++x) {
            if (std::abs(peaks[g * R + x] * phase - cd{1.0, 0.0}) > tolerance)
                return std::nullopt;
            table[start | deposit_bits(x, rest.data(), rest.size())] =
                cur | deposit_bits(rows[g * R + x], rest.data(), rest.size());
        }
    }
    return table;
}

}  // namespace detail

namespace {

// `commands` remapped onto [0, |qubits|), or nullopt if any command is
// parametric, conditioned, non-unitary, or touches a qubit outside `qubits`.
std::optional<std::vector<Command>> to_local(const std::vector<Command>&  commands,
                                             const std::vector<uint32_t>& qubits) {
    uint32_t top = 0;
    for (const auto& c : commands)
        for (auto q : c.qubits) top = std::max(top, q + 1);
    for (auto q : qubits) top = std::max(top, q + 1);
    constexpr uint32_t kAbsent = UINT32_MAX;
    std::vector<uint32_t> map(top, kAbsent);
    for (std::size_t b = 0; b < qubits.size(); ++b) map[qubits[b]] = static_cast<uint32_t>(b);

    std::vector<Command> local;
    local.reserve(commands.size());
    for (const auto& c : commands) {
        if (c.is_parametric() || !c.condition_bits.empty() || !c.cbits.empty())
            return std::nullopt;
        switch (c.gate) {
            case GateType::Measure: case GateType::Reset:
            case GateType::BranchBegin: case GateType::BranchElse: case GateType::BranchEnd:
                return std::nullopt;
            default:
                break;
        }
        for (auto q : c.qubits)
            if (map[q] == kAbsent) return std::nullopt;
        local.push_back(c.remap_qubits(map));
    }
    return local;
}

// `second ∘ first` on the union of their qubits (ascending), or nullopt
// when the union exceeds the table cap.
std::optional<PermutationKernel> compose(const PermutationKernel& first,
                                         const PermutationKernel& second) {
    std::vector<uint32_t> uni(first.qubits);
    uni.insert(uni.end(), second.qubits.begin(), second.qubits.end());
    std::sort(uni.begin(), uni.end());
    uni.erase(std::unique(uni.begin(), uni.end()), uni.end());
    if (uni.size() > kMaxTableQubits) return std::nullopt;

    auto local_positions = [&](const std::vector<uint32_t>& qs) {
        std::vector<uint32_t> pos(qs.size());
        for (std::size_t b = 0; b < qs.size(); ++b)
            pos[b] = static_cast<uint32_t>(
                std::lower_bound(uni.begin(), uni.end(), qs[b]) - uni.begin());
        return pos;
    };
    const auto p1 = local_positions(first.qubits);
    const auto p2 = local_positions(second.qubits);
    const uint64_t keep1 = ~qubit_mask(p1), keep2 = ~qubit_mask(p2);

    const uint64_t n = uint64_t{1} << uni.size();
    std::vector<uint64_t> table(n);
#ifdef _OPENMP
    OMPutil::get_inst().set_qulacs_num_threads(static_cast<ITYPE>(n), kParallelThreshold);
#pragma omp parallel for schedule(static)
#endif
    for (int64_t s = 0; s < static_cast<int64_t>(n); ++s) {
        uint64_t x = static_cast<uint64_t>(s);
        x = (x & keep1) | deposit_bits(first.table[extract_bits(x, p1.data(), p1.size())],
                                       p1.data(), p1.size());
        x = (x & keep2) | deposit_bits(second.table[extract_bits(x, p2.data(), p2.size())],
                                       p2.data(), p2.size());
        table[static_cast<uint64_t>(s)] = x;
    }
#ifdef _OPENMP
    OMPutil::get_inst().reset_qulacs_num_threads();
#endif
    return PermutationKernel{std::move(uni), std::move(table)};
}

inline void mix(uint64_t& h, uint64_t v) {
    // FNV-1a over the 8 bytes of v.
    for (int b = 0; b < 8; ++b) {
        h ^= (v >> (8 * b)) & 0xff;
        h *= 0x100000001b3ULL;
    }
}

}  // namespace

// ── Program ──────────────────────────────────────────────────────────────────

void Program::add_gates(std::vector<Command> commands) {
    kernels_.emplace_back(GatesKernel{std::move(commands)});
}

void Program::add_permutation(std::vector<uint32_t> qubits, std::vector<uint64_t> table) {
    check_distinct(qubits, "add_permutation");
    if (qubits.empty() || qubits.size() > kMaxTableQubits)
        throw std::invalid_argument("add_permutation: 1.." + std::to_string(kMaxTableQubits)
                                    + " qubits required");
    const uint64_t n = uint64_t{1} << qubits.size();
    if (table.size() != n)
        throw std::invalid_argument("add_permutation: table length " + std::to_string(table.size())
                                    + " for " + std::to_string(qubits.size()) + " qubit(s)");
    std::vector<uint8_t> seen(n, 0);
    for (auto v : table) {
        if (v >= n || seen[v])
            throw std::invalid_argument("add_permutation: table is not a bijection");
        seen[v] = 1;
    }
    PermutationKernel next{std::move(qubits), std::move(table)};
    auto* prev = kernels_.empty() ? nullptr : std::get_if<PermutationKernel>(&kernels_.back());
    if (prev) {
        if (auto merged = compose(*prev, next)) {
            *prev = std::move(*merged);
            return;
        }
    }
    kernels_.emplace_back(std::move(next));
}

void Program::add_dense(std::vector<uint32_t> qubits, Eigen::MatrixXcd matrix) {
    check_distinct(qubits, "add_dense");
    const std::size_t k = qubits.size();
    if (k == 0 || k > kMaxDenseBlockQubits)
        throw std::invalid_argument("add_dense: 1.." + std::to_string(kMaxDenseBlockQubits)
                                    + " qubits required");
    const Eigen::Index d = Eigen::Index{1} << k;
    if (matrix.rows() != d || matrix.cols() != d)
        throw std::invalid_argument("add_dense: matrix is not 2^k square");
    kernels_.emplace_back(DenseKernel{std::move(qubits), std::move(matrix)});
}

void Program::add_controlled_powers(std::vector<uint32_t> controls,
                                    std::vector<uint64_t> exponents,
                                    std::vector<uint32_t> targets,
                                    Eigen::MatrixXcd      matrix) {
    if (controls.empty() || targets.empty())
        throw std::invalid_argument("add_controlled_powers: controls and targets required");
    if (exponents.size() != controls.size())
        throw std::invalid_argument("add_controlled_powers: one exponent per control");
    std::vector<uint32_t> all(controls);
    all.insert(all.end(), targets.begin(), targets.end());
    check_distinct(all, "add_controlled_powers");
    const Eigen::Index d = Eigen::Index{1} << targets.size();
    if (targets.size() > kMaxTableQubits || matrix.rows() != d || matrix.cols() != d)
        throw std::invalid_argument("add_controlled_powers: matrix is not 2^|targets| square");
    kernels_.emplace_back(ControlledPowersKernel{std::move(controls), std::move(exponents),
                                                 std::move(targets), std::move(matrix)});
}

std::vector<std::string> Program::kinds() const {
    std::vector<std::string> out;
    out.reserve(kernels_.size());
    for (const auto& k : kernels_) {
        switch (k.index()) {
            case 0: out.emplace_back("permutation"); break;
            case 1: out.emplace_back("dense"); break;
            case 2: out.emplace_back("controlled_powers"); break;
            default: out.emplace_back("gates"); break;
        }
    }
    return out;
}

uint32_t Program::min_register_width() const {
    uint32_t top = 0;
    auto widen = [&](const auto& qs) { for (auto q : qs) top = std::max(top, q + 1); };
    for (const auto& k : kernels_) {
        std::visit([&](const auto& kk) {
            using T = std::decay_t<decltype(kk)>;
            if constexpr (std::is_same_v<T, GatesKernel>) {
                for (const auto& c : kk.commands) widen(c.qubits);
            } else if constexpr (std::is_same_v<T, ControlledPowersKernel>) {
                widen(kk.controls);
                widen(kk.targets);
            } else {
                widen(kk.qubits);
            }
        }, k);
    }
    return top;
}

Program Program::substituted(const std::unordered_map<std::string, double>& params) const {
    Program out;
    out.kernels_.reserve(kernels_.size());
    for (const auto& k : kernels_) {
        if (const auto* g = std::get_if<GatesKernel>(&k))
            out.kernels_.emplace_back(GatesKernel{substitute_all(g->commands, params)});
        else
            out.kernels_.push_back(k);
    }
    return out;
}

Program Program::without_measurements() const {
    Program out;
    out.kernels_.reserve(kernels_.size());
    for (const auto& k : kernels_) {
        if (const auto* g = std::get_if<GatesKernel>(&k)) {
            GatesKernel kept;
            for (const auto& c : g->commands)
                if (c.gate != GateType::Measure && c.gate != GateType::Barrier)
                    kept.commands.push_back(c);
            out.kernels_.emplace_back(std::move(kept));
        } else {
            out.kernels_.push_back(k);
        }
    }
    return out;
}

// ── Kernels ──────────────────────────────────────────────────────────────────

void apply_permutation(const PermutationKernel& k,
                       std::vector<cd>&         state,
                       std::vector<cd>&         scratch) {
    const uint64_t    dim = state.size();
    const std::size_t kq  = k.qubits.size();
    const uint64_t*   tab = k.table.data();
    const cd*         in  = state.data();
    cd*               out = scratch.data();

    bool whole = (uint64_t{1} << kq) == dim;
    for (std::size_t b = 0; whole && b < kq; ++b) whole = k.qubits[b] == b;

#ifdef _OPENMP
    OMPutil::get_inst().set_qulacs_num_threads(static_cast<ITYPE>(dim), kParallelThreshold);
#endif
    if (whole) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t i = 0; i < static_cast<int64_t>(dim); ++i)
            out[tab[i]] = in[i];
    } else {
        const uint64_t  keep = ~qubit_mask(k.qubits);
        const uint32_t* qs   = k.qubits.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int64_t s = 0; s < static_cast<int64_t>(dim); ++s) {
            const uint64_t i = static_cast<uint64_t>(s);
            out[(i & keep) | deposit_bits(tab[extract_bits(i, qs, kq)], qs, kq)] = in[i];
        }
    }
#ifdef _OPENMP
    OMPutil::get_inst().reset_qulacs_num_threads();
#endif
    state.swap(scratch);
}

void apply_controlled_powers(const ControlledPowersKernel& k, std::vector<cd>& state) {
    const uint64_t    dim = state.size();
    const std::size_t m   = k.targets.size();
    const uint64_t    d   = uint64_t{1} << m;

    std::vector<uint32_t> sorted(k.targets);
    std::sort(sorted.begin(), sorted.end());
    std::vector<uint64_t> offset(d);
    for (uint64_t l = 0; l < d; ++l) offset[l] = deposit_bits(l, k.targets.data(), m);

    // squares[b] = matrix^(2^b), one chain shared by every exponent; an
    // exponent with several set bits multiplies its squares once.
    uint64_t all = 0;
    for (auto e : k.exponents) all |= e;
    const int n_squares = std::bit_width(all);
    std::vector<Eigen::MatrixXcd> squares;
    squares.reserve(static_cast<std::size_t>(n_squares));
    if (n_squares > 0) squares.push_back(k.matrix);
    for (int b = 1; b < n_squares; ++b) {
        Eigen::MatrixXcd sq = squares.back() * squares.back();
        // Squaring doubles the departure from unitarity; a Newton-Schulz
        // polar step, X(3I - X^H X)/2, every 8 squarings keeps a power's
        // of the order of 2^8 times that of the matrix itself.
        if (b % 8 == 0) {
            Eigen::MatrixXcd g = -(sq.adjoint() * sq);
            g.diagonal().array() += 3.0;
            sq = 0.5 * sq * g;
        }
        squares.push_back(std::move(sq));
    }
    std::unordered_map<uint64_t, Eigen::MatrixXcd> products;
    for (auto e : k.exponents) {
        if (std::popcount(e) < 2 || products.count(e)) continue;
        Eigen::MatrixXcd result = squares[static_cast<std::size_t>(std::countr_zero(e))];
        for (uint64_t x = e & (e - 1); x != 0; x &= x - 1)
            result = result * squares[static_cast<std::size_t>(std::countr_zero(x))];
        products.emplace(e, std::move(result));
    }

    const int64_t outer = static_cast<int64_t>(dim >> m);
    for (std::size_t j = 0; j < k.controls.size(); ++j) {
        const uint64_t e = k.exponents[j];
        if (e == 0) continue;
        const Eigen::MatrixXcd& P    = std::has_single_bit(e)
            ? squares[static_cast<std::size_t>(std::countr_zero(e))] : products.at(e);
        const uint64_t          cbit = uint64_t{1} << k.controls[j];
        cd*                     sv   = state.data();
#ifdef _OPENMP
        OMPutil::get_inst().set_qulacs_num_threads(static_cast<ITYPE>(dim), kParallelThreshold);
#pragma omp parallel
#endif
        {
            Eigen::VectorXcd col(static_cast<Eigen::Index>(d)), res(static_cast<Eigen::Index>(d));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t o = 0; o < outer; ++o) {
                uint64_t base = static_cast<uint64_t>(o);
                for (std::size_t b = 0; b < m; ++b) {
                    const uint64_t p   = sorted[b];
                    const uint64_t low = base & ((uint64_t{1} << p) - 1);
                    base = ((base >> p) << (p + 1)) | low;
                }
                if (!(base & cbit)) continue;
                for (uint64_t l = 0; l < d; ++l) col[static_cast<Eigen::Index>(l)] = sv[base | offset[l]];
                res.noalias() = P * col;
                for (uint64_t l = 0; l < d; ++l) sv[base | offset[l]] = res[static_cast<Eigen::Index>(l)];
            }
        }
#ifdef _OPENMP
        OMPutil::get_inst().reset_qulacs_num_threads();
#endif
    }
}

// ── Derivation helpers ───────────────────────────────────────────────────────

std::optional<std::vector<uint64_t>> permutation_table(const std::vector<Command>&  commands,
                                                       const std::vector<uint32_t>& qubits,
                                                       uint32_t                     max_rest,
                                                       uint32_t                     max_work_log2,
                                                       double                       tolerance) {
    check_distinct(qubits, "permutation_table");
    if (qubits.empty() || qubits.size() > kMaxTableQubits) return std::nullopt;
    auto local = to_local(commands, qubits);
    if (!local) return std::nullopt;
    if (auto t = classical_table(*local, qubits.size())) return t;
    return detail::restricted_table(*local, qubits.size(), max_rest, max_work_log2, nullptr, 0,
                                    tolerance);
}

Eigen::MatrixXcd local_unitary_of(const std::vector<Command>&  commands,
                                  const std::vector<uint32_t>& qubits) {
    check_distinct(qubits, "local_unitary_of");
    if (qubits.empty() || qubits.size() > kMaxUnitaryQubits)
        throw std::invalid_argument("local_unitary_of: 1.." + std::to_string(kMaxUnitaryQubits)
                                    + " qubits required");
    auto local = to_local(commands, qubits);
    if (!local)
        throw std::invalid_argument(
            "local_unitary_of: commands must be concrete, unconditioned and unitary, "
            "on the listed qubits only");
    return QarpSimulator().unitary_matrix(*local, static_cast<int>(qubits.size()));
}

namespace {

constexpr uint64_t kDigestSeed = 0xcbf29ce484222325ULL;

// One command into the FNV-1a state, its qubits read through `map` when given.
void mix_command(uint64_t& h, const Command& c, const std::vector<uint32_t>* map) {
    mix(h, static_cast<uint64_t>(c.gate));
    mix(h, c.qubits.size());
    for (auto q : c.qubits) mix(h, map ? (*map)[q] : q);
    mix(h, c.cbits.size());
    for (auto b : c.cbits) mix(h, b);
    mix(h, c.condition_bits.size());
    for (std::size_t i = 0; i < c.condition_bits.size(); ++i) {
        mix(h, c.condition_bits[i]);
        mix(h, c.condition_values[i] ? 1 : 0);
    }
    mix(h, c.params.size());
    for (const auto& p : c.params) {
        if (p.is_concrete()) {
            mix(h, std::bit_cast<uint64_t>(p.value()));
        } else {
            for (char ch : p.to_string()) mix(h, static_cast<unsigned char>(ch));
        }
    }
    if (c.unitary) {
        const auto& u = *c.unitary;
        for (Eigen::Index r = 0; r < u.rows(); ++r)
            for (Eigen::Index col = 0; col < u.cols(); ++col) {
                mix(h, std::bit_cast<uint64_t>(u(r, col).real()));
                mix(h, std::bit_cast<uint64_t>(u(r, col).imag()));
            }
    }
}

}  // namespace

uint64_t local_commands_digest(const std::vector<Command>&  commands,
                               const std::vector<uint32_t>& qubits) {
    uint32_t top = 0;
    for (const auto& c : commands)
        for (auto q : c.qubits) top = std::max(top, q + 1);
    for (auto q : qubits) top = std::max(top, q + 1);
    std::vector<uint32_t> map(top, UINT32_MAX);
    for (std::size_t b = 0; b < qubits.size(); ++b) map[qubits[b]] = static_cast<uint32_t>(b);
    for (const auto& c : commands)
        for (auto q : c.qubits)
            if (map[q] == UINT32_MAX) return commands_digest(commands);
    uint64_t h = kDigestSeed;
    for (const auto& c : commands) mix_command(h, c, &map);
    return h;
}

uint64_t commands_digest(const std::vector<Command>& commands) {
    uint64_t h = kDigestSeed;
    for (const auto& c : commands) mix_command(h, c, nullptr);
    return h;
}

uint64_t parts_digest(const std::vector<std::pair<std::vector<Command>, std::size_t>>& parts) {
    uint64_t h = kDigestSeed;
    for (const auto& [commands, count] : parts)
        for (std::size_t i = 0; i < count; ++i)
            for (const auto& c : commands) mix_command(h, c, nullptr);
    return h;
}

}  // namespace qarpx
