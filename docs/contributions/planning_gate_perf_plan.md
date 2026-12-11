# Cut the permutation-derivation cost and close the gate-path gap

**Status:** Landed
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-03
**Tier:** Structural
**Branch:** improvement/planning-gate-perf
**Green-lit:** none given; the Deviations log is measured against plan blob 6320fe1f2a9ce927592cdcdea7834d3495ef1290 (739f927)
**Scope:**
- New: `docs/contributions/planning_gate_perf_plan.md`,
  `tests/test_engines/test_derivation_planning.py`
- Modified: `src/qarp/_program.py`, `src/qarpx/src/simulator/program.cpp`,
  `src/qarpx/include/qarpx/simulator/program.h`,
  `src/qarpx/tests/test_program_kernels.cpp`, `docs/contracts/qarp_conventions.md` (§14),
  `docs/contributions/README.md`, `docs/contributions/to_do.md`, `CHANGELOG.md`
- Phase 4, new: `src/qarpx/include/qarpx/simulator/diagonal_kernel.h`,
  `src/qarpx/src/simulator/diagonal_kernel.cpp`, `src/qarpx/tests/test_diagonal_kernels.cpp`
- Phase 4, modified: `src/qarpx/src/simulator/qarp_simulator.cpp`,
  `src/qarpx/src/simulator/fusion.cpp`, `src/qarpx/include/qarpx/simulator/fusion.h` (doc
  comment on flushed blocks), `src/qarpx/include/qarpx/simulator/qarp_simulator.h`,
  `src/qarpx/python/bindings.cpp` and `src/qarpx/python/qarpx.pyi` (`fusion_max_qubits`
  docstrings), `src/qarpx/CMakeLists.txt`, `src/qarpx/tests/CMakeLists.txt`,
  `src/qarpx/tests/test_simulation_fusion.cpp`, `tests/test_engines/test_threading.py`,
  `docs/contracts/qarp_conventions.md`
  (§14 *Simulation fusion*), `docs/source/configuration.rst` (*Gate fusion*)

---

## Why

Structured execution derives a permutation table for a span that is a permutation as a
whole but declares nothing (§14: `_Planner._table` → `qx._permutation_table` →
`restricted_table`).  The multi-speed lattice Boltzmann circuits of qlbm-qarp with
obstacles are full of such spans: every wall reflection is a QFT-adder comparator, a
flip and the comparator again, 12–15 qubits and 277–389 gates.

On the 19-qubit 32x32 lattice with one obstacle, the planner spends 4.47 of its 4.50 s on
four wall spans (1.1–1.2 s each).  Building the program (plan + `Plan.program()`) takes
5.0 s, and every later step 4.6 ms (`program_statevector`).  Aer pays the obstacle gates
every step (1.40 s per obstacle, 2.2 s per whole step), so Aer wins runs of one or two
steps.  At 16x16 the walls
cost 0.72 of 0.74 s.

Three causes, each measured on that workload:

1. **The planner derives the widest span it may.**  Derivation is tried on a node before
   its children.  The work bound (`DERIVE_HEADROOM_LOG2 = 3`) admits the 14-qubit walls at
   exactly the bound.  Yet each wall's children plan cheaply to three permutations:
   comparator (derived with 0 fixed qubits), the flip (a controlled classical inner
   lifted in numpy) and the comparator again.  They take 1–4 ms against 60 ms to 1.1 s
   for the wide span.  Composed, they equal the wide table bit for bit on all 16 walls
   measured.

   Descending every wall brings plan plus program build to 0.094 s at 32x32 and 0.087 s
   at 16x16.  The program keeps its 13 kernels, and the statevector is bit-identical.  At
   64x64 the walls already descend today; there the program build is 0.19 s of a 0.31 s
   first step.  Lowering the bound instead (headroom 2) misses the 16x16 12-qubit walls,
   which still pass it at 95%.
2. **Work is repeated across assignments.**  `restricted_table` enumerates the
   `2^|fixed|` assignments (32–128 per wall) and simulates the reduced stream of each.
   On every wall these reduce to just 2 distinct streams: the `X` gates on fixed qubits
   only move the tracked value, and the single `MCZ` is either active or skipped.
   Simulating each distinct stream once is 33x less work at 32x32, and 66x on the
   15-qubit walls the bound rejects today.
3. **The derivation forks a thread team per gate.**  The reduced stream runs on an
   `R x R` block of `2·|rest|` qubits.  At 32x32 that is `2^16` amplitudes, exactly
   `kParallelNQubitThreshold`, so every gate of every assignment forks and joins an
   OpenMP team: ~25k forks per wall (64 assignments × ~385 gates).  A wall takes
   1.1–1.2 s on 14 threads, 0.65 s with `OMP_NUM_THREADS=1` and 0.61 s on the serial
   wheel.  At 16x16 (`2^14`) threads make no difference.

A fourth effect follows from declarations below the derived level.  When a block tree
declares `classical_action` below the level whose span used to be derived, the classical
glue between the declared parts falls under `MIN_SPAN_GATES`.  This glue is
single `X` gates and `CX` pairs.  Each piece is emitted as a `Gates` kernel, and every
such kernel fences the permutations on either side from composing.  Declaring qlbm-qarp's
Draper adders cut the 32x32 first step to 0.155 s.  But the program became 205 kernels
(103 permutation, 102 gates) instead of 13, and every later step (`program_statevector`)
rose from 4.6 to 50.9 ms.  A finer declaration then costs more per step than none.
Folding all glue cascades the whole step into one full-register table.  That makes later
steps 3.5–4x faster but roughly doubles the build, so a run of fewer than about 28 steps
gets slower overall.

Separately, the gate path (`structured=False`, an engine with a device, any circuit
without structure) spends most of its time on one gate.  On the same MS steps, one step
at 1 thread on this Mac:

| lattice, cuboids | Aer | Aer, fusion off | qarp gate path |
|---|---|---|---|
| 32x32, 0 | 0.68 s | 0.21 s | 0.33 s |
| 32x32, 1 | 12.9 s | 5.7 s | 4.9 s |
| 64x64, 0 | 2.68 s | 1.42 s | 1.85 s |
| 64x64, 1 | 69.0 s | 34.6 s | 29.6 s |

qarp beats Aer's defaults here, but Aer's 5-qubit fusion costs Aer 2–3x on arm64.  Kernel
for kernel, Aer is 1.3–1.5x faster without obstacles.  The split of qarp's step:

- Python (power, build, flatten, O0) is under 0.5% and the fusion pass about 1%.  The
  rest is kernels.
- `CP` is 50–58% of the gates and 66–76% of the unfused time.  qarpx runs it as a
  controlled dense 2x2 over half the amplitudes
  (`single_qubit_control_single_qubit_dense_matrix_gate`): 1.2–1.4 ms per gate at
  21 qubits, against 0.5–0.6 ms for `H`, `CX` and `SWAP`.  The gate only multiplies a
  quarter of the amplitudes by one number.  Priced like `CZ`, which runs exactly that
  loop, the 1-thread step is 2.6x faster at 64x64 with an obstacle, 3.0x at 32x32 with
  one and 2.3x at 64x64 without (timing proxy at width 1, against its own baseline run).
- The default fusion (dense blocks up to 3 qubits) hides most of that gain.  A dense
  3-qubit pass costs about three `CP`s today and folds 3.4–4.3 gates.  At 1 thread,
  width 3 is 6–14% slower than width 1 with an obstacle.  With cheap `CP`s it would be
  2.6x slower (27.4 s against 10.5 s at 64x64).  With today's `CP`, width 3 wins by
  23–46% from 8 threads: the passes are then bound by fork-join and memory, not
  arithmetic.
- The decomposed multi-controlled phase is 3–4% of an obstacle step and 41–58% without
  obstacles.  Width-3 fusion folds 70–86% of them whole into one exactly diagonal
  3-qubit block, which runs through the dense kernel.  Most diagonal blocks hold QFT `CP`
  runs: at 64x64 with an obstacle, 4371 of 8295 blocks are diagonal and hold 8544 of the
  15012 `CP`s.

## Design

### Phase 1 — descend before deriving a wide span

`_Planner.walk` today tries, for a node with no declaration and no declaring descendant:
the span's table, then a dense kernel, then its children.  New order for a node whose
children can be read (`_children` is not None) and whose span is wider than `K_DERIVE`
(10 qubits):

1. **Trial.**  Plan the children into a scratch kernel list, through the same
   `_walk_entries` and `_emit` (so adjacent `Gates` still merge).  A kernel is
   *acceptable* when it is a `Permutation` or a `Gates` slice of classical commands only
   (`X, CX, CCX, SWAP, CSWAP`, and `Barrier` and `Id`, which the derivation steps over;
   no condition).  The trial aborts at the first
   unacceptable kernel, and before computing one: in trial mode `_dense` and `_ladder`
   return an abort without building a matrix.  An abort also covers a `Repeat` entry
   that `_repeated` cannot table.
2. **Keep the trial** if it ran to the end.  Its permutations compose into the wide
   span's table, and its classical slices are handled by Phase 2.  The program is the
   one the wide derivation gives, up to how the composition is grouped.
3. **Otherwise derive the span's table** as today, and emit it if found.
4. **Otherwise** try `_dense`; failing that, re-walk the children for real (no trial),
   exactly as today's last branch.

A leaf, a node whose children cannot be read, a span of at most `K_DERIVE` qubits, a span
wider than `MAX_COMPOSE_QUBITS` (no table covers it, so a trial only repeats the walk) and
a span the derivation evaluates on integers (classical commands and `mcx`'s `H · MCZ · H`,
one cheap table at any width) keep today's order.  The width gate is the stopping rule.
A narrow span is derived directly, which is cheap, so inside a kept trial the children
derive their own tables instead of descending again.  Tables are cached by local digest,
`None` included, so a span tried during a failed trial is never derived twice.
`DERIVE_HEADROOM_LOG2` stays 3.

On cost: a failed trial costs at most the children's derivations.  The children's work
bounds sum to at most the parent's, so a node costs at most about twice today's worst
case.  A span whose parts are not permutations while the whole is (`QFT · phases ·
QFT†`) aborts its trial at the first part and derives at its own level as today.

Measured with a prototype of this order on seven MS cases (no declarations; build = plan +
`Plan.program()`; states bit-identical to today's):

| case | today | Phase 1 | comparator declared |
|---|---|---|---|
| 16x16, one bounce-back cuboid | 0.708 s | 0.061 s | 0.080 s |
| 32x32, one bounce-back cuboid | 4.32 s | 0.093 s | 0.117 s |
| 16x16, one / two specular cuboids | 0.939 / 1.88 s | 0.036 / 0.061 s | 0.045 / 0.085 s |
| 16x16, bounce-back and specular | 1.68 s | 0.088 s | 0.117 s |
| 32x32, one specular cuboid | 17.1 s | 0.072 s | 0.100 s |
| 3D 8x8x4, one cuboid | 3.07 s | 0.261 s | 0.386 s |

Every wall descends exactly one level, and kernel counts and later steps are today's.

Rejected: the trial without the width gate.  It recurses below the walls, through the
comparators, down to the QFT adders, where it aborts.  The program fragments to 115–483
kernels and later steps get 5–75x slower (3D: 1.40 → 103 ms).  Phase 2 restores the
kernels, but composing the fragments costs 0.09–0.14 s in 2D and 0.62 s in 3D.  Gating on
the span's work estimate instead of its width was not tested.

Rejected: lowering `DERIVE_HEADROOM_LOG2` to 2.  It is a one-line change, but it leaves
the 16x16 walls on the wide derivation and keys a structural choice to one workload's
sizes.

§14 edit: in "Per node the planner tries, in order: …", insert "for a span wider than
10 qubits and not evaluated on integers, its children, when every kernel they plan to is a
permutation or classical gates" before "the span's permutation table".

### Phase 2 — classical glue joins the permutation that covers it

A `Gates` kernel whose commands the derivation evaluates on integers (classical gates,
`Id` and `mcx`'s `H · MCZ · H`, no condition bits), and that holds no `Barrier`, looks
for the nearest `Permutation` on its qubits, earlier side first.
The search moves past kernels on disjoint qubits and stops at a fence (`_touched` is
None), as `merged` does for same-qubit kernels.  If that permutation's qubits cover the
glue's, the glue is composed into its table (`qx._permutation_table(span, qubits, 0, 0)`,
an integer evaluation; a `None` table keeps the kernel).  Otherwise the glue stays a
`Gates` kernel and fences as today.  The pass runs in `_finish` before `merged`.

Nothing widens.  Table sizes and `MAX_COMPOSE_QUBITS` are untouched, and a step keeps
the granularity it would have had with the glue derived inside a wider span.  Measured on
the MS obstacle steps (state bit-identical in every case):

- **Adder-declared probe:** 103 permutation + 102 gates kernels → 7 + 6, today's
  granularity.  Later steps 50.9 → 4.5 ms at 32x32 and 200 → 15 ms at 64x64.  Build
  0.197 s at 32x32 and 0.690 s at 64x64: with the fences gone, `add_permutation`
  composes all 566 planned kernels.
- **Undeclared and comparator-declared plans:** a no-op (none of their 6 `CX` pairs is
  covered), within noise.

Rejected:
- Folding into an adjacent covering kernel only.  It folds nothing on these circuits:
  the `X` glue sits on a comparator ancilla between adder tables on the grid register,
  so the covering table is never adjacent.
- Folding all glue.  It composes the step into one full-register table: steps 3.5–4x
  faster, but 64x64 builds of 0.67–1.70 s and a 1 GB table plus temporary at 26 qubits.
  It wins only past about 28 steps on undeclared 16x16 and 32x32.

Deferred to `to_do.md`, with these numbers: composing runs of narrow permutations on
their own union before `add_permutation` widens them.  A numpy prototype moved
`Plan.program()` cost into planning: 64x64 comparator-declared program 0.308 → 0.117 s,
plan 0.068 → 0.248 s, build unchanged at 0.374 s.  A C++ composition loop might close
the 0.09 s that a comparator declaration costs at 64x64.  That is not shown, and the
union needs an explicit cap (20 qubits) to bound memory.

§14 edit, in the `Permutation` clause: "and classical gates whose nearest permutation
kernel on their qubits covers them join it".

### Phase 3 — derivation loop: distinct streams once, no per-gate threads

`restricted_table` keeps its contract: same table or `nullopt`.

- **Slices once per base.**  Before any assignment, each dependent op except `MCZ` is
  sliced once per distinct value of its fixed qubits (at most `2^(qubits − 1)` variants,
  at most 8 qubits), and variants are deduplicated by matrix bytes.  An `MCZ` keeps
  today's predicate: active when every fixed qubit reads 1, else skipped.  A free reject
  comes first, as today: when `units · R²` for one group already exceeds the bound, no
  grouping passes.  A pass over the assignments then only tracks
  `cur`, multiplies the phase and records variant ids.  It touches only the dependent ops
  (7–13 on the walls), and costs about what the table write costs.
- **Distinct streams.**  Assignments are grouped by their variant-id sequence, the
  phase left out.  The key is the sequence itself; a hash may index it, but a match is
  confirmed against the group's stored sequence.  An op with no rest qubit only multiplies the phase (a slice with every
  qubit fixed, an `MCZ` on fixed qubits) or only moves `cur` (a classical gate on fixed
  qubits), and stays out of the key.  Per assignment only the group id is kept.  The work estimate counts
  groups, not assignments.  Spans the bound rejects today may then derive: same table,
  cheaper plan.
- **Basis check split.**  Per group, once: each column's row `y(x)`, the off-entries
  within 1e-10 of 0, and the collisions.  Per assignment: `|col[y(x)] · phase − 1| ≤
  1e-10` with its own phase, then the table write, recomputing `cur` and phase.  The
  accept and reject are today's; the group check reads `R²` per group, and the assignment
  check reads `R` per assignment.
- **No per-gate threading inside the derivation.**  The work items are
  (group × column slab).  The block is `block[row + R·x]` and every reduced gate acts
  only on the low `|rest|` bits.  So each item runs its group's stream serially on a
  slab of `R × R/S` amplitudes, allocated per item, through `apply_command(…, dim = R·R/S)`,
  and keeps `y(x)` and `col[y(x)]` for its columns (20 B × R per group).  No block
  outlives its item.  The slab count `S` is the smallest power of two with
  `S ≥ ⌈T / groups⌉`, at most `R`, so every slab is a power of two (csim's loops need
  one) and the team stays busy with one group.  `T` is an explicit team size, passed
  as `num_threads(T)` and taken from the configured thread count (a user-set
  `QULACS_NUM_THREADS` sizes the kernels and not this loop, which is harmless for the
  same reason as the threshold below).  After a csim call, the
  caller's default team is OMPutil's, not `QARP_NUM_THREADS`.  The items run in
  one OpenMP `parallel for` when `R² ≥ 2^kParallelNQubitThreshold`, and serially below
  it, as today's derivation forks nothing there.  That gate is the compile-time constant:
  a user-set `QULACS_PARALLEL_NQUBIT_THRESHOLD` moves the kernels' gate and not this one,
  which is harmless because the table is integer and the same either way.  Nested
  parallelism is already off
  (`init_threading`), so the kernels inside run serial, Phase 4's included.  An early
  `nullopt` (a non-basis column) sets a shared flag that the other items check.  An
  exception inside the loop is captured and rethrown after it, as the shot loop does.
  Collisions are checked per group after the loop, since one group's columns span its
  slabs.  Table writes are disjoint per assignment.

Rejected: a prefix tree over assignments.  It gains 1.3x over grouping on the walls, and
2x on a fixture where grouping gains nothing, at the cost of a branching simulator in the
derivation; Phase 1 already removes the walls' derivation.  Rejected: keeping the gate
kernels' own threading for one group.  That keeps the measured 1.7–1.9x loss at
`R² = 2^16`, and a one-thread outer team cannot force the kernels serial.

### Phase 4 — gate path: diagonal kernels and fusion that prices them

Three changes, all inside `QarpSimulator`'s dispatch and fusion.  No new gate and no
public API.

- **Controlled-phase kernels.**  `CP`, `CS` and `CSdg` multiply the amplitudes with both
  qubits set by one phase.  `CRz` multiplies the control-set half by two phases, one per
  target value.  `apply_command` dispatches them to new qarpx kernels in
  `diagonal_kernel.cpp`, written on `CZ_gate`'s loop: a quarter (`CP`) or half (`CRz`)
  of the amplitudes, one complex multiply each, on split real and imaginary parts
  (`std::complex` multiplication costs up to 2x, which would eat the 64x64 margin).  `MCZ`
  with one control goes to `CZ_gate` (at 21 qubits, 1.09 ms through the multi-control
  dense kernel today, about 0.18 ms as `CZ`).  They are parallel under the same
  `OMPutil` gate as the csim kernels, passing csim's fallback threshold (13) as a local
  constant, as `dense_kernel.cpp` does; the exported `QULACS_PARALLEL_NQUBIT_THRESHOLD`
  overrides it.  The dense controlled path stays for the
  non-diagonal controlled gates (`CY`, `CH`, `CSX`, `CSXdg`, `CRx`, `CRy`).
- **Diagonal blocks.**  A `Custom` of 2 to `kMaxCustomQubits` qubits whose off-diagonal
  entries are exactly zero runs through `apply_diagonal_block`: one multiply per
  amplitude by its local diagonal entry, whatever the width.  The fusion fold keeps exact
  zeros (`left_apply` skips zero coefficients), so a fused decomposed multi-controlled
  phase lands here.  The test is on the matrix, so a user `Custom` that is diagonal takes
  the same kernel, with the same amplitudes.
- **Fusion by cost.**  A block keeps its member commands.  When it is emitted,
  `fuse_for_simulation` compares the price of the block's pass with the sum of its
  members' passes, and emits the members when they are cheaper.  Members are priced as
  written and with their single-qubit runs folded, and the cheaper form is the one
  compared and emitted: a folded run is a dense 1-qubit pass, which costs more than two
  or three cheap named gates.  The fold is per block, so single-qubit gates of two
  dissolved neighbours stay unmerged across their boundary, and "every block dissolved"
  is not the width-1 stream.  The block's price is the
  diagonal kernel's or the dense kernel's, as dispatch will choose.  Prices are per kernel
  kind, in units of one 1-qubit pass, and do not depend on the thread count.  The price is
  a switch over every `GateType` that `is_fusible` admits, whose default throws; a test
  walks its own list of those types and asserts each gets a price.  A `Custom` is priced
  by width and diagonality.  The fused
  stream is then the same at every thread count, and configuration.rst's "a seeded run is
  bit-identical at every thread count" still holds.  The prices are each
  kernel's pass time at 1 thread, measured from 14 to 23 qubits, and checked on the MS
  steps at 1 and 14 threads and on the `benchmarks/statevector` families at 1, 4 and
  14; the measurements are recorded in the PR and no sweep script is committed.
  `fusion_max_qubits` keeps its meaning: the widest block the fold may try.

Without the cost rule the `CP` kernel gains little at 1 thread: width-3 blocks absorb the
`CP`s and keep the dense price.  A prototype of the rule on a Python replica of the fusion
pass (`CZ` standing in for `CP`, 1-thread prices) gives, per step; "today" in the
14-thread column is the replica's own baseline run, not the targets' 1.22 / 4.58 s:

| | 1 thread | 14 threads |
|---|---|---|
| 32x32, one obstacle | 1.67 s (width 1: 1.65 s) | 1.14 s (today 1.16 s) |
| 64x64, no obstacle | 0.744 s (width 1: 0.759 s) | — |
| 64x64, one obstacle | 10.2 s (width 1: 10.5 s) | 3.26 s (today 4.19 s) |

Diagonal blocks, with stand-ins at an assumed 1.5 single-qubit passes, take these to
1.43–1.46 / 0.48–0.60 / 9.2–9.7 s at 1 thread and 1.03 / 2.93 s at 14.  A table
calibrated at 14 threads is 32–57% slower at 1 thread.  At 14 threads the 1-thread table
is 21–25% slower than a thread-aware one (1.14 against 0.91 s, 3.26 against 2.69 s), and
no slower than today.
If the real kernels miss the 14-thread target, a thread-aware rule comes back as a declared
deviation, with the bit-identity sentence, §14 and a ≥ 16-qubit pin at
`QARP_NUM_THREADS=1` against the default in `test_threading.py`.

Unchanged: the planner's `_dense` pricing and `DenseKernel` dispatch
(`qarp_simulator.cpp`), which keeps the dense kernel for a diagonal unitary.  Routing a
diagonal `DenseKernel` through `apply_diagonal_block` goes to `to_do.md`.

Rejected:
- A native multi-controlled phase `GateType`.  It is a structural change to the IR, the
  transpiler and every emitter, and saves 3–5% of a step once an obstacle is present.  The
  diagonal block gets most of the 27–43% it saves without obstacles, because 70–86% of the
  decomposed gates already fuse whole into one diagonal block.
- Leaving every diagonal gate out of dense blocks, or fixing the width.  With `CZ`-priced
  `CP` at 14 threads, width 1 beats width 3 at 64x64 (3.38 against 3.89 s) and loses by
  2–10% at 32x32.  The per-block rule beats both widths at 64x64 and ties width 3 at
  32x32 (1.14 s each) before the diagonal kernel.
- A thread-aware price table, as the first choice.  It gives up a documented guarantee
  (bit-identical results across thread counts) before the sweep shows that it is needed.

Deferred to `to_do.md`, with these numbers:
- `MCZ` with two or more controls through a diagonal kernel.
- Diagonal runs wider than `fusion_max_qubits` (a `CP` ladder as one pass): at most 0–30%
  beyond this phase with an obstacle and 20–50% without (a floor proxy).
- A thread team that outlives the gate loop: `OMP_WAIT_POLICY=active` takes the 14-thread
  32x32 obstacle step from 1.22 to 0.76 s (wake-up 38% of the step), and does nothing
  reproducible at 64x64 or at 1 thread.
- csim's x86 SIMD kernels are compiled out: they sit behind `_USE_SIMD`, which no openqarp
  CMake file defines.  To be measured on Linux x86 against Aer's AVX2 kernels.

§14 edit, *Simulation fusion*: "fuses the command stream into dense `Custom` blocks" →
"into `Custom` blocks … when a block's pass costs less than its members' passes".  Add that
a diagonal `Custom` runs one multiply per amplitude, and that widths differ only by
floating-point reassociation "and the kernel a block runs through".  `configuration.rst` *Gate fusion*
gets the same sentence.

## API sketch

No public API change.  `qx._permutation_table` keeps its signature and contract.
`QarpSimulator.fusion_max_qubits` and `QARP_FUSION_MAX_QUBITS` keep their meaning.

```python
# src/qarp/_program.py (private)
class _Planner:
    def _trial(self, entries) -> Optional[list[Kernel]]: ...  # None = aborted

def _fold_classical(kernels: list[Kernel], cmds: list) -> list[Kernel]: ...
```

```cpp
// src/qarpx/include/qarpx/simulator/diagonal_kernel.h (internal)
void apply_controlled_phase(uint32_t c, uint32_t t, std::complex<double> phase,
                            std::complex<double>* state, uint64_t dim);
void apply_controlled_diagonal(uint32_t c, uint32_t t, std::complex<double> d0,
                               std::complex<double> d1,
                               std::complex<double>* state, uint64_t dim);
void apply_diagonal_block(const uint32_t* qubits, std::size_t k,
                          const std::complex<double>* diag,
                          std::complex<double>* state, uint64_t dim);
```

`fuse_for_simulation` keeps its signature.  `restricted_table` moves out of `program.cpp`'s
anonymous namespace into a `detail` declaration in `program.h`, with an optional
work-counter out-parameter and an explicit team size (0 = the configured thread count),
both set only by the C++ test.  `diagonal_kernel.h` also declares `is_diagonal(const
Eigen::MatrixXcd&)`, the one predicate that dispatch and the fusion price share; fusion
prices a block before its `Command` exists.

## Test plan

| Test | Oracle | Location |
|---|---|---|
| `A · F · A` with `A` a QFT constant-adder comparator and `F` a controlled flip: the state equals the dense unitary's; the planner derives only the children (spy on `qx._permutation_table`: no call over the wide span's qubits) | `unitary_matrix`; images by modular arithmetic | `tests/test_engines/test_derivation_planning.py` |
| A restricted span near the work bound (none in the suite today) derives through the planner, and its parts are tried first | `unitary_matrix`; spy | same |
| A span of at most 10 qubits inside a kept trial derives its own table; no trial runs below it (spy on the trial); an `Id` between the parts keeps the trial | `unitary_matrix`; spy | same |
| A wide child of a kept trial runs its own trial, inner first | analytic images; spy | same |
| A wide span of two-gate classical children is one table and runs no trial | analytic images; spy | same |
| `QFT · phases · QFT†` (a permutation whose parts are not) still derives at its own level; its trial aborts at the first part | `unitary_matrix`; spy | same |
| Trial fails, wide table rejected, dense fails: the children are planned as today | gate path; kernel kinds equal today's | same |
| A ladder child in a trial: no `ControlledPowers` matrix is built when the wide table wins (spy on `qx._local_unitary`) | spy | same |
| A declared tree with single-`X` glue between declared parts keeps its parts composed, and the state is unchanged | `unitary_matrix`; kernel kinds | same |
| A conditional branch, a barrier, and a measurement next to a permutation stay `gates`; glue no neighbour covers stays `gates` (kernel level: blocks have no barrier method) | kernel identity | same |
| Glue before and after a permutation composes on its own side | analytic table | same |
| The search stops at a non-covering kernel on the glue's qubits; a covering permutation on the other side then takes the glue | kernel kinds | same |
| `restricted_table` with grouping returns the same table for spans with 1, 2 and all-distinct groups, and `nullopt` for a non-permutation | the span's dense unitary (`local_unitary`) column by column | `src/qarpx/tests/test_program_kernels.cpp` |
| A span rejected today by work but accepted by group count derives the correct table | dense unitary | same |
| Slab-parallel derivation equals the serial one at team sizes 1, 2 and 8 (explicit argument), with 1 and 2 groups, early-exit path included, on a 9–12-qubit span with 1–4 fixed qubits (`|rest| ≥ 8`, so the parallel path runs) | dense unitary | same |
| Assignments that differ only in a phase-only or a classical-on-fixed op share a group; the work counter counts groups | work counter; dense unitary | same |
| The 1-group path at `R² = 2^16` is not slower than serial | serial timing (`bench` mark) | `tests/test_engines/test_derivation_planning.py` |
| Structured statevectors equal the gate path on the existing suites | gate path | existing `tests/test_engines/test_structured*` |
| `CP`, `CS`, `CSdg`, `CRz` on random states, both qubit orders, at 17 qubits (above the parallel threshold), at the process default thread count | `reference_unitary.h` (analytic embedding, no shared code) | `src/qarpx/tests/test_diagonal_kernels.cpp` |
| `apply_diagonal_block` for k = 2..8, scattered qubits | `reference_unitary.h` | same |
| `MCZ` with one control equals `CZ`, both qubit orders | `reference_unitary.h` | same |
| A fused decomposed multi-controlled phase is one diagonal `Custom`; a block with a single `H` stays dense | command kinds; state equals the unfused stream | `src/qarpx/tests/test_simulation_fusion.cpp` |
| The cost rule emits the members of a block they undercut, folded (an `H · H` run dropped) or as written (`T · H` kept unfolded, cheaper than its fold), and keeps a block that undercuts them | command list; state equals the unfused stream, global phase included | same |
| Every `GateType` that `is_fusible` admits has a price (the test's own list) | the list | same |
| A 16-qubit circuit with `CP`, `CRz` and a diagonal `Custom`, fused: statevector bytes identical at `QARP_NUM_THREADS` = 1, 2, 7 and the default (subprocesses), so the forked kernels equal the 1-thread ones that the reference rows check | 1-thread run (consistency; the oracle is the `reference_unitary.h` rows) | `tests/test_engines/test_threading.py` |
| Seeded runs stay bit-identical across widths on the pinned fixtures | existing pins | existing `test_simulation_fusion.py` |

## Measured targets

From the qlbm-qarp MS obstacle sweep on this Mac (OpenMP build), confirmed on Linux before
review.

Build = plan + `Plan.program()`; later step = `program_statevector`; measured noise
±10%.  The Why's 4.50 and 0.74 s are planner time from a separate profile.

| | today | target | measured |
|---|---|---|---|
| 16x16 one obstacle, build | 0.82 s | ≤ 0.12 s (Phase 1; prototype 0.061–0.087 s) | 0.062 s |
| 32x32 one obstacle, build | 5.0 s | ≤ 0.12 s (Phase 1; prototype 0.093–0.094 s) | 0.096 s |
| 32x32 one specular cuboid / 3D 8x8x4 one cuboid, build | 17.1 / 3.07 s | ≤ 0.1 / ≤ 0.3 s (Phase 1; prototype 0.072 / 0.261 s) | 0.080 / 0.230 s |
| 64x64 one obstacle, build | 0.30 s | unchanged (walls already descend) | 0.256 s |
| later steps, 16x16 / 32x32 / 64x64 | 1.3 / 4.6 / 14.8 ms | unchanged | 1.48 / 3.82 / 12.96 ms (16x16: see the log) |
| adder-declared probe, 32x32: kernels / later step / build | 205 / 50.9 ms / 0.092 s | 13 / ≤ 5 ms / ≤ 0.25 s (Phase 2; prototype 0.197 s: the composition the fences blocked) | 13 / 3.72 ms / 0.190 s |
| 32x32 wall derivation on 14 threads, if reached | 1.1–1.2 s | ≤ 0.05 s (Phase 3) | 1.4 ms (8.4 ms on 1 thread) |
| gate-path step at 1 thread, 32x32 / 64x64, one obstacle | 4.86 / 29.6 s | ≤ 2.0 / ≤ 13 s (Phase 4) | 1.63 / 10.9 s |
| gate-path step at 1 thread, 64x64, no obstacle | 1.85 s | ≤ 1.0 s (Phase 4) | 0.650 s |
| gate-path step at 14 threads, 32x32 / 64x64, one obstacle | 1.22 / 4.58 s | unchanged or faster (Phase 4) | 0.999 / 3.08 s |
| `benchmarks/statevector` families, 1 / 4 / 14 threads | 0.2.0 | within noise or faster (Phase 4) | QFT 20q 172 → 79 / 54 → 26 / 31 → 21 ms; brickwork, Trotter, QPE within 3%; `vqe_energy` not run (no openfermion in the 0.2.0 stack) |

Measured on the implementation, this Mac: builds and later steps on all phases; the wall
derivation with the trial stubbed out against the 0.2.0 source build (tables identical);
gate-path steps against 0.2.0 run back to back (4.85 / 27.2 / 1.77 s and 1.11 / 4.01 s
that session), states within 3e-15 of 0.2.0 and byte-identical at 1 and 14 threads.
The price table is calibrated at 1 thread from 14 to 23 qubits.

The Phase 4 targets sit above the prototype (1.67 / 10.2 / 0.744 s): it gives times, not
states, and runs no real diagonal kernel.  The
structured benchmarks in `benchmarks/` and the `bench`-marked tests stay unchanged or get
faster.  The `benchmarks/statevector` families stay within noise or get faster at 1, 4
and 14 threads.  On Linux before review, the gate-path cases also run against Aer with
its thread count read back (`metadata["parallel_state_update"]`).

## Phases

### Phase 1 — descend before deriving

- [x] Trial descent in `_Planner.walk` for spans wider than `K_DERIVE`, with abort before dense and ladder matrices *(2026-12-11)*
- [x] Planner tests, §14 edit *(2026-12-11)*

### Phase 2 — classical glue

- [x] `_fold_classical` in `_finish`, before `merged` *(2026-12-11)*
- [x] Tests, §14 edit, `to_do.md` entry for bounded composition *(2026-12-11)*

### Phase 3 — derivation loop

- [x] Slices once per base; grouping; split basis check; work estimate by groups *(2026-12-11)*
- [x] Slab-parallel, serial kernels *(2026-12-11)*
- [x] C++ tests *(2026-12-11)*

### Phase 4 — gate path

- [x] Controlled-phase and diagonal-block kernels, dispatch, kernel tests *(2026-12-11)*
- [x] Fusion by cost: members kept, priced as written and folded, thread-independent prices, calibration sweep *(2026-12-11)*
- [x] Fusion tests, §14 and `configuration.rst` edits, `to_do.md` entries *(2026-12-11)*

## Deviations log

Against the plan at 739f927 (implementation started without a green-light comment):

- Phase 1: a trial also accepts `Barrier` and `Id` in its gates slices, which the
  derivation steps over.  No trial runs on a span wider than `MAX_COMPOSE_QUBITS` or on a
  span evaluated on integers.  Without the latter, a wide span of tiny classical children
  would keep a trial of `Gates` slices where today derives one table.  The §14 sentence
  and the test rows follow.
- Phase 2: glue is what the derivation evaluates on integers (the trial's predicate,
  `mcx`'s `H · MCZ · H` included), less any slice with a `Barrier`, which stays where
  the user put it and fences the gate path.
- Phase 3: the bound before the first pass is dropped.  The bound is
  `|local| · 2^(n+3)`, so `2^|fixed| ×` (dependent ops) never exceeds it.  Slicing once
  per base makes the pass cheap instead.  The basis check is split per group and per
  assignment, no block outlives its work item, the team size is explicit, and the loop
  stays serial below `2^kParallelNQubitThreshold`.  Phase-only and `cur`-only ops stay out
  of the group key.  The key is the variant sequence itself, `MCZ` keeps its predicate, a
  one-group free reject stays, and an exception in the loop is captured and rethrown.
  Test rows: the pre-bound row is dropped, and a group-key row is added.
- Phase 4 tests: the thread count is fixed per process, so the kernel rows run at the
  default, and a `test_threading.py` subprocess row checks bytes across thread counts.
  The fused-stream thread clause is dropped: `fuse_for_simulation` takes no thread
  input.  The fusion rows move to `test_simulation_fusion.cpp`.
- Phase 4 calibration: prices are per-kernel pass times, not fitted over the benchmark
  families, which check them instead.
- Phase 4 design: dissolved members are priced as written and folded per block, the
  cheaper form emitted; the price switch throws on an
  unpriced type and a test lists the fusible types; `is_diagonal` is shared by dispatch
  and price; the kernels pass csim's fallback threshold as a local constant.
- Phase 4 result: the 16x16 later step is 1.48 ms against 0.2.0's 1.32 ms at the default
  thread count, outside the ±10% the targets allow.  Its six gates kernels are each
  `CX · CX` on a shared control at 17 qubits, which the 1-thread prices keep as two
  passes (42 µs at 1 thread against 208 µs fused); at 14 threads each pass there pays
  about 40 µs of team start-up, so the fused block (76 µs) would win.  Fixed prices cannot
  take both sides, and thread-aware ones would give up bit-identity across thread counts,
  so the 1-thread choice stands.  32x32 and 64x64 later steps are unchanged.
- Scope: `test_simulation_fusion.cpp` replaces `test_fusion_consistency.cpp`;
  `test_threading.py` added.
- §14 *Simulation fusion* also gains "and the kernel a block runs through" in its
  reassociation sentence.
