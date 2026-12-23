# To do

Side quests: fixes and small changes found while working on something else
and not central to that work, parked here so they are not lost.  Each entry
says what changes, why, and where to start, so it can be picked up cold.  An
entry leaves when it lands.  Anything that needs a plan gets its own
`<topic>_plan.md` and an index row in [`README.md`](README.md); this file
never stands in for one.

## Breaking changes waiting for a minor release

Each changes a default, a width, a return value or a class shape, so it rides
a `0.x` minor with whatever else breaks then.

- **Optimisation stages inside `compile_for_device`.**  The binding takes
  `commands, n_qubits, device, router` and routes the rebased circuit as is.
  Intended pipeline: rebase to the routable set, optimise, route, lower
  directed SWAPs, rebase to the full set, optimise, with an `opt_level`
  argument defaulting to O1 and O0 reproducing today's output.  Device-path
  circuits change; `QarpEngine` passes its level, `ResourceEstimator`
  mirrors the staging, §14's pipeline sentence gains the two optimise
  stages.
- **`QROMBlock` default construction.**  Unary iteration becomes the
  default, with `k−1` caller-placed work qubits through `target_qubits`;
  `ancilla_free=True` keeps the current construction.  A default `QROMBlock`
  then needs more qubits and fewer gates.
- **`MPSStateBlock` without a bond register.**  Sliding-window construction
  with `n_qubits = n_sites`.  The block's width changes.
- **Coefficient magnitude in single-operator primitives.**  `HadamardTest`,
  `SWAPTest` and `MirrorTest` take one operator block and never read its
  `.coefficient`, so `|c|` is dropped: `HadamardTest` with `coefficient=2.5`
  returns the value for `c = 1`.  Apply `abs(coefficient)` where the
  primitive can express it, reject a non-unit modulus where it cannot; §18
  oracles for both.
- **`HEABlock` as a tree.**  `src/qarp/blocks/_primitives/hea_block.py` builds
  it as a `SimpleBlock` leaf; its layers are a composition that a
  `CompositeBlockBase` tree expresses.  `isinstance` answers change; ships
  with the symbol-contract regression test.
- **`Consumes.OBSERVABLE` on the engine boundary.**
  `pauli_engine_plan.md` adds the member and makes `StateVector.consumes` a
  property, so a third-party engine that dispatches on `consumes` adapts.
- **Shadow error bar from a certified variance.**  `ShadowEstimate.error`
  puts the empirical `V_hat` where HKP Theorem 1 needs the true variance.
  On an observable driven by rare outcomes `V_hat` is usually 0, and so is
  the bar: `X = 100` with probability `1e-4` over 200 settings misses at
  `K = 8` 98 % of the time against a reported `delta` of 0.037.  Bound the
  variance from above instead, by the shadow norm (state-independent) or a
  confidence bound on `V_hat`.  The same change can report the tighter
  failure bound the half-width already earns: Chebyshev gives each batch
  mean `1/34`, so a median of `K` fails at most `P[Bin(K, 1/34) >=
  ceil(K/2)]`, `2.9e-2` at `K = 1` and `4.8e-5` at `K = 8` against HKP's
  1 and 0.037.  Both change the reported values: `error` widens, and
  `delta` stops being HKP's bound, so a public field changes meaning.
  §18 oracles for each.

- **Per-shot seed overlap on the trajectory path.**  A trajectory run seeds
  shot *s* with `base + s` (`qarp_simulator.cpp:1158`), and `batch_run` seeds
  set *i* with `seed + i` (`:1261`, mirrored by `QarpEngine._sweep`).  So set
  *i* + 1 replays set *i*'s per-shot streams shifted by one shot, and noisy
  `batch_run` sets carry correlated noise.  The circuit stride has the same
  flaw at scale: `_circuit_seed` steps by 100,003, so circuits of one call
  share per-shot streams once `n_shots` exceeds 100,003.  Derive per-shot and
  per-set streams with a hash or `SeedSequence`-style spawn instead of
  addition.  Every seeded noisy or mid-circuit result changes.  Per-set
  seeds follow three conventions today: `QarpEngine` uses `seed + i`, the
  extension template and its notebook spawn from `SeedSequence`, and
  `tests/minimal_engine.py` runs ordinals on across sets.  An active
  `PauliChannelTable` always takes the trajectory path, so this now reaches
  any table user.  Name one convention in §20, and let `check_engine` check
  it: today it asks only that two sets differ.
- **An unrecorded `Measure` means two things.**  A `Measure` with no cbit
  is a no-op on `QarpSimulator.run`'s terminal-measurement fast path, in
  `statevector`, in `exact_result` and at `n_shots=EXACT`, but the per-shot
  path projects on it: `apply_command_trajectory`
  (`src/qarpx/src/simulator/qarp_simulator.cpp`, around lines 627–657) skips
  only the cbit write.  Commands from `first_trajectory_index` on run
  per-shot, so `H, Measure(q) without cbit, H` gives `|0⟩` alone, `|0⟩`
  with a `Reset` after it, and 50/50 with a `Reset` before it or with any
  active noise model or channel table.  §8 calls such a `Measure` malformed,
  and its note that the amplitude views reject any `Measure` is wrong for
  this case.  Either fix changes results that run today: reject it at
  validation, or treat it as dephasing everywhere, which means counting it
  in the C++ `needs_trajectory` and `measurements_are_terminal`, in
  `_MCM_GATES` / `_find_true_mcm`, and in `exact_result`.  Fix §8 with it.

## Additive, no window needed

- **Block interface for remote engines.**  Next up; it gets its own plan.
  `OqtopusEngine` flattens every block to OpenQASM 3 with its values bound,
  one program per parameter set, so the service never sees symbols or
  structure and a parameter-shift gradient resubmits the same circuit for
  every shift.  Sending the block itself needs a stable, versioned format
  for blocks, symbols included: `SimpleBlock`, `QFTBlock` and `qx.Param`
  cannot be pickled, and OpenQASM 3 keeps symbols but not structure.  The
  receiving side needs OpenQARP installed, and its shape is still to be
  settled with the OQTOPUS developers: a job type of its own, or a generated
  script in their server-side execution container (`oqtopus_plan.md`, Out of
  scope).
- **`py.typed` for `qarp`.**  The wheel ships no `src/qarp/py.typed`, so an
  extension's own mypy treats `qarp` as untyped and checks nothing against
  it; `qarpx` already ships its stub as `qarpx-stubs`.  Add the marker, check
  that it lands in the wheel, and extend the CI probe that types `qarpx`
  outside the checkout to a `qarp` name.

- **Gate-path diagonal kernels beyond two qubits.**  `planning_gate_perf_plan.md`
  Phase 4 gives `CP`, `CS`, `CSdg`, `CRz` and diagonal fused blocks their own
  kernels.  Still on the dense paths: `MCZ` with two or more controls (the
  multi-control dense kernel), diagonal runs wider than `fusion_max_qubits`
  (a `CP` ladder as one pass: at most 0–30% beyond Phase 4 on qlbm-qarp's MS
  steps with an obstacle and 20–50% without, a floor proxy), and a diagonal
  `DenseKernel` in structured programs (`qarp_simulator.cpp`'s `DenseKernel`
  dispatch, the planner's `_dense` pricing).  Start at `diagonal_kernel.h`.
- **1-qubit `Custom` through `apply_dense_block`.**  `apply_command` runs a
  1-qubit `Custom` (every product of the single-qubit fold) through csim's
  `single_qubit_dense_matrix_gate`: 1.10 ms at 20 qubits and 4.40 ms at 22,
  one thread, against 0.74 and 2.52 ms through `apply_dense_block` with
  `k = 1`.  Route it there and re-price `kDensePass[1]` in
  `simulator/fusion.cpp`; amplitudes change by rounding, so the fusion pins
  need a look.
- **A thread team that outlives the gate loop.**  Each csim kernel forks and
  joins its own team.  `OMP_WAIT_POLICY=active` takes qlbm-qarp's 14-thread
  32x32 obstacle step from 1.22 to 0.76 s (wake-up 38% of the step) and does
  nothing reproducible at 64x64 or at 1 thread.  One persistent region around
  the dispatch loop would make that the default.
- **csim's x86 SIMD kernels.**  They sit behind `_USE_SIMD`, which no openqarp
  CMake file defines, so x86 wheels run the scalar loops.  Measure on Linux
  x86 against Aer's AVX2 kernels before turning it on.
- **Compose narrow permutations on their own union.**  `Plan.program()` widens
  each permutation kernel to the running table in `add_permutation`; composing
  runs of narrow ones on their union first, capped at 20 qubits for memory,
  moves that cost into planning.  A numpy prototype on qlbm-qarp's 64x64
  comparator-declared step: program 0.308 → 0.117 s, plan 0.068 → 0.248 s,
  build unchanged at 0.374 s; a C++ loop might close the 0.09 s a comparator
  declaration costs there.  Start at `_program.merged` and
  `Program::add_permutation` (`planning_gate_perf_plan.md`, Phase 2).
- **Rounding to a permutation as the user's choice.**  Structured execution
  runs a span within `1e-10` of a permutation as that permutation, and holds
  a declared `Repeat` to `1e-10 / count` (§14).  A repeat that fails the
  bound runs copy by copy as gates: exact, but the block is built in full and
  the cost grows with the count, where one table costs nothing.  1000 `Rx`
  of 1.9e-14 rad repeated 2^20 times are about 10^9 gates; as one table they
  are off by 1e-5.  A ladder's `U` is held to `1e-10` over its largest
  power with no allowance for rounding, so that a phase of `2^-52` survives:
  a `U` of Clifford+T Toffolis, 1e-14 from its permutation, then runs as
  `ControlledPowers` from 15 to 18 ancillas on, and a 9-qubit QPE with 16
  takes 8.7 s where one table took 1.1 s.  The planner cannot tell a rounded
  permutation from a `U` that carries a phase that small; the user can.  The
  user has no say and gets no notice: the tolerance is a constant, the
  planner picks silently, and the rule differs by path (a declared repeat, a
  ladder, a repeat under a dagger and equal children wired one by one each
  have their own).  Wanted: one rule for every path, a setting for the
  tolerance or for rounding on request (an engine argument and a `QARP_*`
  variable, as `structured` has), and a notice when a refused repeat makes a
  build large.  It edits §14, so it needs a plan.  Start at
  `_Planner._table`, `_Planner._copies` and `_Planner._ladder` in
  `src/qarp/_program.py`.
- **A repeat the planner cannot count is rounded copy by copy.**  The bound
  `1e-10 / count` holds only where the planner reads a count from a declared
  `Repeat` (§14).  Two repeats have none, so each copy is planned alone and
  snapped at `1e-10`, and the error grows with the number of copies.  Under
  a dagger: `_Planner._parts` reads no `structure()` declaration there, so
  the dagger of a block that declares a `Repeat` is walked child by child.
  Equal children wired one by one: `_Planner._children` gives every child a
  count of 1, and nothing says the children are the same block.  Three
  `Rx(3.2e-11)` as one step, 4096 copies on 13 qubits beside a permutation:
  the declared repeat matches the gate path exactly, its dagger and the
  same copies as plain children are both off by 1.8e-7.  Wanted: read a
  declaration under a dagger as its parts reversed and daggered, and count a
  run of children that are one block (same source and placement, as
  `_ladder` already does for a controlled `U`), so both pass through
  `_copies`.  The first lifts a §14 sentence, so it belongs in the plan of
  the entry above.  Start at `_Planner._parts` and `_Planner._children` in
  `src/qarp/_program.py`.
- **A composing block drops the placement of the blocks it is given.**  A
  block that places its arguments itself overwrites their `target_qubits`:
  `QPEBlock`, `IQPERoundBlock` and `IQPEBlock` put the probe on the qubits
  after the ancillas whatever `state.target_qubits` says, while the unitary,
  wrapped in a `ControlledBlock`, keeps its own.  With `state` and `unitary`
  both on `target_qubits=[1, 0]`, `X` and `P(π/2)` on local qubit 0, the
  eigenphase is 0.25 and `QPE` and `IQPE` both return 0.0, without an error;
  with the default placement both return 0.25.  `BlockEncodingBlock`,
  `QubitizationBlock`, `SelectBlock` and `HadamardTestBlock` reassign
  `target_qubits` in the same way.  One rule for all of them: honour the
  argument's own placement, or raise for one that is not the default.
  Until then the docs of each should say that the block places its
  arguments.  Start at `_placed_state` in
  `src/qarp/blocks/_primitives/iqpe_block.py` and the `target_qubits`
  assignments in `qpe_block.py`.
- **Unanchored ignore patterns swallow packages of the same name.**
  `.gitignore` lists `build/`, `dist/`, `eggs/`, `sdist/`, `wheels/`, `cover/`,
  `env/`, `venv/` and `private/` without a leading slash, so they match at any
  depth.  A package of that name under `src/qarp/`, such as a toolkit
  `qarp.toolkits.env` or a subpackage `build`, is ignored by git without an
  error (`git check-ignore src/qarp/toolkits/env/__init__.py` names
  `.gitignore:46`), so it never reaches a commit, CI or a wheel.  Anchor the
  patterns that mean a root directory (`/build/`, `/dist/`), or add a test
  that every package under `src/qarp/` is tracked.  Start at `.gitignore:4`
  and `:22-47`.
- **A `CHANGELOG.md` line in the PR checklist.**  Nothing asks a PR for its
  `[Unreleased]` entry: `CONTRIBUTING.md` and the PR template do not mention
  the changelog, so a feature can merge without one and the release PR
  writes it by hand.  Add an author checkbox to both paths of
  `.github/PULL_REQUEST_TEMPLATE.md`, struck through for a PR with no
  user-visible change.
- **Plan text on the plan-only branch.**  `pauli_engine_plan.md` names an
  ABI bump 8 → 9; the counter is 20.  It names paths under `qarp/` and
  `cpp/libqarpx/`; the trees are `src/qarp/` and `src/qarpx/`.  Fix when
  the branch rebases.
- **Installation docs traps, from a clean-clone walk-through.**  "Checking it
  worked" runs `pytest` after a plain `pip install .`, which installs no
  pytest, and sends C++ tests to `bootstrap_qarpx.py --with-tests`, which
  refuses beside a pip install; the route that works is
  `cmake -S src/qarpx -B src/qarpx/build -DQARP_BUILD_TESTS=ON` then
  `scripts/run_cpp_tests.py`, and the script's hint should say so.  On macOS
  every re-run of `pip install -e` needs the `OpenMP_ROOT` define again or
  the backend silently rebuilds serial.  `build_docs.sh` says one intersphinx
  warning remains; the build shows nineteen duplicate-description warnings
  for `SamplingDistribution`, documented twice on `docs/api/qarp.rst`.
- **`OqtopusEngine` checks the device basis at construction.**  The
  transport's `get_device` serves the topology JSON only and
  `device_from_oqtopus` assumes `x, sx, rz, cx`, so a device with another
  basis fails the job at the gateway, after queuing.  The cloud record's
  `basis_gates` is maintained by hand and is not authoritative; the OQTOPUS
  developers plan to have the gateway publish its supported gates.  Once it
  does, widen `get_device` to carry that list, have `LocalOqtopusTransport`
  serve the `sx_rz` set by default, and raise `CapabilityError` when the
  four are not all present.  Start at `src/qarp/engines/_oqtopus/_transport.py`
  and `src/qarp/devices/_oqtopus.py`.
- **`OqtopusEngine` checks the device's shot limit before submitting.**
  The gateway reports `max_shots` but nothing enforces it, and the cloud
  device record does not carry it, so an `n_shots` above the device's limit
  queues and may fail at runtime.  The OQTOPUS developers can add the field
  and submit-time validation.  Once the record carries it, have
  `get_device` pass it through and raise `CapabilityError` at `build` when a
  primitive's resolved shots exceed it; no fixed cap, the limit varies by
  device.  Start at `src/qarp/engines/_oqtopus/_transport.py` (`oqtopus_plan.md`
  open item 8).
- **Refuse readers of the per-shot register on a counts-only engine.**
  `CuttingPrimitive` and the QPD path read `cbit_history`, which
  `OqtopusEngine` leaves empty, and raise `RuntimeError` at `run`, after the
  job has run.  Add `requires_cbit_history` on the two primitives and
  `provides_cbit_history` on engines, checked in `Engine.build` next to the
  `requires_noiseless` check in `src/qarp/engines/_engine.py`; the engines
  package cannot name the primitives (`test_layering.py`).
- **`QARP_BLAS_THREADS` default on bare metal.**  The `limit` default
  and the pool's standing as opt-in rest on WSL2 timings, where OpenBLAS
  at 12 threads is slow on its own.  Repeat the Threads measurements of
  `openblas_thread_sharing_plan.md` on bare-metal Linux and revisit the
  default from them.
- **`check_untyped_defs` for `tests/`.**  `compiled_backend_stubs_plan.md`
  turns it on for `src/qarp/` only, so unannotated test bodies, which is nearly
  every test, are still unchecked.  It reports 762 errors in 134 test files
  on macOS, 416 of them `arg-type`.  It touches nearly half the test files,
  so it gets its own plan.
- **`qarp` typed for its users.**  `qarp` ships no `py.typed`, so user code
  sees it untyped.  Running mypy over the example notebooks and the docs
  snippets finds four gaps to close before it does: a list of Python blocks
  of different kinds infers as `list[_BlockMixin]`, which a
  `Sequence[QarpBlock]` parameter rejects, so the six classes need one
  shared typing base; `PreparesKnownState`'s members are attached by
  `setattr`, so mypy sees none of them on the state blocks;
  `run()` returns `PrimitiveResult`, `float | complex | SamplingDistribution`,
  so 45 notebook and docs sites must narrow a result before reading it, which
  a return typed by primitive kind would remove; and a `MonteCarlo` walker's
  `state_data` is `np.ndarray | AnyBlock`, so 3 notebook cells must narrow it.
- **`Sampler(postselect=PostSelection(...))`.**  Applying post-selection
  inside `Sampler.run()` waited on a result type that could carry
  `success_rate` without breaking the dict return; `SamplingDistribution`
  carries `n_shots` the same way.  Post-selected qubits must be measured and
  leave the key.
- **`QarpEngine`'s plan cache is bounded by count, not size.**
  `_PLAN_CACHE_SIZE` (`src/qarp/engines/_qarp_engine.py`) keeps 64 programs of
  the built path, whatever their tables weigh: sixteen distinct 22-qubit
  permutation circuits held 517 MB after every primitive was gone, and 64
  such tables at 26 qubits reach 32 GB.  Bound it by the bytes its
  permutation tables and dense matrices hold.
- **`_plan_unbuilt` is not cached.**  Every `Engine.build` collects an
  unbuilt circuit's parts again, flattening its plain parts: `PauliAveraging`
  flattens a shared ket once more per group on every build, and a
  parametric ket is flattened only to be declined.  A cache would need a
  key for an unbuilt composition, which has no stream to digest.
- **A parametric planned program copies its tables on every binding.**
  `Program::substituted` (`src/qarpx/src/simulator/program.cpp`) copies
  every permutation table and dense matrix by value, and `QarpEngine`
  substitutes a parametric program once per `run(params)` and per
  `batch_run` set.  Structural kernels never hold a parameter, so a built
  circuit with one rotation beside a large permutation copies the
  permutation each time: about 0.013 s per 2^22-entry table per set.  Hold
  the tables behind a shared pointer, so substitution copies only the gate
  kernels.
- **Rebuilding a simulator result with no cbits.**  A trajectory run with
  `n_cbits == 0` returns one empty `cbit_history` row per shot, and the
  `SamplingResult` constructor rejects any row when `n_cbits == 0`, so
  forwarding `cbit_history` verbatim fails.  The guide's merge example
  special-cases it; the constructor docstring and §14 do not say so.  Accept
  empty rows, or document the case.
- **Readout error in `PauliChannelTable`.**  A row after a `Measure` is
  rejected, because the flip would reach the counts bit but not the
  recorded cbit, and a row on a later command flips the state only.  No row
  flips the recorded bit, so a readout error is not expressible.
- **`check_engine` on a noisy engine checks no value.**  The analytic values
  run only with `noiseless=True`; the noisy leg checks the modes and one
  sign.  A wrong noise rate passes.  Add a noisy oracle, for example a
  one-qubit Pauli channel whose counts follow analytically.
- **A noiseless sampling-only engine cannot run `requires_noiseless`
  primitives.**  The noiseless guard reads `provides_amplitudes`, the only sign
  an engine without a `noise_model` gives that it is noiseless, so an engine
  that samples exactly but has no amplitudes is refused `PauliShadow`.  A
  declared `noiseless` capability, defaulting to `provides_amplitudes`, would
  lift this without breaking an existing engine.
- **Qubit bounds in the simulator kernels.**  `QarpSimulator.statevector`
  and `run` do not check command qubits against `n_qubits`: a qubit just
  read out of bounds, so a qubit above the register gives wrong results or
  a crash: an `H` on qubit 3 of one qubit gives a `statevector` of norm
  0.5 in one run and kills the process in others, and qubit 30 of two
  segfaults.  `exact_result` checks in Python; the kernels should raise
  `ValueError` themselves, so every caller is covered.
- **The extensions guide's code blocks never run in CI.**  The docs checks
  resolve imports and run ruff's undefined-name check only, so the example
  engine in `docs/source/extensions.rst` can drift from the code while
  `tests/minimal_engine.py`, a separate class, keeps passing.  Execute the
  page's blocks in one namespace and run `check_engine` on the engine.
- **`iterativePCE` checks its PCE arguments only at `run()`.**  It keeps a
  shallow copy of `pce_kwargs` and builds the inner PCE in `run()`
  (`build()` is a no-op), so a caller who changes a mutable argument such as
  `gradient_options` before `run()` changes the run, and `gradient_options`
  without a gradient, or with `spsa_seed`, raises at `run()` rather than at
  construction, unlike every other variational algorithm.  Copy and check the
  arguments at construction.
- **`"default"` checks its options late.**  An explicit gradient method checks
  its options before anything else; `"default"` checks them after the
  primitives are validated and resolved, so another error is reported first,
  and with no primitive built `"default"` plus options raises while an
  explicit method returns `[]`.  Harmless; align the two if the order
  matters.
- **`RouterKind` and `OptLevel` are not on §20's surface list.**  They are the
  types of `compile_for_device(..., router=)`, `RoutingOptions.router` and
  `transpile_and_optimize(..., level=)`.  Each has a default, so an extension
  can avoid them; list them if one needs to choose.
- **Gradient groups share shot seeds.**  When `_default_gradient_method`
  resolves different primitives to different methods, `compute_gradients`
  evaluates each method's group with its own `_sweep`, and engines restart
  the per-circuit seed ordinal at 0 in every sweep.  Sampled primitives in
  different groups then draw the same shots: two identical
  `PauliAveraging(Z0)` split into a finite-difference and an SPSA group give
  equal estimates.  Only hook-chosen mixes are affected.  Carry the ordinal
  across the groups' sweeps, which needs a way to pass an offset to `_sweep`.
