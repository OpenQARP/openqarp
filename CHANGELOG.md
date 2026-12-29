# Changelog

All notable changes to OpenQARP are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/); `RELEASING.md` gives how it reads
`0.x` versions.

## [Unreleased]

### Added

- Extension contract: `Engine._default_gradient_method(prim)` is a documented
  optional hook (§20).  It returns the concrete method `"default"` resolves to
  for each primitive, which must be declared.  An engine whose noise depends
  on the parameters, and so declares only finite differences and SPSA,
  returns one of them, and `run_gradient(method="default")` and
  `VQE(gradient=True)` then work on it.  A hook returning `"default"` or an
  unknown name raises `CapabilityError`.
- `qarp.engines.exact_result(commands, n_qubits, *, simulator=None,
  initial_state=None)`: the exact distribution of a circuit whose
  measurements are all terminal, as `n_shots=qarp.EXACT` computes it.  It
  raises `CapabilityError` on a true mid-circuit operation and `ValueError`
  on a command outside `n_qubits`.
- `gradient_options` on `VQA`, `VQE`, `QAOA`, `SSVQE`, `VQD`, `AdaptVQE`,
  `AdaptVQD`, `PCE` and `cPCE`, and through `iterativePCE`'s PCE arguments.
  It is passed to `Engine.run_gradient` as `options` at every gradient call,
  for example `{"fd_eps": 0.05}` with `gradient="finite-diff"` on a sampling
  engine.  Given without a gradient it raises `ValueError` at construction
  (at `run()` for `iterativePCE`), and it refuses `spsa_seed`, which would
  fix the SPSA direction for the whole run.
- Extension contract: §20's stable surface lists the `qarpx` names that
  routing and compiling need — `RoutingOptions`, `RoutingResult`,
  `qx.CompiledCircuit`, `Architecture`, and the members of `Transpiler`,
  `Device`, `PauliChannelTable` and `NoiseModel` that extensions read.
- Extension contract: §20 lists `Command.remap_qubits`, the only way an
  extension can place an existing command, such as a `Measure` that records
  a cbit, on other qubits: no listed constructor takes cbits (#67).
- Wheels for web pages: `micropip.install("openqarp")` works in Pyodide 314
  (Python 3.14) and in Pyodide 0.29.4 and later 0.29 releases (Python 3.13).
  `docs/source/installation.rst` has a page to start from and lists what a
  page cannot do.

### Changed

- `run_gradient(method="default", options=...)` checks the options against
  the methods `"default"` resolves to, instead of rejecting every option,
  and differentiates each resolved method's primitives as one group.
- §14 and §20 say that `engine.noise_model` is the attribute of a
  `qx.NoiseModel`, read by the base to refuse noiseless-only primitives; an
  engine with its own noise model names it differently.

### Fixed

- `QMEGS` returned the same eigenvalue twice and missed another for most
  trial states whose overlaps with the target eigenstates differ.  The
  exclusion interval `alpha / T` around each peak found was too narrow, for
  two reasons.  `alpha` was less than a quarter of what the proof of
  Theorem 1 in arXiv:2402.01013 needs; it is now
  `3 sqrt(2 log(8 / (p_min - p_tail)))`.
  `run()` also replaced the time window `T` by the range of the sampled
  times, about `2 T` at the default `sigma`; it now keeps the `T` it was
  given, so the search grid `q / T` is coarser by the same factor.
  Eigenvalues closer than `alpha / T`, about `7 / T`, need a larger `T`.
- A register too large to hold raises instead of ending Python or returning a
  wrong result.  `QarpSimulator` did not check `2**n_qubits`: `statevector`,
  `expectation` and `run_gradient` could crash the interpreter or end it with
  "Out of memory", and at 64 qubits `statevector` returned an empty array and
  `run` returned counts.  A size no array can have (more than 58 qubits, or 29
  for `unitary_matrix`, on a 64-bit machine) raises `ValueError`, and a failed
  allocation raises `MemoryError`.
- `QarpSimulator.statevector` and `run_gradient` free the state's memory when
  they reject an `initial_state`.
- Automatic circuit partitioning could return a fragment wider than its
  capacity.  When the connected components fitted without a cut, packing
  sorted their sizes in place, which detached the sizes from their qubit
  groups: four qubits with one CX on qubits 1 and 2 and capacities `[2, 2]`
  gave widths 1 and 3.

## [0.2.1] - 2026-12-21

### Added

- `qarp.algorithms.IQPE`, iterative phase estimation: `n_bits` bits of an
  eigenphase on one ancilla, one bit per round, the inverse QFT replaced by
  phase corrections from the bits already read.  By default it runs a
  classical loop of one circuit per round, each bit the majority vote over
  that round's shots, on every engine and under `n_shots=qarp.EXACT`;
  `dynamic=True` runs one circuit that measures, resets and reuses the
  ancilla with classically conditioned corrections, whose shot distribution
  is that of textbook QPE.  See `examples/algorithms/composite/mwe_iqpe.ipynb`.
- `qarp.blocks.IQPERoundBlock`, one round of the classical loop, and
  `qarp.blocks.IQPEBlock`, the whole dynamic circuit.
- `Sampler(measured_cbits=...)` reads the end-of-shot classical register
  instead of qubits, so a measured-then-reset qubit can be read.  Finite
  shots only, and only on an engine that records the register:
  `Engine.supports_cbit_readout`, `True` on `QarpEngine`; other engines raise
  `CapabilityError` at build.
- `qarp.engines.OqtopusEngine`, the first remote engine: it runs
  counts-consuming primitives on an OQTOPUS device through sampling jobs.
  It compiles every circuit for the device itself, to the `x, sx, rz, cx`
  basis and the directed coupling map of the service's `device_info`, and
  submits one OpenQASM 3 program per circuit with server-side transpilation
  switched off; counts come back in logical qubit order.  `Sampler`,
  `PauliAveraging`, VQE and the parameter-shift, finite-difference and SPSA
  gradients work unchanged, and `batch_run` submits every job of a sweep
  before waiting once, so a parameter-shift gradient is one round trip.
  What a remote device cannot do raises `CapabilityError` before any job is
  submitted, and `mitigation_info` is forwarded to the service's readout
  mitigation.  See the *OqtopusEngine — remote execution* section of the
  engines page and `examples/engines/mwe_oqtopus.ipynb`.
- `qarp.engines.RemoteOqtopusTransport`, the default transport, over the
  `oqtopus-client` SDK that the new `oqtopus` extra installs
  (`pip install "openqarp[oqtopus]"`), which keeps polling through rate
  limiting, server errors and lost connections until the engine's `timeout`;
  `LocalOqtopusTransport`, which runs
  the same programs on the local simulator with no extra and no credential;
  and the `OqtopusTransport` protocol both implement.
- `qarp.devices.device_from_oqtopus`: a `Device` from the service's
  `device_info`.
- `qarp.errors.RemoteJobError`, raised for a job the service fails or
  cancels, carrying `job_id`, `status` and the service message.
- The `sx_rz` rebase target, `{X, SX, Rz, CX}`: `qx.sx_rz_gateset()` and the
  `"sx_rz"` rule set, which rewrites every other single-qubit gate as an
  `Rz·SX·Rz` sandwich with its exact global phase.
- The extension contract (conventions §20): what a package outside this
  repository may build on, and how core treats it.  The `Engine` hooks a
  third-party engine implements keep their underscored names and are
  documented, with reserved attribute names and a signature test.  The guide
  is the new *Extensions* page, and `templates/extension/` is a minimal
  package to copy, tested in CI.  See
  `examples/engines/mwe_extension_engine.ipynb`.
- `qarp.toolkits`, the namespace for domain toolkits: code that states a
  problem in one application domain's terms, turns it into objects the rest of
  `qarp` takes and reads results back.  Nothing else in `qarp` imports it, and
  a toolkit uses the public paths of `qarp` only (conventions §15).  It holds
  no toolkit yet.
- `qx.PauliChannelTable`: Pauli channels attached to command indices, passed
  to `QarpSimulator.run` as `pauli_channels=`, and to `batch_run` as a list:
  a one-element list shared by every parameter set, or one table per set.  One-qubit rows
  carry `(p_x, p_y, p_z)`, two-qubit rows the 15 `PauliChannel2q`
  probabilities.  A row may name a qubit the command does not touch, so
  spectator and crosstalk errors are expressible.  An active table takes the
  trajectory path.
- A `qx.SamplingResult` constructor, `SamplingResult(counts, n_shots,
  n_qubits, *, n_cbits=0, cbit_history=())`, with full validation, so an
  engine written in Python returns the common result type.
- `qarp.testing`: `check_engine(make_engine)` and
  `check_resource_modeler(modeler)`, conformance checks against the
  extension contract that raise `AssertionError` naming the failed check.
- `Engine.supported_consumes`, the `Consumes` members an engine handles.  The
  base default is `{COUNTS}`; `QarpEngine` and `CudaqEngine` declare
  `{COUNTS, AMPLITUDES}`.
- `Engine.__init__(*, seed=None, n_shots=10_000)`, which a subclass calls
  first.
- `qarp.engines.CompiledCircuit`, the compiled-circuit record an engine's
  hooks receive, is exported.

### Changed

- The `qarpx` ABI is 20.  An editable checkout reinstalls after pulling,
  or `import qarp` refuses the old build.
- `qarp.engines.Runnable` gains the members `measured_cbits` and
  `initial_state_at`.  Engines read both with `getattr`, so a class written
  without them still builds and runs, its `initial_state` unpadded; a static
  check against the protocol asks for them.
- An `Engine` subclass declares the `Consumes` members it handles in
  `supported_consumes`, which defaults to `{COUNTS}`.  A subclass that serves
  `AMPLITUDES` primitives, such as `StateVector`, without declaring it raises
  `CapabilityError` at build.
- Structured execution plans the children of a span wider than 10 qubits
  before deriving the span's own permutation table, and keeps them when they
  plan to permutations and classical gates.  Classical gates between
  permutations join the nearest permutation that covers them.  On
  qlbm-qarp's multi-speed lattice Boltzmann steps with obstacles, building
  the program drops from 4.4 to 0.1 s at 32x32 and from 17 to 0.08 s with a
  specular wall, with the same kernels, or fewer with a specular wall.
- Deriving a permutation table simulates each distinct sliced stream once and
  runs the derivation's own loop in parallel instead of each gate: a 32x32
  wall derives in 1.4 ms on 14 threads instead of 1.05 s.  Some spans the work
  bound rejected before now derive.
- `QarpSimulator` runs `CP`, `CS`, `CSdg` and `CRz` as diagonal kernels, a
  one-control `MCZ` as `CZ`, and a diagonal fused block as one multiply per
  amplitude.  Fusion keeps a block only when its pass costs less than its
  gates, with fixed per-kernel prices, so the fused stream is the same at
  every thread count.  Amplitudes change by floating-point rounding only.
  One gate-path step of qlbm-qarp's 64x64 lattice with an obstacle drops
  from 27.2 to 10.9 s at one thread and from 4.0 to 3.1 s at 14.  On
  registers of about 17 qubits at many threads some two-gate blocks now run
  unfused: qlbm-qarp's 16x16 step takes 1.48 instead of 1.32 ms at 14
  threads.
- `QITE` checks capabilities instead of the engine class: it needs
  `supports_initial_state` and a host statevector simulator, and the error
  names the missing capability.
- A `requires_noiseless` primitive is also rejected by an engine reporting
  `provides_amplitudes = False`, with or without a `noise_model` attribute.
- `QarpEngine` and `CudaqEngine` validate `n_shots`: 0 or a negative value is
  a `ValueError`, a `bool` or a float a `TypeError`.  `np.integer` and
  `Shots.EXACT` are accepted.

### Fixed

- Controlled powers lost normalisation at large exponents.  The kernel built
  `U^(2^b)` by repeated squaring, which doubles the departure from unitarity
  at each step: probabilities summed to 1.00002 at exponent 2^40, 1.02 at
  2^50 and grew without bound beyond.  Every eighth square now takes one
  Newton–Schulz step back towards the unitaries, so a power's departure from
  unitarity no longer grows with the exponent: it stays of the order of 2^8
  times that of `U` itself.
- A block within `1e-10` of a permutation ran as that permutation even when
  repeated: a near-identity `U` raised to a large power lost a phase that
  the power makes large.  A span applied `count` times must now hold within
  `1e-10` divided by the count to run as a permutation, but not below its
  own rounding (one machine epsilon per gate, times the gate's angle above
  1 rad, at least 16), nor above `1e-10`; a repeat that does not is walked
  copy by copy under the same bound.  A controlled `U` repeated as a ladder
  must hold within `1e-10` divided by its largest power, with no floor,
  else it runs as a controlled-powers kernel.  A coupling of `1e-14` or
  less no longer escapes these bounds: `Rx(θ)` below `2e-14` rad kept its
  angle out of every power.  The count is that of a declared `Repeat`, not
  under a dagger.  QPE over a `U` built from rounded gates, such as
  Clifford+T Toffolis, is slower for it from 15 to 18 ancillas on, where its
  ladder no longer runs as a permutation.
- Circuit plots of hybrid programs.  `plot()` raised `ValueError` for a block
  with a gate or a reset after a measurement, or with a qubit measured
  twice, and drew every measurement in the last column.  A measurement
  followed by anything else on its qubit, or whose bit a later condition
  reads, is now drawn where it happens; measurements that close their wire
  share the last column.  A reset is drawn as the box `|0>` and a barrier as
  a dashed line.  A barrier with no qubits was left out of the plot; it now
  fences every wire.  Gates under a classical condition were drawn as
  unconditional gates; they are now joined to a classical wire that names
  the condition (`c0=1`), and the measurement that writes the bit points to
  the same wire.
- Circuit plots with long labels.  Gate boxes and block boxes had a fixed
  size, so a label such as `Ry(0.8)` or a block name ran over its box and
  over the neighbouring gates.  Boxes and their columns now grow to fit the
  label, and the default figure size follows the drawn circuit; a narrower
  `figsize` still squeezes them.
- A primitive with `initial_state` now runs on a register wider than its block:
  a `QarpEngine` device wider than the block, or a `StateVector` operator wider
  than the ket.  A seed of the block's own width is padded, the extra qubits
  starting in |0⟩; a seed of the register's full width runs as before, and
  any other length is a `ValueError`.
  `Sampler` and `StateVector` raised `ValueError` there, and so did the
  adjoint gradient.
- `integrals_from_mf`, `unrestricted_integrals_from_mf`, and
  `active_space_from_mf` now honor PySCF density fitting and use custom
  `mf._eri` AO integrals when density fitting is disabled. The change also
  applies to `fermion_operator_from_mf` through `integrals_from_mf`.
  `active_space_from_mf` transforms only active MOs, preserves the high-spin
  ROHF reference occupations, and raises `ValueError` for invalid active
  windows that previously returned incorrect results.
- `SimpleBlock.from_qasm3` resolves registers by name.  It ignored the name
  in `qubit[N] name;` and in every operand, so a program with two qubit
  registers was read onto the qubits of the last one (`cx a[0], b[0]` became
  a CX of qubit 0 with itself), an undeclared register was accepted, and a
  bit register not called `c` was rejected.  Registers now take flat indices
  in declaration order, as in `from_qasm2`, and an undeclared register, a
  register declared twice, a register named after a keyword such as
  `measure` or an index past its register is an error.
- `SimpleBlock.from_qasm3` accepts `c = measure q;`, `reset q;` and
  `barrier q;` on whole registers, and `barrier;` with no operand, which
  `to_qasm3` writes for a barrier over every qubit and which `from_qasm3`
  refused, so such a block did not read back.  A gate on a whole register (`h q;`) is
  still rejected, now with a message that says so.
- `SimpleBlock.from_qasm3` read a condition comparing a bit with an integer
  other than 0 or 1 as a comparison with 1: `if (c[0] == 2)` ran its body
  whenever `c[0]` was 1, though a bit never equals 2.  Such a condition is
  now an error.

## [0.2.0] - 2026-11-13

### Added

- `qarp.algorithms.QSCI`, quantum-selected configuration interaction.  It
  samples one block or a sequence of blocks in the computational basis, or
  takes a `distribution` gathered elsewhere, keeps the most frequent
  configurations of the `n_electrons` sector and diagonalizes the
  Hamiltonian exactly in the subspace they span.  `max_subspace_dim` and
  `prob_threshold` bound the selection, `n_roots` sets how many eigenpairs
  `run()` returns, and a sequence of time-evolved blocks gives the
  time-averaged TE-QSCI.  See
  `examples/algorithms/composite/mwe_qsci.ipynb`.
- `qarp.algorithms.AggregatedMonteCarlo` and `ResidentEvolutionConfig`:
  Monte Carlo that holds all walkers on a basis label as one signed
  population and keeps exact FP64 transition columns on the GPU across
  steps and trajectories.  It needs a `CudaqEngine` in its default
  StateVector/FP64 configuration and a build with
  `QARP_WITH_CUDAQ_SEMICLASSICAL=ON`, which is off by default;
  `qx.montecarlo_available()` reports it.  `MonteCarlo` is unchanged.  See
  the *Native aggregated Monte Carlo* section of the installation page and
  `examples/algorithms/composite/mwe_montecarlo_gpu.ipynb`.
- `qarp.operators.ComputationalBasisSector`: disjoint qubit partitions with
  fixed Hamming weights, with `contains`, `dimension`, `labels`,
  `sample_labels` and `spin_resolved`.
- `TrotterAnsatzBlock.generator_groups()`: the commuting Pauli groups of
  each generator before Suzuki scaling, read without building the block.

- Structured execution.  `Block.statevector` and `QarpEngine`'s sampling
  paths read the block tree and run each piece as the cheapest exact kernel:
  a basis-state permutation as one gather, a small block as one dense
  matrix, a ladder of the same controlled block as one controlled-powers
  kernel, and the rest as fused gates.  A circuit with no such structure
  runs exactly as before.  `structured=False` on either turns it off and
  `QARP_STRUCTURED` sets the process default.  A block may declare its
  permutation with `classical_action` (`ModularMultiplicationBlock` does)
  or its composition with `structure()` and `qarp.blocks.Repeat`
  (`QPEBlock` and `DOSQPEBlock` do); `Block.kernels()` lists what
  `statevector` would run, and `Engine.kernels(primitive)` what `run()`
  and `batch_run` execute for each circuit of a built primitive.  See §14 of the
  conventions and the *Structured execution* section of the configuration
  page.
- `optimization_level` on `Block.statevector` and `QarpEngine`: the
  transpiler level applied to the gate slices after planning, or to the
  whole stream on the gate path.
- `qarp.SamplingDistribution`, the read-only result of `Sampler` and
  `PostSelection.apply`: aligned `outcomes` and `probabilities` arrays,
  `n_bits_measured`, `n_shots`, `probability_of`, `to_dict`, `from_dict`,
  `counts`, `standard_errors`, `marginal`, `to_dense`,
  `parity_expectation`, `top`, `most_likely`, `total_variation`,
  `hellinger_fidelity` and `sample`.
- `QARP_BLAS_THREADS`: `limit`, the default, lowers numpy's and scipy's
  OpenBLAS thread count to qarp's at the first simulation; `pool` also runs
  their parallel jobs on a qarpx-owned pool whose workers sleep as soon as a
  call ends; `native` leaves OpenBLAS untouched (see *Changed*).
- `examples/engines/mwe_structured_execution.ipynb`.
- Type information for the compiled backend.  The wheel ships a stub for
  `qarpx` as the `qarpx-stubs` package, so an editor shows the signatures
  of `import qarpx as qx` and mypy and pyright check calls into it.
- The raw `qarpx` block methods take keyword arguments, with the names the
  Python blocks use (`q`, `angle`, ...).  `cu`'s `gamma` is required on a
  raw block and defaults to 0 on a Python one.
- `qarp.blocks.QarpBlock`, the union of the Python block classes, for
  annotating code that reads members a raw `qx` block lacks (`.symbols`,
  `parameter_map`).  It works with `isinstance`.
- `qx.__with_symengine__`: whether the build has symbolic coefficients.
- A `ConditionalBlock` with only an `else_body`: pass `then_body=None`.
- `qarp.PrimitiveResult`, returned by `PrimitiveAlgorithm.run` and the
  element type of `Engine.run` and `Engine.batch_run`: a `float`, a
  `complex` or a `SamplingDistribution`.

### Changed

- The Python package lives at `src/qarp/` and the C++ project at
  `src/qarpx/`; `cpp/libqarpx/` is gone.  Import names, module paths and the
  wheel are unchanged.  A checkout re-runs its editable install with the same
  options in every worktree, configures CMake with `-S src/qarpx`, and reads
  the stub from `src/qarpx/python/qarpx.pyi`.  Until the install is redone,
  `import qarp` fails with `FileNotFoundError` for `qarp/__init__.py`.
  Delete the old checkout's leftover `cpp/` and `qarp/` trees; both are
  ignored, so `git status` does not show them.
- `Engine.batch_run` reuses the circuits a prior `build()` compiled, with
  `rebuild=False` the default, and raises `RuntimeError` for a primitive that
  has circuits but none compiled: build first, or pass `rebuild=True`, which
  compiles every primitive afresh.  A sweep after `build()` on an unchanged
  engine no longer recompiles.  A sweep no longer changes the primitives
  `run()` and `run_gradient()` evaluate: they stay those of the last `build()`.
- `Sampler` and `PostSelection.apply` return a `SamplingDistribution`
  instead of a `dict`, and `SamplingDictionary` is a read-only `Mapping`
  alias.  `isinstance(result, dict)` and mutating a result no longer work;
  `to_dict()` returns a plain dict.  Keys and probabilities are unchanged.
- A primitive implements `circuits()`, the block trees it runs over its
  inputs as given, in place of `build()`; `PrimitiveAlgorithm.build()`
  builds nothing, and the engine plans a declared structure before building
  it.  A primitive that populated `sub_blocks` in its own `build()` moves
  that code to `circuits()`.
- `QPE` and `DOSQPE` on a `QarpEngine` without a device no longer build
  their controlled-U ladder: the run goes through one controlled-powers
  kernel whatever the ancilla count and `block` stays unbuilt.  Any
  primitive over such a block is planned the same way, `PauliAveraging`
  included.
- `QarpEngine.batch_run` evaluates each parameter set as `run()` does: a
  finite-shot sweep runs a planned circuit's kernels instead of its gates,
  and accepts a `Sampler`'s `initial_state`; it raised before.  Seeded
  counts of a circuit with no plan are unchanged.
- `MirrorTest` accepts an input narrower than its working register and
  places it on the low qubits; it raised before.
- A primitive keeps its compiled circuits as `CompiledCircuit` records in
  `prim.compiled`, each stamped with the engine settings it was compiled
  under; `compiled_circuits` and `_n_qubits_list` are read-only views of
  them.  `QarpEngine` runs a counts circuit that needs no trajectory as a
  program and binds each parameter set in C++, which makes a `batch_run`
  sweep of a narrow, deep circuit about 10% faster.
- OpenBLAS's thread count in numpy and scipy is lowered to qarp's
  (`QARP_NUM_THREADS`) at the first simulation, so a BLAS call no longer
  leaves a worker spinning on every logical CPU against the next simulator
  call (a 16-qubit `statevector` right after a norm: 108 ms to under 8 ms).
  A count set in `OPENBLAS_NUM_THREADS` or in code is kept, and
  `QARP_BLAS_THREADS=native` restores the previous behaviour.
- `is_built` is a read-only property on raw `qx` blocks, as on the Python
  blocks.  `b.is_built()` and `qx.Block.is_built(b)` become `b.is_built`.
- `build()` on a raw `qx` block returns the block instead of `None`.
- `block.symbols` is a tuple on every block that has a registry, and reading
  it before the block has one raises `RuntimeError` where it returned `None`:
  build the block, or declare its symbols in the constructor.  A
  `block.symbols is None` probe for built-ness is `not block.is_built`, and
  code that narrowed the `Optional` can stop.
- A gate method, or `set_commands` with any command, called on a block
  that holds other blocks (composite, controlled, conditional) raises
  `TypeError`; the gate was recorded and never run.  Add it to a block it
  holds instead.
- Three attributes no longer hide gate methods of the same name:
  `AmplitudeAmplificationBlock.state_preparation` and
  `AmplitudeEstimationBlock.state_preparation` are `state_preparation_block`,
  and `OrbitalRotationBlock.u` is `rotation_matrix`.
- `qx.Command` checks a gate's qubit and parameter counts and raises
  `ValueError` on a mismatch; MCZ and Barrier, which take any number of
  qubits, are checked for taking no parameter.  It reads anything integer
  (`__index__`: an `int`, a numpy integer, a `bool`, a sympy `Integer`, a
  0-d integer array) in the second position as a qubit.
  `Command(CX, 0, np.int64(1))` builds the CX; it built a one-qubit CX
  carrying angle 1.  `Command(Rz, 0, 1)` raises; pass the angle as a float
  or a `qx.Param`.
- `qx.Command == other` returns `False` for an object of another type; it
  raised `TypeError`.
- `QubitOperator.substitute` and `free_symbols`, and their
  `FermionOperator` counterparts, exist on every build and raise without
  SymEngine.  Code that tested for the methods reads
  `qx.__with_symengine__`.
- `sparse_matrix` on both operator classes is a compiled method, also on a
  bare `import qarpx`.  It cannot be pickled or read by
  `inspect.signature`, and a non-integer `n_qubits` raises `TypeError`.
- `qx.bravyi_kitaev`, `qx.qubit_operator_coo` and `qx.fermion_operator_coo`
  raise `TypeError` on a non-integer `n_qubits`, as `sparse_matrix` does;
  they raised `RuntimeError: std::bad_cast`.
- `TermwiseHadamardTest` takes its operator blocks as any sequence; a tuple
  raised `TypeError`.
- `Engine.build` takes a `Sequence` of primitives.  A subclass that
  annotates the parameter `list` widens it to `Sequence`.
- The variational algorithms annotate their block parameters with
  `QarpBlock`.  A raw block there raised `AttributeError` and still does;
  wrap it, `CompositeBlock([raw_block])`.  `PauliShadow` takes a
  `QarpBlock` ket and raises `TypeError` on a raw one, with the same
  migration.
- mypy finds the `qarpx` stub, so an `ignore_missing_imports` for `qarpx`
  no longer applies, and a call the stub does not describe (an `np.int64`
  qubit index, an attribute set on a block) is reported.  To opt out, set
  `follow_imports = skip` and `follow_imports_for_stubs = True` for `qarpx`.
- The `qarpx` ABI is 17.  An editable checkout reinstalls after pulling,
  or `import qarp` refuses the old build.
- `ShadowEstimate.delta` is an upper bound on the failure probability at
  the estimate's `n_batches`, today HKP's `min(1, 2 e^{-K/2})`, instead of
  the `delta` that was requested: an explicit `n_batches`, or a family
  estimated with `expval_many`, changed the count without changing the
  field.  At `n_batches=1` the formula exceeds 1, so the field reports 1.
  An exact constant reports 0 and `n_batches=1`.  An estimate from
  `expval_many` carries its own bound, at most `delta / M`, where it
  carried the family's `delta`; the family's joint bound is
  `min(1, sum(r.delta for r in results))`.  `expval` and `expval_many`
  check `delta` even when `n_batches` is given, and reject `n_batches < 1`
  for a constant too.  The `n_batches` that `expval` and `expval_many`
  derive from `delta` can be one higher, where float rounding of the log
  left the bound a few ulp above `delta / M`.

### Removed

- `Engine.prepare_structured_qpe`, `StructuredQPEPlan` and the
  `QarpSimulator.simulate_qpe_structured` and `simulate_dosqpe_structured`
  bindings.  Structured execution covers their case for any block.
- `BlockEncodingBlock.lambda_factor()` and the same method on the LCU
  projector blocks; read `lambda_norm`, the value they returned.
  `QubitizationBlock.lambda_factor` is `lambda_norm`, the name its `BE`
  uses.

### Fixed

- `StateVector` with a Z-only observable no longer builds the full
  `2**n` diagonal at build.  The first host-side evaluation builds it once,
  in O(n·2^n) with float64 storage for real coefficients, and later runs
  reuse it; `CudaqEngine`'s expectation path never builds it.  At 20 qubits
  and 435 terms a build drops from 1.7 s to under a millisecond and the
  diagonal takes 24 ms on a laptop.
- `typing.get_type_hints` resolves annotations that use `PrimitiveResult`,
  among them `Engine.run` and `Engine.batch_run`, instead of raising
  `NameError`.  `isinstance(x, qarp.PrimitiveResult)` works for a
  `SamplingDistribution`.
- Circuits compiled by `Engine.build(params=...)` are reused only under the
  same binding: `build(params=..., rebuild=False)` with new values and a
  sweep after a bound build used the old values.  `run()` or
  `run_gradient()` naming a bound symbol raises `ValueError` instead of
  dropping its value.
- `AdaptVQD` stops once the energy changes by less than
  `convergence_thresh` between iterations, as `AdaptVQE` does; it ignored
  the argument and ran until the gradient threshold or `max_iter`.
- `QPEBlock` and `DOSQPEBlock` place a copy of the eigenstate block, so one
  state block can serve two QPE blocks; sharing it corrupted the first.
- `build(rebuild=False)` and `batch_run(rebuild=False)` reuse a primitive's
  circuits only when they were compiled under the engine's settings.  Reused
  on another engine, a routed circuit ran without its layout and returned
  counts in physical qubit order.
- The default thread count under OpenMP binding (`OMP_PROC_BIND`,
  `OMP_PLACES`) counts the CPUs of all the places; the bound main thread's
  own place gave a count of 1.
- `HaarRandomBlock.depth()` returns the circuit depth; the block's layer
  count, which hid the method, is `n_layers`.  The `depth=` constructor
  argument is unchanged.
- A `CompositeBlock` subclass that calls `add_child` from its own
  `build_vanilla` raises `TypeError` at build; it built an empty block.
  Such a block extends `CompositeBlockBase`.
- `RotosolveOptimizer` reports `nit` as the number of iterations run; it
  was one short.
- The `FH_ham_and_wf` docs say it builds UCCSD; they said doubles only.
- Planning a raw `qx.ControlledBlock` reads its control count; it raised
  `AttributeError` once the span reached three gates.
- `ResourceEstimator.estimate`, `CircuitAdapter` and `CuttingPrimitive.build`
  treat an unbuilt raw block as unbuilt; they took it for built and
  `flatten()` raised.
- `SWAPTestBlock`, `HadamardTestBlock`, `QPEBlock`, `DOSQPEBlock`, `VFF`,
  `CuttingPrimitive` and `generate_states_new_basis` accept raw blocks; they
  used `build()`'s return value, which was `None` on a raw block.
- A `ConditionalBlock` with only an `else` branch can be deep-copied.
- `set_symbols` and `replace_symbols` with string keys update `.symbols`, so
  `parameter_map` no longer counts a bound symbol as free.
- `AdaptVQD.run()` returns the energy as a float, as documented; it
  returned a complex.
- A raw `qx.ControlledBlock` plots as a controlled box; it plotted as a
  plain box.
- `MirrorTest` daggers a raw bra that isn't built; it raised.
- `Reconstructer.reconstruct_filter_qubits` keeps a gate on three or more
  qubits whole: it rebuilt each kept gate from at most two qubits, so a CCZ
  became a CZ carrying an angle.  A gate on three or more qubits across the
  boundary raises, as a two-qubit one does; it was dropped.  The cutters
  still reject gates on more than two qubits.
- `CapabilityError.command` is `None` when no command is attached; reading
  it raised `AttributeError`.

## [0.1.1] - 2026-09-25

### Fixed

- `SynthesizedUnitaryBlock` and the other Quantum Shannon Decomposition
  paths are accurate to ~1e-13 on structured unitaries (DFT, Hadamard,
  phase-decorated targets) up to 7 qubits, where a 6-qubit DFT was far off:
  the cosine–sine decomposition divided by small sines, and the eigenvalue
  and diagonal tolerances merged distinct values.
- Synthesized unitaries are phase-exact.  The global phase is kept down to
  1e-15, so a synthesized block under `ControlledBlock` (for example inside
  QPE) matches the controlled target exactly instead of carrying a spurious
  relative phase.
- The default thread count no longer starts an OpenMP worker on every
  hardware thread, which starved the main thread.  With neither
  `QARP_NUM_THREADS` nor `OMP_NUM_THREADS` set, every layer uses the physical
  cores in the process's CPU affinity, capped one below its logical CPUs, and
  a container CPU limit (any cgroup v1 or v2 quota) lowers it further.  Under
  WSL and some virtual machines the reported topology undercounts physical
  cores; set `QARP_NUM_THREADS` there.

### Changed

- `CITATION.cff` names the arXiv paper as the preferred citation, with the
  Zenodo concept DOI for the software.

## [0.1.0] - 2026-09-14

First public release.  Distributed on PyPI as `openqarp`; the import name
is `qarp`.  Pre-release history from the internal repository is not carried
over; this file records changes from 0.1.0 onward.

[Unreleased]: https://github.com/OpenQARP/openqarp/compare/v0.2.1...HEAD
[0.2.1]: https://github.com/OpenQARP/openqarp/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/OpenQARP/openqarp/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/OpenQARP/openqarp/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/OpenQARP/openqarp/releases/tag/v0.1.0
