# Define the extension contract: engine hooks, a per-instruction Pauli hook, a conformance kit and a template

**Status:** Landed
**Author:** Stefano Scali (+ Claude Code)
**Date:** 2026-12-08
**Tier:** Structural
**Branch:** feature/extension-contract
**Green-lit:** 2026-12-14 at `e524606`, plan blob `abbf2df0bd64d2c29a5d6fb37f5af0ffc65d4e5a`
**Scope:** measured at `develop` `8e110af`.
- C++: `src/qarpx/include/qarpx/device/pauli_channel_table.h` (new),
  `src/qarpx/src/device/pauli_channel_table.cpp` (new),
  `src/qarpx/include/qarpx/qarpx.h` (umbrella include),
  `src/qarpx/include/qarpx/simulator/qarp_simulator.h`,
  `src/qarpx/src/simulator/qarp_simulator.cpp`, `src/qarpx/CMakeLists.txt` (source
  list), `src/qarpx/python/bindings.cpp` (`PauliChannelTable`, the `pauli_channels`
  argument, a `SamplingResult` constructor, `QARPX_ABI_VERSION` 17 → 18 at `:242`),
  `src/qarpx/python/qarpx.pyi` (regenerated), `src/qarpx/python/stubgen_patterns.txt`
  (only if nanobind cannot express an array signature),
  `src/qarpx/tests/CMakeLists.txt`, `src/qarpx/tests/test_pauli_channel_table.cpp`
  (new).
- Python: `src/qarp/_abi.py` (`EXPECTED_QARPX_ABI` 18);
  `src/qarp/engines/_engine.py` (`Engine.__init__`, `supported_consumes`, the
  noiseless guard and its message, the hook docstrings);
  `src/qarp/engines/_qarp_engine.py`, `src/qarp/engines/_cudaq_engine.py` (call
  `Engine.__init__`); `src/qarp/algorithms/_composite/qite.py` (capability, not class);
  `src/qarp/testing/__init__.py`, `src/qarp/testing/_engine_checks.py`,
  `src/qarp/testing/_modeler_checks.py` (new); `src/qarp/__init__.py` (`testing`
  namespace in `__all__` and the docstring); `src/qarp/engines/__init__.py`
  (`CompiledCircuit` exported); `src/qarp/algorithms/_composite/composite_algorithm.py`
  (the probe message `QITE` surfaces); `src/qarp/algorithms/_primitives/sampler.py`,
  `state_vector.py` (docstrings).
- Template: `templates/extension/` (new): `pyproject.toml`, `README.md`, `LICENSE`,
  `src/qarp_extension_template/__init__.py`,
  `src/qarp_extension_template/_engine.py`, `tests/test_engine.py`.
- Tests: `tests/test_devices/test_pauli_channel_table.py` (new),
  `tests/test_engines/test_extension_contract.py` (new),
  `tests/test_engines/test_capability_validation.py`, `tests/conftest.py`
  (`_StubEngine` declares both `Consumes` members),
  `tests/test_algorithms/test_composite/test_qite.py`,
  `tests/test_testing/__init__.py`, `tests/test_testing/test_engine_checks.py`,
  `tests/test_testing/test_modeler_checks.py` (new),
  `tests/test_templates/__init__.py`, `tests/test_templates/test_extension_template.py`
  (new), `tests/test_import_time.py`, `tests/minimal_engine.py` (new),
  `tests/test_algorithms/test_composite/test_montecarlo_gpu.py` (ABI literal).
- CI: `.github/workflows/ci.yml` (the mypy job also checks the template).
- Example: `examples/engines/mwe_extension_engine.ipynb` (new).
- Docs: `docs/contracts/qarp_conventions.md` (*at a glance* row, §14 three bullets, §15
  three clauses, new §20 *Extension contract*, *References* renumbered §21),
  `AGENTS.md` (`CLAUDE.md` is a symlink to it: §20 in the reading list, the mypy
  command), `docs/source/extensions.rst` (new), `docs/source/engines.rst` (pointer),
  `docs/index.rst` (toctree), `docs/api/qarp.testing.rst` (new), `docs/source/errors.rst`
  (the rejection table), `CHANGELOG.md`,
  `RELEASING.md` (template pin step), `docs/contributions/README.md` (index row),
  `docs/contributions/to_do.md` (seed-overlap entry).

---

## Why

OpenQARP has no extension mechanism.  A package that adds an engine, a noise model or
a cost model in its own repository, under its own licence, has nothing documented to
build on.  The users are the maintainers' team, partner teams and outside users, all
on a plain `pip install openqarp`.

What exists today, at `8e110af`:

- **Blocks already work from outside.**  An external port of a lattice-Boltzmann
  library subclasses `SimpleBlock` and `CompositeBlockBase` and imports no private
  name.
- **`ResourceModeler` is a public seam** (`src/qarp/resources/_modelers.py:24`), reached
  through `estimate(modeler=)` and `Engine.resource_modeler()`, with no in-tree
  implementer (§19).
- **Engines are reachable only through private names.**  `Engine`'s one abstract
  method is `_sweep` (`src/qarp/engines/_engine.py:266`).  A working engine also
  overrides `_compile_one`, `_dispatch_one` and `_compile_stamp`, calls
  `_resolve_shots` and `_circuit_seed`, and has to set `_seed`, `_n_shots` and
  `_primitives` in its own `__init__`.  Under §15 every one of these is private, so a
  third-party engine depends on names with no stability promise.  Some of them are
  already a cross-package API inside core: `CompositeAlgorithm` calls `_routed`,
  `_pre_run` and `_host_statevector_simulator`
  (`composite_algorithm.py:99,130,131`), and `AggregatedMonteCarlo` calls
  `_resident_simulator`.
- **An engine written in Python cannot return a sampling result.**
  `qx.SamplingResult` has no constructor ("no constructor defined").  Primitives read
  `counts`, `n_shots`, `n_qubits`, `cbit_history` and `is_exact` from a result, so an
  engine that merges or post-processes samples has to duck-type it.
- **Noise is per gate type only.**  `qx.NoiseModel` maps a `GateType` to a channel
  (`noise_model.h:58-100`), and the Python wrapper refuses custom closures on purpose
  (`src/qarp/devices/_noise_model.py:7`).  A channel that depends on the instruction,
  such as its angle, its position or a neighbouring qubit, cannot be expressed, and
  the wheel ships no C++ headers to add one from outside (`pyproject.toml:297`).
- **Two capability gaps let a third-party engine be misused.**
  - `_validate_primitive` reads noise only from an attribute named `noise_model`
    (`_engine.py:682`).  A noisy engine without one passes a `requires_noiseless`
    primitive such as `PauliShadow`, whose estimator is then silently biased.
  - `QITE` accepts only `isinstance(engine, QarpEngine)` (`qite.py:122`).  What it
    needs is a host simulator whose `statevector` takes `initial_state=` over the
    uncompiled stream (`qite.py:183-187`).
- **No test kit exists.**  `tests/conftest.py` has `_StubEngine` and `CountRzModeler`,
  but `tests/` is not shipped, so an extension has nothing to check its engine against.

The first planned extension is a counts-only engine.  It needs the engine hooks and a
constructible result, and no noise hook.  The per-instruction Pauli hook is added
anyway, so that an engine whose noise depends on the instruction has a generic path
that keeps the shot loop in C++.

## Design

The contract has five parts.  Each one is generic: core gains no model-specific
physics, and an extension's model stays in its own repository under its own licence.

### 1. The engine hook set (documented)

The underscore names stay.  Renaming them would touch both engines, `_gradients.py`,
`CompositeAlgorithm`, `AggregatedMonteCarlo` and their tests, and every open engine
branch, for no change in behaviour.  Instead the contract names a fixed set of
**extension hooks**.  They are documented in the `Engine` class docstring, in the guide
and in the new conventions §20, and pinned by a signature test.  §15's
"public surface is `__all__`" gains a clause naming this set as its one exception.

| Hook | Kind | Default | Contract |
|---|---|---|---|
| `Engine.__init__(*, seed=None, n_shots=10_000)` | call it first | sets `_seed`, `_n_shots`, `_primitives = []` | A subclass calls it before setting its own state.  `n_shots` must be a positive integer (`int` or `np.integer`) or `Shots.EXACT`: 0 or a negative integer is a `ValueError`; a `bool`, a float or any other type is a `TypeError`.  The in-tree engines are moved onto it. |
| `_compile_one(flat, block_n_qubits)` | required | raises | Returns `(commands, sim_n_qubits, layout)`.  `layout` is `None` unless routing permuted the register.  The base only threads it through: an engine that routes maps results back to logical order itself (below). |
| `_compile_stamp()` | override when compile reads settings | `(type(self),)` | Every setting `_compile_one` reads.  Reuse under `build(rebuild=False)` keys on it. |
| `_dispatch_one(prim, compiled, ordinal, params)` | required | raises | Binds `params` and returns `(result, ordinal + seed-consuming runs)`.  Three branches, by what the primitive needs: `consumes is COUNTS` with finite shots → simulate each `CompiledCircuit` and return `prim.run(results)`, results in `prim.sub_blocks` order, circuit `k` seeded with `_circuit_seed(ordinal + k)`; `COUNTS` with `_resolve_shots(prim) is EXACT` (reachable only when `provides_amplitudes` is true) → `prim.run` on one `ExactResult` per circuit, consuming no seed; `AMPLITUDES` (only when declared in `supported_consumes`) → `prim.run_from_amplitudes(substituted_streams, simulator=sim)`, where `sim` has `statevector(commands, n_qubits)`.  An engine that routes passes each sampled result through `qx.reindex_sampling_result` with the layout's final map before `prim.run`, and, if it sets `supports_initial_state`, rejects `initial_state` on a routed circuit with `CapabilityError`. |
| `_sweep(prims, compiled_per_prim, param_sets, shots_override)` | required (abstract) | — | `results[set][prim]`, each set evaluated with the same three branches as `_dispatch_one`.  Never calls `build()`.  The gradient path calls it with rewritten copies of `compiled`. |
| `_post_compile_check(prim, compiled, layout)` | optional | no-op | Rejects a compiled circuit with `CapabilityError`. |
| `_pre_run()` | optional | no-op | Per-call state sync before dispatch. |
| `_pre_dispatch_check(prim)` | optional | no-op | Per-call rejection before dispatch. |
| `_routed()` | override if the engine routes | `False` | `True` when a `layout` can be a non-identity map. |
| `_host_statevector_simulator(n_qubits)` | optional | `None` | `None`, or an object whose `statevector(commands, n_qubits)` takes the uncompiled native gate stream and returns LSB amplitudes in logical order; when the engine sets `supports_initial_state`, that `statevector` also takes `initial_state=` (`CudaqSimulator.statevector` does not, and `CudaqEngine` does not set the flag).  An engine that returns one and routes also overrides `_routed`. |
| `provides_amplitudes` | property | `True` | `False` for any engine whose noise cannot be switched off.  While true, the engine serves `n_shots=EXACT` (the `_dispatch_one` EXACT branch). |
| `supported_consumes` | new class attribute | `frozenset({COUNTS})` | The `Consumes` members the engine handles.  `QarpEngine` and `CudaqEngine` declare `{COUNTS, AMPLITUDES}`. |
| `supports_initial_state` | class attribute | `False` | As today (§14): primitives carrying `initial_state`. |
| `gradient_methods` | class attribute | `frozenset()` | Registry names (`"default"`, `"adjoint"`, `"parameter-shift"`, `"finite-diff"`, `"spsa"`).  Parameter shift, finite differences and SPSA run through `_sweep`.  Adjoint also needs `_adjoint_gradients` and amplitudes.  `"default"` resolves to `"adjoint"` when the engine declares it, provides amplitudes and the primitive is eligible, else to `"parameter-shift"`, which must then be declared too.  Parameter shift assumes the noise does not depend on the shifted parameters. |
| `resource_modeler()` | optional | `None` | As today (§19). |
| `_circuit_seed(ordinal)` | call, do not override | prime stride (§14) | The per-circuit seed. |
| `_resolve_shots(prim, override=None)` | call, do not override | — | `override` > `prim.n_shots` > engine default; may return `Shots.EXACT`. |
| `_reject_true_mcm(commands, *, primitive_name, reason)` | call, do not override | — | The shared `CapabilityError` for mid-circuit operations. |
| `CompiledCircuit` fields | read | — | `commands`, `n_qubits`, `stamp`, `layout`, `program`, `parametric`, `bound`, `mid_circuit`.  A third-party engine never sets `program`. |

**Reserved attribute names.**  The base and the gradient path write `_shift_plans`,
`_build_generation` and `_gradient_rng_state` on the engine (`_gradients.py:394-398`,
`_engine.py:343`).  A subclass must not define them.

**Internal hooks.**  Every underscore member of `Engine` not in the table is internal
and may change in a patch release, for example `_plan_unbuilt`, `_plan_built`,
`_resident_simulator`, `_adjoint_gradients`, `_validate_primitive` and
`_default_gradient_method`.  Their base defaults give a third-party engine the right
behaviour: no structured plan, and a `_resident_simulator` that raises
`CapabilityError`.

Three small changes make the base safe for engines core has not seen:

- **`supported_consumes`.**  `_validate_primitive` raises `CapabilityError` for a
  primitive whose `consumes` is not in the engine's set, as its first check, with a
  message naming `supported_consumes`.  The base default is `{COUNTS}`: a third-party
  engine opts into `AMPLITUDES`, and into any future member (`Consumes.OBSERVABLE` is
  queued in `to_do.md`), by declaring it.  `QarpEngine`, `CudaqEngine` and the test
  `_StubEngine` declare `{COUNTS, AMPLITUDES}`, so in-tree behaviour does not change.
- **The noiseless guard reads the capability.**  A `requires_noiseless` primitive is
  rejected when `not self.provides_amplitudes`, as well as when an enabled
  `noise_model` is present.  On `QarpEngine` the two agree (`provides_amplitudes` is
  "no enabled noise model", `_qarp_engine.py:251`), so in-tree behaviour does not
  change.  The message tells the user to disable `engine.noise_model` only when the
  engine has one; otherwise it says that the engine is inherently noisy.
- **`QITE` checks capabilities, not the class.**  It requires
  `engine.supports_initial_state`, which promises a host `statevector` taking
  `initial_state=` (table above), and then the existing `_amplitude_simulator` probe,
  which raises `CapabilityError` when `_host_statevector_simulator` returns `None` or
  when noise or routing closes the statevector path.  `CudaqEngine` is rejected at
  construction, as it is today.  The error names the missing capability, not
  `QarpEngine`.

### 2. A constructible `qx.SamplingResult`

`SamplingResult(counts, n_shots, n_qubits, *, n_cbits=0, cbit_history=())`.  `counts`
is taken as an `nb::dict` and each key and value converted through `operator.index`, so
`np.int64` keys from `np.unique` work.  `cbit_history` is taken as an `nb::sequence` of
sequences read by truthiness, so `numpy` booleans and 0/1 integers work: nanobind's
`std::vector<bool>` caster accepts only Python `bool`.  Every violation below is a
`ValueError`, not a nanobind `TypeError`.  It rejects:
- `n_shots < 1` (0 is statevector mode, and `probability()` divides by it);
- `n_qubits` outside `0..64`;
- a negative key, or a key with bits at or above `n_qubits` (tested as
  `n < 64 && (key >> n)`);
- a negative count, a count above `INT_MAX`, or counts not summing to `n_shots` (summed
  in `int64`);
- with `n_cbits > 0`, a `cbit_history` that is not `n_shots` rows of `n_cbits` bits;
- with `n_cbits == 0`, a non-empty `cbit_history`.

`statevector` stays empty.  The trajectory path today pushes empty rows when
`n_cbits == 0` (`qarp_simulator.cpp:1168`), against the header comment
(`sampling_result.h:25`).  The constructor follows the header, and `check_engine`
accepts either.  §14's *One result contract* then covers results an extension builds,
and `ExactResult` remains the exact-readout type.  Merging is left to the extension:
sum the counts and concatenate the histories.  The guide shows it.

### 3. The per-instruction Pauli hook: `qx.PauliChannelTable`

The hook is a per-run sparse table.  Each row reads "after command *i* was applied,
apply this Pauli channel to these qubits".  It is passed to `QarpSimulator.run` and
`batch_run`.  It sits at the simulator level only: `QarpEngine` does not change, and an
engine-level callback can be added later without breaking anything.

- **Rows.**  One-qubit rows carry `(command, qubit, (p_x, p_y, p_z))`.  Two-qubit rows
  carry `(command, (q0, q1), p[15])` in the `PauliChannel2q` order: `p[k]` applies Pauli
  `(k+1) & 3` to `qubits[0]` and `((k+1) >> 2) & 3` to `qubits[1]`, with I, X, Y, Z =
  0, 1, 2, 3 (`noise_model.h:30-32`).  Rows reuse the existing `PauliChannel` /
  `PauliChannel2q` variants and `apply_channel`, so a row draws exactly as a
  `NoiseModel` channel of the same kind.  A qubit need not be one the command touches,
  so rows can express spectator and crosstalk errors.  Kraus rows are not offered,
  because state-dependent channels are `NoiseModel`'s domain.  A row whose
  probabilities are all zero is kept for validation and counted by `size()`, but
  excluded from `after(i)`, so it is never drawn.
- **Order and composition.**  After command *i* is applied: first the `NoiseModel`
  channel for its gate type, then the table's rows for *i* in insertion order.  Pauli
  channels commute, but a Kraus channel in the `NoiseModel` does not, so the order is
  pinned.  A command skipped by a false classical condition, or sitting in a branch not
  taken, skips its rows, as it skips its `NoiseModel` channel today
  (`qarp_simulator.cpp:627,1127`).
- **Indices.**  Rows name positions in the command list handed to `run`.  `run` computes
  `stochastic = noise_active() || (table && table->active())` and uses it where it now
  reads `noise_active()` (`qarp_simulator.cpp:1017,1045,1062`).  `noise_active()` itself
  is unchanged, and so are its other callers (`statevector`, `program_*`,
  `batch_expectation`), which take no table.  A stochastic run takes the trajectory
  path with `split_idx = 0` and suffix fusion off.  The branch table is built over that
  verbatim list, and `run_range` walks absolute positions, so the index it reaches is
  the input index, inside branch bodies too.  An inactive table (empty, or with only
  all-zero rows) keeps whatever path the run would take without it.  The results are then
  bit-identical to passing no table, with or without an active `NoiseModel`.
- **Validation.**  Building a table checks what needs no circuit: probabilities finite
  and ≥ 0 with a row sum ≤ 1 + 1e-12, and distinct qubits in a two-qubit row.  `run`
  checks every row, all-zero ones included, against the command list.  Each violation
  is a `ValueError` naming the row:
  - each command index `< len(commands)`;
  - each qubit `< n_qubits`;
  - a row may not follow `Measure`, because it would flip the counts bit but not the
    recorded cbit, so `counts` and `cbit_history` would disagree;
  - a row may not follow a branch marker, which never passes through the apply step,
    so its row would be dropped.

  Rows after `Reset` (preparation error), `Barrier` (a layer or idle anchor) and
  `GPhase` are allowed.
- **Seeds and threads.**  Rows draw from the shot's own `mt19937` in stream order.
  They change only later draws of the same shot, never another shot's, so a seeded run
  is deterministic and independent of the thread count, like `NoiseModel` today.
- **`batch_run`** takes `pauli_channels: Sequence[PauliChannelTable] | None`, with
  either one table shared by every set or one table per set.  Any other length is a
  `ValueError`.  Substitution keeps command indices, so a table stays valid across
  sets.  The binding takes a `std::vector<PauliChannelTable>` (nanobind has no
  `std::span` caster) and passes a span to C++.  `batch_run` keeps its `seed + i`
  per-set seeds (see the seed note).
- **Not on `CudaqSimulator`**, `program_run`, `statevector` or `unitary_matrix`.
  None of them takes a table argument, so nothing is dropped silently.
- **Cost.**  Per shot: one offset lookup per command, one uniform draw per row, and one
  O(2ⁿ) Pauli kernel per row that fires.  The table is sorted into a CSR layout by
  command index once, when it is built; `run` validates it in one pass over the rows.

Python builds a table from arrays in one call, with no Python loop per row.  The array
arguments are bound as `nb::ndarray` with declared shapes, so the stub records them.
Index arrays (`command`, `qubit`, `qubits`) are `int64` bound with `.noconvert()`:
nanobind otherwise converts dtypes implicitly, so a float array would truncate in
silence, and a cast to `uint32` would wrap −1.  A negative index is a `ValueError`, and
a non-integer dtype a `TypeError`.  `probs` is `float64`:

```python
t = qx.PauliChannelTable(command=idx, qubit=q, probs=p)                 # one-qubit rows
t2 = qx.PauliChannelTable.two_qubit(command=idx, qubits=qq, probs=p15)  # two-qubit rows
table = t + t2                                                          # rows of t first
```

Because the binding signatures change, `QARPX_ABI_VERSION` and `EXPECTED_QARPX_ABI` move
17 → 18 together, and the stub is regenerated (§15).  `pauli_engine_plan.md` and
`oqtopus_plan.md`, on their own branches, also bump the counter; whichever lands second
re-bumps on rebase.

### 4. `qarp.testing`: a conformance kit

`qarp.testing` is a new public namespace, listed in `qarp.__all__` and in the
package docstring.  `import qarp` does not import it (§15 thin top level).  Its
`__init__` only re-exports from its `_` modules and binds no other name, so
`test_all_equals_runtime_namespace` holds.  It raises `AssertionError(msg)` explicitly,
never through an `assert` statement, which `python -O` strips.  An extension's own test
runner, pytest or not, then reports failures, and core needs no pytest dependency.  Each failure message names the check and the §20
clause it enforces.  Algorithm classes are imported inside the functions, which keeps
`import qarp.testing` cheap.

- `check_engine(make_engine, *, noiseless=True, n_shots=4000)`.  `make_engine(seed)`
  returns a fresh engine.  The groups:
  1. *Structure:* an `Engine` subclass; after construction `_seed` equals the seed
     passed to `make_engine`, `_n_shots` is a positive integer or `EXACT`, and
     `_primitives == []`; `supported_consumes` ⊆ `Consumes`; `gradient_methods` ⊆ the
     registry names; no reserved attribute defined on the class.
  2. *Shapes:* `run()` returns one result per built primitive; `batch_run` returns
     `[set][prim]`.  `cbit_history` may be empty or hold empty rows when there are no
     cbits.
  3. *Rejections:*
     - when `provides_amplitudes` is true and `AMPLITUDES` is undeclared, a
       `StateVector` raises `CapabilityError` at `build`, with a message naming
       `supported_consumes` (with `provides_amplitudes` false the amplitudes guard
       would fire instead, so the check would not tell the two apart);
     - when `provides_amplitudes` is false, `n_shots=EXACT` and a `requires_noiseless`
       primitive both raise `CapabilityError`;
     - an undeclared gradient method raises `CapabilityError`.

     A check with nothing undeclared to try, as on `QarpEngine`, which declares
     everything, is skipped and reported as skipped.
  4. *Seeds:*
     - two engines with equal seeds give equal `run()` and `batch_run` results;
     - engines seeded `12345` and `2_000_000_011` give counts for `H` on 8 qubits with
       a total variation distance above 0.05.  The two seeds are more than `n_shots`
       apart and differ mod 100,003, so no per-shot stream is shared on a trajectory
       path (`qarp_simulator.cpp:1158`) and no circuit seed coincides;
     - two identical `Sampler`s built together give different counts (per-circuit
       decorrelation, §14).
  5. *Reuse:* `build(rebuild=False)` under an unchanged stamp keeps the compiled
     records.
  6. *Values* (with `noiseless=True` only), all analytic, at the fixed seed `12345`:
     - `X` on qubit 0 of three gives the outcome `(1, 0, 0)` with certainty, which
       checks LSB order;
     - `H` gives P(1) = ½;
     - `Ry(θ)` swept by `batch_run` over θ ∈ {0, π/3, π/2, π} gives
       P(1) = sin²(θ/2);
     - `PauliAveraging` of Z + 2X on `Ry(π/3)|0⟩` gives cos θ + 2 sin θ = 2.232.  That
       takes two measurement groups with unequal weights, so swapped results give 1.866
       and fail.  The tolerance is 5σ with σ = √((1 − ⟨Z⟩²) + 4(1 − ⟨X⟩²)) / √n;
     - when `provides_amplitudes` is true, `X` on qubit 0 at `n_shots=EXACT` gives
       `(1, 0, 0)` with probability exactly 1;
     - when `AMPLITUDES` is declared, the `StateVector` overlap ⟨0|Ry(θ)|0⟩ = cos(θ/2)
       at 1e-12;
     - if `"parameter-shift"` is declared, `run_gradient` gives d⟨Z⟩/dθ = −sin θ.

     A sampled probability is compared at five binomial standard deviations for the
     seeded `n_shots`, and probability 0 or 1 is compared exactly.  The gradient
     tolerance is 5σ with σ = √((1 − f₊²) + (1 − f₋²)) / (2√n), where f± are the
     shifted expectations.
- `check_resource_modeler(modeler)`:
  - `name` is a non-empty `str`;
  - `model` returns a `ResourceVector` whose counted fields equal the input's, and
    whose `provenance.modeler == name`;
  - a stream with a `Custom` command gives `t_count_modeled is None` (§19 opacity rule).

The kit is the reusable form of `_StubEngine` and `CountRzModeler`.  Those two stay in
`conftest.py` for core's own tests.

### 5. Template, guide and example

- **`templates/extension/`** is a minimal installable package that a person or an agent
  copies.  It has:
  - a `pyproject.toml` pinning `openqarp~=0.2.1`.  `0.2.1` is the next patch, the
    first release that can carry this contract; if another release comes first, that
    release's step raises the pin;
  - `[tool.pytest.ini_options]`, so its tests do not pick up the root `pytest.ini`;
  - no `[tool.ruff]`, so the root ruff config lints it;
  - a `LICENSE` placeholder; the README says to replace it with the extension's own
    licence;
  - a README;
  - one engine.

  `CrosstalkEngine(p, seed=None, n_shots=10_000)` is a counts-only engine.  After every
  unitary gate acting on exactly two qubits (not `Barrier`, `Measure`, `Reset`, `GPhase`
  or a branch marker) it applies a Z error with probability `p` to each neighbouring
  spectator qubit, through a `PauliChannelTable` built per circuit evaluation.  A
  spectator is a logical index ±1 from a gate qubit that the gate does not act on, and
  each spectator gets one row even when it neighbours both gate qubits.  Gates on three
  or more qubits get no rows.  This is logical-index adjacency, not device coupling.
  The engine:
  - compiles by returning the flat stream unchanged, with no optimisation, because
    noise attaches to compiled commands and an optimiser would cancel gates across the
    noise sites;
  - declares `supported_consumes = {COUNTS}`, `provides_amplitudes = False`, and the
    gradient methods `{"default", "parameter-shift", "finite-diff", "spsa"}` (its noise
    does not depend on the parameters);
  - seeds circuit `k` with `_circuit_seed(ordinal + k)`, as the hook table requires,
    and derives the per-set seeds from it with
    `SeedSequence(circuit_seed).spawn(n_sets)`, each read as one `uint32` through
    `generate_state(1)[0]`.  Its `_sweep` calls `run` once per set with those seeds,
    never `batch_run`, whose per-set seeds are `seed + i` (see the seed note below).

  Its `tests/test_engine.py` runs `check_engine` with `p = 0` (`noiseless=True`) and
  `p = 0.05` (`noiseless=False`), plus one analytic test at 20,000 shots with tolerance
  5√(p(1 − p)/n) ≈ 0.0077.  Spectator crosstalk is
  generic, is not expressible with a per-gate-type `NoiseModel`, and needs the table.
- **The template is CI surface.**  `tests/test_templates/test_extension_template.py`
  runs the template's tests in a subprocess with `PYTHONPATH` set to
  `templates/extension/src`, flags `-p no:cacheprovider -c
  templates/extension/pyproject.toml`, so it sees what a copied template sees and
  writes no cache into the tree.  The test also asserts two things about the template's
  `openqarp~=X.Y.Z` pin:
  - its `X.Y` equals the `X.Y` of `qarp.__version__`;
  - it is at least `CONTRACT_FLOOR = (0, 2, 1)`, a constant in the test.

  The test parses the pin from the template's `pyproject.toml`, so the pin has one
  source.

  That way a minor release has to update the pin, and the pin never admits a release
  without the contract.  `RELEASING.md` gains the step.  The CI mypy job adds
  `templates/extension/src` and `templates/extension/tests`.
- **`docs/source/extensions.rst`** is the guide:
  - what an extension is, and that core never imports it;
  - licence and pinning;
  - the stable surface (§20);
  - a walkthrough of an engine: the hooks, merging results, seeds, the parameter-shift
    caveat;
  - the Pauli hook;
  - resource modelers;
  - blocks (a pointer to the custom-block recipe in `blocks.rst`);
  - testing with `qarp.testing`;
  - the template.

  Code blocks import only core names, so the docs gate (`check_docs_code.py`) checks
  them.  The one block that shows a downstream package import carries a
  `docs-lint: skip` with its reason.  `docs/source/api.rst` globs `../api/*`, so
  `qarp.testing.rst` needs no toctree edit.
- **`examples/engines/mwe_extension_engine.ipynb`** builds a small engine inline that
  puts a Z error after every `T` gate at a fixed rate.  It uses the table directly on
  `QarpSimulator`, runs `check_engine` on the engine, and compares one observable with
  its analytic value.

### Conventions edits

- *Conventions at a glance*: a §20 row.
- §14 *Noise triggers trajectories*: an active `PauliChannelTable` also triggers
  trajectories.  State the order (the `NoiseModel` channel, then the table rows) and the
  input-index rule.
- §14 *One result contract*: `SamplingResult` is constructible, with the validation
  above.
- §14 *Engine / primitive names*: the in-tree engines are `QarpEngine` and
  `CudaqEngine`; third-party engines follow §20.
- §15 *A package's public surface is its `__all__`*: add "except the engine extension
  hooks named in §20".
- §15 *Top-level trees import in one direction*:
  - `templates/` joins the consumer trees: it imports `qarp`, and `qarp` never imports
    it;
  - `tests/test_templates/` becomes the second subject-under-test exception, beside
    `tests/test_docs/`.
- New §20 *Extension contract*, *References* renumbered §21:
  - Core never imports, tests or vendors an extension.  `templates/extension/` is the
    in-tree example of one, not an extension: it is the §15 consumer-tree exception,
    tested by `tests/test_templates/`.  An extension pins `openqarp~=X.Y.Z`
    (RELEASING.md *Versioning*).
  - The stable extension surface:
    - every public `__all__`;
    - the `Engine` hook table and reserved names above;
    - the `CompiledCircuit` fields;
    - from `qarpx`: `Command` (constructor, `gate`, `qubits`, `cbits`, `params`,
      `condition_bits`, `is_parametric`), `GateType`, `substitute_all`, `Transpiler`,
      `GateSet` and the named gate sets, `route`, `compile_for_device`,
      `reindex_sampling_result`, `SamplingResult` and its constructor,
      `QarpSimulator.run` / `batch_run` / `statevector`, `PauliChannelTable`,
      `NoiseModel`, `Device`.
  - Changing a hook's signature or meaning is breaking (a `0.x` minor).  It is listed
    in `CHANGELOG.md` under *Changed*, prefixed "Extension contract:".  The signature
    test fails until the pinned table is edited.
  - Core algorithms dispatch on declared capabilities (`supports_initial_state`,
    `provides_amplitudes`, `supported_consumes`, `gradient_methods`, `_routed()`,
    `_host_statevector_simulator`, `resource_modeler()`), never on an engine's class.
    `_resident_simulator` stays internal, and its base raises `CapabilityError`.
  - An engine handles only the `Consumes` members it declares, and a new member is
    opt-in.
  - An engine whose noise cannot be switched off reports
    `provides_amplitudes = False`.
  - Noise attached to compiled commands requires a compile that does not optimise
    across those commands.
  - Parameter shift assumes the noise does not depend on the shifted parameters.  An
    engine whose noise does declares only finite differences and SPSA.
  - Core adds generic hooks only.  An extension's model lives in the extension.
  - Circuit `k` of a call is seeded with `_circuit_seed(ordinal + k)`.  Seeds below
    that are the engine's: derive sub-streams with `SeedSequence`, not `seed + k`.
- `AGENTS.md`: add §20 to the "read before touching" list, and the template to the
  mypy command.

### Seed note (found, not changed here)

A trajectory run seeds shot *s* with `base + s` (`qarp_simulator.cpp:1158`), and
`batch_run` seeds set *i* with `seed + i` (`:1261`, mirrored by `QarpEngine._sweep`).
So set *i* + 1 replays set *i*'s per-shot streams shifted by one shot, and noisy
`batch_run` sets carry correlated noise.  Fixing this changes every seeded noisy or
mid-circuit result, which is a breaking change, so it goes to `to_do.md` under
*Breaking changes waiting for a minor release*.  The entry also records the circuit
stride: `_circuit_seed` steps by 100,003, so circuits of one call share per-shot
streams once `n_shots` exceeds 100,003 on a trajectory path.  The guide and the
template derive sub-seeds with `SeedSequence`, which makes overlaps rare and
uncorrelated rather than systematic: the simulator still runs shots `base … base + n −
1`, so two seeds closer than `n_shots` share streams, about M²·n/2³³ pairs over M runs.

### Non-goals

- Compiled C++ extensions: no installed headers, shared `libqarpx`, ABI policy or
  wheel matrix for third parties.
- Entry points, an engine registry or discovery by name.  Every seam takes the object
  directly, and no CLI needs discovery.
- A per-instruction hook on `QarpEngine` (possible later, additively), on
  `CudaqSimulator`, or with Kraus rows.
- Renaming the engine hooks.
- Changing per-shot seed derivation (see the seed note).
- Any model-specific noise or cost model in core.

### Version

Everything is additive, apart from one validation that rejects only meaningless input.
- `Engine.__init__` rejects an `n_shots` of 0, a negative value, a float or a `bool`,
  which `QarpEngine` and `CudaqEngine` accept today without validating.  None was ever a
  meaningful shot count, and `np.integer` stays accepted.  It is listed under
  *Changed*.
- `supported_consumes` defaults to `{COUNTS}`, and the in-tree engines declare both
  current members, so it rejects nothing in-tree.
- An undeclared gradient already raises `CapabilityError` (`_gradients.py:91`).
- The noiseless guard rejects more only for an engine with
  `provides_amplitudes = False` and no `noise_model`, which no in-tree engine is.
- `QITE` accepts more engines.
- The ABI bump alone is not breaking (RELEASING.md *Versioning*).

The contribution therefore lands in a `0.2.x` patch, and the template and the first
extensions pin that patch.

## API sketch

```python
# qarp.engines.Engine (src/qarp/engines/_engine.py)
class Engine(ABC):
    supported_consumes: frozenset[Consumes] = frozenset({Consumes.COUNTS})
    supports_initial_state: bool = False
    gradient_methods: frozenset[str] = frozenset()

    def __init__(self, *, seed: Optional[int] = None, n_shots: Union[int, Shots] = 10_000) -> None:
        # n_shots: positive int / np.integer (ValueError for <= 0) or Shots.EXACT;
        # bool, float or another type is a TypeError
        self._seed = seed
        self._n_shots = n_shots
        self._primitives: list[Runnable] = []

    # Extension hooks: signatures unchanged, documented, pinned by a test.
    def _compile_one(self, flat, block_n_qubits: int) -> tuple[list, int, Any]: ...
    def _compile_stamp(self) -> tuple: ...
    def _dispatch_one(self, prim, compiled, ordinal: int, params) -> tuple[PrimitiveResult, int]: ...
    @abstractmethod
    def _sweep(self, primitives, compiled_per_prim, param_sets, shots_override) -> list[list[PrimitiveResult]]: ...
    def _post_compile_check(self, prim, compiled, layout) -> None: ...
    def _pre_run(self) -> None: ...
    def _pre_dispatch_check(self, prim) -> None: ...
    def _routed(self) -> bool: ...
    def _host_statevector_simulator(self, n_qubits: int): ...
```

```python
# qarpx (bindings.cpp; stub regenerated)
class SamplingResult:
    def __init__(self, counts: Mapping[SupportsIndex, SupportsIndex], n_shots: int, n_qubits: int, *,
                 n_cbits: int = 0, cbit_history: Sequence[Sequence[object]] = ()) -> None: ...

class PauliChannelTable:
    def __init__(self, command: Annotated[NDArray[np.int64], dict(shape=(None,))],
                 qubit: Annotated[NDArray[np.int64], dict(shape=(None,))],
                 probs: Annotated[NDArray[np.float64], dict(shape=(None, 3))]) -> None: ...
    @staticmethod
    def two_qubit(command: Annotated[NDArray[np.int64], dict(shape=(None,))],
                  qubits: Annotated[NDArray[np.int64], dict(shape=(None, 2))],
                  probs: Annotated[NDArray[np.float64], dict(shape=(None, 15))]) -> PauliChannelTable: ...
    def __add__(self, other: PauliChannelTable) -> PauliChannelTable: ...
    def __len__(self) -> int: ...   # every row, all-zero rows included

class QarpSimulator:
    def run(self, commands, n_qubits, n_shots, seed=None, *, initial_state=None,
            pauli_channels: PauliChannelTable | None = None) -> SamplingResult: ...
    def batch_run(self, commands, n_qubits, n_shots, param_sets, seed=None, *,
                  pauli_channels: Sequence[PauliChannelTable] | None = None,
                  ) -> list[SamplingResult]: ...
```

```cpp
// qarpx/device/pauli_channel_table.h
struct PauliChannelRow {
    uint32_t                command;
    std::array<uint32_t, 2> qubits;   // qubits[1] unused for a one-qubit row
    uint8_t                 arity;    // 1 or 2
    Channel                 channel;  // PauliChannel or PauliChannel2q only
};
class PauliChannelTable {
public:
    static PauliChannelTable one_qubit(std::vector<uint32_t> command, std::vector<uint32_t> qubit,
                                       std::vector<std::array<double, 3>> probs);
    static PauliChannelTable two_qubit(std::vector<uint32_t> command,
                                       std::vector<std::array<uint32_t, 2>> qubits,
                                       std::vector<std::array<double, 15>> probs);
    PauliChannelTable operator+(const PauliChannelTable&) const;
    [[nodiscard]] std::size_t size() const;
    [[nodiscard]] bool active() const;   // at least one row with a non-zero probability
    void validate(const std::vector<Command>& commands, int n_qubits) const;  // throws invalid_argument
    // Rows after command i, in insertion order (CSR by command index).
    [[nodiscard]] std::span<const PauliChannelRow> after(std::size_t i) const;
};
// QarpSimulator::run gains `const PauliChannelTable* pauli_channels = nullptr`;
// batch_run gains `std::span<const PauliChannelTable> pauli_channels = {}` (size 0, 1 or n_sets);
// the binding takes std::vector<PauliChannelTable> and passes a span.
```

```python
# qarp.testing
def check_engine(make_engine: Callable[[Optional[int]], Engine], *,
                 noiseless: bool = True, n_shots: int = 4000) -> None: ...
def check_resource_modeler(modeler: ResourceModeler) -> None: ...
```

## Test plan

Sampled analytic checks use 20,000 shots and |Δ| ≤ 0.018 (5σ at p = ½) unless the row
says otherwise.

| Test | Oracle | Location |
|---|---|---|
| One-qubit row on `X`: P(1) = 1 − p_x − p_y | analytic | `tests/test_devices/test_pauli_channel_table.py` |
| One-qubit row between `H` … `H`: P(1) = p_y + p_z | analytic | same |
| Spectator row (on a qubit the command does not touch) flips only that qubit: P(spectator = 1) = p_x + p_y | analytic | same |
| Two-qubit order, superdense coding: Bell pairs (q0, a0) and (q1, a1) by `H`, `CX`; a row on (q0, q1) with `p[k] = 1`; decoding by `CX`, `H`.  Each of the 15 `k` gives its own deterministic 4-bit outcome (I → 00, X → a = 1, Z → q = 1, Y → both, per qubit), which pins `p[k]` ↔ (Pauli on `qubits[0]`, Pauli on `qubits[1]`) | analytic, superdense-coding table | same |
| Two rows `(p₁, 0, 0)` and `(p₂, 0, 0)` on the measured qubit of one command compose: P(flip) = p₁(1 − p₂) + p₂(1 − p₁) | analytic | same |
| `NoiseModel` bit flip on `X` plus a table row: P(flip) = p₁(1 − p₂) + p₂(1 − p₁) | analytic | same |
| 20 seeded random 3-qubit Clifford+Rz circuits (no recorded `Measure`, no condition) with seeded random tables of ≤ 4 one-qubit or ≤ 2 two-qubit rows: TVD ≤ 0.03 at 20,000 shots (Bretagnolle–Huber–Carol at δ = 1e-9 gives 0.026) | exact mixture by enumerating the Pauli patterns (≤ 256, zero weights skipped), each run with the Paulis inserted as explicit `qx.Command`s through the noiseless `statevector`, independent of the table code | same |
| A row on a gate whose classical condition is false, and a row in a branch not taken, have no effect | analytic | same |
| Row after `Reset`: P(1) = p_x + p_y after a reset to `|0⟩` | analytic | same |
| Inactive table (empty or all-zero), with and without an active `NoiseModel`: counts bit-identical to no table, same seed | round trip (additional) | same |
| Seeded table run is equal at 1 and 4 threads, 256 shots, each thread count in its own subprocess (`QARP_NUM_THREADS` is read once per process) | property (additional) | same |
| `batch_run` with `[t]` and with one table per set: per-set P(1) analytic; a wrong length is a `ValueError` | analytic | same |
| Validation, each a `ValueError` naming the row.  At build: equal two-qubit qubits, negative or NaN probability, row sum > 1, a negative index.  At `run`, for non-zero and all-zero rows alike: command index out of range, qubit out of range, row after `Measure` or a branch marker.  A float index array is a `TypeError` | spec | same |
| C++: CSR order, `after(i)` in insertion order and without all-zero rows, `size()` counting all-zero rows, `active()`, `operator+` row order | spec | `src/qarpx/tests/test_pauli_channel_table.cpp` |
| `SamplingResult(...)` fields read back.  `ValueError` for: `n_shots < 1`, `n_qubits > 64`, a sum mismatch, a negative or oversize count, a negative key, a key with bits at or above `n_qubits`, a ragged `cbit_history`, a non-empty `cbit_history` with `n_cbits = 0`.  `np.int64` keys and counts, and a `numpy` boolean `cbit_history`, are accepted.  A constructed result fed to `Sampler.run` gives the distribution of its counts | analytic: counts / n_shots | `tests/test_engines/test_extension_contract.py` |
| A minimal engine defined in the test module (outside `qarp`, with an `EXACT` path that builds `ExactResult` from `QarpSimulator.statevector`) runs `Sampler`, `PauliAveraging`, `batch_run` and parameter-shift `run_gradient` against analytic values, and `VQE` with an explicit `PauliAveraging` at `n_shots=EXACT` on H₂ | analytic values; FCI energy from `scipy.sparse.linalg.eigsh` at 1e-6 | same |
| `Engine.__init__`: `n_shots = 0` and `-1` raise `ValueError`; `1.5` and `True` raise `TypeError`; `np.int64(100)` and `EXACT` are accepted | spec | same |
| Hook-signature table: each hook named in §20 exists with the pinned signature | the §20 table (spec) | same |
| The `{COUNTS}` default: a `StateVector` primitive raises `CapabilityError` at `build`, naming `supported_consumes`; `QarpEngine`, `CudaqEngine` and `_StubEngine` declare both members, and the in-tree behaviour is unchanged | spec | `tests/test_engines/test_capability_validation.py` |
| An engine with `provides_amplitudes = False` and no `noise_model` attribute rejects `PauliShadow`, and the message does not mention `noise_model` | spec | same |
| `QITE` runs on a non-`QarpEngine` engine that sets `supports_initial_state` and whose host simulator is a `QarpSimulator`, and its per-step energies track the exact imaginary-time trajectory at 3e-3; it rejects, with `CapabilityError` at construction naming the capability, an engine without `supports_initial_state` (`CudaqEngine` where available, and a stub whose host simulator lacks `initial_state=`) and one with no host simulator | scipy `expm` trajectory (`_exact_ite` in `test_qite.py`) | `tests/test_algorithms/test_composite/test_qite.py` |
| `check_engine` passes on noiseless `QarpEngine`, on noisy `QarpEngine` with `noiseless=False`, and on `CudaqEngine` where the build has CUDA-Q | the analytic values of group 6: LSB `X`, P(1) = ½, sin²(θ/2), cos θ + 2 sin θ, −sin θ, the EXACT `X` outcome, cos(θ/2) | `tests/test_testing/test_engine_checks.py` |
| `check_engine` fails on each deliberately broken engine, and the message names both the check and the §20 clause.  The broken engines: MSB bit order; a fixed internal seed; one seed for every circuit; reversed result order; a skipped consumes guard (`provides_amplitudes = True`, `supported_consumes = {COUNTS}`, `_validate_primitive` overridden to skip it); a wrong `batch_run` shape; a doubled `Ry` angle; an `__init__` that sets its own state and then calls `Engine.__init__()` without the seed, so `_seed` is lost.  One broken engine also runs under `python -O` in a subprocess and still fails | each break violates an analytic value or a stated rule | same |
| `check_resource_modeler` passes on `CountRzModeler`; fails on one that rewrites `n_gates`, one that misses the `Custom` opacity rule and one with an empty name | §19 rules | `tests/test_testing/test_modeler_checks.py` |
| Template: its own tests pass.  They are `check_engine` twice, plus the crosstalk test: `H(0) · CX(1,2) · H(0)` gives P(qubit 0 = 1) = p at 20,000 shots within 5√(p(1 − p)/n) | analytic (H Z H = X) | `templates/extension/tests/test_engine.py`, run by `tests/test_templates/test_extension_template.py` |
| Template pin, parsed from its `pyproject.toml`: same `X.Y` as `qarp.__version__`, and at least `CONTRACT_FLOOR` | spec | `tests/test_templates/test_extension_template.py` |
| `import qarp` leaves `qarp.testing` out of `sys.modules`; `import qarp.testing` loads no deferred module | §15 | `tests/test_import_time.py` |
| `qarp.testing` is declared and justified as a namespace, and its public names equal `__all__` | §15 | `tests/test_conventions_exports.py` (unchanged; it parametrizes over packages) |
| Notebook runs, and its observable matches the analytic value | analytic | `examples/engines/mwe_extension_engine.ipynb` (nightly `--nbmake`) |
| Stub matches the built module | generated stub | `tests/test_stubs.py` (unchanged) |

## Phases

### Phase 1 — Simulator: Pauli table and constructible result

- [x] `PauliChannelTable` (C++ header, source, umbrella include, CMake), C++ tests. *(2026-12-10)*
- [x] `QarpSimulator::run` / `batch_run` take the table; the `stochastic` flag;
      rows applied after the `NoiseModel` channel. *(2026-12-10)*
- [x] Bindings: the table, the `pauli_channels` argument, the `SamplingResult`
      constructor; ABI 17 → 18 in `bindings.cpp` and `_abi.py`; stub regenerated under
      Python 3.12. *(2026-12-10)*
- [x] `tests/test_devices/test_pauli_channel_table.py`; the `SamplingResult` rows of
      `test_extension_contract.py`. *(2026-12-10)*
- [x] §14 edits. *(2026-12-10)*

### Phase 2 — Engine contract

- [x] `Engine.__init__` with validation; `QarpEngine` and `CudaqEngine` call it. *(2026-12-10)*
- [x] `supported_consumes` (default `{COUNTS}`; `QarpEngine`, `CudaqEngine` and
      `_StubEngine` declare both) and its guard; the noiseless guard and its message. *(2026-12-10)*
- [x] `QITE` capability check. *(2026-12-10)*
- [x] Hook docstrings on `Engine` (the §20 table, reserved names, internal hooks
      marked). *(2026-12-10)*
- [x] `test_extension_contract.py` (minimal engine end to end, hook signatures,
      `__init__` validation), `test_capability_validation.py`, `test_qite.py` additions. *(2026-12-10)*
- [x] §15 clauses, §20 *Extension contract*, *at a glance* row, *References* → §21;
      `AGENTS.md`. *(2026-12-10)*

### Phase 3 — `qarp.testing`

- [x] `check_engine`, `check_resource_modeler`; `qarp.__all__` and docstring. *(2026-12-10)*
- [x] `tests/test_testing/` (passes on core engines, fails on each broken engine);
      `tests/test_import_time.py`. *(2026-12-10)*
- [x] `docs/api/qarp.testing.rst`. *(2026-12-10)*

### Phase 4 — Template, guide, example, records

- [x] `templates/extension/`, `tests/test_templates/`, the mypy job. *(2026-12-10)*
- [x] `docs/source/extensions.rst`, `docs/index.rst`, the pointer in `engines.rst`. *(2026-12-10)*
- [x] `examples/engines/mwe_extension_engine.ipynb`. *(2026-12-10)*
- [x] `CHANGELOG.md` (*Added*: extension contract, `PauliChannelTable`,
      `SamplingResult` constructor, `qarp.testing`, `Engine.supported_consumes`,
      `Engine.__init__`; *Changed*: the `QITE` capability check, the noiseless guard,
      `n_shots` validation in `QarpEngine` and `CudaqEngine`). *(2026-12-10)*
- [x] `RELEASING.md`: the release carrying this confirms or raises the template's pin
      and `CONTRACT_FLOOR`, and a minor release bumps the template pin. *(2026-12-10)*
- [x] `to_do.md`: the seed-overlap entry. *(2026-12-10)*

## Deviations log

Found while implementing, before the green-light.  Each changes the design text above
as stated here.

- **Row layout (§3, C++ sketch).** `PauliChannelRow` holds `std::vector<uint32_t>
  qubits` and no `arity` field: `apply_channel` takes a vector, so no shot allocates.
- **Row lookup (§3 *Cost*).** The table keeps its rows sorted by command and exposes
  `rows()` and `offsets(n_commands)`; it has no `after(i)`.  `run` builds the offset
  vector once per call, after validation, and looks rows up in O(1) per command.  A
  CSR offset array cannot be built with the table, because command indices are bounded
  only once `run` sees the command list.
- **`SamplingResult` (§2).** `counts` is any `Mapping`.  A zero count is dropped, since
  bincount-style merges produce them.  A `cbit_history` bit is a `bool`, a
  `numpy.bool_` or an integer equal to 0 or 1; a `str` or `bytes` row is a `ValueError`,
  because read by truthiness `"01"` would become `[True, True]`.  Counts are read by
  key, and bits are counted as iterated, never from `items()` pairs or `__len__`.  A
  `bool` `n_shots`, `n_qubits`, `n_cbits`, key or count is a `TypeError`, as for
  `Engine.__init__`.
- **`PauliChannelTable` (§3).** `PauliChannelTable()` is the empty table, and `0 + t`
  works, so `sum(tables)` works.  `offsets` raises `std::out_of_range` for a row past
  the command list.  `batch_run` validates each table once, before any set runs.
- **`batch_run` tables (§3).** An explicit empty `pauli_channels=[]` is a `ValueError`.
  Every table is validated before any set runs, and the error names the set.
- **Conditioned-command row test.** It is in C++ only: Python builds no conditioned
  `Command`, because conditions always become branch markers.  The branch-not-taken
  case is tested in Python.
- **`check_engine` (§4).**
  - It returns the skipped checks as a `tuple[str, ...]` of `"group: check"` names
    and emits no warnings, which abort a downstream run under `-W error`.
  - A *capabilities* group: with `supports_initial_state`, a `Sampler` with
    `initial_state=` honours it; a host statevector simulator returns LSB amplitudes
    and, with the flag, honours `initial_state=`.  Skipped on a routing engine.
  - Added checks: two equal parameter sets of one `batch_run` give different counts,
    and `batch_run(n_shots=k)` returns results with exactly `k` shots.
  - The different-seeds check samples 4 qubits, so a 4-qubit device runs it, with a
    TVD floor of `min(0.25, 0.25·√(16/(π·n_shots)))`, 4σ below the expected distance.
    A fixed 0.05 failed a correct engine at 100,000 shots.
  - A result may be wider than the block (a device register); the check reads the
    marginal of the block's qubits.
  - With `noiseless=False`, the noise-robust value checks still run: the most
    frequent outcome of `X` on qubit 0, and result order across two primitives.  An
    engine that is noisy at check time must report `provides_amplitudes = False`.
  - `run()` is checked with parameters bound at call time, and one value check is odd
    in θ (⟨X⟩ = sin θ), so a dropped or negated binding fails.
  - The two-identical-`Sampler`s check uses the same shot-scaled floor as the
    different-seeds check, so `seed + k` circuit seeds fail.  The per-set check stays
    `!=` until the seed note is fixed.
  - The reserved-name check also reads the instance's attributes.
  - An exception other than `AssertionError` inside a group is re-raised as that
    group's failure, naming the clause.
- **Tests.** The minimal engine lives in `tests/minimal_engine.py`, shared by
  `test_extension_contract.py` and the broken-engine tests.  `test_extension_contract.py`
  runs `check_engine` on it for the analytic rows; the broken-engine tests show the kit
  fails when it should.
- **`CompiledCircuit`** is exported from `qarp.engines`, so an extension annotates its
  hooks through a public path (§20 lists its fields as stable).
- **`provides_amplitudes` (§1, §20).** It is False for any engine that cannot provide
  exact amplitudes, noisy or sampling-only; such an engine gives up `n_shots=EXACT` and
  `requires_noiseless` primitives.  The guards' hint says "cannot provide exact
  amplitudes", and the amplitudes guard uses it too.  Messages name the capability,
  never `QarpEngine`.
- **§20 text.**
  - The stable surface is every public name as §15 defines it: a package's `__all__`,
    and, for a public module without one (`qarp.errors`, `operators.models`, …), the
    names it defines.
  - An extension may be domain code as well as an engine, noise model, cost model or
    blocks.  It may import `qarpx`.  It installs under its own import name, never under
    `qarp`, so code that moves out of the tree changes its import path, which is a
    breaking change.
  - Per-set seeds below the circuit seed are the engine's.
  - "Core" is replaced by "nothing in this repository, `qarp.toolkits` and the tests
    included" for the import rule, and by `qarp` in the other clauses, so the rules hold
    under any later definition of core.  The guide says domain code meant to move
    in-tree follows the rules for in-tree domain code.
  - The stable `qarpx` list adds `Param` (`value`, `is_symbolic`, `is_concrete`) and the
    `QarpSimulator()` constructor.
- **Template (§5).**
  - `_dispatch_one` and `_sweep` share one evaluation path, and both derive per-set
    seeds with `SeedSequence`, so `run()` equals set 0 of `batch_run`.
  - The crosstalk table is built once per compiled circuit.
  - `tests/test_templates` also checks that the template's packaging finds its package.
  - The template's tests assert that the expected skipped checks are among those
    returned, never the exact tuple, so a patch release that adds a check does not
    break a copied extension.
- **Example.** The notebook's engine applies a Z error after each `Rz(θ)` with
  probability κ·|θ|/π.  The rate depends on the angle, so a `NoiseModel` cannot express
  it.  It declares finite differences and SPSA only, because its noise depends on the
  parameters.

Found in the green-light review at `e524606`.

- **Scope.** Seven files outside the green-lit Scope list are added to it:
  `src/qarp/engines/__init__.py`, `composite_algorithm.py`, `sampler.py`,
  `state_vector.py`, `tests/minimal_engine.py`, `test_montecarlo_gpu.py` and
  `docs/source/errors.rst`.
- **§15.** The clause on consumer trees reads "and `qarp` never imports any of them", a
  rule over every consumer tree; the plan named `templates/` only.
- **§20.**
  - A closing bullet, "`qarp.testing` checks the contract", names `check_engine` and
    `check_resource_modeler` and the failure they raise.
  - The hook table drops "an engine that returns a host statevector simulator and routes
    also overrides `_routed`": the `_routed()` row already covers any engine that
    routes.
  - The routed `initial_state` rejection names `CapabilityError` and the
    `supports_initial_state` condition, and follows §14: it is refused only when the
    initial logical→physical map is not the identity.
  - The `supports_initial_state` row names `prim.initial_state_at(n_qubits)`, which pads
    the seed with |0⟩ on a register wider than the block; the guide says the same.
  - `_sweep(primitives, …)` matches the base signature, here, in the `Engine` docstring
    and in the guide.
- **`provides_amplitudes`.** The property docstring and the kit's clause text state the
  new meaning.  The amplitudes and noiseless rejections give the cause the engine has:
  an active noise model to disable, or `provides_amplitudes` False.
- **`docs/source/errors.rst`** quotes the current messages and has rows for the
  `supported_consumes` rejection and the widened `requires_noiseless` guard.
- **`PauliChannelTable` docstrings.** A row on a command after a `Measure`, or on a
  `Barrier`, flips the state, never a recorded bit, so it is not a readout error.
  `batch_run` takes `[table]` to share one table across sets.
- **§14.** The `initial_state` bullet refuses the seed on an engine without
  `supports_initial_state` and when the router placed the register, as the routing
  bullet and §20 do.
- **§20, two more sentences.** Spawned per-set seeds remove the systematic overlap of
  `seed + k`, not chance overlaps of 32-bit seeds.  The check names `check_engine`
  returns change only in a minor release, since the template asserts them.
- **`PauliChannelTable` after a terminal `Measure`.** The docstring and the guide say a
  later row leaves counts disagreeing with `cbit_history` on that qubit.
- **Kit and template tests.** The `check_engine` docstring no longer claims it runs
  `check_resource_modeler`; the modeler is checked separately, as the guide shows.  The
  template packaging test reads `where` from the template's `pyproject.toml`.
- **Parked in `to_do.md`:** the per-set seed conventions, folded into the existing
  seed-overlap entry; rebuilding a result with no cbits; readout error; a value check
  for a noisy engine; and a `noiseless` capability for sampling-only engines.
