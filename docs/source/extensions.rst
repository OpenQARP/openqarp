Extensions
==========

An extension is a Python package, in its own repository and under its own
licence, that adds an engine, a noise model, a cost model, blocks or domain code
(problem builders, encodings) on top of ``openqarp``.  It imports ``qarp`` and
may import ``qarpx``.  Nothing in the OpenQARP repository, no ``qarp`` package
and no test, imports, tests or vendors an extension.

An extension installs under its own import name, never under ``qarp``: ``qarp``
is a regular package with no entry points.  Code that moves out of the
OpenQARP repository therefore changes its import path, which is a breaking
change listed in ``CHANGELOG.md`` under *Changed*.

The rules an extension builds on are §20 of the conventions
(``docs/contracts/qarp_conventions.md``), the *extension contract*.  This page
walks through them.  ``templates/extension/`` in the repository is a minimal
extension to copy.

Licence and pinning
-------------------

An extension chooses its own licence.  OpenQARP itself is Apache-2.0.

Pin OpenQARP with a compatible-release specifier on the first release that
carries the contract:

.. code-block:: toml

   dependencies = ["openqarp~=0.2.1"]

While OpenQARP is on ``0.x``, a patch release is compatible and a minor release
may break the contract (``RELEASING.md``, *Versioning*).  ``~=0.2.1`` admits
every ``0.2.x`` from ``0.2.1`` and no ``0.3``.  A breaking change to the
contract is listed in ``CHANGELOG.md`` under *Changed*, prefixed "Extension
contract:".

The stable surface
------------------

An extension may rely on:

- every public name as §15 defines it: a package's ``__all__``, and for a
  public module without one (``qarp.errors``, the ``operators.models``,
  ``integrals``, ``ucc``, ``onv`` and ``pyscf`` modules) the names it defines;
- the ``Engine`` hooks below, including the underscored ones, and the reserved
  attribute names;
- the fields of the ``CompiledCircuit`` records an engine receives:
  ``commands``, ``n_qubits``, ``stamp``, ``layout``, ``program``,
  ``parametric``, ``bound`` and ``mid_circuit``;
- from ``qarpx``: ``Command``, ``GateType``, ``substitute_all``,
  ``Transpiler``, ``GateSet`` and the named gate sets, ``route`` with
  ``RoutingOptions`` and ``RoutingResult``, ``compile_for_device`` and the
  ``qx.CompiledCircuit`` it returns, ``Architecture``,
  ``reindex_sampling_result``, ``SamplingResult`` and its constructor,
  ``Param``, the ``QarpSimulator()`` constructor and ``QarpSimulator.run`` /
  ``batch_run`` / ``statevector``, ``PauliChannelTable``, ``NoiseModel`` and
  ``Device``.  §20 lists which members of each are stable.

Anything else may change in a patch release.  In particular, every underscored
member of ``Engine`` not named below is internal.

Writing an engine
-----------------

An engine subclasses :class:`~qarp.engines.Engine`.  The base class owns
``build()``, ``run()``, ``batch_run()`` and ``run_gradient()``: it validates
each primitive, flattens its circuits and calls the engine's hooks.

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Hook
     - Kind
     - Contract
   * - ``__init__(*, seed=None, n_shots=10_000)``
     - call it first
     - Sets ``_seed``, ``_n_shots`` and ``_primitives``.  ``n_shots`` is a
       positive integer or ``qarp.EXACT``.
   * - ``_compile_one(flat, block_n_qubits)``
     - required
     - Returns ``(commands, sim_n_qubits, layout)``; ``layout`` is ``None``
       unless routing permuted the register.
   * - ``_compile_stamp()``
     - override when compile reads settings
     - Every setting ``_compile_one`` reads.  ``build(rebuild=False)`` reuses
       circuits compiled under an equal stamp.
   * - ``_dispatch_one(prim, compiled, ordinal, params)``
     - required
     - Binds ``params``, simulates, returns ``(prim.run(results), ordinal +
       circuits sampled)``.
   * - ``_sweep(primitives, compiled_per_prim, param_sets, shots_override)``
     - required
     - ``results[set][prim]``, each set evaluated as ``_dispatch_one`` does.
       Never calls ``build()``.
   * - ``_post_compile_check``, ``_pre_run``, ``_pre_dispatch_check``
     - optional
     - Rejections with ``CapabilityError``, and per-call state sync.
   * - ``_routed()``, ``_host_statevector_simulator(n_qubits)``
     - optional
     - Routing, and a host simulator for algorithm-level statevector paths.
   * - ``_default_gradient_method(prim)``
     - optional
     - The concrete method ``"default"`` resolves to for ``prim``; it must be
       declared in ``gradient_methods``.
   * - ``provides_amplitudes``
     - property
     - ``False`` when the engine cannot provide exact amplitudes.
   * - ``supported_consumes``, ``supports_initial_state``,
       ``supports_cbit_readout``, ``gradient_methods``
     - class attributes
     - The capabilities the engine declares.  ``qarp`` reads these, never the
       engine's class.
   * - ``resource_modeler()``
     - optional
     - A cost model for ``qarp.resources`` (below).
   * - ``_circuit_seed``, ``_resolve_shots``, ``_reject_true_mcm``
     - call, do not override
     - Per-circuit seeds, shot resolution and the shared mid-circuit error.

The base class and the gradient path store ``_shift_plans``,
``_build_generation`` and ``_gradient_rng_state`` on the engine, so a subclass
does not define those names.

A minimal noiseless engine
^^^^^^^^^^^^^^^^^^^^^^^^^^

The engine below runs every circuit on a ``qx.QarpSimulator`` as written.
It handles the two cases a counts primitive asks for: finite shots, and
``qarp.EXACT``, which it serves from the statevector because it reports
``provides_amplitudes``.

.. code-block:: python

   import numpy as np

   import qarpx as qx
   from qarp import Consumes, Shots
   from qarp.engines import Engine, exact_result


   class MinimalEngine(Engine):
       supported_consumes = frozenset({Consumes.COUNTS})
       gradient_methods = frozenset({"default", "parameter-shift"})

       def __init__(self, seed=None, n_shots=10_000):
           super().__init__(seed=seed, n_shots=n_shots)
           self._sim = qx.QarpSimulator()

       def _compile_one(self, flat, block_n_qubits):
           return list(flat), block_n_qubits, None

       def _dispatch_one(self, prim, compiled, ordinal, params):
           n_shots = self._resolve_shots(prim)
           (result,) = self._evaluate(prim, compiled, [params], n_shots, ordinal)
           return result, ordinal + (0 if n_shots is Shots.EXACT else len(compiled))

       def _sweep(self, primitives, compiled_per_prim, param_sets, shots_override):
           per_prim, ordinal = [], 0
           for prim, compiled in zip(primitives, compiled_per_prim, strict=True):
               n_shots = self._resolve_shots(prim, shots_override)
               per_prim.append(self._evaluate(prim, compiled, param_sets, n_shots, ordinal))
               ordinal += 0 if n_shots is Shots.EXACT else len(compiled)
           return [[results[i] for results in per_prim] for i in range(len(param_sets))]

       def _evaluate(self, prim, compiled, param_sets, n_shots, ordinal):
           per_circuit = []
           for k, circuit in enumerate(compiled):
               seeds = set_seeds(self._circuit_seed(ordinal + k), len(param_sets))
               per_circuit.append(
                   [
                       self._run_circuit(circuit, params, n_shots, seed)
                       for params, seed in zip(param_sets, seeds, strict=True)
                   ]
               )
           return [prim.run([runs[i] for runs in per_circuit]) for i in range(len(param_sets))]

       def _run_circuit(self, circuit, params, n_shots, seed):
           commands = circuit.commands
           if params and circuit.parametric:
               commands = qx.substitute_all(commands, dict(params))
           if n_shots is Shots.EXACT:
               return exact_result(commands, circuit.n_qubits, simulator=self._sim)
           return self._sim.run(commands, circuit.n_qubits, n_shots, seed)

``run()`` and ``batch_run()`` share ``_evaluate``: ``run()`` is a sweep over one
parameter set.  Results are passed to ``prim.run`` in ``prim.sub_blocks``
order, one per compiled circuit.  An engine that routes maps each sampled
result back to logical order with ``qx.reindex_sampling_result`` before that
call.

Seeds
^^^^^

Circuit ``k`` of one call is seeded with ``_circuit_seed(ordinal + k)``, and
``_dispatch_one`` returns ``ordinal`` advanced by the circuits it sampled.
This keeps circuits that share an ansatz prefix, such as the measurement groups
of one ``PauliAveraging``, from drawing identical random tapes.

Seeds below that level, such as the per-set seeds of a sweep, belong to the
engine.  A trajectory run on ``QarpSimulator`` seeds shot *s* with ``seed + s``,
so a parameter set seeded ``seed + 1`` would replay the previous set's shots
shifted by one.  Derive sub-streams with ``numpy.random.SeedSequence`` instead.
That removes the systematic overlap; chance overlaps of 32-bit seeds remain.
Child ``i`` of a spawn does not depend on how many children are spawned, so
``run()`` draws what set 0 of ``batch_run`` draws:

.. code-block:: python

   def set_seeds(seed, n_sets):
       if seed is None:
           return [None] * n_sets
       return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_sets)]

Merging results
^^^^^^^^^^^^^^^

An engine that splits a circuit into parts, or runs it in batches, merges the
samples itself and returns one ``qx.SamplingResult`` per circuit.  The
constructor validates its input: counts sum to ``n_shots``, and every key fits
in ``n_qubits`` bits.

.. code-block:: python

   def merge(results):
       counts = {}
       for r in results:
           for key, count in r.counts.items():
               counts[key] = counts.get(key, 0) + count
       first = results[0]
       history = [row for r in results for row in r.cbit_history] if first.n_cbits else []
       return qx.SamplingResult(
           counts,
           sum(r.n_shots for r in results),
           first.n_qubits,
           n_cbits=first.n_cbits,
           cbit_history=history,
       )

Capabilities
^^^^^^^^^^^^

``qarp`` decides what an engine can run from what it declares:

- ``supported_consumes`` defaults to ``{Consumes.COUNTS}``.  A primitive that
  consumes anything else, such as a ``StateVector`` (``AMPLITUDES``), is
  rejected at ``build()`` with ``CapabilityError``.  An engine that declares
  ``AMPLITUDES`` serves it through ``prim.run_from_amplitudes``.
- ``provides_amplitudes`` is ``False`` for an engine that cannot provide exact
  amplitudes, noisy or sampling-only.  It then rejects ``n_shots=qarp.EXACT`` and primitives that require a
  noiseless engine, such as ``PauliShadow``.
- ``gradient_methods`` lists the gradient methods the engine runs.  Parameter
  shift, finite differences and SPSA need nothing beyond ``_sweep``.
  Parameter shift assumes that the noise does not depend on the shifted
  parameters; an engine whose noise does declares only ``"finite-diff"`` and
  ``"spsa"``, and overrides ``_default_gradient_method(prim)`` to return one of
  them, so ``run_gradient(method="default")`` and ``VQE(gradient=True)`` work.
- An engine whose noise is its own model, not a ``qx.NoiseModel``, does not
  call it ``noise_model``: the base reads that attribute to refuse
  noiseless-only primitives and to tell users how to turn the noise off.
- ``supports_initial_state`` and ``_host_statevector_simulator`` enable
  primitives that seed the register and algorithms that read the
  statevector, such as ``QITE``.
- ``supports_cbit_readout`` enables a ``Sampler`` that reads the classical
  register (``measured_cbits``), such as the dynamic mode of ``IQPE``.  The
  engine's sampled results then carry the end-of-shot register, also on a
  circuit that measures, resets and reuses a qubit, as
  ``QarpSimulator.run`` returns it and the ``qx.SamplingResult`` constructor
  takes it (``n_cbits``, ``cbit_history``).
- An engine that sets ``supports_initial_state`` seeds each circuit with
  ``prim.initial_state_at(n_qubits)``.  On a register wider than the block,
  such as a device, that pads the seed with |0⟩ on the extra qubits, where
  ``prim.initial_state`` itself would be rejected by the simulator.  A
  routing engine also raises ``CapabilityError`` when the router placed the
  register, that is when the initial logical→physical map is not the
  identity.

An engine that attaches noise to compiled commands compiles without
optimisation, because an optimiser would cancel gates across the noise sites.

Per-instruction noise: ``PauliChannelTable``
--------------------------------------------

``qx.NoiseModel`` attaches one channel per gate type.  A
``qx.PauliChannelTable`` attaches Pauli channels to individual commands, so the
probability can depend on the instruction: its angle, its position, or a
neighbouring qubit.  Each row reads "after command *i*, apply this Pauli channel
to these qubits".  A row may name a qubit the command does not touch, which
expresses spectator and crosstalk errors.

.. code-block:: python

   circuit = [
       qx.Command(qx.GateType.H, 0),
       qx.Command(qx.GateType.CX, 0, 1),
   ]
   # A Z error with probability 0.01 on qubit 2 after the CX (command 1).
   spectator = qx.PauliChannelTable(
       command=np.array([1], dtype=np.int64),
       qubit=np.array([2], dtype=np.int64),
       probs=np.array([[0.0, 0.0, 0.01]]),
   )
   # Two-qubit depolarizing noise after the CX: 15 probabilities in PauliChannel2q order.
   depolarizing = qx.PauliChannelTable.two_qubit(
       command=np.array([1], dtype=np.int64),
       qubits=np.array([[0, 1]], dtype=np.int64),
       probs=np.full((1, 15), 0.02 / 15),
   )
   sim = qx.QarpSimulator()
   noisy = sim.run(circuit, 3, 1000, 42, pauli_channels=spectator + depolarizing)

One-qubit rows carry ``(p_x, p_y, p_z)``.  Two-qubit rows carry 15
probabilities: ``p[k]`` applies Pauli ``(k + 1) & 3`` to ``qubits[0]`` and
``((k + 1) >> 2) & 3`` to ``qubits[1]``, with I, X, Y, Z = 0, 1, 2, 3.  ``t + u``
holds the rows of ``t`` and then those of ``u``.

- After command *i* is applied, the ``NoiseModel`` channel for its gate type acts
  first, then the table's rows for *i* in insertion order.
- Row indices name positions in the list handed to ``run``.  A command skipped
  by a false classical condition, or inside a branch not taken, skips its rows.
- An active table (one row with a non-zero probability) takes the per-shot
  trajectory path.  An inactive table changes nothing.
- ``run`` rejects a row whose command index or qubit is out of range, and a row
  after a ``Measure`` or a branch marker, with ``ValueError``.  A row on a
  later command or a ``Barrier`` flips the qubit's state, never a recorded bit,
  so it is not a readout error: after a terminal ``Measure``, counts then
  disagree with ``cbit_history`` on that qubit.
- ``batch_run`` takes a list of tables: one shared by every set, or one per set.

The table is a simulator-level hook.  ``QarpEngine`` does not take one; an
engine builds the table for each circuit it runs and passes it to
``QarpSimulator.run``, as the template does.

Resource modelers
-----------------

A cost model is an object with a ``name`` and a ``model(commands, vector)``
method that returns ``vector.with_model(modeler=..., t_count_modeled=...,
extras=...)``.  It plugs into
``qarp.resources.estimate(modeler=...)`` and into an engine's
``resource_modeler()``.  It never rewrites the counted fields, and a ``Custom``
command in the stream nulls its outputs (conventions §19).

.. code-block:: python

   class RzTCount:
       name = "rz:t=1"

       def model(self, commands, vector):
           n_rz = sum(1 for c in commands if c.gate == qx.GateType.Rz)
           opaque = any(c.gate == qx.GateType.Custom for c in commands)
           return vector.with_model(
               modeler=self.name,
               t_count_modeled=None if opaque else float(n_rz),
               extras={"n_rz": float(n_rz)},
           )

Blocks
------

An extension defines blocks by subclassing :class:`~qarp.blocks.SimpleBlock`
or :class:`~qarp.blocks.CompositeBlockBase`, as described on the
:doc:`blocks` page.  Blocks need nothing beyond the public
``qarp.blocks`` surface.

Domain code
-----------

Domain code, such as problem builders, encodings and result recovery, that may
later move into OpenQARP follows the rules for in-tree domain code, which the
:doc:`toolkits` page gives.  It returns instances of ``qarp`` block classes built
from its own objects instead of defining block or algorithm classes, reaches
``qarp`` through public names only, and does not import ``qarpx``.

Testing an extension
--------------------

:mod:`qarp.testing` checks an engine or a modeler against the contract.  Its
checks raise ``AssertionError`` naming the check and the §20 clause it
enforces, so they run under pytest or any other runner.

.. code-block:: python

   from qarp.testing import check_engine, check_resource_modeler

   skipped = check_engine(lambda seed: MinimalEngine(seed=seed))
   print("skipped:", skipped)
   check_resource_modeler(RzTCount())

``check_engine(make_engine, *, noiseless=True, n_shots=4000)`` builds engines
with ``make_engine(seed)``.  It checks the engine's structure, result shapes,
capability rejections, seeding and build reuse.  With ``noiseless=True`` it also
compares results with analytic values, among them the LSB bit order, a
``batch_run`` sweep of ``Ry(θ)`` and a two-group ``PauliAveraging``.  Pass
``noiseless=False`` for a noisy engine, which must report
``provides_amplitudes = False``.  ``check_engine`` returns the names of
the checks it skipped because the engine does not declare what they need, such
as ``"values: StateVector overlap"`` for an engine without ``AMPLITUDES``.  A
later patch release may add checks, so an extension's tests assert at most that
the checks they expect to be skipped are among them.

The template
------------

``templates/extension/`` is a minimal installable package with one engine,
``CrosstalkEngine(p)``.  After every two-qubit gate it applies a Z error with
probability ``p`` to each neighbouring spectator qubit, through a
``PauliChannelTable`` built per circuit.  Its tests run ``check_engine`` and
compare one spectator error with its analytic value.

.. docs-lint: skip the template package is not part of qarp; tests/test_templates runs its tests

.. code-block:: python

   from qarp_extension_template import CrosstalkEngine

   engine = CrosstalkEngine(0.01, seed=7)

To start an extension, copy the directory, rename the package, replace the
``LICENSE`` file and replace the engine.  The README in the directory lists the
steps.  ``examples/engines/mwe_extension_engine.ipynb`` builds a similar engine
inline.
