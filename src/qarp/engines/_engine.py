"""Abstract base class for OpenQARP execution engines.

Concrete engines share the same surface so callers (composite algorithms,
primitives) can swap backends with a one-line change.  This module captures
that surface as an ABC, plus the helpers all engines share (parameter
coercion, observable conversion).  Gradient methods live in ``_gradients``;
``run_gradient`` below is the template that dispatches to them.

Primitives hand the engine unbuilt circuit trees from ``circuits()``;
``build()`` plans or compiles each into a ``CompiledCircuit`` record, and
``run()`` / ``batch_run()`` execute the records.
"""

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

import numpy as np

import qarpx as qx

from .._sampling_distribution import PrimitiveResult, pack_bits
from .._types import Consumes, ExactResult, Shots
from ..errors import CapabilityError
from ._runnable import Runnable

# Stream for SPSA directions on an engine built without a seed.
_UNSEEDED_GRADIENT_STREAM = 0

if TYPE_CHECKING:
    from qarp.resources import ResourceModeler

# Gate types that force per-shot trajectory simulation (mirrors
# ``needs_trajectory`` / ``measurements_are_terminal`` in qarp_simulator.cpp).
_MCM_GATES = frozenset(
    {
        qx.GateType.Reset,
        qx.GateType.BranchBegin,
        qx.GateType.BranchElse,
        qx.GateType.BranchEnd,
    }
)


def _find_true_mcm(commands):
    """Return the first true mid-circuit command, or None.

    True MCM = Reset / branch markers / classically-conditioned gates, or a
    recorded ``Measure`` followed by non-measurement work on the same qubit.
    Terminal measure-all layers (Sampler, PauliAveraging) are NOT mid-circuit
    and return None.  Shared by the CudaqEngine engine-wide rejection,
    ``Engine._validate_flat_commands`` and ``exact_result``.
    """
    last_use: dict[int, int] = {}
    for i, cmd in enumerate(commands):
        if cmd.gate in (qx.GateType.Measure, qx.GateType.Barrier):
            continue
        for q in cmd.qubits:
            last_use[q] = i

    for i, cmd in enumerate(commands):
        disallowed = cmd.gate in _MCM_GATES or len(cmd.condition_bits) > 0
        if not disallowed and cmd.gate == qx.GateType.Measure and len(cmd.cbits) > 0:
            for q in cmd.qubits:
                if last_use.get(q, -1) > i:
                    disallowed = True
                    break
        if disallowed:
            return cmd
    return None


# Probabilities below this are pruned from ExactResult.counts, each on its
# own: the total falls short of 1 by at most 2**n_qubits times this.
_EXACT_PRUNE_TOL = 1e-12


def _exact_result(sim, commands, n_qubits: int, initial_state=None) -> ExactResult:
    """Exact Born distribution of a circuit — the ∞-shot limit of sampling.

    Strips terminal ``Measure`` / ``Barrier`` commands (``needs_trajectory``
    refuses ANY recorded measure, and by the deferred-measurement principle
    the final measure-all distribution of a no-true-MCM circuit equals the
    Born distribution of its unitary prefix), runs ``sim.statevector`` on
    that prefix, and returns |ψ|² pruned below ``_EXACT_PRUNE_TOL``.  This is
    the analytic limit of the C++ terminal-measurement fast path (multinomial
    draws from the final |ψ|²) minus the draw — no RNG, seed-independent.

    Caller must have verified ``_find_true_mcm(commands) is None``.
    """
    stripped = [c for c in commands if c.gate not in (qx.GateType.Measure, qx.GateType.Barrier)]
    if initial_state is None:
        sv = np.asarray(sim.statevector(stripped, n_qubits))
    else:
        # Only the CPU QarpSimulator accepts the kwarg; seeded primitives on
        # other engines are rejected in _validate_primitive before this runs.
        psi = np.ascontiguousarray(initial_state, dtype=np.complex128)
        sv = np.asarray(sim.statevector(stripped, n_qubits, initial_state=psi))
    probs = np.abs(sv) ** 2
    (idx,) = np.nonzero(probs > _EXACT_PRUNE_TOL)
    return ExactResult(n_qubits=n_qubits, keys=idx.astype(np.int64), probs=probs[idx])


def _exact_program_result(sim, program, n_qubits: int, initial_state=None) -> ExactResult:
    """``_exact_result`` for a structured program (§14): the same terminal
    strip, Born probabilities and pruning."""
    stripped = program.without_measurements()
    if initial_state is None:
        sv = np.asarray(sim.program_statevector(stripped, n_qubits))
    else:
        psi = np.ascontiguousarray(initial_state, dtype=np.complex128)
        sv = np.asarray(sim.program_statevector(stripped, n_qubits, initial_state=psi))
    probs = np.abs(sv) ** 2
    (idx,) = np.nonzero(probs > _EXACT_PRUNE_TOL)
    return ExactResult(n_qubits=n_qubits, keys=idx.astype(np.int64), probs=probs[idx])


def _reindex_exact(er: ExactResult, l2p) -> ExactResult:
    """Physical→logical bit permutation of an ``ExactResult``.

    Mirrors ``qx::reindex_sampling_result`` (router.cpp): logical bit ``l`` is
    physical bit ``l2p[l]``; ``n_qubits`` is unchanged; colliding keys
    accumulate.  Arrays in, arrays out — no dict is built on either side.
    """
    keys, inv = np.unique(pack_bits(er.keys, l2p), return_inverse=True)
    return ExactResult(
        n_qubits=er.n_qubits,
        keys=keys,
        probs=np.bincount(inv, weights=er.probs, minlength=len(keys)),
    )


def _qubit_operator_to_observable(qop, n_qubits: int):
    """Convert an OpenFermion QubitOperator to the qarpx Pauli-sum format.

    OpenFermion's QubitOperator references qubits by index in the same
    convention qarpx uses for X/Y/Z_gate dispatch — qubit ``q`` acts on
    LSB position ``q``.  No bit-reversal is needed (it would mismatch
    StateVector's ``pauli_expectation``, which sweeps the operator in this
    same LSB convention, producing wrong gradients for non-symmetric
    reference states).

    Returns: list of ``(pauli_string, coefficient)`` pairs where each
    Pauli string is a list of ``(qubit, op_char)`` tuples.
    """
    del n_qubits  # accepted for API symmetry; not needed without bit-reversal
    if isinstance(qop, qx.QubitOperator):
        # Fast path: the whole Pauli-sum list is built C++-side in a single
        # crossing instead of a Python loop over a materialized .terms dict.
        return qx.qubit_operator_to_observable(qop)
    out = []
    for term, coeff in qop.terms.items():
        out.append(([(q, op) for q, op in term], complex(coeff)))
    return out


def _operator_n_qubits(qop) -> int:
    """Number of qubits a QubitOperator acts on (highest index + 1)."""
    return max((q + 1 for term in qop.terms for q, _ in term), default=0)


def _seed_at(prim, n_qubits: int) -> Optional[np.ndarray]:
    """``prim``'s ``initial_state`` over ``n_qubits``, or None.

    A Runnable without ``initial_state_at`` gets its seed unpadded, as engines
    read it before that member joined the protocol.
    """
    if prim.initial_state is None:
        return None
    at = getattr(prim, "initial_state_at", None)
    if at is None:
        return np.ascontiguousarray(prim.initial_state, dtype=np.complex128)
    return at(n_qubits)


@dataclass(frozen=True)
class CompiledCircuit:
    """One circuit of a primitive as an engine compiled it, valid on any
    engine whose ``_compile_stamp()`` equals ``stamp``."""

    # Transpiled stream; empty when the program alone runs (a lowered circuit).
    commands: list
    # Simulator width: the device width once routed, else the block's.
    n_qubits: int
    stamp: tuple
    # Engine-owned routing record, None when the register was not permuted.
    layout: Any = None
    program: "Optional[qx.Program]" = None
    # Free symbols, so a parameter set is substituted; None reads ``commands``.
    parametric: Optional[bool] = None
    # The ``build(params=)`` binding as sorted (name, value) pairs: those
    # symbols are gone from ``commands``, so a later value for one is dropped.
    bound: tuple = ()
    # A true mid-circuit operation in ``commands``; always read from them.
    mid_circuit: bool = field(init=False)

    def __post_init__(self) -> None:
        if self.parametric is None:
            object.__setattr__(self, "parametric", any(c.is_parametric() for c in self.commands))
        object.__setattr__(self, "mid_circuit", _find_true_mcm(self.commands) is not None)


def _substituted(compiled: Sequence[CompiledCircuit], params: Mapping[str, float]) -> list:
    """Each circuit's stream with ``params`` bound."""
    return [
        qx.substitute_all(c.commands, params) if params and c.parametric else c.commands
        for c in compiled
    ]


def _coerce_params(params: Mapping) -> dict[str, float]:
    """Normalise parameter-dict keys: sympy.Symbol → str, values → float.

    Callers across the VQA family build ``{Symbol(θ): 0.5, ...}`` from
    ``ket.symbols`` (sympy Symbol objects) and pass that to ``engine.run``.
    The C++ ``qx.substitute_all`` requires ``dict[str, float]`` — coerce here
    so callers don't have to.
    """
    if not params:
        return {}
    return {str(k): float(v) for k, v in params.items()}


def _checked_n_shots(n_shots: Union[int, Shots]) -> Union[int, Shots]:
    """``n_shots`` as an engine default: a positive integer or ``Shots.EXACT``."""
    if n_shots is Shots.EXACT:
        return n_shots
    # bool is an int subclass, and a float would truncate in the simulator.
    if isinstance(n_shots, bool) or not isinstance(n_shots, (int, np.integer)):
        raise TypeError(f"n_shots must be a positive integer or qarp.EXACT, got {n_shots!r}")
    if n_shots < 1:
        raise ValueError(f"n_shots must be a positive integer or qarp.EXACT, got {n_shots}")
    return int(n_shots)


class Engine(ABC):
    """Common surface implemented by all concrete engines.

    Concrete engines own a transpiler + simulator, plan or compile each
    primitive's circuits once on ``build()``, then dispatch one or many
    parameter sets through ``run()`` / ``batch_run()`` keeping the per-shot
    loop in C++ (no Python round-trip per shot).

    **Extension hooks** (conventions §20).  ``build`` / ``run`` /
    ``batch_run`` / ``run_gradient`` are template methods; an engine supplies
    these hooks instead of overriding them.  They are the one exception to
    "the public surface is ``__all__``" (§15): their names and meanings are
    stable, and changing one is a breaking change.

    * ``__init__(*, seed=None, n_shots=10_000)`` — a subclass calls it first.
    * ``_compile_one(flat, block_n_qubits)`` (required) — returns
      ``(commands, sim_n_qubits, layout)``; ``layout`` is None unless routing
      permuted the register.
    * ``_compile_stamp()`` — every setting ``_compile_one`` reads.
    * ``_dispatch_one(prim, compiled, ordinal, params)`` (required) — binds
      ``params`` and returns ``(result, ordinal + seed-consuming runs)``:
      COUNTS with finite shots → ``prim.run`` over one sampled result per
      circuit, circuit ``k`` seeded with ``_circuit_seed(ordinal + k)``;
      COUNTS at ``Shots.EXACT`` → ``prim.run`` over ``ExactResult``s, no
      seed; AMPLITUDES → ``prim.run_from_amplitudes(streams, simulator=sim)``.
      A routing engine reindexes sampled results to logical order.
    * ``_sweep(primitives, compiled_per_prim, param_sets, shots_override)``
      (required) — ``results[set][prim]``, each set as ``_dispatch_one``.
    * ``_post_compile_check``, ``_pre_run``, ``_pre_dispatch_check``,
      ``_routed``, ``_host_statevector_simulator``,
      ``_default_gradient_method`` — optional, see each.
    * Capabilities: ``provides_amplitudes``, ``supported_consumes``,
      ``supports_initial_state``, ``supports_cbit_readout``,
      ``gradient_methods``, ``resource_modeler()``.
    * Called, never overridden: ``_circuit_seed``, ``_resolve_shots``,
      ``_reject_true_mcm``.  ``CompiledCircuit`` fields are read-only to an
      engine, and a third-party engine never sets ``program``.

    Reserved: a subclass never defines ``_shift_plans``,
    ``_build_generation`` or ``_gradient_rng_state``.  Every other
    underscore member is internal and may change in a patch release.
    """

    # The ``Consumes`` members this engine evaluates; a new member is opt-in.
    supported_consumes: frozenset[Consumes] = frozenset({Consumes.COUNTS})

    # True iff the engine's simulator accepts caller-supplied initial-state
    # amplitudes (primitive ``initial_state=``), and its host statevector
    # simulator takes ``initial_state=``.
    supports_initial_state: bool = False

    # True iff results carry the end-of-shot classical register
    # (``SamplingResult.cbit_history``), which ``measured_cbits`` reads.
    supports_cbit_readout: bool = False

    _seed: Optional[int]
    _primitives: list[Runnable]

    # Gradient methods this engine can run, by registry name (see
    # ``_gradients.GRADIENT_METHODS``).  Empty on the base: a subclass opts in.
    gradient_methods: frozenset[str] = frozenset()

    def __init__(self, *, seed: Optional[int] = None, n_shots: Union[int, Shots] = 10_000) -> None:
        """Shared engine state.  ``n_shots`` is the default for a primitive
        with ``n_shots=None``: a positive integer (``ValueError`` otherwise;
        ``TypeError`` for a ``bool``, a float or another type) or
        ``qarp.EXACT``."""
        self._n_shots = _checked_n_shots(n_shots)
        self._seed = seed
        self._primitives = []

    def batch_run(
        self,
        primitives: list[Runnable],
        param_sets: Sequence[Mapping],
        n_shots: Optional[Union[int, Shots]] = None,
        rebuild: bool = False,
    ) -> list[list[PrimitiveResult]]:
        """Sweep one set of primitives over multiple parameter dicts.

        Template: ``_batch_setup`` then the engine's ``_sweep``.

        Args:
            primitives:  Primitive instances to evaluate.
            param_sets:  One dict per evaluation point.
            n_shots:     Override engine-default shot count for this sweep.
            rebuild:     False (the default) reuses the circuits a prior
                ``build()`` compiled under this engine's settings, unless it
                bound ``params``, and raises ``RuntimeError`` for a primitive
                that has circuits but none compiled; True compiles every
                primitive afresh.  Either way the primitives ``run()``
                evaluates are those of the last ``build()``.

        Returns:
            ``results_by_set[set_idx][prim_idx] = scalar``.
        """
        override, param_sets = self._batch_setup(primitives, param_sets, n_shots, rebuild)
        return self._sweep(primitives, [p.compiled for p in primitives], param_sets, override)

    @abstractmethod
    def _sweep(
        self,
        primitives: Sequence[Runnable],
        compiled_per_prim: Sequence[Sequence[CompiledCircuit]],
        param_sets: Sequence[Mapping[str, float]],
        shots_override,
    ) -> list[list[PrimitiveResult]]:
        """Evaluate already-built primitives at many parameter points.

        ``compiled_per_prim[j]`` stands in for ``primitives[j].compiled``
        (the gradient path hands in rewritten copies).  Never calls
        ``build()``.  Returns ``results[set_idx][j]``.
        """

    def run_gradient(
        self,
        params: Mapping,
        method: str = "default",
        options: Optional[Mapping] = None,
    ) -> list[np.ndarray]:
        """Per-primitive gradients — one array per built primitive.

        Contract (``docs/contracts/qarp_conventions.md`` §17):

        * ``result[i]`` has shape ``(len(params),)`` with columns in the
          **insertion order** of ``params`` — for every method.
        * dtype is ``float64``, or ``complex128`` when the primitive's value
          is complex by *target* (TRANSITION_AMPLITUDE, an expectation value
          over a ``qx.Block`` operator, a complex HadamardTest).
        * The differentiated objective per target: EXPECTATION_VALUE and
          TRANSITION_AMPLITUDE — the value ``run()`` returns (Re and Im
          separately); a ``StateVector`` OVERLAP — ``|⟨bra|ket⟩|²`` although
          ``run()`` returns the amplitude (``gradient_kind ==
          "squared_overlap"``); every other primitive — the value ``run()``
          returns.

        ``method``: ``"default"`` (this engine's policy, from
        ``_default_gradient_method`` — adjoint where eligible on QarpEngine,
        parameter shift otherwise; may change between releases; its
        ``options`` are those of the methods it resolves to), ``"adjoint"``,
        ``"parameter-shift"``, ``"finite-diff"`` (``options``: ``fd_eps``,
        ``fd_order`` 1|2), ``"spsa"`` (``options``: ``spsa_c0``, ``num_spsa``,
        ``spsa_seed``).  An unknown name is a
        ``ValueError``; a method this engine does not declare in
        ``gradient_methods`` is a ``CapabilityError``.
        """
        from ._gradients import compute_gradients

        return compute_gradients(self, params, method, options)

    def resolve_gradient_method(self, prim: Runnable, method: str) -> str:
        """The concrete method ``run_gradient(method=...)`` would use for ``prim``."""
        from ._gradients import resolve_method

        return resolve_method(self, prim, method)

    def _default_gradient_method(self, prim: Runnable) -> str:
        """Extension hook (optional, §20): the concrete method ``"default"``
        resolves to for ``prim``, never ``"default"``; it must be in
        ``gradient_methods``, and may differ between primitives.  The base picks
        adjoint when this engine declares it, provides amplitudes and the
        primitive is eligible, else parameter shift."""
        from ._gradients import adjoint_eligible

        if (
            "adjoint" in self.gradient_methods
            and self.provides_amplitudes
            and adjoint_eligible(prim)
        ):
            return "adjoint"
        return "parameter-shift"

    def _adjoint_gradients(self, prims: Sequence[Runnable], params, symbol_names) -> list:
        """Adjoint-backprop hook; only engines declaring ``"adjoint"`` implement it."""
        raise CapabilityError(f"{type(self).__name__} has no adjoint gradient.")

    def _gradient_rng(self) -> np.random.Generator:
        """Engine-owned stream for stochastic gradient estimators (SPSA),
        seeded from ``Engine(seed=...)`` so equally seeded engines agree.  An
        unseeded engine uses a fixed stream so that independent processes
        still draw the same perturbation directions."""
        rng = getattr(self, "_gradient_rng_state", None)
        if rng is None:
            rng = np.random.default_rng(
                _UNSEEDED_GRADIENT_STREAM if self._seed is None else self._seed
            )
            self._gradient_rng_state = rng
        return rng

    # Engine-default shot count; ``Shots.EXACT`` makes exact readout the
    # engine-wide default.
    _n_shots: Union[int, Shots]

    @property
    def provides_amplitudes(self) -> bool:
        """Whether this engine can hand exact amplitudes to a primitive, and so
        serve ``n_shots=qarp.EXACT``.  False for any engine that cannot, noisy
        or sampling-only; dynamic on ``QarpEngine``."""
        return True

    def resource_modeler(self) -> "Optional[ResourceModeler]":
        """Modeler for ``qarp.resources.ResourceEstimator``, or None.

        Engines pricing gates beyond raw counting (e.g. a digital-Rz T-cost)
        override this.  No in-tree engine does: the base ``None`` is the only
        return, and the hook is the seam a modeling engine re-attaches to.
        """
        return None

    def _resolve_shots(self, prim: Runnable, override=None):
        """Per-primitive shot resolution: call override > prim.n_shots > engine default.

        Returns an ``int`` or ``Shots.EXACT``.  Dispatch order is pinned:
        engines branch on ``consumes`` first — AMPLITUDES primitives never
        consult the shots axis, so an engine-wide EXACT default resolving onto
        StateVector's hardcoded ``None`` is inert.
        """
        if override is not None:
            return override
        return prim.n_shots if prim.n_shots is not None else self._n_shots

    def _circuit_seed(self, ordinal: int) -> Optional[int]:
        """Decorrelate sampling streams across the circuits of one call.

        Structurally similar circuits (measurement groups sharing an ansatz
        prefix) must not draw identical random tapes — summing their results
        would otherwise carry correlated shot noise.  The prime stride also
        keeps ``QarpEngine.batch_run``'s per-set ``+i`` offsets from colliding
        across circuits.
        """
        if self._seed is None:
            return None
        return (self._seed + 100_003 * ordinal) % 2**32

    # ── Template lifecycle: build / run / batch head ────────────────────
    #
    # The compile→validate→dispatch loop lives here, once; engines supply the
    # extension hooks listed in the class docstring.

    def _compile_one(self, flat, block_n_qubits: int):
        """Extension hook (required).  Return ``(compiled_commands,
        sim_n_qubits, layout)`` for one stream; ``layout`` is None when no
        routing permuted the register, else an engine-owned record the base
        class only threads through.  An engine attaching noise to compiled
        commands does not optimise across them."""
        raise NotImplementedError

    def _compile_stamp(self) -> tuple:
        """The settings a ``CompiledCircuit`` depends on: ``build(rebuild=False)``
        reuses a primitive's circuits only under an equal stamp.  An engine
        whose compile reads more settings than its class extends it."""
        return (type(self),)

    def _post_compile_check(self, prim: Runnable, compiled, layout) -> None:
        """Engine-specific rejection of a freshly compiled circuit (no-op)."""
        return

    def _pre_run(self) -> None:
        """Per-call engine state sync before dispatch (no-op)."""
        return

    def _routed(self) -> bool:
        """True iff compiled circuits may carry a non-identity
        logical→physical map.  Engines that route override this."""
        return False

    def _resident_simulator(self, n_qubits: int):
        """Internal: a simulator capable of resident population evolution."""
        raise CapabilityError("This engine does not provide resident population evolution")

    def _host_statevector_simulator(self, n_qubits: int):
        """The live simulator an algorithm-level statevector fast path reads
        ``statevector(commands, n_qubits)`` from — uncompiled native stream
        in, LSB amplitudes in logical order out — or None when this engine
        has no host statevector API.  With ``supports_initial_state`` set,
        that ``statevector`` also takes ``initial_state=``.  An engine that
        caps the device→host transfer raises ``CapabilityError`` above its
        cap (``CudaqEngine``); the composite gate never probes ``_sim``.
        """
        return None

    def _pre_dispatch_check(self, prim: Runnable) -> None:
        """Engine-specific per-call rejection before dispatch (no-op)."""
        return

    def _plan_unbuilt(self, prim: Runnable, blk) -> "Optional[qx.Program]":
        """Program for a circuit's composition before it is built (§14
        *Structured execution*), or None to build it; no engine plans by
        default."""
        return None

    def _plan_built(self, prim: Runnable, blk, flat) -> "Optional[qx.Program]":
        """Structured program for one freshly compiled block, or None to run
        its gate stream (§14 *Structured execution*; no engine plans by
        default)."""
        return None

    def _dispatch_one(
        self,
        prim: Runnable,
        compiled: Sequence[CompiledCircuit],
        ordinal: int,
        params: Mapping[str, float],
    ):
        """Extension hook (required).  Simulate one primitive's compiled
        circuits with ``params`` bound, by the three branches of the class
        docstring.

        Returns ``(result, ordinal)`` — ``ordinal`` advanced by the number of
        seed-consuming circuit executions (see ``_circuit_seed``).
        """
        raise NotImplementedError

    def _reject_true_mcm(self, commands, *, primitive_name: str, reason: str) -> None:
        """Shared engine-incompatible mid-circuit rejection.

        Raises ``CapabilityError`` (never a bare RuntimeError) so callers can
        handle every engine-capability failure with one except clause.
        """
        cmd = _find_true_mcm(commands)
        if cmd is not None:
            raise CapabilityError(
                f"{type(self).__name__}: mid-circuit measurement / Reset / "
                "classical control is not supported in primitive "
                f"'{primitive_name}'.  {reason}  Use QarpEngine for circuits "
                f"with mid-circuit measurement.  Offending command: {cmd}"
            )

    def build(
        self,
        primitives: Sequence[Runnable],
        params: Mapping = {},
        rebuild: bool = True,
    ) -> None:
        """Compile all primitives (template method).

        Per primitive: ``prim.build()`` (derives its circuits, builds nothing)
        → ``_validate_primitive`` → per circuit: ``_plan_unbuilt``, else
        build → flatten → substitute → ``_validate_flat_commands`` →
        ``_warn_uninitialised_conditions`` → ``_compile_one`` →
        ``_post_compile_check`` → ``_plan_built``, into one
        ``CompiledCircuit`` each on ``prim.compiled``.  ``params`` are bound
        into the circuits.  ``rebuild=False`` reuses a primitive's circuits
        when all were compiled under this engine's ``_compile_stamp()`` and
        the same ``params``, re-validating it — capability-relevant state may
        have changed — and compiles it afresh otherwise.  The primitives
        become the set ``run()`` and ``run_gradient()`` evaluate.
        """
        # Gradient plans are cached per build; a rebuilt (or re-validated)
        # primitive set starts a new generation so no stale plan is reused.
        self._build_generation = getattr(self, "_build_generation", 0) + 1
        self._primitives = list(primitives)
        self._compile_primitives(self._primitives, _coerce_params(params), rebuild)

    def _compile_primitives(
        self, primitives: Sequence[Runnable], params: Mapping[str, float], rebuild: bool
    ) -> bool:
        """The per-primitive loop of ``build()``; True iff some primitive was
        compiled afresh."""
        stamp = self._compile_stamp()
        bound = tuple(sorted(params.items()))
        fresh = False
        for prim in primitives:
            if (
                not rebuild
                and prim.compiled
                # A bound symbol is gone from the circuit, and a stream bound to the
                # identity compiles to no command at all: reuse needs the same binding.
                and all(c.stamp == stamp and c.bound == bound for c in prim.compiled)
            ):
                self._validate_primitive(prim)
                continue
            # Validated with the circuits cleared: a rejected primitive keeps
            # no stale circuits for a later rebuild=False to reuse.
            prim.compiled = []
            prim.built_empty = False
            prim.build()
            self._validate_primitive(prim)
            prim.compiled = [
                self._compile_circuit(prim, blk, params, stamp, bound) for blk in prim.sub_blocks
            ]
            prim.built_empty = not prim.compiled
            fresh = True
        return fresh

    def _compile_circuit(
        self, prim: Runnable, blk, params, stamp: tuple, bound: tuple
    ) -> CompiledCircuit:
        program = self._plan_unbuilt(prim, blk)
        if program is not None:
            # Lowered from its composition, no stream: plan_structure refuses a
            # parametric part, so the program has nothing to bind.  The binding is
            # recorded all the same, so one reuse rule serves every circuit.
            return CompiledCircuit([], blk.n_qubits, stamp, program=program, bound=bound)
        blk.build()
        flat = blk.flatten()
        if params:
            flat = qx.substitute_all(flat, params)
        self._validate_flat_commands(prim, flat)
        self._warn_uninitialised_conditions(flat)
        compiled, sim_n, layout = self._compile_one(flat, blk.n_qubits)
        self._post_compile_check(prim, compiled, layout)
        return CompiledCircuit(
            compiled,
            sim_n,
            stamp,
            layout=layout,
            program=self._plan_built(prim, blk, flat),
            # Read from flat: the program is planned from it, and optimisation
            # can cancel a symbol out of ``compiled`` alone.
            parametric=any(c.is_parametric() for c in flat),
            bound=bound,
        )

    def kernels(self, primitive: Runnable) -> list[list[str]]:
        """The kernels ``run()`` and ``batch_run()`` execute for each circuit
        of ``primitive``, as :meth:`Block.kernels` lists them for one block:
        one list per circuit, in order, ``["gates"]`` where its gate stream
        runs (§14 *Structured execution*).  ``primitive`` must be compiled
        under this engine's settings; one with no circuits has no kernels.
        """
        stamp = self._compile_stamp()
        compiled = primitive.compiled
        if any(c.stamp != stamp for c in compiled):
            raise RuntimeError(
                f"{type(primitive).__name__} has no circuits compiled under this "
                "engine's settings. Call engine.build() first."
            )
        return [["gates"] if c.program is None else list(c.program.kinds()) for c in compiled]

    def run(
        self,
        params: Mapping = {},
    ) -> list[PrimitiveResult]:
        """Simulate all built primitives and return their scalar results.

        Template method: re-validates every primitive per call (noise toggles
        and ``initial_state`` mutations must not slip through), substitutes
        parameters, and defers the engine-specific simulation to
        ``_dispatch_one``.  A parameter ``build(params=)`` bound is a
        ``ValueError``.
        """
        params = _coerce_params(params)
        self._reject_bound(params)
        self._pre_run()
        results: list[PrimitiveResult] = []
        ordinal = 0
        for prim in self._primitives:
            self._validate_primitive(prim)
            self._pre_dispatch_check(prim)
            result, ordinal = self._dispatch_one(prim, prim.compiled, ordinal, params)
            results.append(result)
        return results

    def _reject_bound(self, names) -> None:
        """``ValueError`` when a name was bound by ``build(params=)`` into a
        circuit of the built primitives."""
        for prim in self._primitives:
            bound = {name for c in prim.compiled for name, _ in c.bound}
            clash = sorted(bound.intersection(names))
            if clash:
                raise ValueError(
                    f"{type(prim).__name__} was built with {', '.join(clash)} bound by "
                    "engine.build(params=...), so a value for it would be dropped: "
                    "build without binding it to vary it."
                )

    def _batch_setup(self, primitives, param_sets, n_shots, rebuild):
        """Shared ``batch_run`` head: sync, coerce, (re)build, and re-validate
        against a sweep-wide shot override.  Leaves the primitives ``run()``
        evaluates unchanged.  Returns (override, param_sets)."""
        self._pre_run()
        if not rebuild:
            # A build over a constant operator compiles no circuit, so an empty
            # ``compiled`` alone is not a missing build.
            unbuilt = [
                f"primitives[{i}] ({type(p).__name__})"
                for i, p in enumerate(primitives)
                if not p.compiled and not p.built_empty
            ]
            if unbuilt:
                raise RuntimeError(
                    "batch_run(rebuild=False) needs built primitives; not compiled: "
                    f"{', '.join(unbuilt)}.  Call engine.build(primitives) first, "
                    "or pass rebuild=True."
                )
        override = n_shots
        param_sets = [_coerce_params(ps) for ps in param_sets]
        # The gradient shift plans are keyed by index into ``_primitives`` and
        # read its circuits: a fresh compile may have replaced some.
        if self._compile_primitives(primitives, {}, rebuild):
            self._build_generation = getattr(self, "_build_generation", 0) + 1
        if override is not None:
            for prim in primitives:
                self._validate_primitive(prim, shots_override=override)
                for c in prim.compiled:
                    self._validate_flat_commands(prim, c.commands, shots_override=override)
        return override, param_sets

    def _needs_amplitudes(self, prim: Runnable, shots_override=None) -> bool:
        """True iff evaluating ``prim`` requires exact simulator amplitudes."""
        if prim.consumes is Consumes.AMPLITUDES:
            return True
        return self._resolve_shots(prim, shots_override) is Shots.EXACT

    def _validate_primitive(self, prim: Runnable, shots_override=None) -> None:
        """Capability validation shared by every concrete ``build()``.

        Runs right after ``prim.build()`` — targets are only final after
        ``infer_target()`` — and before compilation, so rejection costs
        nothing.  The C++ ``run()``-time guards (``any_needs_trajectory`` /
        ``noise_active``) stay as a backstop.
        """
        if prim.consumes not in self.supported_consumes:
            supported = ", ".join(sorted(c.name for c in self.supported_consumes))
            raise CapabilityError(
                f"{type(prim).__name__} consumes {prim.consumes.name}, outside "
                f"{type(self).__name__}.supported_consumes {{{supported}}}."
            )
        if prim.supported_targets and prim.target not in prim.supported_targets:
            supported = ", ".join(sorted(t.name for t in prim.supported_targets))
            raise CapabilityError(
                f"{type(prim).__name__} built with target {prim.target.name}, "
                f"outside its supported_targets {{{supported}}}."
            )
        if getattr(prim, "requires_noiseless", False) and (
            self._noise_model_active() or not self.provides_amplitudes
        ):
            raise CapabilityError(
                f"{type(prim).__name__} requires a noiseless engine: its estimator "
                "applies an ideal-measurement inverse channel, so a noisy campaign "
                f"would be silently biased.  {self._no_amplitudes_remedy()}  "
                "(A calibrated inverse for noisy shadows is future work — RobustShadow.)"
            )
        if (
            prim.consumes is Consumes.COUNTS
            and self._resolve_shots(prim, shots_override) is Shots.EXACT
            and not prim.supports_exact
        ):
            raise CapabilityError(
                f"{type(prim).__name__} declares supports_exact=False (no "
                "exact readout); run it with a finite n_shots."
            )
        if self._needs_amplitudes(prim, shots_override) and not self.provides_amplitudes:
            raise CapabilityError(
                f"{type(prim).__name__} requires exact amplitudes "
                "(consumes=AMPLITUDES or n_shots=qarp.EXACT).  "
                f"{self._no_amplitudes_remedy()}  Or use a sampling primitive "
                "with finite shots."
            )
        if prim.initial_state is not None and not getattr(prim, "accepts_initial_state", False):
            raise CapabilityError(
                f"{type(prim).__name__} does not accept initial_state: its "
                "estimator assumes auxiliary qubits start in |0…0⟩, so a "
                "full-register seed would silently corrupt the result.  "
                "Seed the register via Sampler or StateVector instead."
            )
        if prim.initial_state is not None and not self.supports_initial_state:
            raise CapabilityError(
                f"{type(prim).__name__} carries initial_state, but "
                f"{type(self).__name__} cannot seed its register: it does not "
                "set supports_initial_state.  Use an engine that does, or encode "
                "the state as gates (SynthesizedStateBlock)."
            )
        if getattr(prim, "measured_cbits", None) is not None and not self.supports_cbit_readout:
            raise CapabilityError(
                f"{type(prim).__name__} reads the classical register "
                f"(measured_cbits), but {type(self).__name__} does not record it: "
                "it does not set supports_cbit_readout.  Use an engine that does, "
                "or read qubits with measured_qubits instead."
            )

    def _noise_model_active(self) -> bool:
        # A present noise model without an ``enabled`` flag counts as active.
        nm = getattr(self, "noise_model", None)
        return nm is not None and getattr(nm, "enabled", True)

    def _no_amplitudes_remedy(self) -> str:
        """Why this engine serves no exact amplitudes, naming
        ``engine.noise_model`` only when it has an active one to disable."""
        if self._noise_model_active():
            return (
                "Amplitudes are undefined under noise (each shot is one trajectory "
                "of a mixed state): disable the noise model "
                "(engine.noise_model.enabled = False)."
            )
        return (
            f"{type(self).__name__} cannot provide exact amplitudes (provides_amplitudes is False)."
        )

    def _validate_flat_commands(
        self, prim: Runnable, flat_commands: list, shots_override=None
    ) -> None:
        """Reject amplitude consumption over non-deterministic evolution.

        A true mid-circuit operation (Reset, conditioned gate,
        measure-then-reuse) makes the final state a mixture over measurement
        records — no single statevector represents it.  Terminal measure-all
        layers pass (the EXACT path strips them before ``statevector()``).
        """
        if not self._needs_amplitudes(prim, shots_override):
            return
        cmd = _find_true_mcm(flat_commands)
        if cmd is not None:
            raise CapabilityError(
                f"{type(prim).__name__} requires exact amplitudes, but its "
                f"circuit contains a true mid-circuit operation ({cmd}); the "
                "evolution is non-deterministic and no single statevector "
                "exists.  Use a sampling primitive with finite shots."
            )

    @staticmethod
    def _warn_uninitialised_conditions(flat_commands: list) -> None:
        """Warn when a classical condition provably cannot fire.

        Reading a cbit no ``Measure`` wrote is *defined* — the register is
        zero-initialised, so the condition evaluates false and the guarded body
        is skipped — which is why the simulator accepts it (randomized property
        tests and deliberately-dead branches are legitimate).  At engine level
        the program is user-authored and complete, so it is almost always a
        composition mistake: ``CompositeBlock`` gives children disjoint cbit
        ranges, so a ``ConditionalBlock`` composed as a sibling of the
        measurement feeding it is offset past the write.
        """
        bad = list(qx.uninitialised_condition_cbits(flat_commands))
        if bad:
            warnings.warn(
                f"classical condition reads cbit(s) {bad} before any Measure "
                "writes them, so the guarded body can never run. If the "
                "measurement is in a sibling block, alias the cbits explicitly "
                "(e.g. conditional.target_cbits = [0]) — CompositeBlock gives "
                "children disjoint cbit ranges by default.",
                UserWarning,
                stacklevel=3,
            )
