"""``PrimitiveAlgorithm`` ABC.

Subclasses derive their circuits in ``circuits()`` — block trees over the
inputs as given, nothing built — and post-process the engine's per-circuit
results in ``run(results)``: ``qx.SamplingResult`` entries, or ``ExactResult``
entries under ``n_shots=qarp.EXACT``.  ``Consumes.AMPLITUDES`` primitives are
evaluated through ``run_from_amplitudes`` instead (the engine never samples
for them).
"""

from abc import ABC, abstractmethod
from typing import Any, Optional, Union

import numpy as np

from ..._sampling_distribution import PrimitiveResult
from ..._types import Consumes, Shots
from .target import Target


class PrimitiveAlgorithm(ABC):
    """Pure Python base class for qarpx-backed primitive algorithms.

    Uses the C++ kernel (qarpx) for compilation and simulation.
    All algorithm logic — circuit construction and result post-processing —
    lives in Python, keeping the boundary simple.

    Subclasses must implement:

    - ``circuits()`` — the circuits to run, as block trees over the inputs
      as given; the engine plans a declared structure before building (§14)
      and builds only what planning refuses
    - ``run(results)`` — post-process the engine's per-circuit results
      (qx.SamplingResult, or ExactResult under n_shots=qarp.EXACT) → scalar

    Attributes:
        sub_blocks:         Set by build() from circuits(); block trees, built
                            by the engine where planning refuses.
        compiled:           Set by Engine.build(); one ``CompiledCircuit``
                            per circuit.
        compiled_circuits:  Each circuit's command list, read from
                            ``compiled``; empty for one lowered from a
                            declaration.
        _n_qubits_list:     Each circuit's simulator width, read from
                            ``compiled``.

    Class capability metadata (override on the subclass; class-level so it
    survives the ``deepcopy``-then-mutate pattern QSE/MonteCarlo/QMEGS use):

    - ``supported_targets``: The ``Target`` values this primitive can estimate.
    - ``consumes``: ``Consumes.COUNTS`` — estimator reads sampled measurement
      statistics (the default); ``Consumes.AMPLITUDES`` — estimator
      contracts simulator statevectors directly, and engines dispatch
      to ``run_from_amplitudes(compiled_circuits)`` instead of sampling.
    - ``supports_exact``: ``True`` iff the protocol has an exact readout
      (``n_shots=qarp.EXACT``).  Consulted only for COUNTS consumers (an
      AMPLITUDES primitive is always exact); ``False`` for inherently
      stochastic protocols (CuttingPrimitive) and for a ``Sampler`` reading
      the classical register.
    - ``supports_backprop_gradient``: ``True`` iff the primitive is eligible for
      the engine's adjoint backprop gradient path (``Engine.run_gradient``).
      Default ``False`` — sampling primitives use the parameter-shift
      fallback instead.
    - ``gradient_kind``: what a shift rule may assume about ``run()`` as a
      function of each compiled circuit's state, *separately*:
      ``"expectation"`` (bilinear — every sampled estimator), ``"amplitude"``
      (linear or antilinear in one circuit's amplitudes), ``"squared_overlap"``
      (``run()`` returns ⟨bra|ket⟩, the gradient is of |·|²), or ``"none"``
      (non-linear, e.g. a median-of-means or a ratio: parameter shift refuses,
      finite differences still apply).  Default ``"none"`` — a new primitive
      loses speed, never correctness, until it declares its class.
    - ``requires_noiseless``: ``True`` iff the estimator's post-processing is only
      valid under ideal (noiseless) measurement.  Enforced in
      ``Engine._validate_primitive``: a primitive with this flag is rejected on an
      engine whose noise model is active.  Default ``False`` (noise is fine).
      ``PauliShadow`` sets it — the shadow inverse channel assumes ideal readout, so
      a noisy campaign fed through it is silently biased.
    - ``returns_probability``: ``True`` iff an ``OVERLAP`` estimator's ``run()``
      already returns ``|⟨bra|ket⟩|²`` rather than the amplitude ``⟨bra|ket⟩``.
      Consumers that need the squared overlap (VQD/ADAPT-VQD deflation) must not
      square such a value again.  Default ``False`` (amplitude-returning).
    """

    supported_targets: frozenset[Target] = frozenset()
    consumes: Consumes = Consumes.COUNTS
    supports_exact: bool = True
    supports_backprop_gradient: bool = False
    gradient_kind: str = "none"
    requires_noiseless: bool = False
    returns_probability: bool = False
    # Ket-seeding amplitudes — class-level None so engines can read the field
    # on every primitive.  ``accepts_initial_state`` is the enforcement point
    # (checked in ``Engine._validate_primitive``): estimator primitives with
    # auxiliary qubits assume the ancilla starts |0…0⟩, so a full-register
    # seed would silently corrupt them.
    initial_state: Any = None
    accepts_initial_state: bool = False
    # Classical-register readout — class-level None so engines can read the
    # field on every primitive; rejected in ``Engine._validate_primitive``
    # unless the engine sets ``supports_cbit_readout``.
    measured_cbits: Optional[list[int]] = None

    def __init__(
        self,
        ket: Any = None,
        bra: Any = None,
        operator: Any = None,
        n_shots: Optional[Union[int, Shots]] = None,
        target: Target = Target.SAMPLING,
    ):
        # ket / bra / operator are interpreted per-subclass: most hold a single
        # Block, but some hold a list of Blocks (Termwise*) or an openfermion
        # QubitOperator (StateVector, PauliAveraging, CuttingPrimitive).  They
        # are typed ``Any`` so each subclass can store and narrow them freely.
        self.ket = ket
        self.bra = bra
        self.operator = operator
        self.n_shots = n_shots
        self.target = target
        self.sub_blocks: list = []
        self.compiled: list = []
        self.built_empty = False

    def initial_state_at(self, n_qubits: int) -> Optional[np.ndarray]:
        """``initial_state`` as complex128 amplitudes over ``n_qubits``, or None.

        A seed of the ket's own width, on a wider register (a device, or an
        operator wider than the ket), starts the extra, higher qubits in |0⟩.
        Any other length reaches the simulator unchanged, which rejects it.
        """
        if self.initial_state is None:
            return None
        psi = np.ascontiguousarray(self.initial_state, dtype=np.complex128)
        dim = 1 << n_qubits
        width = getattr(self.ket, "n_qubits", None)
        if psi.ndim != 1 or psi.size >= dim or not isinstance(width, int) or psi.size != 1 << width:
            return psi
        padded = np.zeros(dim, dtype=np.complex128)
        padded[: psi.size] = psi
        return padded

    @property
    def bra(self) -> Any:
        return self._bra

    @bra.setter
    def bra(self, value: Any) -> None:
        # ``None`` restores the live ``bra ≔ ket`` default; any other
        # assignment takes ownership and pins the value across re-inference.
        self._bra = value
        self._bra_is_default = value is None

    def infer_target(self) -> Target:
        """Detect which quantity to compute from the ``{ket, bra, operator}`` inputs.

        Single source of truth for input-driven target detection, shared by the
        primitives that vary their operation with their inputs (``HadamardTest``,
        ``StateVector``).  Sets *and* returns ``self.target``, and defaults
        ``bra`` to ``ket`` for the expectation-value case.  Fixed-purpose
        primitives (``Sampler``, ``SWAPTest``, ``MirrorTest``, …) pass an explicit
        ``target`` to ``__init__`` and never call this.

        Rules:
          * ``ket`` only                     → ``SAMPLING``
          * ``ket`` + ``operator``           → ``EXPECTATION_VALUE`` (``bra`` ≔ ``ket``)
          * ``bra`` ≠ ``ket`` + ``operator`` → ``TRANSITION_AMPLITUDE``
          * ``bra`` ≠ ``ket``, no operator   → ``OVERLAP``

        The ``bra ≔ ket`` default is *live*: while ``bra`` has never been
        explicitly assigned, every call re-derives it from the current
        ``{ket, operator}``, so rebinding only ``ket`` (e.g. on a deepcopy)
        keeps an EXPECTATION_VALUE primitive an expectation value.  Any
        explicit assignment takes ownership; ``bra = None`` hands it back.

        Raises:
            RuntimeError: if ``ket`` is missing, or ``bra`` was explicitly set
                to the same object as ``ket`` with no operator (a degenerate
                ⟨ψ|ψ⟩ request).
        """
        if self.ket is None:
            raise RuntimeError("ket must be provided to infer a target.")
        # Re-derive the defaulted bra from the current inputs on every call —
        # writing ``_bra`` directly so materialization never claims ownership.
        if self._bra_is_default:
            self._bra = self.ket if self.operator is not None else None

        if self.bra is None:  # no bra, no operator
            self.target = Target.SAMPLING
        elif self.bra is self.ket:
            if self.operator is None:
                raise RuntimeError("If bra and ket are the same, operator must be provided.")
            self.target = Target.EXPECTATION_VALUE
        elif self.operator is not None:
            self.target = Target.TRANSITION_AMPLITUDE
        else:
            self.target = Target.OVERLAP
        return self.target

    @abstractmethod
    def circuits(self) -> list:
        """The circuits this primitive runs, as block trees over its inputs
        as given.  Nothing is built here: a block handed in unbuilt stays
        unbuilt until the engine, which plans a declared structure first
        (§14 *Structured execution*) and builds only what planning refuses.
        """

    def build(self) -> "PrimitiveAlgorithm":
        """Derive the circuits into ``sub_blocks`` without building a block.

        Returns ``self`` so callers can chain ``primitive.build()``.
        """
        self.sub_blocks = list(self.circuits())
        return self

    @property
    def compiled_circuits(self) -> list[list]:
        return [c.commands for c in self.compiled]

    @property
    def _n_qubits_list(self) -> list[int]:
        return [c.n_qubits for c in self.compiled]

    @abstractmethod
    def run(self, results: list) -> PrimitiveResult:
        """Post-process the engine's sampling output into a result.

        Contract: a pure function of ``results`` — no simulator or engine
        access.  Keeps every estimator unit-testable with synthetic results
        (anything exposing ``counts`` / ``n_shots`` / ``n_qubits``).

        Args:
            results: One ``qx.SamplingResult`` per entry in ``self.sub_blocks``,
                as produced by the engine's sampler.

        Returns:
            A scalar (`float` / `complex`) for expectation/overlap-style
            primitives, or a :class:`~qarp.SamplingDistribution` for
            :class:`Sampler`.
        """

    def run_from_amplitudes(self, compiled_circuits: list, simulator=None) -> Union[float, complex]:
        """Evaluate the target directly from simulator amplitudes.

        Only called by engines when ``self.consumes`` is
        ``Consumes.AMPLITUDES``.  Default raises — sampling primitives don't
        override this.

        Args:
            compiled_circuits: One command stream per ``sub_blocks`` entry,
                already parameter-substituted.
            simulator: Optional statevector backend (anything implementing
                ``statevector(commands, n_qubits)``).  Engines pass their own
                simulator so amplitude primitives run on the same backend —
                e.g. :class:`CudaqEngine` passes its GPU ``qx.CudaqSimulator``.
                Defaults to a CPU ``qx.QarpSimulator`` when None.
        """
        raise NotImplementedError(
            f"{type(self).__name__}.run_from_amplitudes is not implemented; "
            "this primitive consumes counts, not amplitudes.  The engine "
            "should be dispatching to .run(results) instead."
        )
