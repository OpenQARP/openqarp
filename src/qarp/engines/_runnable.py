"""``Runnable`` — the structural contract between engines and what they execute.

Engines depend on this protocol only, never on ``qarp.algorithms`` (the
primitive base class there satisfies it structurally, PEP 544 — no
registration, no import in either direction).  Dependency rule, lint-enforced by
``tests/test_engines/test_layering.py``: ``composite → primitives →
engines-see-only-Runnable``.
"""

from typing import TYPE_CHECKING, Any, Optional, Protocol, Union

from .._types import Consumes, Shots, Target

if TYPE_CHECKING:
    from ._engine import CompiledCircuit


class Runnable(Protocol):
    """Members engines actually touch on an executable item, grouped by what
    they describe: the quantity, the circuits, the estimator.  A new member
    joins one group.

    ``Target`` and ``Consumes`` are importable: they live in ``qarp._types``,
    below both layers, and engines compare them by identity.  ``operator``
    stays ``Any``: ``QubitOperator`` lives above this layer, so engines
    duck-type it — importing it here would recreate the engines⇄algorithms
    cycle this protocol removes.
    """

    # The quantity.
    target: Target
    operator: Any
    supported_targets: frozenset
    # The circuits.
    sub_blocks: list
    # One per sub-block, written by the engine's build() alone.
    compiled: "list[CompiledCircuit]"
    # The last build() compiled no circuit (a constant operator): built, so an
    # empty ``compiled`` is not a missing build.  Written by build() alone.
    built_empty: bool
    # None, or LSB-indexed ket-seeding amplitudes (ndarray — typed Any for the
    # same layering reason as operator).
    initial_state: Any
    # None, or the cbits whose end-of-shot values the result reads instead of
    # qubits; needs an engine that records the classical register.
    measured_cbits: Optional[list[int]]
    n_shots: Optional[Union[int, Shots]]
    # The estimator.
    consumes: Consumes
    supports_exact: bool
    supports_backprop_gradient: bool
    # Linearity class of run() per compiled circuit — see _gradients.GRADIENT_KINDS.
    gradient_kind: str

    def build(self) -> "Runnable": ...

    def run(self, results: list) -> Any: ...

    def run_from_amplitudes(self, compiled_circuits: list, simulator=None) -> Any: ...

    # ``initial_state`` over a register of ``n_qubits``, the extra qubits in |0⟩.
    def initial_state_at(self, n_qubits: int) -> Any: ...
