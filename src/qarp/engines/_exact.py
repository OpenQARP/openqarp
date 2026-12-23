"""The exact Born distribution of a circuit with terminal measurements."""

from typing import Optional, Protocol, Sequence

import numpy as np

import qarpx as qx

from .._types import ExactResult
from ..errors import CapabilityError
from ._engine import _exact_result, _find_true_mcm


class StatevectorSimulator(Protocol):
    """What ``exact_result`` needs from a simulator."""

    def statevector(self, commands: Sequence[qx.Command], n_qubits: int) -> np.ndarray: ...


def exact_result(
    commands: Sequence[qx.Command],
    n_qubits: int,
    *,
    simulator: Optional[StatevectorSimulator] = None,
    initial_state: Optional[np.ndarray] = None,
) -> ExactResult:
    """The exact distribution a measure-all of ``commands`` samples.

    Terminal ``Measure`` and ``Barrier`` commands are stripped first, since
    ``QarpSimulator.statevector`` rejects a recorded measurement; by deferred
    measurement the distribution is that of the unitary prefix.  Outcomes are
    LSB integers over all ``n_qubits``.  Each probability below 1e-12 is pruned,
    so the total falls short of 1 by at most ``2**n_qubits * 1e-12``.

    Args:
        commands: The circuit, with every parameter bound.
        n_qubits: The register width.
        simulator: Any object with ``statevector(commands, n_qubits)``; a fresh
            ``qx.QarpSimulator()`` when omitted.
        initial_state: Starting amplitudes, LSB, of length ``2**n_qubits``;
            the simulator must accept ``initial_state=`` (``qx.QarpSimulator``
            does, and checks its length and norm).

    Raises:
        ValueError: when a command acts on a qubit at or above ``n_qubits``.
        CapabilityError: on a true mid-circuit operation — a ``Reset``, a
            branch, a classically conditioned gate, or work on a qubit after
            its recorded ``Measure``.
    """
    commands = list(commands)
    widest = max((q for c in commands for q in c.qubits), default=-1)
    if widest >= n_qubits:
        raise ValueError(
            f"exact_result: a command acts on qubit {widest}, outside n_qubits={n_qubits}"
        )
    offending = _find_true_mcm(commands)
    if offending is not None:
        raise CapabilityError(
            "exact_result needs measurements that are all terminal; mid-circuit "
            "measurement / Reset / classical control has no single Born "
            f"distribution.  Offending command: {offending}"
        )
    sim = qx.QarpSimulator() if simulator is None else simulator
    return _exact_result(sim, commands, n_qubits, initial_state=initial_state)
