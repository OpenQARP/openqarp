"""A counts-only engine with nearest-neighbour Z crosstalk."""

from collections.abc import Mapping, Sequence
from typing import Optional, Union

import numpy as np

import qarpx as qx
from qarp import Consumes, PrimitiveResult, Shots
from qarp.engines import CompiledCircuit, Engine, Runnable

# Commands that are not unitary gates: they carry no crosstalk.
_NOT_GATES = frozenset(
    {
        qx.GateType.Barrier,
        qx.GateType.Measure,
        qx.GateType.Reset,
        qx.GateType.GPhase,
        qx.GateType.BranchBegin,
        qx.GateType.BranchElse,
        qx.GateType.BranchEnd,
    }
)


def crosstalk_table(
    commands: Sequence[qx.Command], n_qubits: int, p: float
) -> qx.PauliChannelTable:
    """A Z error with probability ``p`` on each spectator of every two-qubit gate.

    A spectator is a qubit at logical index ±1 from a gate qubit that the gate
    does not act on.  It gets one row even when it neighbours both gate qubits.
    """
    command, qubit = [], []
    for i, cmd in enumerate(commands):
        if cmd.gate in _NOT_GATES or len(cmd.qubits) != 2:
            continue
        touched = set(cmd.qubits)
        spectators = {q + d for q in touched for d in (-1, 1)} - touched
        for s in sorted(spectators):
            if 0 <= s < n_qubits:
                command.append(i)
                qubit.append(s)
    probs = np.zeros((len(command), 3))
    probs[:, 2] = p
    return qx.PauliChannelTable(
        command=np.array(command, dtype=np.int64),
        qubit=np.array(qubit, dtype=np.int64),
        probs=probs,
    )


def _set_seeds(seed: Optional[int], n_sets: int) -> list[Optional[int]]:
    """One seed per parameter set, spawned from the circuit seed.  Child ``i``
    does not depend on ``n_sets``, so ``run()`` draws what set 0 of
    ``batch_run`` draws.  ``seed + i`` would instead replay the per-shot
    streams of set ``i - 1`` shifted by one shot."""
    if seed is None:
        return [None] * n_sets
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_sets)]


class CrosstalkEngine(Engine):
    """Noiseless simulation plus a Z error with probability ``p`` on each
    neighbouring spectator qubit after every two-qubit gate.

    Adjacency is by logical index, not by device coupling.
    """

    supported_consumes = frozenset({Consumes.COUNTS})
    # The crosstalk does not depend on the circuit parameters, so parameter
    # shift is unbiased.
    gradient_methods = frozenset({"default", "parameter-shift", "finite-diff", "spsa"})

    def __init__(
        self,
        p: float,
        seed: Optional[int] = None,
        n_shots: Union[int, Shots] = 10_000,
    ) -> None:
        super().__init__(seed=seed, n_shots=n_shots)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must lie in [0, 1], got {p}")
        self.p = float(p)
        self._sim = qx.QarpSimulator()

    @property
    def provides_amplitudes(self) -> bool:
        return False

    def _compile_one(self, flat, block_n_qubits: int):
        # No optimisation: the noise attaches to compiled commands, and an
        # optimiser would cancel gates across the noise sites.
        return list(flat), block_n_qubits, None

    def _dispatch_one(
        self,
        prim: Runnable,
        compiled: Sequence[CompiledCircuit],
        ordinal: int,
        params: Mapping[str, float],
    ) -> tuple[PrimitiveResult, int]:
        (result,) = self._evaluate(prim, compiled, [params], self._resolve_shots(prim), ordinal)
        return result, ordinal + len(compiled)

    def _sweep(
        self,
        primitives: Sequence[Runnable],
        compiled_per_prim: Sequence[Sequence[CompiledCircuit]],
        param_sets: Sequence[Mapping[str, float]],
        shots_override,
    ) -> list[list[PrimitiveResult]]:
        per_prim = []
        ordinal = 0
        for prim, compiled in zip(primitives, compiled_per_prim, strict=True):
            n_shots = self._resolve_shots(prim, shots_override)
            per_prim.append(self._evaluate(prim, compiled, param_sets, n_shots, ordinal))
            ordinal += len(compiled)
        return [[results[i] for results in per_prim] for i in range(len(param_sets))]

    def _evaluate(
        self,
        prim: Runnable,
        compiled: Sequence[CompiledCircuit],
        param_sets: Sequence[Mapping[str, float]],
        n_shots,
        ordinal: int,
    ) -> list[PrimitiveResult]:
        """``prim``'s result at each parameter set, circuit ``k`` seeded from
        ``_circuit_seed(ordinal + k)``."""
        per_circuit = []
        for k, circuit in enumerate(compiled):
            # Substitution keeps command indices, so one table serves every set.
            table = crosstalk_table(circuit.commands, circuit.n_qubits, self.p)
            seeds = _set_seeds(self._circuit_seed(ordinal + k), len(param_sets))
            per_circuit.append(
                [
                    self._sim.run(
                        _bind(circuit, params),
                        circuit.n_qubits,
                        n_shots,
                        seed,
                        pauli_channels=table,
                    )
                    for params, seed in zip(param_sets, seeds, strict=True)
                ]
            )
        return [prim.run([runs[i] for runs in per_circuit]) for i in range(len(param_sets))]


def _bind(circuit: CompiledCircuit, params: Mapping[str, float]) -> list[qx.Command]:
    if params and circuit.parametric:
        return qx.substitute_all(circuit.commands, dict(params))
    return circuit.commands
