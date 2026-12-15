"""A minimal third-party engine, written as an extension would write it.

It imports only public names and the §20 extension hooks, never a private
``qarp`` module: it is the contract's reference consumer for
``tests/test_engines/test_extension_contract.py`` and the base of the broken
engines in ``tests/test_testing/test_engine_checks.py``.
"""

import numpy as np

import qarpx as qx
from qarp import EXACT, ExactResult
from qarp.engines import Engine

_TERMINAL = (qx.GateType.Measure, qx.GateType.Barrier)


class MinimalEngine(Engine):
    """Counts-only engine over ``QarpSimulator``, with an EXACT path."""

    gradient_methods = frozenset({"default", "parameter-shift", "finite-diff", "spsa"})

    def __init__(self, seed=None, n_shots=10_000):
        super().__init__(seed=seed, n_shots=n_shots)
        self._sim = qx.QarpSimulator()

    def _compile_one(self, flat, block_n_qubits):
        return list(flat), block_n_qubits, None

    def _simulate(self, commands, n_qubits, n_shots, seed):
        if n_shots is not EXACT:
            return self._sim.run(commands, n_qubits, n_shots, seed)
        stripped = [c for c in commands if c.gate not in _TERMINAL]
        probs = np.abs(np.asarray(self._sim.statevector(stripped, n_qubits))) ** 2
        (keys,) = np.nonzero(probs > 1e-12)
        return ExactResult(n_qubits=n_qubits, keys=keys.astype(np.int64), probs=probs[keys])

    def _circuit_results(self, compiled, params, ordinal, n_shots):
        """One result per circuit, in ``compiled`` order."""
        results = []
        for k, c in enumerate(compiled):
            commands = (
                qx.substitute_all(c.commands, params) if params and c.parametric else c.commands
            )
            seed = self._circuit_seed(ordinal + k)
            results.append(self._simulate(commands, c.n_qubits, n_shots, seed))
        return results

    def _evaluate(self, prim, compiled, params, ordinal, n_shots):
        results = self._circuit_results(compiled, params, ordinal, n_shots)
        return prim.run(results), ordinal + (0 if n_shots is EXACT else len(compiled))

    def _dispatch_one(self, prim, compiled, ordinal, params):
        return self._evaluate(prim, compiled, params, ordinal, self._resolve_shots(prim))

    def _sweep(self, primitives, compiled_per_prim, param_sets, shots_override):
        # Ordinals run on across sets, so every circuit of the sweep has its own seed.
        rows, ordinal = [], 0
        for params in param_sets:
            row = []
            for prim, compiled in zip(primitives, compiled_per_prim, strict=True):
                shots = self._resolve_shots(prim, shots_override)
                result, ordinal = self._evaluate(prim, compiled, params, ordinal, shots)
                row.append(result)
            rows.append(row)
        return rows
