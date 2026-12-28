"""A register too large to hold raises, and leaves Python running.

Oracle: an n-qubit statevector takes 16 * 2**n bytes, a unitary 16 * 4**n,
and no array may be larger than ``sys.maxsize`` bytes.
"""

import sys

import pytest

import qarpx as qx
from qarp.algorithms import Sampler, StateVector
from qarp.blocks import SimpleBlock
from qarp.engines import QarpEngine
from qarp.operators import QubitOperator

WIDEST_STATE = max(n for n in range(64) if 16 * 2**n <= sys.maxsize)
WIDEST_UNITARY = max(n for n in range(64) if 16 * 4**n <= sys.maxsize)

IDENTITY: list[tuple[list[tuple[int, str]], complex]] = [([], 1.0)]

STATE_CALLS = {
    "statevector": lambda sim, n: sim.statevector([], n),
    "run": lambda sim, n: sim.run([], n, 5, 1),
    "batch_run": lambda sim, n: sim.batch_run([], n, 5, [{}]),
    "program_statevector": lambda sim, n: sim.program_statevector(qx.Program(), n),
    "program_run": lambda sim, n: sim.program_run(qx.Program(), n, 5, 1),
    "expectation": lambda sim, n: sim.expectation([], n, IDENTITY),
    "batch_expectation": lambda sim, n: sim.batch_expectation([], n, IDENTITY, [{}]),
    "run_gradient": lambda sim, n: sim.run_gradient([], n, IDENTITY, {}, []),
    "run_gradient_phi": lambda sim, n: sim.run_gradient_phi([], n, [1.0], {}, []),
}

# At the widest size the request is valid and fails for lack of memory: 2**62
# bytes on a 64-bit machine, which are never touched.  A 32-bit build can
# hold its widest state.
only_64_bit = pytest.mark.skipif(sys.maxsize < 2**32, reason="the widest state fits in memory")


@pytest.mark.parametrize("n_qubits", [-1, WIDEST_STATE + 1, 63, 64, 70])
@pytest.mark.parametrize("call", STATE_CALLS)
def test_state_wider_than_an_array_is_rejected(call, n_qubits):
    with pytest.raises(
        ValueError, match=rf"n_qubits must be in \[0, {WIDEST_STATE}\], got {n_qubits}"
    ):
        STATE_CALLS[call](qx.QarpSimulator(), n_qubits)


@pytest.mark.parametrize("n_qubits", [-1, WIDEST_UNITARY + 1, 32, 63, 64])
def test_unitary_wider_than_an_array_is_rejected(n_qubits):
    with pytest.raises(
        ValueError, match=rf"n_qubits must be in \[0, {WIDEST_UNITARY}\], got {n_qubits}"
    ):
        qx.QarpSimulator().unitary_matrix([], n_qubits)


@only_64_bit
@pytest.mark.parametrize("call", STATE_CALLS)
def test_state_without_memory_raises(call):
    with pytest.raises(MemoryError):
        STATE_CALLS[call](qx.QarpSimulator(), WIDEST_STATE)


@only_64_bit
def test_unitary_without_memory_raises():
    with pytest.raises(MemoryError):
        qx.QarpSimulator().unitary_matrix([], WIDEST_UNITARY)


@pytest.mark.parametrize("primitive", ["StateVector", "Sampler"])
def test_engine_rejects_a_register_wider_than_an_array(primitive):
    block = SimpleBlock(WIDEST_STATE + 1)
    block.h(0)
    if primitive == "StateVector":
        prim = StateVector(ket=block, operator=QubitOperator("X0"))
    else:
        prim = Sampler(ket=block, n_shots=5)
    engine = QarpEngine()
    engine.build([prim])
    with pytest.raises(ValueError, match="n_qubits must be in"):
        engine.run()
