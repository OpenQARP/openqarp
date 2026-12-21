"""§12.2 oracle tests for QASM3Absorber: foreign OpenQASM 3 → qarp.

The oracle is a file qarp did not write.  A circuit with several named
registers is built in qiskit, dumped by ``qiskit.qasm3.dumps``, absorbed, and
compared with qiskit's own reading of it: the unitary against ``Operator``,
each measurement against the flat qubit and bit indices qiskit assigns.
Neither endpoint is qarp's emitter (§18).
"""

import numpy as np
import pytest

import qarpx as qx

pytest.importorskip("qiskit")

import qiskit.qasm3
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Operator


def _unitary(commands, n_qubits):
    native = qx.Transpiler(qx.native_gateset()).transpile(commands)
    return np.array(qx.QarpSimulator().unitary_matrix(native, n_qubits))


def _three_registers():
    a, b, anc = QuantumRegister(2, "a"), QuantumRegister(1, "b"), QuantumRegister(2, "anc")
    qc = QuantumCircuit(a, b, anc)
    qc.h(a[0])
    qc.cx(a[0], anc[1])
    qc.ry(0.7, b[0])
    qc.cz(b[0], a[1])
    qc.swap(a[1], anc[0])
    qc.rz(-0.4, anc[1])
    return qc


def _registers_crossed():
    left, right = QuantumRegister(2, "left"), QuantumRegister(2, "right")
    qc = QuantumCircuit(left, right)
    qc.x(right[1])
    qc.cx(right[1], left[0])
    qc.t(left[0])
    qc.cx(left[1], right[0])
    qc.h(left[1])
    return qc


UNITARY_CASES = {"three-registers": _three_registers, "registers-crossed": _registers_crossed}


@pytest.mark.parametrize("case", sorted(UNITARY_CASES))
def test_foreign_registers_absorb_to_qiskits_unitary(case):
    circuit = UNITARY_CASES[case]()
    commands, n_qubits, _, _ = qx.QASM3Absorber().absorb(qiskit.qasm3.dumps(circuit))
    assert n_qubits == circuit.num_qubits
    err = float(np.abs(_unitary(commands, n_qubits) - Operator(circuit).data).max())
    assert err < 1e-12, f"absorbed circuit differs from qiskit's own reading, max|Δ|={err:.3e}"


def _measure_all():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


def _two_bit_registers():
    q, m1, m2 = QuantumRegister(2, "q"), ClassicalRegister(1, "m1"), ClassicalRegister(2, "m2")
    qc = QuantumCircuit(q, m1, m2)
    qc.measure(q[0], m2[1])
    qc.measure(q[1], m1[0])
    return qc


MEASURE_CASES = {"measure-all": _measure_all, "two-bit-registers": _two_bit_registers}


@pytest.mark.parametrize("case", sorted(MEASURE_CASES))
def test_foreign_measurements_keep_qiskits_wiring(case):
    circuit = MEASURE_CASES[case]()
    commands, n_qubits, n_cbits, _ = qx.QASM3Absorber().absorb(qiskit.qasm3.dumps(circuit))
    assert (n_qubits, n_cbits) == (circuit.num_qubits, circuit.num_clbits)
    want = [
        (
            [circuit.find_bit(q).index for q in inst.qubits],
            [circuit.find_bit(c).index for c in inst.clbits],
        )
        for inst in circuit.data
        if inst.operation.name == "measure"
    ]
    got = [(list(c.qubits), list(c.cbits)) for c in commands if c.gate == qx.GateType.Measure]
    assert got == want
