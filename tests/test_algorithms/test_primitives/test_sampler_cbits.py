"""``Sampler(measured_cbits=...)``: the distribution of the end-of-shot
classical register.  Every oracle is an analytic outcome of the circuit."""

import math

import numpy as np
import pytest
from sympy import Symbol

import qarp
import qarpx as qx
from qarp.algorithms import Sampler
from qarp.blocks import (
    CompositeBlock,
    ComputationalBasisStateBlock,
    ConditionalBlock,
    QPEBlock,
    SimpleBlock,
)
from qarp.devices import Device, get_nearest_neighbour_architecture
from qarp.engines import QarpEngine
from qarp.errors import CapabilityError


def _tvd_bound(n_outcomes: int, n_shots: int) -> float:
    """TVD a correct sampler exceeds with probability below 1e-6: the
    Cauchy-Schwarz bound on its mean plus McDiarmid's deviation term."""
    return 0.5 * math.sqrt((n_outcomes - 1) / n_shots) + math.sqrt(math.log(1e6) / (2 * n_shots))


def _tvd(dist, expected: dict) -> float:
    keys = set(dist) | set(expected)
    return 0.5 * sum(abs(dist.get(k, 0.0) - expected.get(k, 0.0)) for k in keys)


def _sample_with(cls, block, cbits, n_shots=200, seed=3):
    sampler = cls(ket=block, n_shots=n_shots, measured_cbits=cbits)
    engine = QarpEngine(seed=seed)
    engine.build([sampler])
    return engine.run()[0]


def _sample(block, cbits, n_shots=200, seed=3, engine=None):
    sampler = Sampler(ket=block, n_shots=n_shots, measured_cbits=cbits)
    engine = engine or QarpEngine(seed=seed)
    engine.build([sampler])
    return engine.run()[0]


def test_feedforward_register_reads_the_branch():
    """H, measure -> c0, if c0: X(1), measure q1 -> c1: the register is
    (0, 0) or (1, 1) with probability 1/2 each, never mixed."""
    prelude = SimpleBlock(2)
    prelude.h(0)
    prelude.measure(0, 0)
    body = SimpleBlock(2)
    body.x(1)
    body.build()
    cond = ConditionalBlock(cbits=[0], values=[True], then_body=body).build()
    cond.target_cbits = [0]
    readout = SimpleBlock(2)
    readout.measure(1, 0)
    readout.build()
    readout.target_cbits = [1]
    circuit = CompositeBlock([prelude, cond, readout]).build()

    n_shots = 2000
    dist = _sample(circuit, [0, 1], n_shots=n_shots)
    assert set(dist) <= {(0, 0), (1, 1)}
    assert _tvd(dist, {(0, 0): 0.5, (1, 1): 0.5}) <= _tvd_bound(4, n_shots)


def test_remeasured_qubit_keeps_both_outcomes():
    b = SimpleBlock(1)
    b.x(0)
    b.measure(0, 0)
    b.x(0)
    b.measure(0, 1)
    b.build()
    assert dict(_sample(b, [0, 1])) == {(1, 0): 1.0}


def test_reset_qubit_is_read_from_the_register():
    """X, measure -> c0, reset, measure -> c1: the register holds (1, 0) while
    the qubit itself ends in |0>."""
    b = SimpleBlock(1)
    b.x(0)
    b.measure(0, 0)
    b.reset(0)
    b.measure(0, 1)
    b.build()
    assert dict(_sample(b, [0, 1])) == {(1, 0): 1.0}

    qubits = Sampler(ket=b, n_shots=200)
    eng = QarpEngine(seed=3)
    eng.build([qubits])
    assert dict(eng.run()[0]) == {(0,): 1.0}


def _register_110():
    """c0 = 1, c1 = 1, c2 = 0, written by terminal measurements."""
    b = SimpleBlock(3)
    b.x(0)
    b.x(1)
    for q in range(3):
        b.measure(q, q)
    return b.build()


@pytest.mark.parametrize(
    "cbits, expected",
    [([0, 1, 2], (1, 1, 0)), ([2, 0], (0, 1)), ([1, 2], (1, 0)), ([2], (0,))],
)
def test_key_position_i_holds_cbit_i(cbits, expected):
    assert dict(_sample(_register_110(), cbits)) == {expected: 1.0}


def test_routed_device_leaves_the_register_unchanged():
    """A triangle of CXs on a line forces SWAPs; the register is read in cbit
    order, which routing never permutes."""
    b = SimpleBlock(4)
    b.x(0)
    b.cx(0, 1)
    b.cx(1, 2)
    b.cx(2, 0)
    b.cx(0, 3)
    b.x(3)
    for q in range(4):
        b.measure(q, 3 - q)
    b.build()
    # Qubits end in (0, 1, 1, 1); cbit 3 - q holds qubit q.
    sampler = Sampler(ket=b, n_shots=100, measured_cbits=[0, 1, 2, 3])
    arch = get_nearest_neighbour_architecture(4, 1)
    eng = QarpEngine(seed=3, device=Device(4, architecture=arch))
    eng.build([sampler])
    compiled = sampler.compiled[0]
    assert compiled.layout is not None
    assert sum(c.gate == qx.GateType.SWAP for c in compiled.commands) > 0
    assert dict(eng.run()[0]) == {(1, 1, 1, 0): 1.0}


def test_batch_run_reads_the_register_per_point():
    """Ry(theta), measure -> c0: P(1) = sin^2(theta/2) at every point."""
    theta = Symbol("theta")
    b = SimpleBlock(1)
    b.ry(0, theta)
    b.measure(0, 0)
    sampler = Sampler(ket=b, measured_cbits=[0])
    eng = QarpEngine(seed=5)
    eng.build([sampler])
    n_shots = 2000
    points = [0.6, 1.9, 2.7]
    results = eng.batch_run([sampler], [{"theta": t} for t in points], n_shots=n_shots)
    for t, (dist,) in zip(points, results, strict=True):
        p1 = math.sin(t / 2) ** 2
        assert _tvd(dist, {(0,): 1 - p1, (1,): p1}) <= _tvd_bound(2, n_shots)


def test_unbuilt_qpe_block_register_holds_the_phase():
    """QPEBlock lowered from its structure (controlled powers, never built):
    its ancilla readout writes cbits 0..2, holding the label 3 of phi = 3/8."""
    u = SimpleBlock(1, name="U")
    u.p(0, 2 * np.pi * 3 / 8)
    u.build()
    block = QPEBlock(ComputationalBasisStateBlock([1]), u, n_ancilla=3, n_state=1)
    sampler = Sampler(ket=block, n_shots=200, measured_cbits=[0, 1, 2])
    eng = QarpEngine(seed=3)
    eng.build([sampler])
    assert "controlled_powers" in eng.kernels(sampler)[0]
    assert not block.is_built
    assert dict(eng.run()[0]) == {(1, 1, 0): 1.0}


def test_both_readouts_rejected_at_construction():
    with pytest.raises(ValueError, match="not both"):
        Sampler(ket=_register_110(), measured_qubits=[0], measured_cbits=[0])


def test_both_readouts_assigned_later_rejected_at_build():
    sampler = Sampler(ket=_register_110(), n_shots=10)
    sampler.measured_qubits = [0]
    sampler.measured_cbits = [0]
    with pytest.raises(ValueError, match="not both"):
        QarpEngine(seed=0).build([sampler])


def test_cbit_readout_leaves_measured_qubits_unset():
    sampler = Sampler(ket=_register_110(), n_shots=10, measured_cbits=[0])
    QarpEngine(seed=0).build([sampler])
    assert sampler.measured_qubits is None


def test_cbit_readout_has_no_exact_mode():
    sampler = Sampler(ket=_register_110(), n_shots=qarp.EXACT, measured_cbits=[0])
    with pytest.raises(CapabilityError, match="no exact readout"):
        QarpEngine().build([sampler])


def test_clearing_measured_cbits_restores_exact_mode():
    sampler = Sampler(ket=_register_110(), n_shots=qarp.EXACT, measured_cbits=[0])
    sampler.measured_cbits = None
    eng = QarpEngine()
    eng.build([sampler])
    assert dict(eng.run()[0]) == {(1, 1, 0): 1.0}


def test_a_subclass_without_exact_mode_keeps_it_through_the_readout_field():
    class _NoExact(Sampler):
        supports_exact = False

    sampler = _NoExact(ket=_register_110(), n_shots=10, measured_cbits=[0])
    sampler.measured_cbits = None
    assert sampler.supports_exact is False


def test_a_subclass_declaring_exact_mode_as_a_property_constructs():
    class _NoExact(Sampler):
        @property  # type: ignore[misc]
        def supports_exact(self):
            return False

    sampler = _NoExact(ket=_register_110(), n_shots=qarp.EXACT)
    with pytest.raises(CapabilityError, match="no exact readout"):
        QarpEngine().build([sampler])


def test_exact_mode_set_before_construction_is_kept():
    class _NoExact(Sampler):
        def __init__(self, *args, **kwargs):
            self.supports_exact = False
            super().__init__(*args, **kwargs)

    sampler = _NoExact(ket=_register_110(), n_shots=qarp.EXACT)
    with pytest.raises(CapabilityError, match="no exact readout"):
        QarpEngine().build([sampler])


def test_exact_mode_set_while_reading_cbits_is_kept_when_they_are_cleared():
    sampler = Sampler(ket=_register_110(), n_shots=qarp.EXACT, measured_cbits=[0])
    sampler.supports_exact = False
    sampler.measured_cbits = None
    with pytest.raises(CapabilityError, match="no exact readout"):
        QarpEngine().build([sampler])


def test_reading_cbits_has_no_exact_mode_whatever_is_set():
    sampler = Sampler(ket=_register_110(), n_shots=qarp.EXACT, measured_cbits=[0])
    sampler.supports_exact = True
    assert sampler.supports_exact is False
    with pytest.raises(CapabilityError, match="no exact readout"):
        QarpEngine().build([sampler])


def test_a_subclass_property_does_not_block_the_cbit_readout():
    class _OwnExact(Sampler):
        @property  # type: ignore[misc]
        def supports_exact(self):
            return True

    assert dict(_sample_with(_OwnExact, _register_110(), [0])) == {(1,): 1.0}


def test_unrecorded_cbit_rejected():
    with pytest.raises(ValueError, match=r"cbit\(s\) \[3\] are not recorded"):
        _sample(_register_110(), [0, 3])


def test_empty_cbit_list_rejected():
    with pytest.raises(ValueError, match="at least one cbit"):
        Sampler(ket=_register_110(), measured_cbits=[])


@pytest.mark.parametrize(
    "cbits, error",
    [
        ([True], TypeError),
        ({0, 1}, TypeError),
        ({0: 1}, TypeError),
        ([0.0], TypeError),
        ([-1], ValueError),
    ],
)
def test_malformed_cbits_rejected_on_assignment(cbits, error):
    with pytest.raises(error):
        Sampler(ket=_register_110(), measured_cbits=cbits)


def test_cbits_assigned_after_build_without_rebuild_rejected_at_run():
    sampler = Sampler(ket=_register_110(), n_shots=10)
    eng = QarpEngine(seed=0)
    eng.build([sampler])
    sampler.measured_cbits = [0]
    with pytest.raises(ValueError, match="set it to None"):
        eng.run()
