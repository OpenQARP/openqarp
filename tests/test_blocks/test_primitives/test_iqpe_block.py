"""Iterative-QPE blocks.  Oracles: hand-tabulated inverse-QFT angles and the
round unitary composed in numpy from the matrices of its inputs (§1: qubit 0,
the ancilla, is the innermost Kronecker factor)."""

from itertools import product
from math import pi

import numpy as np
import pytest
from sympy import Symbol

import qarp
import qarpx as qx
from qarp import SamplingDistribution
from qarp.algorithms import Sampler
from qarp.blocks import ComputationalBasisStateBlock, IQPEBlock, IQPERoundBlock, SimpleBlock
from qarp.blocks._primitives.iqpe_block import iqpe_correction
from qarp.engines import QarpEngine
from qarp.errors import CapabilityError

_H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
_P0 = np.diag([1.0, 0.0])
_P1 = np.diag([0.0, 1.0])


def _phase_gate(angle: float) -> np.ndarray:
    return np.diag([1.0, np.exp(1j * angle)])


def _ry(angle: float) -> np.ndarray:
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array([[c, -s], [s, c]])


def _phase_u(phi: float) -> SimpleBlock:
    u = SimpleBlock(1, name="U")
    u.p(0, 2 * pi * phi)
    return u.build()


# Rounds of m = 4, LSB-first bits already read -> correction, from the
# inverse-QFT controlled phases -pi/2**(r-s) of every set earlier bit s.
_TABLE = [
    ((), 0.0),
    ((0,), 0.0),
    ((1,), -pi / 2),
    ((0, 1), -pi / 2),
    ((1, 0), -pi / 4),
    ((1, 1), -3 * pi / 4),
    ((1, 0, 1), -pi / 8 - pi / 2),
    ((0, 1, 1), -pi / 4 - pi / 2),
    ((1, 1, 1), -7 * pi / 8),
]


@pytest.mark.parametrize("bits, expected", _TABLE)
def test_correction_matches_the_inverse_qft_angles(bits, expected):
    assert iqpe_correction(bits) == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("r", range(6))
def test_correction_is_the_per_bit_sum_for_every_bit_string(r):
    for bits in product((0, 1), repeat=r):
        per_bit = sum(-pi / 2 ** (r - s) for s, b in enumerate(bits) if b)
        assert iqpe_correction(bits) == pytest.approx(per_bit, abs=1e-14)


def test_correction_rejects_a_non_bit():
    with pytest.raises(ValueError, match="0 or 1"):
        iqpe_correction([1, 2])


def _round_unitary(u: np.ndarray, s: np.ndarray, power: int, correction: float) -> np.ndarray:
    eye_sys = np.eye(u.shape[0])
    c_u = np.kron(eye_sys, _P0) + np.kron(np.linalg.matrix_power(u, power), _P1)
    return (
        np.kron(eye_sys, _H)
        @ np.kron(eye_sys, _phase_gate(correction))
        @ c_u
        @ np.kron(eye_sys, _H)
        @ np.kron(s, np.eye(2))
    )


@pytest.mark.parametrize("power, correction", [(1, 0.0), (3, 0.37), (4, -3 * pi / 4)])
def test_round_unitary_is_the_textbook_composition(power, correction):
    phi = 0.29
    state = SimpleBlock(1, name="probe")
    state.ry(0, 0.7)
    block = IQPERoundBlock(state, _phase_u(phi), power, correction, measure=False).build()
    expected = _round_unitary(_phase_gate(2 * pi * phi), _ry(0.7), power, correction)
    np.testing.assert_allclose(np.asarray(block.unitary_matrix()), expected, atol=1e-12)


def test_round_unitary_on_a_two_qubit_unitary():
    u = SimpleBlock(2, name="U")
    u.h(0)
    u.cx(0, 1)
    u.ry(1, 0.37)
    u.t(1)
    u.gphase(0.45)
    u.build()
    u_matrix = np.asarray(u.unitary_matrix())
    state = ComputationalBasisStateBlock([1, 0])
    s_matrix = np.asarray(ComputationalBasisStateBlock([1, 0]).build().unitary_matrix())
    block = IQPERoundBlock(state, u, 2, -0.61, measure=False).build()
    expected = _round_unitary(u_matrix, s_matrix, 2, -0.61)
    np.testing.assert_allclose(np.asarray(block.unitary_matrix()), expected, atol=1e-12)


def test_readout_measures_the_ancilla_into_cbit_0():
    block = IQPERoundBlock(ComputationalBasisStateBlock([1]), _phase_u(0.25), 1).build()
    measures = [c for c in block.flatten() if c.gate.name == "Measure"]
    assert [(list(c.qubits), list(c.cbits)) for c in measures] == [([0], [0])]


def test_caller_blocks_are_not_built_or_moved():
    state = ComputationalBasisStateBlock([1])
    u = SimpleBlock(1, name="U")
    u.p(0, 0.3)
    before = (state.target_qubits, u.target_qubits)
    IQPERoundBlock(state, u, 2, 0.1).build()
    assert not state.is_built and not u.is_built
    assert (state.target_qubits, u.target_qubits) == before


@pytest.mark.parametrize("correction", [Symbol("w"), True])
def test_non_angle_correction_rejected(correction):
    with pytest.raises(TypeError, match="concrete angle"):
        IQPERoundBlock(ComputationalBasisStateBlock([1]), _phase_u(0.25), 1, correction)


@pytest.mark.parametrize("correction", [float("nan"), float("inf"), -float("inf")])
def test_round_rejects_a_non_finite_correction(correction):
    with pytest.raises(ValueError, match="finite"):
        IQPERoundBlock(ComputationalBasisStateBlock([1]), _phase_u(0.25), 1, correction)


@pytest.mark.parametrize("power, error", [(0, ValueError), (-2, ValueError), (True, TypeError)])
def test_power_must_be_a_positive_integer(power, error):
    with pytest.raises(error, match="power"):
        IQPERoundBlock(ComputationalBasisStateBlock([1]), _phase_u(0.25), power)


def test_width_mismatch_rejected():
    with pytest.raises(ValueError, match="same register"):
        IQPERoundBlock(ComputationalBasisStateBlock([1, 0]), _phase_u(0.25), 1)


# ── IQPEBlock: the dynamic circuit ───────────────────────────────────────


def _trace(block):
    """(gate name, qubits, cbits, condition cbits, angle) of each command."""
    out = []
    for c in block.flatten():
        angle = c.params[0].value() if c.params else None
        out.append((c.gate.name, list(c.qubits), list(c.cbits), list(c.condition_bits), angle))
    return out


@pytest.mark.parametrize("m", [1, 2, 4])
def test_dynamic_circuit_layout(m):
    """Round r measures into cbit r; m-1 resets; one conditional P(-π/2^(r-s))
    per earlier cbit s; 2^m - 1 controlled-U applications."""
    block = IQPEBlock(ComputationalBasisStateBlock([1]), _phase_u(0.3), m).build()
    assert block.n_cbits == m
    trace = _trace(block)
    measures = [t for t in trace if t[0] == "Measure"]
    assert [(t[1], t[2]) for t in measures] == [([0], [r]) for r in range(m)]
    assert sum(t[0] == "Reset" for t in trace) == m - 1
    assert trace[-1][0] == "Measure"
    assert sum(t[0] == "CP" for t in trace) == 2**m - 1

    conditional = []
    r = 0
    for i, t in enumerate(trace):
        if t[0] == "Measure":
            r += 1
        if t[0] == "BranchBegin":
            (s,) = t[3]
            gate = trace[i + 1]
            assert gate[0] == "P" and gate[1] == [0]
            conditional.append((r, s, gate[4]))
    expected = [(r, s, -pi / 2 ** (r - s)) for r in range(m) for s in range(r)]
    assert [(r, s) for r, s, _ in conditional] == [(r, s) for r, s, _ in expected]
    np.testing.assert_allclose([a for *_, a in conditional], [a for *_, a in expected], atol=1e-15)


@pytest.mark.parametrize("phi, bit", [(0.0, 0), (0.5, 1)])
def test_single_bit_circuit_reads_the_one_cbit(phi, bit):
    block = IQPEBlock(ComputationalBasisStateBlock([1]), _phase_u(phi), 1)
    sampler = Sampler(ket=block, n_shots=100, measured_cbits=[0])
    eng = QarpEngine(seed=2)
    eng.build([sampler])
    assert dict(eng.run()[0]) == {(bit,): 1.0}
    assert not any(t[0] in ("Reset", "BranchBegin") for t in _trace(block))


def test_dynamic_circuit_caller_blocks_are_not_built_or_moved():
    state = ComputationalBasisStateBlock([1])
    u = SimpleBlock(1, name="U")
    u.p(0, 0.3)
    before = (state.target_qubits, u.target_qubits)
    IQPEBlock(state, u, 3).build()
    assert not state.is_built and not u.is_built
    assert (state.target_qubits, u.target_qubits) == before


@pytest.mark.parametrize("n_bits, error", [(0, ValueError), (True, TypeError)])
def test_dynamic_circuit_n_bits_must_be_a_positive_integer(n_bits, error):
    with pytest.raises(error, match="n_bits"):
        IQPEBlock(ComputationalBasisStateBlock([1]), _phase_u(0.25), n_bits)


@pytest.mark.skipif(
    not (getattr(qx, "CudaqSimulator", None) and qx.CudaqSimulator.available()),
    reason="qarpx built without CUDA-Q support (QARP_WITH_CUDAQ=OFF)",
)
def test_dynamic_circuit_rejected_by_cudaq():
    from qarp.engines import CudaqEngine

    block = IQPEBlock(ComputationalBasisStateBlock([1]), _phase_u(0.25), 2)
    with pytest.raises(CapabilityError, match="mid-circuit"):
        CudaqEngine(target="qpp").build([Sampler(ket=block, n_shots=10)])


# ── large controlled powers ──────────────────────────────────────────────


def _round_p1(power: int, phi: float):
    block = IQPERoundBlock(ComputationalBasisStateBlock([1]), _phase_u(phi), power)
    sampler = Sampler(ket=block, n_shots=qarp.EXACT, measured_qubits=[0])
    eng = QarpEngine()
    eng.build([sampler])
    assert "controlled_powers" in eng.kernels(sampler)[0]
    dist = eng.run()[0]
    assert isinstance(dist, SamplingDistribution)
    return sum(dist.values()), dist.get((1,), 0.0)


@pytest.mark.parametrize("k", [40, 50, 60, 63])
def test_large_controlled_power_keeps_probabilities_normalised(k):
    total, _ = _round_p1(2**k, 0.3)
    assert total == pytest.approx(1.0, abs=1e-12)


def test_large_controlled_power_reads_the_analytic_probability():
    # 2**40 · (1/2 + 3·2**-43) = 3/8 mod 1, so P(1) = sin²(3π/8); squaring
    # leaves a phase error of order 2**40 · 1e-16.
    _, p1 = _round_p1(2**40, 0.5 + 3 * 2.0**-43)
    assert p1 == pytest.approx(np.sin(3 * pi / 8) ** 2, abs=1e-3)


def test_near_identity_unitary_is_not_snapped_under_a_large_power():
    """P(2π·3·2**-43) is within 1e-10 of the identity, but 2**40 applications
    turn its phase into 3π/4: the planner must not run it as a permutation."""
    _, p1 = _round_p1(2**40, 3 * 2.0**-43)
    assert p1 == pytest.approx(np.sin(3 * pi / 8) ** 2, abs=1e-3)


def test_dynamic_circuit_beyond_the_bit_limit_rejected():
    with pytest.raises(ValueError, match="exceeds 20"):
        IQPEBlock(ComputationalBasisStateBlock([1]), _phase_u(0.25), 21)


def test_power_beyond_the_kernel_exponent_rejected():
    with pytest.raises(ValueError, match="2\\*\\*64"):
        IQPERoundBlock(ComputationalBasisStateBlock([1]), _phase_u(0.25), 2**64)


def test_dynamic_circuit_plots(tmp_path):
    """Measurements, resets and conditioned gates after a measurement draw."""
    import matplotlib

    matplotlib.use("Agg")
    block = IQPEBlock(ComputationalBasisStateBlock([1]), _phase_u(0.3), 3).build()
    path = tmp_path / "iqpe.png"
    block.plot(save_fig=str(path))
    assert path.stat().st_size > 0
