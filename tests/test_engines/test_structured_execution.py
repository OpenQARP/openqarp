"""Structured execution (§14): block structure run as typed kernels.

Oracles: ``unitary_matrix()`` (the §14 oracle path, never planned) and the
analytic images of basis states under permutation blocks."""

import math
from collections import Counter

import numpy as np
import pytest
from sympy import Symbol

import qarp
import qarpx as qx
from qarp import _program
from qarp.algorithms import PauliAveraging, Sampler, StateVector
from qarp.blocks import (
    AnyBlock,
    CompositeBlock,
    CompositeBlockBase,
    ComputationalBasisStateBlock,
    ConditionalBlock,
    ControlledBlock,
    HnBlock,
    ModularMultiplicationBlock,
    OrderFindingBlock,
    QPEBlock,
    Repeat,
    ResetBlock,
    SimpleBlock,
)
from qarp.devices import Device
from qarp.engines import QarpEngine
from qarp.operators import QubitOperator


def _random_state(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    psi = rng.standard_normal(1 << n) + 1j * rng.standard_normal(1 << n)
    return psi / np.linalg.norm(psi)


class _Increment(SimpleBlock):
    """x → x + 1 mod 2^n on its register, as an mcx ladder."""

    def build_vanilla(self):
        for t in reversed(range(1, self.n_qubits)):
            self.mcx(*range(t), t)
        self.x(0)


class _Mix(SimpleBlock):
    def build_vanilla(self):
        self.h(0)
        self.cx(0, 1)
        self.ry(1, 0.3)
        self.rz(0, 0.2)


class _Rotations(SimpleBlock):
    def build_vanilla(self):
        for q in range(self.n_qubits):
            self.ry(q, 0.1 + 0.2 * q)


def _mixed_tree(n: int) -> CompositeBlock:
    parts: list[AnyBlock] = []
    for _ in range(2):
        parts.append(_Increment(4, target_qubits=[0, 2, 4, 6]))
        parts.append(
            ControlledBlock(ModularMultiplicationBlock(2, 5), 1, target_qubits=[n - 1, 1, 3, 5])
        )
        parts.append(_Mix(2, target_qubits=[n - 2, 7]))
    return CompositeBlock(parts, n_qubits=n)


def _increment_image(v: int, qubits: list[int]) -> int:
    work = sum(((v >> q) & 1) << b for b, q in enumerate(qubits))
    work = (work + 1) % (1 << len(qubits))
    for b, q in enumerate(qubits):
        v = (v & ~(1 << q)) | (((work >> b) & 1) << q)
    return v


# ── Block.statevector ───────────────────────────────────────────────────────


def test_program_matches_the_unitary_on_a_mixed_tree(monkeypatch):
    monkeypatch.setattr(_program, "MIN_QUBITS", 0)
    n = 10
    block = _mixed_tree(n).build()
    kinds = _program.plan(block, n).program().kinds()
    assert {"permutation", "dense"} <= set(kinds)
    psi = _random_state(n, 1)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-12,
    )


def test_a_permutation_tree_is_one_kernel():
    n = 12
    block = CompositeBlock(
        [_Increment(5, target_qubits=[0, 3, 6, 9, 11]), _Increment(4, target_qubits=[1, 2, 4, 5])]
        * 3,
        n_qubits=n,
    ).build()
    assert _program.plan(block, n).program().kinds() == ["permutation"]
    x = 0b101101100101
    psi = np.zeros(1 << n, dtype=complex)
    psi[x] = 1.0
    image = x
    for _ in range(3):
        image = _increment_image(image, [0, 3, 6, 9, 11])
        image = _increment_image(image, [1, 2, 4, 5])
    out = block.statevector(psi, structured=True)
    assert out[image] == 1.0 and np.count_nonzero(out) == 1


def test_no_structure_runs_the_gate_path_bit_for_bit():
    n = 12
    block = _Rotations(n).build()
    assert _program.plan(block, n) is None
    psi = _random_state(n, 2)
    np.testing.assert_array_equal(
        block.statevector(psi, structured=True), block.statevector(psi, structured=False)
    )


def test_narrow_registers_are_never_planned():
    block = _Increment(_program.MIN_QUBITS - 1).build()
    assert _program.plan(block, block.n_qubits) is None


class _MeasureThenFlip(SimpleBlock):
    def build_vanilla(self):
        self.measure(0, 0)
        self.x(0)


def test_a_mid_circuit_measurement_keeps_the_gate_path(monkeypatch):
    monkeypatch.setattr(_program, "MIN_QUBITS", 0)
    block = CompositeBlock([_Increment(4), _MeasureThenFlip(4), _Increment(4)], n_qubits=4).build()
    assert _program.plan(block, 4) is None


def _measure_then_condition(n: int) -> CompositeBlock:
    """A recorded measurement feeding a conditioned X on the same qubit."""
    prelude = SimpleBlock(1, target_qubits=[0])
    prelude.measure(0, 0)
    body = SimpleBlock(1, target_qubits=[0])
    body.x(0)
    cond = ConditionalBlock(cbits=[0], values=[True], then_body=body.build())
    cond.build()
    cond.target_cbits = [0]
    return CompositeBlock(
        [_Increment(5, target_qubits=[0, 1, 2, 3, 4])] * 2 + [prelude, cond], n_qubits=n
    )


@pytest.mark.parametrize("tail", ["reset", "condition"])
def test_a_reset_or_a_classical_condition_keeps_the_gate_path(tail):
    # Both need per-shot trajectories, which only the gate path runs; the
    # permutation before them must not be planned around them.
    n = 12
    if tail == "reset":
        ket = CompositeBlock(
            [_Increment(5, target_qubits=[0, 1, 2, 3, 4])] * 2 + [ResetBlock(0)], n_qubits=n
        )
    else:
        ket = _measure_then_condition(n)
    assert _program.plan(ket.build(), n) is None
    engine = QarpEngine(seed=5, n_shots=100, structured=True)
    sampler = Sampler(ket)
    engine.build([sampler])
    assert engine.kernels(sampler) == [["gates"]]
    assert sum(engine.run()[0].probabilities) == pytest.approx(1.0)


def test_structured_default_follows_the_environment(monkeypatch):
    for raw, expected in [("0", False), ("false", False), ("1", True), ("junk", True)]:
        monkeypatch.setenv("QARP_STRUCTURED", raw)
        _program.structured_default.cache_clear()
        assert _program.resolve(None) is expected
    monkeypatch.delenv("QARP_STRUCTURED")
    _program.structured_default.cache_clear()
    assert _program.resolve(None) is True
    assert _program.resolve(False) is False


# ── QarpEngine ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("n_shots", [qarp.EXACT, 256])
def test_engine_samples_a_permuted_basis_state_deterministically(n_shots):
    n = 12
    qubits = [0, 3, 6, 9, 11]
    ket = CompositeBlock([_Increment(5, target_qubits=qubits)] * 2, n_qubits=n)
    x = 0b010011010001
    psi = np.zeros(1 << n, dtype=complex)
    psi[x] = 1.0
    sampler = Sampler(ket, n_shots=n_shots, initial_state=psi)
    engine = QarpEngine(seed=7, structured=True)
    engine.build([sampler])
    assert engine.kernels(sampler)[0] != ["gates"]
    dist = engine.run()[0]
    image = _increment_image(_increment_image(x, qubits), qubits)
    assert dist.outcomes.tolist() == [image]
    assert dist.probabilities.tolist() == [1.0]


def test_engine_exact_distribution_matches_the_unitary():
    n = 12
    ket = CompositeBlock(
        [_Rotations(3, target_qubits=[0, 1, 2]), _Increment(6, target_qubits=[0, 1, 2, 3, 4, 5])],
        n_qubits=n,
    )
    engine = QarpEngine(structured=True)
    sampler = Sampler(ket, n_shots=qarp.EXACT)
    engine.build([sampler])
    assert engine.kernels(sampler)[0] != ["gates"]
    dist = engine.run()[0]
    small = CompositeBlock(
        [_Rotations(3, target_qubits=[0, 1, 2]), _Increment(6, target_qubits=[0, 1, 2, 3, 4, 5])],
        n_qubits=6,
    ).build()
    probs6 = np.abs(np.asarray(small.unitary_matrix())[:, 0]) ** 2
    expected = {k: p for k, p in enumerate(probs6) if p > 1e-12}
    assert dict(
        zip(dist.outcomes.tolist(), dist.probabilities.tolist(), strict=True)
    ) == pytest.approx(expected, abs=1e-12)


def _bound_ket(angle, n: int = 12) -> CompositeBlock:
    class _Param(SimpleBlock):
        def build_vanilla(self):
            self.ry(0, angle)
            self.cx(0, 1)
            self.ry(1, angle)

    return CompositeBlock(
        [_Param(2, target_qubits=[0, 1]), _Increment(5, target_qubits=[0, 1, 2, 3, 4])] * 2,
        n_qubits=n,
    )


def _born(angle: float) -> np.ndarray:
    """|U|0⟩|² of the bound ket, from its unitary on the five qubits it touches."""
    return np.abs(np.asarray(_bound_ket(angle, n=5).build().unitary_matrix())[:, 0]) ** 2


def _dense(dist, size: int) -> np.ndarray:
    out = np.zeros(size)
    out[dist.outcomes] = dist.probabilities
    return out


def test_engine_binds_parameters_into_program_gates():
    theta = Symbol("theta")
    engine = QarpEngine(structured=True)
    sampler = Sampler(_bound_ket(theta), n_shots=qarp.EXACT)
    engine.build([sampler])
    assert "permutation" in engine.kernels(sampler)[0]
    for angle in (0.7, 1.9):
        dist = engine.run({theta: angle})[0]
        np.testing.assert_allclose(_dense(dist, 1 << 12)[:32], _born(angle), atol=1e-12)


def test_batch_run_exact_readout_uses_the_programs():
    theta = Symbol("theta")
    engine = QarpEngine(structured=True)
    sampler = Sampler(_bound_ket(theta), n_shots=qarp.EXACT)
    angles = [0.3, 1.2]
    engine.build([sampler])
    swept = engine.batch_run([sampler], [{theta: a} for a in angles])
    assert "permutation" in engine.kernels(sampler)[0]
    for angle, results in zip(angles, swept, strict=True):
        np.testing.assert_allclose(_dense(results[0], 1 << 12)[:32], _born(angle), atol=1e-12)
    # rebuild=False keeps the programs of the first build.
    again = engine.batch_run([sampler], [{theta: 0.5}], rebuild=False)
    assert "permutation" in engine.kernels(sampler)[0]
    np.testing.assert_allclose(_dense(again[0][0], 1 << 12)[:32], _born(0.5), atol=1e-12)


def test_rebuild_false_rebinding_a_structured_bound_stream_compiles_afresh():
    theta = Symbol("theta")
    sampler = Sampler(_bound_ket(theta), n_shots=qarp.EXACT)
    engine = QarpEngine(n_shots=qarp.EXACT, structured=True)
    engine.build([sampler], params={theta: 0.3})
    assert sampler.compiled[0].program is not None  # a planned stream, not a lowered one
    before = list(sampler.compiled)
    engine.build([sampler], params={theta: 1.2}, rebuild=False)
    assert all(c is not d for c, d in zip(sampler.compiled, before, strict=True))
    np.testing.assert_allclose(_dense(engine.run()[0], 1 << 12)[:32], _born(1.2), atol=1e-12)


def test_a_default_sweep_after_a_structured_bound_build_binds_the_swept_value():
    theta = Symbol("theta")
    sampler = Sampler(_bound_ket(theta), n_shots=qarp.EXACT)
    engine = QarpEngine(n_shots=qarp.EXACT, structured=True)
    engine.build([sampler], params={theta: 0.3})
    assert sampler.compiled[0].program is not None  # a planned stream, not a lowered one
    swept = engine.batch_run([sampler], [{theta: 1.2}])
    np.testing.assert_allclose(_dense(swept[0][0], 1 << 12)[:32], _born(1.2), atol=1e-12)


class _Rotate(SimpleBlock):
    def build_vanilla(self):
        self.ry(0, Symbol("phi"))


@pytest.mark.parametrize("method", ["parameter-shift", "finite-diff"])
def test_gradients_through_a_planned_circuit_match_the_analytic_value(method):
    # Ry(φ) on qubit 0, then a classical shift carries it to qubit 1:
    # ⟨Z₁⟩ = cos φ, so the gradient is −sin φ.
    n = 12
    shift = SimpleBlock(n)
    shift.swap(0, 1).swap(2, 3).swap(3, 2)
    ket = CompositeBlock([_Rotate(1, target_qubits=[0]), shift], n_qubits=n)
    estimator = PauliAveraging(ket=ket, operator=QubitOperator("Z1"), n_shots=qarp.EXACT)
    engine = QarpEngine(structured=True)
    engine.build([estimator])
    assert any(k != ["gates"] for k in engine.kernels(estimator))
    phi = 0.8
    assert engine.run({Symbol("phi"): phi})[0] == pytest.approx(np.cos(phi), abs=1e-12)
    grad = engine.run_gradient({Symbol("phi"): phi}, method=method)[0]
    assert grad[0] == pytest.approx(-np.sin(phi), abs=1e-6)


def test_the_oracle_and_the_adjoint_gradient_never_plan(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("planned")

    n = 12
    block = CompositeBlock([_Increment(5, target_qubits=[0, 1, 2, 3, 4])] * 2, n_qubits=n).build()
    ket = CompositeBlock(
        [_Rotate(1, target_qubits=[0]), _Increment(5, target_qubits=[1, 2, 3, 4, 5])], n_qubits=n
    )
    estimator = StateVector(operator=QubitOperator("Z0"), ket=ket)
    engine = QarpEngine(structured=True)
    monkeypatch.setattr(_program, "plan", refuse)
    block.unitary_matrix()
    engine.build([estimator])
    grad = engine.run_gradient({Symbol("phi"): 0.8}, method="adjoint")[0]
    assert grad[0] == pytest.approx(-np.sin(0.8), abs=1e-10)


def test_engine_keeps_the_gate_path_with_a_device_or_amplitude_primitive():
    n = 12
    ket = CompositeBlock([_Increment(5, target_qubits=[0, 1, 2, 3, 4])] * 2, n_qubits=n)
    with_device = QarpEngine(device=Device(n), structured=True)
    sampler = Sampler(ket, n_shots=qarp.EXACT)
    with_device.build([sampler])
    assert with_device.kernels(sampler) == [["gates"]]
    engine = QarpEngine(structured=True)
    amplitudes = StateVector(operator=QubitOperator("Z0"), ket=ket)
    engine.build([amplitudes])
    assert engine.kernels(amplitudes) == [["gates"]]


class _Collide(SimpleBlock):
    """A 3-qubit site collision: not a permutation."""

    def build_vanilla(self):
        self.h(0)
        self.cx(0, 1)
        self.cry(1, 2, 0.4)
        self.cx(2, 0)
        self.ry(1, 0.25)


def test_collision_sites_run_as_shared_dense_kernels(monkeypatch):
    # Streaming shifts between identical per-site collisions: one permutation
    # per shift, one dense kernel per site, and the sites share one matrix.
    monkeypatch.setattr(_program, "MIN_QUBITS", 0)
    n = 9
    sites = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    parts = [_Increment(3, target_qubits=[0, 3, 6])]
    parts += [_Collide(3, target_qubits=site) for site in sites]
    parts.append(_Increment(3, target_qubits=[2, 5, 8]))
    block = CompositeBlock(parts, n_qubits=n).build()
    plan = _program.plan(block, n)
    dense = [k for k in plan.kernels if isinstance(k, _program.Dense)]
    assert len(dense) == len(sites)
    assert all(k.matrix is dense[0].matrix for k in dense)
    assert plan.program().kinds().count("permutation") == 2
    psi = _random_state(n, 3)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-12,
    )


def test_fusion_width_follows_the_simulator():
    # §14 Simulation fusion: blocks of fusion_max_qubits from fusion_min_qubits
    # qubits, the single-qubit pass below that, nothing when off.
    sim = qx.QarpSimulator()
    sim.fusion_max_qubits = 3
    sim.fusion_min_qubits = 12
    assert _program.fusion_width_of(sim, 12) == 3
    assert _program.fusion_width_of(sim, 11) == 1
    sim.fusion_max_qubits = 1
    assert _program.fusion_width_of(sim, 12) == 1
    sim.fusion_max_qubits = 0
    assert _program.fusion_width_of(sim, 12) == 0


def _two_qubit_terms(n: int) -> CompositeBlock:
    return CompositeBlock([_Mix(2, target_qubits=[q, q + 1]) for q in range(n - 1)], n_qubits=n)


def test_a_dense_kernel_no_wider_than_the_fusion_width_stays_gates():
    # Fusion covers a span of its own width or less, merging it with its
    # neighbours and with its repeats; a dense kernel would fence it off.
    n = 12
    terms = _two_qubit_terms(n).build()
    assert _program.plan(terms, n, fusion_width=3) is None
    assert _program.plan(terms, n, fusion_width=2) is None
    assert set(_program.plan(terms, n, fusion_width=1).kinds()) == {"dense"}
    sites = CompositeBlock(
        [_Collide(3, target_qubits=[q, q + 1, q + 2]) for q in range(0, n, 3)] * 5, n_qubits=n
    ).build()
    assert _program.plan(sites, n, fusion_width=3) is None
    assert (
        _program.plan(sites, n, fusion_width=2).kinds() == ["dense"] * 4
    )  # one per site, 5 layers merged
    psi = _random_state(n, 9)
    for block in (terms, sites):
        np.testing.assert_array_equal(
            block.statevector(psi, structured=True), block.statevector(psi, structured=False)
        )


def test_the_engine_plans_at_its_simulator_fusion_width():
    n = 12
    engine = QarpEngine(structured=True)
    sampler = Sampler(_two_qubit_terms(n), n_shots=qarp.EXACT)
    engine.build([sampler])
    assert engine.kernels(sampler) == [["gates"]]
    engine._sim.fusion_max_qubits = 1
    engine.build([sampler])
    assert set(engine.kernels(sampler)[0]) == {"dense"}


def test_order_finding_reads_its_order_through_permutation_kernels():
    # a = 2 mod 15 has order 4, which divides the counting register's 2^8, so
    # the counting marginal is exactly 1/4 at 0, 64, 128 and 192 (analytic).
    block = OrderFindingBlock(2, 15).build()
    n = block.n_qubits
    assert n == 12 and "permutation" in _program.plan(block, n).program().kinds()
    probs = np.abs(block.statevector(structured=True)) ** 2
    counting = probs.reshape(1 << block.n_work_qubits, 1 << block.n_counting_qubits).sum(axis=0)
    expected = np.zeros(1 << block.n_counting_qubits)
    expected[[0, 64, 128, 192]] = 0.25
    np.testing.assert_allclose(counting, expected, atol=1e-12)


class _MeasureAndReuse(SimpleBlock):
    def build_vanilla(self):
        self.measure(0, 0)
        self.h(0)
        self.measure(0, 1)


def test_a_measurement_reused_in_the_last_kernel_keeps_the_gate_path():
    # Terminal measurements are sampled once; a reused measured qubit needs
    # per-shot trajectories, which only the gate path runs.
    n = 12
    ket = CompositeBlock(
        [_Increment(6, target_qubits=[0, 1, 2, 3, 4, 5])] * 2 + [_MeasureAndReuse(1)], n_qubits=n
    )
    assert _program.plan(ket.build(), n) is None
    engine = QarpEngine(seed=3, n_shots=200, structured=True)
    sampler = Sampler(ket)
    engine.build([sampler])
    assert engine.kernels(sampler) == [["gates"]]
    assert sum(engine.run()[0].probabilities) == pytest.approx(1.0)


def _mix_then_increment(n: int, unrecorded_measure: bool) -> CompositeBlock:
    mix = SimpleBlock(2, target_qubits=[n - 2, n - 1])
    mix.h(0).cx(0, 1).ry(1, 0.3).rz(0, 0.2)
    if unrecorded_measure:
        mix.set_commands([*mix.commands(), qx.Command(qx.GateType.Measure, 0)])
    return CompositeBlock([mix, _Increment(5, target_qubits=[0, 1, 2, 3, 4])], n_qubits=n).build()


def test_an_unrecorded_measurement_keeps_its_span_as_gates(monkeypatch):
    # A Measure without a cbit leaves the state alone, so the oracle is the
    # unitary of the same tree without it.
    monkeypatch.setattr(_program, "MIN_QUBITS", 0)
    n = 8
    block = _mix_then_increment(n, unrecorded_measure=True)
    assert _program.plan(block, n).program().kinds() == ["gates", "permutation"]
    psi = _random_state(n, 8)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(_mix_then_increment(n, unrecorded_measure=False).unitary_matrix()) @ psi,
        atol=1e-12,
    )


def test_a_planned_block_deep_copies_without_its_program():
    import copy

    n = 12
    block = CompositeBlock([_Increment(5, target_qubits=[0, 1, 2, 3, 4])] * 2, n_qubits=n).build()
    psi = _random_state(n, 4)
    expected = block.statevector(psi, structured=True)
    clone = copy.deepcopy(block)
    np.testing.assert_array_equal(clone.statevector(psi, structured=True), expected)


# ── Placement through the tree ──────────────────────────────────────────────


class _Asym(SimpleBlock):
    """Three qubits with no symmetry between them; not a permutation."""

    def build_vanilla(self):
        self.h(0)
        self.cx(0, 2)
        self.ry(1, 0.37)
        self.cry(2, 1, 0.9)
        self.rz(0, 0.21)
        self.t(2)
        self.cx(1, 0)
        self.rx(2, 1.1)
        self.gphase(0.45)


def _spread(n: int) -> _Rotations:
    return _Rotations(n, target_qubits=list(range(n)))


def _assert_matches_the_unitary(block, kind: str) -> list[str]:
    block.build()
    n = block.n_qubits
    plan = _program.plan(block, n)
    assert plan is not None
    kinds = plan.program().kinds()
    assert kind in kinds
    psi = _random_state(n, 5)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-12,
    )
    return kinds


@pytest.fixture
def plan_small_registers(monkeypatch):
    monkeypatch.setattr(_program, "MIN_QUBITS", 0)


def test_a_placed_composite_places_its_children(plan_small_registers):
    # Two placed levels, each too wide for one dense kernel, above a declared
    # and a controlled permutation: both must land through both placements.
    inner = CompositeBlock(
        [
            _spread(9),
            ModularMultiplicationBlock(7, 15, target_qubits=[6, 0, 3, 8]),
            ControlledBlock(_Increment(3, target_qubits=[2, 0, 1]), 1, target_qubits=[4, 7, 1, 5]),
        ],
        n_qubits=9,
    )
    inner.target_qubits = [7, 2, 9, 0, 5, 3, 8, 1, 6]
    outer = CompositeBlock([inner, _Increment(2, target_qubits=[3, 1])], n_qubits=10)
    outer.target_qubits = [4, 8, 1, 6, 0, 10, 3, 5, 2, 7]
    root = CompositeBlock([_spread(11), outer], n_qubits=11)
    kinds = _assert_matches_the_unitary(root, "permutation")
    assert "dense" not in kinds


def test_a_controlled_permutation_places_its_inner_block(plan_small_registers):
    # §6.1 with two controls, a mixed control state and a placed inner block,
    # once derived from gates and once declared.
    derived = ControlledBlock(
        _Increment(4, target_qubits=[3, 1, 0, 2]),
        2,
        ctrl_state=[True, False],
        target_qubits=[7, 2, 0, 5, 1, 6],
    )
    declared = ControlledBlock(
        ModularMultiplicationBlock(7, 15, target_qubits=[2, 0, 3, 1]),
        2,
        ctrl_state=[False, True],
        target_qubits=[1, 6, 0, 4, 2, 5],
    )
    for controlled in (derived, declared):
        tree = CompositeBlock([_spread(10), controlled], n_qubits=10)
        _assert_matches_the_unitary(tree, "permutation")


# ── Controlled-power ladders ────────────────────────────────────────────────


def _ladder(steps, inner, ctrl_state=True) -> CompositeBlock:
    kids: list[AnyBlock] = [_spread(10)]
    for control, targets in steps:
        kids.append(
            ControlledBlock(inner(), 1, ctrl_state=[ctrl_state], target_qubits=[control, *targets])
        )
    return CompositeBlock(kids, n_qubits=10)


_TARGETS = [6, 3, 5]


@pytest.mark.parametrize(
    "steps",
    [
        pytest.param(
            [(0, _TARGETS)] + [(1, _TARGETS)] * 2 + [(2, _TARGETS)] * 4, id="powers of two"
        ),
        pytest.param([(0, _TARGETS), (1, _TARGETS)] * 3 + [(1, _TARGETS)] * 2, id="interleaved"),
    ],
)
def test_a_ladder_of_one_controlled_block_is_one_kernel(plan_small_registers, steps):
    kinds = _assert_matches_the_unitary(_ladder(steps, lambda: _Asym(3)), "controlled_powers")
    assert kinds.count("controlled_powers") == 1


def test_a_ladder_places_its_inner_block(plan_small_registers):
    steps = [(0, _TARGETS)] * 6 + [(1, _TARGETS)] * 6
    _assert_matches_the_unitary(
        _ladder(steps, lambda: _Asym(3, target_qubits=[2, 0, 1])), "controlled_powers"
    )


def test_ladders_on_different_targets_do_not_merge(plan_small_registers):
    steps = [(0, [6, 3, 5])] * 6 + [(0, [3, 6, 5])] * 6
    kinds = _assert_matches_the_unitary(_ladder(steps, lambda: _Asym(3)), "controlled_powers")
    assert kinds.count("controlled_powers") == 2


def test_a_ladder_too_short_to_pay_for_its_kernel_stays_gates(plan_small_registers):
    # One controlled phase per step: three steps on three controls are three
    # gates against six passes, seven steps are seven against six.
    def phase():
        u = SimpleBlock(1)
        u.p(0, 0.7)
        return u

    short = _ladder([(0, [6]), (1, [6]), (2, [6])], phase).build()
    assert _program.plan(short, short.n_qubits) is None
    long = _ladder([(0, [6])] + [(1, [6])] * 2 + [(2, [6])] * 4, phase)
    assert _assert_matches_the_unitary(long, "controlled_powers").count("controlled_powers") == 1


def test_a_ladder_controlled_on_zero_matches_the_unitary(plan_small_registers):
    block = _ladder([(0, _TARGETS)] * 8, lambda: _Asym(3), ctrl_state=False).build()
    psi = _random_state(10, 6)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-12,
    )


# ── The cached program follows the block ────────────────────────────────────


def test_a_block_changed_after_planning_is_planned_again():
    n = 12
    block = SimpleBlock(n)
    for t in reversed(range(1, 6)):
        block.mcx(*range(t), t)
    block.build()
    psi = _random_state(n, 7)
    block.statevector(psi, structured=True)
    block.x(7)
    block.swap(2, 9)
    block.x(0)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-12,
    )


# ── Kernels through the bindings, above the parallel threshold ──────────────


def _offsets(qubits: list[int]) -> np.ndarray:
    local = np.arange(1 << len(qubits))
    out = np.zeros_like(local)
    for b, q in enumerate(qubits):
        out |= ((local >> b) & 1) << q
    return out


def _apply_local(psi, matrix, qubits, control=None):
    """``matrix`` on ``qubits`` wherever ``control`` reads 1, by explicit gather."""
    mask = int(sum(1 << q for q in qubits))
    base = np.arange(psi.size)
    base = base[(base & mask) == 0]
    if control is not None:
        base = base[(base >> control) & 1 == 1]
    cols = base[:, None] | _offsets(qubits)[None, :]
    out = psi.copy()
    out[cols] = psi[cols] @ matrix.T
    return out


def _haar(k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((1 << k, 1 << k)) + 1j * rng.standard_normal((1 << k, 1 << k))
    return np.linalg.qr(a)[0]


_WIDE = 17  # qarp forks its OpenMP team from 16 qubits


def test_permutation_kernel_matches_numpy_indexing():
    rng = np.random.default_rng(11)
    psi = _random_state(_WIDE, 12)
    sim = qx.QarpSimulator()
    for qubits in ([16, 3, 11, 0, 7], list(range(_WIDE))):
        table = rng.permutation(1 << len(qubits)).astype(np.int64)
        program = qx.Program()
        program.add_permutation(qubits, table)
        index = np.arange(psi.size)
        local = sum(((index >> q) & 1) << b for b, q in enumerate(qubits))
        kept = index & ~int(sum(1 << q for q in qubits))
        expected = np.empty_like(psi)
        expected[kept | _offsets(qubits)[table[local]]] = psi
        np.testing.assert_array_equal(
            sim.program_statevector(program, _WIDE, initial_state=psi), expected
        )


def test_dense_and_controlled_powers_kernels_match_numpy():
    psi = _random_state(_WIDE, 13)
    sim = qx.QarpSimulator()
    u = _haar(3, 14)
    program = qx.Program()
    program.add_dense([15, 2, 8], u)
    np.testing.assert_allclose(
        sim.program_statevector(program, _WIDE, initial_state=psi),
        _apply_local(psi, u, [15, 2, 8]),
        atol=1e-12,
    )
    v = _haar(2, 15)
    program = qx.Program()
    program.add_controlled_powers([0, 13], [3, 2], [4, 16], v)
    expected = _apply_local(psi, np.linalg.matrix_power(v, 3), [4, 16], control=0)
    expected = _apply_local(expected, np.linalg.matrix_power(v, 2), [4, 16], control=13)
    np.testing.assert_allclose(
        sim.program_statevector(program, _WIDE, initial_state=psi), expected, atol=1e-12
    )


def test_invalid_kernels_are_refused_at_the_binding():
    program = qx.Program()
    with pytest.raises(ValueError, match="bijection"):
        program.add_permutation([0, 1], np.array([0, 0, 1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match=">= 0"):
        program.add_permutation([0, 1], np.array([0, -1, 1, 2], dtype=np.int64))
    program.add_permutation([5], np.array([1, 0], dtype=np.int64))
    with pytest.raises(ValueError, match="qubit 5"):
        qx.QarpSimulator().program_statevector(program, 3)


# ── The cached program is checked without the gate stream ───────────────────


def test_a_second_statevector_on_an_unchanged_block_flattens_nothing(monkeypatch):
    n = 12
    block = CompositeBlock([_Increment(5, target_qubits=[0, 1, 2, 3, 4])] * 2, n_qubits=n).build()
    psi = _random_state(n, 11)
    first = block.statevector(psi)

    def refuse(*args, **kwargs):
        raise AssertionError("the gate stream was materialised on a cache hit")

    monkeypatch.setattr(type(block), "flatten", refuse)
    monkeypatch.setattr(type(block), "free_symbols", refuse)
    np.testing.assert_array_equal(block.statevector(psi), first)


def test_a_block_or_a_child_changed_after_planning_is_planned_again(monkeypatch):
    monkeypatch.setattr(_program, "MIN_QUBITS", 0)
    n = 9
    child = SimpleBlock(4, target_qubits=[0, 1, 2, 3])
    for t in reversed(range(1, 4)):
        child.mcx(*range(t), t)
    child.x(0)
    block = CompositeBlock(
        [child.build(), _Increment(5, target_qubits=[4, 5, 6, 7, 8])], n_qubits=n
    )
    block.build()
    psi = _random_state(n, 12)
    block.statevector(psi)
    child.swap(1, 2)  # the parent's stream changes through its child
    np.testing.assert_allclose(
        block.statevector(psi), np.asarray(block.unitary_matrix()) @ psi, atol=1e-12
    )
    adjoint = block.dagger()  # a pending op: the full path, never the C++ digest
    np.testing.assert_allclose(
        adjoint.statevector(psi), np.asarray(block.unitary_matrix()).conj().T @ psi, atol=1e-12
    )


def test_the_cpp_digest_equals_the_python_digest():
    inner = CompositeBlock(
        [_Increment(3, target_qubits=[2, 0, 1]), _Mix(2, target_qubits=[3, 1])], n_qubits=4
    )
    inner.target_qubits = [5, 2, 7, 0]
    block = CompositeBlock([_Rotations(8), inner], n_qubits=8).build()
    assert qx._flatten_digest(block) == qx._commands_digest(list(block.flatten()))


def test_the_parts_digest_is_the_digest_of_the_repeated_stream():
    a = list(_Increment(3, target_qubits=[2, 0, 1]).build().flatten())
    b = list(_Mix(2, target_qubits=[3, 1]).build().flatten())
    assert qx._parts_digest([(a, 3), (b, 1), (a, 2)]) == qx._commands_digest(a * 3 + b + a * 2)
    assert qx._parts_digest([(a, 2), (b, 1), (a, 3)]) != qx._commands_digest(a * 3 + b + a * 2)


# ── Same-qubit kernels merge across kernels on other qubits ─────────────────


def _site(k: int, seed: int, qubits: list[int]) -> SimpleBlock:
    rng = np.random.default_rng(seed)
    block = SimpleBlock(k, target_qubits=qubits)
    for _ in range(3 * k):
        block.ry(int(rng.integers(0, k)), float(rng.uniform(0, 3)))
        a, b = (int(q) for q in rng.choice(k, 2, replace=False))
        block.cx(a, b)
    return block


def _layers(parts, reps: int, n: int) -> CompositeBlock:
    return CompositeBlock(parts * reps, n_qubits=n).build()


def test_repeated_sites_merge_into_one_dense_kernel_each(plan_small_registers):
    # Nine qubits touched, so the root is too wide for one dense kernel and
    # the sites are planned one by one.
    n = 9
    sites = [_site(4, 1, [0, 1, 2, 3]), _site(5, 2, [4, 5, 6, 7, 8])]
    block = _layers(sites, 5, n)
    plan = _program.plan(block, n, fusion_width=3)
    assert plan.kinds() == ["dense", "dense"]
    psi = _random_state(n, 13)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-11,
    )


@pytest.mark.parametrize("fence", ["gate on a site qubit", "qubit-less barrier"])
def test_a_kernel_on_a_shared_qubit_or_a_fence_blocks_the_merge(plan_small_registers, fence):
    n = 9
    sites = [_site(4, 1, [0, 1, 2, 3]), _site(5, 2, [4, 5, 6, 7, 8])]
    between = SimpleBlock(1, target_qubits=[2])
    if fence == "gate on a site qubit":
        between.ry(0, 0.4)
    else:
        between.set_commands([qx.Command()])  # a Barrier on no qubits fences everything
    block = CompositeBlock(sites + [between] + sites, n_qubits=n).build()
    kinds = _program.plan(block, n, fusion_width=3).kinds()
    assert kinds.count("dense") == (3 if fence == "gate on a site qubit" else 4)
    psi = _random_state(n, 14)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-11,
    )


def test_permutations_on_the_same_qubits_merge_across_a_dense_kernel(plan_small_registers):
    n = 8
    block = CompositeBlock(
        [
            _Increment(4, target_qubits=[0, 1, 2, 3]),
            _site(4, 3, [4, 5, 6, 7]),
            _Increment(4, target_qubits=[0, 1, 2, 3]),
        ],
        n_qubits=n,
    ).build()
    plan = _program.plan(block, n, fusion_width=3)
    assert sorted(plan.kinds()) == ["dense", "permutation"]
    x = 0b10110101
    psi = np.zeros(1 << n, dtype=complex)
    psi[x] = 1.0
    out = block.statevector(psi, structured=True)
    image = _increment_image(_increment_image(x, [0, 1, 2, 3]), [0, 1, 2, 3])
    dense_part = np.abs(out).reshape(16, 16)  # qubits 4..7 index the rows
    assert np.count_nonzero(dense_part.sum(axis=0) > 1e-12) == 1
    assert dense_part.sum(axis=0).argmax() == image & 0b1111


# ── An optimization level that keeps the structure ─────────────────────────


class _Cancels(SimpleBlock):
    """Rotations with pairs the optimizer removes or merges, then a CX chain."""

    def build_vanilla(self):
        for q in range(self.n_qubits):
            self.h(q)
            self.h(q)
            self.rz(q, 0.3)
            self.rz(q, 0.4)
            self.ry(q, 0.1 * (q + 1))
        for q in range(self.n_qubits - 1):
            self.cx(q, q + 1)


def _tree_with_a_gate_slice(n: int = 12) -> CompositeBlock:
    """Permutation, a nine-qubit gate slice (too wide for a dense kernel), permutation."""
    low = [0, 1, 2, 3, 4]
    return CompositeBlock(
        [
            _Increment(5, target_qubits=low),
            _Cancels(9, target_qubits=list(range(3, n))),
            _Increment(5, target_qubits=low),
        ],
        n_qubits=n,
    ).build()


def test_an_optimization_level_keeps_the_kernels_and_shrinks_the_gate_slices(monkeypatch):
    n = 12
    block = _tree_with_a_gate_slice(n)
    psi = _random_state(n, 11)
    oracle = np.asarray(block.unitary_matrix()) @ psi
    sizes: dict = {}
    real = _program.optimized

    def spy(cmds, level):
        out = real(cmds, level)
        sizes[level] = sizes.get(level, 0) + len(out)
        return out

    monkeypatch.setattr(_program, "optimized", spy)
    for level in (None, 0, 1, 2):
        out = block.statevector(psi, structured=True, optimization_level=level)
        np.testing.assert_allclose(out, oracle, atol=1e-12)
        assert block._structured_program.program.kinds() == ["permutation", "gates", "permutation"]
    assert sizes[1] < sizes[0] and sizes[2] <= sizes[1]


def test_a_level_on_the_gate_path_optimizes_the_whole_stream(monkeypatch):
    n = 12
    block = _tree_with_a_gate_slice(n)
    calls = []
    real = _program.optimized

    def spy(cmds, level):
        calls.append((len(cmds), level))
        return real(cmds, level)

    monkeypatch.setattr(_program, "optimized", spy)
    psi = _random_state(n, 12)
    out = block.statevector(psi, structured=False, optimization_level=2)
    np.testing.assert_allclose(out, np.asarray(block.unitary_matrix()) @ psi, atol=1e-12)
    assert calls == [(len(block.flatten()), 2)]


def test_a_level_change_replans(monkeypatch):
    block = _tree_with_a_gate_slice(12)
    plans = []
    real = _program.plan

    def counted(*args, **kwargs):
        plans.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_program, "plan", counted)
    block.statevector(structured=True, optimization_level=0)
    block.statevector(structured=True, optimization_level=0)
    assert len(plans) == 1
    block.statevector(structured=True, optimization_level=2)
    assert len(plans) == 2


@pytest.mark.parametrize("level", [0, 1, 2])
def test_the_engine_runs_its_gate_slices_at_its_optimization_level(level):
    n = 12
    block = _tree_with_a_gate_slice(n)
    engine = QarpEngine(n_shots=qarp.EXACT, structured=True, optimization_level=level)
    seen = []
    inner = engine._transpiler

    class _Spy:
        def transpile_and_optimize(self, cmds, lvl):
            seen.append(lvl)
            return inner.transpile_and_optimize(cmds, lvl)

    engine._transpiler = _Spy()
    sampler = Sampler(block)
    engine.build([sampler])
    assert set(engine.kernels(sampler)[0]) == {"permutation", "gates"}
    assert seen and all(lvl == _program.opt_level(level) for lvl in seen)
    got = np.zeros(1 << n)
    for bits, p in engine.run()[0].items():
        got[sum(b << i for i, b in enumerate(bits))] = p
    born = np.abs(np.asarray(block.unitary_matrix())[:, 0]) ** 2
    np.testing.assert_allclose(got, born, atol=1e-10)


def test_a_level_outside_the_transpiler_or_with_a_device_is_refused():
    with pytest.raises(ValueError, match="optimization_level"):
        QarpEngine(optimization_level=3)
    with pytest.raises(ValueError, match="optimization_level"):
        QarpEngine(device=Device(4), optimization_level=1)
    with pytest.raises(ValueError, match="optimization_level"):
        _tree_with_a_gate_slice(12).statevector(optimization_level=True)


def test_a_flattened_tree_plans_nothing_where_the_level_on_the_tree_keeps_its_kernels():
    n = 12
    block = _tree_with_a_gate_slice(n)
    flat = block.optimize(level=1)
    assert _program.plan(flat, n) is None
    assert _program.plan(block, n).program().kinds() == ["permutation", "gates", "permutation"]
    psi = _random_state(n, 13)
    np.testing.assert_allclose(
        block.statevector(psi, optimization_level=1), flat.statevector(psi), atol=1e-12
    )


# ── Declared descendants first, daggers walked, Block.kernels() ────────────


class _DeclaredIncrement(_Increment):
    """``_Increment`` declaring its action."""

    def classical_action(self, indices):
        return (indices + 1) % (1 << self.n_qubits)


def _declared_then_rotations(n: int = 12) -> CompositeBlock:
    low = [0, 1, 2, 3, 4]
    return CompositeBlock(
        [_DeclaredIncrement(5, target_qubits=low), _Cancels(9, target_qubits=list(range(3, n)))],
        n_qubits=n,
    ).build()


def _derived_spans(monkeypatch) -> list:
    spans: list = []
    table = _program._Planner._table

    def spy(self, span, touched):
        spans.append(len(span))
        return table(self, span, touched)

    monkeypatch.setattr(_program._Planner, "_table", spy)
    return spans


def test_a_declaring_descendant_skips_the_parents_derivation(monkeypatch):
    n = 12
    block = _declared_then_rotations(n)
    spans = _derived_spans(monkeypatch)
    assert _program.plan(block, n).program().kinds() == ["permutation", "gates"]
    # Only the rotations were offered for derivation: not the whole span, not the declared leaf.
    assert spans == [len(list(block.children())[1].flatten())]
    psi = _random_state(n, 14)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(block.unitary_matrix()) @ psi,
        atol=1e-12,
    )


def test_a_daggered_composite_plans_inverse_tables_in_reverse(monkeypatch):
    n = 12
    forward = _declared_then_rotations(n)
    block = forward.dagger()
    assert block.is_built
    spans = _derived_spans(monkeypatch)
    assert _program.plan(block, n).program().kinds() == ["gates", "permutation"]
    assert spans == [len(list(forward.children())[1].flatten())]
    psi = _random_state(n, 15)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(forward.unitary_matrix()).conj().T @ psi,
        atol=1e-12,
    )


def test_a_daggered_qpe_ladder_plans_controlled_powers_over_u_dagger():
    from qarp.blocks import ComputationalBasisStateBlock, QPEBlock

    u = SimpleBlock(1, name="U")
    u.p(0, 2 * np.pi * 0.375)
    forward = QPEBlock(ComputationalBasisStateBlock([1]), u, 11, 1, measure=False).build()
    block = forward.dagger()
    n = block.n_qubits
    assert "controlled_powers" in _program.plan(block, n).program().kinds()
    psi = _random_state(n, 16)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(forward.unitary_matrix()).conj().T @ psi,
        atol=1e-12,
    )


def test_a_daggered_order_finding_block_plans_permutations():
    forward = OrderFindingBlock(2, 15).build()
    block = forward.dagger()
    n = block.n_qubits
    assert "permutation" in _program.plan(block, n).program().kinds()
    psi = _random_state(n, 17)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        np.asarray(forward.unitary_matrix()).conj().T @ psi,
        atol=1e-12,
    )


def test_a_double_dagger_plans_as_the_forward_block():
    n = 12
    forward = _declared_then_rotations(n)
    block = forward.dagger().dagger()
    assert _program.plan(block, n).program().kinds() == _program.plan(forward, n).program().kinds()
    psi = _random_state(n, 18)
    np.testing.assert_allclose(
        block.statevector(psi, structured=True),
        forward.statevector(psi, structured=True),
        atol=1e-12,
    )


def test_kernels_lists_what_statevector_runs_and_caches_the_program(monkeypatch):
    block = _tree_with_a_gate_slice(12)
    plans = []
    real = _program.plan

    def counted(*args, **kwargs):
        plans.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_program, "plan", counted)
    assert block.kernels() == ["permutation", "gates", "permutation"]
    assert block.kernels(structured=False) is None
    assert block.kernels(optimization_level=1) == ["permutation", "gates", "permutation"]
    block.statevector(optimization_level=1)
    assert len(plans) == 2
    assert block.optimize(level=1).kernels() is None
    with pytest.raises(RuntimeError, match="built"):
        _Cancels(9).kernels()


def test_a_daggered_child_wired_into_a_parent_is_walked_through_its_source(monkeypatch):
    n = 12
    inner = CompositeBlock(
        [
            _DeclaredIncrement(5, target_qubits=[0, 1, 2, 3, 4]),
            _DeclaredIncrement(4, target_qubits=[5, 6, 7, 8]),
        ],
        n_qubits=9,
    ).build()
    parent = CompositeBlock(
        [_Cancels(9, target_qubits=list(range(3, n))), inner.dagger()], n_qubits=n
    ).build()
    shadow = list(parent.children())[1]
    assert type(shadow).__name__ == "SimpleBlock" and shadow._materialised_from._is_dagger
    spans = _derived_spans(monkeypatch)
    assert _program.plan(parent, n).program().kinds() == ["gates", "permutation"]
    assert spans == [len(list(parent.children())[0].flatten())]
    psi = _random_state(n, 19)
    np.testing.assert_allclose(
        parent.statevector(psi, structured=True),
        np.asarray(parent.unitary_matrix()) @ psi,
        atol=1e-12,
    )


def test_a_controlled_daggered_declaring_inner_lifts_the_inverse_table(monkeypatch):
    n = 12
    cu = ControlledBlock(_DeclaredIncrement(5).build().dagger(), num_controls=1, ctrl_state=[True])
    cu.build()
    cu.target_qubits = [11, 0, 1, 2, 3, 4]
    parent = CompositeBlock([_Cancels(9, target_qubits=list(range(2, 11))), cu], n_qubits=n)
    parent.build()
    spans = _derived_spans(monkeypatch)
    assert _program.plan(parent, n).program().kinds() == ["gates", "permutation"]
    assert spans == [len(list(parent.children())[0].flatten())]
    psi = _random_state(n, 20)
    np.testing.assert_allclose(
        parent.statevector(psi, structured=True),
        np.asarray(parent.unitary_matrix()) @ psi,
        atol=1e-12,
    )


def test_a_child_with_a_pending_substitution_stays_an_opaque_span():
    from sympy import Symbol

    n = 12
    theta = Symbol("theta")
    turn = SimpleBlock(2, target_qubits=[10, 11])
    turn.rz(0, theta).cx(0, 1).ry(1, 0.4)
    bound = turn.set_symbols({theta: 0.3})
    parent = CompositeBlock(
        [_DeclaredIncrement(5, target_qubits=[0, 1, 2, 3, 4]), bound], n_qubits=n
    ).build()
    wired = list(parent.children())[1]
    assert _program._source(wired) is wired
    psi = _random_state(n, 21)
    np.testing.assert_allclose(
        parent.statevector(psi, structured=True),
        np.asarray(parent.unitary_matrix()) @ psi,
        atol=1e-12,
    )


def _p_u(phi: float = 0.375) -> SimpleBlock:
    u = SimpleBlock(1, name="U")
    u.p(0, 2 * np.pi * phi)
    return u


def test_pauli_averaging_over_a_declaring_block_is_planned():
    """QPE of P(2π·3/8) from |1⟩ leaves the ancilla register in |3⟩ = 011
    exactly, so ⟨Z0⟩ = −1 and ⟨Z2⟩ = +1 (analytic); the group circuit is
    planned from the ket's declaration and never builds the ladder.  The
    amplitude path (never planned) is the additional reference."""
    operator = QubitOperator("Z0") + 2.0 * QubitOperator("Z2")
    engine = QarpEngine(n_shots=qarp.EXACT)
    ket = QPEBlock(ComputationalBasisStateBlock([1]), _p_u(), 3, 1, measure=False)
    averaging = PauliAveraging(ket=ket, operator=operator)
    engine.build([averaging])
    assert not ket.is_built
    assert "controlled_powers" in engine.kernels(averaging)[0]
    assert engine.run()[0] == pytest.approx(1.0, abs=1e-10)
    exact = StateVector(
        ket=QPEBlock(ComputationalBasisStateBlock([1]), _p_u(), 3, 1, measure=False),
        operator=operator,
    )
    engine.build([exact])
    assert engine.run()[0] == pytest.approx(1.0, abs=1e-10)


def test_engine_kernels_lists_each_circuit_compiled_under_its_settings():
    """Z0 and X0 measure in two groups, each lowered from the QPE ket's
    declaration; the ancilla register is |3⟩, so ⟨Z0⟩ + ⟨X0⟩ = −1 + 0
    (analytic).  The 3-qubit sampler is below the planner minimum.  The
    circuits live on the primitive, so a later build of others keeps them."""
    engine = QarpEngine(n_shots=qarp.EXACT)
    ket = QPEBlock(ComputationalBasisStateBlock([1]), _p_u(), 3, 1, measure=False)
    averaging = PauliAveraging(ket=ket, operator=QubitOperator("Z0") + QubitOperator("X0"))
    small = Sampler(HnBlock(3), n_shots=qarp.EXACT)
    assert engine.kernels(averaging) == []
    engine.build([averaging, small])
    assert engine.kernels(averaging) == [["gates", "controlled_powers", "gates"]] * 2
    assert averaging.compiled_circuits == [[], []] and not ket.is_built
    assert engine.kernels(small) == [["gates"]]
    assert engine.run()[0] == pytest.approx(-1.0, abs=1e-10)
    engine.build([small])
    assert engine.kernels(averaging) == [["gates", "controlled_powers", "gates"]] * 2
    with pytest.raises(RuntimeError, match="compiled under this engine's settings"):
        QarpEngine(n_shots=qarp.EXACT, structured=False).kernels(averaging)


class _CountingSimulator:
    def __init__(self, sim):
        self._sim, self.calls = sim, Counter()

    def __getattr__(self, name):
        self.calls[name] += 1
        return getattr(self._sim, name)


def test_a_finite_shot_sweep_runs_a_built_ladder_through_its_program(monkeypatch):
    """QPE of P(2π·0.3) on 11 ancillas reads k with P(k) = |Σ_j e^{2πij(φ − k/2¹¹)}|² / 4¹¹
    (analytic), φ being off the grid; the low three ancillas read k mod 8.  Every set
    runs the program planned after the build, set 0 on run()'s seeds."""
    phi, t, shots = 0.3, 11, 20_000
    block = QPEBlock(ComputationalBasisStateBlock([1]), _p_u(phi), t, 1).build()
    sampler = Sampler(block, n_shots=shots, measured_qubits=[0, 1, 2])
    engine = QarpEngine(seed=7)
    engine.build([sampler])
    assert "controlled_powers" in engine.kernels(sampler)[0]
    by_run = dict(engine.run()[0])
    spy = _CountingSimulator(engine._sim)
    monkeypatch.setattr(engine, "_sim", spy)
    sets = engine.batch_run([sampler], [{}] * 3, rebuild=False)
    assert spy.calls["program_run"] == 3 and spy.calls["run"] == spy.calls["batch_run"] == 0

    k = np.arange(2**t)
    p_k = np.abs(np.exp(2j * np.pi * np.outer(phi - k / 2**t, k)).sum(axis=1)) ** 2 / 4**t
    for r in range(8):
        p = p_k[k % 8 == r].sum()
        for (dist,) in sets:
            assert dist.probability_of(r) == pytest.approx(
                p, abs=5 * np.sqrt(p * (1 - p) / shots) + 1e-12
            )
    assert dict(sets[0][0]) == by_run and dict(sets[1][0]) != by_run


@pytest.mark.parametrize("method", ["parameter-shift", "finite-diff"])
def test_gradients_beside_a_lowered_circuit_match_the_analytic_value(method):
    """A lowered circuit has an empty gate stream and no symbols, so its
    gradient is 0; Ry(φ) beside it keeps d⟨Z0⟩/dφ = −sin φ (analytic)."""
    ket = QPEBlock(ComputationalBasisStateBlock([1]), _p_u(), 3, 1, measure=False)
    lowered = PauliAveraging(ket=ket, operator=QubitOperator("Z0") + 2.0 * QubitOperator("Z2"))
    rotated = PauliAveraging(
        ket=CompositeBlock([_Rotate(1, target_qubits=[0])], n_qubits=12),
        operator=QubitOperator("Z0"),
    )
    engine = QarpEngine(n_shots=qarp.EXACT)
    engine.build([lowered, rotated])
    assert not ket.is_built and lowered.compiled_circuits == [[]]
    phi = 0.8
    assert engine.run({Symbol("phi"): phi}) == pytest.approx([1.0, np.cos(phi)], abs=1e-10)
    grads = engine.run_gradient({Symbol("phi"): phi}, method=method)
    assert grads[0][0] == pytest.approx(0.0, abs=1e-10)
    assert grads[1][0] == pytest.approx(-np.sin(phi), abs=1e-6)


def test_a_second_build_of_the_same_circuit_does_not_replan(monkeypatch):
    calls: list = []
    real = _program.plan

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(_program, "plan", spy)
    engine = QarpEngine(n_shots=qarp.EXACT)
    sampler = Sampler(HnBlock(14))
    engine.build([sampler])
    engine.build([sampler])
    assert len(calls) == 1


class _Repeated(CompositeBlockBase):
    """``block`` declared as one ``Repeat``."""

    def __init__(self, block, count: int):
        self.block, self.count = block, count
        self._parts = None
        super().__init__(n_qubits=block.n_qubits, name="Repeated")

    def structure(self):
        if self._parts is None:
            self._parts = [Repeat(self.block, self.count)]
        return self._parts

    def build_vanilla(self):
        for _ in range(self.count):
            self.add_child(self.block)


def test_a_rounded_permutation_repeated_many_times_stays_one_table():
    """H·Z·H is X up to rounding: repeated 2**30 + 1 times it still plans as
    one permutation (odd count, so |0> goes to |1>), never as a walk per copy."""
    hzh = SimpleBlock(1, name="HZH")
    hzh.h(0)
    hzh.z(0)
    hzh.h(0)
    plan = _program.plan_structure(_Repeated(hzh.build(), 2**30 + 1), 1)
    assert plan is not None and plan.kinds() == ["permutation"]
    out = qx.QarpSimulator().program_statevector(plan.program(), 1)
    np.testing.assert_allclose(np.abs(np.asarray(out)) ** 2, [0.0, 1.0], atol=1e-12)


def test_a_deep_rounded_permutation_repeated_many_times_stays_one_table():
    """25 Clifford+T Toffolis, conjugated to fire on |00>, sit 1e-14 from the
    permutation, more than 16 epsilons: the floor grows with the gate count,
    so 2**14 + 1 repeats still plan as one table (|000> to |100>)."""
    tof = SimpleBlock(3, name="CCX25")
    tof.x(0)
    tof.x(1)
    for _ in range(25):
        tof.h(2)
        tof.cx(1, 2)
        tof.tdg(2)
        tof.cx(0, 2)
        tof.t(2)
        tof.cx(1, 2)
        tof.tdg(2)
        tof.cx(0, 2)
        tof.t(1)
        tof.t(2)
        tof.h(2)
        tof.cx(0, 1)
        tof.t(0)
        tof.tdg(1)
        tof.cx(0, 1)
    tof.x(0)
    tof.x(1)
    plan = _program.plan_structure(_Repeated(tof.build(), 2**14 + 1), 3)
    assert plan is not None and plan.kinds() == ["permutation"]
    out = qx.QarpSimulator().program_statevector(plan.program(), 3)
    expected = np.zeros(8)
    expected[4] = 1.0
    np.testing.assert_allclose(np.abs(np.asarray(out)) ** 2, expected, atol=1e-12)


def test_the_rounding_floor_never_exceeds_the_permutation_tolerance():
    """500,000 gates put the per-gate floor above 1e-10: a span 1.05e-10 from
    the identity must still be refused as a permutation, as §14 states."""
    tiny = SimpleBlock(1, name="Tiny")
    for _ in range(500_000):
        tiny.p(0, 1.05e-10 / 500_000)
    plan = _program.plan_structure(_Repeated(tiny.build(), 1), 1)
    assert plan is None or "permutation" not in plan.kinds()


def _draper_adder(n: int, a: int) -> SimpleBlock:
    """``|x⟩ → |x + a mod 2**n⟩`` in the Fourier basis, the angles not reduced."""
    ladder: list[tuple[int, int | None, float]] = []
    for j in reversed(range(n)):
        ladder.append((j, None, 0.0))
        ladder.extend((k, j, math.pi / 2 ** (j - k)) for k in range(j))
    block = SimpleBlock(n, name="Adder")
    for q, target, angle in ladder:
        block.h(q) if target is None else block.cp(q, target, angle)
    for k in range(n):
        block.p(k, 2 * math.pi * a / 2 ** (k + 1))
    for q, target, angle in reversed(ladder):
        block.h(q) if target is None else block.cp(q, target, -angle)
    return block.build()


def test_a_permutation_rounded_through_large_angles_stays_one_table():
    """An unreduced Draper adder holds angles up to 2π·206/2: their rounding,
    6e-14, is above one epsilon per gate.  Repeated 2**30 + 1 times it still
    plans as one table, |0> to |206·(2**30 + 1) mod 256> = |206>.  The
    register is wider than the adder so that deriving its table fits the
    planner's work limit."""
    plan = _program.plan_structure(_Repeated(_draper_adder(8, 206), 2**30 + 1), 14)
    assert plan is not None and plan.kinds() == ["permutation"]
    out = qx.QarpSimulator().program_statevector(plan.program(), 14)
    expected = np.zeros(2**14)
    expected[206] = 1.0
    np.testing.assert_allclose(np.abs(np.asarray(out)) ** 2, expected, atol=1e-12)


def test_a_repeat_count_beyond_float_range_plans():
    hzh = SimpleBlock(1, name="HZH")
    hzh.h(0)
    hzh.z(0)
    hzh.h(0)
    plan = _program.plan_structure(_Repeated(hzh.build(), 2**1100 + 1), 1)
    assert plan is not None and plan.kinds() == ["permutation"]
    out = qx.QarpSimulator().program_statevector(plan.program(), 1)
    np.testing.assert_allclose(np.abs(np.asarray(out)) ** 2, [0.0, 1.0], atol=1e-12)


@pytest.mark.parametrize("n_controls", [0, 2])
def test_a_refused_repeat_is_not_snapped_copy_by_copy(n_controls):
    """Three ``Rx(3.2e-11)`` are within 1e-10 of the identity and above their
    rounding, so 2**15 repeats are refused as one table.  The copies must then
    run as gates: snapped one by one they would leave the target in |0>, where
    together they give P(1) = sin²(2**15 · 9.6e-11 / 2).  Two controls keep
    the controlled case off the ladder, which has its own rule."""
    n, count, angle = 12, 2**15, 3.2e-11
    step = SimpleBlock(n - n_controls, name="Tiny")
    for _ in range(3):
        step.rx(0, angle)
    step.build()
    kid: AnyBlock = step
    if n_controls:
        kid = ControlledBlock(step, num_controls=n_controls, name="C-Tiny")
        kid.build()
    prep = SimpleBlock(n, name="prep")
    for q in range(n_controls):
        prep.x(q)
    for q in range(n_controls + 1, n - 1):
        prep.cx(q, q + 1)
    circuit = CompositeBlock([prep.build(), _Repeated(kid, count).build()], n_qubits=n).build()
    sampler = Sampler(ket=circuit, n_shots=qarp.EXACT, measured_qubits=[n_controls])
    engine = QarpEngine()
    engine.build([sampler])
    p1 = engine.run()[0].get((1,), 0.0)
    assert p1 == pytest.approx(math.sin(count * 3 * angle / 2) ** 2, rel=1e-6, abs=0.0)
    # One gates kernel spans every copy.
    plan = _program.plan(circuit, n)
    assert plan is not None and plan.kinds() == ["permutation", "gates"]
    gates = plan.kernels[-1]
    assert gates.end - gates.start == count * len(list(kid.flatten()))
    assert gates.end == len(plan.commands)


def test_one_table_serves_every_power_of_a_classical_block(monkeypatch):
    """A classical span is derived on integers, whatever the tolerance: its
    table is derived once for all the counts it is repeated by."""
    step = SimpleBlock(3, name="step")
    step.ccx(0, 1, 2)
    step.x(0)
    step.cx(0, 1)
    step.build()
    calls = []
    derive = qx._permutation_table

    class _Counting:
        def __getattr__(self, name):
            return getattr(qx, name)

        def _permutation_table(self, *args):
            calls.append(args)
            return derive(*args)

    monkeypatch.setattr(_program, "qx", _Counting())
    for count in (3, 2**10 + 1, 2**40 + 1):
        plan = _program.plan_structure(_Repeated(step, count), 3)
        assert plan is not None and plan.kinds() == ["permutation"]
    planner = _program._Planner([], 3, 1)
    span = list(step.flatten())
    for count in (1, 3, 2**10 + 1, 2**40 + 1):
        assert planner._table(span, [0, 1, 2], count) is not None
    assert len(calls) == 3 + 1


def test_one_table_serves_every_power_of_a_rounded_permutation(monkeypatch):
    """H·Z·H is tried at its rounding floor first, the tightest tolerance a
    repeat asks for: the table found there serves every count."""
    hzh = [qx.Command(qx.GateType.H, 0), qx.Command(qx.GateType.Z, 0), qx.Command(qx.GateType.H, 0)]
    calls = []
    derive = _program._Planner._derive

    def spy(self, span, touched, tolerance):
        calls.append(tolerance)
        return derive(self, span, touched, tolerance)

    monkeypatch.setattr(_program._Planner, "_derive", spy)
    planner = _program._Planner([], 1, 1)
    for count in (3, 2**10 + 1, 2**40 + 1):
        assert planner._table(hzh, [0], count) is not None
    assert calls == [16 * np.finfo(np.float64).eps]


def test_a_refusal_at_a_tight_tolerance_leaves_the_loose_one_open():
    """Three ``P(1e-12)`` are refused for 2**20 applications and are a
    permutation, the identity, for one."""
    tiny = [qx.Command(qx.GateType.P, 0, qx.Param(1e-12))] * 3
    planner = _program._Planner([], 1, 1)
    assert planner._table(tiny, [0], 2**20) is None
    found = planner._table(tiny, [0])
    assert found is not None and list(found.table) == [0, 1]
    assert planner._table(tiny, [0], 2**20) is None


def test_a_ladder_is_held_to_its_largest_power():
    """``P(1e-12)`` is within 1e-10 of the identity for the first ancilla's
    one application and not for the last one's 512: the ladder must run as
    controlled powers, which keep the phase 512 · 1e-12 on the last ancilla."""
    u = SimpleBlock(1, name="U")
    u.p(0, 1e-12)
    block = QPEBlock(ComputationalBasisStateBlock([1]), u.build(), 10, 1, measure=False)
    plan = _program.plan_structure(block, 11)
    assert plan is not None and plan.kinds() == ["gates", "controlled_powers", "gates"]
    (ladder,) = [k for k in plan.kernels if isinstance(k, _program.ControlledPowers)]
    assert sorted(ladder.exponents) == [2**j for j in range(10)]
