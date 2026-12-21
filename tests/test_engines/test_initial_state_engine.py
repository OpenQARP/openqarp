"""Primitive-level ``initial_state=`` through the engines.

Ket-seeding semantics: ``Sampler`` / ``StateVector`` carry the seed; the
engine threads it through the sampled, EXACT, and amplitudes paths.
Oracles are numpy ``kron``-literal linear algebra (LSB ordering per §1)
and analytic Born probabilities; the gradient row uses central finite
differences.
"""

import numpy as np
import pytest
from sympy import Symbol

import qarp
from qarp.algorithms import Sampler, StateVector
from qarp.blocks import SimpleBlock
from qarp.devices import Device, get_nearest_neighbour_architecture
from qarp.engines import QarpEngine
from qarp.errors import CapabilityError
from qarp.operators import QubitOperator
from tests.conftest import _StubEngine

ATOL = 1e-10

RNG = np.random.default_rng(20260731)

I2 = np.eye(2, dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
Z = np.diag([1.0, -1.0]).astype(complex)


def _ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _random_state(n_qubits):
    dim = 2**n_qubits
    psi = RNG.normal(size=dim) + 1j * RNG.normal(size=dim)
    return psi / np.linalg.norm(psi)


def _h0_block(n=2):
    b = SimpleBlock(n)
    b.h(0)
    return b


# ── Sampler through QarpEngine ───────────────────────────────────────────


def test_sampler_exact_from_seeded_state():
    psi = _random_state(2)
    u = np.kron(I2, H)  # H on qubit 0 (rightmost kron factor)
    expected = np.abs(u @ psi) ** 2

    sampler = Sampler(ket=_h0_block(), n_shots=qarp.EXACT, initial_state=psi)
    eng = QarpEngine()
    eng.build([sampler])
    dist = eng.run()[0]

    for idx, p in enumerate(expected):
        bits = ((idx >> 0) & 1, (idx >> 1) & 1)
        assert dist.get(bits, 0.0) == pytest.approx(p, abs=ATOL)


def test_sampler_finite_shots_from_seeded_state():
    psi = np.array([0.6, 0.0, 0.0, 0.8], dtype=complex)
    n_shots = 20_000
    sampler = Sampler(ket=SimpleBlock(2).build(), n_shots=n_shots, initial_state=psi)
    eng = QarpEngine(seed=7)
    eng.build([sampler])
    dist = eng.run()[0]

    for bits, p in (((0, 0), 0.36), ((1, 1), 0.64)):
        sigma = np.sqrt(p * (1 - p) / n_shots)
        assert abs(dist.get(bits, 0.0) - p) < 5 * sigma


def test_seed_is_mutable_between_runs():
    """Step-loop shape: build once, re-seed per run."""
    sampler = Sampler(ket=SimpleBlock(1).build(), n_shots=qarp.EXACT)
    eng = QarpEngine()
    eng.build([sampler])
    assert eng.run()[0] == pytest.approx({(0,): 1.0}, abs=ATOL)
    sampler.initial_state = np.array([0, 1], dtype=complex)
    assert eng.run()[0] == pytest.approx({(1,): 1.0}, abs=ATOL)


# ── StateVector through QarpEngine ───────────────────────────────────────


def test_statevector_expectation_from_seeded_state():
    psi = _random_state(1)
    theta = 0.4
    ket = SimpleBlock(1)
    ket.ry(0, theta)
    expected = np.vdot(_ry(theta) @ psi, Z @ (_ry(theta) @ psi)).real

    prim = StateVector(ket=ket, operator=QubitOperator("Z0"), initial_state=psi)
    eng = QarpEngine()
    eng.build([prim])
    assert eng.run()[0] == pytest.approx(expected, abs=ATOL)


def test_statevector_overlap_seeds_ket_only():
    """⟨bra|ket⟩ with a seeded ket: the bra stays |0…0⟩-rooted."""
    psi = _random_state(1)
    ket = SimpleBlock(1)
    ket.ry(0, 0.8)
    bra = SimpleBlock(1)
    bra.h(0)
    expected = np.vdot(H @ np.array([1, 0], dtype=complex), _ry(0.8) @ psi)

    prim = StateVector(ket=ket, bra=bra, initial_state=psi)
    eng = QarpEngine()
    eng.build([prim])
    assert eng.run()[0] == pytest.approx(expected, abs=ATOL)


# ── rejections (contract) ────────────────────────────────────────────────


def test_base_engine_rejects_seeded_primitive():
    """``supports_initial_state`` is ``False`` on the base; an engine that does
    not opt in must reject a seeded primitive at ``build()`` (§14)."""
    sampler = Sampler(ket=_h0_block(), n_shots=100, initial_state=_random_state(2))
    with pytest.raises(CapabilityError, match="cannot seed its register"):
        _StubEngine().build([sampler])


def test_routed_device_rejects_seeded_primitive():
    b = SimpleBlock(4)
    b.ry(0, 0.7)
    b.cx(0, 3)  # 0–3 not adjacent on the 2×2 grid → routing runs
    sampler = Sampler(ket=b, n_shots=qarp.EXACT, initial_state=_random_state(4))
    arch = get_nearest_neighbour_architecture(2, 2)
    eng = QarpEngine(device=Device(4, architecture=arch))
    with pytest.raises(CapabilityError, match="logical qubit order"):
        eng.build([sampler])


def test_batch_run_finite_shots_samples_from_the_seeded_state():
    """Ry(θ)|1⟩ = −sin(θ/2)|0⟩ + cos(θ/2)|1⟩ (analytic): θ = 0 leaves every
    shot on 1 and θ = π moves every shot to 0, so each set reads its own θ
    from the seeded state."""
    theta = Symbol("theta")
    b = SimpleBlock(1)
    b.ry(0, theta)
    sampler = Sampler(ket=b, initial_state=np.array([0.0, 1.0], dtype=complex))
    eng = QarpEngine(seed=11)
    eng.build([sampler])
    at_zero, at_pi = eng.batch_run([sampler], [{"theta": 0.0}, {"theta": np.pi}], n_shots=100)
    assert dict(at_zero[0]) == {(1,): 1.0}
    assert dict(at_pi[0]) == {(0,): 1.0}


def test_routed_run_rejects_post_build_initial_state_mutation():
    """Build unseeded on a routed device passes; seeding afterwards must
    raise at run() instead of consuming amplitudes in physical order."""
    b = SimpleBlock(4)
    b.ry(0, 0.7)
    b.cx(0, 3)  # 0–3 not adjacent on the 2×2 grid → routing runs
    sampler = Sampler(ket=b, n_shots=qarp.EXACT)
    arch = get_nearest_neighbour_architecture(2, 2)
    eng = QarpEngine(device=Device(4, architecture=arch))
    eng.build([sampler])
    sampler.initial_state = _random_state(4)
    with pytest.raises(CapabilityError, match="logical qubit order"):
        eng.run()


def test_routed_batch_run_norebuild_rejects_post_build_mutation():
    """rebuild=False reuses compiled circuits — the routed initial_state guard
    must still fire on the EXACT branch."""
    b = SimpleBlock(4)
    b.ry(0, 0.7)
    b.cx(0, 3)
    sampler = Sampler(ket=b, n_shots=qarp.EXACT)
    arch = get_nearest_neighbour_architecture(2, 2)
    eng = QarpEngine(device=Device(4, architecture=arch))
    eng.build([sampler])
    sampler.initial_state = _random_state(4)
    with pytest.raises(CapabilityError, match="logical qubit order"):
        eng.batch_run([sampler], [{}], rebuild=False)


def test_other_primitives_reject_the_kwarg():
    from qarp.algorithms import HadamardTest

    with pytest.raises(TypeError):
        HadamardTest(initial_state=_random_state(1))


def test_attribute_assignment_on_non_accepting_primitive_is_rejected():
    """The restriction is enforced at the consumption point, not just the
    constructor: assigning ``ht.initial_state = psi`` must be caught, not
    pass every engine check and silently corrupt the ancilla-based estimate."""
    from qarp.algorithms import HadamardTest

    ht = HadamardTest(bra=_h0_block(), ket=_h0_block(), n_shots=100)
    ht.initial_state = _random_state(3)
    with pytest.raises(CapabilityError, match="does not accept initial_state"):
        QarpEngine().build([ht])


# ── seeded gradients (adjoint backprop, finite-difference oracles) ───────


def test_gradient_of_seeded_primitive_matches_finite_differences():
    psi = _random_state(1)
    theta = Symbol("theta")
    ket = SimpleBlock(1)
    ket.ry(0, theta)
    prim = StateVector(ket=ket, operator=QubitOperator("Z0"), initial_state=psi)
    eng = QarpEngine()
    eng.build([prim])

    val = 0.3
    (grad,) = eng.run_gradient({theta: val})

    eps = 1e-6
    fd = (eng.run({theta: val + eps})[0] - eng.run({theta: val - eps})[0]) / (2 * eps)
    assert grad[0] == pytest.approx(fd, abs=1e-5)


def test_seeded_shared_symbol_ev_gradient_matches_finite_differences():
    """θ appears in two gates: the 2-term parameter shift is invalid here, so
    this fails under the old seeded→shift demotion and requires the seeded
    adjoint kernel."""
    psi = _random_state(2)
    theta = Symbol("theta")
    ket = SimpleBlock(2)
    ket.ry(0, theta)
    ket.cx(0, 1)
    ket.ry(1, theta)
    prim = StateVector(ket=ket, operator=QubitOperator("Z1"), initial_state=psi)
    eng = QarpEngine()
    eng.build([prim])

    val = 0.37
    (grad,) = eng.run_gradient({theta: val})

    eps = 1e-6
    fd = (eng.run({theta: val + eps})[0] - eng.run({theta: val - eps})[0]).real / (2 * eps)
    assert grad[0] == pytest.approx(fd, abs=1e-6)


def test_seeded_overlap_gradient_is_d_abs_overlap_squared():
    """Seeded OVERLAP must return the documented ∂|⟨bra|ψ⟩|²/∂θ; the old
    demotion returned the parameter shift of Re⟨bra|ψ⟩ — a different scalar."""
    psi = _random_state(1)
    theta = Symbol("theta")
    ket = SimpleBlock(1)
    ket.ry(0, theta)
    bra = SimpleBlock(1)
    bra.h(0)
    prim = StateVector(ket=ket, bra=bra, initial_state=psi)
    eng = QarpEngine()
    eng.build([prim])

    val = 0.53
    (grad,) = eng.run_gradient({theta: val})

    eps = 1e-6
    op = abs(eng.run({theta: val + eps})[0]) ** 2
    om = abs(eng.run({theta: val - eps})[0]) ** 2
    fd = (op - om) / (2 * eps)
    assert grad[0] == pytest.approx(fd, abs=1e-6)


# ── The routed guard keys on the *initial* placement, not the final map ──────


def test_routed_guard_names_the_initial_placement():
    """The refusal is about where qubits are placed, not where they end."""
    b = SimpleBlock(4)
    b.ry(0, 0.7)
    b.cx(0, 3)  # 0–3 not adjacent on the 2×2 grid → the router places them adjacent
    sampler = Sampler(ket=b, n_shots=qarp.EXACT, initial_state=_random_state(4))
    arch = get_nearest_neighbour_architecture(2, 2)
    eng = QarpEngine(device=Device(4, architecture=arch))
    with pytest.raises(CapabilityError, match="initial_logical_to_physical"):
        eng.build([sampler])


def test_routed_guard_accepts_identity_placement_even_when_swaps_move_the_register():
    """Seeding is safe whenever the placement is the identity: the seed lands on
    the right wires, and the final map only reindexes the readout."""
    from qarp.engines._qarp_engine import _Layout, _reject_routed_initial_state

    sampler = Sampler(ket=_h0_block(), n_shots=qarp.EXACT, initial_state=_random_state(2))
    _reject_routed_initial_state(sampler, None)
    _reject_routed_initial_state(sampler, _Layout(initial=None, final=[1, 0]))
    with pytest.raises(CapabilityError, match="initial_logical_to_physical"):
        _reject_routed_initial_state(sampler, _Layout(initial=[1, 0], final=None))


# ── A register wider than the seed starts its extra qubits in |0⟩ ────────────


def _grid_engine(**kwargs):
    """A 4-qubit 2×2 device: a 1-qubit block simulates on 4 qubits, unrouted."""
    return QarpEngine(
        device=Device(4, architecture=get_nearest_neighbour_architecture(2, 2)), **kwargs
    )


def _ry_block(theta):
    b = SimpleBlock(1)
    b.ry(0, theta)
    return b


def test_initial_state_at_pads_the_higher_qubits():
    """LSB order: qubit 1 in |0⟩ above a 1-qubit seed is ``kron(|0⟩, ψ)``."""
    psi = _random_state(1)
    prim = Sampler(ket=_h0_block(1), initial_state=psi)
    assert np.array_equal(prim.initial_state_at(2), np.kron([1, 0], psi))
    assert np.array_equal(prim.initial_state_at(1), psi)
    assert Sampler(ket=_h0_block(1)).initial_state_at(2) is None


def test_initial_state_at_leaves_a_wrong_length_for_the_simulator():
    """Only a power-of-two seed narrower than the register is padded."""
    prim = Sampler(ket=_h0_block(1), initial_state=np.ones(3) / np.sqrt(3))
    assert prim.initial_state_at(2).size == 3


def test_initial_state_at_leaves_a_seed_narrower_than_the_block():
    """A 1-qubit seed on a 2-qubit block is a wrong length, not a narrow block."""
    prim = Sampler(ket=_h0_block(2), initial_state=np.array([1.0, 0.0]))
    assert prim.initial_state_at(3).size == 2


def test_a_seed_narrower_than_the_block_is_rejected_at_run():
    """The register is the block's own width: only the simulator's length check
    stands between a short seed and a silently wrong distribution."""
    engine = QarpEngine(seed=1)
    engine.build(
        [Sampler(ket=_h0_block(3), n_shots=qarp.EXACT, initial_state=np.array([0, 0, 1.0, 0]))]
    )
    with pytest.raises(ValueError):
        engine.run()


def test_a_runnable_without_initial_state_at_runs_unpadded():
    """A Runnable written against the 0.2.0 protocol has no ``initial_state_at``;
    the engine reads ``initial_state`` itself, as it did then."""

    class _Delegating:
        def __init__(self, inner):
            object.__setattr__(self, "_inner", inner)

        def __getattr__(self, name):
            if name == "initial_state_at":
                raise AttributeError(name)
            return getattr(self._inner, name)

        def __setattr__(self, name, value):
            setattr(self._inner, name, value)

        def build(self):
            self._inner.build()
            return self

        def run(self, results):
            return self._inner.run(results)

    psi = np.array([0, 1.0 + 0j])  # |1⟩, so X gives |0⟩ with certainty
    block = SimpleBlock(1)
    block.x(0)
    for seed in (None, psi):
        prim = _Delegating(Sampler(ket=block, n_shots=qarp.EXACT, initial_state=seed))
        assert not hasattr(prim, "initial_state_at")
        engine = QarpEngine(seed=1)
        engine.build([prim])
        expected = (1,) if seed is None else (0,)
        assert dict(engine.run()[0]) == {expected: 1.0}


def test_sampler_exact_on_a_device_wider_than_the_block():
    """Ry(θ)|1⟩ = −sin(θ/2)|0⟩ + cos(θ/2)|1⟩ (analytic)."""
    theta = 0.9
    sampler = Sampler(
        ket=_ry_block(theta), n_shots=qarp.EXACT, initial_state=np.array([0, 1.0 + 0j])
    )
    eng = _grid_engine()
    eng.build([sampler])
    dist = dict(eng.run()[0])
    assert dist[(0,)] == pytest.approx(np.sin(theta / 2) ** 2, abs=ATOL)
    assert dist[(1,)] == pytest.approx(np.cos(theta / 2) ** 2, abs=ATOL)


def test_sampler_finite_shots_on_a_device_wider_than_the_block():
    sampler = Sampler(ket=_ry_block(0.0), n_shots=200, initial_state=np.array([0, 1.0 + 0j]))
    eng = _grid_engine(seed=5)
    eng.build([sampler])
    assert dict(eng.run()[0]) == {(1,): 1.0}


def test_statevector_on_a_device_wider_than_the_block():
    psi = _random_state(1)
    theta = 0.4
    expected = np.vdot(_ry(theta) @ psi, Z @ (_ry(theta) @ psi)).real
    prim = StateVector(ket=_ry_block(theta), operator=QubitOperator("Z0"), initial_state=psi)
    eng = _grid_engine()
    eng.build([prim])
    assert eng.run()[0] == pytest.approx(expected, abs=ATOL)


def test_statevector_operator_wider_than_the_ket():
    """Qubit 1 starts in |0⟩, so ⟨Z0 Z1⟩ = ⟨Z0⟩ of the seeded ket."""
    psi = _random_state(1)
    theta = 0.4
    expected = np.vdot(_ry(theta) @ psi, Z @ (_ry(theta) @ psi)).real
    prim = StateVector(ket=_ry_block(theta), operator=QubitOperator("Z0 Z1"), initial_state=psi)
    eng = QarpEngine()
    eng.build([prim])
    assert eng.run()[0] == pytest.approx(expected, abs=ATOL)


def test_adjoint_gradient_on_a_device_wider_than_the_block():
    """d⟨Z⟩/dθ against central differences of the numpy literal."""
    psi = _random_state(1)
    theta = Symbol("theta")
    prim = StateVector(ket=_ry_block(theta), operator=QubitOperator("Z0"), initial_state=psi)
    eng = _grid_engine()
    eng.build([prim])

    def ev(t):
        return np.vdot(_ry(t) @ psi, Z @ (_ry(t) @ psi)).real

    val, eps = 0.3, 1e-6
    (grad,) = eng.run_gradient({theta: val}, method="adjoint")
    assert grad[0] == pytest.approx((ev(val + eps) - ev(val - eps)) / (2 * eps), abs=1e-6)
