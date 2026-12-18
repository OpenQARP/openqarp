"""``IQPE``.  Oracles: the analytic phase and its nearest m-bit grid point,
the closed-form round probability ``sin²(π 2^{m-1-r} φ + ω_r/2)`` with ``ω_r``
taken from the oracle's own bits, and the exact diagonalization of H₂."""

from math import acos, pi, sin, sqrt

import numpy as np
import pytest
from sympy import Symbol

import qarp
import qarpx as qx
from qarp.algorithms import IQPE, Sampler, StateVector
from qarp.algorithms._composite.iqpe import _majority
from qarp.blocks import ComputationalBasisStateBlock, SimpleBlock, TrotterBlock
from qarp.engines import QarpEngine
from qarp.errors import CapabilityError
from qarp.operators import QubitOperator
from tests.operator_test_utils import eigenspectrum

M = 4


def _phase_u(phi: float) -> SimpleBlock:
    """``P(2πφ)``: eigenphase ``φ`` on ``|1⟩`` and 0 on ``|0⟩``."""
    u = SimpleBlock(1, name="U")
    u.p(0, 2 * pi * phi)
    return u.build()


def _two_phase_u(phi_a: float, phi_b: float) -> SimpleBlock:
    """Eigenphase ``φ_a`` on ``|0⟩`` and ``φ_b`` on ``|1⟩``: a global phase
    that control turns into a relative one."""
    u = SimpleBlock(1, name="U2")
    u.gphase(2 * pi * phi_a)
    u.p(0, 2 * pi * (phi_b - phi_a))
    return u.build()


def _iqpe(state, unitary, n_shots, n_bits=M, seed=7, dynamic=False) -> IQPE:
    return IQPE(
        state,
        unitary,
        n_bits,
        dynamic=dynamic,
        primitive=Sampler(n_shots=n_shots),
        engine=QarpEngine(seed=seed),
    ).build()


def _circular_distance(a: float, b: float) -> float:
    d = (a - b) % 1.0
    return min(d, 1.0 - d)


def _label_bits(label: int, m: int) -> list[int]:
    return [(label >> r) & 1 for r in range(m)]


def _omega(bits) -> float:
    """``-2π Σ_{s<r} b_s / 2^{r-s+1}`` for round ``r = len(bits)``."""
    r = len(bits)
    return -2 * pi * sum(b / 2 ** (r - s + 1) for s, b in enumerate(bits))


def _p1(phis_weights, r: int, bits, m: int = M) -> float:
    w = _omega(bits)
    return sum(wt * sin(pi * 2 ** (m - 1 - r) * phi + w / 2) ** 2 for phi, wt in phis_weights)


@pytest.mark.parametrize("phi", [3 / 16, 5 / 16, 11 / 16, 13 / 16])
@pytest.mark.parametrize("n_shots", [qarp.EXACT, 200])
def test_dyadic_phase_is_recovered_exactly(phi, n_shots):
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(phi), n_shots)
    assert iqpe.run() == phi
    assert iqpe.phase_bin == round(phi * 2**M)
    assert iqpe.bits == tuple(_label_bits(round(phi * 2**M), M))
    if n_shots is qarp.EXACT:
        np.testing.assert_allclose(iqpe.round_probabilities, iqpe.bits, atol=1e-12)


@pytest.mark.parametrize("phi", [0.3, 0.71])
def test_exact_rounds_follow_the_closed_form(phi):
    label = round(phi * 2**M) % 2**M
    bits = _label_bits(label, M)
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(phi), qarp.EXACT)
    iqpe.run()
    assert iqpe.phase_bin == label
    expected = [_p1([(phi, 1.0)], r, bits[:r]) for r in range(M)]
    np.testing.assert_allclose(iqpe.round_probabilities, expected, atol=1e-12)


def test_finite_shots_reach_the_nearest_grid_point():
    # Round margins |p1 - 1/2| >= 0.40: a wrong vote at 200 shots is below 1e-27.
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(0.3), 200)
    assert iqpe.run() == 5 / 16
    assert [len(d) for d in iqpe.round_distributions] == [2, 2, 2, 2]


@pytest.mark.parametrize("dynamic, n_shots", [(False, qarp.EXACT), (False, 200), (True, 200)])
def test_phase_wraps_to_zero(dynamic, n_shots):
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(0.99), n_shots, dynamic=dynamic)
    assert iqpe.run() == 0.0


@pytest.mark.parametrize("p1, bit", [(0.5, 0), (0.5 + 1e-15, 1), (0.5 - 1e-15, 0)])
def test_majority_vote_reads_a_tie_as_zero(p1, bit):
    assert _majority(p1) == bit


def test_exact_tie_lands_on_a_neighbour():
    estimate = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(1 / 32), qarp.EXACT).run()
    assert estimate in (0.0, 1 / 16)


def test_mixed_probe_votes_over_the_weighted_rounds():
    """Probe 0.7|0⟩ + 0.3|1⟩ in weight over eigenphases 0.3 and 0.71: each
    round's probability is the weighted closed form, the bits from a greedy
    loop over it."""
    phis = [(0.3, 0.7), (0.71, 0.3)]
    bits: list[int] = []
    expected = []
    for r in range(M):
        p = _p1(phis, r, bits)
        expected.append(p)
        bits.append(1 if p > 0.5 else 0)
    probe = SimpleBlock(1, name="probe")
    probe.ry(0, 2 * acos(sqrt(0.7)))
    iqpe = _iqpe(probe, _two_phase_u(0.3, 0.71), qarp.EXACT)
    iqpe.run()
    assert iqpe.bits == tuple(bits)
    np.testing.assert_allclose(iqpe.round_probabilities, expected, atol=1e-12)


@pytest.mark.parametrize("dynamic", [False, True])
def test_h2_ground_eigenphase(scaled_h2_hamiltonian_jw, dynamic):
    """H scaled to [0, 1] and shifted by 0.3: the ground eigenphase of
    exp(2πiH) is 0.3, off the fixed point 0."""
    ham, _ = scaled_h2_hamiltonian_jw
    ham = ham + 0.3 * QubitOperator("")
    target = eigenspectrum(ham, 4)[0]
    trotter = TrotterBlock(operator=-ham, n_qubits=4, steps=5, time=2 * pi)
    hf = ComputationalBasisStateBlock([1, 1, 0, 0])
    iqpe = _iqpe(hf, trotter, 200, n_bits=6, dynamic=dynamic)
    estimate = iqpe.run()
    assert target == pytest.approx(0.3, abs=1e-12)
    # The Trotter eigenphase sits 0.25 bins from the rounding boundary.
    assert iqpe.phase_bin == round(target * 2**6) % 2**6
    assert _circular_distance(estimate, target) <= 2**-6


def test_run_before_build_rejected():
    iqpe = IQPE(ComputationalBasisStateBlock([1]), _phase_u(0.25), M)
    with pytest.raises(ValueError, match="build"):
        iqpe.run()


def test_build_clears_the_previous_result():
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(0.25), qarp.EXACT)
    iqpe.run()
    iqpe.build()
    assert (iqpe.bits, iqpe.phase, iqpe.round_probabilities) == (None, None, None)


@pytest.mark.parametrize("role", ["state", "unitary"])
def test_free_symbols_rejected_at_build(role):
    free = SimpleBlock(1, name="free")
    free.p(0, Symbol("theta"))
    state, unitary = (
        (free, _phase_u(0.25)) if role == "state" else (ComputationalBasisStateBlock([1]), free)
    )
    iqpe = IQPE(state, unitary, M)
    with pytest.raises(ValueError, match=f"bound {role}"):
        iqpe.build()


@pytest.mark.parametrize("dynamic", [False, True])
def test_a_failed_build_leaves_nothing_to_run(dynamic):
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(0.25), 50, dynamic=dynamic)
    iqpe.run()
    free = SimpleBlock(1, name="free")
    free.p(0, Symbol("theta"))
    iqpe.unitary = free
    with pytest.raises(ValueError, match="free symbols"):
        iqpe.build()
    assert (iqpe.bits, iqpe.phase, iqpe.phase_bin) == (None, None, None)
    with pytest.raises(ValueError, match="not built"):
        iqpe.run()


def test_a_failed_run_leaves_no_earlier_result():
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(0.25), 50)
    iqpe.run()
    iqpe.primitive.n_shots = 0
    with pytest.raises(ValueError, match="drew no shots"):
        iqpe.run()
    assert (iqpe.bits, iqpe.phase, iqpe.round_probabilities) == (None, None, None)


@pytest.mark.parametrize("dynamic", [False, True])
def test_caller_blocks_are_copied_at_construction(dynamic):
    """The algorithm builds its own copies: the caller's blocks stay unbuilt,
    and a gate added to them afterwards does not reach the run."""
    state = SimpleBlock(1, name="one")
    state.x(0)
    unitary = SimpleBlock(1, name="U")
    unitary.p(0, 2 * pi * 0.25)
    iqpe = IQPE(
        state, unitary, M, dynamic=dynamic, primitive=Sampler(n_shots=50), engine=QarpEngine(seed=2)
    )
    state.x(0)
    unitary.p(0, 2 * pi * 0.25)
    assert iqpe.build().run() == 0.25
    assert not state.is_built and not unitary.is_built


def test_non_sampler_primitive_rejected():
    with pytest.raises(TypeError, match="Sampler"):
        IQPE(ComputationalBasisStateBlock([1]), _phase_u(0.25), M, primitive=StateVector())


def test_seeded_sampler_rejected():
    sampler = Sampler(initial_state=np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="initial_state"):
        IQPE(ComputationalBasisStateBlock([1]), _phase_u(0.25), M, primitive=sampler)


@pytest.mark.parametrize("n_bits, error", [(0, ValueError), (True, TypeError), (2.0, TypeError)])
def test_n_bits_must_be_a_positive_integer(n_bits, error):
    with pytest.raises(error, match="n_bits"):
        IQPE(ComputationalBasisStateBlock([1]), _phase_u(0.25), n_bits)


def test_width_mismatch_rejected():
    with pytest.raises(ValueError, match="same register"):
        IQPE(ComputationalBasisStateBlock([1, 0]), _phase_u(0.25), M)


def test_caller_sampler_readout_is_overwritten_on_the_private_copy():
    sampler = Sampler(n_shots=50, measured_qubits=[1])
    iqpe = IQPE(
        ComputationalBasisStateBlock([1]),
        _phase_u(0.25),
        M,
        primitive=sampler,
        engine=QarpEngine(seed=1),
    ).build()
    assert iqpe.run() == 0.25
    assert iqpe.primitive.measured_qubits == [0]
    assert sampler.measured_qubits == [1] and sampler.ket is None


def test_loop_overwrites_a_caller_sampler_reading_cbits():
    sampler = Sampler(n_shots=50, measured_cbits=[0])
    iqpe = IQPE(
        ComputationalBasisStateBlock([1]),
        _phase_u(0.25),
        M,
        primitive=sampler,
        engine=QarpEngine(seed=1),
    ).build()
    assert iqpe.run() == 0.25
    assert iqpe.primitive.measured_cbits is None
    assert iqpe.primitive.measured_qubits == [0]
    assert sampler.measured_cbits == [0] and sampler.measured_qubits is None


# ── dynamic circuit ──────────────────────────────────────────────────────


def _tvd_bound(n_outcomes: int, n_shots: int) -> float:
    """TVD a correct sampler exceeds with probability below 1e-6: the
    Cauchy-Schwarz bound on its mean plus McDiarmid's deviation term."""
    return 0.5 * sqrt((n_outcomes - 1) / n_shots) + sqrt(np.log(1e6) / (2 * n_shots))


def _fejer(phis_weights, m: int = M) -> dict:
    """Textbook-QPE label distribution: Σ_j w_j |Σ_x e^{2πix(φ_j - y/M)}|² / M²."""
    size = 2**m
    x = np.arange(size)
    out = {}
    for y in range(size):
        p = sum(
            wt * abs(np.exp(2j * pi * x * (phi - y / size)).sum()) ** 2 / size**2
            for phi, wt in phis_weights
        )
        out[tuple(_label_bits(y, m))] = p
    return out


def _tvd(dist, expected: dict) -> float:
    return 0.5 * sum(abs(dist.get(k, 0.0) - p) for k, p in expected.items())


@pytest.mark.parametrize("phi", [3 / 16, 5 / 16, 11 / 16, 13 / 16])
def test_dynamic_dyadic_phase_every_shot(phi):
    """m = 4, so rounds condition on up to three earlier cbits."""
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(phi), 200, dynamic=True)
    assert iqpe.run() == phi
    assert dict(iqpe.distribution) == {tuple(_label_bits(round(phi * 2**M), M)): 1.0}
    assert iqpe.result_probability == 1.0
    assert iqpe.round_probabilities is None


@pytest.mark.parametrize("phi", [0.3, 0.71])
def test_dynamic_distribution_is_the_fejer_kernel(phi):
    n_shots = 4000
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(phi), n_shots, dynamic=True)
    iqpe.run()
    assert _tvd(iqpe.distribution, _fejer([(phi, 1.0)])) <= _tvd_bound(2**M, n_shots)
    assert iqpe.phase_bin == round(phi * 2**M) % 2**M


def test_dynamic_mixed_probe_reads_each_eigenphase_with_its_weight():
    n_shots = 4000
    probe = SimpleBlock(1, name="probe")
    probe.ry(0, 2 * acos(sqrt(0.7)))
    iqpe = _iqpe(probe, _two_phase_u(0.3, 0.71), n_shots, dynamic=True)
    iqpe.run()
    expected = _fejer([(0.3, 0.7), (0.71, 0.3)])
    assert _tvd(iqpe.distribution, expected) <= _tvd_bound(2**M, n_shots)


def test_dynamic_result_probability_is_the_modal_fejer_weight():
    n_shots = 4000
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(0.3), n_shots, dynamic=True)
    iqpe.run()
    p = _fejer([(0.3, 1.0)])[tuple(_label_bits(5, M))]
    assert p == pytest.approx(0.8756, abs=1e-4)
    assert abs(iqpe.result_probability - p) <= 5 * sqrt(p * (1 - p) / n_shots)


def test_dynamic_tie_reads_the_smaller_label():
    """An equal mixture of 3/16 and 11/16 at two shots: the first seed whose
    shots split one each is a tie between labels 3 and 11."""
    probe = SimpleBlock(1, name="probe")
    probe.h(0)
    for seed in range(64):
        iqpe = _iqpe(probe, _two_phase_u(3 / 16, 11 / 16), 2, seed=seed, dynamic=True)
        iqpe.run()
        if len(iqpe.distribution) == 2:
            break
    else:
        pytest.fail("no seed split the two shots")
    assert dict(iqpe.distribution) == {
        tuple(_label_bits(3, M)): 0.5,
        tuple(_label_bits(11, M)): 0.5,
    }
    assert (iqpe.phase_bin, iqpe.result_probability) == (3, 0.5)


@pytest.mark.parametrize("phi", [3 / 16, 13 / 16])
def test_modes_agree_on_dyadic_phases(phi):
    loop = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(phi), 100)
    dynamic = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(phi), 100, dynamic=True)
    assert loop.run() == dynamic.run()
    assert loop.bits == dynamic.bits


def test_dynamic_has_no_exact_mode():
    with pytest.raises(CapabilityError, match="no exact readout"):
        _iqpe(ComputationalBasisStateBlock([1]), _phase_u(0.25), qarp.EXACT, dynamic=True)


def test_dynamic_overwrites_the_caller_sampler_readout():
    sampler = Sampler(n_shots=50, measured_qubits=[1])
    iqpe = IQPE(
        ComputationalBasisStateBlock([1]),
        _phase_u(0.25),
        M,
        dynamic=True,
        primitive=sampler,
        engine=QarpEngine(seed=1),
    ).build()
    assert iqpe.run() == 0.25
    assert iqpe.primitive.measured_qubits is None
    assert iqpe.primitive.measured_cbits == list(range(M))
    assert sampler.measured_qubits == [1] and sampler.measured_cbits is None


@pytest.mark.skipif(
    not (getattr(qx, "CudaqSimulator", None) and qx.CudaqSimulator.available()),
    reason="qarpx built without CUDA-Q support (QARP_WITH_CUDAQ=OFF)",
)
def test_dynamic_rejected_by_cudaq_on_the_readout():
    from qarp.engines import CudaqEngine

    iqpe = IQPE(
        ComputationalBasisStateBlock([1]),
        _phase_u(0.25),
        M,
        dynamic=True,
        primitive=Sampler(n_shots=10),
        engine=CudaqEngine(target="qpp"),
    )
    with pytest.raises(CapabilityError, match="does not record it"):
        iqpe.build()


# ── guards ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("n_bits, dynamic", [(21, True), (53, False)])
def test_n_bits_beyond_the_mode_limit_rejected(n_bits, dynamic):
    with pytest.raises(ValueError, match="exceeds"):
        IQPE(ComputationalBasisStateBlock([1]), _phase_u(0.25), n_bits, dynamic=dynamic)


@pytest.mark.parametrize("phi", [0.5 + 0.25 + 2.0**-52, 2.0**-52, 2.0**-51])
def test_loop_reads_a_dyadic_phase_at_the_bit_limit(phi):
    """A near-identity U (φ = 2**-52) must run as controlled powers, not be
    snapped to the identity before its largest power."""
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(phi), qarp.EXACT, n_bits=52)
    assert iqpe.run() == phi


def _plus() -> SimpleBlock:
    plus = SimpleBlock(1, name="plus")
    plus.h(0)
    return plus.build()


@pytest.mark.parametrize("label", [1, 2, 4, 8])
def test_loop_reads_a_near_identity_rotation_at_the_bit_limit(label):
    """``Rx(-4πφ)`` has eigenphase ``φ`` on ``|+⟩``.  Its off-diagonal entry,
    about ``2πφ``, is below 1e-14 for the three smallest labels: a planner
    that counted it as zero would snap ``U`` to the identity and read 0."""
    phi = label * 2.0**-52
    u = SimpleBlock(1, name="U")
    u.rx(0, -4 * pi * phi)
    iqpe = _iqpe(_plus(), u.build(), qarp.EXACT, n_bits=52)
    assert iqpe.run() == phi


def test_loop_reads_a_phase_spread_over_many_small_rotations():
    """1000 ``Rx`` of 1.4e-14 rad: each alone is below 1e-14, together they
    carry the label 5 at 42 bits."""
    phi = 5 * 2.0**-42
    u = SimpleBlock(1, name="U")
    for _ in range(1000):
        u.rx(0, -4 * pi * phi / 1000)
    iqpe = _iqpe(_plus(), u.build(), qarp.EXACT, n_bits=42)
    assert iqpe.run() == phi


@pytest.mark.parametrize("n_bits", [12, 20])
def test_loop_reads_a_non_dyadic_phase_through_large_powers(n_bits):
    """Rounds with power 2**8 and above run on polar-corrected squares, whose
    phase every later correction depends on: a step that kept the norm but
    inverted the square would still pass the bit-limit tests."""
    iqpe = _iqpe(ComputationalBasisStateBlock([1]), _phase_u(0.3), qarp.EXACT, n_bits=n_bits)
    iqpe.run()
    assert iqpe.phase_bin == round(0.3 * 2**n_bits) % 2**n_bits


@pytest.mark.parametrize("n_shots", [0, -3, np.int64(0)])
def test_no_shots_rejected_at_build(n_shots):
    iqpe = IQPE(
        ComputationalBasisStateBlock([1]), _phase_u(0.25), M, primitive=Sampler(n_shots=n_shots)
    )
    with pytest.raises(ValueError, match="at least one shot"):
        iqpe.build()


def test_a_round_without_shots_raises():
    """A shot count cleared after ``build()`` leaves a round no bit to read."""
    iqpe = IQPE(ComputationalBasisStateBlock([1]), _phase_u(0.25), M).build()
    iqpe.primitive.n_shots = 0
    with pytest.raises(ValueError, match="round 0 drew no shots"):
        iqpe.run()


@pytest.mark.parametrize("dynamic", [False, True])
def test_dynamic_is_fixed_at_construction(dynamic):
    iqpe = IQPE(ComputationalBasisStateBlock([1]), _phase_u(0.25), M, dynamic=dynamic)
    assert iqpe.dynamic is dynamic
    with pytest.raises(AttributeError):
        iqpe.dynamic = not dynamic  # type: ignore[misc]


@pytest.mark.parametrize("dynamic", [False, True])
def test_n_bits_is_fixed_at_construction(dynamic):
    iqpe = IQPE(ComputationalBasisStateBlock([1]), _phase_u(0.25), M, dynamic=dynamic)
    assert iqpe.n_bits == M
    with pytest.raises(AttributeError):
        iqpe.n_bits = M - 1  # type: ignore[misc]


def test_dynamic_run_after_a_foreign_build_raises():
    """Two dynamic IQPEs on one engine: the second build replaces the first's
    sampler, so the first must not return the second's result."""
    engine = QarpEngine(seed=3)
    first = IQPE(
        ComputationalBasisStateBlock([1]),
        _phase_u(3 / 16),
        M,
        dynamic=True,
        primitive=Sampler(n_shots=50),
        engine=engine,
    ).build()
    IQPE(
        ComputationalBasisStateBlock([1]),
        _phase_u(11 / 16),
        M,
        dynamic=True,
        primitive=Sampler(n_shots=50),
        engine=engine,
    ).build()
    with pytest.raises(ValueError, match="rebuilt by another algorithm"):
        first.run()
    assert first.build().run() == 3 / 16


def test_dynamic_run_refuses_a_foreign_build_before_running_it():
    """The engine now holds another algorithm's circuit, one that cannot run
    without parameters: ``run()`` must refuse before executing it."""
    engine = QarpEngine(seed=3)
    iqpe = IQPE(
        ComputationalBasisStateBlock([1]),
        _phase_u(3 / 16),
        M,
        dynamic=True,
        primitive=Sampler(n_shots=50),
        engine=engine,
    ).build()
    free = SimpleBlock(1, name="free")
    free.ry(0, Symbol("theta"))
    engine.build([Sampler(ket=free.build(), n_shots=50)])
    with pytest.raises(ValueError, match="rebuilt by another algorithm"):
        iqpe.run()
    assert iqpe.build().run() == 3 / 16
