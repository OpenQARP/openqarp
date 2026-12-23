"""``gradient_options`` on the variational algorithms: forwarded as
``run_gradient(options=...)``, checked by the gradient method, and effective on
a sampling engine, where the finite-difference step decides convergence."""

import math
from typing import Any, Optional

import numpy as np
import pytest
from sympy import Symbol

from qarp.algorithms import (
    PCE,
    QAOA,
    SSVQE,
    VQA,
    VQD,
    VQE,
    AdaptVQD,
    AdaptVQE,
    PauliAveraging,
    StateVector,
    cPCE,
    iterativePCE,
)
from qarp.blocks import ComputationalBasisStateBlock, HEABlock, SimpleBlock
from qarp.engines import QarpEngine
from qarp.operators import QubitOperator
from qarp.optimizers import ScipyOptimizer, SGDOptimizer
from tests.conftest import generate_toy_graph
from tests.minimal_engine import MinimalEngine

# A step no default uses, so a forwarded value cannot be a coincidence.
OPTIONS = {"fd_eps": 0.0375}

ALGORITHMS = ["VQA", "VQE", "QAOA", "SSVQE", "VQD", "AdaptVQE", "AdaptVQD", "PCE", "cPCE"]


def _ry(n: int, tag: str = "") -> SimpleBlock:
    block = SimpleBlock(n)
    for q in range(n):
        block.ry(q, Symbol(f"t{q}{tag}"))
    return block.build()


def _two_qubit_hamiltonian() -> QubitOperator:
    return QubitOperator("Z0") + 0.5 * QubitOperator("X1")


def _short() -> ScipyOptimizer:
    return ScipyOptimizer("L-BFGS-B", options={"maxiter": 2})


def _make(name: str, **kwargs):
    """``name`` on a small problem, with ``kwargs`` (gradient, engine, options)."""
    ham = _two_qubit_hamiltonian()
    if name == "VQA":
        return VQA(ham, _ry(2), "vqa", initial_parameters=[0.3, 0.2], optimizer=_short(), **kwargs)
    if name == "VQE":
        return VQE(ham, _ry(2), initial_parameters=[0.3, 0.2], optimizer=_short(), **kwargs)
    if name == "QAOA":
        problem = QubitOperator("Z0 Z1") + QubitOperator("Z0")
        return QAOA(
            problem, n_layers=1, initial_parameters=[0.1, 0.1], optimizer=_short(), **kwargs
        )
    if name == "SSVQE":
        basis = [ComputationalBasisStateBlock(bits).build() for bits in ([0, 0], [1, 0])]
        return SSVQE(
            ham, basis, _ry(2), weights=[2, 1], optimizer=_short(), verbose=False, **kwargs
        )
    if name == "VQD":
        return VQD(
            ham,
            kets=[_ry(2, "a"), _ry(2, "b")],
            weights=[3.0],
            initial_parameters=[[0.3, 0.2], [1.0, 0.5]],
            optimizer=_short(),
            **kwargs,
        )
    pool = [QubitOperator("Y0", 1j), QubitOperator("X0 Y1", 1j), QubitOperator("Y1", 1j)]
    if name == "AdaptVQE":
        return AdaptVQE(
            ComputationalBasisStateBlock([0, 0]).build(),
            ham,
            pool,
            optimizer=_short(),
            verbose=False,
            **kwargs,
        )
    if name == "AdaptVQD":
        return AdaptVQD(
            ComputationalBasisStateBlock([0, 0]).build(),
            ham,
            pool,
            [ComputationalBasisStateBlock([1, 1]).build()],
            [1.0],
            optimizer=_short(),
            verbose=False,
            **kwargs,
        )
    graph, ket, common = _pce_problem()
    if name == "PCE":
        return PCE(graph, 2, ket, **common, **kwargs)
    assert name == "cPCE"
    return cPCE(graph, 2, ket, coefficients=[1.5, 0.5, 2.0, 1.0], **common, **kwargs)


def _pce_problem() -> tuple[Any, Any, dict[str, Any]]:
    graph, _ = generate_toy_graph()
    ket = HEABlock(5, 1, True, True, True, False).build()
    common: dict[str, Any] = dict(
        initial_parameters=[0.1] * len(ket.symbols),
        optimizer=_short(),
        verbose=False,
        primitive=StateVector(),
    )
    return graph, ket, common


def _spy(engine, values: Optional[list] = None) -> list:
    """Record every ``run_gradient`` call on ``engine`` and call through; the
    first gradient component of each call goes to ``values`` when given."""
    calls: list = []
    real = engine.run_gradient

    def spy(params, method="default", options=None):
        calls.append((method, options))
        out = real(params, method=method, options=options)
        if values is not None:
            values.append(float(np.ravel(out[0])[0]))
        return out

    engine.run_gradient = spy
    return calls


# ── Forwarding ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ALGORITHMS)
def test_gradient_options_are_forwarded(name):
    engine = QarpEngine()
    calls = _spy(engine)
    options = dict(OPTIONS)
    algorithm = _make(name, gradient="finite-diff", engine=engine, gradient_options=options)
    # The algorithm keeps a copy: a later change to the caller's dict is not seen.
    options["fd_eps"] = 1.0
    algorithm.build()
    algorithm.run()
    assert calls
    assert all(call == ("finite-diff", OPTIONS) for call in calls)


def test_iterative_pce_forwards_gradient_options_to_each_round():
    # iterativePCE passes gradient_options to PCE through pce_kwargs.
    engine = QarpEngine()
    calls = _spy(engine)
    graph, ket, common = _pce_problem()
    algorithm = iterativePCE(
        graph,
        2,
        ket,
        max_outer_iterations=2,
        gradient="finite-diff",
        engine=engine,
        gradient_options=dict(OPTIONS),
        **common,
    )
    algorithm.build()
    algorithm.run()
    assert calls
    assert all(call == ("finite-diff", OPTIONS) for call in calls)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_no_gradient_options_forwards_none(name):
    engine = QarpEngine()
    calls = _spy(engine)
    algorithm = _make(name, gradient="finite-diff", engine=engine)
    algorithm.build()
    algorithm.run()
    assert calls
    assert all(call == ("finite-diff", None) for call in calls)


# ── Validation ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", ALGORITHMS)
def test_options_without_a_gradient_raise_at_construction(name):
    with pytest.raises(ValueError, match="gradient_options needs a gradient"):
        _make(name, gradient_options=OPTIONS)


def test_unknown_option_raises_at_the_first_gradient_call():
    engine = QarpEngine()
    calls = _spy(engine)
    vqe = _make("VQE", gradient="finite-diff", engine=engine, gradient_options={"spsa_c0": 0.1})
    vqe.build()
    with pytest.raises(ValueError, match="not valid for gradient method 'finite-diff'"):
        vqe.run()
    assert len(calls) == 1


@pytest.mark.parametrize("name", ALGORITHMS)
def test_a_fixed_spsa_seed_raises_at_construction(name):
    with pytest.raises(ValueError, match="cannot fix spsa_seed"):
        _make(name, gradient="spsa", gradient_options={"spsa_seed": 1})


def test_default_options_are_checked_against_adjoint():
    # QarpEngine resolves "default" to adjoint on a StateVector, which takes no options.
    vqe = _make("VQE", gradient=True, engine=QarpEngine(), gradient_options={"fd_eps": 0.05})
    vqe.build()
    with pytest.raises(ValueError, match=r"resolved to 'adjoint'; it takes no options"):
        vqe.run()


def test_default_options_name_every_method_a_mixed_build_resolves_to():
    engine = QarpEngine()
    engine.build(
        [
            StateVector(ket=_ry(1), operator=QubitOperator("Z0")),
            PauliAveraging(ket=_ry(1), operator=QubitOperator("Z0"), n_shots=100),
        ]
    )
    with pytest.raises(ValueError, match=r"resolved to 'adjoint', 'parameter-shift'"):
        engine.run_gradient({"t0": 0.3}, method="default", options={"fd_eps": 0.05})


def test_default_options_list_what_the_resolved_method_accepts():
    engine = _FiniteDiffOnly()
    engine.build([PauliAveraging(ket=_ry(1), operator=QubitOperator("Z0"))])
    match = r"resolved to 'finite-diff'; it accepts \['fd_eps', 'fd_order'\]"
    with pytest.raises(ValueError, match=match):
        engine.run_gradient({"t0": 0.3}, method="default", options={"spsa_c0": 0.1})


# ── Effect on a sampling engine ─────────────────────────────────────────────

# Ry(θ)|0⟩ under Z0: E(θ) = cos θ, minimum −1 at θ = π.  SGD at lr = 0.5 from
# θ0 = 2.0, N = 20000 shots per term, central differences at ε = 0.05.
SHOTS = 20_000
THETA0, EPS, LR = 2.0, 0.05, 0.5


def _ry_vqe(operator, engine, gradient, options, theta0, maxiter):
    vqe = VQE(
        operator,
        _ry(1),
        initial_parameters=[theta0],
        gradient=gradient,
        optimizer=SGDOptimizer({"lr": LR, "maxiter": maxiter}),
        primitive=PauliAveraging(n_shots=SHOTS),
        engine=engine,
        save_energy_history=True,
        gradient_options=options,
    )
    vqe.build()
    return vqe


def _assert_first_gradient_used_the_step(first: float) -> None:
    # Mean −sin θ0·sin ε/ε; σ from the two stencil points' shot noise.  Ignoring
    # fd_eps (1e-5) puts the estimate on multiples of 1/(Nε) = 5, ≥ 10σ from the mean.
    mean = -math.sin(THETA0) * math.sin(EPS) / EPS
    var = math.sin(THETA0 + EPS) ** 2 + math.sin(THETA0 - EPS) ** 2
    sigma = math.sqrt(var / SHOTS) / (2 * EPS)
    assert abs(first - mean) <= 6 * sigma, (first, mean, sigma)


def _assert_converged(energy: float, theta: float) -> None:
    # Seeded shots repeat at a repeated θ, so SGD stops where the estimate is zero; near π
    # the stencil counts differ by √(2N)·|θ − π| σ, so it stops within ~0.005 of π, and
    # 1 + cos θ ≤ 1e-3 allows 0.045.  E + 1 = 2X/N, X binomial of mean ≤ 10: X ≤ 100.
    assert 1 + math.cos(theta) <= 1e-3
    assert 0 <= energy + 1 <= 1e-2


def test_finite_difference_vqe_reaches_the_ground_energy_of_z0():
    engine = QarpEngine(seed=3)
    first = []
    _spy(engine, first)
    vqe = _ry_vqe(QubitOperator("Z0"), engine, "finite-diff", {"fd_eps": EPS}, THETA0, 60)
    energy, x = vqe.run()
    _assert_first_gradient_used_the_step(first[0])
    _assert_converged(energy, float(np.ravel(x)[0]))


class _FiniteDiffOnly(MinimalEngine):
    """An engine that declares only finite differences, and resolves
    ``"default"`` to them."""

    gradient_methods = frozenset({"finite-diff"})

    def _default_gradient_method(self, prim):
        return "finite-diff"


def test_default_method_takes_the_options_of_the_method_it_resolves_to():
    # Options are checked against the resolved method, not against "default".
    engine = _FiniteDiffOnly(seed=3)
    first = []
    calls = _spy(engine, first)
    vqe = _ry_vqe(QubitOperator("Z0"), engine, True, {"fd_eps": EPS}, THETA0, 60)
    (prim,) = engine._primitives
    assert engine.resolve_gradient_method(prim, "default") == "finite-diff"
    energy, x = vqe.run()
    assert calls and all(call == ("default", {"fd_eps": EPS}) for call in calls)
    _assert_first_gradient_used_the_step(first[0])
    _assert_converged(energy, float(np.ravel(x)[0]))


# Z0 + X0: E(θ) = cos θ + sin θ, minimum −√2, where neither term is a
# zero-variance outcome, so no run can freeze at the minimum by reading one
# outcome on every shot.  The mean of the last 30 sampled energies is compared.
def _tail_gap(vqe) -> float:
    vqe.run()
    return float(np.mean(vqe.energy_history[-30:])) + math.sqrt(2)


def test_the_step_option_decides_convergence():
    operator = QubitOperator("Z0") + QubitOperator("X0")
    stepped = _ry_vqe(operator, QarpEngine(seed=3), "finite-diff", {"fd_eps": 0.05}, 0.5, 80)
    assert _tail_gap(stepped) <= 0.15
    # At the default fd_eps = 1e-5 the estimate's noise is sqrt(2/N)/(2ε) ≈ 500, so
    # SGD steps are random.  About 2% of runs end near the minimum by chance; the
    # median of 9 seeds falls to 0.15 only if 5 of them do.
    gaps = [
        _tail_gap(_ry_vqe(operator, QarpEngine(seed=seed), "finite-diff", None, 0.5, 80))
        for seed in range(9)
    ]
    assert float(np.median(gaps)) > 0.15
